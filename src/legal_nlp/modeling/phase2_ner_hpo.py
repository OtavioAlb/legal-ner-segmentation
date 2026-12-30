"""Resumable Phase-2 silver NER HPO; Optuna never sees the outer fold.

One writer, persistent local Optuna/MLflow databases, bounded checkpoint
storage and one final refit per encoder/architecture/outer fold. Synthetic
mode exercises the same orchestration with tiny randomly initialized BERTs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic, perf_counter

from ..io.jsonl import read_jsonl
from .phase2_ner_a_full_train import local_mlflow, prepare_full_training, train_epochs
from .phase2_ner_a_train import _require, label_vocabulary
from .phase2_ner_ab_protocol import ENCODERS, build_phase2_ab_protocol
from .phase2_ner_accelerator import RUNTIMES, TPU_BACKENDS, select_runtime
from .phase2_ner_b_globalpointer import build_model
from .phase2_ner_experiment_support import nested_fold_partition, silver_tracking_metrics
from .phase2_ner_optimizer import AccumulatedUpdates, OPTIMIZER_POLICY, UpdatePlan
from .phase2_ner_hpo_state import (
    TrainingBudget, atomic_file, digest_json, immutable_json, initial_state,
    read_json, record_epoch, single_writer, write_json,
)
from .phase2_ner_runtime_smoke import VOCAB, SmokeTokenizer, evaluate_token_model, fixtures
from .phase2_ner_span_v2 import (
    SPAN_POLICY, THRESHOLD_GRID, evaluate_thresholds, frozen_internal_threshold,
    prepare_training_v2, select_internal_threshold, train_epoch_v2,
)
from .progress import ProgressReporter
from .provisional_preflight import assess_provisional_corpus

ARCHITECTURES = ("token_bilou", "span_globalpointer")
SCHEMA = "phase2_ner_optuna_silver.bertimbau_extended_v1"
SPACE_VERSION = "silver_utility_span_v2_adamw_extended_v1"
REAL_GROUP = "phase2_ner_hpo_bertimbau_extended_v1"


@dataclass(frozen=True)
class Corpus:
    docs: list
    annotations: dict
    overlaps: dict
    vocabulary: list

    def subset(self, ids):
        docs = [d for d in self.docs if d["document_id"] in ids]
        _require({d["document_id"] for d in docs} == ids, "Invalid corpus subset")
        return Corpus(docs, {i: self.annotations.get(i, []) for i in ids},
                      {i: self.overlaps.get(i, set()) for i in ids}, self.vocabulary)

    @property
    def labels(self):
        return [tag[2:] for tag in self.vocabulary if tag.startswith("U-")]


def load_private(root, snapshot, contract_path, preflight_path):
    snapshot, contract_path, preflight_path = (Path(p).resolve() for p in
                                               (snapshot, contract_path, preflight_path))
    _require(all(p.is_relative_to(root) for p in (snapshot, contract_path, preflight_path)),
             "Private inputs must remain under data/processed")
    assessed = assess_provisional_corpus(snapshot)
    docs = read_jsonl(snapshot / "documents.jsonl")
    annotations = read_jsonl(snapshot / "annotations.jsonl")
    contract = read_json(contract_path)
    _require(contract == build_phase2_ab_protocol(assessed, docs, annotations, seed=42, folds=5),
             "Silver contract stale or altered")
    manifest = assessed["report"]["source_manifest_sha256"]
    preflight = read_json(preflight_path)
    _require(preflight.get("source_manifest_sha256") == manifest
             and preflight.get("schema_version") == "phase2_ner_colab_geometry_preflight.v3"
             and preflight.get("token_geometry_policy") == "atomic_v1"
             and preflight.get("span_geometry_policy") == "atomic_v1",
             "Need matching dual-atomic geometry preflight JSON")
    phase2 = [d for d in docs if d["phase"] == "phase_2"]
    ids = {d["document_id"] for d in phase2}
    by_doc, overlaps = defaultdict(list), defaultdict(set)
    for row in annotations:
        if row["phase"] == "phase_2" and row["task"] == "NER":
            by_doc[row["document_id"]].append(row)
    for pair in assessed["overlap_rows"]:
        if pair["task"] == "NER" and pair["document_id"] in ids:
            overlaps[pair["document_id"]].update((pair["left_region_id"], pair["right_region_id"]))
    _require(len(ids) == 35 and sum(map(len, by_doc.values())) == 1138,
             "Invalid Phase-2 inventory")
    vocabulary = label_vocabulary(read_json(snapshot / "effective_labels.json")["labels"])
    return Corpus(phase2, dict(by_doc), dict(overlaps), vocabulary), contract, preflight, manifest


def check_geometry(preflight, encoder, architecture):
    rows = [r for r in preflight["encoders"] if r["encoder"] == encoder]
    _require(len(rows) == 1 and rows[0]["tokenizer_loaded"], "Encoder preflight unavailable")
    arm = rows[0]["architectures"][architecture]
    _require(arm["documents_total"] == arm["documents_scanned"] == 35
             and arm["documents_blocked"] == 0 and arm["known_positive_spans"] == 1138
             and arm["geometry_compatible_all_documents"],
             "Selected architecture has blocked documents")


def synthetic_corpus():
    docs, ann, train_ids, held_ids = fixtures()
    inner_val = {sorted(train_ids)[-1]}
    corpus = Corpus(docs, ann, {}, list(VOCAB))
    split = {"inner_train": train_ids - inner_val, "inner_validation": inner_val,
             "outer_train": train_ids, "outer_test": held_ids}
    return corpus, split, digest_json({"docs": docs, "annotations": ann})


def distributions(optuna, architecture, *, synthetic):
    cat, floating = optuna.distributions.CategoricalDistribution, optuna.distributions.FloatDistribution
    search = {
        "learning_rate": floating(1e-4 if synthetic else 5e-6,
                                  1e-3 if synthetic else 5e-5, log=True),
        "batch_size": cat([1] if synthetic else [1, 2, 4]),
        "stride": cat([4, 8] if synthetic else [64, 128, 256]),
        "weak_per_window": cat([2, 4] if synthetic else [8, 16, 32, 64]),
        "weak_weight": cat([.1, .25, .5, 1.]),
        "weight_decay": cat([.05] if synthetic else [0., .001, .01, .05, .1]),
        "warmup_ratio": cat([.25] if synthetic else [0., .03, .06, .1]),
        "lr_scheduler_type": cat(["linear"] if synthetic else ["constant", "linear", "cosine"]),
        "gradient_accumulation_steps": cat([2] if synthetic else [1, 2, 4]),
    }
    if architecture == "span_globalpointer":
        # A deterministic grid is calibrated in the inner validation pass, not
        # sampled as an independent training hyperparameter or on the outer fold.
        search["weak_per_window"] = cat([4, 8] if synthetic else [64, 128, 256, 512])
        search["weak_weight"] = cat([.25, .5, 1.] if synthetic else [.25, .5, 1., 2.])
    return search



def baseline_parameters(architecture):
    """Fresh matched control: prior best BERTimbau v2 span / v1 token parameters."""
    _require(architecture in ARCHITECTURES, "Unknown architecture")
    return {"batch_size": 1, "learning_rate": 4.875077428868264e-05, "stride": 128,
            "weak_per_window": 512 if architecture == "span_globalpointer" else 64,
            "weak_weight": .5 if architecture == "span_globalpointer" else .25,
            "weight_decay": .01, "warmup_ratio": 0., "lr_scheduler_type": "constant",
            "gradient_accumulation_steps": 1}


def check_extended_scope(group, encoders, folds, mode, *, synthetic):
    if synthetic:
        _require(group.startswith("bertimbau_extended_smoke_"), "Use a separate synthetic group")
    else:
        _require(group == REAL_GROUP and mode == "tune",
                 "BERTimbau optimizer pilot is internal tuning only in its own group")
    _require(encoders == ["bertimbau"] and folds == [0], "Pilot restricted to BERTimbau fold 0")


def encoder_revision(group, encoder, *, allow_download, synthetic):
    if synthetic:
        return "synthetic_tiny_bert"
    from huggingface_hub import hf_hub_download

    path = group / f"revision_{encoder}.json"
    repo_id = ENCODERS[encoder]
    revision = read_json(path)["revision"] if path.exists() else "main"
    config = Path(hf_hub_download(repo_id, "config.json", revision=revision,
                                  local_files_only=not allow_download))
    # Keep the snapshot path (do not resolve its symlink to a content blob).
    commit = config.parent.name
    _require(bool(re.fullmatch(r"[0-9a-f]{40}", commit)), "Cannot pin model revision")
    immutable_json(path, {"encoder": encoder, "checkpoint": repo_id, "revision": commit})
    return commit


class FitEngine:
    """Real balanced training loops with only the documents permitted for this fit."""

    def __init__(self, runtime, corpus, train_ids, eval_ids, encoder, architecture,
                 revision, params, budget, *, synthetic, allow_download, progress,
                 refit=False, decision_threshold=None):
        self.runtime, self.corpus, self.train_ids, self.eval_ids = runtime, corpus, train_ids, eval_ids
        self.params, self.budget, self.architecture = params, budget, architecture
        self.synthetic = synthetic
        self.progress = progress
        self.max_length, self.max_width = (32, 16) if synthetic else (512, 512)
        self.stride = params["stride"]
        self.refit = refit
        self.decision_threshold = decision_threshold
        if architecture == "span_globalpointer":
            _require(runtime.kind in {"cpu", "cuda"} and not runtime.fixed_shapes,
                     "Span v2 currently supports CPU/CUDA; TPU needs separate validation")
            _require((refit and decision_threshold in THRESHOLD_GRID)
                     or (not refit and decision_threshold is None),
                     "Span outer refit requires an inner-frozen threshold")
        else:
            _require(decision_threshold is None, "Unexpected span threshold for BILOU")
        torch = runtime.torch
        runtime.seed(budget.seed)
        if synthetic:
            from transformers import BertConfig, BertForTokenClassification, BertModel

            self.tokenizer = SmokeTokenizer()
            config = BertConfig(vocab_size=256, hidden_size=16, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=32,
                                max_position_embeddings=64, pad_token_id=0,
                                num_labels=len(corpus.vocabulary), hidden_dropout_prob=0.,
                                attention_probs_dropout_prob=0.)
            config._attn_implementation = "eager"
            model = (BertForTokenClassification(config) if architecture == "token_bilou"
                     else build_model(torch, BertModel(config), len(corpus.labels), head_size=8))
        else:
            from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer

            checkpoint = ENCODERS[encoder]
            common = {"revision": revision, "local_files_only": not allow_download,
                      "trust_remote_code": False}
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, **common)
            if architecture == "token_bilou":
                model = AutoModelForTokenClassification.from_pretrained(
                    checkpoint, num_labels=len(corpus.vocabulary),
                    id2label=dict(enumerate(corpus.vocabulary)),
                    label2id={tag: i for i, tag in enumerate(corpus.vocabulary)},
                    ignore_mismatched_sizes=True, attn_implementation="eager", **common)
            else:
                backbone = AutoModel.from_pretrained(checkpoint, attn_implementation="eager", **common)
                model = build_model(torch, backbone, len(corpus.labels))
        _require(self.tokenizer.is_fast and type(self.tokenizer.pad_token_id) is int,
                 "Fast tokenizer with padding ID required")
        _require(not train_ids & eval_ids and
                 {d["document_id"] for d in corpus.docs} == train_ids | eval_ids,
                 "Fit corpus must contain exactly train and evaluation documents")
        with progress.bar(total=len(train_ids), desc="Preparing targets", unit="doc") as bar:
            if architecture == "token_bilou":
                self.rows, self.preparation = prepare_full_training(
                    self.tokenizer, corpus.docs, train_ids, eval_ids, corpus.annotations,
                    corpus.overlaps, corpus.vocabulary, max_length=self.max_length,
                    stride=self.stride, pseudo_o_per_window=params["weak_per_window"],
                    token_geometry_policy="atomic_v1", on_document=lambda: bar.update())
                weak = self.preparation["weak_o_token_targets_per_epoch"]
            else:
                self.rows, self.preparation = prepare_training_v2(
                    self.tokenizer, corpus.docs, corpus.annotations, train_ids, eval_ids,
                    corpus.labels, max_length=self.max_length, stride=self.stride,
                    max_width=self.max_width, weak_per_window=params["weak_per_window"],
                    on_document=lambda: bar.update())
                weak = self.preparation["weak_candidate_spans_per_epoch"]
        _require(weak > 0, "No eligible weak negatives for selected configuration")
        self.model = model.to(runtime.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=params["learning_rate"],
                                          weight_decay=params["weight_decay"], foreach=False)
        self.update_plan = UpdatePlan(
            learning_rate=params["learning_rate"], weight_decay=params["weight_decay"],
            warmup_ratio=params["warmup_ratio"], lr_scheduler_type=params["lr_scheduler_type"],
            gradient_accumulation_steps=params["gradient_accumulation_steps"],
            batch_size=params["batch_size"], microbatches_per_epoch=math.ceil(len(self.rows) / params["batch_size"]),
            epochs=budget.max_epochs)
        self.updates = AccumulatedUpdates(runtime, self.model, self.optimizer, self.update_plan)
        self.preparation["optimizer_plan"] = self.update_plan.record()

    def train_epoch(self, epoch):
        rt, p = self.runtime, self.params
        # Independent epoch RNG initialization enables epoch-boundary restarts.
        # Hardware changes can still alter floating-point results.
        rt.seed(self.budget.seed + epoch)
        if self.architecture == "token_bilou":
            if rt.kind == "cuda":
                rt.synchronize()
                rt.torch.cuda.reset_peak_memory_stats(rt.device)
            before = self.model.classifier.weight.detach().cpu().clone() if self.synthetic else None
            with self.progress.bar(total=math.ceil(len(self.rows) / p["batch_size"]),
                                   desc=f"Token epoch {epoch}", unit="microbatch") as bar:
                row = train_epochs(
                    self.model, self.optimizer, rt.torch, self.rows, epochs=1,
                    batch_size=p["batch_size"], pad_token_id=self.tokenizer.pad_token_id,
                    vocab_size=len(self.corpus.vocabulary), weak_o_weight=p["weak_weight"],
                    device=rt.device, seed=self.budget.seed, start_epoch=epoch - 1,
                    runtime=rt, max_length=self.max_length, updates=self.updates,
                    on_step=lambda _: bar.update())[0]
            if rt.kind == "cuda":
                row.update(cuda_peak_allocated_mib=rt.torch.cuda.max_memory_allocated(rt.device) / 2**20,
                           cuda_peak_reserved_mib=rt.torch.cuda.max_memory_reserved(rt.device) / 2**20)
            head = self.model.classifier.weight if self.synthetic else None
        else:
            before = self.model.qk.weight.detach().cpu().clone() if self.synthetic else None
            row = train_epoch_v2(rt, self.model, self.optimizer, self.rows, epoch=epoch,
                                 batch_size=p["batch_size"], pad=self.tokenizer.pad_token_id,
                                 weak_per_window=p["weak_per_window"], weight=p["weak_weight"],
                                 seed=self.budget.seed, progress=self.progress, updates=self.updates)
            head = self.model.qk.weight if self.synthetic else None
        if self.synthetic:
            after = head.detach().cpu()
            _require(bool(rt.torch.isfinite(after).all().item()) and not rt.torch.equal(before, after),
                     "No finite synthetic head parameter update")
            row["parameter_update_verified"] = True
        return row

    def evaluate(self):
        rt, c = self.runtime, self.corpus
        if self.architecture == "token_bilou":
            with self.progress.bar(total=len(self.eval_ids), desc="Evaluating token fold",
                                   unit="doc") as bar:
                return evaluate_token_model(
                    rt, self.model, self.tokenizer, c.docs, self.train_ids, self.eval_ids,
                    c.annotations, c.overlaps, c.vocabulary, max_length=self.max_length,
                    stride=self.stride, on_document=lambda: bar.update())
        thresholds = (self.decision_threshold,) if self.refit else THRESHOLD_GRID
        reports = evaluate_thresholds(
            rt, self.model, self.tokenizer, c.docs, c.annotations, self.eval_ids, c.labels,
            max_length=self.max_length, stride=self.stride, max_width=self.max_width,
            thresholds=thresholds, progress=self.progress)
        if self.refit:
            # Do not call the calibration routine on the outer fold.
            return {**reports[self.decision_threshold],
                    "threshold_selection_scope": "frozen_internal_validation"}
        return select_internal_threshold(reports,
                                         prediction_ratio_budget=self.budget.prediction_ratio_budget)

    def _cpu_tree(self, item):
        if self.runtime.torch.is_tensor(item):
            return item.detach().cpu()
        if isinstance(item, dict):
            return {k: self._cpu_tree(v) for k, v in item.items()}
        if isinstance(item, list):
            return [self._cpu_tree(v) for v in item]
        if isinstance(item, tuple):
            return tuple(self._cpu_tree(v) for v in item)
        return item

    def checkpoint(self, path, identity, state):
        self.runtime.synchronize()
        payload = {"identity": identity, "state": state,
                   "model": self._cpu_tree(self.model.state_dict()),
                   "optimizer": self._cpu_tree(self.optimizer.state_dict()),
                   "update_schedule": self.updates.state_dict()}
        with atomic_file(path) as stream:
            self.runtime.torch.save(payload, stream)

    def restore(self, path, identity):
        payload = self.runtime.torch.load(path, map_location="cpu", weights_only=True)
        _require(payload["identity"] == identity, "Checkpoint configuration mismatch")
        self.model.load_state_dict(payload["model"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.updates.load_state_dict(payload["update_schedule"], epochs_completed=payload["state"]["epochs_completed"])
        self.runtime.synchronize()
        return payload["state"]

    def save_model(self, path, identity):
        self.runtime.synchronize()
        with atomic_file(path) as stream:
            self.runtime.torch.save({"identity": identity,
                                     "model": self._cpu_tree(self.model.state_dict())}, stream)


def expired(deadline):
    return deadline is not None and monotonic() >= deadline


def log_epoch(tracker, row):
    metrics = {f"train_{k}": v for k, v in row["training"].items()
               if k != "epoch" and type(v) in (int, float)}
    for kind in ("cpu", "cuda", "tpu"):
        metrics[f"runtime_{kind}"] = int(row["runtime"]["kind"] == kind)
    if "validation" in row:
        metrics.update(silver_tracking_metrics(row["validation"], prefix="validation"))
        metrics.update(row["objective"])
        if "decision_threshold" in row["validation"]:
            metrics["validation_decision_threshold"] = row["validation"]["decision_threshold"]
            metrics["validation_threshold_evaluation_elapsed_seconds"] = row["validation"]["threshold_evaluation_elapsed_seconds"]
            for key in ("cuda_peak_allocated_mib", "cuda_peak_reserved_mib"):
                if key in row["validation"]:
                    metrics[f"validation_{key}"] = row["validation"][key]
    tracker["log_metrics"](metrics, step=row["epoch"])


def fit(directory, *, group, identity, budget, create_engine, runtime, deadline, refit=False,
        keep_model=False):
    """Resume at the last validated epoch; return None if budget pauses work."""
    directory.mkdir(parents=True, exist_ok=True)
    immutable_json(directory / "configuration.json", identity)
    result_path, checkpoint = directory / "result.json", directory / "latest.pt"
    if result_path.exists():
        result = read_json(result_path)
        _require(result["identity"] == identity, "Result configuration mismatch")
        return result
    if expired(deadline):
        return None
    run_path = directory / "mlflow_run.json"
    run_id = read_json(run_path)["run_id"] if run_path.exists() else None
    tracking_params = {"identity_sha256": digest_json(identity), "stage": identity["stage"],
                       "architecture": identity["architecture"], "encoder": identity["encoder"],
                       "outer_fold": identity["outer_fold"], "trial": identity["trial"],
                       "model_revision": identity["revision"], "optimizer_policy": OPTIMIZER_POLICY, **identity["parameters"],
                       **budget.record()}
    if identity["architecture"] == "span_globalpointer":
        tracking_params["span_training_policy"] = SPAN_POLICY
        if refit:
            tracking_params["frozen_decision_threshold"] = identity["decision_threshold"]
    started = perf_counter()
    experiment_name = "phase2_ner_hpo_refit" if refit else "phase2_ner_hpo_trials"
    with local_mlflow(True, group, tracking_params, experiment_name=experiment_name,
                      resume_run_id=run_id) as tracker:
        immutable_json(run_path, {"run_id": tracker["run_id"]})
        tracker["set_tag"]("hpo_logical_status", "running")
        tracker["set_tag"]("runtime_latest", f"{runtime.kind}:{runtime.backend}")
        engine = create_engine()
        checkpoint_identity = digest_json(identity)
        state = (engine.restore(checkpoint, checkpoint_identity) if checkpoint.exists()
                 else initial_state())
        while not state["finished"]:
            if expired(deadline):
                tracker["set_tag"]("hpo_logical_status", "paused")
                return None
            epoch = state["epochs_completed"] + 1
            training = engine.train_epoch(epoch)
            validation = engine.evaluate() if not refit and budget.should_validate(epoch) else None
            row = record_epoch(state, epoch=epoch, train=training, validation=validation,
                               budget=budget, runtime={"kind": runtime.kind, "backend": runtime.backend},
                               refit=refit)
            log_epoch(tracker, row)
            if state["finished"] or epoch % budget.eval_every == 0 or expired(deadline):
                engine.checkpoint(checkpoint, checkpoint_identity, state)
            if expired(deadline) and not state["finished"]:
                tracker["set_tag"]("hpo_logical_status", "paused")
                return None
        result = {"schema_version": SCHEMA, "identity": identity, **state,
                  "preparation": engine.preparation,
                  "mlflow_local_run_id": tracker["run_id"], "training_ready": False,
                  "scientific_benchmark": False, "precision": None, "f1": None,
                  "negative_coverage_verified": False}
        if refit:
            # This is the first outer evaluation, after selection was frozen.
            if expired(deadline):
                tracker["set_tag"]("hpo_logical_status", "paused")
                return None
            result["outer_evaluation"] = engine.evaluate()
            metrics = silver_tracking_metrics(result["outer_evaluation"], prefix="outer")
            if identity["architecture"] == "span_globalpointer":
                outer_eval = result["outer_evaluation"]
                _require(outer_eval["decision_threshold"] == identity["decision_threshold"]
                         and outer_eval["threshold_selection_scope"] == "frozen_internal_validation"
                         and "threshold_calibration" not in outer_eval,
                         "Outer evaluation recalibrated the threshold")
                metrics["outer_decision_threshold"] = identity["decision_threshold"]
            tracker["log_metrics"](metrics, step=state["epochs_completed"])
            if keep_model:
                engine.save_model(directory / "model.pt", checkpoint_identity)
            result["model_weights_retained"] = keep_model
        else:
            _require(state["best_epoch"] is not None, "No completed internal validation")
            best_metrics = {"best_selection_utility": state["best_score"],
                            "best_epoch": state["best_epoch"]}
            if identity["architecture"] == "span_globalpointer":
                result["best_decision_threshold"] = frozen_internal_threshold(result)
                best_metrics["best_decision_threshold"] = result["best_decision_threshold"]
            tracker["log_metrics"](best_metrics, step=state["epochs_completed"])
        tracker["log_metrics"]({"last_attempt_elapsed_seconds": perf_counter() - started},
                               step=state["epochs_completed"])
        tracker["set_tag"]("hpo_logical_status", "complete")
        write_json(result_path, result)
    del engine
    gc.collect()
    return result


def implementation_sha256():
    """Reject resumption under changed source, but allow Windows/Unix line endings."""
    directory = Path(__file__).resolve().parent
    names = ("phase2_ner_hpo.py", "phase2_ner_hpo_state.py", "phase2_ner_accelerator.py",
             "phase2_ner_span_v2.py", "phase2_ner_optimizer.py",
             "phase2_ner_a_full_train.py", "phase2_ner_a_train.py", "phase2_ner_a_evaluation.py",
             "phase2_ner_b_globalpointer.py", "phase2_ner_experiment_support.py",
             "phase2_ner_runtime_smoke.py", "span_atomic_geometry.py", "token_atomic_bilou.py",
             "token_alignment.py", "hf_tokenizer_adapter.py", "bilou_inference.py",
             "phase2_ner_ab_protocol.py", "provisional_preflight.py")
    hashed = {name: hashlib.sha256((directory / name).read_text(encoding="utf-8").encode()).hexdigest()
              for name in names}
    return digest_json(hashed)


def selection_from_internal_result(base, best, result, completed_count):
    selection = {"study": base, "trial": best.number, "parameters": best.params,
                 "best_epoch": result["best_epoch"], "validation_utility": best.value,
                 "completed_trials": completed_count, "outer_selection_used": False}
    if base["architecture"] == "span_globalpointer":
        threshold = frozen_internal_threshold(result)
        _require(result["best_decision_threshold"] == threshold,
                 "Result and epoch threshold mismatch")
        selection["decision_threshold"] = threshold
    return selection


def freeze_matrix(optuna, group, protocol, trials, keep_model):
    """Freeze all fifty internal winners before ANY real outer evaluation."""
    storage = "sqlite:///" + (group / "optuna.sqlite").as_posix()
    TS = optuna.trial.TrialState
    selections = {}
    for architecture in ARCHITECTURES:
        for encoder in ENCODERS:
            for fold in range(5):
                directory = group / architecture / encoder / f"fold_{fold}"
                name = f"{architecture}__{encoder}__fold{fold}"
                base = read_json(directory / "study_configuration.json")
                _require(base["protocol"] == digest_json(protocol)
                         and base["encoder"] == encoder and base["architecture"] == architecture
                         and base["outer_fold"] == fold and not base["synthetic_only"],
                         "Study identity mismatch during matrix freeze")
                study = optuna.load_study(study_name=name, storage=storage)
                frozen = study.get_trials(deepcopy=False)
                complete = [t for t in frozen if t.state == TS.COMPLETE]
                _require(len(complete) >= trials and not any(t.state == TS.RUNNING for t in frozen),
                         f"Study {name} must finish tuning before any outer refit")
                best = max(complete, key=lambda t: (t.value, -t.number))
                result = read_json(directory / f"trial_{best.number:05}" / "result.json")
                _require(result["identity"]["parameters"] == best.params
                         and result["best_score"] == best.value
                         and result["identity"]["protocol"] == digest_json(protocol),
                         "Study/result mismatch during matrix freeze")
                selections[name] = selection_from_internal_result(base, best, result, len(complete))
    immutable_json(group / "finalization_plan.json",
                   {"protocol": digest_json(protocol), "trials": trials, "keep_model": keep_model,
                    "selections": selections})
    return selections


def run_combo(optuna, group, corpus, split, encoder, architecture, fold, revision, manifest,
              protocol, budget, *, trials, mode, runtime, synthetic, allow_download,
              deadline, progress, keep_model, abandon_running, frozen_selection=None):
    directory = group / architecture / encoder / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    base = {"schema": SCHEMA, "protocol": digest_json(protocol), "manifest": manifest,
            "encoder": encoder, "architecture": architecture, "outer_fold": fold,
            "validation_fold": (fold + 1) % 5, "revision": revision,
            "synthetic_only": synthetic}
    immutable_json(directory / "study_configuration.json", base)
    storage = "sqlite:///" + (group / "optuna.sqlite").as_posix()
    name = f"{architecture}__{encoder}__fold{fold}"
    study = optuna.create_study(study_name=name, storage=storage, direction="maximize",
                                load_if_exists=True)
    space = distributions(optuna, architecture, synthetic=synthetic)
    TS = optuna.trial.TrialState
    selected_path = directory / "selection.json"
    if not synthetic and mode == "tune" and not study.get_trials(deepcopy=False):
        # Match the earlier best trial exactly, then let Optuna explore the new space.
        study.enqueue_trial(baseline_parameters(architecture))
    inner = corpus.subset(split["inner_train"] | split["inner_validation"])

    def train_trial(number, params):
        trial_dir = directory / f"trial_{number:05}"
        identity = {**base, "stage": "internal_validation", "trial": number,
                    "parameters": params}
        return fit(trial_dir, group=group, identity=identity, budget=budget, runtime=runtime,
                   deadline=deadline, create_engine=lambda: FitEngine(
                       runtime, inner, split["inner_train"], split["inner_validation"],
                       encoder, architecture, revision, params, budget, synthetic=synthetic,
                       allow_download=allow_download, progress=progress))

    if mode == "tune":
        _require(not selected_path.exists(), "Selection already frozen; cannot tune after outer evaluation")
    if mode in {"tune", "all"} and not selected_path.exists():
        while True:
            frozen = study.get_trials(deepcopy=False)
            completed = [t for t in frozen if t.state == TS.COMPLETE]
            running = [t for t in frozen if t.state == TS.RUNNING]
            _require(len(running) <= 1, "Multiple RUNNING trials; single-writer policy violated")
            if len(completed) >= trials and not running:
                break
            if expired(deadline):
                return False
            if running:
                trial = running[0]
                # Interrupted ask() may have persisted only part of its parameters.
                if abandon_running or set(trial.params) != set(space):
                    study.tell(trial.number, state=TS.FAIL)
                    abandon_running = False
                    continue
            else:
                # Per-ask seed depends solely on persisted history, not process RNG.
                study = optuna.load_study(study_name=name, storage=storage,
                    sampler=optuna.samplers.TPESampler(seed=budget.seed + len(frozen)))
                trial = study.ask(fixed_distributions=space)
            result = train_trial(trial.number, trial.params)
            if result is None:
                return False
            study.tell(trial.number, result["best_score"])
            (directory / f"trial_{trial.number:05}" / "latest.pt").unlink(missing_ok=True)
            if expired(deadline):
                return False
        if mode == "tune":
            return True

    # Refuse to select from an unfinished trial or too-small study.
    frozen = study.get_trials(deepcopy=False)
    completed = [t for t in frozen if t.state == TS.COMPLETE]
    _require(len(completed) >= trials and not any(t.state == TS.RUNNING for t in frozen),
             "Complete the requested internal trials before finalization")
    if frozen_selection is not None:
        _require(frozen_selection["study"] == base, "Matrix freeze selection mismatch")
        immutable_json(selected_path, frozen_selection)
        selection = frozen_selection
    elif selected_path.exists():
        selection = read_json(selected_path)
        _require(selection["study"] == base, "Frozen selection mismatch")
    else:
        _require(synthetic, "Real outer refit requires the frozen matrix")
        best = max(completed, key=lambda t: (t.value, -t.number))
        result = read_json(directory / f"trial_{best.number:05}" / "result.json")
        _require(result["identity"]["parameters"] == best.params
                 and result["best_score"] == best.value, "Study/result mismatch")
        selection = selection_from_internal_result(base, best, result, len(completed))
        write_json(selected_path, selection)
    if expired(deadline):
        return False
    # Restore neither the trial model nor its optimizer: train afresh on all four
    # outer-training folds for the internal best epoch count.
    epochs = selection["best_epoch"]
    refit_budget = replace(budget, max_epochs=epochs, min_epochs=epochs,
                           eval_every=min(epochs, budget.eval_every))
    identity = {**base, "stage": "outer_refit", "trial": selection["trial"],
                "parameters": selection["parameters"], "selection_sha256": digest_json(selection),
                "refit_epochs": epochs, "keep_model": keep_model}
    if architecture == "span_globalpointer":
        _require(selection.get("decision_threshold") in THRESHOLD_GRID,
                 "No valid frozen internal threshold for span refit")
        identity["decision_threshold"] = selection["decision_threshold"]
    outer = corpus.subset(split["outer_train"] | split["outer_test"])
    result = fit(directory / "refit", group=group, identity=identity, budget=refit_budget,
                 runtime=runtime, refit=True, keep_model=keep_model, deadline=deadline,
                 create_engine=lambda: FitEngine(
                     runtime, outer, split["outer_train"], split["outer_test"],
                     encoder, architecture, revision, selection["parameters"], refit_budget,
                     synthetic=synthetic, allow_download=allow_download, progress=progress,
                     refit=True, decision_threshold=selection.get("decision_threshold")))
    if result is None:
        return False
    (directory / "refit" / "latest.pt").unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--mode", choices=("tune", "finalize", "all"), default="tune")
    parser.add_argument("--encoders", nargs="+", choices=tuple(ENCODERS))
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--trials", type=int, default=8, help="Total completed trials per study, not additional")
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--min-epochs", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--runtime", choices=RUNTIMES, default="auto")
    parser.add_argument("--tpu-backend", choices=TPU_BACKENDS, default="auto")
    parser.add_argument("--budget-minutes", type=float, default=0., help="Soft wall-clock budget; zero unlimited")
    parser.add_argument("--progress", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--acknowledge-silver", action="store_true")
    parser.add_argument("--recover-lock", action="store_true")
    parser.add_argument("--abandon-running", action="store_true")
    parser.add_argument("--keep-final-model", action="store_true")
    args = parser.parse_args()
    _require(bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.group)), "Invalid study group")
    _require(args.group not in {"phase2_ner_hpo_v1", "phase2_ner_hpo_span_v2"},
             "Preserve v1 and v2; use the extended BERTimbau group")
    _require(args.trials >= 1 and math.isfinite(args.budget_minutes) and args.budget_minutes >= 0,
             "Invalid study budget")
    _require(args.synthetic_smoke or args.acknowledge_silver,
             "Real experiments require explicit silver/weak-negative acknowledgement")
    _require(args.mode != "all" or args.synthetic_smoke, "Real tuning and finalization are separate")
    _require(not args.abandon_running or args.mode in {"tune", "all"},
             "Can only abandon an unfinished tuning trial")
    import optuna

    budget = TrainingBudget(max_epochs=args.max_epochs, min_epochs=args.min_epochs,
                            eval_every=args.eval_every, patience=args.patience)
    encoders = args.encoders or ["bertimbau"]
    folds = args.folds or [0]
    check_extended_scope(args.group, encoders, folds, args.mode, synthetic=args.synthetic_smoke)
    _require(len(set(encoders)) == len(encoders) and len(set(folds)) == len(folds)
             and len(set(args.architectures)) == len(args.architectures)
             and all(f in range(5) for f in folds), "Invalid or repeated combination")
    _require(not args.synthetic_smoke or (encoders == ["bertimbau"] and folds == [0]),
             "Synthetic smoke uses one artificial split")
    _require(not args.abandon_running or len(encoders) * len(folds) * len(args.architectures) == 1,
             "Abandon requires selecting exactly one study")
    _require(args.synthetic_smoke or args.mode != "finalize"
             or (set(encoders) == set(ENCODERS) and set(args.architectures) == set(ARCHITECTURES)
                 and set(folds) == set(range(5))),
             "Finalize all 50 real studies together; all winners must be frozen before outer evaluation")
    root = Path("data/processed").resolve()
    group = (root / "phase2_ner_hpo" / args.group).resolve()
    _require(group.is_relative_to(root), "Study group escaped local processed directory")
    group.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + args.budget_minutes * 60 if args.budget_minutes else None
    progress = ProgressReporter(args.progress)
    if args.synthetic_smoke:
        _require(not any((args.snapshot, args.contract, args.preflight)), "Smoke must not read private corpus")
        corpus, synthetic_split, manifest = synthetic_corpus()
        contract_hash = manifest
    else:
        _require(all((args.snapshot, args.contract, args.preflight)), "Missing private snapshot/contract/preflight")
        corpus, contract, preflight, manifest = load_private(root, args.snapshot, args.contract, args.preflight)
        contract_hash = digest_json(contract)
    protocol = {"schema": SCHEMA, "space": SPACE_VERSION, "manifest": manifest,
                "contract_sha256": contract_hash, "budget": budget.record(),
                "implementation_sha256": implementation_sha256(),
                "synthetic_only": args.synthetic_smoke, "geometry": "atomic_v1",
                "optimizer_policy": OPTIMIZER_POLICY, "optimizer_decay_scope": "all_parameters",
                "real_scope": "bertimbau_fold0_internal_tuning_only",
                "span_training_policy": SPAN_POLICY,
                "span_threshold_grid": list(THRESHOLD_GRID),
                "span_threshold_selection_scope": "inner_validation_only",
                "objective": "0.75_micro_plus_0.25_macro_times_soft_volume_factor"}
    completed = []
    with single_writer(group, recover_lock=args.recover_lock):
        immutable_json(group / "protocol.json", protocol)
        _require(args.mode != "tune" or not (group / "finalization_plan.json").exists(),
                 "Matrix selection frozen; further tuning of this group is forbidden")
        runtime = select_runtime(args.runtime, tpu_backend=args.tpu_backend)
        _require(runtime.kind in {"cpu", "cuda"} and not runtime.fixed_shapes,
                 "Extended optimizer supports CPU/CUDA only")
        frozen_matrix = (freeze_matrix(optuna, group, protocol, args.trials, args.keep_final_model)
                         if args.mode == "finalize" and not args.synthetic_smoke else {})
        for encoder in encoders:
            if expired(deadline):
                break
            revision = encoder_revision(group, encoder, allow_download=args.allow_download,
                                        synthetic=args.synthetic_smoke)
            for architecture in args.architectures:
                if not args.synthetic_smoke:
                    check_geometry(preflight, encoder, architecture)
                for fold in folds:
                    if expired(deadline):
                        break
                    split = (synthetic_split if args.synthetic_smoke else
                             nested_fold_partition(contract, corpus.docs, outer_fold=fold))
                    done = run_combo(optuna, group, corpus, split, encoder, architecture, fold,
                                     revision, manifest, protocol, budget, trials=args.trials,
                                     mode=args.mode, runtime=runtime, synthetic=args.synthetic_smoke,
                                     allow_download=args.allow_download, deadline=deadline,
                                     progress=progress, keep_model=args.keep_final_model,
                                     abandon_running=args.abandon_running,
                                     frozen_selection=frozen_matrix.get(
                                         f"{architecture}__{encoder}__fold{fold}"))
                    if done:
                        completed.append({"encoder": encoder, "architecture": architecture, "fold": fold})
                    else:
                        break
    report = {"schema_version": SCHEMA, "group": args.group, "mode": args.mode,
              "runtime": runtime.kind, "backend": runtime.backend,
              "synthetic_only": args.synthetic_smoke, "combinations_completed": completed,
              "combinations_requested": len(encoders) * len(args.architectures) * len(folds),
              "all_requested_completed": len(completed) == len(encoders) * len(args.architectures) * len(folds),
              "training_ready": False, "precision": None, "f1": None,
              "study_root": str(group)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
