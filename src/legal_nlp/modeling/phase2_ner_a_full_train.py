"""Full-window, fixed-budget Phase-2 silver NER A training with weak-O balance.

No negative is certified, no gold is inferred, no held-out data enters the
optimizer, and no checkpoint/text/ID/prediction is written or sent to MLflow.
The final holdout is an exploratory diagnostic, not hyperparameter selection.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import PreparedWindow, load_fast_tokenizer
from .phase2_ner_a_train import (
    IGNORE_INDEX, _require, evaluate_positive_holdout, fold_partition,
    label_vocabulary, prepare_silver_doc,
)
from .phase2_ner_ab_protocol import ENCODERS, build_phase2_ab_protocol
from .provisional_preflight import assess_provisional_corpus
from .phase2_ner_experiment_support import silver_tracking_metrics
from .progress import ProgressReporter
from .token_atomic_bilou import TOKEN_GEOMETRY_POLICIES
from .phase2_ner_accelerator import pad_token_batch

TrainingRow = tuple[PreparedWindow, list[int]]


def prepare_full_training(
    tokenizer: Any, docs: list[dict], train_ids: set[str], held_out_ids: set[str],
    annotations: dict[str, list[dict]], overlaps: dict[str, set[str]],
    vocabulary: list[str], *, max_length: int, stride: int, pseudo_o_per_window: int,
    on_document: Callable[[], None] | None = None,
    token_geometry_policy: str = "strict_v1",
) -> tuple[list[TrainingRow], dict]:
    """Keep every positive-bearing window from every eligible training document."""
    _require(bool(train_ids) and bool(held_out_ids) and train_ids.isdisjoint(held_out_ids),
             "Invalid train/held-out partition")
    selected = [doc for doc in docs if doc["document_id"] in train_ids]
    _require(len(selected) == len(train_ids)
             and {d["document_id"] for d in selected} == train_ids
             and all(d["phase"] == "phase_2" for d in selected),
             "Training document selection is invalid")
    all_rows: list[TrainingRow] = []
    counts = Counter()
    documents_contributing = 0
    seen_windows = set()
    for doc in sorted(selected, key=lambda d: d["document_id"]):
        doc_id = doc["document_id"]
        positives = annotations.get(doc_id, [])
        _require(all(a["phase"] == "phase_2" and a["task"] == "NER"
                     and a["document_id"] == doc_id for a in positives),
                 "Invalid training annotations")
        rows, projection = prepare_silver_doc(
            tokenizer, doc, positives, overlaps.get(doc_id, set()), vocabulary,
            max_length=max_length, stride=stride,
            pseudo_o_per_window=pseudo_o_per_window,
            token_geometry_policy=token_geometry_policy,
        )
        counts.update(projection)
        documents_contributing += bool(rows)
        for window, targets in rows:
            identity = (window.document_id, window.index)
            _require(window.document_id == doc_id and identity not in seen_windows,
                     "Duplicate or foreign training window")
            seen_windows.add(identity)
            all_rows.append((window, targets))
        if on_document is not None:
            on_document()
    _require(bool(all_rows), "No eligible positive-bearing training windows")
    actual = Counter(target for _, targets in all_rows for target in targets)
    actual_positive = sum(n for tag, n in actual.items() if tag > 0)
    _require(actual_positive == counts["positive_token_targets"],
             "Not all projected positive targets reach training")
    _require(sum(len(annotations.get(i, [])) for i in train_ids) ==
             counts["source_positive_spans"], "Training positive inventory mismatch")
    return all_rows, {
        "train_documents_prepared": len(selected),
        "train_documents_contributing": documents_contributing,
        "train_documents_without_eligible_windows": len(selected) - documents_contributing,
        "eligible_training_windows": len(all_rows),
        "all_eligible_training_windows_selected": True,
        "positive_token_targets_per_epoch": actual_positive,
        "weak_o_token_targets_per_epoch": actual[0],
        "ignored_token_positions_per_epoch": actual[IGNORE_INDEX],
        "positive_tag_support_per_epoch": {vocabulary[i]: n for i, n in sorted(actual.items())
                                           if i > 0},
        # The prior projection counts can include O candidates in discarded
        # O-only windows; the *_per_epoch counts above measure actual targets.
        "projection_counts": dict(sorted(counts.items())),
    }


def epoch_batches(
    rows: Sequence[TrainingRow], batch_size: int, *, seed: int, epoch: int,
) -> list[list[TrainingRow]]:
    """Seeded per-epoch shuffle, no drop-last and no repeated windows."""
    _require(bool(rows) and type(batch_size) is int and 1 <= batch_size <= 16
             and type(seed) is int and type(epoch) is int and epoch >= 0,
             "Invalid epoch batching")
    indices = list(range(len(rows)))
    random.Random(seed + epoch).shuffle(indices)
    return [[rows[i] for i in indices[j:j + batch_size]]
            for j in range(0, len(indices), batch_size)]


def balanced_target_weights(
    targets: Sequence[Sequence[int]], *, weak_o_weight: float, vocab_size: int,
) -> list[list[float]]:
    """Normalize positive and heuristic-O group mass independently in each batch.

    When both groups are present, their mass ratio is 1:weak_o_weight.
    Thus 0.25 assigns 80% of the loss mass to known-positive targets and
    20% to heuristic O irrespective of their relative counts. Ignored
    positions receive zero even when a tokenizer window contains context.
    """
    _require(math.isfinite(weak_o_weight) and 0 <= weak_o_weight <= 1
             and vocab_size > 1, "Invalid weak-O loss weight")
    _require(all(type(target) is int and (target == IGNORE_INDEX or 0 <= target < vocab_size)
                 for row in targets for target in row), "Invalid supervision target")
    positives = sum(target > 0 for row in targets for target in row)
    negatives = sum(target == 0 for row in targets for target in row)
    _require(positives > 0, "Negative-only or all-ignored training batch")
    _require(not negatives or weak_o_weight > 0, "Weak O targets require a positive weight")
    mass = 1.0 + weak_o_weight if negatives else 1.0
    return [[1.0 / (mass * positives) if target > 0
             else weak_o_weight / (mass * negatives) if target == 0 else 0.0
             for target in row] for row in targets]


def collate_rows(
    rows: Sequence[TrainingRow], *, pad_token_id: int, weak_o_weight: float, vocab_size: int,
) -> dict:
    """Dynamic right padding: no special/context/padding target may receive loss."""
    _require(bool(rows) and type(pad_token_id) is int and pad_token_id >= 0,
             "Invalid batch or tokenizer padding")
    length = max(len(w.input_ids) for w, _ in rows)
    inputs, attention, labels = [], [], []
    for window, targets in rows:
        size = len(window.input_ids)
        _require(len(targets) == size == len(window.attention_mask) == len(window.loss_mask)
                 and all(value == IGNORE_INDEX or owns
                         for value, owns in zip(targets, window.loss_mask))
                 and any(value > 0 for value in targets),
                 "Invalid positive-bearing training window")
        padding = length - size
        inputs.append(list(window.input_ids) + [pad_token_id] * padding)
        attention.append(list(window.attention_mask) + [0] * padding)
        labels.append(list(targets) + [IGNORE_INDEX] * padding)
    return {
        "input_ids": inputs, "attention_mask": attention, "targets": labels,
        "weights": balanced_target_weights(labels, weak_o_weight=weak_o_weight,
                                            vocab_size=vocab_size),
    }


def _ratio(num: float, den: int) -> float | None:
    return num / den if den else None


def train_epochs(
    model: Any, optimizer: Any, torch: Any, rows: list[TrainingRow], *,
    epochs: int, batch_size: int, pad_token_id: int, vocab_size: int,
    weak_o_weight: float, device: str, seed: int,
    on_epoch: Callable[[dict], None] | None = None,
    on_step: Callable[[dict], None] | None = None,
    runtime=None, max_length: int = 512, start_epoch: int = 0, updates=None,
) -> list[dict]:
    """Run complete epochs; optional runtime and epoch offset for external orchestration."""
    _require(type(start_epoch) is int and start_epoch >= 0, "Invalid epoch offset")
    _require(runtime is None or runtime.device == device, "Runtime/device mismatch")
    _require(type(epochs) is int and 1 <= epochs <= 50, "Invalid fixed training epochs")
    expected = Counter(t for _, targets in rows for t in targets)
    expected_pos = sum(n for t, n in expected.items() if t > 0)
    history = []
    for epoch in range(start_epoch, start_epoch + epochs):
        if runtime is not None:
            runtime.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        epoch_started = perf_counter()
        model.train()
        totals = Counter()
        seen = set()
        if updates is not None:
            updates.begin_epoch(epoch + 1)
        for batch in epoch_batches(rows, batch_size, seed=seed, epoch=epoch):
            for window, _ in batch:
                key = (window.document_id, window.index)
                _require(key not in seen, "Repeated window within training epoch")
                seen.add(key)
            collated = collate_rows(batch, pad_token_id=pad_token_id,
                                    weak_o_weight=weak_o_weight, vocab_size=vocab_size)
            if runtime is not None and runtime.fixed_shapes:
                collated = pad_token_batch(collated, pad_id=pad_token_id, length=max_length,
                                           batch_size=batch_size, ignore_index=IGNORE_INDEX)
            input_ids = torch.tensor(collated["input_ids"], device=device)
            attention = torch.tensor(collated["attention_mask"], device=device)
            targets = torch.tensor(collated["targets"], device=device)
            weights = torch.tensor(collated["weights"], device=device)
            if updates is None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids=input_ids, attention_mask=attention).logits
            per_token = torch.nn.functional.cross_entropy(
                logits.reshape(-1, vocab_size), targets.reshape(-1),
                reduction="none", ignore_index=IGNORE_INDEX,
            ).reshape(targets.shape)
            loss = (per_token * weights).sum()
            _require(bool(torch.isfinite(loss).item()), "Non-finite balanced training loss")
            # These are online training diagnostics, not validation metrics.
            with torch.no_grad():
                pos = targets > 0
                weak = targets == 0
                argmax = logits.argmax(dim=-1)
                totals.update({
                    "steps": 1,
                    "windows": len(batch),
                    "loss_sum": float(loss.item()),
                    "positive_targets": int(pos.sum().item()),
                    "weak_o_targets": int(weak.sum().item()),
                    "positive_loss_sum": float((per_token * pos).sum().item()),
                    "weak_o_loss_sum": float((per_token * weak).sum().item()),
                    "positive_exact_tag": int(((argmax == targets) & pos).sum().item()),
                    "positives_predicted_o": int(((argmax == 0) & pos).sum().item()),
                    "weak_o_predicted_o": int(((argmax == 0) & weak).sum().item()),
                })
            if updates is None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0,
                                              error_if_nonfinite=True)
                if runtime is None:
                    optimizer.step()
                else:
                    runtime.optimizer_step(optimizer)
            else:
                updates.backward(loss)
            if on_step is not None:
                on_step({
                    "epoch": epoch + 1, "step_in_epoch": totals["steps"],
                    "mean_balanced_train_loss_so_far": totals["loss_sum"] / totals["steps"],
                })
        _require(len(seen) == len(rows) == totals["windows"]
                 and totals["positive_targets"] == expected_pos
                 and totals["weak_o_targets"] == expected[0],
                 "Incomplete epoch supervision/coverage")
        if runtime is not None:
            runtime.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - epoch_started
        row = {
            "epoch": epoch + 1, "train_steps": totals["steps"],
            "epoch_elapsed_seconds": elapsed,
            "seconds_per_optimizer_step": elapsed / totals["steps"],
            "windows_trained": totals["windows"],
            "positive_token_targets": totals["positive_targets"],
            "weak_o_token_targets": totals["weak_o_targets"],
            "mean_balanced_train_loss": _ratio(totals["loss_sum"], totals["steps"]),
            "mean_positive_target_loss": _ratio(totals["positive_loss_sum"],
                                                 totals["positive_targets"]),
            "mean_weak_o_target_loss": _ratio(totals["weak_o_loss_sum"],
                                               totals["weak_o_targets"]),
            "online_positive_tag_match_rate": _ratio(totals["positive_exact_tag"],
                                                    totals["positive_targets"]),
            "online_positive_argmax_o_rate": _ratio(totals["positives_predicted_o"],
                                                    totals["positive_targets"]),
            "online_weak_o_argmax_o_rate": _ratio(totals["weak_o_predicted_o"],
                                                  totals["weak_o_targets"]),
        }
        if updates is not None:
            row.update(updates.finish_epoch(elapsed))
        history.append(row)
        if on_epoch is not None:
            on_epoch(row)
    return history


@contextmanager
def local_mlflow(enabled: bool, root: Path, params: dict, *,
                 experiment_name: str = "phase2_ner_a_silver_balanced",
                 resume_run_id: str | None = None):
    """Opt-in local SQLite tracking; aggregate params/metrics only, no artifacts."""
    if not enabled:
        yield None
        return
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Install the experiment-tracking extra to enable MLflow") from exc
    db = (root / "mlflow_ner_a.sqlite").resolve()
    artifact_root = (root / "mlflow_ner_a_artifacts").resolve()
    _require(db.is_relative_to(root) and artifact_root.is_relative_to(root),
             "MLflow tracking paths must remain local under data/processed")
    mlflow.set_tracking_uri("sqlite:///" + db.as_posix())
    mlflow.autolog(disable=True)
    name = experiment_name
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(name, artifact_location=artifact_root.as_uri())
    else:
        experiment_id = experiment.experiment_id
        _require(experiment.artifact_location == artifact_root.as_uri(),
                 "Existing MLflow artifact location differs from private local location")
    if resume_run_id is not None:
        previous = mlflow.get_run(resume_run_id)
        _require(previous.info.experiment_id == experiment_id,
                 "Resumed MLflow run belongs to a different experiment")
        _require(all(previous.data.params.get(k) == str(v) for k, v in params.items()),
                 "Resumed MLflow run parameters differ")
    start = (mlflow.start_run(run_id=resume_run_id) if resume_run_id is not None
             else mlflow.start_run(experiment_id=experiment_id))
    with start as run:
        if resume_run_id is None:
            mlflow.log_params(params)
        yield {
            "run_id": run.info.run_id,
            "log_metrics": mlflow.log_metrics,
            "set_tag": lambda name, value: mlflow.set_tag(name, value),
        }


def run_full_training(
    snapshot: Path, contract_path: Path, *, experiment: str, encoder: str,
    held_out_fold: int, epochs: int = 3, batch_size: int = 2,
    pseudo_o_per_window: int = 16, weak_o_weight: float = .25,
    acknowledge_weak_o: bool = False, seed: int = 42, max_length: int = 512,
    stride: int = 128, learning_rate: float = 2e-5, device: str = "cpu",
    allow_download: bool = False, evaluate_held_out: bool = False,
    use_mlflow: bool = False, progress_mode: str = "off",
    token_geometry_policy: str = "strict_v1",
) -> dict:
    """Train on all eligible windows of the fixed Phase-2 training partition."""
    _require(token_geometry_policy in TOKEN_GEOMETRY_POLICIES, "Unknown token geometry policy")
    started = perf_counter()
    progress = ProgressReporter(progress_mode)
    timings: dict[str, float] = {}
    stage_started = started
    _require((experiment == "NER01" and encoder == "bertimbau") or
             (experiment == "NER02" and encoder in ENCODERS and encoder != "bertimbau"),
             "Unregistered experiment/encoder combination")
    _require(type(epochs) is int and 1 <= epochs <= 50 and type(batch_size) is int
             and 1 <= batch_size <= 16 and type(seed) is int and seed >= 0
             and 0 < learning_rate <= 1e-3 and device in {"cpu", "cuda"},
             "Invalid full-training configuration")
    _require(type(pseudo_o_per_window) is int and type(acknowledge_weak_o) is bool
             and ((pseudo_o_per_window == 0 and weak_o_weight == 0 and not acknowledge_weak_o)
                  or (1 <= pseudo_o_per_window <= 64 and acknowledge_weak_o
                      and math.isfinite(weak_o_weight) and 0 < weak_o_weight <= 1)),
             "Weak O requires explicit acknowledgement, positive count/weight; "
             "positive-only requires zero count and weight")
    _require(type(evaluate_held_out) is bool and type(use_mlflow) is bool,
             "Invalid evaluation/tracking flags")
    root = Path("data/processed").resolve()
    snapshot, contract_path = snapshot.resolve(), contract_path.resolve()
    _require(snapshot.is_relative_to(root) and contract_path.is_relative_to(root),
             "Private source and contract must stay under data/processed")
    preflight = assess_provisional_corpus(snapshot)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    documents = read_jsonl(snapshot / "documents.jsonl")
    all_annotations = read_jsonl(snapshot / "annotations.jsonl")
    # Rebuild the exact original protocol rather than trusting assignments
    # from an edited JSON. The split seed is fixed; model seed is independent.
    expected_contract = build_phase2_ab_protocol(preflight, documents, all_annotations,
                                                 seed=42, folds=5)
    _require(contract == expected_contract, "Silver contract stale or altered")
    train_ids, held_ids = fold_partition(contract, documents, fold=held_out_fold)
    timings["source_validation_seconds"] = perf_counter() - stage_started
    stage_started = perf_counter()
    tokenizer = load_fast_tokenizer(ENCODERS[encoder], allow_download=allow_download)
    vocabulary = label_vocabulary(json.loads(
        (snapshot / "effective_labels.json").read_text(encoding="utf-8"))["labels"])
    annotations = defaultdict(list)
    for row in all_annotations:
        if row["phase"] == "phase_2" and row["task"] == "NER":
            annotations[row["document_id"]].append(row)
    overlaps = defaultdict(set)
    for pair in preflight["overlap_rows"]:
        if pair["task"] == "NER" and pair["document_id"] in train_ids | held_ids:
            overlaps[pair["document_id"]].update((pair["left_region_id"], pair["right_region_id"]))
    timings["tokenizer_and_annotation_setup_seconds"] = perf_counter() - stage_started
    stage_started = perf_counter()
    with progress.bar(total=len(train_ids), desc="Preparing train documents", unit="doc") as bar:
        rows, coverage = prepare_full_training(
            tokenizer, documents, train_ids, held_ids, annotations, overlaps, vocabulary,
            max_length=max_length, stride=stride, pseudo_o_per_window=pseudo_o_per_window,
            on_document=lambda: bar.update(1),
            token_geometry_policy=token_geometry_policy,
        )
    timings["training_target_preparation_seconds"] = perf_counter() - stage_started
    _require(sum(len(annotations[i]) for i in train_ids | held_ids) ==
             contract["ner_positive_spans"], "Known positive inventory mismatch")
    if pseudo_o_per_window:
        _require(coverage["weak_o_token_targets_per_epoch"] > 0,
                 "Configured weak O but no eligible heuristic-O targets")
    stage_started = perf_counter()
    try:
        import torch
        from transformers import AutoModelForTokenClassification
    except ImportError as exc:
        raise RuntimeError("Install the synthetic-smoke torch/transformers extras") from exc
    _require(device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = AutoModelForTokenClassification.from_pretrained(
        ENCODERS[encoder], local_files_only=not allow_download,
        num_labels=len(vocabulary), id2label=dict(enumerate(vocabulary)),
        label2id={tag: i for i, tag in enumerate(vocabulary)},
        ignore_mismatched_sizes=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    if device == "cuda":
        torch.cuda.synchronize()
    timings["model_optimizer_setup_seconds"] = perf_counter() - stage_started
    progress.write(json.dumps({
        "event": "training_prepared", "epochs": epochs,
        "eligible_training_windows": coverage["eligible_training_windows"],
        "train_documents_contributing": coverage["train_documents_contributing"],
        "positive_token_targets_per_epoch": coverage["positive_token_targets_per_epoch"],
        "weak_o_token_targets_per_epoch": coverage["weak_o_token_targets_per_epoch"],
        "optimizer_steps_per_epoch": math.ceil(len(rows) / batch_size),
        "total_optimizer_steps": epochs * math.ceil(len(rows) / batch_size),
        "elapsed_setup_seconds": perf_counter() - started,
    }))
    params = {
        "experiment": experiment, "encoder": encoder, "phase": "phase_2",
        "held_out_fold": held_out_fold, "epochs": epochs, "batch_size": batch_size,
        "pseudo_o_per_window": pseudo_o_per_window, "weak_o_weight": weak_o_weight,
        "seed": seed, "split_seed": 42, "max_length": max_length, "stride": stride,
        "learning_rate": learning_rate, "device": device,
        "token_geometry_policy": token_geometry_policy,
        "training_ready": False, "negative_coverage_verified": False,
    }
    evaluation = None
    run_id = None
    with local_mlflow(use_mlflow, root, params) as tracker:
        if tracker:
            run_id = tracker["run_id"]

        def on_epoch(row):
            progress.write(json.dumps({"event": "epoch_completed", **row}))
            if tracker:
                tracker["log_metrics"]({k: v for k, v in row.items()
                                        if k != "epoch" and v is not None}, step=row["epoch"])

        stage_started = perf_counter()
        total_steps = epochs * math.ceil(len(rows) / batch_size)
        with progress.bar(total=total_steps, desc="Training epoch 1/" + str(epochs),
                          unit="step") as bar:
            def on_step(row):
                bar.set_description_str(f"Training epoch {row['epoch']}/{epochs}", refresh=False)
                bar.set_postfix(loss=f"{row['mean_balanced_train_loss_so_far']:.4f}",
                                refresh=False)
                bar.update(1)

            history = train_epochs(
                model, optimizer, torch, rows, epochs=epochs, batch_size=batch_size,
                pad_token_id=tokenizer.pad_token_id, vocab_size=len(vocabulary),
                weak_o_weight=weak_o_weight, device=device, seed=seed, on_epoch=on_epoch,
                on_step=on_step,
            )
        timings["training_seconds"] = perf_counter() - stage_started
        if evaluate_held_out:
            model.eval()
            raw = Counter()

            def predict_window(window):
                output = model(
                    input_ids=torch.tensor([window.input_ids], device=device),
                    attention_mask=torch.tensor([window.attention_mask], device=device),
                )
                logits = output.logits[0].detach().cpu()
                for owns, value in zip(window.loss_mask, logits.argmax(dim=-1).tolist()):
                    if owns:
                        raw["tokens"] += 1
                        raw["argmax_o"] += value == 0
                return logits.tolist()

            stage_started = perf_counter()
            with (torch.no_grad(),
                  progress.bar(total=len(held_ids), desc="Evaluating holdout documents",
                               unit="doc") as bar):
                evaluation = evaluate_positive_holdout(
                    tokenizer, documents, train_ids, held_ids, annotations, overlaps,
                    vocabulary, predict_window, max_length=max_length, stride=stride,
                    on_document=lambda: bar.update(1),
                    token_geometry_policy=token_geometry_policy,
                )
            timings["heldout_evaluation_seconds"] = perf_counter() - stage_started
            _require(raw["tokens"] == evaluation["subtokens_evaluated"],
                     "Holdout raw-token accounting mismatch")
            _require(evaluation["known_positive_spans"] +
                     coverage["projection_counts"]["source_positive_spans"] ==
                     contract["ner_positive_spans"], "Holdout positive inventory mismatch")
            evaluation["raw_argmax_o_rate"] = _ratio(raw["argmax_o"], raw["tokens"])
            evaluation["diagnostic_only"] = True
            evaluation["fold0_previously_observed"] = held_out_fold == 0
            if tracker:
                tracker["log_metrics"](silver_tracking_metrics(evaluation), step=epochs)
        steps = sum(row["train_steps"] for row in history)
        timings["total_elapsed_seconds"] = perf_counter() - started
        timings["mean_seconds_per_optimizer_step"] = timings["training_seconds"] / steps
        if tracker:
            tracker["log_metrics"](timings, step=epochs)
    return {
        "schema_version": ("phase2_ner_a_silver_balanced_full_train.v1"
                           if token_geometry_policy == "strict_v1"
                           else "phase2_ner_a_silver_balanced_full_train.v2"),
        "kind": "exploratory_fixed_budget_silver_train_not_benchmark",
        **params, **coverage,
        "source_manifest_sha256": preflight["report"]["source_manifest_sha256"],
        "train_document_count": len(train_ids), "held_out_document_count": len(held_ids),
        "epochs_completed": len(history), "train_steps": steps,
        "mean_balanced_train_loss": sum(row["mean_balanced_train_loss"] * row["train_steps"]
                                         for row in history) / steps,
        "epoch_history": history, "all_eligible_windows_per_epoch": True,
        "timings": timings, "progress_enabled": progress.enabled,
        "weak_o_is_heuristic_not_verified": bool(pseudo_o_per_window),
        "held_out_evaluation_performed": evaluate_held_out,
        "held_out_evaluation": evaluation,
        "selection_on_holdout_in_current_run": False, "early_stopping": False,
        "holdout_role": "exploratory_diagnostic_only",
        "fold0_previously_observed": held_out_fold == 0,
        "mlflow_local_run_id": run_id, "precision": None, "f1": None,
        "gold_approved": False, "model_checkpoint_saved": False,
        "training_ready": False, "split_leakage_absence_certified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=("NER01", "NER02"), required=True)
    parser.add_argument("--encoder", choices=tuple(ENCODERS), required=True)
    parser.add_argument("--token-geometry-policy", choices=TOKEN_GEOMETRY_POLICIES,
                        default="strict_v1")
    parser.add_argument("--held-out-fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--pseudo-o-per-window", type=int, default=16)
    parser.add_argument("--weak-o-weight", type=float, default=.25)
    parser.add_argument("--acknowledge-weak-o", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--evaluate-held-out", action="store_true")
    parser.add_argument("--mlflow", action="store_true", help="Track aggregate metrics locally")
    parser.add_argument("--progress", choices=("auto", "on", "off"), default="auto",
                        help="tqdm progress on stderr (auto enables in interactive terminals)")
    args = parser.parse_args()
    root, target = Path("data/processed").resolve(), args.output.resolve()
    _require(target.is_relative_to(root) and target.suffix == ".json"
             and target.parent.is_dir() and not target.exists()
             and not target.is_relative_to(args.snapshot.resolve()),
             "Output must be a new private JSON outside snapshot under data/processed")
    report = run_full_training(
        args.snapshot, args.contract, experiment=args.experiment, encoder=args.encoder,
        held_out_fold=args.held_out_fold, epochs=args.epochs, batch_size=args.batch_size,
        pseudo_o_per_window=args.pseudo_o_per_window, weak_o_weight=args.weak_o_weight,
        acknowledge_weak_o=args.acknowledge_weak_o, seed=args.seed,
        learning_rate=args.learning_rate, device=args.device, allow_download=args.allow_download,
        evaluate_held_out=args.evaluate_held_out, use_mlflow=args.mlflow,
        progress_mode=args.progress, token_geometry_policy=args.token_geometry_policy,
    )
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    keys = (
        "experiment", "encoder", "token_geometry_policy", "held_out_fold", "epochs_completed", "train_steps",
        "eligible_training_windows", "train_documents_prepared", "train_documents_contributing",
        "train_documents_without_eligible_windows", "positive_token_targets_per_epoch",
        "weak_o_token_targets_per_epoch", "mean_balanced_train_loss",
        "held_out_evaluation_performed", "training_ready", "mlflow_local_run_id",
        "timings", "progress_enabled",
    )
    summary = {k: report[k] for k in keys}
    if args.evaluate_held_out:
        ev_keys = ("known_positive_spans", "exact_known_matches", "observed_exact_recall",
                   "representable_known_positive_spans", "observed_exact_recall_representable",
                   "predicted_unique_spans", "unadjudicated_predictions", "raw_argmax_o_rate")
        summary.update({k: report["held_out_evaluation"][k] for k in ev_keys})
    print(json.dumps({**summary, "output": str(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
