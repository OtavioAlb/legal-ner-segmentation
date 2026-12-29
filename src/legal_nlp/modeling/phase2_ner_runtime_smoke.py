"""Mandatory MLflow-tracked, synthetic-only runtime smoke for both NER arms.

No pretrained checkpoint download, corpus access, real text or model artifacts.
Train randomly initialized tiny BERT encoders using the actual atomic target
preparation, balanced losses, optimizer, and full held-out inference.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from .phase2_ner_a_full_train import local_mlflow, prepare_full_training, train_epochs
from .phase2_ner_a_train import _require, evaluate_positive_holdout
from .phase2_ner_accelerator import RUNTIMES, TPU_BACKENDS, pad_window, select_runtime
from .phase2_ner_b_globalpointer import build_model, evaluate, prepare_training, train
from .phase2_ner_experiment_support import silver_tracking_metrics
from .progress import ProgressReporter
from .synthetic_baseline import SyntheticCharacterTokenizer

LABELS = ["ENT_A", "ENT_B"]
VOCAB = ["O"] + [f"{tag}-{label}" for label in LABELS for tag in "BILU"]
MAX_LENGTH = 32
STRIDE = 8
MAX_WIDTH = 16


class SmokeTokenizer(SyntheticCharacterTokenizer):
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        result = super().__call__(text, **kwargs)
        if kwargs.get("add_special_tokens"):
            result["input_ids"][0], result["input_ids"][-1] = 1, 2
        return result


def fixtures():
    docs = []
    annotations = {}
    for n, text in enumerate(("ABCDEFGHIJKLMNOPQRST", "abcdefghijklmnopqrstuv",
                              "12345678901234567890123456", "KLMNOPQRSTUVWXYZ")):
        doc_id = f"synthetic_{n}"
        docs.append({"document_id": doc_id, "phase": "phase_2", "text": text})
        bounds = [(3, 5, "ENT_A")] if n != 1 else [(3, 5, "ENT_A"), (11, 13, "ENT_B")]
        annotations[doc_id] = [
            {"document_id": doc_id, "phase": "phase_2", "task": "NER",
             "region_id": f"{doc_id}_{i}", "label": label, "start": a, "end": b}
            for i, (a, b, label) in enumerate(bounds)
        ]
    return docs, annotations, {d["document_id"] for d in docs[:-1]}, {docs[-1]["document_id"]}


def evaluate_token_model(runtime, model, tokenizer, docs, train_ids, held_ids,
                         annotations, overlaps, vocabulary, *, max_length, stride,
                         on_document=None):
    """Evaluate real BILOU inference on one device; no labels enter forward."""
    torch = runtime.torch
    model.eval()

    def predict(window):
        ids, mask = (pad_window(window.input_ids, window.attention_mask,
                                pad_id=tokenizer.pad_token_id, length=max_length)
                     if runtime.fixed_shapes else (window.input_ids, window.attention_mask))
        output = model(input_ids=torch.tensor([ids], device=runtime.device),
                       attention_mask=torch.tensor([mask], device=runtime.device))
        return output.logits[0].detach().cpu()[:len(window.input_ids)].tolist()

    with torch.no_grad():
        result = evaluate_positive_holdout(
            tokenizer, docs, train_ids, held_ids, annotations, overlaps, vocabulary,
            predict, max_length=max_length, stride=stride, on_document=on_document,
            token_geometry_policy="atomic_v1")
    runtime.synchronize()
    return result


def run(root: Path, *, requested="auto", tpu_backend="auto", progress_mode="off",
        exercise_fixed_shapes=False):
    import transformers
    from transformers import BertConfig, BertForTokenClassification, BertModel

    runtime = select_runtime(requested, tpu_backend=tpu_backend)
    if exercise_fixed_shapes:
        runtime = replace(runtime, force_fixed_shapes=True)
    torch = runtime.torch
    tokenizer = SmokeTokenizer()
    docs, annotations, train_ids, held_ids = fixtures()
    progress = ProgressReporter(progress_mode)
    params = {"synthetic_only": True, "runtime": runtime.kind, "backend": runtime.backend,
              "device": str(runtime.device), "torch_version": str(torch.__version__),
              "transformers_version": str(transformers.__version__),
              "fixed_shapes": runtime.fixed_shapes, "epochs": 1, "batch_size": 2,
              "seed": 42, "max_length": MAX_LENGTH, "stride": STRIDE,
              "geometry_policy": "atomic_v1"}
    if runtime.backend != "torch":
        params["tpu_backend_version"] = version(
            "torch_tpu" if runtime.backend == "torch_tpu" else "torch_xla")

    def config(num_labels):
        cfg = BertConfig(vocab_size=256, hidden_size=16, num_hidden_layers=1,
                         num_attention_heads=2, intermediate_size=32,
                         max_position_embeddings=64, pad_token_id=0, num_labels=num_labels,
                         hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
        cfg._attn_implementation = "eager"
        return cfg

    def verify_update(before, param):
        after = param.detach().cpu()
        _require(bool(torch.isfinite(after).all().item()) and not torch.equal(before, after),
                 "No finite model-head parameter update")

    results = {}
    with local_mlflow(True, root, params, experiment_name="phase2_ner_runtime_smoke") as tracker:
        run_id = tracker["run_id"]
        runtime.seed(42)
        started = perf_counter()
        rows, coverage = prepare_full_training(
            tokenizer, docs, train_ids, held_ids, annotations, {}, VOCAB,
            max_length=MAX_LENGTH, stride=STRIDE, pseudo_o_per_window=4,
            token_geometry_policy="atomic_v1")
        _require(len(rows) == 3 and coverage["weak_o_token_targets_per_epoch"] > 0,
                 "Synthetic BILOU fixture must exercise a short final batch and weak O")
        model = BertForTokenClassification(config(len(VOCAB))).to(runtime.device)
        before = model.classifier.weight.detach().cpu().clone()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        history = train_epochs(
            model, opt, torch, rows, epochs=1, batch_size=2, pad_token_id=0,
            vocab_size=len(VOCAB), weak_o_weight=.25, device=runtime.device, seed=42,
            runtime=runtime, max_length=MAX_LENGTH)
        verify_update(before, model.classifier.weight)
        ev = evaluate_token_model(runtime, model, tokenizer, docs, train_ids, held_ids,
                                  annotations, {}, VOCAB, max_length=MAX_LENGTH, stride=STRIDE)
        _require(ev["known_positive_spans"] == 1 and ev["representable_known_positive_spans"] == 1,
                 "Synthetic BILOU evaluation inventory mismatch")
        results["token_bilou"] = {"parameter_update_verified": True, "training": history[0],
                                  "evaluation": ev, "elapsed_seconds": perf_counter() - started}
        del model, opt
        runtime.synchronize()

        runtime.seed(42)
        started = perf_counter()
        rows, coverage = prepare_training(
            tokenizer, docs, annotations, train_ids, held_ids, LABELS,
            max_length=MAX_LENGTH, stride=STRIDE, max_width=MAX_WIDTH,
            weak_per_window=4, seed=42, geometry_policy="atomic_v1")
        _require(len(rows) == 3 and coverage["weak_candidate_spans_per_epoch"] > 0,
                 "Synthetic span fixture must exercise a short final batch and weak negatives")
        model = build_model(torch, BertModel(config(len(LABELS))), len(LABELS),
                            head_size=8).to(runtime.device)
        before = model.qk.weight.detach().cpu().clone()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        history = train(torch, model, opt, rows, epochs=1, batch_size=2, pad=0, weight=.25,
                        seed=42, device=runtime.device, progress=progress, tracker=None,
                        runtime=runtime, max_length=MAX_LENGTH)
        verify_update(before, model.qk.weight)
        ev = evaluate(torch, model, tokenizer, docs, annotations, held_ids, LABELS,
                      max_length=MAX_LENGTH, stride=STRIDE, max_width=MAX_WIDTH,
                      threshold=.5, device=runtime.device, progress=progress,
                      geometry_policy="atomic_v1", runtime=runtime, chunk_size=32)
        runtime.synchronize()
        _require(ev["known_positive_spans"] == ev["representable_known_positive_spans"] == 1
                 and ev["candidate_spans_evaluated"] == 136,
                 "Synthetic span evaluation inventory mismatch")
        results["span_globalpointer"] = {"parameter_update_verified": True,
                                         "training": history[0], "evaluation": ev,
                                         "elapsed_seconds": perf_counter() - started}

        for arm, report in results.items():
            metrics = {f"{arm}_{k}": v for k, v in report["training"].items()
                       if k != "epoch" and v is not None}
            metrics.update(silver_tracking_metrics(report["evaluation"], prefix=arm))
            metrics[f"{arm}_elapsed_seconds"] = report["elapsed_seconds"]
            metrics[f"{arm}_parameter_update_verified"] = 1
            tracker["log_metrics"](metrics, step=1)
    return {"schema_version": "phase2_ner_runtime_smoke.v1", **params,
            "architectures": results, "mlflow_local_run_id": run_id,
            "synthetic_runtime_smoke_passed": True, "training_ready": False,
            "real_corpus_training_performed": False, "multi_device_validated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=RUNTIMES, default="auto")
    parser.add_argument("--tpu-backend", choices=TPU_BACKENDS, default="auto")
    parser.add_argument("--exercise-fixed-shapes", action="store_true")
    parser.add_argument("--progress", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path("data/processed").resolve()
    target = args.output.resolve()
    _require(target.is_relative_to(root) and target.parent == root
             and target.suffix.lower() == ".json" and not target.exists(),
             "Output must be a new JSON directly under data/processed")
    root.mkdir(parents=True, exist_ok=True)
    result = run(root, requested=args.runtime, tpu_backend=args.tpu_backend,
                 progress_mode=args.progress, exercise_fixed_shapes=args.exercise_fixed_shapes)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({**result, "output": str(target)}, indent=2))


if __name__ == "__main__":
    main()
