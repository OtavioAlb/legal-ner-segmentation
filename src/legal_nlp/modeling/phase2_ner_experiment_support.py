"""Shared, dependency-light foundations for resumable silver NER experiments.

This module does not train models or certify a hardware backend. TPU detection
is deliberately separate from TPU training support.
"""
from __future__ import annotations

import importlib
import math
import os
from typing import Any, Callable

from .phase2_ner_a_train import fold_partition
from .phase2_ner_ab_protocol import ENCODERS


def tpu_advertised(env: dict) -> bool:
    return any(bool(env.get(k)) for k in (
        "COLAB_TPU_ADDR", "TPU_NAME", "TPU_WORKER_ID", "TPU_VISIBLE_CHIPS",
        "TPU_ACCELERATOR_TYPE", "TPU_PROCESS_BOUNDS", "TPU_VISIBLE_DEVICES",
    )) or str(env.get("PJRT_DEVICE", "")).upper() == "TPU"


def probe_tpu_backend(torch, importer, requested="auto"):
    """Prefer native TorchTPU; try XLA only when TorchTPU is absent."""
    if requested not in {"auto", "torch_tpu", "xla"}:
        raise ValueError("Unknown TPU backend")
    if requested != "xla":
        try:
            importer("torch_tpu")
        except ModuleNotFoundError as exc:
            if requested == "torch_tpu" or exc.name != "torch_tpu":
                raise
        else:
            # torch.device triggers native backend registration when needed.
            device = torch.device("tpu:0")
            accelerator = torch.accelerator
            if (getattr(device, "type", None) != "tpu"
                    or getattr(accelerator.current_accelerator(), "type", None) != "tpu"
                    or not accelerator.is_available()):
                raise RuntimeError("Native TorchTPU runtime unavailable")
            return "torch_tpu", device
    xr = importer("torch_xla.runtime")
    if str(xr.device_type()).upper() != "TPU":
        raise RuntimeError("Requested XLA TPU is not available")
    return "xla", None


def hardware_inventory(import_module: Callable = importlib.import_module,
                       environ: dict | None = None) -> dict[str, Any]:
    """Report the current runtime, not accelerator availability on other VMs.

    Only probe XLA when a TPU runtime is advertised; importing XLA on a normal
    CPU/GPU runtime may initialize an unwanted backend. No fallback silently
    claims that TPU training has been validated.
    """
    env = os.environ if environ is None else environ
    result = {
        "torch_available": False, "cuda_available": False, "cuda_device_count": 0,
        "tpu_advertised": tpu_advertised(env),
        "tpu_available": False, "tpu_probe": "not_advertised", "tpu_backend": None,
        "preferred_runtime": "cpu", "current_trainers_support_tpu": False,
    }
    try:
        torch = import_module("torch")
        result["torch_available"] = True
        result["cuda_available"] = bool(torch.cuda.is_available())
        if result["cuda_available"]:
            result["cuda_device_count"] = int(torch.cuda.device_count())
    except (ImportError, RuntimeError, OSError) as exc:
        result["torch_probe_error"] = type(exc).__name__
    if result["tpu_advertised"] and result["torch_available"]:
        try:
            backend, _ = probe_tpu_backend(torch, import_module)
            result["tpu_available"] = True
            result["tpu_backend"] = backend
            result["tpu_probe"] = "detected"
        except (ImportError, RuntimeError, OSError, AttributeError) as exc:
            result["tpu_probe"] = type(exc).__name__
    if result["tpu_available"]:
        result["preferred_runtime"] = "tpu"
    elif result["cuda_available"]:
        result["preferred_runtime"] = "cuda"
    if not result["torch_available"] or result["tpu_available"] or (
            result["tpu_advertised"] and not result["cuda_available"]):
        result["legacy_training_device"] = None
    else:
        result["legacy_training_device"] = "cuda" if result["cuda_available"] else "cpu"
    return result


def nested_fold_partition(contract: dict, docs: list[dict], *, outer_fold: int,
                          validation_fold: int | None = None) -> dict[str, set[str]]:
    """Use one of the original nonoverlapping folds for internal validation.

    No outer-positive or outer-prediction information is used to choose the
    internal fold. Existing provisional process links stay inside their fold.
    """
    outer_train, outer_test = fold_partition(contract, docs, fold=outer_fold)
    inner_fold = (outer_fold + 1) % 5 if validation_fold is None else validation_fold
    if inner_fold == outer_fold:
        raise ValueError("Internal validation must differ from the outer holdout")
    _, inner_validation = fold_partition(contract, docs, fold=inner_fold)
    inner_train = outer_train - inner_validation
    if (not inner_train or not inner_validation or not outer_test
            or not inner_validation <= outer_train
            or inner_train & inner_validation
            or (inner_train | inner_validation) & outer_test
            or (inner_train | inner_validation) != outer_train):
        raise ValueError("Invalid nested document partition")
    return {"inner_train": inner_train, "inner_validation": inner_validation,
            "outer_train": outer_train, "outer_test": outer_test}


def experiment_matrix() -> list[dict[str, str | int]]:
    """Five encoders, two architectures, five outer folds; no training claim."""
    return [
        {"encoder": encoder, "architecture": architecture, "outer_fold": fold,
         "validation_fold": (fold + 1) % 5}
        for architecture in ("token_bilou", "span_globalpointer")
        for encoder in ENCODERS for fold in range(5)
    ]


_METRIC_KEYS = (
    "known_positive_spans", "representable_known_positive_spans",
    "exact_known_matches", "exact_representable_matches",
    "known_positives_not_recovered", "observed_exact_recall",
    "observed_exact_recall_representable", "representation_coverage",
    "predicted_unique_spans", "unadjudicated_predictions", "raw_argmax_o_rate",
)


def silver_tracking_metrics(evaluation: dict, *, prefix: str = "heldout") -> dict[str, float]:
    """Flatten only approved aggregate/per-label numbers for MLflow.

    Never serialize document IDs, text, predictions, precision, F1 or nulls.
    """
    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    values = {f"{prefix}_{k}": evaluation[k] for k in _METRIC_KEYS
              if k in evaluation and number(evaluation[k])}
    for label, row in evaluation.get("by_label", {}).items():
        if not label.startswith("ENT_") or not all(c.isalnum() or c == "_" for c in label):
            raise ValueError("Unexpected NER metric label")
        values.update({f"{prefix}_label_{label}_{k}": row[k]
                       for k in _METRIC_KEYS if k in row and number(row[k])})
    return values
