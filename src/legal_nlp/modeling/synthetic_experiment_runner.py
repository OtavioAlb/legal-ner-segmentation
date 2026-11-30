"""Strict synthetic-only YAML runner with optional local MLflow tracking.

No real dataset paths, tracking servers, model serialization, or gold promotion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .synthetic_baseline import (
    _registered_checkpoint, train_synthetic_smoke, validate_offline,
)
from .synthetic_run_config import (
    SyntheticRunConfig, config_summary, load_synthetic_yaml,
)


def _tracking_metrics(result: dict[str, Any]) -> dict[str, float]:
    """Flatten a known safe subset of aggregate synthetic metrics only."""
    metrics: dict[str, float] = {}
    for i, value in enumerate(result.get("epoch_train_loss", []), start=1):
        metrics[f"epoch_{i}_train_loss"] = float(value)
    scores = result.get("evaluation") or result.get("oracle_geometry_scores")
    if scores is not None:
        for key in ("precision", "recall", "f1"):
            metrics[f"synthetic_{key}"] = float(scores["micro"][key])
        metrics["synthetic_gold_count"] = float(scores["gold_count"])
        metrics["synthetic_predicted_count"] = float(scores["predicted_count"])
    return metrics


def synthetic_sqlite_uri(run: SyntheticRunConfig) -> str:
    """Platform-correct SQLAlchemy SQLite URL; never use legacy FileStore."""
    directory = run.tracking_directory.resolve()
    allowed = Path("data/processed").resolve()
    if directory == allowed or not directory.is_relative_to(allowed):
        raise ValueError("Tracking path must be a subdirectory of data/processed")
    # On Windows: sqlite:///C:/Users/.../mlflow.db
    # On POSIX:   sqlite:////home/.../mlflow.db
    return f"sqlite:///{(directory / 'mlflow.db').as_posix()}"


def initialize_synthetic_mlflow(run: SyntheticRunConfig) -> Any:
    """Open SQLite and create the experiment BEFORE expensive model training."""
    if not run.tracking_enabled:
        return None
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow is optional: install with .[experiment-tracking]") from exc
    tracking_uri = synthetic_sqlite_uri(run)
    run.tracking_directory.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    # Opening the experiment checks backend compatibility and initializes
    # the database before any HF forward/backward pass can run.
    mlflow.set_experiment(run.tracking_experiment_name)
    return mlflow


def log_synthetic_mlflow(
    run: SyntheticRunConfig, report: dict[str, Any],
    *, mlflow_client: Any = None,
) -> None:
    """Record only aggregate synthetic metadata in an isolated SQLite store."""
    if not run.tracking_enabled:
        return
    mlflow = mlflow_client if mlflow_client is not None else initialize_synthetic_mlflow(run)
    with mlflow.start_run(
        run_name=f"{run.experiment}-{run.encoder}-{run.mode}",
        tags={
            "synthetic_only": "true",
            "training_ready": "false",
            "source": "compiled_fixtures_only",
            "gold_approval": "false",
        },
    ):
        mlflow.log_params({
            "experiment": run.experiment,
            "encoder": run.encoder,
            "mode": run.mode,
            "epochs": run.epochs,
            "learning_rate": run.learning_rate,
            "batch_size": run.batch_size,
            "seed": run.seed,
            "device": run.device,
            "max_length": run.max_length,
            "stride": run.stride,
            "config_sha256": run.config_sha256,
        })
        for name, value in _tracking_metrics(report).items():
            mlflow.log_metric(name, value)
        # Deliberately do not log model, weights, documents, or artifacts.


def execute_synthetic_run(
    run: SyntheticRunConfig,
    *,
    config_path: Path,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Check registry, run compiled fixtures, optionally log local aggregates."""
    checkpoint = _registered_checkpoint(config_path, run.experiment, run.encoder)
    # Fail before loading a model if MLflow/SQLite is missing or incompatible.
    mlflow_client = initialize_synthetic_mlflow(run)
    if run.mode == "validate":
        if allow_download:
            raise ValueError("Offline validation does not download checkpoints")
        report = validate_offline(
            run.experiment, max_length=run.max_length, stride=run.stride,
        )
    elif run.mode == "train-synthetic":
        report = train_synthetic_smoke(
            run.experiment, run.encoder, config=config_path,
            allow_download=allow_download, epochs=run.epochs,
            learning_rate=run.learning_rate, seed=run.seed, device=run.device,
            max_length=run.max_length, stride=run.stride,
        )
    else:
        raise ValueError("Real training mode is prohibited")
    if not report.get("synthetic_only") or report.get("training_ready") is not False:
        raise ValueError("Runner refused a report without synthetic provenance")
    report["run_config"] = config_summary(run)
    report["registered_checkpoint"] = checkpoint
    log_synthetic_mlflow(run, report, mlflow_client=mlflow_client)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument(
        "--registry", type=Path,
        default=Path("configs/model_experiments.v1.json"),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    target = args.output.resolve()
    if (target.suffix.lower() != ".json"
            or not target.is_relative_to(Path("data/processed").resolve())
            or not target.parent.is_dir()):
        raise ValueError("Output must be an existing-parent JSON under data/processed/")
    # No overwrite: fail before any model loading or tracking side effect.
    if target.exists():
        raise FileExistsError(str(target))
    run = load_synthetic_yaml(args.run_config)
    report = execute_synthetic_run(
        run, config_path=args.registry, allow_download=args.allow_download,
    )
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({
        "experiment": run.experiment,
        "encoder": run.encoder,
        "mode": run.mode,
        "synthetic_only": True,
        "training_ready": False,
        "output": str(target),
        "metrics": _tracking_metrics(report),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
