"""Synthetic YAML and MLflow guards, tested without optional dependencies."""
from __future__ import annotations

import dataclasses
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from legal_nlp.modeling.synthetic_experiment_runner import (
    _tracking_metrics, execute_synthetic_run, log_synthetic_mlflow,
    synthetic_sqlite_uri, initialize_synthetic_mlflow,
)
from legal_nlp.modeling.synthetic_run_config import (
    SyntheticConfigError, validate_synthetic_config,
)


def config_dict():
    return {
        "schema_version": "synthetic_run.v1",
        "experiment": "NER01",
        "encoder": "bertimbau",
        "mode": "validate",
        "training": {
            "epochs": 1, "learning_rate": 2e-5,
            "batch_size": 1, "seed": 42, "device": "cpu",
        },
        "window": {"max_length": 32, "stride": 6},
        "tracking": {
            "enabled": False,
            "directory": "data/processed/synthetic_mlruns",
            "experiment_name": "legal-nlp-synthetic-test",
        },
    }


def registry(tmp_path: Path) -> Path:
    data = {
        "status": "design_only", "training_ready": False,
        "experiments": [
            {"id": "NER01", "family": "token_BILOU", "encoder_keys": ["bertimbau"]},
        ],
        "encoder_benchmark": {
            "encoders": [{"key": "bertimbau", "checkpoint": "synthetic/bertimbau"}],
        },
    }
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_runner_offline_fixtures_without_tracking(tmp_path):
    cfg = validate_synthetic_config(config_dict())
    result = execute_synthetic_run(cfg, config_path=registry(tmp_path))
    assert result["training_ready"] is False
    assert result["synthetic_only"] is True
    assert result["actual_training_performed"] is False
    assert result["oracle_geometry_scores"]["micro"]["f1"] == 1
    assert result["run_config"]["seed"] == 42
    assert result["registered_checkpoint"] == "synthetic/bertimbau"


@pytest.mark.parametrize("section,key,value", [
    ("training", "epochs", 0),
    ("training", "batch_size", 2),
    ("training", "learning_rate", float("nan")),
    ("training", "seed", -5),
    ("training", "device", "remote"),
    ("window", "max_length", 12),
    ("window", "stride", 40),
    ("tracking", "directory", "../out"),
    ("tracking", "experiment_name", "external_project"),
    ("tracking", "enabled", "yes"),
])
def test_invalid_yaml_fields_fail_closed(section, key, value):
    raw = config_dict()
    raw[section][key] = value
    with pytest.raises(SyntheticConfigError):
        validate_synthetic_config(raw)


def test_unknown_keys_and_real_training_mode_fail_closed():
    raw = config_dict()
    raw["dataset_path"] = "data/raw/phase_2"
    with pytest.raises(SyntheticConfigError):
        validate_synthetic_config(raw)
    raw = config_dict()
    raw["mode"] = "train"
    with pytest.raises(SyntheticConfigError):
        validate_synthetic_config(raw)


def test_tracking_is_disabled_by_default(tmp_path, monkeypatch):
    cfg = validate_synthetic_config(config_dict())
    monkeypatch.setitem(sys.modules, "mlflow", None)
    assert log_synthetic_mlflow(cfg, {"epoch_train_loss": [1.0]}) is None


def test_tracking_logs_only_aggregate_metrics_locally(tmp_path, monkeypatch):
    raw = config_dict()
    raw["tracking"]["enabled"] = True
    raw["tracking"]["directory"] = "data/processed/test_tracking_synthetic_v1"
    cfg = validate_synthetic_config(raw)
    calls = []
    @contextmanager
    def fake_run(**kwargs):
        calls.append(("run", kwargs))
        yield
    fake = SimpleNamespace(
        set_tracking_uri=lambda uri: calls.append(("uri", uri)),
        set_experiment=lambda name: calls.append(("experiment", name)),
        start_run=fake_run,
        log_params=lambda params: calls.append(("params", params)),
        log_metric=lambda name, value: calls.append(("metric", name, value)),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    log_synthetic_mlflow(
        cfg, {"epoch_train_loss": [2.0, 1.0], "evaluation": {
            "micro": {"precision": 0.5, "recall": 0.25, "f1": 1 / 3},
            "gold_count": 2, "predicted_count": 1,
        }},
    )
    assert calls[0][0] == "uri"
    assert calls[0][1].startswith("sqlite:///")
    assert calls[0][1].endswith("/mlflow.db")
    assert calls[1] == ("experiment", "legal-nlp-synthetic-test")
    assert ("metric", "epoch_1_train_loss", 2.0) in calls
    assert ("metric", "synthetic_f1", 1 / 3) in calls
    assert next(v for k, v in calls if k == "params")["seed"] == 42
    assert all("source_text" not in repr(item) for item in calls)


def test_training_mode_registry_is_restricted(tmp_path):
    raw = config_dict()
    raw["mode"] = "train-synthetic"
    cfg = validate_synthetic_config(raw)
    with pytest.raises(ValueError, match="registered"):
        execute_synthetic_run(
            dataclasses.replace(cfg, encoder="norberto"),
            config_path=registry(tmp_path),
        )


def test_only_synthetic_metrics_are_flattened():
    result = {"epoch_train_loss": [1.23], "evaluation": {
        "micro": {"f1": 0.2, "precision": 0.3, "recall": 0.4},
        "gold_count": 1, "predicted_count": 2,
    }}
    metrics = _tracking_metrics(result)
    assert metrics["epoch_1_train_loss"] == 1.23
    assert metrics["synthetic_f1"] == 0.2
    assert "raw_text" not in metrics


def test_sqlite_uri_local_and_cross_platform_format():
    cfg = validate_synthetic_config(config_dict())
    uri = synthetic_sqlite_uri(cfg)
    assert uri.startswith("sqlite:///")
    assert uri.endswith("/mlflow.db")
    assert "file:" not in uri
    assert "\\\\" not in uri


def test_mlflow_initialization_precedes_training(tmp_path, monkeypatch):
    raw = config_dict()
    raw["tracking"]["enabled"] = True
    raw["tracking"]["directory"] = "data/processed/mlflow_preflight_synthetic"
    cfg = validate_synthetic_config(raw)
    calls = []
    fake = SimpleNamespace(
        set_tracking_uri=lambda uri: calls.append(("uri", uri)),
        set_experiment=lambda name: calls.append(("experiment", name)),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    monkeypatch.setattr(
        "legal_nlp.modeling.synthetic_experiment_runner.train_synthetic_smoke",
        lambda *args, **kwargs: pytest.fail("Training executed despite failed MLflow"),
    )
    def reject_experiment(name):
        raise RuntimeError("backend unavailable")
    fake.set_experiment = reject_experiment
    # Registry is inspected first, and invalid backend stops before any train.
    raw["mode"] = "train-synthetic"
    cfg = validate_synthetic_config(raw)
    with pytest.raises(RuntimeError, match="backend unavailable"):
        execute_synthetic_run(cfg, config_path=registry(tmp_path))
    assert calls and calls[0][0] == "uri"


def test_no_tracking_mode_never_attempts_mlflow_import(monkeypatch):
    cfg = validate_synthetic_config(config_dict())
    monkeypatch.setitem(sys.modules, "mlflow", None)
    assert initialize_synthetic_mlflow(cfg) is None


def test_ner02_synthetic_yaml_accepts_registered_experiment():
    raw = config_dict()
    raw["experiment"] = "NER02"
    raw["encoder"] = "robertalexpt"
    cfg = validate_synthetic_config(raw)
    assert cfg.experiment == "NER02"
    assert cfg.encoder == "robertalexpt"
    assert cfg.mode == "validate"


def test_ner02_rejects_real_corpus_mode():
    raw = config_dict()
    raw["experiment"] = "NER02"
    raw["mode"] = "train-real"
    with pytest.raises(SyntheticConfigError):
        validate_synthetic_config(raw)
