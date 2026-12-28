"""Strict YAML configuration for synthetic-only NER01/NER02/SEG01 execution.

Do not allow corpus paths, split configuration, arbitrary plugins, or remote
tracking endpoints. The only data source remains compiled synthetic fixtures.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SyntheticConfigError(ValueError):
    """A synthetic experiment configuration is invalid or unsafe."""


@dataclass(frozen=True)
class SyntheticRunConfig:
    experiment: str
    encoder: str
    mode: str
    epochs: int
    learning_rate: float
    batch_size: int
    seed: int
    device: str
    max_length: int
    stride: int
    tracking_enabled: bool
    tracking_directory: Path
    tracking_experiment_name: str
    config_sha256: str


def _section(value: Any, expected: set[str], location: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise SyntheticConfigError(
            f"{location} must contain exactly {', '.join(sorted(expected))}"
        )
    return value


def validate_synthetic_config(
    raw: Any, *, config_sha256: str = "in_memory"
) -> SyntheticRunConfig:
    """Fail closed on any unknown field or unapproved execution mode."""
    root = _section(
        raw,
        {"schema_version", "experiment", "encoder", "mode",
         "training", "window", "tracking"},
        "root",
    )
    if root["schema_version"] != "synthetic_run.v1":
        raise SyntheticConfigError("Unexpected synthetic configuration schema")
    if root["experiment"] not in ("NER01", "NER02", "SEG01"):
        raise SyntheticConfigError("Only NER01, NER02 and SEG01 synthetic experiments are allowed")
    if (type(root["encoder"]) is not str
            or not re.fullmatch(r"[a-z][a-z0-9_]{1,31}", root["encoder"])):
        raise SyntheticConfigError("Invalid encoder key")
    if root["mode"] not in ("validate", "train-synthetic"):
        raise SyntheticConfigError("Real training and arbitrary modes are prohibited")
    train = _section(
        root["training"],
        {"epochs", "learning_rate", "batch_size", "seed", "device"},
        "training",
    )
    window = _section(
        root["window"], {"max_length", "stride"}, "window",
    )
    tracking = _section(
        root["tracking"], {"enabled", "directory", "experiment_name"},
        "tracking",
    )
    if type(train["epochs"]) is not int or not 1 <= train["epochs"] <= 3:
        raise SyntheticConfigError("epochs must be between 1 and 3")
    if (type(train["learning_rate"]) not in (int, float)
            or not math.isfinite(train["learning_rate"])
            or not 0 < train["learning_rate"] <= 1e-3):
        raise SyntheticConfigError("Invalid learning_rate")
    if type(train["batch_size"]) is not int or train["batch_size"] != 1:
        raise SyntheticConfigError("Synthetic smoke supports exactly batch_size=1")
    if type(train["seed"]) is not int or not 0 <= train["seed"] <= 2**32 - 1:
        raise SyntheticConfigError("seed must be a nonnegative 32-bit integer")
    if train["device"] not in ("cpu", "cuda"):
        raise SyntheticConfigError("Only cpu/cuda devices are supported")
    if (type(window["max_length"]) is not int
            or not 16 <= window["max_length"] <= 512
            or type(window["stride"]) is not int
            or not 0 <= window["stride"] < window["max_length"] - 2):
        raise SyntheticConfigError("Invalid window length/stride for two special tokens")
    if type(tracking["enabled"]) is not bool:
        raise SyntheticConfigError("tracking.enabled must be boolean")
    if (type(tracking["experiment_name"]) is not str or
            not re.fullmatch(
                r"legal-nlp-synthetic-[A-Za-z0-9_-]{1,48}",
                tracking["experiment_name"],
            )):
        raise SyntheticConfigError("Experiment tracking name must be synthetic")
    if type(tracking["directory"]) is not str:
        raise SyntheticConfigError("Local tracking directory must be a string")
    directory = Path(tracking["directory"]).resolve()
    allowed = Path("data/processed").resolve()
    if directory == allowed or not directory.is_relative_to(allowed):
        raise SyntheticConfigError("Tracking must be inside ignored data/processed/")
    return SyntheticRunConfig(
        experiment=root["experiment"],
        encoder=root["encoder"],
        mode=root["mode"],
        epochs=train["epochs"],
        learning_rate=float(train["learning_rate"]),
        batch_size=train["batch_size"],
        seed=train["seed"],
        device=train["device"],
        max_length=window["max_length"],
        stride=window["stride"],
        tracking_enabled=tracking["enabled"],
        tracking_directory=directory,
        tracking_experiment_name=tracking["experiment_name"],
        config_sha256=config_sha256,
    )


def load_synthetic_yaml(path: Path | str) -> SyntheticRunConfig:
    """Parse YAML safely and only then apply the strict synthetic contract."""
    config = Path(path)
    if config.suffix.lower() not in {".yaml", ".yml"}:
        raise SyntheticConfigError("Synthetic run config must be YAML")
    raw_bytes = config.read_bytes()
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "Install PyYAML: python -m pip install -e '.[run-config]'"
        ) from exc
    try:
        content = yaml.safe_load(raw_bytes.decode("utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise SyntheticConfigError("Malformed YAML configuration") from exc
    return validate_synthetic_config(
        content, config_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def config_summary(run: SyntheticRunConfig) -> dict[str, Any]:
    """Pure report metadata; no source texts, tokens, credentials or weights."""
    return {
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
        "synthetic_only": True,
        "training_ready": False,
    }
