"""Dependency-light selection policy and crash-safe local HPO state."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingBudget:
    max_epochs: int = 40
    min_epochs: int = 8
    eval_every: int = 2
    patience: int = 5
    seed: int = 42
    prediction_ratio_budget: float = 3.0

    def __post_init__(self):
        if not (1 <= self.min_epochs <= self.max_epochs <= 40
                and 1 <= self.eval_every <= self.max_epochs
                and 1 <= self.patience and self.seed >= 0
                and math.isfinite(self.prediction_ratio_budget)
                and self.prediction_ratio_budget > 0):
            raise ValueError("Invalid training/validation budget")

    def should_validate(self, epoch):
        return epoch % self.eval_every == 0 or epoch == self.max_epochs

    def record(self):
        return asdict(self)


def validation_objective(report, *, prediction_ratio_budget=3.0):
    """Exploratory utility, NOT precision, F1, or an estimate of true negatives.

    Micro recall receives 75%, macro over positively supported labels 25%.
    Above the soft prediction-count budget (default 3 predictions per known
    positive), scale utility by budget / actual ratio. This limits trivial
    recall gains by proposing every possible span. Unknown predictions are
    still unknown; this is an engineering constraint, not ground truth.
    """
    known = report["known_positive_spans"]
    hits = report["exact_known_matches"]
    predictions = report["predicted_unique_spans"]
    if not (type(known) is int and type(hits) is int and type(predictions) is int
            and 0 < known and 0 <= hits <= min(known, predictions)):
        raise ValueError("Invalid validation inventory")
    rows = [r for r in report["by_label"].values() if r["known_positive_spans"] > 0]
    if (not rows or sum(r["known_positive_spans"] for r in rows) != known
            or sum(r["exact_known_matches"] for r in rows) != hits
            or any(not 0 <= r["exact_known_matches"] <= r["known_positive_spans"] for r in rows)):
        raise ValueError("Invalid per-label validation inventory")
    micro = hits / known
    macro = sum(r["exact_known_matches"] / r["known_positive_spans"] for r in rows) / len(rows)
    ratio = predictions / known
    penalty = min(1., prediction_ratio_budget / ratio) if ratio else 1.
    return {"selection_utility": (.75 * micro + .25 * macro) * penalty,
            "selection_micro_observed_recall": micro, "selection_macro_observed_recall": macro,
            "selection_prediction_ratio": ratio, "selection_volume_factor": penalty}


def initial_state():
    return {"epochs_completed": 0, "best_epoch": None, "best_score": None,
            "checks_without_improvement": 0, "history": [], "finished": False}


def record_epoch(state, *, epoch, train, validation, budget, runtime, refit=False):
    """Update only after a completed epoch. Ties favor the earliest epoch."""
    if state["finished"] or epoch != state["epochs_completed"] + 1:
        raise ValueError("Nonconsecutive or completed epoch")
    if epoch > budget.max_epochs or train["epoch"] != epoch:
        raise ValueError("Epoch budget/accounting mismatch")
    if refit:
        if validation is not None:
            raise ValueError("Refit may not use validation or outer evaluation")
    elif (validation is not None) != budget.should_validate(epoch):
        raise ValueError("Validation schedule mismatch")
    row = {"epoch": epoch, "training": train, "runtime": runtime}
    if validation is not None:
        score = validation_objective(validation, prediction_ratio_budget=budget.prediction_ratio_budget)
        row["validation"] = validation
        row["objective"] = score
        utility = score["selection_utility"]
        if state["best_score"] is None or utility > state["best_score"] + 1e-10:
            state["best_score"], state["best_epoch"] = utility, epoch
            state["checks_without_improvement"] = 0
        else:
            state["checks_without_improvement"] += 1
    state["epochs_completed"] = epoch
    state["history"].append(row)
    state["finished"] = (epoch == budget.max_epochs or (
        not refit and validation is not None and epoch >= budget.min_epochs
        and state["checks_without_improvement"] >= budget.patience))
    return row


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def atomic_file(path):
    """Same-directory temporary file, fsync, and atomic replace on local disks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, value):
    with atomic_file(path) as stream:
        stream.write((json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                                 allow_nan=False) + "\n").encode("utf-8"))


def immutable_json(path, value):
    if Path(path).exists():
        if read_json(path) != value:
            raise ValueError(f"Resume metadata mismatch: {Path(path).name}; choose a new study group")
    else:
        write_json(path, value)


@contextmanager
def single_writer(root, *, recover_lock=False):
    """Protect one study group from concurrent local/Colab writers.

    A hard stop leaves a lock. Remove it only through explicit recovery after
    verifying that the old process/session has stopped.
    """
    lock = Path(root) / ".writer.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    if recover_lock and lock.exists():
        lock.unlink()
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError("Study group already locked; stop other writer before --recover-lock") from exc
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)
