"""Conventional, resumable AdamW schedule and microbatch accumulation.

Separate from silver supervision: no changes to the token or span losses.
Schedules count optimizer updates, not microbatches; the incomplete last
accumulation group is divided by its actual size. Checkpoints are epoch-boundary.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .phase2_ner_a_train import _require

OPTIMIZER_POLICY = "bertimbau_adamw_schedule_accum_v1"


@dataclass(frozen=True)
class UpdatePlan:
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    lr_scheduler_type: str
    gradient_accumulation_steps: int
    batch_size: int
    microbatches_per_epoch: int
    epochs: int

    def __post_init__(self):
        _require(math.isfinite(self.learning_rate) and self.learning_rate > 0
                 and math.isfinite(self.weight_decay) and self.weight_decay >= 0
                 and math.isfinite(self.warmup_ratio) and 0 <= self.warmup_ratio < 1
                 and self.lr_scheduler_type in {"constant", "linear", "cosine"}
                 and all(type(x) is int and x >= 1 for x in (
                     self.gradient_accumulation_steps, self.batch_size,
                     self.microbatches_per_epoch, self.epochs)), "Invalid optimizer plan")

    @property
    def updates_per_epoch(self):
        return math.ceil(self.microbatches_per_epoch / self.gradient_accumulation_steps)

    @property
    def total_updates(self):
        return self.updates_per_epoch * self.epochs

    @property
    def warmup_updates(self):
        return min(self.total_updates, math.ceil(self.total_updates * self.warmup_ratio))

    def rate(self, update_index):
        """LR used for a zero-based optimizer update; decay reaches zero after the horizon."""
        _require(type(update_index) is int and 0 <= update_index < self.total_updates,
                 "Update index outside schedule")
        warm = self.warmup_updates
        if update_index < warm:
            # Positive first update; avoids a wasted zero-LR step in tiny smokes.
            factor = (update_index + 1) / warm
        elif self.lr_scheduler_type == "constant":
            factor = 1.
        else:
            progress = (update_index - warm) / max(1, self.total_updates - warm)
            factor = (1. - progress if self.lr_scheduler_type == "linear"
                      else .5 * (1. + math.cos(math.pi * progress)))
        return self.learning_rate * factor

    def record(self):
        return {**asdict(self), "optimizer_policy": OPTIMIZER_POLICY,
                "updates_per_epoch": self.updates_per_epoch,
                "total_updates": self.total_updates, "warmup_updates": self.warmup_updates,
                "nominal_effective_batch_size": self.batch_size * self.gradient_accumulation_steps}


class AccumulatedUpdates:
    """AdamW updates with a pure step-index schedule; resumable at epoch boundaries."""

    def __init__(self, runtime, model, optimizer, plan):
        _require(runtime.kind in {"cpu", "cuda"} and not runtime.fixed_shapes,
                 "Extended optimizer supports dynamic CUDA/CPU only")
        self.runtime, self.model, self.optimizer, self.plan = runtime, model, optimizer, plan
        self.completed = 0
        self._epoch = None
        self._micro = 0

    def begin_epoch(self, epoch):
        _require(self._epoch is None and 1 <= epoch <= self.plan.epochs
                 and self.completed == (epoch - 1) * self.plan.updates_per_epoch,
                 "Optimizer updates not aligned with epoch")
        self._epoch, self._micro = epoch, 0
        self._start = self.completed

    def backward(self, loss):
        p = self.plan
        _require(self._epoch is not None and self._micro < p.microbatches_per_epoch,
                 "Microbatch outside active epoch")
        pos = self._micro % p.gradient_accumulation_steps
        group_size = min(p.gradient_accumulation_steps, p.microbatches_per_epoch - self._micro + pos)
        if pos == 0:
            self.optimizer.zero_grad(set_to_none=True)
        (loss / group_size).backward()
        self._micro += 1
        if pos + 1 == group_size:
            lr = p.rate(self.completed)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.runtime.torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.runtime.optimizer_step(self.optimizer)
            self.completed += 1

    def finish_epoch(self, elapsed):
        p = self.plan
        _require(self._epoch is not None and self._micro == p.microbatches_per_epoch
                 and self.completed - self._start == p.updates_per_epoch,
                 "Incomplete optimizer epoch")
        self._epoch = None
        return {"train_steps": p.updates_per_epoch, "microbatch_steps": self._micro,
                "optimizer_updates_completed": self.completed,
                "scheduled_total_updates": p.total_updates, "warmup_updates": p.warmup_updates,
                "learning_rate_start": p.rate(self._start),
                "learning_rate_end": p.rate(self.completed - 1),
                "nominal_effective_batch_size": p.batch_size * p.gradient_accumulation_steps,
                "seconds_per_optimizer_step": elapsed / p.updates_per_epoch}

    def state_dict(self):
        _require(self._epoch is None, "Checkpoint only at complete epoch boundary")
        return {"plan": self.plan.record(), "completed": self.completed}

    def load_state_dict(self, state, *, epochs_completed):
        _require(self._epoch is None and state["plan"] == self.plan.record()
                 and type(state["completed"]) is int
                 and 0 <= epochs_completed <= self.plan.epochs
                 and state["completed"] == epochs_completed * self.plan.updates_per_epoch,
                 "Optimizer schedule checkpoint mismatch")
        self.completed = state["completed"]
        if self.completed:
            expected_lr = self.plan.rate(self.completed - 1)
            _require(all(math.isclose(group["lr"], expected_lr, rel_tol=1e-12, abs_tol=0.)
                         for group in self.optimizer.param_groups), "Restored LR does not match schedule")
