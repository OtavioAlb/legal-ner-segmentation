"""Single-device execution backend; no automatic allocation of Colab hardware.

Hardware preference is TPU > CUDA > CPU. On a TPU session, a failed TPU backend
initialization is an error, not an implicit CPU training run. Importing this
module does not import torch or initialize any accelerator.
"""
from __future__ import annotations

import importlib
import os
import random
from dataclasses import dataclass
from typing import Any, Callable

from .phase2_ner_experiment_support import probe_tpu_backend, tpu_advertised

RUNTIMES = ("auto", "tpu", "cuda", "cpu")
TPU_BACKENDS = ("auto", "torch_tpu", "xla")


@dataclass(frozen=True)
class Runtime:
    kind: str
    torch: Any
    device: Any
    synchronize: Callable[[], None]
    backend: str = "torch"
    force_fixed_shapes: bool = False

    @property
    def fixed_shapes(self) -> bool:
        return self.kind == "tpu" or self.force_fixed_shapes

    def seed(self, seed: int) -> None:
        random.seed(seed)
        self.torch.manual_seed(seed)
        if self.kind == "cuda":
            self.torch.cuda.manual_seed_all(seed)

    def optimizer_step(self, optimizer) -> None:
        # Single device: no distributed gradient reduction is required.
        optimizer.step()
        if self.fixed_shapes:
            self.synchronize()


def select_runtime(requested="auto", *, tpu_backend="auto", importer=importlib.import_module,
                   environ=None) -> Runtime:
    """Select and initialize one device; never intercept errors during training."""
    if requested not in RUNTIMES or tpu_backend not in TPU_BACKENDS:
        raise ValueError("Unknown runtime or TPU backend")
    env = os.environ if environ is None else environ
    torch = importer("torch")
    if requested == "auto":
        requested = ("tpu" if tpu_advertised(env) else
                     "cuda" if torch.cuda.is_available() else "cpu")
    if requested == "tpu":
        # A broken native install is not a reason to initialize a second TPU
        # backend in the same process, or to silently run CPU training.
        backend, device = probe_tpu_backend(torch, importer, requested=tpu_backend)
        if backend == "torch_tpu":
            return Runtime("tpu", torch, device,
                           lambda: torch.accelerator.synchronize(), backend)
        xr = importer("torch_xla.runtime")
        if hasattr(xr, "is_spmd") and xr.is_spmd():
            raise RuntimeError("Single-device backend does not support SPMD")
        xla = importer("torch_xla")
        device = xla.device()
        if getattr(device, "type", None) != "xla":
            raise RuntimeError("XLA did not return an XLA device")
        return Runtime("tpu", torch, device, lambda: xla.sync(wait=True), backend)
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is not available")
        device = torch.device("cuda:0")
        return Runtime("cuda", torch, device, lambda: torch.cuda.synchronize(device))
    return Runtime("cpu", torch, torch.device("cpu"), lambda: None)


def pad_window(ids, mask, *, pad_id, length):
    """Pad model input without modifying the original sequence or its mask."""
    if not len(ids) == len(mask) or not 0 < len(ids) <= length:
        raise ValueError("Invalid fixed-shape window")
    size = length - len(ids)
    return list(ids) + [pad_id] * size, list(mask) + [0] * size


def pad_token_batch(collated, *, pad_id, length, batch_size, ignore_index=-100):
    """Dummy rows have one attended token, no targets, and exactly zero loss mass."""
    size = len(collated["input_ids"])
    result = {key: [] for key in ("input_ids", "attention_mask", "targets", "weights")}
    if not 0 < size <= batch_size or any(len(collated[key]) != size for key in result):
        raise ValueError("Invalid fixed token batch")
    for ids, mask, targets, weights in zip(*(collated[key] for key in result)):
        if not len(ids) == len(mask) == len(targets) == len(weights):
            raise ValueError("Token batch dimensions differ")
        i, m = pad_window(ids, mask, pad_id=pad_id, length=length)
        size = length - len(ids)
        for key, row in zip(result, (i, m, list(targets) + [ignore_index] * size,
                                     list(weights) + [0.] * size)):
            result[key].append(row)
    # Copy an actual attended token into dummy input instead of an all-masked row.
    dummy = [result["input_ids"][0][0]] + [pad_id] * (length - 1)
    while len(result["input_ids"]) < batch_size:
        result["input_ids"].append(list(dummy))
        result["attention_mask"].append([1] + [0] * (length - 1))
        result["targets"].append([ignore_index] * length)
        result["weights"].append([0.] * length)
    return result


def pad_indices(rows, *, capacity, columns):
    """Pad sparse target indices with a mask; zero indices are valid gathers."""
    if capacity < max(1, len(rows)) or any(len(row) != columns for row in rows):
        raise ValueError("Invalid sparse-target capacity")
    return ([list(row) for row in rows] + [[0] * columns for _ in range(capacity - len(rows))],
            [1.] * len(rows) + [0.] * (capacity - len(rows)))
