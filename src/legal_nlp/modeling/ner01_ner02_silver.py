"""Explicit opt-in exploratory silver NER token training; NOT a gold benchmark.

No human annotation review required. Known positives remain immutable, all
overlapping positive spans are protected from pseudo-negative supervision.
Pseudo O outside known spans is an assumption about incomplete annotation.
Only a limited model smoke is supported; no model export or test F1.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import (
    decode_bilou, encode_windows, load_fast_tokenizer, tokenize_document,
)
from .ner03_span_probe import _geometry
from .provisional_preflight import assess_provisional_corpus
from .synthetic_baseline import _registered_checkpoint
from .token_alignment import AlignmentError, Span, project_bilou, plan_windows

IGNORE_INDEX = -100


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def silver_document_targets(
    tokenizer: Any, document_id: str, text: str,
    ner_rows: list[dict], overlap_ids: set[str], *,
    max_length: int = 512, stride: int = 128,
    o_buffer_tokens: int = 3, max_pseudo_o_per_window: int = 32,
    use_pseudo_o: bool = False,
) -> tuple[list[Any], list[list[str | None]], dict[str, int]]:
    """Return window targets in memory, with unknown represented by None.

    Each O is explicitly heuristic; no O is ever constructed when
    use_pseudo_o=False. Even where O is enabled, no token intersecting ANY
    known positive span or within its safety buffer can become negative.
    """
    _require(type(o_buffer_tokens) is int and o_buffer_tokens >= 0
             and type(max_pseudo_o_per_window) is int
             and max_pseudo_o_per_window >= 0,
             "Invalid pseudo-negative bounds")
    doc = tokenize_document(tokenizer, document_id, text)
    windows = encode_windows(
        tokenizer, doc, max_length=max_length, stride=stride,
    )
    n = len(doc.input_ids)
    occupied = set()
    seen = set()
    for a in ner_rows:
        _require(a.get("document_id") == document_id and a.get("task") == "NER"
                 and a.get("label", "").startswith("ENT_")
                 and a.get("region_id") not in seen
                 and type(a.get("start")) is int and type(a.get("end")) is int
                 and 0 <= a["start"] < a["end"] <= len(text),
                 "Malformed NER source annotation")
        seen.add(a["region_id"])
        for i, (begin, finish) in enumerate(doc.offsets):
            if begin < a["end"] and a["start"] < finish:
                occupied.add(i)
    _require(overlap_ids.issubset(seen), "Unknown overlap references")
    protected = set()
    for idx in occupied:
        protected.update(range(max(0, idx-o_buffer_tokens),
                               min(n, idx+o_buffer_tokens+1)))

    spans = {}
    discarded = Counter()
    for a in ner_rows:
        rid = a["region_id"]
        if rid in overlap_ids:
            discarded["overlap"] += 1
            continue
        interval, reason = _geometry(text, doc.offsets, a["start"], a["end"])
        if interval is None:
            discarded["nonexact_boundary"] += 1
            continue
        if not any(w.token_start <= interval[0] and interval[1] <= w.token_end
                   for w in windows):
            discarded["window"] += 1
            continue
        span = Span(document_id, "NER", a["label"], a["start"], a["end"])
        try:
            tags = project_bilou(text, document_id, "NER", [span], doc.offsets)
            if decode_bilou(doc, "NER", tags, source_text=text) != [span]:
                discarded["roundtrip"] += 1
                continue
        except (AlignmentError, ValueError):
            discarded["roundtrip"] += 1
            continue
        spans[rid] = {i: tag for i, tag in enumerate(tags) if tag != "O"}

    touching: dict[int, list[str]] = defaultdict(list)
    for rid, tags in spans.items():
        for idx in tags:
            touching[idx].append(rid)
    colliding_ids = {rid for ids in touching.values()
                     if len(ids) > 1 for rid in ids}
    for rid in colliding_ids:
        spans.pop(rid)
        discarded["token_collision"] += 1
    positive_tags: list[str | None] = [None] * n
    for positions in spans.values():
        for i, tag in positions.items():
            _require(positive_tags[i] is None and i in occupied,
                     "Projected positives disagree with original annotations")
            positive_tags[i] = tag

    windows_targets = []
    totals = Counter({
        "source_positive_spans": len(ner_rows),
        "candidate_positive_spans": len(spans),
        "discarded_positive_spans": len(ner_rows) - len(spans),
        "all_known_positive_subtokens": len(occupied),
        "protected_subtokens": len(protected),
        "document_subtokens": n,
        "windows": len(windows),
    })
    totals.update({"discarded_" + k: v for k, v in discarded.items()})
    for window in windows:
        positive = []
        negative_candidates = []
        for pos, (idx, owns) in enumerate(zip(
            window.global_token_indices, window.loss_mask
        )):
            if idx is not None and owns and positive_tags[idx] is not None:
                positive.append((pos, positive_tags[idx]))
            if idx is not None and owns and idx not in protected:
                negative_candidates.append(pos)
        local = [None] * len(window.input_ids)
        for pos, tag in positive:
            local[pos] = tag
        # Deterministic, bounded pseudo-negatives spread through each window.
        if use_pseudo_o and max_pseudo_o_per_window:
            quota = min(max_pseudo_o_per_window, len(negative_candidates))
            picks = ([negative_candidates[i * len(negative_candidates) // quota]
                     for i in range(quota)] if quota else [])
            for pos in picks:
                _require(local[pos] is None, "Heuristic O replaced positive")
                local[pos] = "O"
            totals["heuristic_pseudo_o_subtokens"] += len(picks)
        totals["positive_supervised_subtokens"] += len(positive)
        totals["unknown_window_slots"] += sum(t is None for t in local)
        windows_targets.append(local)
    _require(totals["positive_supervised_subtokens"] ==
             sum(x is not None for x in positive_tags),
             "Window ownership lost positive supervision")
    if not use_pseudo_o:
        _require(totals["heuristic_pseudo_o_subtokens"] == 0,
                 "Unexpected O labels")
    return windows, windows_targets, dict(sorted(totals.items()))


def exploratory_run(
    snapshot: Path, registry: Path, *,
    experiment: str, encoder: str,
    allow_weak_negatives: bool = False,
    perform_training: bool = False, allow_download: bool = False,
    max_train_windows: int = 8, max_length: int = 512,
    stride: int = 128, seed: int = 42,
    o_buffer_tokens: int = 3, max_pseudo_o_per_window: int = 32,
    learning_rate: float = 2e-5,
    device: str = "cpu",
) -> dict[str, Any]:
    """No split, no evaluation, no gold; limited Phase-2 training smoke."""
    _require(experiment in {"NER01", "NER02"}, "NER01/02 only")
    _require(type(max_train_windows) is int and 1 <= max_train_windows <= 32,
             "At most 32 training windows in exploratory smoke")
    _require(device in {"cpu", "cuda"} and 0 < learning_rate <= 1e-3,
             "Invalid exploratory training settings")
    _require(not perform_training or allow_weak_negatives,
             "Training needs explicit acknowledgement of weak O assumptions")
    _require(not allow_weak_negatives or perform_training,
             "Weak O generation is allowed only during explicit training")
    source = snapshot.resolve()
    report = assess_provisional_corpus(source)
    checkpoint = _registered_checkpoint(registry, experiment, encoder)
    tokenizer = load_fast_tokenizer(checkpoint, allow_download=allow_download)
    annotations = read_jsonl(source / "annotations.jsonl")
    rows_by_doc = defaultdict(list)
    for row in annotations:
        if row["task"] == "NER":
            rows_by_doc[row["document_id"]].append(row)
    overlap_ids = defaultdict(set)
    for row in report["overlap_rows"]:
        if row["task"] == "NER":
            overlap_ids[row["document_id"]].update((
                row["left_region_id"], row["right_region_id"],
            ))
    docs = sorted(
        (d for d in read_jsonl(source / "documents.jsonl")
         if d["phase"] == "phase_2"),
        key=lambda d: d["document_id"],
    )
    _require(len(docs) == 35, "Unexpected Phase-2 inventory")
    labels = [x for x in json.loads(
        (source / "effective_labels.json").read_text(encoding="utf-8")
    )["labels"] if x.startswith("ENT_")]
    _require(len(labels) == 54 and len(set(labels)) == 54,
             "Effective label inventory disagrees")
    vocab = ["O"] + [
        prefix + "-" + label for label in sorted(labels)
        for prefix in ("B", "I", "L", "U")
    ]
    lookup = {x: i for i, x in enumerate(vocab)}
    all_stats = Counter()
    selected = []
    documents_with_selected_windows = set()
    for doc in docs:
        windows, targets, stats = silver_document_targets(
            tokenizer, doc["document_id"], doc["text"],
            rows_by_doc[doc["document_id"]], overlap_ids[doc["document_id"]],
            max_length=max_length, stride=stride,
            use_pseudo_o=allow_weak_negatives,
            o_buffer_tokens=o_buffer_tokens,
            max_pseudo_o_per_window=max_pseudo_o_per_window,
        )
        all_stats.update(stats)
        if perform_training and len(selected) < max_train_windows:
            for w, tags in zip(windows, targets):
                if len(selected) >= max_train_windows:
                    break
                # Training requires at least one explicitly known positive;
                # pseudo-negative-only windows are prohibited.
                if not any(tag is not None and tag != "O" for tag in tags):
                    continue
                selected.append((w, [lookup[tag] if tag is not None
                                     else IGNORE_INDEX for tag in tags]))
                documents_with_selected_windows.add(doc["document_id"])

    _require(all_stats["source_positive_spans"] == 1138,
             "Partial or duplicated Phase-2 positive inventory")
    _require(all_stats["candidate_positive_spans"]
             + all_stats["discarded_positive_spans"] == 1138,
             "Source positives silently lost")
    epoch_loss = None
    train_steps = 0
    if perform_training:
        _require(bool(selected), "No positive-supervised training window found")
        try:
            import torch
            from transformers import AutoModelForTokenClassification
        except ImportError as exc:
            raise RuntimeError("Install synthetic-smoke Torch/Transformers dependencies") from exc
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        random.seed(seed)
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = AutoModelForTokenClassification.from_pretrained(
            checkpoint, local_files_only=not allow_download,
            num_labels=len(vocab), id2label={i: tag for i, tag in enumerate(vocab)},
            label2id=lookup, ignore_mismatched_sizes=True,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        model.train()
        losses = []
        for window, tags in selected:
            opt.zero_grad()
            output = model(
                input_ids=torch.tensor([window.input_ids], device=device),
                attention_mask=torch.tensor([window.attention_mask], device=device),
                labels=torch.tensor([tags], device=device),
            )
            if not torch.isfinite(output.loss):
                raise RuntimeError("Nonfinite exploratory silver loss")
            output.loss.backward()
            opt.step()
            train_steps += 1
            losses.append(float(output.loss.detach().cpu().item()))
        epoch_loss = sum(losses) / len(losses)
    return {
        "schema_version": "ner01_ner02_exploratory_silver.v1",
        "kind": "weakly_supervised_phase2_exploratory_no_benchmark",
        "experiment": experiment, "encoder": encoder,
        "checkpoint": checkpoint,
        "source_manifest_sha256": report["report"]["source_manifest_sha256"],
        "phase": "phase_2",
        "training_performed": perform_training,
        "training_steps": train_steps,
        "training_documents": len(documents_with_selected_windows),
        "max_train_windows": max_train_windows,
        "epoch_1_train_loss": epoch_loss,
        "weak_negative_heuristic_opt_in": allow_weak_negatives,
        "o_buffer_tokens": o_buffer_tokens,
        "max_pseudo_o_per_window": max_pseudo_o_per_window,
        "counts": dict(sorted(all_stats.items())),
        "positive_inventory_is_gold": False,
        "pseudo_o_is_certified_negative": False,
        "evaluation_performed": False,
        "benchmark_metrics": None,
        "splits_created": 0,
        "training_ready": False,
        "model_saved": False,
        "caveat": (
            "Exploratory silver experiment, not reproducible held-out "
            "evaluation. Unknown spans might be labeled as heuristic O; "
            "no gold status or model-quality claims are permitted."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry", type=Path,
                        default=Path("configs/model_experiments.v1.json"))
    parser.add_argument("--experiment", choices=("NER01", "NER02"), required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--train-exploratory", action="store_true")
    parser.add_argument("--acknowledge-weak-negatives", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--max-train-windows", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--o-buffer-tokens", type=int, default=3)
    parser.add_argument("--max-pseudo-o-per-window", type=int, default=32)
    args = parser.parse_args()
    root = Path("data/processed").resolve()
    source, output = args.snapshot.resolve(), args.output.resolve()
    _require(source.is_relative_to(root) and output.is_relative_to(root)
             and output.suffix == ".json" and output.parent.is_dir()
             and not output.exists() and not output.is_relative_to(source)
             and not source.is_relative_to(output),
             "Report must be a new separate JSON under ignored data/processed")
    _require(not args.acknowledge_weak_negatives or args.train_exploratory,
             "Weak negative opt-in requires explicit exploratory training")
    result = exploratory_run(
        source, args.registry, experiment=args.experiment, encoder=args.encoder,
        perform_training=args.train_exploratory,
        allow_weak_negatives=args.acknowledge_weak_negatives,
        allow_download=args.allow_download,
        max_train_windows=args.max_train_windows,
        device=args.device, o_buffer_tokens=args.o_buffer_tokens,
        max_pseudo_o_per_window=args.max_pseudo_o_per_window,
    )
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({
        "experiment": result["experiment"], "encoder": result["encoder"],
        "training_performed": result["training_performed"],
        "training_steps": result["training_steps"],
        "epoch_1_train_loss": result["epoch_1_train_loss"],
        "counts": result["counts"],
        "training_ready": False, "output": str(output),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
