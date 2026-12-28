"""Fail-closed, positive-only BILOU loss-mask preview for NER01/NER02.

Creates ephemeral supervised-positive tags. Every unknown position, including
all unannotated text, overlapping gold, special tokens, and duplicate window
context, receives ignore_index=-100. No training, negative-O, split or export
of target vectors. Flat BILOU cannot simultaneously preserve all gold spans.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import (
    decode_bilou, encode_windows, load_fast_tokenizer, tokenize_document,
)
from .ner03_span_probe import _geometry
from .provisional_preflight import assess_provisional_corpus
from .token_alignment import AlignmentError, Span, plan_windows, project_bilou

IGNORE_INDEX = -100


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def preview_document_mask(
    tokenizer: Any, document_id: str, text: str,
    positive_rows: list[dict], overlap_ids: set[str], *,
    max_length: int = 512, stride: int = 128,
) -> dict[str, Any]:
    """Build an ephemeral, positive-only token mask and summarize it.

    There is no negative O class in the emitted or internal targets.
    A span must be isolated by source geometry, exactly aligned, wholly
    window-contained, losslessly roundtrippable, and token-disjoint from
    other candidates. All other positive annotations stay in the inventory.
    """
    _require(getattr(tokenizer, "is_fast", False) is True, "Fast tokenizer required")
    tokenized = tokenize_document(tokenizer, document_id, text)
    windows = plan_windows(
        len(tokenized.input_ids), max_length=max_length, stride=stride,
        special_tokens_count=tokenizer.num_special_tokens_to_add(pair=False),
    )
    outcomes = Counter()
    by_label: dict[str, Counter] = defaultdict(Counter)
    proposals: dict[str, dict[int, str]] = {}
    seen = set()
    for row in positive_rows:
        rid = row["region_id"]
        _require(row["document_id"] == document_id and row["task"] == "NER"
                 and rid not in seen and row["label"].startswith("ENT_"),
                 "Invalid or duplicate positive NER annotation")
        seen.add(rid)
        outcomes["source_positive_spans"] += 1
        by_label[row["label"]]["source_positive_spans"] += 1
        if rid in overlap_ids:
            reason = "overlapping_source_positive"
        else:
            interval, why = _geometry(
                text, tokenized.offsets, row["start"], row["end"],
            )
            if interval is None:
                reason = "nonexact_token_boundaries:" + why
            elif not any(w.start <= interval[0] and interval[1] <= w.end
                         for w in windows):
                reason = "not_wholly_in_one_window"
            else:
                span = Span(document_id, "NER", row["label"], row["start"], row["end"])
                try:
                    projected = project_bilou(
                        text, document_id, "NER", [span], tokenized.offsets,
                    )
                    recovered = decode_bilou(
                        tokenized, "NER", projected, source_text=text,
                    )
                except (AlignmentError, ValueError) as exc:
                    # Report a stable generic category, not text or private offsets.
                    reason = "projection_or_decoder_failed"
                else:
                    if recovered != [span]:
                        reason = "roundtrip_mismatch"
                    else:
                        proposal = {
                            i: tag for i, tag in enumerate(projected) if tag != "O"
                        }
                        _require(bool(proposal), "Empty positive projection")
                        proposals[rid] = proposal
                        continue
        outcomes["excluded:" + reason] += 1
        by_label[row["label"]]["excluded:" + reason] += 1

    _require(overlap_ids.issubset(seen), "Overlap references unknown NER span")
    by_token: dict[int, list[str]] = defaultdict(list)
    for rid, tags in proposals.items():
        for token in tags:
            by_token[token].append(rid)
    collided = {rid for ids in by_token.values() if len(ids) > 1 for rid in ids}
    for row in positive_rows:
        rid = row["region_id"]
        if rid in collided:
            proposals.pop(rid)
            outcomes["excluded:token_collision_between_isolated_spans"] += 1
            by_label[row["label"]]["excluded:token_collision_between_isolated_spans"] += 1

    positive_tags: list[str | None] = [None] * len(tokenized.input_ids)
    for tags in proposals.values():
        for index, tag in tags.items():
            _require(positive_tags[index] is None, "Unresolved projected token conflict")
            _require(tag != "O", "Negative O must never be supervised")
            positive_tags[index] = tag

    # Window ownership is distinct from the positive supervision mask.
    # In-memory targets contain tag strings or -100 only; no O target exists.
    prepared = encode_windows(
        tokenizer, tokenized, max_length=max_length, stride=stride,
    )
    supervised = 0
    total_window_slots = 0
    for window in prepared:
        for index, owns in zip(window.global_token_indices, window.loss_mask):
            total_window_slots += 1
            target = (positive_tags[index] if index is not None and owns
                      else None)
            if target is not None:
                _require(target.startswith(("B-ENT_", "I-ENT_", "L-ENT_", "U-ENT_")),
                         "Unexpected positive label")
                supervised += 1
            else:
                target = IGNORE_INDEX
            _require(target == IGNORE_INDEX or target != "O",
                     "Unlabeled token became negative O")

    counts = Counter(outcomes)
    counts["provisionally_supervised_spans"] = len(proposals)
    counts["unrepresented_positive_spans"] = (
        outcomes["source_positive_spans"] - len(proposals)
    )
    counts["document_subtokens"] = len(positive_tags)
    counts["positive_supervised_subtokens"] = supervised
    counts["unknown_document_subtokens"] = len(positive_tags) - supervised
    counts["window_token_slots"] = total_window_slots
    counts["window_slots_ignore_index"] = total_window_slots - supervised
    counts["window_count"] = len(prepared)
    _require(supervised == sum(tag is not None for tag in positive_tags),
             "Window owner mask lost or duplicated a positive token")
    _require(counts["source_positive_spans"] ==
             counts["provisionally_supervised_spans"] +
             counts["unrepresented_positive_spans"],
             "Lost positive inventory entry")
    return {
        "counts": dict(sorted(counts.items())),
        "by_label": {label: dict(sorted(c.items())) for label, c in sorted(by_label.items())},
        "ignore_index": IGNORE_INDEX,
        "negative_O_labels_constructed": 0,
    }


def audit_masked_positive_preview(
    snapshot: str | Path, tokenizer: Any, *,
    encoder: str, checkpoint: str, max_length: int = 512,
    stride: int = 128,
) -> dict[str, Any]:
    source = Path(snapshot).resolve()
    preflight = assess_provisional_corpus(source)
    _require(bool(encoder) and bool(checkpoint), "Encoder/checkpoint required")
    spans_by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(source / "annotations.jsonl"):
        if row["task"] == "NER":
            spans_by_doc[row["document_id"]].append(row)
    overlaps: dict[str, set[str]] = defaultdict(set)
    for pair in preflight["overlap_rows"]:
        if pair["task"] == "NER":
            overlaps[pair["document_id"]].update((
                pair["left_region_id"], pair["right_region_id"],
            ))
    total = Counter()
    per_phase: dict[str, Counter] = defaultdict(Counter)
    per_label: dict[str, Counter] = defaultdict(Counter)
    for doc in read_jsonl(source / "documents.jsonl"):
        preview = preview_document_mask(
            tokenizer, doc["document_id"], doc["text"],
            spans_by_doc[doc["document_id"]], overlaps[doc["document_id"]],
            max_length=max_length, stride=stride,
        )
        totals = preview["counts"]
        total.update(totals)
        per_phase[doc["phase"]].update(totals)
        for label, counts in preview["by_label"].items():
            per_label[label].update(counts)
    _require(total["source_positive_spans"] == 3174,
             "Incomplete NER inventory")
    _require(total["provisionally_supervised_spans"]
             + total["unrepresented_positive_spans"] == 3174,
             "Positive spans dropped from accounting")
    _require(total["positive_supervised_subtokens"]
             <= total["document_subtokens"],
             "Invalid positive supervision mask")
    return {
        "schema_version": "ner01_ner02_masked_positive_preview.v1",
        "kind": "ephemeral_positive_only_targets_aggregate_diagnostic",
        "source_manifest_sha256": preflight["report"]["source_manifest_sha256"],
        "encoder": encoder, "checkpoint": checkpoint,
        "max_length": max_length, "stride": stride,
        "counts": dict(sorted(total.items())),
        "by_phase": {k: dict(sorted(v.items())) for k, v in sorted(per_phase.items())},
        "by_label": {k: dict(sorted(v.items())) for k, v in sorted(per_label.items())},
        "ignore_index": IGNORE_INDEX,
        "negative_O_labels_constructed": 0,
        "training_performed": False,
        "training_ready": False,
        "splits_frozen": False,
        "formal_gold_approval": False,
        "positive_subset_is_gold": False,
        "blockers": [
            "positive_only_loss_would_not_learn_O",
            "annotation_coverage_and_negatives_not_certified",
            "flat_bilou_cannot_encode_overlapping_source_positives",
            "process_grouping_and_splits_not_verified",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    root = Path("data/processed").resolve()
    source, target = args.snapshot.resolve(), args.output.resolve()
    _require(source.is_relative_to(root) and target.is_relative_to(root)
             and target.suffix == ".json" and target.parent.is_dir()
             and not target.is_relative_to(source)
             and not source.is_relative_to(target) and not target.exists(),
             "Input and new output must be separate under data/processed")
    tokenizer = load_fast_tokenizer(
        args.checkpoint, allow_download=args.allow_download,
    )
    report = audit_masked_positive_preview(
        source, tokenizer, encoder=args.encoder, checkpoint=args.checkpoint,
        max_length=args.max_length, stride=args.stride,
    )
    with target.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    print(json.dumps({
        "encoder": report["encoder"],
        "counts": report["counts"],
        "by_phase": report["by_phase"],
        "training_ready": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
