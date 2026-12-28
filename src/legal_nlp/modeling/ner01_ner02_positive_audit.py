"""Positive-only NER01/02 BILOU eligibility audit over the immutable local corpus.

No BILOU targets, negative O, loss weights, split assignments, document
identifiers or private text are exported. This is not a training pipeline.
A flat BILOU track cannot retain intersecting positive spans faithfully.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import load_fast_tokenizer, tokenize_document
from .ner03_span_probe import _geometry
from .provisional_preflight import assess_provisional_corpus
from .token_alignment import plan_windows


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def analyze_positive_geometry(
    annotations: list[dict], overlap_rows: list[dict],
    bounds_by_region: dict[tuple[str, str], tuple[bool, bool, str]],
) -> dict[str, Any]:
    """Classify NER positives; no selection strategy or implicit negatives.

    bounds_by_region: (exact, whole_window, reason). Geometry eligibility
    is preliminary: decoder round-trip and actual supervision policy are
    separate requirements.
    """
    involved = set()
    relation_counts = Counter()
    for pair in overlap_rows:
        if pair["task"] != "NER":
            continue
        document_id = pair["document_id"]
        involved.add((document_id, pair["left_region_id"]))
        involved.add((document_id, pair["right_region_id"]))
        relation_counts[pair["relation"]] += 1

    by_phase: dict[str, Counter] = defaultdict(Counter)
    by_label: dict[str, Counter] = defaultdict(Counter)
    overall = Counter()
    observed = set()
    for row in annotations:
        if row["task"] != "NER":
            continue
        key = (row["document_id"], row["region_id"])
        _require(key not in observed and key in bounds_by_region,
                 "Missing or repeated NER token geometry")
        observed.add(key)
        exact, fits_window, reason = bounds_by_region[key]
        _require(type(exact) is bool and type(fits_window) is bool
                 and isinstance(reason, str), "Malformed token geometry")
        _require(not fits_window or exact, "Window eligibility requires exact span")
        counters = (overall, by_phase[row["phase"]], by_label[row["label"]])
        for counters_item in counters:
            counters_item["positive_spans"] += 1
            if key in involved:
                counters_item["positive_spans_in_overlap"] += 1
            else:
                counters_item["positive_spans_without_overlap"] += 1
            if exact:
                counters_item["exact_token_boundaries"] += 1
            else:
                counters_item["nonexact_token_boundaries"] += 1
                counters_item["reason:" + reason] += 1
            if exact and not fits_window:
                counters_item["not_wholly_within_a_window"] += 1
            if exact and fits_window and key not in involved:
                counters_item["isolated_exact_within_window"] += 1
            else:
                counters_item["not_isolated_exact_within_window"] += 1
    _require(observed == set(bounds_by_region),
             "Geometry contains unknown NER region")
    _require(involved.issubset(observed),
             "Overlap references unknown positive NER region")
    _require(overall["positive_spans"] == sum(c["positive_spans"] for c in by_phase.values()),
             "Phase totals differ")
    _require(overall["positive_spans_in_overlap"]
             + overall["positive_spans_without_overlap"] == overall["positive_spans"],
             "Positive partition not exhaustive")
    return {
        "counts": dict(sorted(overall.items())),
        "by_phase": {phase: dict(sorted(c.items())) for phase, c in sorted(by_phase.items())},
        "by_label": {label: dict(sorted(c.items())) for label, c in sorted(by_label.items())},
        "overlap_pairs_by_relation": dict(sorted(relation_counts.items())),
    }


def audit_ner01_ner02_positive(
    snapshot: str | Path, tokenizer: Any, *,
    encoder: str, checkpoint: str, max_length: int = 512,
    stride: int = 128,
) -> dict[str, Any]:
    source = Path(snapshot).resolve()
    preflight = assess_provisional_corpus(source)
    _require(getattr(tokenizer, "is_fast", False) is True,
             "Fast tokenizer with offsets required")
    _require(isinstance(encoder, str) and bool(encoder)
             and isinstance(checkpoint, str) and bool(checkpoint),
             "Named checkpoint and encoder required")
    _require(type(max_length) is int and type(stride) is int
             and max_length >= 8 and 0 <= stride < max_length - 2,
             "Invalid token window")
    annotations = read_jsonl(source / "annotations.jsonl")
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in annotations:
        if row["task"] == "NER":
            by_doc[row["document_id"]].append(row)
    bounds_by_region = {}
    for doc in read_jsonl(source / "documents.jsonl"):
        text = doc["text"]
        tokenized = tokenize_document(tokenizer, doc["document_id"], text)
        windows = plan_windows(
            len(tokenized.input_ids), max_length=max_length, stride=stride,
            special_tokens_count=tokenizer.num_special_tokens_to_add(pair=False),
        )
        for row in by_doc.get(doc["document_id"], []):
            interval, reason = _geometry(text, tokenized.offsets, row["start"], row["end"])
            fits = bool(interval is not None and any(
                window.start <= interval[0] and interval[1] <= window.end
                for window in windows
            ))
            key = (row["document_id"], row["region_id"])
            _require(key not in bounds_by_region, "Repeated NER region")
            bounds_by_region[key] = (interval is not None, fits, reason)
    result = analyze_positive_geometry(
        annotations, preflight["overlap_rows"], bounds_by_region,
    )
    _require(result["counts"]["positive_spans"] == 3174
             and sum(result["overlap_pairs_by_relation"].values()) == 1518,
             "Corpus NER totals disagree with verified preflight")
    return {
        "schema_version": "ner01_ner02_positive_geometry_audit.v1",
        "kind": "read_only_positive_only_bilou_feasibility",
        "source_manifest_sha256": preflight["report"]["source_manifest_sha256"],
        "encoder": encoder,
        "checkpoint": checkpoint,
        "tokenizer_class": type(tokenizer).__name__,
        "max_length": max_length, "stride": stride,
        **result,
        "flat_bilou_can_represent_all_positives": False,
        "candidate_positive_is_not_training_certification": True,
        "negative_O_labels_constructed": 0,
        "loss_targets_constructed": 0,
        "splits_frozen": False,
        "formal_gold_approval": False,
        "training_ready": False,
        "blockers": [
            "annotation_coverage_and_negatives_uncertified",
            "nested_partial_and_multilabel_positives_not_flat_bilou",
            "process_groups_and_splits_unverified",
            "token_level_conflicts_and_decoder_roundtrip_not_yet_certified",
        ],
        "note": (
            "Only count isolated positives with aligned boundaries fitting one window. "
            "This is a conservative diagnostic, not a subset selection or authorization "
            "to ignore remaining annotated positives. Unlabeled tokens are unknown."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    root = Path("data/processed").resolve()
    source, target = args.snapshot.resolve(), args.output.resolve()
    _require(source.is_relative_to(root) and target.is_relative_to(root)
             and target.suffix == ".json" and not target.is_relative_to(source)
             and not source.is_relative_to(target) and target.parent.is_dir()
             and not target.exists(), "Input and new JSON output must be separate under data/processed")
    tokenizer = load_fast_tokenizer(
        args.checkpoint, allow_download=args.allow_download,
    )
    report = audit_ner01_ner02_positive(
        source, tokenizer, encoder=args.encoder, checkpoint=args.checkpoint,
        max_length=args.max_length, stride=args.stride,
    )
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({
        "encoder": report["encoder"],
        "counts": report["counts"],
        "by_phase": report["by_phase"],
        "overlap_pairs_by_relation": report["overlap_pairs_by_relation"],
        "output": str(target),
        "training_ready": False,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
