"""Read-only NER03 geometry probe against one locally available tokenizer.

Does not train a model, select negatives, modify spans, construct model targets,
certify GLiNER decoder behavior or claim complete-gold evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import load_fast_tokenizer, tokenize_document
from .provisional_preflight import assess_provisional_corpus
from .token_alignment import plan_windows

_RELATIONS = ("nested", "partial_overlap", "same_interval_different_label")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _geometry(text: str, offsets: tuple[tuple[int, int], ...],
              start: int, end: int) -> tuple[tuple[int, int] | None, str]:
    """Find exact word boundaries; never snap character offsets to token edges.

    A whitespace-prefixed tokenizer may include whitespace before the actual
    start; that whitespace is ignored only if its entirety is whitespace.
    Internal tokenizer offsets must leave no unrepresented nonwhitespace gap.
    """
    if text[start].isspace():
        return None, "leading_whitespace"
    indices = [i for i, (a, b) in enumerate(offsets)
               if a < end and start < b]
    if not indices:
        return None, "no_token_coverage"
    first, last = indices[0], indices[-1]
    initial, _ = offsets[first]
    if initial != start and not (
        initial < start < offsets[first][1]
        and text[initial:start].isspace()
    ):
        return None, "start_boundary_mismatch"
    if offsets[last][1] != end:
        return None, "end_boundary_mismatch"
    covered_until = start
    for i in indices:
        a, b = offsets[i]
        if a < start and not text[a:start].isspace():
            return None, "token_crosses_left_boundary"
        if b > end:
            return None, "token_crosses_right_boundary"
        if a > covered_until and text[covered_until:a].strip():
            return None, "nonwhitespace_tokenization_gap"
        covered_until = max(covered_until, b)
    if covered_until != end:
        return None, "end_boundary_mismatch"
    return (first, last + 1), "exact_token_boundaries"


def assess_ner03_geometry(
    snapshot: str | Path,
    tokenizer: Any,
    *,
    encoder_key: str,
    checkpoint: str,
    max_length: int = 512,
    stride: int = 128,
    candidate_width: int = 128,
) -> dict:
    """Exhaustively inspect original positive NER spans; no candidate negatives.

    candidate_width is an *experimental* maximum, not a proven GLiNER limit.
    The concrete model-specific implementation must be checked separately.
    """
    source = Path(snapshot)
    inventory = assess_provisional_corpus(source)
    _check(bool(encoder_key) and isinstance(encoder_key, str)
           and bool(checkpoint) and isinstance(checkpoint, str),
           "Encoder identifier and checkpoint are required")
    _check(type(candidate_width) is int and candidate_width > 0,
           "Positive candidate_width required")
    _check(type(max_length) is int and type(stride) is int
           and max_length >= 8 and 0 <= stride < max_length - 2,
           "Invalid windows")
    _check(getattr(tokenizer, "is_fast", False) is True,
           "Fast tokenizer with offsets required")
    doc_rows = read_jsonl(source / "documents.jsonl")
    spans = read_jsonl(source / "annotations.jsonl")
    by_document: dict[str, list[dict]] = defaultdict(list)
    for annotation in spans:
        if annotation["task"] == "NER":
            by_document[annotation["document_id"]].append(annotation)
    outcomes = Counter()
    phases = defaultdict(Counter)
    labels = defaultdict(Counter)
    geom_by_id: dict[tuple[str, str], tuple[bool, bool]] = {}
    window_total = 0
    documents_scanned = 0
    tokens_total = 0
    for doc in doc_rows:
        document_id, text = doc["document_id"], doc["text"]
        tokenized = tokenize_document(tokenizer, document_id, text)
        windows = plan_windows(
            len(tokenized.input_ids), max_length=max_length, stride=stride,
            special_tokens_count=tokenizer.num_special_tokens_to_add(pair=False),
        )
        window_total += len(windows)
        documents_scanned += 1
        tokens_total += len(tokenized.input_ids)
        for a in by_document.get(document_id, []):
            bounds, reason = _geometry(
                text, tokenized.offsets, a["start"], a["end"]
            )
            record = labels[a["label"]]
            record["total"] += 1
            phase = phases[doc["phase"]]
            phase["total"] += 1
            outcomes["total"] += 1
            exact = bounds is not None
            if exact:
                record["exact_token_boundaries"] += 1
                outcomes["exact_token_boundaries"] += 1
                phase["exact_token_boundaries"] += 1
                first, last = bounds
                width = last - first
                if width <= candidate_width:
                    outcomes["within_candidate_width"] += 1
                    record["within_candidate_width"] += 1
                    phase["within_candidate_width"] += 1
                else:
                    outcomes["exceeds_candidate_width"] += 1
                    record["exceeds_candidate_width"] += 1
                    phase["exceeds_candidate_width"] += 1
                # Windows overlap for context; a gold span must fit whole
                # inside at least one window, not split into two new spans.
                if any(w.start <= first and last <= w.end for w in windows):
                    outcomes["whole_span_in_window"] += 1
                    record["whole_span_in_window"] += 1
                    phase["whole_span_in_window"] += 1
                    fits_window = True
                else:
                    outcomes["crosses_all_windows"] += 1
                    record["crosses_all_windows"] += 1
                    phase["crosses_all_windows"] += 1
                    fits_window = False
                if width <= candidate_width and fits_window:
                    outcomes["ready_for_candidate_geometry_probe"] += 1
                    record["ready_for_candidate_geometry_probe"] += 1
                    phase["ready_for_candidate_geometry_probe"] += 1
            else:
                outcomes["not_exact_token_boundaries"] += 1
                outcomes["reason:" + reason] += 1
                record["not_exact_token_boundaries"] += 1
                record["reason:" + reason] += 1
                phase["not_exact_token_boundaries"] += 1
                phase["reason:" + reason] += 1
            geom_by_id[document_id, a["region_id"]] = (
                bool(exact), bool(exact and fits_window
                                 and width <= candidate_width)
            )
    _check(outcomes["total"] == 3174, "Unexpected NER corpus size")
    _check(len(geom_by_id) == outcomes["total"],
           "Every source NER region must be counted exactly once")
    _check(outcomes["exact_token_boundaries"]
           + outcomes["not_exact_token_boundaries"] == outcomes["total"],
           "Geometry reasons do not partition spans")
    _check(outcomes["within_candidate_width"]
           + outcomes["exceeds_candidate_width"]
           == outcomes["exact_token_boundaries"], "Candidate width totals disagree")
    _check(outcomes["whole_span_in_window"]
           + outcomes["crosses_all_windows"]
           == outcomes["exact_token_boundaries"], "Window totals disagree")

    pair_counts: dict[str, dict[str, int]] = {}
    for relation in _RELATIONS:
        pair_counts[relation] = {
            "pairs": 0, "both_exact_boundary": 0,
            "both_candidate_geometry": 0,
        }
    for pair in inventory["overlap_rows"]:
        if pair["task"] != "NER":
            continue
        relation = pair["relation"]
        result = pair_counts[relation]
        result["pairs"] += 1
        left = geom_by_id[pair["document_id"], pair["left_region_id"]]
        right = geom_by_id[pair["document_id"], pair["right_region_id"]]
        result["both_exact_boundary"] += int(left[0] and right[0])
        result["both_candidate_geometry"] += int(left[1] and right[1])
    _check(sum(item["pairs"] for item in pair_counts.values()) ==
           sum(row["pairs"] for row in inventory["report"][
               "same_task_overlap_pairs_by_task_relation"
           ] if row["task"] == "NER"), "Source overlap counts do not reconcile")

    return {
        "schema_version": "ner03_span_geometry_probe.v1",
        "kind": "read_only_positive_span_tokenization_geometry",
        "source_manifest_sha256": inventory["report"]["source_manifest_sha256"],
        "encoder_key": encoder_key,
        "checkpoint": checkpoint,
        "tokenizer_class": type(tokenizer).__name__,
        "max_length": max_length,
        "stride": stride,
        "candidate_width_assumption": candidate_width,
        "documents_scanned": documents_scanned,
        "tokens_total": tokens_total,
        "windows_total": window_total,
        "ner_spans": outcomes["total"],
        "counts": dict(sorted(outcomes.items())),
        "by_phase": {p: dict(sorted(v.items()))
                     for p, v in sorted(phases.items())},
        "by_label": {label: dict(sorted(v.items()))
                     for label, v in sorted(labels.items())},
        "overlap_pair_geometry": pair_counts,
        "gliner_decoder_support_certified": False,
        "biaffine_model_support_certified": False,
        "globalpointer_model_support_certified": False,
        "all_labels_supervised": False,
        "negative_O_labels_constructed": 0,
        "training_ready": False,
        "formal_gold_approval": False,
        "splits_frozen": False,
        "note": (
            "Exact token/window geometry is not model representability. "
            "The candidate width is an assumption; each model and decoder "
            "requires independent nested/partial/multilabel overlap tests."
        ),
    }


def write_ner03_geometry(
    source: str | Path, output: str | Path, tokenizer: Any, *,
    encoder_key: str, checkpoint: str, max_length: int = 512,
    stride: int = 128, candidate_width: int = 128,
) -> dict:
    dest = Path(output).resolve()
    root = Path("data/processed").resolve()
    _check(dest.is_relative_to(root) and dest.suffix == ".json"
           and not dest.is_relative_to(Path(source).resolve()),
           "Output must be a separate local JSON under data/processed")
    _check(dest.parent.is_dir(), "Output directory must already exist")
    report = assess_ner03_geometry(
        source, tokenizer, encoder_key=encoder_key, checkpoint=checkpoint,
        max_length=max_length, stride=stride, candidate_width=candidate_width,
    )
    with dest.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--candidate-width", type=int, default=128)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    tokenizer = load_fast_tokenizer(
        args.checkpoint, allow_download=args.allow_download,
    )
    report = write_ner03_geometry(
        args.snapshot, args.output, tokenizer,
        encoder_key=args.encoder, checkpoint=args.checkpoint,
        max_length=args.max_length, stride=args.stride,
        candidate_width=args.candidate_width,
    )
    print(json.dumps({
        "encoder_key": report["encoder_key"],
        "ner_spans": report["ner_spans"],
        "counts": report["counts"],
        "overlap_pair_geometry": report["overlap_pair_geometry"],
        "output": str(args.output),
        "training_ready": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
