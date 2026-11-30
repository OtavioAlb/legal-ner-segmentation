"""Read-only counterfactual geometry probe for RoBERTaLexPT zero-length offsets.

Zero-width subtokens are excluded ONLY from an ephemeral offset view for
individual span round-trips. They are NEVER removed from the real tokenization
pipeline, re-labeled as O, persisted as labels, or used for supervised data.
No text, document identifiers, source offsets or token IDs leave this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..datasets.readiness import analyze_readiness
from .bilou_representability import _checked_inputs, _reason
from .hf_tokenizer_adapter import (
    TokenizedDocument, decode_bilou, load_fast_tokenizer, tokenize_document,
)
from .robertalexpt_failure_diagnostic import CHECKPOINT, _error_category
from .token_alignment import AlignmentError, Span, project_bilou


def _ephemeral_positive_offset_view(
    tokenizer: Any, document_id: str, text: str,
) -> tuple[TokenizedDocument, int]:
    """Construct a geometry-only copy; never write or modify tokenizer state."""
    raw = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True,
        truncation=False, padding=False, return_attention_mask=False,
    )
    ids, offsets = raw["input_ids"], raw["offset_mapping"]
    if (not isinstance(ids, (list, tuple))
            or not isinstance(offsets, (list, tuple))
            or len(ids) != len(offsets)):
        raise ValueError("Invalid ephemeral tokenizer lengths")
    kept_ids: list[int] = []
    kept_offsets: list[tuple[int, int]] = []
    empty = 0
    previous_start = -1
    for token_id, pair in zip(ids, offsets):
        if (type(token_id) is not int or not isinstance(pair, (list, tuple))
                or len(pair) != 2 or any(type(x) is not int for x in pair)):
            raise ValueError("Invalid ephemeral token pair")
        start, end = pair
        if not 0 <= start <= end <= len(text) or start < previous_start:
            raise ValueError("Invalid ephemeral offset topology")
        previous_start = start
        if start == end:
            empty += 1
            continue
        kept_ids.append(token_id)
        kept_offsets.append((start, end))
    if empty == 0 or not kept_ids:
        raise ValueError("No eligible positive-offset view")
    return TokenizedDocument(
        document_id=document_id,
        text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        input_ids=tuple(kept_ids),
        offsets=tuple(kept_offsets),
    ), empty


def probe_zero_width_boundary_impact(
    snapshot: str | Path,
    *,
    allow_download: bool = False,
    tokenizer_loader=load_fast_tokenizer,
) -> dict[str, Any]:
    """Count exact individual source-span reconstructions on failed docs only."""
    snapshot = Path(snapshot)
    docs, annotations, source = _checked_inputs(snapshot, harmonized=None)
    readiness = analyze_readiness(snapshot)
    tokenizer = tokenizer_loader(CHECKPOINT, allow_download=allow_download)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in annotations:
        if row["status"] in {"consolidated", "pending_review"}:
            by_doc[row["document_id"]].append(row)

    outcomes = Counter()
    span_outcomes = Counter()
    failure_reasons = Counter()
    affected_docs = 0
    zero_width_total = 0
    for doc in docs:
        document_id, text = doc["document_id"], doc["text"]
        try:
            tokenize_document(tokenizer, document_id, text)
        except Exception as exc:
            if _error_category(exc) != "invalid_or_nonmonotonic_offsets":
                outcomes["other_tokenization_failure"] += 1
                continue
        else:
            outcomes["tokenized_without_failure"] += 1
            continue
        try:
            view, empty = _ephemeral_positive_offset_view(
                tokenizer, document_id, text
            )
        except Exception:
            outcomes["counterfactual_view_not_valid"] += 1
            continue
        outcomes["positive_offset_view_constructed"] += 1
        affected_docs += 1
        zero_width_total += empty
        for row in by_doc[document_id]:
            span = Span(
                document_id, row["task"], row["label"],
                row["start"], row["end"],
            )
            reason = None
            try:
                tags = project_bilou(
                    text, document_id, row["task"], [span], view.offsets,
                    allow_internal_token_overlaps=True,
                )
            except AlignmentError as exc:
                verdict, reason = "individual_not_representable", _reason(exc)
            except ValueError:
                verdict, reason = "individual_not_representable", "projection_value_error"
            else:
                try:
                    reconstructed = decode_bilou(
                        view, row["task"], tags, source_text=text,
                    )
                except ValueError:
                    verdict, reason = "individual_not_representable", "decoder_rejection"
                else:
                    if reconstructed == [span]:
                        verdict = "individual_exact_roundtrip"
                    else:
                        verdict, reason = "individual_mismatch", "roundtrip_mismatch"
            span_outcomes[row["task"], row["status"], verdict] += 1
            if reason is not None:
                failure_reasons[row["task"], row["status"], reason] += 1

    return {
        "schema_version": "robertalexpt_zero_width_geometry_probe.v2",
        "kind": "ephemeral_counterfactual_nontraining_diagnostic",
        "training_ready": False,
        "gold_approval": False,
        "splits_frozen": False,
        "checkpoint": CHECKPOINT,
        "snapshot_sha256": source["input_sha256"],
        "document_count": len(docs),
        "readiness_document_count": readiness["document_count"],
        "document_outcomes": dict(sorted(outcomes.items())),
        "affected_documents_with_ephemeral_view": affected_docs,
        "zero_width_token_occurrences_excluded_only_in_probe": zero_width_total,
        "span_roundtrip_by_task_and_status": [
            {"task": task, "status": status, "verdict": verdict, "count": n}
            for (task, status, verdict), n in sorted(span_outcomes.items())
        ],
        "span_failure_reasons_by_task_and_status": [
            {"task": task, "status": status, "reason": reason, "count": n}
            for (task, status, reason), n in sorted(failure_reasons.items())
        ],
        "caveat": (
            "Each span is probed separately against ephemeral nonempty offsets, "
            "using its KNOWN source boundaries. This is neither a valid full-document "
            "BILOU target nor a training or inference policy. It cannot certify "
            "negative labels, nested spans, windowing or predictive feasibility. "
            "No underlying tokenizer IDs, original offsets or text are changed."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    destination = args.output.resolve()
    if (not destination.is_relative_to(Path("data/processed").resolve())
            or destination.suffix.lower() != ".json"):
        raise ValueError("Output must be local JSON under ignored data/processed/")
    if not destination.parent.is_dir():
        raise FileNotFoundError("Output directory does not exist")
    report = probe_zero_width_boundary_impact(
        args.snapshot, allow_download=args.allow_download
    )
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write("\n")
    print(json.dumps({
        "document_outcomes": report["document_outcomes"],
        "affected_documents_with_ephemeral_view": report["affected_documents_with_ephemeral_view"],
        "zero_width_token_occurrences_excluded_only_in_probe":
            report["zero_width_token_occurrences_excluded_only_in_probe"],
        "span_roundtrip_by_task_and_status": report["span_roundtrip_by_task_and_status"],
        "span_failure_reasons_by_task_and_status": report["span_failure_reasons_by_task_and_status"],
        "training_ready": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
