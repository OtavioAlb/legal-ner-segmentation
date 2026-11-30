"""Local, read-only diagnostics for full-document RoBERTaLexPT tokenizer failures.

Reports aggregate failure classes and document length buckets only.
Never exports judicial text, document IDs, offsets, token IDs or exception messages.
No model weights, gold adjudication, training examples or splits are created.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import (
    TokenizerAdapterError, load_fast_tokenizer, tokenize_document,
)

CHECKPOINT = "eduagarcia/RoBERTaLexPT-base"


def _size_bucket(size: int) -> str:
    if size < 10000:
        return "0-9999"
    if size < 30000:
        return "10000-29999"
    if size < 60000:
        return "30000-59999"
    if size < 100000:
        return "60000-99999"
    return "100000+"


def _error_category(exc: Exception) -> str:
    """Fixed categories: never serialize raw exception text (may contain input)."""
    if isinstance(exc, TokenizerAdapterError):
        message = str(exc)
        if "nonmonotonic starts" in message:
            return "invalid_or_nonmonotonic_offsets"
        if "Invalid offset pair" in message:
            return "invalid_offset_pair"
        if "Token IDs" in message:
            return "invalid_token_id"
        if "untruncated fast-tokenizer encoding" in message:
            return "malformed_tokenizer_output"
        return "adapter_rejection"
    if isinstance(exc, OverflowError):
        return "overflow_error"
    if isinstance(exc, MemoryError):
        return "memory_error"
    if isinstance(exc, UnicodeError):
        return "unicode_error"
    if isinstance(exc, ValueError):
        return "tokenizer_value_error"
    if isinstance(exc, RuntimeError):
        return "tokenizer_runtime_error"
    return "other_tokenizer_exception"


def _inspect_raw_offset_topology(tokenizer: Any, text: str) -> Counter[str]:
    """Replay a failed encoding and count structural defects, without values.

    This diagnostic does not repair/reorder offsets. Counters only; never
    serialize token IDs, offset pairs, characters, exceptions or positions.
    """
    raw = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True,
        truncation=False, padding=False, return_attention_mask=False,
    )
    ids, offsets = raw["input_ids"], raw["offset_mapping"]
    issues: Counter[str] = Counter()
    if (not isinstance(ids, (list, tuple))
            or not isinstance(offsets, (list, tuple))
            or len(ids) != len(offsets)):
        issues["malformed_encoding"] += 1
        return issues

    previous_start = -1
    for token_id, pair in zip(ids, offsets):
        if type(token_id) is not int:
            issues["invalid_token_id"] += 1
        if (not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or any(type(value) is not int for value in pair)):
            issues["malformed_offset_pair"] += 1
            continue
        start, end = pair
        if start == end:
            issues["zero_length"] += 1
        elif start > end:
            issues["inverted_interval"] += 1
        if start < 0:
            issues["negative_start"] += 1
        if end > len(text):
            issues["end_beyond_document"] += 1
        if end < 0:
            issues["negative_end"] += 1
        if start < previous_start:
            issues["nonmonotonic_start"] += 1
        previous_start = start
    return issues


def diagnose_document_tokenization(
    snapshot: str | Path,
    *,
    allow_download: bool = False,
    tokenizer_loader=load_fast_tokenizer,
) -> dict[str, Any]:
    root = Path(snapshot)
    manifest_path = root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("kind") != "diagnostic_snapshot"
            or manifest.get("training_ready") is not False
            or manifest.get("splits_frozen") is not False):
        raise ValueError("Only non-training diagnostic snapshots are accepted")
    documents_path = root / "documents.jsonl"
    documents = read_jsonl(documents_path)
    if len(documents) != manifest.get("document_count"):
        raise ValueError("Document count differs from manifest")
    seen = set()
    for doc in documents:
        doc_id, text = doc["document_id"], doc["text"]
        if (not isinstance(doc_id, str) or not doc_id or doc_id in seen
                or not isinstance(text, str)):
            raise ValueError("Invalid or duplicate source document")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != doc["text_sha256"]:
            raise ValueError("Source text SHA-256 mismatch")
        seen.add(doc_id)

    tokenizer = tokenizer_loader(CHECKPOINT, allow_download=allow_download)
    totals: Counter[tuple[str, str, str]] = Counter()
    failure_causes: Counter[str] = Counter()
    raw_anomaly_tokens: Counter[str] = Counter()
    raw_anomaly_documents: Counter[str] = Counter()
    raw_replay_outcomes: Counter[str] = Counter()
    successes = failures = 0
    for doc in documents:
        text = doc["text"]
        phase = doc["phase"]
        if phase not in {"phase_1", "phase_2"}:
            raise ValueError("Unrecognized source phase")
        bucket = _size_bucket(len(text))
        try:
            tokenize_document(tokenizer, doc["document_id"], text)
        except Exception as exc:
            status = _error_category(exc)
            failure_causes[status] += 1
            failures += 1
            if status == "invalid_or_nonmonotonic_offsets":
                try:
                    anomalies = _inspect_raw_offset_topology(tokenizer, text)
                except Exception as replay_exc:
                    # Only disclose the error CLASS; never the exception text.
                    raw_replay_outcomes[_error_category(replay_exc)] += 1
                else:
                    raw_replay_outcomes["replayed"] += 1
                    if not anomalies:
                        raw_replay_outcomes["no_anomalies_on_replay"] += 1
                    for category, count in anomalies.items():
                        raw_anomaly_tokens[category] += count
                        raw_anomaly_documents[category] += 1
        else:
            status = "ok"
            successes += 1
        totals[(phase, bucket, status)] += 1

    return {
        "schema_version": "robertalexpt_tokenizer_diagnostic.v2",
        "kind": "aggregate_nontraining_tokenizer_diagnostic",
        "checkpoint": CHECKPOINT,
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_documents_sha256": hashlib.sha256(documents_path.read_bytes()).hexdigest(),
        "documents_total": len(documents),
        "documents_success": successes,
        "documents_failed": failures,
        "failures_by_category": dict(sorted(failure_causes.items())),
        "raw_offset_replay": {
            "document_counts_by_outcome": dict(sorted(raw_replay_outcomes.items())),
            "documents_affected_by_anomaly": dict(sorted(raw_anomaly_documents.items())),
            "token_occurrences_by_anomaly": dict(sorted(raw_anomaly_tokens.items())),
            "note": (
                "Token occurrences may have multiple anomaly categories. "
                "Replays only invalid-or-nonmonotonic failures. "
                "No token content, index or offset pairs are included."
            ),
        },
        "by_phase_size_and_result": [
            {"phase": phase, "character_length_bucket": bucket,
             "result": status, "count": count}
            for (phase, bucket, status), count in sorted(totals.items())
        ],
        "training_ready": False,
        "text_exported": False,
        "document_identifiers_exported": False,
        "offsets_exported": False,
        "interpretation": (
            "Failure categories aggregate document-level tokenizer outcomes. "
            "The report does not identify affected documents, diagnose root causes "
            "inside text or authorize changing tokenizer alignment."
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
        raise ValueError("Output must be a JSON file under data/processed/")
    if not destination.parent.is_dir():
        raise FileNotFoundError("Output directory does not exist")
    report = diagnose_document_tokenization(
        args.snapshot, allow_download=args.allow_download,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps({
        "documents_total": report["documents_total"],
        "documents_success": report["documents_success"],
        "documents_failed": report["documents_failed"],
        "failures_by_category": report["failures_by_category"],
        "raw_offset_replay": report["raw_offset_replay"],
        "training_ready": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
