"""Local pilot for NER coverage attestations over bounded text intervals.

Produces private, pending-only review worksheets (five Phase-2 documents).
A positive span intersecting a certified interval must be wholly included;
nothing is approved, trained, split or interpreted as a negative automatically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .provisional_preflight import assess_provisional_corpus

SCHEMA = "ner01_ner02_interval_coverage.v1"
STATUSES = frozenset({"pending", "needs_review", "incomplete", "attested_complete"})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _fingerprint(sha: str, doc_id: str, start: int, end: int) -> str:
    raw = json.dumps([sha, doc_id, start, end], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def prepare_interval_pilot(
    docs: list[dict[str, Any]], labels: list[str], manifest_sha: str, *,
    pilot_documents: int = 5, initial_characters: int = 1200,
) -> list[dict[str, Any]]:
    """Propose bounded *unapproved* intervals, never negative labels."""
    _require(type(pilot_documents) is int and 1 <= pilot_documents <= 35,
             "Invalid Phase 2 pilot size")
    _require(type(initial_characters) is int and initial_characters > 0,
             "Invalid interval proposal size")
    _require(len(labels) == len(set(labels)) == 54
             and all(isinstance(label, str) and label.startswith("ENT_")
                     for label in labels), "Invalid effective NER taxonomy")
    _require(isinstance(manifest_sha, str) and len(manifest_sha) == 64,
             "Invalid source manifest checksum")
    phase2 = sorted((doc for doc in docs if doc.get("phase") == "phase_2"),
                    key=lambda x: x["document_id"])
    _require(len(phase2) == 35, "Unexpected Phase 2 document inventory")
    # Spread samples across sorted documents; deterministic, not randomized
    # or a train/dev/test selection and not an unbiased coverage sample.
    indices = ([0] if pilot_documents == 1 else [
        i * (len(phase2) - 1) // (pilot_documents - 1)
        for i in range(pilot_documents)
    ])
    _require(len(set(indices)) == pilot_documents, "Duplicate pilot selection")
    rows = []
    for index in indices:
        doc = phase2[index]
        text = doc["text"]
        end = min(len(text), initial_characters)
        _require(end > 0, "Empty review interval")
        start = 0
        rows.append({
            "schema_version": SCHEMA,
            "source_manifest_sha256": manifest_sha,
            "document_id": doc["document_id"],
            "document_text_sha256": doc["text_sha256"],
            "phase": "phase_2",
            "task": "NER",
            "start": start,
            "end": end,
            "interval_id": _fingerprint(manifest_sha, doc["document_id"], start, end),
            "status": "pending",
            "reviewed_labels": [],
            "reviewer_identifier": "",
            "evidence_reference": "",
            "decision_rationale": "",
        })
    return rows


def check_interval_pilot(
    docs: list[dict[str, Any]], annotations: list[dict[str, Any]],
    labels: list[str], manifest_sha: str, reviews: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate structural consistency and explicit attestations only.

    Even an attested interval remains non-gold. Its unannotated characters
    are NOT converted into negatives by this tool.
    """
    _require(len(docs) == 60 and len({d["document_id"] for d in docs}) == 60,
             "Invalid corpus documents")
    by_doc = {d["document_id"]: d for d in docs}
    ner_labels = set(labels)
    _require(len(ner_labels) == 54, "Expected all 54 effective NER labels")
    positives = defaultdict(list)
    for a in annotations:
        if a["task"] == "NER":
            positives[a["document_id"]].append(a)
    _require(type(reviews) is list and 1 <= len(reviews) <= 35,
             "Invalid interval review size")
    seen_intervals = set()
    status_counts = Counter()
    aggregate = Counter()
    for review in reviews:
        ident = review.get("document_id")
        doc = by_doc.get(ident)
        _require(doc is not None and doc["phase"] == "phase_2",
                 "Interval references unknown or non-Phase-2 document")
        _require(review.get("schema_version") == SCHEMA
                 and review.get("source_manifest_sha256") == manifest_sha
                 and review.get("document_text_sha256") == doc["text_sha256"]
                 and review.get("phase") == "phase_2"
                 and review.get("task") == "NER",
                 "Interval evidence does not match source document")
        start, end = review.get("start"), review.get("end")
        _require(type(start) is int and type(end) is int
                 and 0 <= start < end <= len(doc["text"]),
                 "Interval outside source document")
        key = (ident, start, end)
        _require(key not in seen_intervals, "Repeated interval review")
        seen_intervals.add(key)
        _require(review.get("interval_id") ==
                 _fingerprint(manifest_sha, ident, start, end),
                 "Interval identity does not match bounds; regenerate ID")
        state = review.get("status")
        _require(state in STATUSES, "Unsupported interval review status")
        reviewed = review.get("reviewed_labels")
        _require(isinstance(reviewed, list)
                 and len(reviewed) == len(set(reviewed))
                 and all(isinstance(l, str) and l in ner_labels for l in reviewed),
                 "Invalid list of reviewed NER labels")
        if state == "pending":
            _require(not reviewed, "Pending intervals cannot assert reviewed labels")
        if state != "pending":
            _require(all(isinstance(review.get(field), str)
                         and review[field].strip()
                         for field in ("reviewer_identifier", "evidence_reference",
                                       "decision_rationale")),
                     "Nonpending interval needs reviewer, evidence and rationale")
        if state == "attested_complete":
            _require(set(reviewed) == ner_labels,
                     "Complete NER interval review must attest all 54 labels")
        intersecting = [
            a for a in positives[ident]
            if a["start"] < end and start < a["end"]
        ]
        crossing = [
            a for a in intersecting
            if a["start"] < start or a["end"] > end
        ]
        if state == "attested_complete":
            _require(not crossing,
                     "Cannot attest interval whose boundary cuts a known positive span")
        status_counts[state] += 1
        aggregate["intervals"] += 1
        aggregate["reviewed_characters_sum"] += end - start
        aggregate["intersecting_known_positive_spans"] += len(intersecting)
        aggregate["boundary_crossing_known_positive_spans"] += len(crossing)
        if state == "attested_complete":
            aggregate["attested_intervals"] += 1
            aggregate["attested_characters_sum"] += end - start
    return {
        "schema_version": "ner01_ner02_interval_coverage_report.v1",
        "kind": "human_interval_review_consistency_not_gold",
        "source_manifest_sha256": manifest_sha,
        "counts": dict(sorted(aggregate.items())),
        "statuses": dict(sorted(status_counts.items())),
        "documents_in_review": len({key[0] for key in seen_intervals}),
        "gold_approval_inferred": False,
        "negative_O_labels_constructed": 0,
        "training_performed": False,
        "splits_created": 0,
        "training_ready": False,
        "note": (
            "Attested intervals require independent quality control. "
            "They are not automatically negative-O regions or approved gold. "
            "Unreviewed text remains unknown and source spans remain intact."
        ),
    }


def run_pilot(
    snapshot: str | Path, output: str | Path, *,
    mode: str, review: str | Path | None = None,
    pilot_documents: int = 5, initial_characters: int = 1200,
) -> dict[str, Any]:
    root = Path("data/processed").resolve()
    source, target = Path(snapshot).resolve(), Path(output).resolve()
    _require(source.is_relative_to(root) and target.is_relative_to(root)
             and not target.is_relative_to(source)
             and not source.is_relative_to(target)
             and target.parent.is_dir() and not target.exists(),
             "New local output must be separate from ignored snapshot")
    _require(mode in {"prepare", "check"}, "Unknown interval review operation")
    if mode == "prepare":
        _require(review is None and target.suffix == ".jsonl",
                 "Prepare requires a new JSONL, without existing review input")
    else:
        _require(review is not None and target.suffix == ".json",
                 "Check requires existing review JSONL and new JSON output")
    report = assess_provisional_corpus(source)
    docs = read_jsonl(source / "documents.jsonl")
    annotations = read_jsonl(source / "annotations.jsonl")
    labels = [label for label in json.loads(
        (source / "effective_labels.json").read_text(encoding="utf-8")
    )["labels"] if label.startswith("ENT_")]
    sha = report["report"]["source_manifest_sha256"]
    if mode == "prepare":
        rows = prepare_interval_pilot(
            docs, labels, sha, pilot_documents=pilot_documents,
            initial_characters=initial_characters,
        )
        with target.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return {
            "kind": "pending_interval_review_worksheet",
            "intervals": len(rows),
            "statuses": {"pending": len(rows)},
            "ner_labels": len(labels),
            "source_manifest_sha256": sha,
            "training_ready": False,
        }
    review_path = Path(review).resolve()
    _require(review_path.is_file() and review_path.is_relative_to(root),
             "Review JSONL must exist under ignored data/processed")
    evaluated = check_interval_pilot(
        docs, annotations, labels, sha, read_jsonl(review_path),
    )
    with target.open("x", encoding="utf-8") as handle:
        json.dump(evaluated, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    return evaluated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "check"), required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--pilot-documents", type=int, default=5)
    parser.add_argument("--initial-characters", type=int, default=1200)
    args = parser.parse_args()
    print(json.dumps(run_pilot(
        args.snapshot, args.output, mode=args.mode, review=args.review,
        pilot_documents=args.pilot_documents,
        initial_characters=args.initial_characters,
    ), indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
