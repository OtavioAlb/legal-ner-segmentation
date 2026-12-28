"""Local human review workflow for NER coverage and judicial-process linkage.

Requires explicit evidence; does NOT certify gold, construct negatives, approve
splits or modify the provisional corpus. All rows remain under ignored
data/processed. Read-only against the SHA-verified source snapshot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .provisional_preflight import CNJ_RE, _process_evidence, assess_provisional_corpus

COVERAGE_STATUSES = {"pending", "needs_review", "attested_complete", "incomplete"}
PROCESS_STATUSES = {"pending", "needs_review", "verified", "unresolved"}
REVIEW_SCHEMA = "ner01_ner02_human_evidence.v1"


def _require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_new(path: Path, rows: list[dict[str, Any]]) -> None:
    _require(not path.exists(), "Refusing to overwrite existing review worksheet")
    with path.open("x", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def initial_review_rows(
    docs: list[dict], manifest_sha256: str, ner_labels: list[str],
    ner_counts: dict[str, int],
) -> tuple[list[dict], list[dict]]:
    """Create pending worksheets; never automatically approve candidates."""
    _require(len(set(ner_labels)) == len(ner_labels) == 54,
             "Review requires the 54 effective NER labels")
    _require(isinstance(manifest_sha256, str) and len(manifest_sha256) == 64,
             "Manifest digest missing")
    cover, process = [], []
    for doc in sorted(docs, key=lambda row: row["document_id"]):
        doc_id = doc["document_id"]
        _require(doc_id in ner_counts and doc["phase"] in ("phase_1", "phase_2"),
                 "Unexpected document inventory")
        status, candidate, header_count, body_count = _process_evidence(doc)
        common = {
            "schema_version": REVIEW_SCHEMA,
            "source_manifest_sha256": manifest_sha256,
            "document_id": doc_id,
            "document_text_sha256": doc["text_sha256"],
            "phase": doc["phase"],
        }
        cover.append({
            **common, "task": "NER", "positive_spans": ner_counts[doc_id],
            "scope": "entire_document_all_54_effective_ner_labels",
            "review_status": "pending",
            "reviewed_labels": [],
            "reviewer_identifier": "",
            "evidence_reference": "",
            "decision_rationale": "",
        })
        process.append({
            **common, "process_candidate": candidate or "",
            "process_candidate_status": status,
            "header_candidate_count": header_count,
            "body_candidate_count": body_count,
            "review_status": "pending",
            "approved_primary_process_id": "",
            "reviewer_identifier": "",
            "evidence_reference": "",
            "decision_rationale": "",
        })
    return cover, process


def evaluate_human_reviews(
    docs: list[dict], labels: list[str], coverage: list[dict],
    processes: list[dict], manifest_sha256: str,
) -> dict[str, Any]:
    """Strictly verify review evidence consistency, not its factual truth.

    A manual attestation is *evidence*, not formal gold approval.
    Every document must appear exactly once in each review file.
    """
    ner_labels = set(labels)
    _require(len(ner_labels) == 54, "Expected 54 effective NER labels")
    by_id = {d["document_id"]: d for d in docs}
    _require(len(by_id) == len(docs) == 60, "Expected exactly 60 unique documents")
    summaries = {}
    process_groups: dict[str, list[str]] = defaultdict(list)
    for name, records in (("coverage", coverage), ("process", processes)):
        seen = set()
        statuses = Counter()
        phases = defaultdict(Counter)
        for row in records:
            doc_id = row.get("document_id")
            _require(doc_id in by_id and doc_id not in seen,
                     "Unknown or repeated document in " + name)
            seen.add(doc_id)
            doc = by_id[doc_id]
            _require(row.get("schema_version") == REVIEW_SCHEMA
                     and row.get("source_manifest_sha256") == manifest_sha256
                     and row.get("document_text_sha256") == doc["text_sha256"]
                     and row.get("phase") == doc["phase"],
                     "Review evidence does not match immutable source manifest")
            status = row.get("review_status")
            _require(status in (COVERAGE_STATUSES if name == "coverage"
                                else PROCESS_STATUSES),
                     "Unrecognized human review status")
            reviewer = row.get("reviewer_identifier")
            evidence = row.get("evidence_reference")
            rationale = row.get("decision_rationale")
            _require(all(isinstance(s, str) for s in (reviewer, evidence, rationale)),
                     "Malformed evidence strings")
            complete = status == ("attested_complete" if name == "coverage"
                                  else "verified")
            if status != "pending":
                _require(bool(reviewer.strip()) and bool(evidence.strip())
                         and bool(rationale.strip()),
                         "Nonpending review requires reviewer, reference and rationale")
            if name == "coverage":
                _require(row.get("task") == "NER"
                         and row.get("scope") == "entire_document_all_54_effective_ner_labels",
                         "Partial label coverage cannot certify full task")
                reviewed = row.get("reviewed_labels")
                _require(isinstance(reviewed, list)
                         and all(isinstance(l, str) and l in ner_labels for l in reviewed)
                         and len(set(reviewed)) == len(reviewed),
                         "Review labels must belong to the effective inventory")
                if complete:
                    _require(set(reviewed) == ner_labels,
                             "Complete review must explicitly cover all 54 NER labels")
                if status == "pending":
                    _require(not reviewed, "Pending review must not assert label coverage")
            else:
                candidate_status, candidate, header_count, body_count = _process_evidence(doc)
                _require(row.get("process_candidate") == (candidate or "")
                         and row.get("process_candidate_status") == candidate_status
                         and row.get("header_candidate_count") == header_count
                         and row.get("body_candidate_count") == body_count,
                         "Process candidate evidence changed")
                approved = row.get("approved_primary_process_id")
                _require(isinstance(approved, str), "Process ID must be a string")
                if complete:
                    _require(CNJ_RE.fullmatch(approved) is not None,
                             "Verified process must use canonical CNJ format")
                    process_groups[approved].append(doc_id)
                else:
                    _require(approved == "", "Unverified process must have no approved ID")
            statuses[status] += 1
            phases[doc["phase"]][status] += 1
        _require(seen == set(by_id), "Missing documents in " + name)
        summaries[name] = {
            "status_counts": dict(sorted(statuses.items())),
            "by_phase_status": {
                p: dict(sorted(counts.items())) for p, counts in sorted(phases.items())
            },
        }
    completely_reviewed = {
        r["document_id"] for r in coverage
        if r["review_status"] == "attested_complete"
    }
    verified_process = {
        r["document_id"] for r in processes
        if r["review_status"] == "verified"
    }
    candidate_documents = completely_reviewed & verified_process
    return {
        "schema_version": "ner01_ner02_review_evidence_report.v1",
        "kind": "human_attestation_consistency_only_not_gold",
        "source_manifest_sha256": manifest_sha256,
        **summaries,
        "documents_with_both_attestations": len(candidate_documents),
        "verified_process_group_count": len(process_groups),
        "verified_process_groups_with_multiple_documents": sum(
            len(ids) > 1 for ids in process_groups.values()
        ),
        "verified_process_documents_in_multidoc_groups": sum(
            len(ids) for ids in process_groups.values() if len(ids) > 1
        ),
        "gold_approval_inferred": False,
        "negative_O_labels_constructed": 0,
        "splits_created": 0,
        "training_ready": False,
        "limitations": [
            "human_attestation_requires_independent_quality_control",
            "original_provisional_corpus_remains_positive_only",
            "coverage_of_all_labels_must_be_reviewed_by_humans",
            "process_id_verification_is_not_a_frozen_split",
            "flat_bilou_cannot_encode_ner_overlaps",
        ],
    }


def run_review(
    snapshot: str | Path, output: str | Path, *, mode: str,
    coverage_review: str | Path | None = None,
    process_review: str | Path | None = None,
) -> dict:
    source, target = Path(snapshot).resolve(), Path(output).resolve()
    root = Path("data/processed").resolve()
    _require(source.is_relative_to(root) and target.is_relative_to(root)
             and not target.is_relative_to(source)
             and not source.is_relative_to(target),
             "Review evidence must remain under separate ignored data/processed directories")
    _require(mode in ("prepare", "check"), "Unsupported review operation")
    preflight = assess_provisional_corpus(source)
    docs = read_jsonl(source / "documents.jsonl")
    anns = read_jsonl(source / "annotations.jsonl")
    labels = [
        label for label in json.loads(
            (source / "effective_labels.json").read_text(encoding="utf-8")
        )["labels"] if label.startswith("ENT_")
    ]
    counts = Counter(a["document_id"] for a in anns if a["task"] == "NER")
    manifest_digest = preflight["report"]["source_manifest_sha256"]
    if mode == "prepare":
        _require(coverage_review is None and process_review is None,
                 "Prepare does not accept completed reviewer evidence")
        _require(target.suffix == "" and target.parent.is_dir()
                 and not target.exists(),
                 "Prepare requires a new ignored output directory")
        target.mkdir()
        review_coverage, review_process = initial_review_rows(
            docs, manifest_digest, labels, counts
        )
        _atomic_new(target / "ner_coverage_review.jsonl", review_coverage)
        _atomic_new(target / "process_identity_review.jsonl", review_process)
        summary = {
            "schema_version": REVIEW_SCHEMA,
            "source_manifest_sha256": manifest_digest,
            "document_count": len(docs),
            "ner_labels": len(labels),
            "coverage_review_status": "pending",
            "process_review_status": "pending",
            "training_ready": False,
            "note": "Local private worksheets. Review fields manually; never commit.",
        }
        (target / "review_manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary

    _require(coverage_review is not None and process_review is not None
             and target.suffix == ".json" and target.parent.is_dir()
             and not target.exists(), "Check needs both review files and a new JSON output")
    paths = [Path(coverage_review).resolve(), Path(process_review).resolve()]
    _require(all(p.is_file() and p.is_relative_to(root) for p in paths),
             "Human review evidence must be local files under data/processed")
    evaluated = evaluate_human_reviews(
        docs, labels, read_jsonl(paths[0]), read_jsonl(paths[1]),
        manifest_digest,
    )
    with target.open("x", encoding="utf-8") as handle:
        json.dump(evaluated, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    return evaluated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "check"), required=True)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--coverage-review", type=Path)
    parser.add_argument("--process-review", type=Path)
    args = parser.parse_args()
    result = run_review(
        args.snapshot, args.output, mode=args.mode,
        coverage_review=args.coverage_review,
        process_review=args.process_review,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
