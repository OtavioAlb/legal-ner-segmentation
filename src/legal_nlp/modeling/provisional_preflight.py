"""Fail-closed, read-only preflight for a provisional *positive-only* legal corpus.

Produces local aggregate diagnostics, not training targets, 'O' labels,
approved process groups, splits, checkpoints, or benchmark metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from ..io.jsonl import read_jsonl

TASKS = {"NER": "ENT_", "SEG": "SEG_"}
CNJ_RE = re.compile(r"^\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}$")
CNJ_IN_TEXT_RE = re.compile(r"(?<!\d)\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}(?!\d)")
EXPECTED_KIND = "provisional_positive_inventory"


class ProvisionalPreflightError(ValueError):
    """Input data or safety contract is inconsistent."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ProvisionalPreflightError(message)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    _check(isinstance(value, dict), f"Expected JSON object: {path.name}")
    return value


def _verified_inventory_files(source: Path, manifest: dict) -> dict[str, str]:
    stored = manifest.get("output_sha256")
    _check(isinstance(stored, dict) and bool(stored),
           "Manifest has no output file checksums")
    expected = {}
    for key, digest in stored.items():
        _check(isinstance(key, str), "Invalid manifest relative path")
        # The generator uses str(Path.relative_to(...)): Windows emits backslashes.
        normalized = key.replace("\\", "/")
        parts = PurePosixPath(normalized)
        _check(not parts.is_absolute() and ".." not in parts.parts
               and parts.as_posix() == normalized
               and normalized not in expected, "Unsafe or repeated manifest path")
        expected[normalized] = digest
    actual_paths = set()
    for path in source.rglob("*"):
        _check(not path.is_symlink(), "Symlink in provisional snapshot")
        if path.is_file() and path.name != "dataset_manifest.json":
            actual_paths.add(path.relative_to(source).as_posix())
    _check(set(expected) == actual_paths, "Snapshot files differ from manifest")
    for relative, digest in sorted(expected.items()):
        part = PurePosixPath(relative)
        _check(not part.is_absolute() and ".." not in part.parts
               and part.as_posix() == relative, "Unsafe manifest path")
        _check(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
               is not None, "Invalid snapshot SHA-256")
        _check(_sha(source / relative) == digest,
               f"Snapshot checksum mismatch: {relative}")
    for name in ("documents.jsonl", "annotations.jsonl",
                 "effective_labels.json", "frequencias_por_label.csv"):
        _check(name in expected, f"Missing snapshot artifact: {name}")
    _check((source / "phase2_evidence").is_dir(),
           "Missing Phase 2 evidence directory")
    return expected


def _process_evidence(doc: dict) -> tuple[str, str | None, int, int]:
    """Return conservative candidate evidence; no group is verified or frozen.

    Examine the document heading before body-wide citations. A unique CNJ-like
    string in the heading is only a candidate, not an approved case identity.
    """
    text = doc["text"]
    all_candidates = set(CNJ_IN_TEXT_RE.findall(text))
    heading_candidates = set(CNJ_IN_TEXT_RE.findall(text[:2500]))
    raw = doc.get("process_id")
    if raw is not None and raw != "":
        if not isinstance(raw, str) or not CNJ_RE.fullmatch(raw.strip()):
            return "invalid_format", None, len(heading_candidates), len(all_candidates)
        return "candidate_unverified", raw.strip(), len(heading_candidates), len(all_candidates)
    if len(heading_candidates) == 1:
        return ("header_unique_candidate_unverified", next(iter(heading_candidates)),
                len(heading_candidates), len(all_candidates))
    if len(heading_candidates) > 1:
        return "header_multiple_candidates", None, len(heading_candidates), len(all_candidates)
    if all_candidates:
        return "body_only_candidates", None, 0, len(all_candidates)
    return "missing", None, 0, 0


def assess_provisional_corpus(source: str | Path) -> dict:
    """Validate the immutable snapshot and return safe in-memory diagnostics.

    No real-data loss masks, splits or token-level targets are constructed.
    Outputs contain identifiers/offsets only (never document or span text).
    """
    source = Path(source).resolve()
    _check(source.is_dir(), "Provisional corpus directory does not exist")
    manifest_path = source / "dataset_manifest.json"
    manifest = _read_json(manifest_path)
    _check(manifest.get("kind") == EXPECTED_KIND,
           "Requires provisional_positive_inventory, not diagnostic or gold")
    for field in ("training_ready", "splits_frozen", "formal_gold_approval"):
        _check(manifest.get(field) is False, f"Invalid blocked status: {field}")
    _check(manifest.get("unlabeled_policy") == "unknown_not_negative",
           "Absent labels must be unknown_not_negative")
    _verified_inventory_files(source, manifest)

    taxonomy = _read_json(source / "effective_labels.json")
    labels = taxonomy.get("labels")
    _check(isinstance(labels, list) and len(labels) == 65
           and len(set(labels)) == 65
           and all(isinstance(x, str) and x.startswith(("ENT_", "SEG_"))
                   for x in labels), "Expected 65 unique effective labels")
    counts = Counter("NER" if label.startswith("ENT_") else "SEG"
                     for label in labels)
    _check(counts == {"NER": 54, "SEG": 11},
           "Effective taxonomy must contain 54 NER and 11 SEG labels")
    _check(manifest.get("effective_label_count") == dict(counts),
           "Manifest effective label counts disagree")
    _check(not any(label.startswith("SEG_DECISAO_VOTO_") for label in labels),
           "Legacy voting segments are excluded from effective taxonomy")
    allowed = set(labels)

    documents = read_jsonl(source / "documents.jsonl")
    annotations = read_jsonl(source / "annotations.jsonl")
    _check(len(documents) == manifest.get("document_count") == 60,
           "Expected 60 provisional documents")
    _check(len(annotations) == manifest.get("annotation_count") == 4394,
           "Expected 4394 provisional positive spans")
    docs = {}
    doc_phase = Counter()
    process_status = Counter()
    process_rows = []
    process_candidates: dict[str, list[str]] = defaultdict(list)
    for d in documents:
        _check(isinstance(d, dict), "Invalid document record")
        doc_id = d.get("document_id")
        phase = d.get("phase")
        content = d.get("text")
        _check(isinstance(doc_id, str) and bool(doc_id)
               and doc_id not in docs and phase in ("phase_1", "phase_2")
               and doc_id.startswith(phase + ":")
               and isinstance(content, str) and bool(content),
               "Invalid or repeated document identity")
        _check(d.get("text_sha256") == hashlib.sha256(
            content.encode("utf-8")).hexdigest(), "Document SHA-256 mismatch")
        docs[doc_id] = d
        doc_phase[phase] += 1
        status, process, header_count, total_count = _process_evidence(d)
        process_status[status] += 1
        if process is not None:
            process_candidates[process].append(doc_id)
        process_rows.append({
            "document_id": doc_id, "phase": phase,
            "idacordao": d.get("idacordao") or "",
            "process_id_candidate": process or "",
            "linkage_status": status,
            "header_candidate_count": header_count,
            "document_candidate_count": total_count,
            "group_approved": "false",
        })
    _check(doc_phase == {"phase_1": 25, "phase_2": 35},
           "Unexpected document distribution by phase")
    _check(manifest.get("document_count_by_phase") == dict(doc_phase),
           "Document phase counts disagree with manifest")

    spans_by_task: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_label = Counter()
    by_phase_task = Counter()
    seen_regions = set()
    seen_geometry = set()
    for a in annotations:
        _check(isinstance(a, dict), "Invalid annotation")
        doc_id = a.get("document_id")
        _check(isinstance(doc_id, str) and doc_id in docs,
               "Annotation has unknown document")
        doc = docs[doc_id]
        label = a.get("label")
        task = a.get("task")
        start, end = a.get("start"), a.get("end")
        region = a.get("region_id")
        _check(isinstance(label, str) and label in allowed
               and task in TASKS and label.startswith(TASKS[task]),
               "Annotation label outside effective task taxonomy")
        _check(type(start) is int and type(end) is int
               and 0 <= start < end <= len(doc["text"])
               and a.get("text") == doc["text"][start:end],
               "Invalid annotation geometry or text")
        _check(a.get("phase") == doc["phase"]
               and a.get("status") == "consolidated"
               and a.get("source_status") == "provisional_positive_only"
               and isinstance(region, str) and region.startswith("pc_")
               and isinstance(a.get("provenance"), dict)
               and bool(a["provenance"].get("sources")),
               "Invalid provisional annotation provenance/status")
        identity = (doc_id, region)
        geometry = (doc_id, label, start, end)
        _check(identity not in seen_regions and geometry not in seen_geometry,
               "Duplicate region or canonical span")
        seen_regions.add(identity)
        seen_geometry.add(geometry)
        spans_by_task[doc_id, task].append(a)
        by_label[label] += 1
        by_phase_task[doc["phase"], task] += 1
    expected_phase_task = {
        (row["phase"], row["task"]): row["count"]
        for row in manifest.get("by_phase_task", [])
    }
    _check(dict(by_phase_task) == expected_phase_task,
           "Phase/task counts disagree with manifest")

    conflicts = []
    affected: set[tuple[str, str]] = set()
    affected_regions: set[tuple[str, str]] = set()
    for (doc_id, task), spans in sorted(spans_by_task.items()):
        ordered = sorted(spans, key=lambda a: (a["start"], a["end"], a["label"]))
        for i, left in enumerate(ordered):
            for right in ordered[i + 1:]:
                if right["start"] >= left["end"]:
                    break
                affected.add((doc_id, task))
                affected_regions.add((doc_id, left["region_id"]))
                affected_regions.add((doc_id, right["region_id"]))
                if left["start"] == right["start"] and left["end"] == right["end"]:
                    relation = "same_interval_different_label"
                elif ((left["start"] <= right["start"]
                       and left["end"] >= right["end"])
                      or (right["start"] <= left["start"]
                          and right["end"] >= left["end"])):
                    relation = "nested"
                else:
                    relation = "partial_overlap"
                conflicts.append({
                    "document_id": doc_id, "task": task, "relation": relation,
                    "left_region_id": left["region_id"],
                    "left_label": left["label"],
                    "left_start": left["start"], "left_end": left["end"],
                    "right_region_id": right["region_id"],
                    "right_label": right["label"],
                    "right_start": right["start"], "right_end": right["end"],
                    "automatic_resolution": False,
                })

    eligible = []
    for doc_id in sorted(docs):
        for task in TASKS:
            rows = spans_by_task.get((doc_id, task), [])
            candidates = sum((doc_id, a["region_id"]) not in affected_regions
                             for a in rows)
            eligible.append({
                "document_id": doc_id, "phase": docs[doc_id]["phase"],
                "task": task, "positive_inventory_count": len(rows),
                "positive_without_detected_same_task_overlap": candidates,
                "positive_in_same_task_overlap": len(rows) - candidates,
                "coverage_certified": False, "negative_O_certified": False,
                "unlabeled_policy": "unknown_not_negative",
                "training_eligible": False, "evaluation_eligible": False,
                "reason": "provisional_positive_inventory_is_not_complete_gold",
            })

    label_rows = []
    for label in labels:
        task = "NER" if label.startswith("ENT_") else "SEG"
        items = [a for rows in spans_by_task.values()
                 for a in rows if a["label"] == label]
        doc_support = len({a["document_id"] for a in items})
        label_rows.append({
            "task": task, "label": label, "total_spans": by_label[label],
            "document_support": doc_support,
            "phase_1_spans": sum(a["phase"] == "phase_1" for a in items),
            "phase_2_spans": sum(a["phase"] == "phase_2" for a in items),
            "primary_evaluation_candidate": str(doc_support >= 10).lower(),
            "evaluation_certified": "false",
        })
    _check(sum(row["total_spans"] for row in label_rows) == len(annotations),
           "Label support totals disagree with annotations")
    process_groups = {
        key: sorted(values) for key, values in sorted(process_candidates.items())
        if len(values) > 1
    }
    overlap_relation_counts = Counter((row["task"], row["relation"]) for row in conflicts)
    overlap_impacted_by_task = {
        task: sum((doc_id, span["region_id"]) in affected_regions
                  for (doc_id, t), spans in spans_by_task.items()
                  if t == task for span in spans)
        for task in TASKS
    }
    report = {
        "schema_version": "provisional_modeling_preflight.v1",
        "kind": "read_only_positive_inventory_preflight",
        "source_manifest_sha256": _sha(manifest_path),
        "corpus_version": manifest.get("corpus_version"),
        "document_count": len(documents),
        "annotation_count": len(annotations),
        "label_count": dict(counts),
        "positive_spans_by_task": dict(Counter({
            task: sum(n for (phase, t), n in by_phase_task.items() if task == t)
            for task in TASKS
        })),
        "document_task_rows": len(eligible),
        "process_linkage_status": dict(sorted(process_status.items())),
        "process_candidate_duplicate_groups": len(process_groups),
        "process_candidate_documents_in_duplicate_groups": sum(
            len(x) for x in process_groups.values()
        ),
        "same_task_overlap_pairs": len(conflicts),
        "same_task_overlap_pairs_by_task_relation": [
            {"task": task, "relation": relation, "pairs": count}
            for (task, relation), count in sorted(overlap_relation_counts.items())
        ],
        "same_task_overlap_document_tasks": len(affected),
        "same_task_overlap_document_tasks_by_task": {
            task: sum(t == task for (_, t) in affected) for task in TASKS
        },
        "spans_affected_by_overlap": len(affected_regions),
        "spans_affected_by_overlap_by_task": overlap_impacted_by_task,
        "potential_primary_evaluation_labels_by_task": {
            task: sum(row["task"] == task and row["document_support"] >= 10
                      for row in label_rows) for task in TASKS
        },
        "training_ready": False, "formal_gold_approval": False,
        "splits_frozen": False,
        "negative_O_labels_constructed": 0,
        "token_training_targets_constructed": 0,
        "approved_process_groups_constructed": 0,
        "blockers": [
            "provisional_positives_not_complete_gold",
            "no_certified_negative_O_coverage",
            "same_task_overlaps_require_architecture_review",
            "process_identifiers_not_verified_or_missing",
            "no_grouped_frozen_splits",
            "no_encoder_representability_for_this_corpus",
            "formal_gold_approval_missing",
        ],
        "policy": (
            "All unlabeled positions are unknown, never O. Overlaps retained; "
            "positive inventory is not certified gold. Process IDs are candidate "
            "evidence only. No splits, target labels, training or benchmark."
        ),
    }
    return {
        "report": report,
        "process_rows": sorted(process_rows, key=lambda x: x["document_id"]),
        "overlap_rows": conflicts,
        "label_rows": sorted(label_rows, key=lambda x: (x["task"], x["label"])),
        "eligibility_rows": eligible,
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    _check(bool(rows), "Refusing empty CSV schema")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_provisional_preflight(source: str | Path, output: str | Path) -> dict:
    """Only write derived metadata beneath ignored data/processed/, atomically."""
    source = Path(source).resolve()
    output = Path(output).resolve()
    allowed = Path("data/processed").resolve()
    _check(source.is_relative_to(allowed), "Source must be under data/processed")
    _check(output.is_relative_to(allowed) and output != allowed
           and not output.is_relative_to(source)
           and not source.is_relative_to(output),
           "Output must be a separate ignored data/processed directory")
    _check(output.parent.is_dir() and not output.exists(),
           "Output parent must exist, output must not")
    result = assess_provisional_corpus(source)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".preflight_") as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        _write_json(staging / "eligibility_report.json", {
            **result["report"], "document_tasks": result["eligibility_rows"],
        })
        _write_csv(staging / "process_linkage_report.csv", result["process_rows"])
        with (staging / "overlap_conflicts.jsonl").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            for row in result["overlap_rows"]:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        _write_csv(staging / "label_support_report.csv", result["label_rows"])
        _write_json(staging / "modeling_preflight_manifest.json", {
            "schema_version": "provisional_modeling_preflight_manifest.v1",
            "kind": "derived_read_only_diagnostics",
            "source_manifest_sha256": result["report"]["source_manifest_sha256"],
            "training_ready": False, "splits_frozen": False,
            "formal_gold_approval": False,
            "outputs_sha256": {
                file.name: _sha(file) for file in sorted(staging.iterdir())
                if file.is_file()
            },
        })
        # Move complete output only after all files/checksums were written.
        _check(not output.exists(), "Output appeared during preflight")
        os.rename(staging, output)
    return result["report"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = write_provisional_preflight(args.snapshot, args.output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
