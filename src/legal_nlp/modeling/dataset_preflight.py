"""Read-only model-dataset preflight for NER01/NER02/SEG01.

Input is a verified diagnostic snapshot and aggregate representability report.
This module must NEVER approve gold, freeze splits, create token labels, or
write training examples. Every diagnostic snapshot remains training-ineligible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..datasets.readiness import analyze_readiness
from ..io.jsonl import read_jsonl


class DatasetPreflightError(ValueError):
    """A diagnostic report, dataset, or experiment contract is inconsistent."""


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise DatasetPreflightError("Expected a JSON object")
    return parsed


def assess_dataset_preflight(
    snapshot: Path | str,
    representability: Path | str,
    experiments: Path | str,
) -> dict[str, Any]:
    """Cross-check provenance and coverage; emit aggregate blockers only."""
    snapshot, representability, experiments = (
        Path(snapshot), Path(representability), Path(experiments)
    )
    readiness = analyze_readiness(snapshot)
    audit = _read(representability)
    cfg = _read(experiments)
    if (cfg.get("status") != "design_only"
            or cfg.get("training_ready") is not False):
        raise DatasetPreflightError("Experiments must remain design-only")
    if (audit.get("schema_version") != "bilou_representability_diagnostic.v1"
            or audit.get("kind") != "read_only_aggregate_diagnostic"
            or audit.get("training_ready") is not False
            or audit.get("gold_approval") is not False
            or audit.get("splits_frozen") is not False
            or audit.get("text_or_offsets_exported") is not False):
        raise DatasetPreflightError("Invalid nontraining representability contract")
    if audit.get("experiment_config_sha256") != _digest(experiments):
        raise DatasetPreflightError("Experiment config SHA-256 mismatch")
    files = audit.get("source", {}).get("input_sha256", {})
    for name in ("dataset_manifest.json", "documents.jsonl", "annotations.jsonl"):
        if files.get(name) != _digest(snapshot / name):
            raise DatasetPreflightError("Representability source SHA-256 mismatch")
    if audit.get("documents") != readiness["document_count"]:
        raise DatasetPreflightError("Diagnostic document count mismatch")
    if audit.get("total_source_annotation_rows") != readiness["annotation_count"]:
        raise DatasetPreflightError("Diagnostic annotation count mismatch")

    source_status = Counter({
        (item["phase"], item["task"], item["status"]): item["count"]
        for item in audit["annotation_status_counts"]
    })
    if sum(source_status.values()) != readiness["annotation_count"]:
        raise DatasetPreflightError("Diagnostic status totals mismatch")
    view = audit.get("source", {}).get("view")
    if view not in {"snapshot_original_labels", "phase1_vote_harmonized"}:
        raise DatasetPreflightError("Unrecognized diagnostic label view")
    # Harmonization can change NER/SEG task for Phase-1 vote labels, but
    # cannot change phase/status totals. Verify them against source rows.
    actual_rows = read_jsonl(snapshot / "annotations.jsonl")
    source_phase_status = Counter(
        (row["phase"], row["status"]) for row in actual_rows
    )
    audited_phase_status = Counter()
    for (phase, task, status), n in source_status.items():
        audited_phase_status[(phase, status)] += n
    if source_phase_status != audited_phase_status:
        raise DatasetPreflightError("Phase/status counts differ from source")
    if view == "snapshot_original_labels":
        source_task_status = Counter(
            (row["task"], row["status"]) for row in actual_rows
        )
        audited_task_status = Counter()
        for (phase, task, status), n in source_status.items():
            audited_task_status[(task, status)] += n
        if source_task_status != audited_task_status:
            raise DatasetPreflightError("Task/status counts differ from source")

    candidates = sum(
        n for (_, _, status), n in source_status.items()
        if status in ("consolidated", "pending_review")
    )
    encoders = cfg.get("encoder_benchmark", {}).get("encoders", [])
    expected_keys = [entry["key"] for entry in encoders]
    if len(expected_keys) != 5 or len(set(expected_keys)) != 5:
        raise DatasetPreflightError("Expected five distinct encoder contracts")
    reported = audit.get("encoders")
    if not isinstance(reported, list) or [e["encoder"] for e in reported] != expected_keys:
        raise DatasetPreflightError("Encoder order/membership mismatch")

    results = []
    all_analyzed = True
    for entry in reported:
        status = entry["status"]
        summary = Counter(entry.get("annotation_alignment", {}))
        if status in {"analyzed", "partial"}:
            if any(type(value) is not int or value < 0 for value in summary.values()):
                raise DatasetPreflightError("Invalid alignment counts")
            if sum(summary.values()) != candidates:
                raise DatasetPreflightError("Missing or duplicate annotation diagnostics")
            if "by_label_status" not in entry:
                raise DatasetPreflightError(
                    "Legacy representability report: by_label_status is missing "
                    f"for encoder {entry['encoder']}. Re-run bilou_representability "
                    "with the current code and a NEW output filename; "
                    "do not overwrite the original report."
                )
            detailed = entry["by_label_status"]
            if not isinstance(detailed, list):
                raise DatasetPreflightError("Invalid by_label_status: expected a list")
            label_total = 0
            reason_counts = Counter()
            for item in detailed:
                if (not isinstance(item, dict)
                        or item.get("task") not in {"NER", "SEG"}
                        or item.get("status") not in {"consolidated", "pending_review"}
                        or not isinstance(item.get("label"), str)
                        or not item["label"].startswith(
                            "ENT_" if item["task"] == "NER" else "SEG_"
                        )
                        or not isinstance(item.get("category"), str)
                        or type(item.get("count")) is not int
                        or item["count"] <= 0):
                    raise DatasetPreflightError("Invalid by_label_status entry")
                label_total += item["count"]
                reason_counts[item["category"]] += item["count"]
            if label_total != candidates:
                raise DatasetPreflightError(
                    f"Per-label support coverage mismatch for encoder "
                    f"{entry['encoder']}: expected {candidates}, got {label_total}. "
                    "Check for a stale or incomplete representability report."
                )
            if reason_counts != summary:
                raise DatasetPreflightError(
                    f"Per-label category totals mismatch for encoder {entry['encoder']}"
                )
        elif status == "tokenizer_load_failed":
            all_analyzed = False
            if summary or entry.get("by_label_status"):
                raise DatasetPreflightError("Failed tokenizer cannot report alignment")
        else:
            raise DatasetPreflightError("Unexpected tokenizer audit status")
        if status != "analyzed":
            all_analyzed = False
        individual = summary.get("individually_representable", 0)
        local = entry.get("document_counts", {}).get("no_local_obstruction_rows", 0)
        if type(local) is not int or not 0 <= local <= individual:
            raise DatasetPreflightError("Invalid local obstruction count")
        results.append({
            "encoder": entry["encoder"],
            "audit_status": status,
            "candidate_rows": candidates,
            "individually_representable_rows": individual,
            "individual_representability_fraction": (
                round(individual / candidates, 6) if candidates else None
            ),
            "rows_without_observed_local_obstruction": local,
            "upper_bound_only": True,
        })

    blockers = set(readiness["blockers"])
    blockers.update((
        "diagnostic_snapshot_not_gold",
        "no_formally_approved_gold_artifact",
        "no_approved_grouped_splits",
        "no_complete_document_negative_label_certificate",
    ))
    if not all_analyzed:
        blockers.add("not_all_tokenizers_analyzed")
    if any(e["individually_representable_rows"] < candidates for e in results):
        blockers.add("some_spans_unrepresentable_in_flat_bilou")
    if any(e["rows_without_observed_local_obstruction"]
           < e["individually_representable_rows"] for e in results):
        blockers.add("observed_flat_bilou_structural_conflicts")
    return {
        "schema_version": "modeling_dataset_preflight.v1",
        "kind": "read_only_preflight",
        "training_ready": False,
        "gold_approval": False,
        "splits_frozen": False,
        "source_view": audit["source"]["view"],
        "readiness_manifest_sha256": _digest(snapshot / "dataset_manifest.json"),
        "representability_report_sha256": _digest(representability),
        "experiments_sha256": _digest(experiments),
        "document_count": readiness["document_count"],
        "source_annotation_rows": readiness["annotation_count"],
        "diagnostic_candidate_rows": candidates,
        "pending_review_rows": readiness["annotation_status_counts"].get("pending_review", 0),
        "encoders": results,
        "blockers": sorted(blockers),
        "policy": (
            "Diagnostic only. No train/dev/test split, token-level training label, "
            "negative O assumption, gold promotion or supervised dataset created. "
            "Representability is an upper-bound screening property, not accuracy."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--representability", required=True, type=Path)
    parser.add_argument(
        "--experiments", type=Path, default=Path("configs/model_experiments.v1.json")
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    local_root = Path("data/processed").resolve()
    if target.suffix.lower() != ".json" or not target.is_relative_to(local_root):
        raise ValueError("Output must be local JSON under ignored data/processed/")
    if not target.parent.is_dir():
        raise FileNotFoundError("Output parent directory must already exist")
    result = assess_dataset_preflight(
        args.snapshot, args.representability, args.experiments,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({
        "schema_version": result["schema_version"],
        "training_ready": False,
        "document_count": result["document_count"],
        "diagnostic_candidate_rows": result["diagnostic_candidate_rows"],
        "blockers": result["blockers"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
