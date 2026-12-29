"""Consolidate the five local silver NER A full-training reports.

No training or inference, data uploads, document IDs, text or individual
predictions. Recall refers only to available positives. Unmatched predictions
are not certified false positives; precision and F1 remain unavailable.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from .phase2_ner_a_train import _require
from .phase2_ner_ab_protocol import ENCODERS, SCHEMA as CONTRACT_SCHEMA

COUNT_KEYS = (
    "known_positive_spans", "representable_known_positive_spans",
    "exact_known_matches", "exact_representable_matches",
    "predicted_unique_spans", "unadjudicated_predictions",
)
CONFIG_KEYS = (
    "experiment", "encoder", "phase", "epochs", "batch_size", "pseudo_o_per_window",
    "weak_o_weight", "seed", "split_seed", "max_length", "stride", "learning_rate",
)
SCHEMA = "phase2_ner_a_silver_balanced_full_train.v1"


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _counts(row: dict) -> Counter:
    _require(all(type(row.get(k)) is int and row[k] >= 0 for k in COUNT_KEYS),
             "Missing/invalid nonnegative span counts")
    k, r, m, mr, p, u = (row[key] for key in COUNT_KEYS)
    _require(r <= k and m <= k and mr <= min(m, r) and m - mr <= k - r
             and p >= m and u == p - m, "Inconsistent known/representable/prediction counts")
    expected = _metrics(Counter({key: row[key] for key in COUNT_KEYS}))
    for name in ("observed_exact_recall", "observed_exact_recall_representable",
                 "representation_coverage"):
        value, target = row.get(name), expected[name]
        _require((target is None and name in row and value is None) or
                 (target is not None and type(value) in (float, int)
                  and math.isclose(value, target, abs_tol=1e-12, rel_tol=1e-10)),
                 f"Inconsistent reported ratio: {name}")
    return Counter({key: row[key] for key in COUNT_KEYS})


def _metrics(counts: Counter) -> dict:
    k, r, m, mr, p, u = (counts[key] for key in COUNT_KEYS)
    return {
        **{key: counts[key] for key in COUNT_KEYS},
        "known_positives_not_recovered": k - m,
        "unrepresentable_under_flat_target_policy": k - r,
        "observed_exact_recall": _ratio(m, k),
        "observed_exact_recall_representable": _ratio(mr, r),
        "representation_coverage": _ratio(r, k),
    }


def _fold_expectations(contract: dict) -> dict[int, dict]:
    _require(contract.get("schema_version") == CONTRACT_SCHEMA
             and contract.get("phase") == "phase_2"
             and contract.get("documents") == 35
             and contract.get("ner_positive_spans") == 1138
             and contract.get("ner_labels_effective") == 54
             and contract.get("training_ready") is False,
             "Expected original Phase-2 silver A/B contract")
    partition = contract["partition"]
    _require(partition.get("seed") == 42 and partition.get("fold_count") == 5
             and partition.get("grouping_verified") is False, "Invalid fold contract")
    assignments = partition["assignments"]
    ids = {row["document_id"] for row in assignments}
    _require(len(assignments) == len(ids) == 35
             and all(type(row["fold_index"]) is int and row["fold_index"] in range(5)
                     and type(row["ner_positive_spans"]) is int and row["ner_positive_spans"] >= 0
                     for row in assignments), "Invalid private document assignments")
    expected = {}
    for fold in range(5):
        rows = [row for row in assignments if row["fold_index"] == fold]
        _require(bool(rows), "Empty fold in contract")
        expected[fold] = {
            "documents": len(rows),
            "known_positive_spans": sum(row["ner_positive_spans"] for row in rows),
        }
    _require(sum(row["known_positive_spans"] for row in expected.values()) == 1138,
             "Contract positive inventory does not sum to 1,138")
    return expected


def _distribution(values: list[float]) -> dict:
    return {
        "folds_with_support": len(values),
        "mean": statistics.mean(values) if values else None,
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values) if values else None, "max": max(values) if values else None,
    }


def _train_support(report: dict, labels: set[str]) -> Counter:
    tag_support = report["positive_tag_support_per_epoch"]
    _require(isinstance(tag_support, dict)
             and all(isinstance(tag, str) and len(tag) > 2 and tag[1] == "-"
                     and tag[0] in "BILU" and tag[2:] in labels
                     and type(n) is int and n > 0 for tag, n in tag_support.items()),
             "Invalid positive training tag support")
    counts = Counter()
    for tag, n in tag_support.items():
        counts[tag[2:]] += n
    _require(sum(counts.values()) == report["positive_token_targets_per_epoch"],
             "Training tag support does not sum to positive token targets")
    return counts


def consolidate_reports(reports: list[dict], contract: dict) -> dict:
    """Validate a complete, consistent five-fold run; add count-weighted recalls."""
    expected = _fold_expectations(contract)
    _require(len(reports) == 5 and all(type(report.get("held_out_fold")) is int
                                     for report in reports)
             and {report["held_out_fold"] for report in reports} == set(expected),
             "Exactly one full report is required for each fold 0 through 4")
    _require(all(all(key in report for key in CONFIG_KEYS)
                 and isinstance(report.get("held_out_evaluation"), dict)
                 for report in reports),
             "Use the complete local JSON reports, not the abbreviated console summaries")
    config = {key: reports[0][key] for key in CONFIG_KEYS}
    _require((config["experiment"] == "NER01" and config["encoder"] == "bertimbau") or
             (config["experiment"] == "NER02" and config["encoder"] in ENCODERS
              and config["encoder"] != "bertimbau"), "Invalid NER A experiment/encoder")
    _require(config["phase"] == "phase_2" and config["split_seed"] == 42
             and type(config["epochs"]) is int and config["epochs"] > 0
             and type(config["batch_size"]) is int and config["batch_size"] > 0,
             "Invalid fixed-budget run configuration")
    aggregate = Counter()
    label_totals: dict[str, Counter] = {}
    train_token_totals = Counter()
    train_folds = Counter()
    label_eval_folds = Counter()
    label_known_without_train = Counter()
    fold_rows = []
    labels: set[str] | None = None
    for report in sorted(reports, key=lambda r: r["held_out_fold"]):
        fold = report["held_out_fold"]
        _require(report.get("schema_version") == SCHEMA
                 and all(report.get(key) == value for key, value in config.items())
                 and report.get("source_manifest_sha256") == contract["source_manifest_sha256"]
                 and report.get("held_out_evaluation_performed") is True
                 and report.get("training_ready") is False
                 and report.get("gold_approved") is False
                 and report.get("all_eligible_windows_per_epoch") is True
                 and report.get("selection_on_holdout_in_current_run") is False
                 and report.get("epochs_completed") == config["epochs"],
                 "Mixed, incomplete, stale or non-silver full reports")
        ev = report["held_out_evaluation"]
        _require(ev.get("train_eval_document_ids_disjoint") is True
                 and ev.get("split_leakage_absence_certified") is False
                 and ev.get("all_held_out_windows_evaluated") is True
                 and ev.get("negative_coverage_verified") is False
                 and ev.get("unmatched_predictions_are_false_positives") is False
                 and all(key in ev and ev[key] is None
                         for key in ("precision", "f1", "false_positives")),
                 "Evaluation must retain positive-known silver limitations")
        counts = _counts(ev)
        _require(counts["known_positive_spans"] == expected[fold]["known_positive_spans"]
                 and ev["documents_evaluated"] == expected[fold]["documents"]
                 and report["held_out_document_count"] == expected[fold]["documents"]
                 and report["train_document_count"] == 35 - expected[fold]["documents"]
                 and report["train_documents_prepared"] == report["train_document_count"],
                 "Report does not match fold document/positive inventory")
        windows = report["eligible_training_windows"]
        _require(type(windows) is int and windows > 0 and report["train_steps"] ==
                 config["epochs"] * math.ceil(windows / config["batch_size"]),
                 "Incomplete training step coverage")
        current_labels = set(ev["by_label"])
        _require(len(current_labels) == 54 and all(isinstance(x, str) and x.startswith("ENT_")
                                                  for x in current_labels),
                 "Expected 54 effective NER labels in each report")
        if labels is None:
            labels = current_labels
            label_totals = {label: Counter() for label in labels}
        _require(current_labels == labels, "Effective label inventories differ")
        support = _train_support(report, labels)
        per_fold = Counter()
        for label in sorted(labels):
            row = _counts(ev["by_label"][label])
            per_fold.update(row)
            label_totals[label].update(row)
            train_token_totals[label] += support[label]
            train_folds[label] += support[label] > 0
            label_eval_folds[label] += row["known_positive_spans"] > 0
            if support[label] == 0:
                label_known_without_train[label] += row["known_positive_spans"]
        _require(all(per_fold[key] == counts[key] for key in COUNT_KEYS),
                 "Per-label counts do not sum to fold totals")
        aggregate.update(counts)
        elapsed = report.get("timings", {}).get("total_elapsed_seconds")
        _require(elapsed is None or (type(elapsed) in (int, float)
                 and math.isfinite(elapsed) and elapsed > 0), "Invalid reported duration")
        fold_rows.append({
            "fold": fold, "held_out_documents": ev["documents_evaluated"],
            "train_documents": report["train_document_count"],
            "eligible_training_windows": windows, "train_steps": report["train_steps"],
            "total_elapsed_seconds": elapsed, "device": report.get("device"),
            **_metrics(counts),
        })
    _require(aggregate["known_positive_spans"] == 1138
             and sum(row["held_out_documents"] for row in fold_rows) == 35,
             "Combined held-out inventory does not match Phase 2")
    by_label = []
    for label in sorted(label_totals):
        row = _metrics(label_totals[label])
        by_label.append({
            "label": label, **row,
            "folds_with_known_positive_support": label_eval_folds[label],
            "folds_with_positive_training_tag_support": train_folds[label],
            "positive_training_token_targets_summed_across_folds_per_epoch":
                train_token_totals[label],
            "heldout_known_spans_in_folds_without_positive_training_tag_support":
                label_known_without_train[label],
        })
    supported = [row for row in by_label if row["known_positive_spans"]]
    measured = [row["total_elapsed_seconds"] for row in fold_rows
                if row["total_elapsed_seconds"] is not None]
    return {
        "schema_version": "phase2_ner_a_silver_cv_summary.v1",
        "configuration": config, "source_manifest_sha256": contract["source_manifest_sha256"],
        "folds": fold_rows, "held_out_documents_across_folds": 35,
        "train_steps_across_folds": sum(row["train_steps"] for row in fold_rows),
        "aggregate": _metrics(aggregate),
        "fold_observed_recall_distribution": _distribution([
            row["observed_exact_recall"] for row in fold_rows
            if row["observed_exact_recall"] is not None]),
        "fold_representable_recall_distribution": _distribution([
            row["observed_exact_recall_representable"] for row in fold_rows
            if row["observed_exact_recall_representable"] is not None]),
        "label_summary": {
            "effective_labels": len(by_label),
            "labels_with_known_positive_support": len(supported),
            "labels_without_known_positive_support": len(by_label) - len(supported),
            "labels_with_at_least_one_exact_match": sum(row["exact_known_matches"] > 0
                                                       for row in supported),
            "supported_labels_with_zero_exact_matches": sum(row["exact_known_matches"] == 0
                                                             for row in supported),
            "macro_observed_recall_supported_labels": statistics.mean(
                row["observed_exact_recall"] for row in supported) if supported else None,
            "heldout_known_spans_in_folds_without_positive_training_tag_support":
                sum(label_known_without_train.values()),
        },
        "by_label": by_label,
        "timing": {
            "folds_with_measured_duration": len(measured),
            "total_measured_seconds": sum(measured) if measured else None,
            "mean_measured_seconds_per_fold": statistics.mean(measured) if measured else None,
            "all_five_folds_timed": len(measured) == 5,
        },
        "precision": None, "f1": None, "false_positives": None,
        "negative_coverage_verified": False, "split_leakage_absence_certified": False,
        "training_ready": False, "gold_approved": False, "scientific_benchmark": False,
        "fold0_previously_observed": True,
        "interpretation": "Exploratory out-of-fold recall of known silver positives only; "
                          "the fold 0 results informed protocol development. "
                          "Unmatched predictions are unadjudicated, not false positives.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--reports", nargs=5, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-csv", type=Path, required=True)
    args = parser.parse_args()
    root = Path("data/processed").resolve()
    inputs = [args.contract.resolve(), *[path.resolve() for path in args.reports]]
    outputs = [args.output.resolve(), args.label_csv.resolve()]
    _require(len(set(inputs + outputs)) == len(inputs + outputs)
             and all(path.is_relative_to(root) and path.is_file() for path in inputs)
             and all(path.is_relative_to(root) and path.parent.is_dir()
                     and not path.exists() for path in outputs)
             and outputs[0].suffix.lower() == ".json" and outputs[1].suffix.lower() == ".csv",
             "Distinct local inputs and new JSON/CSV outputs must stay under data/processed")
    contract = json.loads(inputs[0].read_text(encoding="utf-8"))
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in inputs[1:]]
    result = consolidate_reports(reports, contract)
    with outputs[0].open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    with outputs[1].open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["by_label"][0]))
        writer.writeheader()
        writer.writerows(result["by_label"])
    print(json.dumps({
        "configuration": result["configuration"], "aggregate": result["aggregate"],
        "label_summary": result["label_summary"],
        "fold_observed_recall_distribution": result["fold_observed_recall_distribution"],
        "timing": result["timing"], "training_ready": False,
        "output": str(outputs[0]), "label_csv": str(outputs[1]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
