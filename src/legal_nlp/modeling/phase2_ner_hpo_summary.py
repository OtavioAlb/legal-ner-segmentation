"""Aggregate only completed outer-fold silver HPO refits; mandatory MLflow."""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from .phase2_ner_a_full_train import local_mlflow
from .phase2_ner_ab_protocol import ENCODERS
from .phase2_ner_experiment_support import silver_tracking_metrics
from .phase2_ner_hpo import ARCHITECTURES, SCHEMA
from .phase2_ner_hpo_state import digest_json, read_json, write_json

COUNTS = ("known_positive_spans", "representable_known_positive_spans", "exact_known_matches",
          "exact_representable_matches", "predicted_unique_spans", "unadjudicated_predictions")


def aggregate(rows):
    if len(rows) != 5:
        raise ValueError("Five completed outer folds required")
    totals = Counter()
    labels = {}
    for row in rows:
        items = [row, *row["by_label"].values()]
        for item in items:
            if not all(type(item[k]) is int and item[k] >= 0 for k in COUNTS):
                raise ValueError("Invalid fold metric counts")
            k, r, m, mr, p, u = (item[x] for x in COUNTS)
            if not (r <= k and m <= min(k, p) and mr <= min(m, r)
                    and m - mr <= k - r and u == p - m):
                raise ValueError("Inconsistent fold counts")
        for k in COUNTS:
            if sum(item[k] for item in row["by_label"].values()) != row[k]:
                raise ValueError("Per-label counts differ from fold totals")
        totals.update({k: row[k] for k in COUNTS})
        if labels and set(labels) != set(row["by_label"]):
            raise ValueError("Inconsistent vocabulary across folds")
        for label, item in row["by_label"].items():
            labels.setdefault(label, Counter()).update({k: item[k] for k in COUNTS})
    if totals["known_positive_spans"] != 1138 or len(labels) != 54:
        raise ValueError("Expected full Phase-2 known positive inventory and vocabulary")

    def metrics(c):
        k, r, m, mr, p, u = (c[x] for x in COUNTS)
        return {**dict(c), "known_positives_not_recovered": k - m,
                "observed_exact_recall": m / k if k else None,
                "observed_exact_recall_representable": mr / r if r else None,
                "representation_coverage": r / k if k else None}
    by_label = {label: metrics(c) for label, c in sorted(labels.items())}
    supported = [r["observed_exact_recall"] for r in by_label.values()
                 if r["known_positive_spans"]]
    fold_recall = [r["exact_known_matches"] / r["known_positive_spans"] for r in rows
                   if r["known_positive_spans"]]
    return {**metrics(totals), "by_label": by_label,
            "macro_observed_recall_supported_labels": statistics.mean(supported),
            "fold_observed_recall_mean": statistics.mean(fold_recall),
            "fold_observed_recall_sample_sd": statistics.stdev(fold_recall) if len(fold_recall)>1 else None,
            "precision": None, "f1": None, "false_positives": None,
            "negative_coverage_verified": False}


def summarize(group):
    protocol = read_json(group / "protocol.json")
    if protocol["schema"] != SCHEMA or protocol["synthetic_only"]:
        raise ValueError("Only real silver HPO groups may be consolidated")
    results = []
    for architecture in ARCHITECTURES:
        for encoder in ENCODERS:
            folds = []
            for fold in range(5):
                base = group / architecture / encoder / f"fold_{fold}"
                path = base / "refit" / "result.json"
                if not path.is_file():
                    continue
                result = read_json(path)
                identity = result["identity"]
                selection = read_json(base / "selection.json")
                if (identity["stage"] != "outer_refit" or identity["architecture"] != architecture
                        or identity["encoder"] != encoder or identity["outer_fold"] != fold
                        or identity["selection_sha256"] != digest_json(selection)
                        or identity["protocol"] != digest_json(protocol)
                        or not result["finished"] or result["training_ready"] is not False):
                    raise ValueError("Invalid completed outer result")
                if architecture == "span_globalpointer":
                    evaluation = result["outer_evaluation"]
                    if (identity["decision_threshold"] != selection["decision_threshold"]
                            or evaluation["decision_threshold"] != selection["decision_threshold"]
                            or evaluation["threshold_selection_scope"] != "frozen_internal_validation"
                            or "threshold_calibration" in evaluation):
                        raise ValueError("Span outer threshold was not frozen on internal validation")
                folds.append(result["outer_evaluation"])
            row = {"encoder": encoder, "architecture": architecture, "folds_completed": len(folds)}
            if len(folds) == 5:
                row["aggregate"] = aggregate(folds)
                params = {"encoder": encoder, "architecture": architecture,
                          "protocol_sha256": digest_json(protocol), "training_ready": False}
                with local_mlflow(True, group, params, experiment_name="phase2_ner_hpo_cv_summary") as tracker:
                    ev = row["aggregate"]
                    metrics = silver_tracking_metrics(ev, prefix="cv")
                    metrics.update({k: ev[k] for k in ("macro_observed_recall_supported_labels",
                         "fold_observed_recall_mean", "fold_observed_recall_sample_sd") if ev[k] is not None})
                    tracker["log_metrics"](metrics, step=0)
                    row["mlflow_local_run_id"] = tracker["run_id"]
            results.append(row)
    return {"schema_version": "phase2_ner_hpo_outer_cv_summary.v2", "group": group.name,
            "protocol_sha256": digest_json(protocol),
            "span_training_policy": protocol["span_training_policy"],
            "training_ready": False, "scientific_benchmark": False, "precision": None, "f1": None,
            "complete_encoder_architecture_pairs": sum("aggregate" in r for r in results),
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path("data/processed").resolve()
    group = (root / "phase2_ner_hpo" / args.group).resolve()
    target = args.output.resolve()
    if (not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.group) or not group.is_relative_to(root)
            or not target.is_relative_to(root) or not target.parent.is_dir()
            or target.suffix.lower() != ".json" or target.exists()):
        raise ValueError("Invalid study group or new summary output")
    # Do not read/write partially updated SQLite state while a training session owns the group.
    from .phase2_ner_hpo_state import single_writer
    with single_writer(group):
        result = summarize(group)
        write_json(target, result)
    print(json.dumps({"complete_encoder_architecture_pairs": result["complete_encoder_architecture_pairs"],
                      "output": str(target)}, indent=2))


if __name__ == "__main__":
    main()
