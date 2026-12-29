"""Synthetic, dependency-free CV aggregation contract checks."""
from __future__ import annotations

import copy
import csv
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from legal_nlp.modeling.phase2_ner_a_cv_summary import (
    CONFIG_KEYS, COUNT_KEYS, SCHEMA, _metrics, consolidate_reports, main,
)
from legal_nlp.modeling.phase2_ner_ab_protocol import SCHEMA as CONTRACT_SCHEMA

LABELS = [f"ENT_TEST_{i:02d}" for i in range(54)]
FOLD_COUNTS = [220, 225, 230, 235, 228]


def counts(k, r, m, mr, p):
    return Counter(dict(zip(COUNT_KEYS, (k, r, m, mr, p, p-m))))


def fixtures():
    assignments = []
    reports = []
    config = dict(zip(CONFIG_KEYS, (
        "NER01", "bertimbau", "phase_2", 3, 2, 16, .25, 42, 42, 512, 128, 2e-5,
    )))
    for fold, k in enumerate(FOLD_COUNTS):
        assignments.extend({
            "document_id": f"private-{fold}-{i}", "fold_index": fold,
            "ner_positive_spans": k if i == 0 else 0,
        } for i in range(7))
        # Class 0 partially recovered, class 1 miss, class 2 no support;
        # class 3 known positives but absent from training tag inventory.
        rows = {label: counts(0, 0, 0, 0, 0) for label in LABELS}
        rows[LABELS[0]] = counts(k-5, k-7, 100, 99, 130)
        rows[LABELS[1]] = counts(3, 3, 0, 0, 4)
        rows[LABELS[2]] = counts(0, 0, 0, 0, 1)
        rows[LABELS[3]] = counts(2, 1, 1, 1, 1)
        total = sum(rows.values(), Counter())
        ev = {
            **_metrics(total),
            "by_label": {label: _metrics(row) for label, row in rows.items()},
            "documents_evaluated": 7, "train_eval_document_ids_disjoint": True,
            "split_leakage_absence_certified": False, "all_held_out_windows_evaluated": True,
            "negative_coverage_verified": False, "unmatched_predictions_are_false_positives": False,
            "precision": None, "f1": None, "false_positives": None,
        }
        report = {
            "schema_version": SCHEMA, **config, "source_manifest_sha256": "fake-manifest",
            "held_out_fold": fold, "held_out_document_count": 7, "train_document_count": 28,
            "train_documents_prepared": 28, "eligible_training_windows": 17,
            "train_steps": 27, "epochs_completed": 3,
            "held_out_evaluation_performed": True, "held_out_evaluation": ev,
            "training_ready": False, "gold_approved": False,
            "all_eligible_windows_per_epoch": True, "selection_on_holdout_in_current_run": False,
            "positive_tag_support_per_epoch": {"U-"+LABELS[0]: 9, "B-"+LABELS[1]: 1},
            "positive_token_targets_per_epoch": 10, "device": "cpu",
        }
        if fold:
            report["timings"] = {"total_elapsed_seconds": 100.0 + fold}
        reports.append(report)
    contract = {
        "schema_version": CONTRACT_SCHEMA, "phase": "phase_2", "documents": 35,
        "ner_positive_spans": 1138, "ner_labels_effective": 54, "training_ready": False,
        "source_manifest_sha256": "fake-manifest",
        "partition": {"seed": 42, "fold_count": 5, "grouping_verified": False,
                      "assignments": assignments},
    }
    return reports, contract


class CVSummaryTests(unittest.TestCase):
    def test_counts_pooled_across_all_folds_and_macro_distinct(self):
        reports, contract = fixtures()
        result = consolidate_reports(list(reversed(reports)), contract)
        aggregate = result["aggregate"]
        self.assertEqual(aggregate["known_positive_spans"], 1138)
        self.assertEqual(aggregate["exact_known_matches"], 505)
        self.assertEqual(aggregate["observed_exact_recall"], 505/1138)
        self.assertEqual(aggregate["exact_representable_matches"], 500)
        self.assertEqual(aggregate["unadjudicated_predictions"], 175)
        self.assertEqual(result["held_out_documents_across_folds"], 35)
        self.assertEqual(result["train_steps_across_folds"], 135)
        self.assertNotEqual(result["fold_observed_recall_distribution"]["mean"],
                            aggregate["observed_exact_recall"])
        self.assertEqual(result["timing"]["folds_with_measured_duration"], 4)
        self.assertEqual(result["timing"]["total_measured_seconds"], 410)
        self.assertFalse(result["timing"]["all_five_folds_timed"])
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["f1"])
        self.assertNotIn("private-", json.dumps(result))

    def test_per_label_support_zero_recall_and_unseen_training(self):
        reports, contract = fixtures()
        result = consolidate_reports(reports, contract)
        by_label = {row["label"]: row for row in result["by_label"]}
        self.assertEqual(by_label[LABELS[1]]["observed_exact_recall"], 0)
        self.assertIsNone(by_label[LABELS[2]]["observed_exact_recall"])
        self.assertEqual(by_label[LABELS[2]]["unadjudicated_predictions"], 5)
        self.assertEqual(by_label[LABELS[3]]["folds_with_positive_training_tag_support"], 0)
        self.assertEqual(by_label[LABELS[3]][
            "heldout_known_spans_in_folds_without_positive_training_tag_support"], 10)
        self.assertEqual(result["label_summary"]["supported_labels_with_zero_exact_matches"], 1)
        self.assertEqual(result["label_summary"]["labels_without_known_positive_support"], 51)
        self.assertEqual(result["label_summary"]["labels_with_at_least_one_exact_match"], 2)

    def test_reject_missing_or_duplicate_fold(self):
        reports, contract = fixtures()
        for bad in (reports[:4], reports[:4] + [reports[0]]):
            with self.assertRaisesRegex(ValueError, "Exactly one"):
                consolidate_reports(bad, contract)

    def test_reject_hyperparameter_change_or_stale_manifest(self):
        reports, contract = fixtures()
        for key, value in (("weak_o_weight", .5), ("source_manifest_sha256", "stale")):
            bad = copy.deepcopy(reports)
            bad[2][key] = value
            with self.assertRaisesRegex(ValueError, "Mixed"):
                consolidate_reports(bad, contract)

    def test_reject_per_label_nonconservation_or_unverified_negative_claim(self):
        reports, contract = fixtures()
        bad = copy.deepcopy(reports)
        bad[0]["held_out_evaluation"]["by_label"][LABELS[2]] = _metrics(counts(0, 0, 0, 0, 2))
        with self.assertRaisesRegex(ValueError, "Per-label counts"):
            consolidate_reports(bad, contract)
        bad = copy.deepcopy(reports)
        bad[0]["held_out_evaluation"]["precision"] = .8
        with self.assertRaisesRegex(ValueError, "silver limitations"):
            consolidate_reports(bad, contract)

    def test_cli_writes_private_json_and_csv_without_overwriting(self):
        reports, contract = fixtures()
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            root = Path("data/processed")
            root.mkdir(parents=True)
            path = root / "contract.json"
            path.write_text(json.dumps(contract), encoding="utf-8")
            paths = []
            for report in reports:
                p = root / f"f{report['held_out_fold']}.json"
                p.write_text(json.dumps(report), encoding="utf-8")
                paths.append(str(p))
            output, label_csv = root / "summary.json", root / "labels.csv"
            argv = ["summary", "--contract", str(path), "--reports", *paths,
                    "--output", str(output), "--label-csv", str(label_csv)]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                main()
                with self.assertRaisesRegex(ValueError, "new JSON/CSV"):
                    main()
            self.assertEqual(json.loads(output.read_text())["aggregate"]["known_positive_spans"],
                             1138)
            with label_csv.open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 54)


if __name__ == "__main__":
    unittest.main()
