"""Offline contract checks; no private corpus, actual accelerators or MLflow."""
import unittest
import tempfile
import json
from contextlib import contextmanager, chdir
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from legal_nlp.modeling.phase2_ner_ab_protocol import ENCODERS, SCHEMA
from legal_nlp.modeling.phase2_ner_colab_preflight import audit_encoder, run
from legal_nlp.modeling.phase2_ner_experiment_support import (
    experiment_matrix, hardware_inventory, nested_fold_partition, silver_tracking_metrics,
)
from legal_nlp.modeling.synthetic_baseline import SyntheticCharacterTokenizer


class HardwareTests(unittest.TestCase):
    def test_cuda_selected_without_initializing_xla(self):
        seen = []

        def importer(name):
            seen.append(name)
            return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                                        device_count=lambda: 2))

        result = hardware_inventory(importer, {})
        self.assertEqual(seen, ["torch"])
        self.assertEqual(result["preferred_runtime"], "cuda")
        self.assertEqual(result["legacy_training_device"], "cuda")
        self.assertEqual(result["cuda_device_count"], 2)

    def test_tpu_is_preferred_but_legacy_trainers_are_not_claimed_ready(self):
        def importer(name):
            if name == "torch":
                return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                                            device_count=lambda: 1))
            if name == "torch_tpu":
                raise ModuleNotFoundError("torch_tpu", name="torch_tpu")
            return SimpleNamespace(device_type=lambda: "TPU")

        result = hardware_inventory(importer, {"PJRT_DEVICE": "TPU"})
        self.assertEqual(result["preferred_runtime"], "tpu")
        self.assertTrue(result["tpu_available"])
        self.assertIsNone(result["legacy_training_device"])
        self.assertFalse(result["current_trainers_support_tpu"])

    def test_missing_xla_does_not_silently_train_cpu_on_tpu_runtime(self):
        def importer(name):
            if name == "torch":
                return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
            raise ImportError

        result = hardware_inventory(importer, {"COLAB_TPU_ADDR": "present"})
        self.assertFalse(result["tpu_available"])
        self.assertEqual(result["tpu_probe"], "ImportError")
        self.assertIsNone(result["legacy_training_device"])

    def test_cpu_and_missing_torch(self):
        result = hardware_inventory(
            lambda _: SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)), {})
        self.assertEqual(result["legacy_training_device"], "cpu")

        def absent(_):
            raise ImportError

        self.assertIsNone(hardware_inventory(absent, {})["legacy_training_device"])


class MatrixTests(unittest.TestCase):
    def test_all_50_jobs_and_distinct_validation_fold(self):
        matrix = experiment_matrix()
        self.assertEqual(len(matrix), 50)
        self.assertEqual({r["encoder"] for r in matrix}, set(ENCODERS))
        self.assertEqual(len({(r["encoder"], r["architecture"], r["outer_fold"])
                              for r in matrix}), 50)
        self.assertTrue(all(r["outer_fold"] != r["validation_fold"] for r in matrix))

    def test_nested_split_disjoint_and_complete(self):
        docs = [{"document_id": str(i), "phase": "phase_2"} for i in range(35)]
        contract = {"schema_version": SCHEMA, "phase": "phase_2", "documents": 35,
                    "ner_positive_spans": 1138, "partition": {
                        "grouping_verified": False,
                        "assignments": [{"document_id": str(i), "fold_index": i % 5}
                                        for i in range(35)]}}
        for outer in range(5):
            split = nested_fold_partition(contract, docs, outer_fold=outer)
            self.assertEqual(len(split["inner_train"]), 21)
            self.assertEqual(len(split["inner_validation"]), 7)
            self.assertEqual(len(split["outer_test"]), 7)
            self.assertFalse(split["inner_train"] & split["outer_test"])
            self.assertFalse(split["inner_validation"] & split["outer_test"])
            self.assertEqual(split["inner_train"] | split["inner_validation"],
                             split["outer_train"])
        with self.assertRaises(ValueError):
            nested_fold_partition(contract, docs, outer_fold=1, validation_fold=1)


class TrackingTests(unittest.TestCase):
    def test_only_whitelisted_silver_metrics_and_non_null_labels(self):
        result = silver_tracking_metrics({
            "observed_exact_recall": .5, "f1": .9, "precision": .8,
            "document_id": "private", "by_label": {
                "ENT_A": {"observed_exact_recall": .5, "known_positive_spans": 2},
                "ENT_B": {"observed_exact_recall": None, "known_positive_spans": 0},
            }})
        self.assertEqual(result["heldout_observed_exact_recall"], .5)
        self.assertEqual(result["heldout_label_ENT_A_known_positive_spans"], 2)
        self.assertEqual(result["heldout_label_ENT_B_known_positive_spans"], 0)
        self.assertNotIn("heldout_label_ENT_B_observed_exact_recall", result)
        self.assertNotIn("heldout_f1", result)
        self.assertNotIn("heldout_precision", result)
        self.assertNotIn("private", str(result))


class GeometryPreflightTests(unittest.TestCase):
    def test_geometry_success_and_blocked_document_accounted(self):
        docs = [{"document_id": "ok", "phase": "phase_2", "text": "ABCDE"},
                {"document_id": "space", "phase": "phase_2", "text": "A BCD"}]
        annotations = {
            d["document_id"]: [{"document_id": d["document_id"], "phase": "phase_2",
                                "task": "NER", "label": "ENT_A",
                                "region_id": d["document_id"], "start": 2, "end": 4}]
            for d in docs}
        reports = audit_encoder(SyntheticCharacterTokenizer(), docs, annotations, {},
                                ["O", "B-ENT_A", "I-ENT_A", "L-ENT_A", "U-ENT_A"],
                                max_length=10, stride=3, max_width=8,
                                span_geometry_policy="strict_v1")
        span = reports["span_globalpointer"]
        self.assertEqual(span["documents_blocked"], 1)
        self.assertEqual(span["documents_scanned"], 1)
        self.assertEqual(span["known_positive_spans"], 2)
        self.assertEqual(span["known_positive_spans_in_blocked_documents"], 1)
        self.assertEqual(span["representable_known_positive_spans"], 1)
        self.assertEqual(span["coverage_on_scanned_documents"], 1.0)
        self.assertEqual(span["known_inventory_coverage_lower_bound"], .5)
        self.assertFalse(span["geometry_compatible_all_documents"])
        self.assertEqual(reports["token_bilou"]["documents_total"], 2)
        self.assertNotIn("space", str(reports))


    def test_atomic_preflight_accepts_whitespace_context_and_keeps_known_positive(self):
        docs = [{"document_id": "a", "phase": "phase_2", "text": "A BCD"}]
        annotations = {"a": [{"document_id": "a", "phase": "phase_2", "task": "NER",
                              "label": "ENT_A", "region_id": "r", "start": 2, "end": 4}]}
        report = audit_encoder(SyntheticCharacterTokenizer(), docs, annotations, {},
                               ["O", "B-ENT_A", "I-ENT_A", "L-ENT_A", "U-ENT_A"],
                               max_length=10, stride=3, max_width=8)
        span = report["span_globalpointer"]
        self.assertTrue(span["geometry_compatible_all_documents"])
        self.assertEqual(span["documents_blocked"], 0)
        self.assertEqual(span["representable_known_positive_spans"], 1)

    def test_every_encoder_gets_mandatory_mlflow_run_even_on_load_failure(self):
        docs = [{"document_id": str(i), "phase": "phase_2"} for i in range(35)]
        annotations = [{"document_id": str(i % 35), "phase": "phase_2", "task": "NER"}
                       for i in range(1138)]
        fixture = {"report": {"source_manifest_sha256": "fake"}, "overlap_rows": []}
        calls = []

        @contextmanager
        def tracker(enabled, root, params, *, experiment_name):
            self.assertTrue(enabled)
            self.assertEqual(experiment_name, "phase2_ner_colab_geometry_preflight")
            record = {"encoder": params["encoder"]}
            calls.append(record)
            def log_metrics(metrics, step):
                record.update(metrics)
                self.assertEqual(step, 0)
            yield {"run_id": params["encoder"], "log_metrics": log_metrics}

        def tokenizer(checkpoint, *, allow_download):
            if checkpoint == ENCODERS["norberto"]:
                raise OSError("unavailable")
            return object()

        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            snapshot = Path("data/processed/snapshot")
            snapshot.mkdir(parents=True)
            contract = snapshot.parent / "contract.json"
            contract.write_text("{}", encoding="utf-8")
            (snapshot / "effective_labels.json").write_text(json.dumps({"labels":[]}),
                                                               encoding="utf-8")
            with (patch("legal_nlp.modeling.phase2_ner_colab_preflight.assess_provisional_corpus",
                        return_value=fixture),
                  patch("legal_nlp.modeling.phase2_ner_colab_preflight.read_jsonl",
                        side_effect=[docs, annotations]),
                  patch("legal_nlp.modeling.phase2_ner_colab_preflight.build_phase2_ab_protocol",
                        return_value={}),
                  patch("legal_nlp.modeling.phase2_ner_colab_preflight.label_vocabulary",
                        return_value=[]),
                  patch("legal_nlp.modeling.phase2_ner_colab_preflight.hardware_inventory",
                        return_value={"preferred_runtime":"cpu"}),
                  patch("legal_nlp.modeling.phase2_ner_colab_preflight.local_mlflow",
                        side_effect=tracker),
                  patch("legal_nlp.modeling.phase2_ner_colab_preflight.load_fast_tokenizer",
                        side_effect=tokenizer),
                  patch("legal_nlp.modeling.phase2_ner_colab_preflight.audit_encoder",
                        return_value={"token_bilou":{"documents_scanned":35}})):
                report = run(snapshot, contract, encoders=list(ENCODERS))
        self.assertEqual(len(calls), 5)
        self.assertEqual([r["encoder"] for r in calls], list(ENCODERS))
        self.assertEqual(next(r for r in calls if r["encoder"] == "norberto")[
            "tokenizer_loaded"], 0)
        self.assertEqual(sum(r["tokenizer_loaded"] for r in calls), 4)
        self.assertFalse(report["model_training_performed"])
        self.assertFalse(report["training_ready"])
        self.assertIsNone(report["f1"])


if __name__ == "__main__":
    unittest.main()
