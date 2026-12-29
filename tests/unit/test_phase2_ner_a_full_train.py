"""Offline checks for full-window silver training and weak-O group weighting."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from contextlib import chdir, contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from _mock_modules import patch_module_entries
from unittest.mock import patch

from legal_nlp.modeling.phase2_ner_a_full_train import (
    balanced_target_weights, collate_rows, epoch_batches, local_mlflow,
    prepare_full_training, run_full_training, train_epochs,
)
from legal_nlp.modeling.phase2_ner_a_train import label_vocabulary
from legal_nlp.modeling.synthetic_baseline import SyntheticCharacterTokenizer

VOCAB = label_vocabulary([f"ENT_TEST_{i:02}" for i in range(54)])


def doc(doc_id, phase="phase_2"):
    return {"document_id": doc_id, "phase": phase, "text": "ABCDEFGHIJKLMNOPQRSTUV"}


def positive(doc_id, region, start, end):
    return {"document_id": doc_id, "region_id": region, "phase": "phase_2",
            "task": "NER", "label": "ENT_TEST_00", "start": start, "end": end}


class CharacterTokenizer(SyntheticCharacterTokenizer):
    pad_token_id = 0


def fixture():
    docs = [doc("train1"), doc("train2"), doc("no_targets"), doc("held"),
            doc("p1", "phase_1")]
    annotations = {"train1": [positive("train1", "a", 0, 2),
                              positive("train1", "b", 15, 17)],
                   "train2": [positive("train2", "c", 4, 6)],
                   "held": [positive("held", "d", 0, 1)]}
    train_ids = {"train1", "train2", "no_targets"}
    return docs, annotations, train_ids, {"held"}


class FullPreparationTests(unittest.TestCase):
    def test_all_eligible_training_windows_and_actual_targets(self):
        docs, anns, train_ids, held = fixture()
        rows, report = prepare_full_training(
            CharacterTokenizer(), docs, train_ids, held, anns, {}, VOCAB,
            max_length=10, stride=3, pseudo_o_per_window=4,
        )
        self.assertEqual({window.document_id for window, _ in rows}, {"train1", "train2"})
        self.assertEqual(sum(1 for window, _ in rows if window.document_id == "train1"), 2)
        self.assertEqual(report["train_documents_prepared"], 3)
        self.assertEqual(report["train_documents_contributing"], 2)
        self.assertEqual(report["train_documents_without_eligible_windows"], 1)
        self.assertEqual(report["positive_token_targets_per_epoch"], 6)
        actual_o = sum(t == 0 for _, labels in rows for t in labels)
        self.assertEqual(report["weak_o_token_targets_per_epoch"], actual_o)
        self.assertNotIn("train1", json.dumps(report))
        self.assertNotIn("ABCDEFGHIJKLMNOP", json.dumps(report))

    def test_reject_overlap_or_phase_1_in_training(self):
        docs, anns, train_ids, held = fixture()
        kwargs = dict(max_length=10, stride=3, pseudo_o_per_window=4)
        with self.assertRaisesRegex(ValueError, "partition"):
            prepare_full_training(CharacterTokenizer(), docs, train_ids | held, held,
                                  anns, {}, VOCAB, **kwargs)
        with self.assertRaisesRegex(ValueError, "selection"):
            prepare_full_training(CharacterTokenizer(), docs, train_ids | {"p1"}, held,
                                  anns, {}, VOCAB, **kwargs)

    def test_epoch_shuffle_covers_all_rows_including_partial_batch(self):
        docs, anns, train_ids, held = fixture()
        rows, _ = prepare_full_training(CharacterTokenizer(), docs, train_ids, held, anns,
                                        {}, VOCAB, max_length=10, stride=3, pseudo_o_per_window=4)
        batches = epoch_batches(rows, 2, seed=42, epoch=0)
        self.assertEqual([len(b) for b in batches], [2, 1])
        expected = {(w.document_id, w.index) for w, _ in rows}
        for epoch in range(3):
            batch_rows = [row for batch in epoch_batches(rows, 2, seed=42, epoch=epoch)
                          for row in batch]
            self.assertEqual(len(batch_rows), len(rows))
            self.assertEqual({(w.document_id, w.index) for w, _ in batch_rows}, expected)
            self.assertEqual(epoch_batches(rows, 2, seed=42, epoch=epoch),
                             epoch_batches(rows, 2, seed=42, epoch=epoch))

    def test_weighted_mass_unchanged_by_negative_count(self):
        for positives, negatives in [(1, 64), (20, 2)]:
            targets = [[1] * positives + [0] * negatives + [-100] * 5]
            weights = balanced_target_weights(targets, weak_o_weight=.25, vocab_size=len(VOCAB))[0]
            self.assertAlmostEqual(sum(weights[:positives]), .8)
            self.assertAlmostEqual(sum(weights[positives:positives+negatives]), .2)
            self.assertEqual(weights[-5:], [0.0] * 5)
            self.assertAlmostEqual(sum(weights), 1)

    def test_positive_only_weighting_and_invalid_targets(self):
        targets = [[2, -100], [3, -100]]
        self.assertEqual(balanced_target_weights(targets, weak_o_weight=0, vocab_size=5),
                         [[.5, 0], [.5, 0]])
        with self.assertRaisesRegex(ValueError, "Negative-only"):
            balanced_target_weights([[0, -100]], weak_o_weight=.25, vocab_size=5)
        with self.assertRaisesRegex(ValueError, "positive weight"):
            balanced_target_weights([[1, 0]], weak_o_weight=0, vocab_size=5)
        with self.assertRaisesRegex(ValueError, "Invalid supervision"):
            balanced_target_weights([[1, 5]], weak_o_weight=.25, vocab_size=5)

    def test_dynamic_padding_ignored_and_weights_normalized(self):
        docs = [doc("one"), {"document_id": "two", "phase": "phase_2", "text": "ABCDE"}]
        anns = {"one": [positive("one", "a", 0, 2)], "two": [positive("two", "b", 0, 1)]}
        rows, _ = prepare_full_training(CharacterTokenizer(), docs, {"one", "two"}, {"hold"},
                                        anns, {}, VOCAB, max_length=10, stride=3,
                                        pseudo_o_per_window=4)
        batch = collate_rows(rows, pad_token_id=0, weak_o_weight=.25, vocab_size=len(VOCAB))
        self.assertEqual(len(batch["input_ids"][0]), len(batch["input_ids"][1]))
        self.assertIn(0, batch["attention_mask"][1])
        for mask, targets, weights in zip(batch["attention_mask"], batch["targets"], batch["weights"]):
            for m, t, w in zip(mask, targets, weights):
                if m == 0:
                    self.assertEqual(t, -100)
                if t == -100:
                    self.assertEqual(w, 0)
        self.assertAlmostEqual(sum(sum(w) for w in batch["weights"]), 1)


class LocalTrackingTests(unittest.TestCase):
    def test_tracking_disabled_does_not_import_mlflow(self):
        with patch_module_entries({"mlflow": None}):
            with local_mlflow(False, Path("."), {}) as tracker:
                self.assertIsNone(tracker)

    def test_mlflow_uses_local_sqlite_and_logs_aggregates_only(self):
        calls = []

        @contextmanager
        def start_run(**kwargs):
            calls.append(("start", kwargs))
            yield SimpleNamespace(info=SimpleNamespace(run_id="synthetic"))

        mlflow = SimpleNamespace(
            set_tracking_uri=lambda uri: calls.append(("tracking", uri)),
            autolog=lambda **kwargs: calls.append(("autolog", kwargs)),
            get_experiment_by_name=lambda name: None,
            create_experiment=lambda name, artifact_location: calls.append(
                ("artifact_root", artifact_location)) or "test",
            start_run=start_run,
            log_params=lambda params: calls.append(("params", params)),
            log_metrics=lambda metrics, **kwargs: calls.append(("metrics", metrics)),
        )
        with tempfile.TemporaryDirectory() as temp, patch_module_entries({"mlflow": mlflow}):
            root = Path(temp).resolve()
            with local_mlflow(True, root, {"weak_o_weight": .25}) as tracker:
                self.assertEqual(tracker["run_id"], "synthetic")
                tracker["log_metrics"]({"mean_train_loss": 1.0}, step=1)
        self.assertTrue(calls[0][1].startswith("sqlite:///"))
        self.assertIn("mlflow_ner_a.sqlite", calls[0][1])
        self.assertTrue(calls[2][1].startswith("file:"))
        self.assertEqual(calls[-1], ("metrics", {"mean_train_loss": 1.0}))


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch optional")
class TorchTrainingTests(unittest.TestCase):
    def test_full_real_torch_epochs_and_final_holdout(self):
        import torch

        # Real gradients and optimizer on synthetic documents; the model
        # substitutes a tiny head for the HF checkpoint (no network).
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(32, 8)
                self.head = torch.nn.Linear(8, len(VOCAB))

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(logits=self.head(self.embedding(input_ids % 32)))

        docs, anns, train_ids, held = fixture()
        annotations = [row for rows in anns.values() for row in rows]
        contract = {"ner_positive_spans": len(annotations)}
        fake_transformers = SimpleNamespace(AutoModelForTokenClassification=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: TinyModel()))
        prefix = "legal_nlp.modeling.phase2_ner_a_full_train."
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            root = Path("data/processed")
            snapshot = root / "synthetic"
            snapshot.mkdir(parents=True)
            contract_path = root / "contract.json"
            contract_path.write_text(json.dumps(contract), encoding="utf-8")
            (snapshot / "effective_labels.json").write_text(json.dumps({
                "labels": [tag[2:] for tag in VOCAB if tag.startswith("U-")],
            }), encoding="utf-8")
            with (patch_module_entries({"transformers": fake_transformers}),
                  patch(prefix + "assess_provisional_corpus", return_value={
                      "report": {"source_manifest_sha256": "fake"}, "overlap_rows": []}),
                  patch(prefix + "read_jsonl", side_effect=[docs, annotations]),
                  patch(prefix + "build_phase2_ab_protocol", return_value=contract),
                  patch(prefix + "fold_partition", return_value=(train_ids, held)),
                  patch(prefix + "load_fast_tokenizer", return_value=CharacterTokenizer()),
                  redirect_stdout(StringIO())):
                result = run_full_training(
                    snapshot, contract_path, experiment="NER01", encoder="bertimbau",
                    held_out_fold=0, epochs=2, batch_size=2, max_length=10, stride=3,
                    pseudo_o_per_window=4, weak_o_weight=.25, acknowledge_weak_o=True,
                    evaluate_held_out=True, use_mlflow=False,
                )
        self.assertEqual(result["epochs_completed"], 2)
        self.assertEqual(result["train_steps"], 4)
        self.assertEqual(result["eligible_training_windows"], 3)
        self.assertEqual(result["held_out_evaluation"]["documents_evaluated"], 1)
        self.assertEqual(result["held_out_evaluation"]["known_positive_spans"], 1)
        self.assertTrue(0 <= result["held_out_evaluation"]["raw_argmax_o_rate"] <= 1)
        self.assertFalse(result["training_ready"])
        self.assertIsNone(result["f1"])
        self.assertTrue(all(row["windows_trained"] == 3 for row in result["epoch_history"]))
        self.assertTrue(all(row["epoch_elapsed_seconds"] > 0
                            for row in result["epoch_history"]))
        self.assertGreater(result["timings"]["training_seconds"], 0)
        self.assertGreater(result["timings"]["heldout_evaluation_seconds"], 0)
        self.assertGreaterEqual(result["timings"]["total_elapsed_seconds"],
                                result["timings"]["training_seconds"])
        self.assertFalse(result["progress_enabled"])


if __name__ == "__main__":
    unittest.main()
