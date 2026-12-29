"""Offline synthetic tests: holdout evaluation never adjudicates unknown text."""
from __future__ import annotations

import itertools
import tempfile
from contextlib import chdir, contextmanager
from pathlib import Path
from types import SimpleNamespace
from _mock_modules import patch_module_entries
from unittest.mock import patch
import json
import random
import unittest

from legal_nlp.modeling.bilou_inference import constrained_bilou_decode
from legal_nlp.modeling.hf_tokenizer_adapter import encode_windows, tokenize_document
from legal_nlp.modeling.phase2_ner_a_evaluation import (
    infer_document_spans, positive_known_scores, reference_from_projected_rows,
)
from legal_nlp.modeling.phase2_ner_a_train import (
    evaluate_positive_holdout, label_vocabulary, prepare_silver_doc, train_fold_smoke,
)
from legal_nlp.modeling.synthetic_baseline import SyntheticCharacterTokenizer
from legal_nlp.modeling.token_alignment import Span

A, B = "ENT_TEST_00", "ENT_TEST_01"
VOCAB = label_vocabulary([f"ENT_TEST_{i:02}" for i in range(54)])


def row(tag, vocabulary=VOCAB):
    return [9.0 if v == tag else -9.0 for v in vocabulary]


def annotation(doc_id, region, start, end, label=A):
    return {"document_id": doc_id, "phase": "phase_2", "task": "NER",
            "region_id": region, "label": label, "start": start, "end": end}


def span(doc_id, start, end, label=A):
    return Span(doc_id, "NER", label, start, end)


class PositiveKnownTests(unittest.TestCase):
    def test_exact_recall_and_unadjudicated_predictions(self):
        known = {span("a", 1, 3), span("a", 3, 5), span("b", 1, 3)}
        repr_known = {span("a", 1, 3), span("b", 1, 3)}
        predicted = {span("a", 1, 3), span("a", 3, 5),
                     span("a", 1, 3, B), span("b", 10, 11), span("a", 3, 4)}
        result = positive_known_scores(known, repr_known, predicted, labels=[A, B])
        self.assertEqual(result["observed_exact_recall"], 2/3)
        self.assertEqual(result["observed_exact_recall_representable"], .5)
        self.assertEqual(result["unadjudicated_predictions"], 3)
        self.assertEqual(result["known_positives_not_recovered"], 1)
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["f1"])
        self.assertIsNone(result["false_positives"])
        self.assertIsNone(result["by_label"][B]["observed_exact_recall"])
        self.assertEqual(result["by_label"][B]["unadjudicated_predictions"], 1)

    def test_no_positive_support_is_not_zero_recall(self):
        result = positive_known_scores(set(), set(), {span("a", 0, 1)}, labels=[A])
        self.assertIsNone(result["observed_exact_recall"])
        self.assertIsNone(result["observed_exact_recall_representable"])
        self.assertEqual(result["unadjudicated_predictions"], 1)

    def test_representable_requires_subset(self):
        with self.assertRaisesRegex(ValueError, "subset"):
            positive_known_scores(set(), {span("a", 0, 1)}, set(), labels=[A])

    def test_inference_uses_each_owned_token_and_cross_window_spans(self):
        tokenizer = SyntheticCharacterTokenizer()
        text = "ABCDEFGHIJKLMNO"
        doc = tokenize_document(tokenizer, "held", text)
        windows = encode_windows(tokenizer, doc, max_length=10, stride=3)
        # Cross the ownership seam at token 8 without splitting the entity.
        target = {6: "B-"+A, 7: "I-"+A, 8: "L-"+A, 12: "U-"+B}
        calls = []

        def predict(w):
            calls.append(w.index)
            # Unowned context intentionally disagrees with the owning window.
            return [row(target.get(i, "O") if owns else "U-"+B)
                    for i, owns in zip(w.global_token_indices, w.loss_mask)]

        predicted, invalid = infer_document_spans(doc, text, windows, VOCAB, predict)
        self.assertEqual(predicted, {span("held", 6, 9), span("held", 12, 13, B)})
        self.assertEqual(invalid, 0)
        self.assertEqual(len(calls), len(windows))
        with self.assertRaisesRegex(ValueError, "Missing held-out"):
            infer_document_spans(doc, text, windows[:1], VOCAB, predict)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            infer_document_spans(doc, text, [*windows, windows[0]], VOCAB, predict)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            infer_document_spans(doc, text, windows, VOCAB,
                                 lambda w: [[float("nan")]*len(VOCAB) for _ in w.input_ids])

    def test_recover_projected_targets_without_certifying_o(self):
        tokenizer = SyntheticCharacterTokenizer()
        doc = {"document_id": "held", "phase": "phase_2", "text": "ABCDEFGHIJKLMNO"}
        positives = [annotation("held", "a", 0, 2), annotation("held", "b", 4, 8),
                     annotation("held", "c", 6, 9, B)]
        rows, counts = prepare_silver_doc(tokenizer, doc, positives, {"b", "c"}, VOCAB,
                                          max_length=10, stride=3)
        tokenized = tokenize_document(tokenizer, "held", doc["text"])
        reference = reference_from_projected_rows(tokenized, doc["text"], rows, VOCAB)
        self.assertEqual(reference, {span("held", 0, 2)})
        self.assertEqual(counts["positive_projected_spans"], 1)

    def test_holdout_evaluates_all_docs_and_no_train_or_phase1(self):
        tokenizer = SyntheticCharacterTokenizer()
        train, held, empty, phase1 = "private-train", "private-held", "private-empty", "private-p1"
        docs = [{"document_id": doc_id, "phase": "phase_2", "text": "ABCDEFGHIJKLMNO"}
                for doc_id in (train, held, empty)]
        docs.append({"document_id": phase1, "phase": "phase_1", "text": "ABCDEFGHIJKLMNO"})
        annotations = {
            held: [annotation(held, "a", 0, 2), annotation(held, "b", 4, 8),
                   annotation(held, "c", 6, 9, B)],
        }
        visited = []

        def predict(w):
            visited.append(w.document_id)
            target = {0: "B-"+A, 1: "L-"+A, 12: "U-"+B}
            return [row(target.get(i, "O")) for i in w.global_token_indices]

        report = evaluate_positive_holdout(
            tokenizer, docs, {train}, {held, empty}, annotations, {held: {"b", "c"}},
            VOCAB, predict, max_length=10, stride=3,
        )
        self.assertEqual(set(visited), {held, empty})
        self.assertEqual(report["documents_evaluated"], 2)
        self.assertEqual(report["windows_evaluated"], len(visited))
        self.assertEqual(report["known_positive_spans"], 3)
        self.assertEqual(report["representable_known_positive_spans"], 1)
        self.assertEqual(report["exact_known_matches"], 1)
        self.assertEqual(report["observed_exact_recall"], 1/3)
        self.assertEqual(report["observed_exact_recall_representable"], 1)
        self.assertEqual(report["unadjudicated_predictions"], 3)
        serialized = json.dumps(report)
        self.assertNotIn("private-", serialized)
        self.assertNotIn("ABCDEFGHI", serialized)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            evaluate_positive_holdout(tokenizer, docs, {train}, {train}, {}, {},
                                      VOCAB, predict, max_length=10, stride=3)
        with self.assertRaisesRegex(ValueError, "selection"):
            evaluate_positive_holdout(tokenizer, docs, {train}, {phase1}, {}, {},
                                      VOCAB, predict, max_length=10, stride=3)


class TrainingIntegrationTests(unittest.TestCase):
    def test_opt_in_inference_is_after_training_and_has_no_targets_or_gradients(self):
        # Synthetic stand-ins for HF and torch: exercise actual trainer flow,
        # without using a checkpoint, private documents or an accelerator.
        events = []
        state = {"mode": None, "no_grad": False}

        class Value:
            def __init__(self, value):
                self.value = value

            def item(self):
                return self.value

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self.value

            def backward(self):
                if state["mode"] != "train" or state["no_grad"]:
                    raise AssertionError("Backward outside training")
                events.append("backward")

        class Model:
            def to(self, device):
                return self

            def parameters(self):
                return []

            def train(self):
                state["mode"] = "train"

            def eval(self):
                events.append("eval_mode")
                state["mode"] = "eval"

            def __call__(self, *, input_ids, attention_mask, **kwargs):
                if state["mode"] == "train":
                    self_check = "labels" in kwargs and ord("T") in input_ids[0]
                    if not self_check or state["no_grad"]:
                        raise AssertionError("Held-out data or missing targets in training")
                    return SimpleNamespace(loss=Value(1.0))
                if kwargs or not state["no_grad"] or ord("T") in input_ids[0]:
                    raise AssertionError("Evaluation not isolated")
                events.append("inference")
                return SimpleNamespace(logits=[Value([
                    row("U-"+A if token == ord("E") else "O") for token in input_ids[0]
                ])])

        class Optimizer:
            def __init__(self, parameters, lr):
                pass

            def zero_grad(self):
                pass

            def step(self):
                if state["mode"] != "train":
                    raise AssertionError("Optimizer called during evaluation")
                events.append("step")

        @contextmanager
        def no_grad():
            state["no_grad"] = True
            try:
                yield
            finally:
                state["no_grad"] = False

        torch = SimpleNamespace(
            tensor=lambda value, **kwargs: value,
            manual_seed=lambda seed: None,
            isfinite=lambda value: Value(True),
            optim=SimpleNamespace(AdamW=Optimizer),
            no_grad=no_grad,
        )
        transformers = SimpleNamespace(AutoModelForTokenClassification=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: Model(),
        ))
        docs = [
            {"document_id": "train", "phase": "phase_2", "text": "TAA"},
            {"document_id": "eval", "phase": "phase_2", "text": "EAA"},
        ]
        annotations = [annotation("train", "a", 0, 1), annotation("eval", "b", 0, 1)]
        prefix = "legal_nlp.modeling.phase2_ner_a_train."
        with tempfile.TemporaryDirectory() as temp, chdir(temp):
            root = Path("data/processed")
            snapshot = root / "synthetic"
            snapshot.mkdir(parents=True)
            contract = root / "contract.json"
            contract.write_text(json.dumps({
                "source_manifest_sha256": "fake", "ner_positive_spans": 2,
                "partition": {"seed": 42, "fold_count": 5},
            }), encoding="utf-8")
            (snapshot / "effective_labels.json").write_text(json.dumps({
                "labels": [tag[2:] for tag in VOCAB if tag.startswith("U-")],
            }), encoding="utf-8")
            with (patch_module_entries({"torch": torch, "transformers": transformers}),
                  patch(prefix + "assess_provisional_corpus", return_value={
                      "report": {"source_manifest_sha256": "fake"}, "overlap_rows": [],
                  }),
                  patch(prefix + "read_jsonl", side_effect=[docs, annotations, docs, annotations]),
                  patch(prefix + "fold_partition", return_value=({"train"}, {"eval"})),
                  patch(prefix + "load_fast_tokenizer", return_value=SyntheticCharacterTokenizer())):
                kwargs = dict(experiment="NER01", encoder="bertimbau", held_out_fold=0,
                              max_train_windows=1, max_length=10, stride=3)
                no_eval = train_fold_smoke(snapshot, contract, **kwargs)
                self.assertFalse(no_eval["held_out_evaluation_performed"])
                self.assertEqual(events, ["backward", "step"])
                events.clear()
                report = train_fold_smoke(snapshot, contract, evaluate_held_out=True, **kwargs)
        self.assertEqual(events, ["backward", "step", "eval_mode", "inference"])
        self.assertTrue(report["held_out_evaluation_performed"])
        self.assertEqual(report["held_out_evaluation"]["observed_exact_recall"], 1.0)
        self.assertFalse(report["training_ready"])
        self.assertIsNone(report["f1"])
        self.assertFalse(report["model_checkpoint_saved"])


class DecoderEquivalenceTests(unittest.TestCase):
    def test_optimized_decoder_agrees_with_exhaustive_optimum_and_tie_order(self):
        # Prior Viterbi chooses the first vocabulary index on equal scores
        # at the final state and at each traceback (reverse lexical indices).
        rng = random.Random(42)
        vocab = ["O"] + [p+"-"+label for label in (A, B) for p in "BILU"]

        def complete(tag):
            return tag == "O" or tag.startswith(("L-", "U-"))

        def legal(path):
            if path[0].startswith(("I-", "L-")) or not complete(path[-1]):
                return False
            return all((nxt == "O" or nxt.startswith(("B-", "U-")))
                       if complete(prev)
                       else nxt.startswith(("I-", "L-")) and prev[2:] == nxt[2:]
                       for prev, nxt in zip(path, path[1:]))

        for n in (1, 2, 3, 4):
            paths = [p for p in itertools.product(range(len(vocab)), repeat=n)
                     if legal([vocab[i] for i in p])]
            for _ in range(8):
                scores = [[rng.randrange(-2, 3) for _ in vocab] for _ in range(n)]
                best = max(paths, key=lambda p: (sum(scores[t][i] for t, i in enumerate(p)),
                                                  tuple(-i for i in reversed(p))))
                self.assertEqual(constrained_bilou_decode(scores, vocab, task="NER"),
                                 [vocab[i] for i in best])

    def test_empty_document(self):
        self.assertEqual(constrained_bilou_decode([], VOCAB, task="NER"), [])


if __name__ == "__main__":
    unittest.main()
