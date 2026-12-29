"""Offline candidate/partial supervision checks and optional tiny Torch model."""
import importlib.util
import os
import random
import subprocess
import sys
import unittest
from pathlib import Path
from collections import Counter
from types import SimpleNamespace

from legal_nlp.modeling.phase2_ner_b_globalpointer import (
    build_model, candidate_pairs, document_geometry, evaluate, prepare_training,
    project_positives, span_loss, summarize, weak_candidates,
)
from legal_nlp.modeling.progress import ProgressReporter
from legal_nlp.modeling.synthetic_baseline import SyntheticCharacterTokenizer
from legal_nlp.modeling.span_atomic_geometry import analyze_offsets, probe_positives

LABELS = ["ENT_A", "ENT_B", "ENT_C"]
GEOMETRY = dict(max_length=10, stride=3, max_width=8)


def doc(id="a"):
    return {"document_id": id, "phase": "phase_2", "text": "ABCDEFGHIJKLMNOPQRSTUV"}


def ann(start, end, label="ENT_A", id="a"):
    return {"document_id": id, "phase": "phase_2", "task": "NER", "label": label,
            "start": start, "end": end}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SyntheticCharacterTokenizer()
        self.doc = doc()
        self.tokenized, self.windows, self.ranges = document_geometry(
            self.tokenizer, self.doc, **GEOMETRY)

    def test_all_whole_candidates_owned_once(self):
        actual = []
        for w, r in zip(self.windows, self.ranges):
            actual.extend((w.global_token_indices[i], w.global_token_indices[j])
                          for i, j in candidate_pairs(r))
        expected = {(i, j) for w in self.windows
                    for i in range(w.token_start, w.token_end)
                    for j in range(i, min(i + 8, w.token_end))}
        self.assertEqual(set(actual), expected)
        self.assertEqual(len(actual), len(expected))
        self.assertIn((6, 9), actual)  # start in earlier context; full span in later window

    def test_nested_partial_and_multilabel_preserved(self):
        anns = [ann(0, 6), ann(1, 3), ann(3, 8), ann(0, 6, "ENT_B"),
                ann(6, 10), ann(0, 9)]
        targets, known, reasons = project_positives(
            self.doc, self.tokenized.offsets, self.windows, self.ranges, anns, LABELS, 8)
        self.assertEqual(sum(known.values()), 6)
        self.assertEqual(reasons["representable"], 5)
        self.assertEqual(reasons["exceeds_candidate_width"], 1)
        self.assertEqual(len(targets[0]), 4)
        self.assertEqual(len(targets[1]), 1)
        self.assertIn((1, 6, 0), targets[0])
        self.assertIn((1, 6, 1), targets[0])

    def test_candidates_protect_all_positives_including_unrepresentable(self):
        anns = [ann(0, 2), ann(5, 14)]  # latter exceeds width
        weak = []
        for w, r in zip(self.windows, self.ranges):
            local = weak_candidates(w, r, self.tokenized.offsets, anns, 64, random.Random(42))
            weak.extend((w.global_token_indices[i], w.global_token_indices[j]) for i, j in local)
        self.assertTrue(weak)
        self.assertTrue(all(i >= 17 for i, j in weak))

    def test_training_heldout_excluded_and_support_counted(self):
        rows, report = prepare_training(self.tokenizer, [self.doc, doc("held")],
            {"a": [ann(1, 3), ann(1, 3, "ENT_B")], "held": [ann(1, 3, id="held")]},
            {"a"}, {"held"}, LABELS, **GEOMETRY, weak_per_window=4, seed=42)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0].document_id, "a")
        self.assertEqual(report["positive_span_type_targets_per_epoch"], 2)
        self.assertEqual(report["positive_label_support_per_epoch"], {"ENT_A": 1, "ENT_B": 1, "ENT_C": 0})
        self.assertEqual(report["weak_span_type_targets_per_epoch"],
                         3 * report["weak_candidate_spans_per_epoch"])

    def test_no_nonwhitespace_gap_candidates(self):
        from legal_nlp.modeling.phase2_ner_b_globalpointer import candidate_ranges
        window = SimpleNamespace(token_start=0, token_end=3, global_token_indices=(None, 0, 1, 2, None))
        ranges = list(candidate_ranges("A!BC", [(0, 1), (2, 3), (3, 4)], window, 0, 8))
        self.assertEqual(set(candidate_pairs(ranges)), {(1, 1), (2, 2), (2, 3), (3, 3)})

    def test_unmatched_not_false_positives(self):
        result = summarize(Counter({0: 3, 1: 1}), Counter({0: 2, 1: 1}),
                           Counter({0: 1}), Counter({0: 5, 2: 6}), LABELS)
        self.assertEqual(result["observed_exact_recall"], .25)
        self.assertEqual(result["representation_coverage"], .75)
        self.assertEqual(result["unadjudicated_predictions"], 10)
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["by_label"]["ENT_C"]["observed_exact_recall"])


class AtomicGlobalPointerTests(unittest.TestCase):
    class MixedOffsets(SyntheticCharacterTokenizer):
        text = "AB CDEF GH"
        raw_offsets = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 3), (3, 4),
                       (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10)]

        def __call__(self, text, **kwargs):
            if text == self.text and not kwargs.get("add_special_tokens"):
                return {"input_ids": list(range(1, 13)), "offset_mapping": self.raw_offsets}
            return super().__call__(text, **kwargs)

    def test_original_raw_tokens_preserved_and_unique_owned_character_geometry(self):
        tokenizer = self.MixedOffsets()
        document = {"document_id": "a", "phase": "phase_2", "text": tokenizer.text}
        config = dict(max_length=8, stride=3, max_width=6)
        td, windows, ranges = document_geometry(tokenizer, document, **config)
        self.assertEqual(td.input_ids, tuple(range(1, 13)))
        self.assertEqual(td.offsets, tuple(tokenizer.raw_offsets))
        _, atoms = analyze_offsets(document["text"], td.input_ids, td.offsets)
        start_map = {a.first_token: a.start for a in atoms}
        end_map = {a.last_token: a.end for a in atoms}
        expected = {(a.start, b.end) for i, a in enumerate(atoms) for b in atoms[i:]
                    if b.last_token - a.first_token + 1 <= config["max_width"]
                    and any(w.token_start <= a.first_token <= b.last_token < w.token_end
                            for w in windows)}
        actual = []
        for w, r in zip(windows, ranges):
            for i, j in candidate_pairs(r):
                actual.append((start_map[w.global_token_indices[i]],
                               end_map[w.global_token_indices[j]]))
        self.assertEqual(set(actual), expected)
        self.assertEqual(len(actual), len(expected))
        self.assertIn((0, 2), actual)
        self.assertNotIn((1, 2), actual)
        self.assertNotIn((2, 4), actual)

    def test_projection_agrees_with_diagnostic_and_preserves_overlap(self):
        tokenizer = self.MixedOffsets()
        document = {"document_id": "a", "phase": "phase_2", "text": tokenizer.text}
        config = dict(max_length=8, stride=3, max_width=6)
        td, windows, ranges = document_geometry(tokenizer, document, **config)
        positives = [ann(0, 2), ann(0, 2, "ENT_B"), ann(0, 4), ann(1, 2),
                     ann(3, 10), ann(8, 10)]
        targets, known, reasons = project_positives(
            document, td.offsets, windows, ranges, positives, LABELS, config["max_width"])
        _, atoms = analyze_offsets(document["text"], td.input_ids, td.offsets)
        probe = probe_positives(document["text"], atoms, positives,
                                raw_token_count=len(td.input_ids), special_token_count=2,
                                **config)
        self.assertEqual(reasons["representable"], probe["feasible_with_atomic_geometry"])
        self.assertEqual(reasons["atomic_boundary_mismatch"], 1)
        self.assertEqual(reasons["exceeds_candidate_width"], 1)
        self.assertEqual(sum(known.values()), len(positives))
        self.assertEqual(sum(map(len, targets.values())), reasons["representable"])
        self.assertTrue(any((i, j, 0) in row and (i, j, 1) in row
                            for row in targets.values() for i, j, label in row if label == 0))

    def test_atomic_candidates_do_not_cross_nonwhitespace_gap(self):
        from legal_nlp.modeling.span_atomic_geometry import atomic_candidate_ranges
        _, atoms = analyze_offsets("A!BC", [1, 2, 3], [(0, 1), (2, 3), (3, 4)])
        window = SimpleNamespace(token_start=0, token_end=3,
                                 global_token_indices=(None, 0, 1, 2, None))
        ranges = atomic_candidate_ranges("A!BC", atoms, window, 0, 8)
        self.assertEqual(set(candidate_pairs(ranges)), {(1, 1), (2, 2), (2, 3), (3, 3)})


def _exercise_torch(testcase):
    self = testcase
    import torch

    class Encoder(torch.nn.Module):
        config = SimpleNamespace(hidden_size=8)
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(100002, 8)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    model = build_model(torch, Encoder(), len(LABELS), head_size=4)
    optimizer = torch.optim.AdamW(model.parameters())
    features = model(torch.tensor([[1, 2, 3]]), torch.ones((1, 3), dtype=torch.long))
    loss, _, _ = span_loss(torch, model, features, [(0, 0, 1, 0), (0, 0, 1, 1)],
                           [(0, 2, 2)], weight=.25, device="cpu")
    self.assertTrue(torch.isfinite(loss).item())
    loss.backward()
    optimizer.step()
    # Force every pair/type above threshold; evaluate exact counting without storing predictions.
    for parameter in model.parameters():
        parameter.data.zero_()
    result = evaluate(torch, model, SyntheticCharacterTokenizer(), [doc()],
                      {"a": [ann(0, 2), ann(0, 2, "ENT_B"), ann(0, 9)]},
                      {"a"}, LABELS, **GEOMETRY, threshold=.5, device="cpu",
                      progress=ProgressReporter("off"))
    self.assertEqual(result["exact_known_matches"], 2)
    self.assertEqual(result["known_positive_spans"], 3)
    self.assertEqual(result["predicted_unique_spans"], result["candidate_span_type_pairs_evaluated"])
    self.assertEqual(result["unadjudicated_predictions"], result["predicted_unique_spans"] - 2)



@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional Torch is unavailable")
class TorchTests(unittest.TestCase):
    def test_head_loss_backward_and_streamed_evaluation(self):
        # A previous suite import can leave Torch Dynamo's global registry
        # partially initialized. Test actual forward/backward/optimizer/eval
        # in a fresh interpreter; propagate any child failure, never skip it.
        env = os.environ.copy()
        source = str(Path(__file__).resolve().parents[2] / "src")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH", ""))))
        process = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--torch-smoke-child"],
            capture_output=True, text=True, timeout=300, env=env)
        self.assertEqual(process.returncode, 0, process.stdout + "\n" + process.stderr)


if __name__ == "__main__":
    if sys.argv[1:] == ["--torch-smoke-child"]:
        _exercise_torch(unittest.TestCase())
    else:
        unittest.main()
