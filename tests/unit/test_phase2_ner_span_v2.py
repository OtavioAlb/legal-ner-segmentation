"""Offset-safe resampling, calibration, and optional real Torch v2 parity."""
import importlib.util
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from legal_nlp.modeling.phase2_ner_b_globalpointer import (
    build_model, evaluate, weak_candidates,
)
from legal_nlp.modeling.phase2_ner_hpo import FitEngine, distributions
from legal_nlp.modeling.phase2_ner_span_v2 import (
    THRESHOLD_GRID, WIDTH_LIMITS, build_weak_pool, draw_weak_candidates,
    evaluate_thresholds, frozen_internal_threshold, prepare_training_v2,
    protected_tokens, select_internal_threshold, span_loss_v2, train_epoch_v2,
)
from legal_nlp.modeling.phase2_ner_runtime_smoke import SmokeTokenizer, fixtures
from legal_nlp.modeling.phase2_ner_accelerator import select_runtime
from legal_nlp.modeling.progress import ProgressReporter


def geometry(size):
    window = SimpleNamespace(global_token_indices=(None, *range(size), None))
    ranges = [(i, i, size) for i in range(1, size + 1)]
    return window, ranges


def report(threshold, matches, predictions):
    return {"known_positive_spans": 10, "exact_known_matches": matches,
            "predicted_unique_spans": predictions, "observed_exact_recall": matches / 10,
            "decision_threshold": threshold, "by_label": {
                "ENT_A": {"known_positive_spans": 10, "exact_known_matches": matches}}}


class WeakMiningTests(unittest.TestCase):
    def test_protected_pool_matches_v1_and_excludes_special_tokens(self):
        n = 25
        offsets = [(i, i + 1) for i in range(n)]
        positives = [{"start": 7, "end": 10}, {"start": 8, "end": 11},
                     {"start": 21, "end": 22}]
        window, ranges = geometry(n)
        pool = build_weak_pool(window, ranges, protected_tokens(offsets, positives), max_length=n + 2)
        original = weak_candidates(window, ranges, offsets, positives, 100_000, random.Random(42))
        sampled = pool.sample(100_000, random.Random(42))
        self.assertEqual(set(sampled), set(original))
        self.assertEqual(len(sampled), pool.size)
        self.assertTrue(all(i > 0 and j <= n for i, j in sampled))
        for i, j in sampled:
            self.assertFalse(set(window.global_token_indices[i:j+1])
                             & protected_tokens(offsets, positives))

    def test_unprojectable_positive_protects_nearest_tokens(self):
        offsets = [(0, 1), (5, 6), (6, 7), (10, 11)]
        protected = protected_tokens(offsets, [{"start": 2, "end": 4}], buffer=0)
        self.assertEqual(protected, {0, 1})

    def test_balanced_widths_and_resampled_epoch(self):
        n = 140
        window, ranges = geometry(n)
        pool = build_weak_pool(window, ranges, set(), max_length=n + 2)
        selected = pool.sample(8, random.Random(12))
        from bisect import bisect_left
        self.assertEqual({bisect_left(WIDTH_LIMITS, j - i + 1) for i, j in selected}, set(range(8)))
        a = draw_weak_candidates(pool, 128, random.Random(42 + 1_000_003))
        resumed = draw_weak_candidates(pool, 128, random.Random(42 + 1_000_003))
        b = draw_weak_candidates(pool, 128, random.Random(42 + 2_000_006))
        self.assertEqual(a, resumed)
        self.assertNotEqual(a, b)
        randoms, shortlist, hard = a
        self.assertEqual(len(randoms), 96)
        self.assertEqual(hard, 32)
        self.assertEqual(len(shortlist), 128)
        self.assertFalse(set(randoms) & set(shortlist))
        self.assertEqual(len(set(randoms + shortlist)), len(randoms + shortlist))

    def test_small_or_empty_pool_respects_budget(self):
        window, ranges = geometry(3)
        pool = build_weak_pool(window, ranges, set(), max_length=5)
        randoms, shortlist, hard = draw_weak_candidates(pool, 64, random.Random(7))
        self.assertEqual(len(randoms) + hard, pool.size)
        self.assertGreaterEqual(len(shortlist), hard)
        pool = build_weak_pool(window, ranges, {0, 1, 2}, max_length=5)
        self.assertEqual(draw_weak_candidates(pool, 64, random.Random(7)), ([], [], 0))

    def test_prepare_never_uses_validation_annotations_as_negatives(self):
        docs, annotations, train_ids, held_ids = fixtures()
        kwargs = dict(max_length=32, stride=8, max_width=16, weak_per_window=8)
        rows, stats = prepare_training_v2(SmokeTokenizer(), docs, annotations, train_ids, held_ids,
                                           ["ENT_A", "ENT_B"], **kwargs)
        modified = dict(annotations)
        modified[next(iter(held_ids))] = [{"unexpected": "not a training annotation"}]
        again, other_stats = prepare_training_v2(SmokeTokenizer(), docs, modified, train_ids, held_ids,
                                                  ["ENT_A", "ENT_B"], **kwargs)
        self.assertEqual(stats, other_stats)
        self.assertEqual([p.size for _, _, p in rows], [p.size for _, _, p in again])
        self.assertEqual(stats["weak_candidate_spans_per_epoch"], sum(min(8, p.size) for _, _, p in rows))
        self.assertGreater(stats["weak_candidate_spans_per_epoch"], 0)
        self.assertFalse(stats["weak_negatives_verified"])


class CalibrationTests(unittest.TestCase):
    def test_calibration_rejects_flood_and_freezes_best_internal_epoch(self):
        reports = {t: report(t, 9, 400_000) for t in THRESHOLD_GRID}
        reports[.99] = report(.99, 6, 25)
        reports[.999] = report(.999, 6, 20)
        selected = select_internal_threshold(reports, prediction_ratio_budget=3.)
        self.assertEqual(selected["decision_threshold"], .999)  # utility tie -> lower volume
        self.assertEqual(selected["threshold_selection_scope"], "internal_validation")
        self.assertEqual(len(selected["threshold_calibration"]), len(THRESHOLD_GRID))
        result = {"best_epoch": 2, "best_score": .6, "history": [
            {"epoch": 2, "validation": selected, "objective": {"selection_utility": .6}},
        ]}
        self.assertEqual(frozen_internal_threshold(result), .999)
        selected["threshold_selection_scope"] = "frozen_internal_validation"
        with self.assertRaises(ValueError):
            frozen_internal_threshold(result)

    def test_incomplete_calibration_grid_is_rejected(self):
        with self.assertRaises(ValueError):
            select_internal_threshold({.9: report(.9, 0, 0)}, prediction_ratio_budget=3.)

    def test_outer_engine_never_calls_calibration(self):
        engine = FitEngine.__new__(FitEngine)
        engine.runtime = SimpleNamespace()
        engine.corpus = SimpleNamespace(docs=[], annotations={}, labels=["ENT_A"])
        engine.architecture = "span_globalpointer"
        engine.model = engine.tokenizer = engine.progress = None
        engine.eval_ids = {"outer"}
        engine.max_length, engine.stride, engine.max_width = 32, 8, 16
        engine.refit, engine.decision_threshold = True, .99
        engine.budget = SimpleNamespace(prediction_ratio_budget=3.)
        target = "legal_nlp.modeling.phase2_ner_hpo."
        with patch(target + "evaluate_thresholds", return_value={.99: report(.99, 4, 10)}) as evaluate_mock, \
                patch(target + "select_internal_threshold", side_effect=AssertionError("outer calibration")):
            result = engine.evaluate()
            self.assertEqual(evaluate_mock.call_args.kwargs["thresholds"], (.99,))
            self.assertEqual(result["decision_threshold"], .99)
            self.assertEqual(result["threshold_selection_scope"], "frozen_internal_validation")

    def test_span_search_space_is_not_v1_and_does_not_sample_threshold(self):
        fake_optuna = SimpleNamespace(distributions=SimpleNamespace(
            CategoricalDistribution=lambda values: tuple(values),
            FloatDistribution=lambda low, high, **k: (low, high)))
        span = distributions(fake_optuna, "span_globalpointer", synthetic=False)
        token = distributions(fake_optuna, "token_bilou", synthetic=False)
        self.assertNotIn("threshold", span)
        self.assertEqual(span["weak_per_window"], (64, 128, 256, 512))
        self.assertEqual(token["weak_per_window"], (8, 16, 32, 64))


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch unavailable")
class TorchTests(unittest.TestCase):
    def test_hard_selection_gradients_only_selected_geometry(self):
        import torch

        class Head:
            def scores(self, features, b, i, j):
                return features[b, i, j]

        logits = torch.zeros(1, 4, 4, 3, requires_grad=True)
        with torch.no_grad():
            logits[0, 1, 1] = torch.tensor([1., 0., 0.])
            logits[0, 2, 2] = torch.tensor([4., 0., 0.])
        positive = [(0, 0, 0, 0)]
        weak = [([(0, 3, 3)], [(0, 1, 1), (0, 2, 2)], 1)]
        loss, _, _, counts = span_loss_v2(torch, Head(), logits, positive, weak, weight=.5, device="cpu")
        self.assertEqual(counts, (1, 1, 2))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertLess(logits.grad[0, 0, 0, 0].item(), 0)
        self.assertTrue((logits.grad[0, 2, 2] > 0).all().item())
        self.assertTrue((logits.grad[0, 1, 1] == 0).all().item())
        self.assertTrue((logits.grad[0, 3, 3] > 0).all().item())

    def test_dynamic_train_and_threshold_grid_matches_v1_counts(self):
        import torch

        class Encoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=8)

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(100002, 8)

            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

        runtime = select_runtime("cpu")
        runtime.seed(42)
        model = build_model(torch, Encoder(), 2, head_size=4)
        tokenizer = SmokeTokenizer()
        docs, annotations, train_ids, held_ids = fixtures()
        labels = ["ENT_A", "ENT_B"]
        geometry_kwargs = dict(max_length=32, stride=8, max_width=16)
        rows, _ = prepare_training_v2(tokenizer, docs, annotations, train_ids, held_ids, labels,
                                       weak_per_window=8, **geometry_kwargs)
        optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
        progress = ProgressReporter("off")
        before = model.qk.weight.detach().clone()
        row = train_epoch_v2(runtime, model, optimizer, rows, epoch=1, batch_size=2, pad=0,
                             weak_per_window=8, weight=.5, seed=42, progress=progress)
        self.assertTrue(torch.isfinite(model.qk.weight).all().item())
        self.assertFalse(torch.equal(before, model.qk.weight))
        self.assertEqual(row["weak_candidate_spans"], row["random_weak_candidates"] + row["hard_weak_candidates"])
        self.assertGreater(row["hard_weak_candidates"], 0)
        grid = (.5, .9, .999)
        reports = evaluate_thresholds(runtime, model, tokenizer, docs, annotations, held_ids, labels,
                                       thresholds=grid, progress=progress, **geometry_kwargs)
        for threshold in grid:
            baseline = evaluate(torch, model, tokenizer, docs, annotations, held_ids, labels,
                                threshold=threshold, device="cpu", progress=progress, **geometry_kwargs)
            for key in ("known_positive_spans", "exact_known_matches", "predicted_unique_spans",
                        "by_label", "candidate_span_type_pairs_evaluated"):
                self.assertEqual(reports[threshold][key], baseline[key])


if __name__ == "__main__":
    unittest.main()
