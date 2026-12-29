"""Exercise actual atomic BILOU projection, ownership, and holdout decoding."""
import unittest

from legal_nlp.modeling.hf_tokenizer_adapter import TokenizerAdapterError, encode_windows
from legal_nlp.modeling.phase2_ner_a_evaluation import (
    infer_document_spans, reference_from_projected_rows,
)
from legal_nlp.modeling.phase2_ner_a_train import (
    evaluate_positive_holdout, prepare_silver_doc,
)
from legal_nlp.modeling.synthetic_baseline import SyntheticCharacterTokenizer
from legal_nlp.modeling.token_alignment import Span
from legal_nlp.modeling.token_atomic_bilou import token_geometry_view

TEXT = "AB CDEF GH"
OFFSETS = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 3), (3, 4),
           (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10)]
IDS = list(range(1, 13))
DOC = {"document_id": "held", "phase": "phase_2", "text": TEXT}
VOCAB = ["O", "B-ENT_A", "I-ENT_A", "L-ENT_A", "U-ENT_A"]
EXPECTED = {Span("held", "NER", "ENT_A", 0, 2), Span("held", "NER", "ENT_A", 3, 5)}


class AtomicFixtureTokenizer(SyntheticCharacterTokenizer):
    def __call__(self, text, **kwargs):
        if text == TEXT and not kwargs.get("add_special_tokens"):
            return {"input_ids": IDS, "offset_mapping": OFFSETS}
        return super().__call__(text, **kwargs)


def annotation(region, start, end):
    return {"document_id": "held", "phase": "phase_2", "task": "NER",
            "region_id": region, "label": "ENT_A", "start": start, "end": end}


def row(tag):
    return [12.0 if item == tag else -12.0 for item in VOCAB]


class AtomicBilouTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = AtomicFixtureTokenizer()
        self.positives = [annotation("a", 0, 2), annotation("b", 3, 5)]

    def view(self):
        return token_geometry_view(self.tokenizer, "held", TEXT, policy="atomic_v1")

    def test_zero_length_duplicate_overlap_whitespace_remain_raw_context(self):
        raw, view, reps, _ = self.view()
        self.assertEqual(raw.input_ids, tuple(IDS))
        self.assertEqual(raw.offsets, tuple(OFFSETS))
        self.assertEqual(reps, (1, 5, 6, 7, 8, 10, 11))
        self.assertEqual(view.offsets, ((0, 2), (3, 4), (4, 5), (5, 6),
                                       (6, 7), (8, 9), (9, 10)))
        with self.assertRaises(TokenizerAdapterError):
            token_geometry_view(self.tokenizer, "held", TEXT, policy="strict_v1")

    def test_positive_only_roundtrip_and_weak_o_only_at_representatives(self):
        raw, view, reps, _ = self.view()
        rows, counts = prepare_silver_doc(
            self.tokenizer, DOC, self.positives, set(), VOCAB,
            max_length=8, stride=3, token_geometry_policy="atomic_v1")
        self.assertEqual(counts["positive_projected_spans"], 2)
        self.assertEqual(counts["context_only_subtokens"], 5)
        self.assertEqual(reference_from_projected_rows(
            raw, TEXT, rows, VOCAB, tag_view=view, representatives=reps), EXPECTED)
        rows, counts = prepare_silver_doc(
            self.tokenizer, DOC, self.positives, set(), VOCAB, max_length=8,
            stride=3, pseudo_o_per_window=16, o_buffer=0, token_geometry_policy="atomic_v1")
        self.assertGreater(counts["heuristic_o_token_targets"], 0)
        for window, targets in rows:
            for i, target in zip(window.global_token_indices, targets):
                if target != -100:
                    self.assertIn(i, reps)
                if i in (0, 2, 3, 4, 9):
                    self.assertEqual(target, -100)

    def test_overlapping_positives_never_become_weak_o(self):
        positives = [*self.positives, annotation("c", 6, 7), annotation("d", 5, 7)]
        rows, counts = prepare_silver_doc(
            self.tokenizer, DOC, positives, {"c", "d"}, VOCAB, max_length=8,
            stride=3, pseudo_o_per_window=16, o_buffer=0, token_geometry_policy="atomic_v1")
        self.assertEqual(counts["excluded:overlapping_positive"], 2)
        for window, targets in rows:
            for i, value in zip(window.global_token_indices, targets):
                if i in (7, 8):
                    self.assertEqual(value, -100)

    def test_unaligned_partial_atom_is_not_snapped_or_used_as_negative(self):
        rows, counts = prepare_silver_doc(
            self.tokenizer, DOC, [annotation("partial", 1, 2), self.positives[1]],
            set(), VOCAB, max_length=8, stride=3, pseudo_o_per_window=16,
            o_buffer=0, token_geometry_policy="atomic_v1")
        self.assertEqual(counts["excluded:unaligned_positive"], 1)
        self.assertEqual(counts["positive_projected_spans"], 1)
        for window, targets in rows:
            for i, value in zip(window.global_token_indices, targets):
                if i == 1:
                    self.assertEqual(value, -100)

    def test_holdout_uses_only_representative_logits_and_all_windows(self):
        raw, view, reps, _ = self.view()
        windows = encode_windows(self.tokenizer, raw, max_length=8, stride=3)
        seen = []
        target = {1: "U-ENT_A", 5: "B-ENT_A", 6: "L-ENT_A"}

        def predict(w):
            seen.append(w.index)
            return [row(target.get(i, "O") if i in reps and own else "U-ENT_A")
                    for i, own in zip(w.global_token_indices, w.loss_mask)]

        report = evaluate_positive_holdout(
            self.tokenizer, [DOC], {"train"}, {"held"}, {"held": self.positives},
            {}, VOCAB, predict, max_length=8, stride=3, token_geometry_policy="atomic_v1")
        self.assertEqual(seen, [w.index for w in windows])
        self.assertEqual(report["exact_known_matches"], 2)
        self.assertEqual(report["predicted_unique_spans"], 2)
        self.assertEqual(report["tag_positions_evaluated"], 7)
        self.assertEqual(report["subtokens_evaluated"], 12)
        self.assertEqual(report["observed_exact_recall"], 1)
        self.assertIsNone(report["precision"])
        self.assertIsNone(report["f1"])

    def test_never_decode_across_uncovered_nonwhitespace_gap(self):
        class GapTokenizer(SyntheticCharacterTokenizer):
            def __call__(self, text, **kwargs):
                if text == "AXB" and not kwargs.get("add_special_tokens"):
                    return {"input_ids": [1, 2], "offset_mapping": [(0, 1), (2, 3)]}
                return super().__call__(text, **kwargs)

        tokenizer = GapTokenizer()
        raw, view, reps, _ = token_geometry_view(tokenizer, "held", "AXB", policy="atomic_v1")
        windows = encode_windows(tokenizer, raw, max_length=8, stride=3)
        predicted, _ = infer_document_spans(
            raw, "AXB", windows, VOCAB,
            lambda w: [row({0: "B-ENT_A", 1: "L-ENT_A"}.get(i, "O"))
                       for i in w.global_token_indices], tag_view=view, representatives=reps)
        self.assertNotIn(Span("held", "NER", "ENT_A", 0, 3), predicted)
