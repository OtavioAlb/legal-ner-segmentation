"""Synthetic-only tests for observed-positive held-out evaluation."""
from __future__ import annotations

import math

import pytest

from legal_nlp.modeling.bilou_inference import constrained_bilou_decode
from legal_nlp.modeling.phase2_ner_a_heldout import (
    linear_bilou_decode, observed_positive_counts,
)
from legal_nlp.modeling.token_alignment import Span


def _span(doc, label, start, end):
    return Span(doc, "NER", label, start, end)


def test_only_known_positive_recall_not_precision_or_f1():
    gold = [_span("synthetic_a", "ENT_TEST", 1, 4),
            _span("synthetic_a", "ENT_TEST", 7, 9)]
    predicted = [_span("synthetic_a", "ENT_TEST", 1, 4),
                 _span("synthetic_a", "ENT_TEST", 12, 14)]
    result = observed_positive_counts(
        gold, predicted,
        overlap_spans={("synthetic_a", "ENT_TEST", 7, 9)},
    )
    assert result["known_positive_spans"] == 2
    assert result["exact_matches"] == 1
    assert result["observed_positive_recall"] == .5
    assert result["affected_by_overlap_observed_recall"] == 0
    assert result["predictions_unmatched_to_known_annotations"] == 1
    assert result["unknown_predictions_are_false_positives"] is False
    assert result["precision"] is None and result["f1"] is None


def test_no_known_positives_returns_null_observed_recall():
    result = observed_positive_counts([], [_span("synthetic_a", "ENT_TEST", 1, 3)])
    assert result["observed_positive_recall"] is None
    assert result["precision"] is None and result["f1"] is None


def test_linear_viterbi_matches_existing_reference():
    vocab = ["O", "B-ENT_A", "I-ENT_A", "L-ENT_A", "U-ENT_A",
             "B-ENT_B", "I-ENT_B", "L-ENT_B", "U-ENT_B"]
    samples = [
        [[1.0] + [0.0]*8],
        [[0.0]*9 for _ in range(4)],
        [[float((i*j+2*i-j) % 11)-5 for j in range(9)]
         for i in range(20)],
        [[float((i*7+j*11) % 13)-6 for j in range(9)]
         for i in range(70)],
    ]
    for scores in samples:
        assert linear_bilou_decode(scores, vocab) == constrained_bilou_decode(
            scores, vocab, task="NER",
        )


def test_linear_decoder_rejects_invalid_vocabulary_and_scores():
    with pytest.raises(ValueError, match="Incomplete BILOU"):
        linear_bilou_decode([[0.0, 1.0]], ["O", "U-ENT_X"])
    with pytest.raises(ValueError, match="Logit width"):
        linear_bilou_decode([[0.0]], [
            "O", "B-ENT_X", "I-ENT_X", "L-ENT_X", "U-ENT_X",
        ])


def test_observed_recall_rejects_duplicate_gold():
    one = _span("synthetic", "ENT_TEST", 0, 2)
    with pytest.raises(ValueError, match="Duplicate"):
        observed_positive_counts([one, one], [])
