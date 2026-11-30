"""Synthetic-only tests for exact document-global evaluation."""
import pytest

from legal_nlp.modeling.span_metrics import exact_span_scores
from legal_nlp.modeling.token_alignment import Span


def sp(doc, label, a, b, task="NER"):
    return Span(doc, task, label, a, b)


def test_exact_span_metrics_count_wrong_boundary_and_label():
    gold = [
        sp("doc-a", "ENT_CLASSE", 0, 3),
        sp("doc-b", "ENT_CLASSE", 5, 8),
    ]
    predicted = [
        sp("doc-a", "ENT_CLASSE", 0, 3),
        sp("doc-b", "ENT_CLASSE", 5, 9),
        sp("doc-b", "ENT_TERMO_IA", 10, 14),
    ]
    report = exact_span_scores(gold, predicted, task="NER")
    assert report["micro"]["tp"] == 1
    assert report["micro"]["fp"] == 2
    assert report["micro"]["fn"] == 1
    assert report["micro"]["precision"] == 0.33333333
    assert report["micro"]["recall"] == 0.5
    assert report["per_label"]["ENT_CLASSE"]["f1"] == 0.5
    assert report["per_label"]["ENT_TERMO_IA"]["tp"] == 0
    assert report["document_count"] == 2


def test_empty_gold_and_predictions_yields_zero_not_perfect():
    report = exact_span_scores([], [], task="SEG")
    assert report["gold_count"] == report["predicted_count"] == 0
    assert report["micro"]["f1"] == 0.0
    assert report["macro_f1"] == 0.0


def test_duplicate_prediction_is_rejected():
    a = sp("a", "ENT_CLASSE", 0, 2)
    with pytest.raises(ValueError, match="Duplicate"):
        exact_span_scores([a], [a, a], task="NER")


def test_task_mismatch_and_invalid_geometry_are_rejected():
    with pytest.raises(ValueError, match="task"):
        exact_span_scores([sp("a", "ENT_CLASSE", 0, 2)], [], task="SEG")
    with pytest.raises(ValueError, match="boundaries"):
        exact_span_scores([], [sp("a", "ENT_CLASSE", 2, 2)], task="NER")


def test_distinct_documents_with_same_offsets_do_not_match():
    r = exact_span_scores(
        [sp("a", "ENT_CLASSE", 0, 2)],
        [sp("b", "ENT_CLASSE", 0, 2)], task="NER",
    )
    assert r["micro"]["tp"] == 0
    assert r["micro"]["fp"] == r["micro"]["fn"] == 1
