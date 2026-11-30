"""Synthetic-only regression tests for opt-in internal-overlap projection."""
import hashlib

import pytest

from legal_nlp.modeling.experimental_overlap_alignment import (
    project_bilou_exact_boundary_probe,
)
from legal_nlp.modeling.hf_tokenizer_adapter import TokenizedDocument, decode_bilou
from legal_nlp.modeling.token_alignment import AlignmentError, Span, project_bilou


def doc(text, offsets):
    return TokenizedDocument(
        "synthetic", hashlib.sha256(text.encode("utf-8")).hexdigest(),
        tuple(range(1, len(offsets) + 1)), tuple(offsets),
    )


def test_strict_default_rejects_while_opt_in_preserves_seg_boundaries():
    text = "ABCDEFGH"
    tokenized = doc(text, [(0, 3), (2, 5), (5, 8)])
    gold = Span("synthetic", "SEG", "SEG_RELATORIO", 0, 8)
    with pytest.raises(AlignmentError, match="Ambiguous overlapping"):
        project_bilou(text, "synthetic", "SEG", [gold], tokenized.offsets)

    predicted = project_bilou_exact_boundary_probe(text, tokenized, "SEG", [gold])
    assert predicted == ["B-SEG_RELATORIO", "I-SEG_RELATORIO", "L-SEG_RELATORIO"]
    assert decode_bilou(tokenized, "SEG", predicted, source_text=text) == [gold]


def test_ner_internal_overlap_can_roundtrip_without_silent_snapping():
    text = "abcde"
    tokenized = doc(text, [(0, 3), (2, 5)])
    gold = Span("synthetic", "NER", "ENT_COMARCA", 0, 5)
    tags = project_bilou_exact_boundary_probe(text, tokenized, "NER", [gold])
    assert tags == ["B-ENT_COMARCA", "L-ENT_COMARCA"]


def test_end_misalignment_stays_rejected_with_opt_in():
    text = "ABCDEFGH"
    tokenized = doc(text, [(0, 3), (2, 5), (5, 8)])
    gold = Span("synthetic", "SEG", "SEG_RELATORIO", 0, 7)
    with pytest.raises(AlignmentError, match="end boundary"):
        project_bilou_exact_boundary_probe(text, tokenized, "SEG", [gold])


def test_start_misalignment_stays_rejected_with_opt_in():
    text = "ABCDEFGH"
    tokenized = doc(text, [(0, 3), (2, 5), (5, 8)])
    gold = Span("synthetic", "SEG", "SEG_RELATORIO", 1, 8)
    with pytest.raises(AlignmentError, match="start boundary"):
        project_bilou_exact_boundary_probe(text, tokenized, "SEG", [gold])


def test_gold_leading_whitespace_still_rejected():
    text = " ABC"
    tokenized = doc(text, [(0, 4)])
    gold = Span("synthetic", "SEG", "SEG_RELATORIO", 0, 4)
    with pytest.raises(AlignmentError, match="Leading-whitespace"):
        project_bilou_exact_boundary_probe(text, tokenized, "SEG", [gold])


def test_nested_regions_still_rejected():
    text = "ABCDEFGH"
    tokenized = doc(text, [(0, 3), (2, 5), (5, 8)])
    spans = [
        Span("synthetic", "SEG", "SEG_RELATORIO", 0, 8),
        Span("synthetic", "SEG", "SEG_PROVAS", 2, 5),
    ]
    with pytest.raises(AlignmentError, match="Overlapping"):
        project_bilou_exact_boundary_probe(text, tokenized, "SEG", spans)


def test_one_token_cannot_have_two_different_gold_regions():
    text = "abcde"
    tokenized = doc(text, [(0, 3), (2, 5)])
    spans = [
        Span("synthetic", "NER", "ENT_COMARCA", 0, 3),
        Span("synthetic", "NER", "ENT_ASSUNTO", 3, 5),
    ]
    with pytest.raises(AlignmentError):
        project_bilou_exact_boundary_probe(text, tokenized, "NER", spans)


def test_source_text_sha_is_mandatory_in_probe():
    text = "ABCDEFGH"
    invalid = TokenizedDocument(
        "synthetic", "invalid-hash", (1, 2, 3),
        ((0, 3), (2, 5), (5, 8)),
    )
    gold = Span("synthetic", "SEG", "SEG_RELATORIO", 0, 8)
    with pytest.raises(ValueError, match="checksum"):
        project_bilou_exact_boundary_probe(text, invalid, "SEG", [gold])


def test_opt_in_parameter_is_explicit_boolean_only():
    with pytest.raises(ValueError, match="must be bool"):
        project_bilou("abc", "synthetic", "NER",
                      [], [(0, 3)], allow_internal_token_overlaps=1)


def test_empty_span_list_never_means_supervised_negatives():
    text = "abc"
    tokenized = doc(text, [(0, 3)])
    # Empty region list returns diagnostic O tags, *not* a training artifact.
    assert project_bilou_exact_boundary_probe(text, tokenized, "NER", []) == ["O"]
