"""Synthetic-only tests: preserve original token positions and zero-width masks."""
import hashlib

import pytest

from legal_nlp.modeling.zero_width_token_map import (
    build_zero_width_token_map,
    project_zero_width_exact_boundary_probe,
)
from legal_nlp.modeling.token_alignment import AlignmentError, Span


class OffsetTokenizer:
    is_fast = True

    def __init__(self, offsets):
        self.offsets = offsets

    def __call__(self, text, **kwargs):
        assert kwargs["truncation"] is False
        assert kwargs["add_special_tokens"] is False
        return {"input_ids": list(range(10, 10 + len(self.offsets))),
                "offset_mapping": self.offsets}


def test_positive_span_roundtrip_with_masked_middle_token_and_original_ids():
    text = "ABCDE"
    tokenizer = OffsetTokenizer([(0, 2), (2, 2), (2, 4), (4, 5)])
    token_map = build_zero_width_token_map(tokenizer, "synthetic", text)
    assert token_map.original.input_ids == (10, 11, 12, 13)
    assert token_map.original.offsets == ((0, 2), (2, 2), (2, 4), (4, 5))
    assert token_map.positive.input_ids == (10, 12, 13)
    assert token_map.positive_to_original == (0, 2, 3)
    assert token_map.zero_width_positions == (1,)
    assert token_map.geometrically_valid_positions == (True, False, True, True)
    assert token_map.original.text_sha256 == hashlib.sha256(text.encode()).hexdigest()
    span = Span("synthetic", "SEG", "SEG_RELATORIO", 0, 5)
    tags = project_zero_width_exact_boundary_probe(
        token_map, text, "SEG", [span],
    )
    assert tags == ("B-SEG_RELATORIO", None, "I-SEG_RELATORIO", "L-SEG_RELATORIO")
    assert token_map.original.input_ids == (10, 11, 12, 13)


def test_zero_width_tag_is_never_supervised_o():
    token_map = build_zero_width_token_map(
        OffsetTokenizer([(0, 1), (1, 1), (1, 3)]), "synthetic", "ABC",
    )
    assert token_map.lift_diagnostic_tags(("O", "O")) == ("O", None, "O")
    assert token_map.geometrically_valid_positions == (True, False, True)


def test_bad_source_span_boundary_is_rejected():
    token_map = build_zero_width_token_map(
        OffsetTokenizer([(0, 2), (2, 2), (2, 5)]), "synthetic", "ABCDE",
    )
    with pytest.raises(AlignmentError, match="end boundary"):
        project_zero_width_exact_boundary_probe(
            token_map, "ABCDE", "NER",
            [Span("synthetic", "NER", "ENT_TERMO_IA", 0, 4)],
        )


def test_nonmonotonic_start_still_rejected():
    with pytest.raises(ValueError, match="nonmonotonic"):
        build_zero_width_token_map(
            OffsetTokenizer([(0, 2), (1, 1), (0, 5)]), "synthetic", "ABCDE",
        )


def test_invalid_end_still_rejected():
    with pytest.raises(ValueError, match="Invalid"):
        build_zero_width_token_map(
            OffsetTokenizer([(0, 2), (2, 8)]), "synthetic", "ABCDE",
        )


def test_all_zero_width_tokens_are_rejected():
    with pytest.raises(ValueError, match="No positive"):
        build_zero_width_token_map(
            OffsetTokenizer([(0, 0), (0, 0)]), "synthetic", "ABCDE",
        )


def test_wrong_tag_count_rejected():
    token_map = build_zero_width_token_map(
        OffsetTokenizer([(0, 2), (2, 2), (2, 5)]), "synthetic", "ABCDE",
    )
    with pytest.raises(ValueError, match="tag count"):
        token_map.lift_diagnostic_tags(["O"])


def test_wrong_text_checksum_rejected_by_roundtrip():
    token_map = build_zero_width_token_map(
        OffsetTokenizer([(0, 2), (2, 2), (2, 5)]), "synthetic", "ABCDE",
    )
    with pytest.raises(ValueError, match="checksum"):
        project_zero_width_exact_boundary_probe(
            token_map, "ABCDF", "SEG",
            [Span("synthetic", "SEG", "SEG_RELATORIO", 0, 5)],
        )
