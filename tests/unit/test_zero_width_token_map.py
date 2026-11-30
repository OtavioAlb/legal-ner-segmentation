"""Synthetic-only tests: preserve original token positions and zero-width masks."""
import hashlib

import pytest

from legal_nlp.modeling.zero_width_token_map import (
    build_zero_width_token_map,
    project_zero_width_exact_boundary_probe,
    window_zero_width_geometry_probe,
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



class WindowTokenizer(OffsetTokenizer):
    def __call__(self, text, **kwargs):
        if kwargs.get("add_special_tokens") is True:
            ids = [101] + [ord(char) for char in text] + [102]
            return {"input_ids": ids,
                    "special_tokens_mask": [1] + [0] * len(text) + [1]}
        return super().__call__(text, **kwargs)

    def num_special_tokens_to_add(self, pair=False):
        assert pair is False
        return 2


def test_window_geometry_owns_every_original_index_once_with_zero_width_masks():
    text = "A" * 22
    offsets = [(i, i + 1) for i in range(len(text))]
    offsets[4] = (4, 4)
    offsets[11] = (11, 11)
    tokenizer = WindowTokenizer(offsets)
    token_map = build_zero_width_token_map(tokenizer, "synthetic", text)
    oracle_tags = ["O"] * len(text)
    oracle_tags[4] = None
    oracle_tags[11] = None
    oracle_tags[2] = "B-SEG_RELATORIO"
    oracle_tags[3] = "I-SEG_RELATORIO"
    oracle_tags[5] = "I-SEG_RELATORIO"
    oracle_tags[6] = "L-SEG_RELATORIO"
    windows = window_zero_width_geometry_probe(
        tokenizer, token_map, probe_tags=oracle_tags,
        max_length=8, stride=2,
    )
    assert len(windows) > 1
    assert all(len(w.window.input_ids) <= 8 for w in windows)
    assert all(tag is None for w in windows for tag in w.window.bilou_tags)
    assert all(w.window.input_ids == (101, *tuple(token_map.original.input_ids[
        i] for i in w.window.global_token_indices if i is not None), 102)
        for w in windows)
    assert all(w.window.attention_mask == (1,) * len(w.window.input_ids)
               for w in windows)
    assert sum(sum(w.window.loss_mask) for w in windows) == 22
    assert sum(sum(w.valid_geometry_ownership_mask) for w in windows) == 20
    assert sum(sum(w.explicit_positive_span_probe_mask) for w in windows) == 4
    for w in windows:
        for idx, valid, positive in zip(
            w.window.global_token_indices,
            w.valid_geometry_ownership_mask,
            w.explicit_positive_span_probe_mask,
        ):
            if idx in {4, 11}:
                assert valid == positive == 0
            if idx is None:
                assert valid == positive == 0


def test_window_probe_requires_zero_width_positions_to_be_explicit_masks():
    token_map = build_zero_width_token_map(
        WindowTokenizer([(0, 1), (1, 1), (1, 3)]),
        "synthetic", "ABC",
    )
    with pytest.raises(ValueError, match="mask exactly"):
        window_zero_width_geometry_probe(
            WindowTokenizer([(0, 1), (1, 1), (1, 3)]),
            token_map, probe_tags=["O", "O", "O"],
        )
    with pytest.raises(ValueError, match="tag count"):
        window_zero_width_geometry_probe(
            WindowTokenizer([(0, 1), (1, 1), (1, 3)]),
            token_map, probe_tags=["O"],
        )
