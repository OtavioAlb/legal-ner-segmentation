"""Synthetic-only tests: preserve positives, never create implicit O supervision."""
from __future__ import annotations

import copy

import pytest

from legal_nlp.modeling.ner01_ner02_masked_preview import (
    IGNORE_INDEX, preview_document_mask,
)
from legal_nlp.modeling.synthetic_baseline import SyntheticCharacterTokenizer


def _row(name, start, end, label="ENT_TEST"):
    return {
        "document_id": "synthetic_doc", "region_id": name,
        "task": "NER", "label": label, "start": start, "end": end,
    }


def test_isolated_positive_roundtrips_without_any_negative_targets():
    tokenizer = SyntheticCharacterTokenizer()
    text = "Alpha beta gamma"
    rows = [_row("isolated", 0, 5)]
    result = preview_document_mask(
        tokenizer, "synthetic_doc", text, rows, set(),
        max_length=10, stride=2,
    )
    c = result["counts"]
    assert c["source_positive_spans"] == 1
    assert c["provisionally_supervised_spans"] == 1
    assert c["unrepresented_positive_spans"] == 0
    assert c["positive_supervised_subtokens"] == 5
    assert c["unknown_document_subtokens"] == len(text) - 5
    assert c["window_slots_ignore_index"] > 0
    assert result["negative_O_labels_constructed"] == 0
    assert result["ignore_index"] == IGNORE_INDEX == -100


def test_overlapping_positives_are_both_retained_as_unrepresented():
    tokenizer = SyntheticCharacterTokenizer()
    text = "abcdefghijklmnop"
    rows = [_row("a", 0, 6), _row("b", 3, 9)]
    result = preview_document_mask(
        tokenizer, "synthetic_doc", text, rows, {"a", "b"},
        max_length=12, stride=3,
    )
    c = result["counts"]
    assert c["source_positive_spans"] == 2
    assert c["excluded:overlapping_source_positive"] == 2
    assert c["unrepresented_positive_spans"] == 2
    assert c["provisionally_supervised_spans"] == 0
    assert c["positive_supervised_subtokens"] == 0


def test_source_positive_can_cross_window_even_when_bilou_global():
    tokenizer = SyntheticCharacterTokenizer()
    text = "abcdefghijklmnopqrstuvwxyz"
    # Windows of 6 content chars with step=4. Interval [0,8) fits none.
    result = preview_document_mask(
        tokenizer, "synthetic_doc", text, [_row("wide", 0, 8)], set(),
        max_length=8, stride=2,
    )
    c = result["counts"]
    assert c["excluded:not_wholly_in_one_window"] == 1
    assert c["provisionally_supervised_spans"] == 0


def test_leading_whitespace_never_snaps_gold():
    tokenizer = SyntheticCharacterTokenizer()
    text = " alpha"
    result = preview_document_mask(
        tokenizer, "synthetic_doc", text, [_row("white", 0, 6)], set(),
        max_length=12, stride=2,
    )
    assert result["counts"]["provisionally_supervised_spans"] == 0
    assert result["counts"]["excluded:nonexact_token_boundaries:leading_whitespace"] == 1


def test_mismatched_overlap_ids_fail_closed():
    tokenizer = SyntheticCharacterTokenizer()
    with pytest.raises(ValueError, match="Overlap references unknown"):
        preview_document_mask(
            tokenizer, "synthetic_doc", "Alpha", [_row("a", 0, 5)],
            {"missing"}, max_length=10, stride=2,
        )


def test_mixed_document_rows_fail_closed():
    tokenizer = SyntheticCharacterTokenizer()
    bad = _row("bad", 0, 5)
    bad["document_id"] = "other"
    with pytest.raises(ValueError, match="Invalid or duplicate"):
        preview_document_mask(
            tokenizer, "synthetic_doc", "Alpha", [bad], set(),
            max_length=10, stride=2,
        )


def test_no_gold_mutation():
    tokenizer = SyntheticCharacterTokenizer()
    rows = [_row("a", 0, 5)]
    original = copy.deepcopy(rows)
    preview_document_mask(
        tokenizer, "synthetic_doc", "Alpha beta", rows, set(),
        max_length=10, stride=2,
    )
    assert rows == original
