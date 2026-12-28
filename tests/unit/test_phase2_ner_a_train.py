"""Dependency-free synthetic tests of bounded real-data silver target preparation."""
from __future__ import annotations

import pytest

from legal_nlp.modeling.phase2_ner_a_train import (
    IGNORE_INDEX, fold_partition, label_vocabulary, prepare_silver_doc,
)
from legal_nlp.modeling.synthetic_baseline import SyntheticCharacterTokenizer


def vocab():
    return label_vocabulary([f"ENT_TEST_{i:02}" for i in range(54)])


def synthetic_doc(text="A entidade conhecida permanece no texto."):
    return {"document_id": "phase_2:synthetic", "phase": "phase_2",
            "text": text}


def positive(region, start, end, label="ENT_TEST_00"):
    return {"document_id": "phase_2:synthetic", "region_id": region,
            "task": "NER", "label": label, "start": start, "end": end}


def targets_by_owned_token(rows):
    out = {}
    for window, targets in rows:
        for idx, owns, target in zip(
            window.global_token_indices, window.loss_mask, targets
        ):
            if idx is not None and owns and target != IGNORE_INDEX:
                assert idx not in out
                out[idx] = target
    return out


def test_default_never_generates_implicit_negative_o():
    text = "ABCDE FGHIJKLMNOPQRSTUV"
    rows, counts = prepare_silver_doc(
        SyntheticCharacterTokenizer(), synthetic_doc(text),
        [positive("a", 0, 5)], set(), vocab(),
        max_length=12, stride=2,
    )
    mapped = targets_by_owned_token(rows)
    assert counts["source_positive_spans"] == 1
    assert counts["positive_projected_spans"] == 1
    assert counts["positive_token_targets"] == 5
    assert counts.get("heuristic_o_token_targets", 0) == 0
    assert mapped and all(value != 0 for value in mapped.values())


def test_explicit_weak_o_protects_known_positive_and_neighboring_tokens():
    text = "ABCDE abcdefghijklmnopqrstuvwxyz012345"
    rows, counts = prepare_silver_doc(
        SyntheticCharacterTokenizer(), synthetic_doc(text),
        [positive("a", 0, 5)], set(), vocab(),
        pseudo_o_per_window=32, o_buffer=3, max_length=12, stride=2,
    )
    mapped = targets_by_owned_token(rows)
    assert counts["heuristic_o_token_targets"] > 0
    assert all(mapped.get(i) != 0 for i in range(8))
    assert all(mapped[i] > 0 for i in range(5))


def test_source_overlaps_protect_tokens_even_when_not_flat_projected():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstu"
    rows, counts = prepare_silver_doc(
        SyntheticCharacterTokenizer(), synthetic_doc(text),
        [positive("a", 0, 6), positive("b", 3, 9)], {"a", "b"}, vocab(),
        pseudo_o_per_window=32, o_buffer=1, max_length=12, stride=2,
    )
    assert rows == []  # pseudo-negative-only windows cannot be trained
    assert counts["positive_projected_spans"] == 0
    assert counts["source_positive_spans"] == 2


def test_silver_target_rejects_missing_vocabulary_labels():
    text = "ABCDE FGHIJ KLMNO"
    with pytest.raises(KeyError):
        prepare_silver_doc(
            SyntheticCharacterTokenizer(), synthetic_doc(text),
            [positive("a", 0, 5, "ENT_MISSING")], set(), vocab(),
            max_length=12, stride=2,
        )


def test_fold_partition_rejects_missing_document_and_invalid_fold():
    docs = [{"phase": "phase_2", "document_id": f"phase_2:{i}"}
            for i in range(35)]
    contract = {
        "schema_version": "phase2_ner_ab_silver_protocol.v1",
        "phase": "phase_2", "documents": 35, "ner_positive_spans": 1138,
        "partition": {
            "grouping_verified": False,
            "assignments": [
                {"document_id": d["document_id"], "fold_index": i % 5}
                for i, d in enumerate(docs)
            ],
        },
    }
    a, b = fold_partition(contract, docs, fold=0)
    assert len(a) == 28 and len(b) == 7
    assert not a & b
    with pytest.raises(ValueError, match="assignments"):
        fold_partition({
            **contract, "partition": {**contract["partition"],
                                      "assignments": contract["partition"]["assignments"][:-1]},
        }, docs, fold=0)
    with pytest.raises(ValueError, match="Invalid provisional"):
        fold_partition(contract, docs, fold=5)
