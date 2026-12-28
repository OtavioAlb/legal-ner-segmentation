"""Only synthetic evidence: review cannot silently approve gold or splits."""
from __future__ import annotations

import copy
import hashlib

import pytest

from legal_nlp.modeling.ner01_ner02_review_evidence import (
    evaluate_human_reviews, initial_review_rows,
)


def _docs():
    return [
        {
            "document_id": f"phase_{1 if i < 25 else 2}:synthetic_{i:02}",
            "phase": "phase_1" if i < 25 else "phase_2",
            "text": f"synthetic example {i} without real judicial text",
            "text_sha256": hashlib.sha256(
                f"synthetic example {i} without real judicial text".encode()
            ).hexdigest(),
        }
        for i in range(60)
    ]


def _fixture():
    docs = _docs()
    labels = [f"ENT_SYNTHETIC_{i:02}" for i in range(54)]
    counts = {doc["document_id"]: 1 for doc in docs}
    cover, process = initial_review_rows(docs, "a" * 64, labels, counts)
    return docs, labels, cover, process


def test_pending_review_does_not_approve_negatives_or_grouped_splits():
    docs, labels, cover, process = _fixture()
    result = evaluate_human_reviews(docs, labels, cover, process, "a" * 64)
    assert result["coverage"]["status_counts"] == {"pending": 60}
    assert result["process"]["status_counts"] == {"pending": 60}
    assert result["documents_with_both_attestations"] == 0
    assert result["negative_O_labels_constructed"] == 0
    assert result["splits_created"] == 0
    assert result["gold_approval_inferred"] is False
    assert result["training_ready"] is False


def test_review_requires_evidence_and_all_54_labels():
    docs, labels, cover, process = _fixture()
    cover[0]["review_status"] = "attested_complete"
    with pytest.raises(ValueError, match="reviewer, reference and rationale"):
        evaluate_human_reviews(docs, labels, cover, process, "a" * 64)
    cover[0].update(
        reviewer_identifier="synthetic reviewer",
        evidence_reference="synthetic review evidence",
        decision_rationale="synthetic complete review",
    )
    with pytest.raises(ValueError, match="all 54"):
        evaluate_human_reviews(docs, labels, cover, process, "a" * 64)
    cover[0]["reviewed_labels"] = list(labels)
    result = evaluate_human_reviews(docs, labels, cover, process, "a" * 64)
    assert result["coverage"]["status_counts"]["attested_complete"] == 1
    assert result["negative_O_labels_constructed"] == 0


def test_process_verification_requires_cnj_id_and_explicit_evidence():
    docs, labels, cover, process = _fixture()
    process[0].update(
        review_status="verified",
        reviewer_identifier="synthetic reviewer",
        evidence_reference="synthetic evidence",
        decision_rationale="synthetic exact match",
        approved_primary_process_id="invalid",
    )
    with pytest.raises(ValueError, match="canonical CNJ"):
        evaluate_human_reviews(docs, labels, cover, process, "a" * 64)
    process[0]["approved_primary_process_id"] = "0000001-22.2026.8.26.0100"
    process[1].update(
        review_status="verified",
        reviewer_identifier="synthetic reviewer",
        evidence_reference="synthetic evidence",
        decision_rationale="synthetic match",
        approved_primary_process_id="0000001-22.2026.8.26.0100",
    )
    result = evaluate_human_reviews(docs, labels, cover, process, "a" * 64)
    assert result["verified_process_groups_with_multiple_documents"] == 1
    assert result["verified_process_documents_in_multidoc_groups"] == 2
    assert result["splits_created"] == 0


def test_rejects_stale_snapshot_and_missing_documents():
    docs, labels, cover, process = _fixture()
    stale = copy.deepcopy(cover)
    stale[0]["document_text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="immutable source"):
        evaluate_human_reviews(docs, labels, stale, process, "a" * 64)
    with pytest.raises(ValueError, match="Missing documents"):
        evaluate_human_reviews(docs, labels, cover[:-1], process, "a" * 64)


def test_rejects_unknown_coverage_label_and_fake_approval():
    docs, labels, cover, process = _fixture()
    cover[0]["reviewed_labels"] = ["ENT_UNREGISTERED"]
    with pytest.raises(ValueError, match="effective inventory"):
        evaluate_human_reviews(docs, labels, cover, process, "a" * 64)
    docs, labels, cover, process = _fixture()
    process[0]["approved_primary_process_id"] = "0000001-22.2026.8.26.0100"
    with pytest.raises(ValueError, match="Unverified process"):
        evaluate_human_reviews(docs, labels, cover, process, "a" * 64)
