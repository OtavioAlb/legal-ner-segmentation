"""Synthetic-only verification of interval review evidence contracts."""
from __future__ import annotations

import copy
import hashlib

import pytest

from legal_nlp.modeling.ner01_ner02_interval_review import (
    check_interval_pilot, prepare_interval_pilot,
)


def fixture():
    docs = []
    for i in range(60):
        text = "synthetic text " * 100
        phase = "phase_1" if i < 25 else "phase_2"
        docs.append({
            "document_id": f"{phase}:synthetic_{i:02}", "phase": phase,
            "text": text, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        })
    labels = [f"ENT_SYNTHETIC_{i:02}" for i in range(54)]
    sha = "a" * 64
    review = prepare_interval_pilot(docs, labels, sha)
    return docs, labels, sha, review


def test_prepare_five_pending_intervals_with_no_certification():
    docs, labels, sha, review = fixture()
    assert len(review) == 5
    assert len({x["document_id"] for x in review}) == 5
    assert all(x["phase"] == "phase_2" and x["status"] == "pending" for x in review)
    result = check_interval_pilot(docs, [], labels, sha, review)
    assert result["statuses"] == {"pending": 5}
    assert result["negative_O_labels_constructed"] == 0
    assert result["splits_created"] == 0
    assert result["training_ready"] is False
    assert result["gold_approval_inferred"] is False


def test_attested_interval_requires_all_labels_and_evidence():
    docs, labels, sha, review = fixture()
    review[0]["status"] = "attested_complete"
    with pytest.raises(ValueError, match="reviewer, evidence"):
        check_interval_pilot(docs, [], labels, sha, review)
    review[0].update({
        "reviewer_identifier": "synthetic reviewer",
        "evidence_reference": "synthetic audit",
        "decision_rationale": "synthetic full review",
    })
    with pytest.raises(ValueError, match="all 54"):
        check_interval_pilot(docs, [], labels, sha, review)
    review[0]["reviewed_labels"] = list(labels)
    result = check_interval_pilot(docs, [], labels, sha, review)
    assert result["counts"]["attested_intervals"] == 1
    assert result["gold_approval_inferred"] is False
    assert result["negative_O_labels_constructed"] == 0


def test_no_completed_attestation_when_interval_cuts_positive():
    docs, labels, sha, review = fixture()
    target = review[0]
    end = target["end"]
    annotations = [{
        "task": "NER", "document_id": target["document_id"],
        "start": end - 3, "end": end + 4,
    }]
    target.update({
        "status": "attested_complete", "reviewed_labels": list(labels),
        "reviewer_identifier": "synthetic reviewer",
        "evidence_reference": "synthetic audit",
        "decision_rationale": "synthetic full review",
    })
    with pytest.raises(ValueError, match="boundary cuts"):
        check_interval_pilot(docs, annotations, labels, sha, review)


def test_attestation_rejects_stale_text_or_mutated_bounds():
    docs, labels, sha, review = fixture()
    stale = copy.deepcopy(review)
    stale[0]["document_text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source document"):
        check_interval_pilot(docs, [], labels, sha, stale)
    invalid = copy.deepcopy(review)
    invalid[0]["end"] -= 1
    with pytest.raises(ValueError, match="Interval identity"):
        check_interval_pilot(docs, [], labels, sha, invalid)


def test_reject_duplicate_interval_and_unexpected_phase():
    docs, labels, sha, review = fixture()
    dup = copy.deepcopy(review)
    dup.append(copy.deepcopy(dup[0]))
    with pytest.raises(ValueError, match="Repeated interval"):
        check_interval_pilot(docs, [], labels, sha, dup)
    invalid = copy.deepcopy(review)
    invalid[0]["document_id"] = docs[0]["document_id"]
    with pytest.raises(ValueError, match="non-Phase-2"):
        check_interval_pilot(docs, [], labels, sha, invalid)
