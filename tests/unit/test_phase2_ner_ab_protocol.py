"""Synthetic-only tests for deterministic Phase-2 A/B partition contracts."""
from __future__ import annotations

import pytest

from legal_nlp.modeling.phase2_ner_ab_protocol import (
    phase2_group_folds, build_phase2_ab_protocol,
)


def synthetic_inventory():
    docs = []
    for i in range(60):
        phase = "phase_1" if i < 25 else "phase_2"
        j = i - 25 if i >= 25 else i
        process_id = (
            "0000001-22.2026.8.26.0100" if i in (25, 26) else
            "0000002-22.2026.8.26.0100" if i == 27 else None
        )
        doc = {
            "phase": phase, "document_id": f"{phase}:synthetic_{j:02}",
            "text": "Conteúdo sintético sem número processual. " * 5,
        }
        if process_id:
            doc["process_id"] = process_id
        docs.append(doc)
    rows = []
    phase2_ids = [d["document_id"] for d in docs if d["phase"] == "phase_2"]
    # Exact 1,138 positives; 31 overlap-pair references involving exactly 45
    # synthetic positive identifiers for the source contract.
    for i in range(1138):
        rows.append({
            "task": "NER", "phase": "phase_2",
            "document_id": phase2_ids[0] if i < 45 else phase2_ids[i % 35],
            "region_id": f"r{i}", "label": f"ENT_SYNTH_{i % 54}",
        })
    pairs = []
    # 45 vertices in 31 edges: 14 chain edges, 15 disjoint, 2 reused.
    for i in range(31):
        if i < 14:
            left, right = i, i + 1
        elif i < 29:
            left, right = 15 + 2*(i-14), 16 + 2*(i-14)
        else:
            left, right = (0, 2) if i == 29 else (3, 5)
        # All 45 test references resolve to actual positives in one document.
        pairs.append({
            "task": "NER", "document_id": phase2_ids[0],
            "left_region_id": f"r{left}",
            "right_region_id": f"r{right}",
        })
    return docs, rows, pairs


def test_fold_assignments_deterministic_and_keep_shared_candidates_together():
    docs, spans, _ = synthetic_inventory()
    a = phase2_group_folds(docs, spans, seed=42, folds=5)
    b = phase2_group_folds(docs, spans, seed=42, folds=5)
    assert a == b
    assert len(a["assignments"]) == 35
    assert sum(x["documents"] for x in a["fold_summaries"]) == 35
    assert sum(x["ner_positive_spans"] for x in a["fold_summaries"]) == 1138
    assert a["grouping_verified"] is False
    assert a["split_leakage_absence_certified"] is False
    grouped = {x["document_id"]: x["fold_index"] for x in a["assignments"]}
    assert grouped["phase_2:synthetic_00"] == grouped["phase_2:synthetic_01"]


def test_requires_phase2_inventory_and_1138_positives():
    docs, spans, _ = synthetic_inventory()
    with pytest.raises(ValueError, match="35 unique"):
        phase2_group_folds(docs[:-1], spans)
    with pytest.raises(ValueError, match="1,138"):
        phase2_group_folds(docs, spans[:-1])


def test_arm_contract_requires_exact_phase2_overlap_evidence():
    docs, spans, pairs = synthetic_inventory()
    # 31 distinct pairs with exactly 45 distinct region identifiers.
    distinct = {(p["document_id"], x) for p in pairs
                for x in (p["left_region_id"], p["right_region_id"])}
    assert len(distinct) == 45
    preflight = {
        "report": {"training_ready": False, "source_manifest_sha256": "a"*64},
        "overlap_rows": pairs,
    }
    result = build_phase2_ab_protocol(preflight, docs, spans)
    assert result["phase"] == "phase_2"
    assert [arm["id"] for arm in result["arms"]] == ["A", "B"]
    assert result["evaluation"]["actual_precision_f1_not_certified"] is True
    assert result["negative_O_labels_certified"] == 0
    assert result["training_ready"] is False
    assert result["no_manual_review_required"] is True
    with pytest.raises(ValueError, match="overlap pairs"):
        build_phase2_ab_protocol({**preflight, "overlap_rows": pairs[:-1]}, docs, spans)

def test_overlap_pairs_reject_orphan_and_self_reference():
    docs, spans, pairs = synthetic_inventory()
    preflight = {
        "report": {"training_ready": False, "source_manifest_sha256": "a"*64},
        "overlap_rows": pairs,
    }
    orphan = [dict(p) for p in pairs]
    orphan[0]["left_region_id"] = "nonexistent_positive"
    with pytest.raises(ValueError, match="missing positive"):
        build_phase2_ab_protocol({**preflight, "overlap_rows": orphan}, docs, spans)
    self_ref = [dict(p) for p in pairs]
    self_ref[0]["right_region_id"] = self_ref[0]["left_region_id"]
    with pytest.raises(ValueError, match="same span twice"):
        build_phase2_ab_protocol({**preflight, "overlap_rows": self_ref}, docs, spans)
