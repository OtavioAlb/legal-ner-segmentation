"""Synthetic-only tests for NER03 provenance comparisons."""
from __future__ import annotations

import copy

import pytest

from legal_nlp.modeling.ner03_phase_provenance import (
    summarize_ner03_phase_provenance,
)


def _dataset():
    rows, pairs = [], []
    # Synthetic hub-and-spoke nested spans: only the hub overlaps children.
    # Each child interval is disjoint from all other children.
    # Remaining positives are isolated. No personal or legal data involved.
    for phase, total, interactions in (
        ("phase_1", 2036, 1487), ("phase_2", 1138, 31)
    ):
        doc_id = phase + ":synthetic"
        hub = {
            "document_id": doc_id, "region_id": "hub", "task": "NER",
            "phase": phase, "start": 0, "end": 2 * interactions + 1,
            "label": "ENT_SYNTHETIC_HUB",
            "provenance": {"sources": [{
                "source_label": "ENT_SYNTHETIC_HUB",
                "provenance": [
                    {"annotation_id": phase + "_hub", "annotator_id": "A",
                     "selection_status": "reviewed_final"}
                ],
            }]},
        }
        rows.append(hub)
        for i in range(total - 1):
            linked = i < interactions
            converted = phase == "phase_1" and i < 178
            if linked:
                start = i * 2 + 1
            else:
                start = 2 * interactions + 10 + 2 * (i - interactions)
            end = start + 1
            region = phase + "_child_" + str(i)
            rows.append({
                "document_id": doc_id, "region_id": region, "task": "NER",
                "phase": phase, "start": start, "end": end,
                "label": "ENT_DECISAO_VOTO_VENCEDOR" if converted
                         else "ENT_SYNTHETIC_CHILD",
                "provenance": {"sources": [{
                    "source_label": "SEG_DECISAO_VOTO_VENCEDOR" if converted
                                    else "ENT_SYNTHETIC_CHILD",
                    "provenance": [{
                        "annotation_id": phase + "_" + str(i),
                        "annotator_id": "A" if i % 2 else "B",
                        "selection_status": "reviewed_final",
                    }],
                }]},
            })
            if linked:
                pairs.append({
                    "task": "NER", "document_id": doc_id, "relation": "nested",
                    "left_region_id": "hub", "right_region_id": region,
                })
    return rows, pairs


def test_phase_and_harmonization_views_preserve_all_positives():
    rows, pairs = _dataset()
    result = summarize_ner03_phase_provenance(
        rows, pairs, source_manifest_sha256="a" * 64
    )
    assert result["ner_positive_spans"] == 3174
    assert result["ner_spans_by_phase"] == {"phase_1": 2036, "phase_2": 1138}
    assert result["legacy_vote_conversions"] == {
        "ENT_DECISAO_VOTO_VENCEDOR": 178,
    }
    assert result["overlap_pairs"] == 1518
    assert result["overlap_pairs_by_phase_relation"] == [
        {"phase": "phase_1", "relation": "nested", "pairs": 1487},
        {"phase": "phase_2", "relation": "nested", "pairs": 31},
    ]
    assert result["phase1_annotator_id_relationship"] == {
        "different_annotator_ids": 744,
        "shared_annotator_id": 743,
    }
    views = {x["id"]: x for x in result["experimental_views"]}
    assert views["NER03-ALL"]["positive_spans"] == 3174
    assert views["NER03-F1"]["positive_spans"] == 2036
    assert views["NER03-F2"]["positive_spans"] == 1138
    assert views["NER03-NO-LEGACY-VOTE"]["positive_spans"] == 2996
    assert views["NER03-NO-LEGACY-VOTE"]["overlap_pairs"] == 1340
    assert all(view["execution_allowed"] is False for view in views.values())
    assert result["spans_deleted"] == 0
    assert result["negative_O_labels_constructed"] == 0
    assert result["training_ready"] is False
    assert result["annotation_error_inferred"] is False


def test_rejects_mismatched_overlap_geometry():
    rows, pairs = _dataset()
    wrong = copy.deepcopy(pairs)
    wrong[0]["relation"] = "partial_overlap"
    with pytest.raises(ValueError, match="Reported overlap"):
        summarize_ner03_phase_provenance(
            rows, wrong, source_manifest_sha256="a" * 64
        )


def test_rejects_broken_pair_reference():
    rows, pairs = _dataset()
    wrong = copy.deepcopy(pairs)
    wrong[0]["right_region_id"] = "missing"
    with pytest.raises(ValueError, match="known positive"):
        summarize_ner03_phase_provenance(
            rows, wrong, source_manifest_sha256="a" * 64
        )


def test_rejects_duplicate_overlap_pair():
    rows, pairs = _dataset()
    wrong = copy.deepcopy(pairs)
    wrong[0]["left_region_id"], wrong[0]["right_region_id"] = (
        wrong[0]["right_region_id"], wrong[0]["left_region_id"]
    )
    wrong[1] = dict(wrong[0])
    with pytest.raises(ValueError, match="Duplicate overlap pair"):
        summarize_ner03_phase_provenance(
            rows, wrong, source_manifest_sha256="a" * 64
        )


def test_rejects_unsupported_harmonization():
    rows, pairs = _dataset()
    wrong = copy.deepcopy(rows)
    converted = next(r for r in wrong if r["phase"] == "phase_1"
                     and r["label"] == "ENT_DECISAO_VOTO_VENCEDOR")
    converted["phase"] = "phase_2"
    with pytest.raises(ValueError, match="Only Phase 1"):
        summarize_ner03_phase_provenance(
            wrong, pairs, source_manifest_sha256="a" * 64
        )


def test_mixed_legacy_source_provenance_is_preserved_and_counted():
    rows, pairs = _dataset()
    mixed = copy.deepcopy(rows)
    converted = next(r for r in mixed if r["phase"] == "phase_1"
                     and r["label"] == "ENT_DECISAO_VOTO_VENCEDOR")
    converted["provenance"]["sources"].append({
        "source_label": "ENT_SYNTHETIC",
        "provenance": [],
    })
    result = summarize_ner03_phase_provenance(
        mixed, pairs, source_manifest_sha256="a" * 64
    )
    assert result["mixed_legacy_and_ordinary_sources_by_phase"] == {"phase_1": 1}
    assert result["ner_positive_spans"] == 3174
    assert result["overlap_pairs"] == 1518
    assert result["spans_deleted"] == 0
