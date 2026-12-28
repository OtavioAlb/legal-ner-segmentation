"""Synthetic-only positive-geometry accounting for NER01/NER02."""
from __future__ import annotations

import copy

import pytest

from legal_nlp.modeling.ner01_ner02_positive_audit import analyze_positive_geometry


def _fixtures():
    doc = "phase_1:synthetic_document"
    rows = [
        {"document_id": doc, "region_id": "a", "phase": "phase_1",
         "task": "NER", "label": "ENT_ALPHA"},
        {"document_id": doc, "region_id": "b", "phase": "phase_1",
         "task": "NER", "label": "ENT_BETA"},
        {"document_id": doc, "region_id": "c", "phase": "phase_1",
         "task": "NER", "label": "ENT_GAMMA"},
        {"document_id": doc, "region_id": "d", "phase": "phase_1",
         "task": "NER", "label": "ENT_DELTA"},
        {"document_id": "phase_2:synthetic_document", "region_id": "z",
         "phase": "phase_2", "task": "NER", "label": "ENT_ALPHA"},
        {"document_id": doc, "region_id": "seg", "phase": "phase_1",
         "task": "SEG", "label": "SEG_ALPHA"},
    ]
    overlap = [{
        "document_id": doc, "task": "NER", "relation": "nested",
        "left_region_id": "a", "right_region_id": "b",
    }, {
        "document_id": doc, "task": "NER", "relation": "partial_overlap",
        "left_region_id": "b", "right_region_id": "c",
    }, {
        "document_id": doc, "task": "SEG", "relation": "nested",
        "left_region_id": "seg", "right_region_id": "other_seg",
    }]
    geometry = {
        (doc, "a"): (True, True, "exact_token_boundaries"),
        (doc, "b"): (True, True, "exact_token_boundaries"),
        (doc, "c"): (False, False, "start_boundary_mismatch"),
        (doc, "d"): (True, False, "exact_token_boundaries"),
        ("phase_2:synthetic_document", "z"):
            (True, True, "exact_token_boundaries"),
    }
    return rows, overlap, geometry


def test_positive_geometry_keeps_all_spans_and_accounts_for_overlap():
    rows, overlap, geometry = _fixtures()
    report = analyze_positive_geometry(rows, overlap, geometry)
    counts = report["counts"]
    assert counts["positive_spans"] == 5
    assert counts["positive_spans_in_overlap"] == 3
    assert counts["positive_spans_without_overlap"] == 2
    assert counts["isolated_exact_within_window"] == 1
    assert counts["not_isolated_exact_within_window"] == 4
    assert counts["exact_token_boundaries"] == 4
    assert counts["nonexact_token_boundaries"] == 1
    assert counts["not_wholly_within_a_window"] == 1
    assert report["by_phase"]["phase_1"]["positive_spans"] == 4
    assert report["by_phase"]["phase_2"]["isolated_exact_within_window"] == 1
    assert report["overlap_pairs_by_relation"] == {
        "nested": 1, "partial_overlap": 1,
    }
    assert report["by_label"]["ENT_ALPHA"]["positive_spans"] == 2


def test_rejects_unknown_overlap_reference():
    rows, overlap, geometry = _fixtures()
    overlap = copy.deepcopy(overlap)
    overlap[0]["right_region_id"] = "unknown"
    with pytest.raises(ValueError, match="unknown positive"):
        analyze_positive_geometry(rows, overlap, geometry)


def test_rejects_missing_token_geometry():
    rows, overlap, geometry = _fixtures()
    geometry.pop(("phase_1:synthetic_document", "d"))
    with pytest.raises(ValueError, match="Missing or repeated"):
        analyze_positive_geometry(rows, overlap, geometry)


def test_rejects_extra_token_geometry():
    rows, overlap, geometry = _fixtures()
    geometry[("phase_1:synthetic_document", "orphan")] = (
        True, True, "exact_token_boundaries"
    )
    with pytest.raises(ValueError, match="unknown NER region"):
        analyze_positive_geometry(rows, overlap, geometry)


def test_rejects_inconsistent_window_flag():
    rows, overlap, geometry = _fixtures()
    geometry[("phase_1:synthetic_document", "c")] = (
        False, True, "start_boundary_mismatch"
    )
    with pytest.raises(ValueError, match="Window eligibility"):
        analyze_positive_geometry(rows, overlap, geometry)
