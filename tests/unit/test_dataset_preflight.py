"""Synthetic preflight checks: no training, no private content, no real encoders."""
import hashlib
import json

import pytest

from legal_nlp.io.jsonl import write_jsonl
from legal_nlp.modeling.dataset_preflight import (
    DatasetPreflightError,
    assess_dataset_preflight,
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path):
    root = tmp_path / "diagnostic"
    root.mkdir()
    text = "abc def"
    write_jsonl(root / "documents.jsonl", [{
        "document_id": "phase_2:fixture", "phase": "phase_2",
        "idacordao": "fixture", "text": text,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }])
    write_jsonl(root / "annotations.jsonl", [
        {"document_id": "phase_2:fixture", "phase": "phase_2", "region_id": "r1",
         "task": "NER", "label": "ENT_COMARCA", "start": 0, "end": 3,
         "text": "abc", "status": "consolidated",
         "source_status": "CONCORDANCIA_ORIGINAL",
         "provenance": {"original_region_id": "r1"}},
        {"document_id": "phase_2:fixture", "phase": "phase_2", "region_id": "r2",
         "task": "SEG", "label": "SEG_RELATORIO", "start": 4, "end": 7,
         "text": "def", "status": "pending_review",
         "source_status": "PENDENTE_GEOMETRIA",
         "provenance": {"original_region_id": "r2"}},
    ])
    (root / "dataset_manifest.json").write_text(json.dumps({
        "kind": "diagnostic_snapshot", "training_ready": False,
        "splits_frozen": False, "corpus_version": "synthetic",
        "document_count": 1, "annotation_count": 2,
        "taxonomy_version": "1.1.0",
        "input_sha256": {"synthetic": "verified"},
    }))
    config = tmp_path / "encoders.json"
    config.write_text(json.dumps({
        "status": "design_only", "training_ready": False,
        "encoder_benchmark": {"encoders": [
            {"key": f"e{i}", "checkpoint": f"dummy-{i}"} for i in range(5)
        ]},
    }))
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({
        "schema_version": "bilou_representability_diagnostic.v1",
        "kind": "read_only_aggregate_diagnostic",
        "training_ready": False, "gold_approval": False,
        "splits_frozen": False, "text_or_offsets_exported": False,
        "experiment_config_sha256": _sha(config),
        "documents": 1, "total_source_annotation_rows": 2,
        "source": {
            "view": "snapshot_original_labels",
            "input_sha256": {
                name: _sha(root / name)
                for name in ("dataset_manifest.json", "documents.jsonl", "annotations.jsonl")
            },
        },
        "annotation_status_counts": [
            {"phase": "phase_2", "task": "NER", "status": "consolidated", "count": 1},
            {"phase": "phase_2", "task": "SEG", "status": "pending_review", "count": 1},
        ],
        "encoders": [{
            "encoder": f"e{i}", "status": "analyzed",
            "annotation_alignment": {"individually_representable": 2},
            "document_counts": {"no_local_obstruction_rows": 2},
            "by_label_status": [
                {"task": "NER", "label": "ENT_COMARCA",
                 "status": "consolidated",
                 "category": "individually_representable", "count": 1},
                {"task": "SEG", "label": "SEG_RELATORIO",
                 "status": "pending_review",
                 "category": "individually_representable", "count": 1},
            ],
        } for i in range(5)],
    }))
    return root, audit, config


def test_diagnostics_never_approve_training(tmp_path):
    root, audit, config = fixture(tmp_path)
    report = assess_dataset_preflight(root, audit, config)
    assert report["training_ready"] is False
    assert report["gold_approval"] is False
    assert report["splits_frozen"] is False
    assert report["pending_review_rows"] == 1
    assert report["diagnostic_candidate_rows"] == 2
    assert len(report["encoders"]) == 5
    assert all(x["individual_representability_fraction"] == 1.0
               for x in report["encoders"])
    assert "no_formally_approved_gold_artifact" in report["blockers"]
    assert "no_approved_grouped_splits" in report["blockers"]
    assert "annotation_adjudication_complete" in report["blockers"]
    assert "abc def" not in json.dumps(report)
    assert "phase_2:fixture" not in json.dumps(report)


def test_tampered_diagnostic_snapshot_is_rejected(tmp_path):
    root, audit, config = fixture(tmp_path)
    with (root / "documents.jsonl").open("a") as f:
        f.write(" ")
    with pytest.raises(DatasetPreflightError, match="SHA-256"):
        assess_dataset_preflight(root, audit, config)


def test_tampered_experiment_config_is_rejected(tmp_path):
    root, audit, config = fixture(tmp_path)
    cfg = json.loads(config.read_text())
    cfg["encoder_benchmark"]["encoders"][0]["checkpoint"] = "changed"
    config.write_text(json.dumps(cfg))
    with pytest.raises(DatasetPreflightError, match="Experiment config"):
        assess_dataset_preflight(root, audit, config)


def test_missing_per_label_count_is_rejected(tmp_path):
    root, audit, config = fixture(tmp_path)
    data = json.loads(audit.read_text())
    data["encoders"][0]["by_label_status"].pop()
    audit.write_text(json.dumps(data))
    with pytest.raises(DatasetPreflightError, match="Per-label support"):
        assess_dataset_preflight(root, audit, config)


def test_missing_candidate_diagnostics_is_rejected(tmp_path):
    root, audit, config = fixture(tmp_path)
    data = json.loads(audit.read_text())
    data["encoders"][0]["annotation_alignment"] = {
        "individually_representable": 1,
    }
    audit.write_text(json.dumps(data))
    with pytest.raises(DatasetPreflightError, match="Missing or duplicate"):
        assess_dataset_preflight(root, audit, config)


def test_failed_tokenizer_is_blocker(tmp_path):
    root, audit, config = fixture(tmp_path)
    data = json.loads(audit.read_text())
    data["encoders"][1] = {
        "encoder": "e1", "status": "tokenizer_load_failed",
    }
    audit.write_text(json.dumps(data))
    report = assess_dataset_preflight(root, audit, config)
    assert "not_all_tokenizers_analyzed" in report["blockers"]


def test_alignment_and_overlap_are_separate_blockers(tmp_path):
    root, audit, config = fixture(tmp_path)
    data = json.loads(audit.read_text())
    e = data["encoders"][0]
    e["annotation_alignment"] = {
        "individually_representable": 1, "start_boundary": 1,
    }
    e["document_counts"]["no_local_obstruction_rows"] = 0
    e["by_label_status"][1]["category"] = "start_boundary"
    audit.write_text(json.dumps(data))
    report = assess_dataset_preflight(root, audit, config)
    assert "some_spans_unrepresentable_in_flat_bilou" in report["blockers"]
    assert "observed_flat_bilou_structural_conflicts" in report["blockers"]


def test_no_pending_still_requires_formal_gold_approval(tmp_path):
    root, audit, config = fixture(tmp_path)
    rows = [
        json.loads(s) for s in (root / "annotations.jsonl").read_text().splitlines()
    ]
    rows[1]["status"] = "consolidated"
    write_jsonl(root / "annotations.jsonl", rows)
    source = json.loads(audit.read_text())
    source["source"]["input_sha256"]["annotations.jsonl"] = _sha(root / "annotations.jsonl")
    source["annotation_status_counts"][1]["status"] = "consolidated"
    for e in source["encoders"]:
        e["by_label_status"][1]["status"] = "consolidated"
    audit.write_text(json.dumps(source))
    report = assess_dataset_preflight(root, audit, config)
    assert "annotation_adjudication_complete" not in report["blockers"]
    assert report["training_ready"] is False
    assert "no_formally_approved_gold_artifact" in report["blockers"]


def test_falsified_phase_status_counts_rejected(tmp_path):
    root, audit, config = fixture(tmp_path)
    data = json.loads(audit.read_text())
    data["annotation_status_counts"][0]["phase"] = "phase_1"
    audit.write_text(json.dumps(data))
    with pytest.raises(DatasetPreflightError, match="Phase/status"):
        assess_dataset_preflight(root, audit, config)


def test_legacy_report_without_by_label_status_has_actionable_error(tmp_path):
    root, audit, config = fixture(tmp_path)
    report = json.loads(audit.read_text())
    del report["encoders"][0]["by_label_status"]
    audit.write_text(json.dumps(report))
    with pytest.raises(DatasetPreflightError, match="Legacy representability report"):
        assess_dataset_preflight(root, audit, config)


def test_per_label_category_totals_must_match_summary(tmp_path):
    root, audit, config = fixture(tmp_path)
    report = json.loads(audit.read_text())
    report["encoders"][0]["by_label_status"][0]["category"] = "start_boundary"
    audit.write_text(json.dumps(report))
    with pytest.raises(DatasetPreflightError, match="Per-label category totals mismatch"):
        assess_dataset_preflight(root, audit, config)
