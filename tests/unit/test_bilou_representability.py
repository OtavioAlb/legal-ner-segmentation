"""Synthetic representability tests. No judicial texts, weights, training or data export."""
import hashlib
import json

import pytest

from legal_nlp.io.jsonl import write_jsonl
from legal_nlp.modeling.bilou_representability import analyze_representability


class CharTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        assert kwargs["add_special_tokens"] is False
        return {"input_ids": [ord(ch) for ch in text],
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class ByteLevelTokenizer(CharTokenizer):
    def __call__(self, text, **kwargs):
        assert kwargs["add_special_tokens"] is False
        # "abc SEG": SEG token includes preceding whitespace.
        if text == "abc SEG":
            return {"input_ids": [1, 2, 3, 4],
                    "offset_mapping": [(0, 1), (1, 2), (2, 3), (3, 7)]}
        return super().__call__(text, **kwargs)


def setup_snapshot(tmp_path, *, annotations=None, tamper=False):
    root = tmp_path / "snapshot"
    root.mkdir()
    docs = [
        {"document_id": "phase_1:a", "phase": "phase_1",
         "text": "abc SEG", "text_sha256": hashlib.sha256(b"abc SEG").hexdigest()},
        {"document_id": "phase_2:b", "phase": "phase_2",
         "text": "abc xyz", "text_sha256": hashlib.sha256(b"abc xyz").hexdigest()},
    ]
    rows = annotations if annotations is not None else [
        {"document_id": "phase_1:a", "phase": "phase_1", "region_id": "r1",
         "task": "NER", "label": "ENT_COMARCA", "status": "consolidated",
         "source_status": "some_source", "start": 0, "end": 3,
         "text": "abc", "provenance": [{"source_row": 1}]},
        {"document_id": "phase_1:a", "phase": "phase_1", "region_id": "r2",
         "task": "SEG", "label": "SEG_RELATORIO", "status": "pending_review",
         "source_status": "pending", "start": 4, "end": 7,
         "text": "SEG", "provenance": [{"source_row": 2}]},
        {"document_id": "phase_2:b", "phase": "phase_2", "region_id": "r3",
         "task": "NER", "label": "ENT_ASSUNTO", "status": "pending_review",
         "source_status": "pending", "start": 0, "end": 3,
         "text": "abc", "provenance": {"project_id": 11}},
    ]
    write_jsonl(root / "documents.jsonl", docs)
    write_jsonl(root / "annotations.jsonl", rows)
    (root / "dataset_manifest.json").write_text(json.dumps({
        "kind": "diagnostic_snapshot", "training_ready": False,
        "splits_frozen": False,
        "document_count": len(docs), "annotation_count": len(rows),
    }))
    config = tmp_path / "experiments.json"
    config.write_text(json.dumps({
        "status": "design_only", "training_ready": False,
        "encoder_benchmark": {"encoders": [
            {"key": str(i), "checkpoint": "dummy-" + str(i)}
            for i in range(5)
        ]},
    }))
    if tamper:
        docs[0]["text"] = "bad"
        write_jsonl(root / "documents.jsonl", docs)
    return root, config, rows


def test_five_encoders_statuses_and_no_gold_promotion(tmp_path):
    root, config, rows = setup_snapshot(tmp_path)
    report = analyze_representability(
        root, config,
        tokenizer_loader=lambda checkpoint, allow_download: CharTokenizer(),
    )
    assert report["documents"] == 2
    assert report["total_source_annotation_rows"] == 3
    assert report["training_ready"] is False
    assert report["splits_frozen"] is False
    assert len(report["encoders"]) == 5
    assert report["encoders"][0]["annotation_alignment"] == {
        "individually_representable": 3,
    }
    label_counts = report["encoders"][0]["by_label_status"]
    assert len(label_counts) == 3
    assert {item["label"] for item in label_counts} == {
        "ENT_COMARCA", "SEG_RELATORIO", "ENT_ASSUNTO"
    }
    assert all(item["count"] == 1 for item in label_counts)
    assert all(r["status"] == "analyzed" for r in report["encoders"])
    assert len(rows) == 3
    assert "abc SEG" not in json.dumps(report)
    assert "phase_1:a" not in json.dumps(report)


def test_bytelevel_prefix_is_safe_and_does_not_move_gold(tmp_path):
    root, config, _ = setup_snapshot(tmp_path)
    report = analyze_representability(
        root, config, tokenizer_loader=lambda checkpoint, allow_download: ByteLevelTokenizer(),
    )
    assert report["encoders"][0]["annotation_alignment"] == {
        "individually_representable": 3,
    }


def test_overlaps_are_reported_not_dropped(tmp_path):
    root, config, rows = setup_snapshot(tmp_path)
    original = rows[0]
    rows.append({
        **original, "region_id": "r1_alt", "label": "ENT_ASSUNTO",
        "start": 1, "end": 3, "text": "bc",
    })
    write_jsonl(root / "annotations.jsonl", rows)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    manifest["annotation_count"] = len(rows)
    (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    report = analyze_representability(
        root, config, tokenizer_loader=lambda checkpoint, allow_download: CharTokenizer(),
    )
    entry = report["encoders"][0]["document_counts"]
    assert entry["rows_with_structural_conflicts"] == 2
    assert entry["no_local_obstruction_rows"] == 2
    assert report["training_ready"] is False


def test_reject_changed_source_hash(tmp_path):
    root, config, _ = setup_snapshot(tmp_path, tamper=True)
    with pytest.raises(ValueError, match="SHA-256"):
        analyze_representability(
            root, config, tokenizer_loader=lambda checkpoint, allow_download: CharTokenizer(),
        )


def test_reject_training_ready_source(tmp_path):
    root, config, _ = setup_snapshot(tmp_path)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    manifest["training_ready"] = True
    (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="nontraining"):
        analyze_representability(
            root, config, tokenizer_loader=lambda checkpoint, allow_download: CharTokenizer(),
        )


def test_reject_source_text_mismatch(tmp_path):
    root, config, rows = setup_snapshot(tmp_path)
    rows[0]["text"] = "wrong"
    write_jsonl(root / "annotations.jsonl", rows)
    with pytest.raises(ValueError, match="span-text mismatch"):
        analyze_representability(
            root, config, tokenizer_loader=lambda checkpoint, allow_download: CharTokenizer(),
        )


def test_harmonized_view_requires_verified_source_hashes(tmp_path):
    root, config, rows = setup_snapshot(tmp_path)
    derived = tmp_path / "derived"
    derived.mkdir()
    view_rows = [{**row, "source_label": row["label"],
                  "source_task": row["task"]} for row in rows]
    write_jsonl(derived / "annotations_harmonized.jsonl", view_rows)
    (derived / "harmonization_manifest.json").write_text(json.dumps({
        "kind": "derived_diagnostic_label_view",
        "training_ready": False, "splits_frozen": False,
        "formal_gold_approval": False,
        "output_annotations": len(rows),
        "source_sha256": {"dataset_manifest.json": "invalid"},
    }))
    with pytest.raises(ValueError, match="checksum"):
        analyze_representability(
            root, config, harmonized=derived,
            tokenizer_loader=lambda checkpoint, allow_download: CharTokenizer(),
        )


def test_failed_tokenizer_counted_without_source_leakage(tmp_path):
    root, config, _ = setup_snapshot(tmp_path)
    def fail_load(checkpoint, allow_download):
        raise RuntimeError("private source is never in output")

    report = analyze_representability(root, config, tokenizer_loader=fail_load)
    assert all(r["status"] == "tokenizer_load_failed" for r in report["encoders"])
    assert "private source" not in json.dumps(report)


def test_oracle_probe_distinguishes_internal_overlap_from_boundary_loss():
    """Internal overlapping tokenizer intervals may still recover exact bounds."""
    from legal_nlp.modeling.bilou_representability import (
        _oracle_internal_overlap_roundtrip,
    )
    from legal_nlp.modeling.hf_tokenizer_adapter import TokenizedDocument
    from legal_nlp.modeling.token_alignment import AlignmentError, Span, project_bilou

    text = "ABCDEFGH"
    offsets = ((0, 3), (2, 5), (5, 8))
    original = Span("doc", "SEG", "SEG_RELATORIO", 0, 8)
    doc = TokenizedDocument(
        "doc", hashlib.sha256(text.encode()).hexdigest(),
        (1, 2, 3), offsets,
    )
    with pytest.raises(AlignmentError, match="Ambiguous overlapping"):
        project_bilou(text, "doc", "SEG", [original], offsets)
    assert _oracle_internal_overlap_roundtrip(doc, text, original)

    different_end = Span("doc", "SEG", "SEG_RELATORIO", 0, 7)
    assert not _oracle_internal_overlap_roundtrip(doc, text, different_end)


def test_internal_overlap_oracle_reports_aggregate_without_changing_strict_count(tmp_path):
    from legal_nlp.modeling.bilou_representability import analyze_representability

    class InternalOverlapTokenizer(CharTokenizer):
        def __call__(self, text, **kwargs):
            if text == "abc SEG":
                # Start and end coincide with annotated SEG, but internal
                # subtokens overlap on non-whitespace characters.
                return {"input_ids": [1, 2, 3, 4, 5],
                        "offset_mapping": [(0, 1), (1, 2), (2, 3),
                                           (4, 6), (5, 7)]}
            return super().__call__(text, **kwargs)

    root, cfg, _ = setup_snapshot(tmp_path)
    report = analyze_representability(
        root, cfg, tokenizer_loader=lambda checkpoint, allow_download:
        InternalOverlapTokenizer(),
    )
    encoder = report["encoders"][0]
    assert encoder["annotation_alignment"]["token_offset_overlap"] == 1
    assert encoder["annotation_alignment"]["individually_representable"] == 2
    assert encoder["internal_overlap_oracle_probe"]["by_task"] == [{
        "task": "SEG", "verdict": "exact_oracle_roundtrip", "count": 1,
    }]
    assert encoder["internal_overlap_oracle_probe"]["by_seg_label"] == [{
        "label": "SEG_RELATORIO", "verdict": "exact_oracle_roundtrip", "count": 1,
    }]
    assert report["training_ready"] is False
    assert "abc SEG" not in json.dumps(report)
