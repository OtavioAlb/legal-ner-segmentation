"""Synthetic regression tests for ephemeral RoBERTaLexPT empty-offset geometry."""
import hashlib
import json

from legal_nlp.io.jsonl import write_jsonl
from legal_nlp.modeling.robertalexpt_zero_width_probe import (
    _ephemeral_positive_offset_view, probe_zero_width_boundary_impact,
)


class ZeroWidthTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        assert kwargs["truncation"] is False
        if text == "ABCDE":
            return {
                "input_ids": [1, 2, 3, 4],
                "offset_mapping": [(0, 2), (2, 2), (2, 4), (4, 5)],
            }
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_ephemeral_view_keeps_positive_geometry_and_does_not_mutate_tokenizer():
    text = "ABCDE"
    tokenizer = ZeroWidthTokenizer()
    view, dropped = _ephemeral_positive_offset_view(tokenizer, "synthetic", text)
    assert dropped == 1
    assert view.offsets == ((0, 2), (2, 4), (4, 5))
    assert view.input_ids == (1, 3, 4)
    assert tokenizer(text, truncation=False)["input_ids"] == [1, 2, 3, 4]


def test_probe_only_analyzes_failed_documents_and_never_exports_private_text(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    rows = [
        {"document_id": "phase_1:a", "phase": "phase_1", "text": "ABCDE",
         "text_sha256": hashlib.sha256(b"ABCDE").hexdigest()},
        {"document_id": "phase_2:b", "phase": "phase_2", "text": "ZYX",
         "text_sha256": hashlib.sha256(b"ZYX").hexdigest()},
    ]
    write_jsonl(root / "documents.jsonl", rows)
    write_jsonl(root / "annotations.jsonl", [
        {
            "document_id": "phase_1:a", "phase": "phase_1",
            "region_id": "r1", "task": "SEG", "label": "SEG_RELATORIO",
            "start": 0, "end": 5, "text": "ABCDE",
            "status": "pending_review", "source_status": "proposed",
            "provenance": {"from": "synthetic"},
        },
        {
            "document_id": "phase_1:a", "phase": "phase_1",
            "region_id": "r2", "task": "NER", "label": "ENT_ASSUNTO",
            "start": 1, "end": 4, "text": "BCD",
            "status": "consolidated", "source_status": "synthetic",
            "provenance": {"from": "synthetic"},
        },
    ])
    (root / "dataset_manifest.json").write_text(json.dumps({
        "kind": "diagnostic_snapshot", "training_ready": False,
        "splits_frozen": False, "document_count": 2, "annotation_count": 2,
    }), encoding="utf-8")
    report = probe_zero_width_boundary_impact(
        root, tokenizer_loader=lambda checkpoint, **kwargs: ZeroWidthTokenizer(),
    )
    assert report["document_outcomes"] == {
        "positive_offset_view_constructed": 1, "tokenized_without_failure": 1
    }
    assert report["affected_documents_with_ephemeral_view"] == 1
    assert report["zero_width_token_occurrences_excluded_only_in_probe"] == 1
    assert report["span_roundtrip_by_task_and_status"] == [
        {"task": "NER", "status": "consolidated",
         "verdict": "individual_not_representable", "count": 1},
        {"task": "SEG", "status": "pending_review",
         "verdict": "individual_exact_roundtrip", "count": 1},
    ]
    assert report["span_failure_reasons_by_task_and_status"] == [
        {"task": "NER", "status": "consolidated",
         "reason": "start_boundary", "count": 1},
    ]
    serialized = json.dumps(report)
    assert "ABCDE" not in serialized
    assert "phase_1:a" not in serialized
    assert "r1" not in serialized
    assert "token_offset_mapping" not in serialized
    assert report["training_ready"] is False
