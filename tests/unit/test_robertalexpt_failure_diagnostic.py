"""Synthetic-only RoBERTaLexPT document failure diagnostic tests."""
import hashlib
import json

import pytest

from legal_nlp.io.jsonl import write_jsonl
from legal_nlp.modeling.robertalexpt_failure_diagnostic import (
    CHECKPOINT, diagnose_document_tokenization,
)
from legal_nlp.modeling.hf_tokenizer_adapter import TokenizerAdapterError


class SyntheticFastTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        assert kwargs["truncation"] is False
        if text == "FAIL":
            raise ValueError("SENSITIVE PRIVATE TEXT SHOULD NOT BE LOGGED")
        if text == "OFFSET":
            return {"input_ids": [1, 2], "offset_mapping": [(0, 4), (2, 6)]}
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def make_snapshot(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    samples = [
        ("phase_1:a", "phase_1", "OK"),
        ("phase_2:b", "phase_2", "FAIL"),
        ("phase_2:c", "phase_2", "OFFSET"),
    ]
    docs = [{
        "document_id": ident, "phase": phase, "text": text,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    } for ident, phase, text in samples]
    write_jsonl(root / "documents.jsonl", docs)
    (root / "dataset_manifest.json").write_text(json.dumps({
        "kind": "diagnostic_snapshot",
        "training_ready": False, "splits_frozen": False,
        "document_count": len(docs),
    }), encoding="utf-8")
    return root


def load_synthetic(checkpoint, *, allow_download=False):
    assert checkpoint == CHECKPOINT
    assert allow_download is False
    return SyntheticFastTokenizer()


def test_aggregate_failure_categories_have_no_private_text_or_document_ids(tmp_path):
    root = make_snapshot(tmp_path)
    out = diagnose_document_tokenization(root, tokenizer_loader=load_synthetic)
    assert out["documents_total"] == 3
    assert out["documents_success"] == 2
    assert out["documents_failed"] == 1
    assert out["failures_by_category"] == {"tokenizer_value_error": 1}
    assert out["training_ready"] is False
    encoded = json.dumps(out)
    for secret in ("SENSITIVE PRIVATE", "phase_1:a", "phase_2:b", "FAIL", "OFFSET"):
        assert secret not in encoded


def test_source_checksum_tampering_rejected(tmp_path):
    root = make_snapshot(tmp_path)
    docs = [json.loads(line) for line in
            (root / "documents.jsonl").read_text().splitlines()]
    docs[0]["text"] = "tampered"
    write_jsonl(root / "documents.jsonl", docs)
    with pytest.raises(ValueError, match="SHA-256"):
        diagnose_document_tokenization(root, tokenizer_loader=load_synthetic)


def test_training_ready_manifest_rejected(tmp_path):
    root = make_snapshot(tmp_path)
    manifest_path = root / "dataset_manifest.json"
    data = json.loads(manifest_path.read_text())
    data["training_ready"] = True
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="non-training"):
        diagnose_document_tokenization(root, tokenizer_loader=load_synthetic)


def test_duplicate_source_documents_rejected(tmp_path):
    root = make_snapshot(tmp_path)
    rows = [json.loads(line) for line in
            (root / "documents.jsonl").read_text().splitlines()]
    rows.append(dict(rows[0]))
    write_jsonl(root / "documents.jsonl", rows)
    manifest_path = root / "dataset_manifest.json"
    data = json.loads(manifest_path.read_text())
    data["document_count"] = len(rows)
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="duplicate"):
        diagnose_document_tokenization(root, tokenizer_loader=load_synthetic)


def test_adapter_error_classification_safe():
    from legal_nlp.modeling.robertalexpt_failure_diagnostic import _error_category
    assert _error_category(TokenizerAdapterError(
        "Offsets have invalid bounds or nonmonotonic starts"
    )) == "invalid_or_nonmonotonic_offsets"
