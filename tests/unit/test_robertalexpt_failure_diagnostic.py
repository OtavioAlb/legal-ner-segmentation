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


def test_raw_offset_topology_classifies_distinct_failure_modes_without_values():
    from legal_nlp.modeling.robertalexpt_failure_diagnostic import (
        _inspect_raw_offset_topology,
    )

    class TopologyTokenizer:
        is_fast = True

        def __call__(self, text, **kwargs):
            # First token is valid; subsequent offsets encode synthetic faults.
            return {
                "input_ids": [1, 2, 3, 4, 5],
                "offset_mapping": [
                    (0, 1), (1, 1), (2, 1), (0, 4), (3, len(text) + 1)
                ],
            }

    issues = _inspect_raw_offset_topology(TopologyTokenizer(), "ABCD")
    assert issues == {
        "zero_length": 1,
        "inverted_interval": 1,
        "nonmonotonic_start": 1,
        "end_beyond_document": 1,
    }
    assert all(type(n) is int for n in issues.values())


def test_four_failed_documents_are_diagnosed_without_text_or_offsets(tmp_path):
    root = make_snapshot(tmp_path)
    source = root / "documents.jsonl"
    samples = [
        ("phase_1:x", "phase_1", "AA"),
        ("phase_1:y", "phase_1", "BBB"),
        ("phase_2:z", "phase_2", "CCCC"),
        ("phase_2:w", "phase_2", "DDDDD"),
    ]
    docs = [{
        "document_id": ident, "phase": phase, "text": text,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    } for ident, phase, text in samples]
    write_jsonl(source, docs)
    manifest_path = root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["document_count"] = len(docs)
    manifest_path.write_text(json.dumps(manifest))

    class NonmonotonicTokenizer:
        is_fast = True

        def __call__(self, text, **kwargs):
            return {
                "input_ids": [1, 2],
                "offset_mapping": [(1, 2), (0, 1)],
            }

    report = diagnose_document_tokenization(
        root, tokenizer_loader=lambda checkpoint, **kwargs:
        NonmonotonicTokenizer(),
    )
    assert report["documents_failed"] == 4
    assert report["failures_by_category"] == {
        "invalid_or_nonmonotonic_offsets": 4
    }
    topology = report["raw_offset_replay"]
    assert topology["documents_affected_by_anomaly"] == {
        "nonmonotonic_start": 4
    }
    assert topology["token_occurrences_by_anomaly"] == {
        "nonmonotonic_start": 4
    }
    assert topology["document_counts_by_outcome"] == {"replayed": 4}
    encoded = json.dumps(report)
    for private in ("phase_1:x", "phase_2:z", "CCC", "DDDD",
                    "offset_mapping", "input_ids"):
        assert private not in encoded
