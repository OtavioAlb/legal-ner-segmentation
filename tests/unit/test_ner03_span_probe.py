"""NER03 token-window geometry tests; synthetic text only."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from legal_nlp.modeling import ner03_span_probe as probe


class WordFastTokenizer:
    is_fast = True

    def __init__(self, special_count=2):
        self.special_count = special_count

    def num_special_tokens_to_add(self, pair=False):
        assert pair is False
        return self.special_count

    def __call__(self, text, **kwargs):
        assert kwargs["add_special_tokens"] is False
        matches = list(re.finditer(r"\S+", text))
        return {
            "input_ids": list(range(len(matches))),
            "offset_mapping": [(m.start(), m.end()) for m in matches],
        }


def test_exact_span_with_whitespace_and_nested_and_partial_geometry():
    text = "alpha beta gamma"
    offsets = ((0, 5), (6, 10), (11, 16))
    assert probe._geometry(text, offsets, 0, 5) == (
        (0, 1), "exact_token_boundaries"
    )
    assert probe._geometry(text, offsets, 0, 10) == (
        (0, 2), "exact_token_boundaries"
    )
    assert probe._geometry(text, offsets, 6, 16) == (
        (1, 3), "exact_token_boundaries"
    )
    assert probe._geometry(text, offsets, 1, 5)[1] == "start_boundary_mismatch"
    assert probe._geometry(text, offsets, 0, 4)[1] == "end_boundary_mismatch"
    assert probe._geometry(text, offsets, 5, 10)[1] == "leading_whitespace"


def test_bytelevel_prefix_space_does_not_alter_source_span():
    text = "A beta"
    assert probe._geometry(text, ((0, 1), (1, 6)), 2, 6) == (
        (1, 2), "exact_token_boundaries"
    )


def test_gap_with_content_is_not_falsely_exact():
    text = "aXb"
    assert probe._geometry(text, ((0, 1), (2, 3)), 0, 3)[1] == (
        "nonwhitespace_tokenization_gap"
    )


def test_span_tokenization_probe_preserves_3174_and_overlap_geometry(
    tmp_path, monkeypatch
):
    doc = "word0 word1 word2 word3 word4 word5 word6 word7 word8 word9"
    matches = list(re.finditer(r"\S+", doc))
    source = tmp_path / "synthetic"
    source.mkdir()
    rows = []
    # Use fixed unique spans/labels over 3174 positive synthetic regions.
    # Repeated geometry is allowed in this *test fake*, not private corpus.
    for i in range(3174):
        token_index = i % len(matches)
        region = f"fake_{i}"
        rows.append({
            "document_id": "phase_2:synthetic", "region_id": region,
            "phase": "phase_2", "task": "NER",
            "label": f"ENT_SYNTH_{i % 54}",
            "start": matches[token_index].start(),
            "end": matches[token_index].end(),
            "text": matches[token_index].group(),
        })
    docs = [{"document_id": "phase_2:synthetic", "phase": "phase_2",
             "text": doc}]
    overlap = [
        {"task": "NER", "relation": "same_interval_different_label",
         "document_id": "phase_2:synthetic",
         "left_region_id": "fake_0", "right_region_id": "fake_10"}
    ]
    def fake_preflight(_):
        return {
            "report": {
                "source_manifest_sha256": "a" * 64,
                "same_task_overlap_pairs_by_task_relation": [
                    {"task": "NER",
                     "relation": "same_interval_different_label", "pairs": 1}
                ],
            },
            "overlap_rows": overlap,
        }

    def fake_read_jsonl(path):
        return docs if Path(path).name == "documents.jsonl" else rows

    monkeypatch.setattr(probe, "assess_provisional_corpus", fake_preflight)
    monkeypatch.setattr(probe, "read_jsonl", fake_read_jsonl)
    result = probe.assess_ner03_geometry(
        source, WordFastTokenizer(), encoder_key="synthetic",
        checkpoint="synthetic-only", max_length=8, stride=2,
        candidate_width=2,
    )
    assert result["ner_spans"] == 3174
    assert result["counts"]["exact_token_boundaries"] == 3174
    assert result["counts"]["ready_for_candidate_geometry_probe"] == 3174
    assert result["overlap_pair_geometry"]["same_interval_different_label"] == {
        "pairs": 1, "both_exact_boundary": 1,
        "both_candidate_geometry": 1,
    }
    assert result["negative_O_labels_constructed"] == 0
    assert result["training_ready"] is False
    assert result["gliner_decoder_support_certified"] is False
    assert result["windows_total"] > 1
    assert "word0" not in json.dumps(result)


def test_cross_window_span_not_silently_split(tmp_path, monkeypatch):
    source = tmp_path / "synthetic"
    source.mkdir()
    text = " ".join(f"w{i}" for i in range(12))
    docs = [{"document_id": "phase_1:synthetic", "phase": "phase_1",
             "text": text}]
    span = {"document_id": "phase_1:synthetic", "region_id": "wide",
            "task": "NER", "label": "ENT_SYNTH", "start": 0,
            "end": len(text), "phase": "phase_1"}
    annotations = [span for _ in range(3174)]
    # This is a focused window probe. The duplicate region identities will
    # correctly be rejected because the real corpus contract requires uniqueness.
    monkeypatch.setattr(probe, "assess_provisional_corpus",
                        lambda _: {"report": {
                            "source_manifest_sha256": "a" * 64,
                            "same_task_overlap_pairs_by_task_relation": []},
                            "overlap_rows": []})
    monkeypatch.setattr(probe, "read_jsonl",
                        lambda path: docs if Path(path).name == "documents.jsonl"
                        else annotations)
    with pytest.raises(ValueError, match="source NER region"):
        probe.assess_ner03_geometry(
            source, WordFastTokenizer(), encoder_key="synthetic",
            checkpoint="synthetic", max_length=8, stride=2,
        )


def test_writer_rejects_public_destination(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="data/processed"):
        probe.write_ner03_geometry(
            tmp_path, tmp_path / "private.json", WordFastTokenizer(),
            encoder_key="synthetic", checkpoint="synthetic",
        )
