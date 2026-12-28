"""Offline synthetic baselines: no Transformers, weights or judicial data."""
import hashlib
import json

import pytest

from legal_nlp.modeling.synthetic_baseline import (
    SyntheticCharacterTokenizer, SyntheticExample, _registered_checkpoint,
    label_inventory, prepare_synthetic, synthetic_fixtures, train_synthetic_smoke,
    validate_offline,
)


@pytest.mark.parametrize("experiment,task", [
    ("NER01", "NER"), ("NER02", "NER"), ("SEG01", "SEG"),
])
def test_offline_end_to_end_roundtrip(experiment, task):
    result = validate_offline(experiment, max_length=24, stride=5)
    assert result["mode"] == "offline_geometry_validation"
    assert result["training_ready"] is False
    assert result["actual_training_performed"] is False
    assert result["train_documents"] == 2
    assert result["evaluation_documents"] == 1
    assert result["evaluation_windows"] >= 2
    assert result["oracle_geometry_scores"]["micro"]["f1"] == 1.0
    assert result["oracle_geometry_scores"]["task"] == task
    assert result["caveat"]


def test_only_synthetic_provenance_allowed():
    train, _ = synthetic_fixtures("NER01")
    label_set = label_inventory(train)
    bad = SyntheticExample(
        "real_judicial_document", train[0].text, "NER", train[0].spans
    )
    with pytest.raises(ValueError, match="Non-synthetic"):
        prepare_synthetic(
            SyntheticCharacterTokenizer(), (bad,), label_set,
            max_length=64, stride=8,
        )


def test_supervision_ignores_overlapping_window_duplicates():
    train, _ = synthetic_fixtures("SEG01")
    vocabulary = label_inventory(train)
    rows = prepare_synthetic(
        SyntheticCharacterTokenizer(), train, vocabulary,
        max_length=18, stride=4,
    )
    for sample, doc, windows, labels in rows:
        assert sum(sum(v != -100 for v in row) for row in labels) == len(doc.input_ids)
        assert all(len(w.input_ids) == len(lab) for w, lab in zip(windows, labels))
        assert all(
            lab == -100 for w, row in zip(windows, labels)
            for lab, special in zip(row, w.special_tokens_mask) if special
        )
        assert doc.text_sha256 == hashlib.sha256(sample.text.encode()).hexdigest()


def test_registry_rejects_unapproved_experiment_or_checkpoint(tmp_path):
    registry = {
        "status": "design_only", "training_ready": False,
        "experiments": [
            {"id": "NER01", "family": "token_BILOU",
             "encoder_keys": ["bertimbau"]},
        ],
        "encoder_benchmark": {
            "encoders": [{"key": "bertimbau", "checkpoint": "synthetic/bert"}]
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(registry))
    assert _registered_checkpoint(path, "NER01", "bertimbau") == "synthetic/bert"
    with pytest.raises(ValueError, match="not registered"):
        _registered_checkpoint(path, "SEG01", "bertimbau")
    with pytest.raises(ValueError, match="not registered"):
        _registered_checkpoint(path, "NER01", "robertalexpt")
    registry["training_ready"] = True
    path.write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="design-only"):
        _registered_checkpoint(path, "NER01", "bertimbau")


def test_hf_smoke_requires_optional_torch_without_loading_real_data(tmp_path):
    config = {
        "status": "design_only", "training_ready": False,
        "experiments": [{"id": "NER01", "family": "token_BILOU",
                         "encoder_keys": ["bertimbau"]}],
        "encoder_benchmark": {
            "encoders": [{"key": "bertimbau", "checkpoint": "synthetic/bert"}]
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="epoch"):
        train_synthetic_smoke(
            "NER01", "bertimbau", config=path, epochs=0
        )
    with pytest.raises(ValueError, match="device"):
        train_synthetic_smoke(
            "NER01", "bertimbau", config=path, device="remote"
        )


def test_validators_do_not_read_local_corpus_or_invent_benchmark_f1():
    r = validate_offline("NER01")
    assert r["oracle_geometry_scores"]["micro"]["f1"] == 1
    assert "benchmark" not in json.dumps(r)
    assert "corpus" not in json.dumps(r)


def test_ner02_reuses_identical_ner01_synthetic_examples():
    assert synthetic_fixtures("NER02") == synthetic_fixtures("NER01")
    assert validate_offline("NER02")["actual_training_performed"] is False


@pytest.mark.parametrize("encoder", [
    "robertalexpt", "norberto", "xlm_roberta", "moberto",
])
def test_ner02_registered_encoder_synthetic_only(tmp_path, encoder):
    registry = {
        "status": "design_only", "training_ready": False,
        "experiments": [{"id": "NER02", "family": "token_BILOU",
                         "encoder_keys": ["robertalexpt", "norberto",
                                          "xlm_roberta", "moberto"]}],
        "encoder_benchmark": {"encoders": [
            {"key": key, "checkpoint": "synthetic/" + key}
            for key in ["robertalexpt", "norberto", "xlm_roberta", "moberto"]
        ]},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    assert _registered_checkpoint(path, "NER02", encoder) == "synthetic/" + encoder
    with pytest.raises(ValueError, match="not registered"):
        _registered_checkpoint(path, "NER02", "bertimbau")
