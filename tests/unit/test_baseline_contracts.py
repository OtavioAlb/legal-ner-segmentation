"""Synthetic-only, no-training tests for baseline contracts."""
import hashlib
import json

import pytest

from legal_nlp.modeling.baseline_contracts import (
    BaselineContractError, plan_baseline_contracts,
)


def fixture_inputs(tmp_path):
    cfg = {
        "status": "design_only",
        "training_ready": False,
        "encoder_benchmark": {
            "encoders": [
                {"key": key, "checkpoint": f"synthetic/{key}"}
                for key in ("bertimbau", "robertalexpt", "norberto",
                            "xlm_roberta", "moberto")
            ],
            "token_window": {
                "max_length": 512, "stride": 128,
                "full_document_offsets": True,
            },
        },
        "experiments": [
            {"id": "NER01", "family": "token_BILOU",
             "encoder_keys": ["bertimbau"], "depends_on": []},
            {"id": "SEG01", "family": "token_BILOU",
             "encoder_keys": ["bertimbau", "robertalexpt", "norberto",
                              "xlm_roberta", "moberto"], "depends_on": []},
        ],
    }
    config = tmp_path / "model_experiments.v1.json"
    config.write_text(json.dumps(cfg))
    audit = {
        "schema_version": "modeling_dataset_preflight.v1",
        "kind": "read_only_preflight",
        "training_ready": False,
        "gold_approval": False,
        "splits_frozen": False,
        "experiments_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "document_count": 60,
        "source_annotation_rows": 5041,
        "pending_review_rows": 771,
        "blockers": ["diagnostic_snapshot_not_gold", "no_approved_grouped_splits"],
    }
    preflight = tmp_path / "preflight.json"
    preflight.write_text(json.dumps(audit))
    return preflight, config


def test_baseline_contracts_are_blocked_and_separate_ner_seg(tmp_path):
    preflight, config = fixture_inputs(tmp_path)
    report = plan_baseline_contracts(preflight, config)
    assert report["training_ready"] is False
    assert report["gold_approval"] is False
    assert report["splits_frozen"] is False
    assert [x["experiment_id"] for x in report["contracts"]] == ["NER01", "SEG01"]
    assert [x["task"] for x in report["contracts"]] == ["NER", "SEG"]
    assert [len(x["encoders"]) for x in report["contracts"]] == [1, 5]
    assert all(x["execution_allowed"] is False for x in report["contracts"])
    assert all(x["model_max_length"] == 512 for x in report["contracts"])
    serialized = json.dumps(report)
    assert "input_ids" not in serialized
    assert "token_labels" not in serialized
    assert "train_examples" not in serialized


def test_registry_checksum_mismatch_rejected(tmp_path):
    preflight, config = fixture_inputs(tmp_path)
    data = json.loads(config.read_text())
    data["encoder_benchmark"]["token_window"]["stride"] = 64
    config.write_text(json.dumps(data))
    with pytest.raises(BaselineContractError, match="checksum"):
        plan_baseline_contracts(preflight, config)


def test_zero_blockers_cannot_be_used_to_unlock_training(tmp_path):
    preflight, config = fixture_inputs(tmp_path)
    data = json.loads(preflight.read_text())
    data["blockers"] = []
    preflight.write_text(json.dumps(data))
    with pytest.raises(BaselineContractError, match="blockers"):
        plan_baseline_contracts(preflight, config)


def test_gold_approval_flag_cannot_be_true(tmp_path):
    preflight, config = fixture_inputs(tmp_path)
    data = json.loads(preflight.read_text())
    data["gold_approval"] = True
    preflight.write_text(json.dumps(data))
    with pytest.raises(BaselineContractError, match="preflight"):
        plan_baseline_contracts(preflight, config)


def test_wrong_seg_encoder_membership_rejected(tmp_path):
    preflight, config = fixture_inputs(tmp_path)
    data = json.loads(config.read_text())
    data["experiments"][1]["encoder_keys"] = ["bertimbau"]
    config.write_text(json.dumps(data))
    audit = json.loads(preflight.read_text())
    audit["experiments_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
    preflight.write_text(json.dumps(audit))
    with pytest.raises(BaselineContractError, match="SEG01"):
        plan_baseline_contracts(preflight, config)


def test_nontraining_design_only_guard(tmp_path):
    preflight, config = fixture_inputs(tmp_path)
    data = json.loads(config.read_text())
    data["training_ready"] = True
    config.write_text(json.dumps(data))
    with pytest.raises(BaselineContractError, match="design-only"):
        plan_baseline_contracts(preflight, config)
