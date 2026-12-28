"""Synthetic-only NER03 planning tests; no checkpoint downloads or real text."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from legal_nlp.modeling.ner03_contracts import (
    NER03ContractError, plan_ner03_comparison,
)


def _fixture(tmp_path):
    preflight = {
        "schema_version": "provisional_modeling_preflight.v1",
        "kind": "read_only_positive_inventory_preflight",
        "source_manifest_sha256": "a" * 64,
        "training_ready": False,
        "splits_frozen": False,
        "formal_gold_approval": False,
        "negative_O_labels_constructed": 0,
        "token_training_targets_constructed": 0,
        "approved_process_groups_constructed": 0,
        "label_count": {"NER": 54, "SEG": 11},
        "positive_spans_by_task": {"NER": 3174, "SEG": 1220},
        "spans_affected_by_overlap_by_task": {"NER": 1422, "SEG": 1005},
        "same_task_overlap_pairs": 3519,
        "same_task_overlap_pairs_by_task_relation": [
            {"task": "NER", "relation": "nested", "pairs": 1405},
            {"task": "NER", "relation": "partial_overlap", "pairs": 68},
            {"task": "NER", "relation": "same_interval_different_label", "pairs": 45},
            {"task": "SEG", "relation": "nested", "pairs": 1432},
            {"task": "SEG", "relation": "partial_overlap", "pairs": 567},
            {"task": "SEG", "relation": "same_interval_different_label", "pairs": 2},
        ],
    }
    encoders = ("bertimbau", "robertalexpt", "norberto", "xlm_roberta", "moberto")
    variants = [
        {
            "id": ident,
            "architecture": architecture,
            "mode": mode,
            "task": "NER",
            "encoder_policy": "own_pretrained_checkpoint"
            if ident.startswith("NER03-C") else "top_two_ner_screening",
            "supervision_policy": "evaluation_only_on_certified_coverage"
            if ident == "NER03-C1" else
            "verified_positives_and_certified_negatives_only",
            "overlap_policy": "requires_model_decoder_probe"
            if ident.startswith("NER03-C") else "all_geometries",
            "implementation_status": "design_only",
        }
        for ident, architecture, mode in (
            ("NER03-A", "efficient_global_pointer", "supervised_span_scoring"),
            ("NER03-B", "biaffine_span_classifier", "supervised_span_scoring"),
            ("NER03-C1", "gliner", "zero_shot_few_shot_evaluation"),
            ("NER03-C2", "gliner", "controlled_fine_tuning"),
        )
    ]
    registry = {
        "schema_version": "1.0",
        "status": "design_only",
        "training_ready": False,
        "encoder_benchmark": {"encoders": [
            {"key": key, "checkpoint": f"synthetic/{key}"} for key in encoders
        ]},
        "experiments": [
            {
                "id": "NER03", "family": "span_based_NER",
                "encoder_keys": "top_two_ner_screening",
                "depends_on": ["NER01", "NER02"],
                "variants": variants,
            }
        ],
        "ner03_design_notes": {
            "negative_policy": "unknown_not_negative",
            "training_ready": False,
            "gliner_decoder_overlap_support":
                "unknown_pending_checkpoint_specific_probe",
        },
        "guards": {
            "never_prune_overlaps_silently": True,
            "do_not_select_splits_until_process_grouping": True,
        },
    }
    p = tmp_path / "preflight.json"
    r = tmp_path / "registry.json"
    p.write_text(json.dumps(preflight), encoding="utf-8")
    r.write_text(json.dumps(registry), encoding="utf-8")
    return p, r


def _replace(path, mutate):
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_registers_four_blocked_arms_and_source_geometry(tmp_path):
    preflight, registry = _fixture(tmp_path)
    report = plan_ner03_comparison(preflight, registry)
    assert report["experiment_id"] == "NER03"
    assert [a["id"] for a in report["arms"]] == [
        "NER03-A", "NER03-B", "NER03-C1", "NER03-C2",
    ]
    assert report["source_positive_spans"] == 3174
    assert report["source_spans_in_overlaps"] == 1422
    assert report["overlap_pairs_by_relation"] == {
        "nested": 1405, "partial_overlap": 68,
        "same_interval_different_label": 45,
    }
    assert report["preflight_sha256"] == hashlib.sha256(
        preflight.read_bytes()).hexdigest()
    assert all(a["execution_allowed"] is False for a in report["arms"])
    assert report["gliner_partial_overlap_support_certified"] is False
    assert report["negative_O_labels_constructed"] == 0
    assert report["training_ready"] is False
    assert report["splits_frozen"] is False
    assert report["no_pruning"] is True
    serialized = json.dumps(report)
    for forbidden in ("acordao", "offset_mapping", "input_ids", "train_examples"):
        assert forbidden not in serialized


@pytest.mark.parametrize("field", [
    "training_ready", "formal_gold_approval", "splits_frozen",
])
def test_rejects_premature_gold_training_or_splits(tmp_path, field):
    preflight, registry = _fixture(tmp_path)
    _replace(preflight, lambda v: v.__setitem__(field, True))
    with pytest.raises(NER03ContractError, match="blocked"):
        plan_ner03_comparison(preflight, registry)


def test_rejects_implicit_negatives(tmp_path):
    preflight, registry = _fixture(tmp_path)
    _replace(preflight, lambda v: v.__setitem__("negative_O_labels_constructed", 2))
    with pytest.raises(NER03ContractError, match="negative"):
        plan_ner03_comparison(preflight, registry)


def test_rejects_missing_or_duplicate_architectures(tmp_path):
    preflight, registry = _fixture(tmp_path)
    _replace(registry, lambda v: v["experiments"][0]["variants"].__setitem__(
        1, copy.deepcopy(v["experiments"][0]["variants"][0])
    ))
    with pytest.raises(NER03ContractError, match="duplicate"):
        plan_ner03_comparison(preflight, registry)


def test_rejects_gliner_without_decoder_probe_policy(tmp_path):
    preflight, registry = _fixture(tmp_path)
    _replace(registry, lambda v: v["experiments"][0]["variants"][2].__setitem__(
        "overlap_policy", "all_geometries"
    ))
    with pytest.raises(NER03ContractError, match="Overlap constraints"):
        plan_ner03_comparison(preflight, registry)


def test_rejects_gliner_as_regular_five_encoder_variant(tmp_path):
    preflight, registry = _fixture(tmp_path)
    _replace(registry, lambda v: v["experiments"][0]["variants"][3].__setitem__(
        "encoder_policy", "top_two_ner_screening"
    ))
    with pytest.raises(NER03ContractError, match="GLiNER"):
        plan_ner03_comparison(preflight, registry)


def test_rejects_uncertified_negatives_in_arm(tmp_path):
    preflight, registry = _fixture(tmp_path)
    _replace(registry, lambda v: v["experiments"][0]["variants"][1].__setitem__(
        "supervision_policy", "unlabeled_is_negative"
    ))
    with pytest.raises(NER03ContractError, match="negatives"):
        plan_ner03_comparison(preflight, registry)


def test_rejects_inconsistent_overlap_summary(tmp_path):
    preflight, registry = _fixture(tmp_path)
    _replace(preflight, lambda v: v.__setitem__("same_task_overlap_pairs", 3518))
    with pytest.raises(NER03ContractError, match="reconcile"):
        plan_ner03_comparison(preflight, registry)


def test_rejects_unexpected_label_taxonomy(tmp_path):
    preflight, registry = _fixture(tmp_path)
    _replace(preflight, lambda v: v.__setitem__("label_count", {
        "NER": 53, "SEG": 11,
    }))
    with pytest.raises(NER03ContractError, match="taxonomy"):
        plan_ner03_comparison(preflight, registry)


def test_guard_changes_do_not_unlock_training(tmp_path):
    preflight, registry = _fixture(tmp_path)
    _replace(registry, lambda v: v["guards"].__setitem__(
        "never_prune_overlaps_silently", False
    ))
    with pytest.raises(NER03ContractError, match="guards"):
        plan_ner03_comparison(preflight, registry)
