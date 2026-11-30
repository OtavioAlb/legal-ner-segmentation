"""Fail-closed, read-only NER01/SEG01 baseline execution planning.

Consumes only the aggregate modeling preflight and the design registry.
Never constructs training examples, splits, negative O labels, or a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


class BaselineContractError(ValueError):
    """A design-only experiment contract does not match its diagnostic inputs."""


def _read_json_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise BaselineContractError("Expected JSON object")
    return data


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_baseline_contracts(
    preflight: str | Path, config: str | Path,
) -> dict[str, Any]:
    """Describe two blocked baseline contracts; never unlock with diagnostic data."""
    preflight, config = Path(preflight), Path(config)
    audit, cfg = _read_json_object(preflight), _read_json_object(config)
    if (audit.get("schema_version") != "modeling_dataset_preflight.v1"
            or audit.get("kind") != "read_only_preflight"
            or audit.get("training_ready") is not False
            or audit.get("gold_approval") is not False
            or audit.get("splits_frozen") is not False):
        raise BaselineContractError("Expected explicitly blocked diagnostic preflight")
    if (cfg.get("status") != "design_only"
            or cfg.get("training_ready") is not False):
        raise BaselineContractError("Experiment registry must be design-only")
    if audit.get("experiments_sha256") != _digest(config):
        raise BaselineContractError("Registry checksum differs from preflight")
    blockers = audit.get("blockers")
    if (not isinstance(blockers, list) or not blockers
            or any(not isinstance(b, str) or not b for b in blockers)):
        raise BaselineContractError("Diagnostic preflight must declare blockers")
    if not all(isinstance(audit.get(k), int) and audit[k] >= 0
               for k in ("document_count", "source_annotation_rows",
                         "pending_review_rows")):
        raise BaselineContractError("Invalid preflight counts")
    encoders = cfg.get("encoder_benchmark", {}).get("encoders")
    experiments = cfg.get("experiments")
    if not isinstance(encoders, list) or not isinstance(experiments, list):
        raise BaselineContractError("Registry missing encoders or experiments")
    mapped = {x["key"]: x["checkpoint"] for x in encoders}
    if len(mapped) != 5 or any(not isinstance(v, str) or not v for v in mapped.values()):
        raise BaselineContractError("Invalid encoder registry")
    exp = {x["id"]: x for x in experiments}
    if len(exp) != len(experiments):
        raise BaselineContractError("Duplicate experiment IDs")
    expected = {"NER01": ("NER", ["bertimbau"]), "SEG01": ("SEG",
        ["bertimbau", "robertalexpt", "norberto", "xlm_roberta", "moberto"])}
    contracts = []
    for experiment_id, (task, keys) in expected.items():
        item = exp.get(experiment_id)
        if (not isinstance(item, dict) or item.get("family") != "token_BILOU"
                or item.get("encoder_keys") != keys
                or item.get("depends_on") != []):
            raise BaselineContractError(f"Invalid {experiment_id} design contract")
        contracts.append({
            "experiment_id": experiment_id,
            "task": task,
            "architecture": "encoder_token_classification_BILOU",
            "encoders": [
                {"key": key, "checkpoint": mapped[key]} for key in keys
            ],
            "source_representation": "character_half_open_offsets",
            "model_max_length": cfg["encoder_benchmark"]["token_window"]["max_length"],
            "token_window_stride": cfg["encoder_benchmark"]["token_window"]["stride"],
            "selection_metrics": [
                "document_global_exact_span_precision_recall_f1",
                "per_label_exact_span_f1",
                "unrepresentable_span_support",
            ],
            "execution_allowed": False,
            "reason": "diagnostic_snapshot_is_not_approved_gold",
        })
    window = cfg["encoder_benchmark"]["token_window"]
    if (type(window["max_length"]) is not int
            or type(window["stride"]) is not int
            or not 0 <= window["stride"] < window["max_length"]
            or window["max_length"] < 4
            or window.get("full_document_offsets") is not True):
        raise BaselineContractError("Invalid full-document window contract")
    # Deliberately no token target labels, files, splits or training commands.
    return {
        "schema_version": "baseline_execution_contracts.v1",
        "kind": "read_only_blocked_experiment_plan",
        "training_ready": False,
        "splits_frozen": False,
        "gold_approval": False,
        "preflight_sha256": _digest(preflight),
        "registry_sha256": _digest(config),
        "document_count": audit["document_count"],
        "source_annotation_rows": audit["source_annotation_rows"],
        "pending_review_rows": audit["pending_review_rows"],
        "blocking_conditions": sorted(set(blockers)),
        "contracts": contracts,
        "required_before_training": [
            "fully_adjudicated_versioned_gold_with_document_completeness",
            "grouped_train_dev_test_splits_by_verified_process_id",
            "explicit_negative_label_certification_for_each_task",
            "document_global_roundtrip_and_structural_overlap_policy",
            "approved_model_training_configuration_and_reproducibility_seed",
        ],
        "interpretation": (
            "Design only. Encoder/tokenizer geometry probes do not certify a "
            "complete supervised corpus. No token labels, splits or model training."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--config", default=Path("configs/model_experiments.v1.json"),
                        type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    root = Path("data/processed").resolve()
    if target.suffix != ".json" or not target.is_relative_to(root):
        raise ValueError("Output must be local JSON under ignored data/processed/")
    if not target.parent.is_dir():
        raise FileNotFoundError("Output directory does not exist")
    result = plan_baseline_contracts(args.preflight, args.config)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({
        "training_ready": False,
        "experiments": [c["experiment_id"] for c in result["contracts"]],
        "blocking_conditions": result["blocking_conditions"],
        "output": str(target),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
