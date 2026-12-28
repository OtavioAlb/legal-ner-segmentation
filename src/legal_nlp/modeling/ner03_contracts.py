"""NER03 comparison contract: architecture screening, never executable training.

Read the NER03 registry and aggregate provisional corpus report. Validate
overlap preservation and explicit unknown-negative policy. Does not load models,
tokenizers, private texts or construct supervised candidate pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

_VARIANTS = {
    "NER03-A": ("efficient_global_pointer", "supervised_span_scoring"),
    "NER03-B": ("biaffine_span_classifier", "supervised_span_scoring"),
    "NER03-C1": ("gliner", "zero_shot_few_shot_evaluation"),
    "NER03-C2": ("gliner", "controlled_fine_tuning"),
}
_MAIN_ENCODERS = {"bertimbau", "robertalexpt", "norberto", "xlm_roberta", "moberto"}


class NER03ContractError(ValueError):
    """Corpus or experiment registry cannot authorize a NER03 comparison."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NER03ContractError(message)


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), "Expected JSON object")
    return value


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _as_counts(value: Any) -> dict[str, int]:
    _require(isinstance(value, dict), "Missing by-task overlap counts")
    for key in ("NER", "SEG"):
        _require(type(value.get(key)) is int and value[key] >= 0,
                 "Invalid by-task overlap counts")
    return {key: value[key] for key in ("NER", "SEG")}


def plan_ner03_comparison(
    preflight: str | Path, registry: str | Path
) -> dict[str, Any]:
    """Generate an independent **blocked** design artifact, without real data."""
    preflight, registry = Path(preflight), Path(registry)
    audit, design = _object(preflight), _object(registry)
    _require(audit.get("schema_version") == "provisional_modeling_preflight.v1"
             and audit.get("kind") == "read_only_positive_inventory_preflight",
             "Requires provisional modeling preflight report")
    _require(all(audit.get(x) is False for x in
                 ("training_ready", "splits_frozen", "formal_gold_approval")),
             "Provisional preflight must remain explicitly blocked")
    _require(audit.get("negative_O_labels_constructed") == 0
             and audit.get("token_training_targets_constructed") == 0
             and audit.get("approved_process_groups_constructed") == 0,
             "Preflight may not contain derived negative labels or targets")
    _require(audit.get("label_count") == {"NER": 54, "SEG": 11},
             "Unexpected effective label taxonomy")
    counts = audit.get("positive_spans_by_task")
    _require(isinstance(counts, dict)
             and counts.get("NER") == 3174 and counts.get("SEG") == 1220,
             "Unexpected provisional positive inventory")
    overlaps = _as_counts(audit.get("spans_affected_by_overlap_by_task"))
    _require(overlaps["NER"] <= counts["NER"]
             and overlaps["SEG"] <= counts["SEG"],
             "Overlap counts cannot exceed positive inventory")
    relation = audit.get("same_task_overlap_pairs_by_task_relation")
    _require(isinstance(relation, list), "Missing overlap relation diagnostic")
    observed = {}
    for item in relation:
        _require(isinstance(item, dict)
                 and item.get("task") in ("NER", "SEG")
                 and item.get("relation") in (
                     "nested", "partial_overlap", "same_interval_different_label")
                 and type(item.get("pairs")) is int and item["pairs"] >= 0,
                 "Invalid overlap relation entry")
        key = (item["task"], item["relation"])
        _require(key not in observed, "Duplicate overlap relation entry")
        observed[key] = item["pairs"]
    _require(sum(observed.values()) == audit.get("same_task_overlap_pairs"),
             "Overlap pair counts do not reconcile")
    _require(design.get("status") == "design_only"
             and design.get("training_ready") is False,
             "Experiment registry must remain design-only")
    experiment_rows = design.get("experiments")
    _require(isinstance(experiment_rows, list), "Missing experiments")
    ner03 = [x for x in experiment_rows if isinstance(x, dict)
             and x.get("id") == "NER03"]
    _require(len(ner03) == 1 and ner03[0].get("family") == "span_based_NER"
             and ner03[0].get("encoder_keys") == "top_two_ner_screening",
             "NER03 registry contract changed")
    encoder_rows = design.get("encoder_benchmark", {}).get("encoders")
    _require(isinstance(encoder_rows, list)
             and {x["key"] for x in encoder_rows} == _MAIN_ENCODERS
             and len(encoder_rows) == 5,
             "Five established encoders required")
    variants = ner03[0].get("variants")
    _require(isinstance(variants, list)
             and len(variants) == len(_VARIANTS),
             "NER03 must have exactly four comparison arms")
    encountered = set()
    for entry in variants:
        _require(isinstance(entry, dict), "Invalid variant")
        key = entry.get("id")
        _require(key in _VARIANTS and key not in encountered,
                 "Unknown or duplicate NER03 arm")
        encountered.add(key)
        _require((entry.get("architecture"), entry.get("mode")) == _VARIANTS[key],
                 "NER03 arm architecture or mode changed")
        _require(entry.get("task") == "NER"
                 and entry.get("implementation_status") == "design_only",
                 "NER03 must remain design-only")
        _require(entry.get("encoder_policy") == (
            "own_pretrained_checkpoint" if key.startswith("NER03-C")
            else "top_two_ner_screening"),
            "GLiNER must use its own model family")
        _require(entry.get("supervision_policy") == (
            "evaluation_only_on_certified_coverage" if key == "NER03-C1"
            else "verified_positives_and_certified_negatives_only"),
            "Unknown annotations cannot be treated as negatives")
        _require(entry.get("overlap_policy") == (
            "requires_model_decoder_probe" if key.startswith("NER03-C")
            else "all_geometries"),
            "Overlap constraints must be recorded before model training")
    notes = design.get("ner03_design_notes")
    _require(isinstance(notes, dict)
             and notes.get("negative_policy") == "unknown_not_negative"
             and notes.get("training_ready") is False
             and notes.get("gliner_decoder_overlap_support")
             == "unknown_pending_checkpoint_specific_probe",
             "NER03 safeguards must not be bypassed")
    guards = design.get("guards", {})
    _require(isinstance(guards, dict) and
             guards.get("never_prune_overlaps_silently") is True
             and guards.get("do_not_select_splits_until_process_grouping") is True,
             "Missing global training guards")
    return {
        "schema_version": "ner03_comparison_contracts.v1",
        "kind": "blocked_research_design",
        "preflight_sha256": _hash(preflight),
        "experiment_registry_sha256": _hash(registry),
        "source_manifest_sha256": audit.get("source_manifest_sha256"),
        "experiment_id": "NER03",
        "task": "NER",
        "source_positive_spans": counts["NER"],
        "source_spans_in_overlaps": overlaps["NER"],
        "overlap_pairs_by_relation": {
            name: observed.get(("NER", name), 0)
            for name in ("nested", "partial_overlap", "same_interval_different_label")
        },
        "arms": [{
            "id": entry["id"], "architecture": entry["architecture"],
            "mode": entry["mode"],
            "encoder_policy": entry["encoder_policy"],
            "overlap_policy": entry["overlap_policy"],
            "supervision_policy": entry["supervision_policy"],
            "execution_allowed": False,
        } for entry in variants],
        "training_ready": False,
        "splits_frozen": False,
        "formal_gold_approval": False,
        "negative_O_labels_constructed": 0,
        "no_pruning": True,
        "gliner_partial_overlap_support_certified": False,
        "blockers": [
            "process_groups_not_verified",
            "supervision_coverage_not_certified",
            "negative_candidate_sampling_not_approved",
            "checkpoint_specific_tokenization_and_span_width_probes_missing",
            "gliner_overlap_decoder_probe_missing",
            "gold_evaluation_not_certified",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--registry", type=Path,
                        default=Path("configs/model_experiments.v1.json"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    destination = args.output.resolve()
    allowed = Path("data/processed").resolve()
    _require(destination.suffix == ".json"
             and destination.is_relative_to(allowed) and destination != allowed,
             "Output must be a local JSON under ignored data/processed/")
    _require(destination.parent.is_dir(), "Output directory must exist")
    report = plan_ner03_comparison(args.preflight, args.registry)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
