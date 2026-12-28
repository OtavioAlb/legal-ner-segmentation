"""Phase-2-only exploratory NER A/B protocol; no gold or negative certification.

Create deterministic, leakage-risk-tagged group folds and arm contracts from
the immutable, checksum-validated positive-only TJSP inventory. Group IDs
from source process evidence are *candidates*, never verified CNJ linkage.
No corpus is changed; outputs are private local metadata, not benchmarks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .provisional_preflight import _process_evidence, assess_provisional_corpus

SCHEMA = "phase2_ner_ab_silver_protocol.v1"
ENCODERS = {
    "bertimbau": "neuralmind/bert-base-portuguese-cased",
    "robertalexpt": "eduagarcia/RoBERTaLexPT-base",
    "norberto": "Itau-Unibanco/NorBERTo-base",
    "xlm_roberta": "FacebookAI/xlm-roberta-base",
    "moberto": "Tropic-AI/moBERTo",
}


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def _stable_int(seed: int, value: str) -> int:
    return int(hashlib.sha256(f"{seed}|{value}".encode("utf-8")).hexdigest(), 16)


def phase2_group_folds(
    docs: list[dict], spans: list[dict], *, seed: int = 42, folds: int = 5,
) -> dict[str, Any]:
    """Provisional grouping; never assert unidentified documents are unrelated.

    Only candidate process IDs observed from heading/source may link docs.
    Ambiguous or missing identifiers are singleton *uncertainty groups*,
    rather than invented or approved process identities.
    """
    _require(type(seed) is int and type(folds) is int and 2 <= folds <= 10,
             "Invalid fold configuration")
    selected = [d for d in docs if d["phase"] == "phase_2"]
    _require(len(selected) == 35 and
             len({d["document_id"] for d in selected}) == 35,
             "Expected 35 unique Phase-2 documents")
    doc_ids = {d["document_id"] for d in selected}
    positives = [s for s in spans if s["task"] == "NER" and s["phase"] == "phase_2"]
    _require(len(positives) == 1138
             and all(s["document_id"] in doc_ids for s in positives),
             "Expected 1,138 Phase-2 NER positives")
    labels_by_doc: dict[str, Counter] = defaultdict(Counter)
    for span in positives:
        labels_by_doc[span["document_id"]][span["label"]] += 1
    group_docs: dict[str, list[str]] = defaultdict(list)
    evidence: dict[str, str] = {}
    for doc in selected:
        status, candidate, _, _ = _process_evidence(doc)
        # Hash all grouping keys; keep identifiable evidence only inside
        # the local, ignored document assignments.
        if candidate is not None and status in {
            "candidate_unverified", "header_unique_candidate_unverified"
        }:
            group_key = "candidate:" + candidate
            group_status = "shared_candidate_unverified"
        else:
            group_key = "uncertain:" + doc["document_id"]
            group_status = "unknown_singleton_not_verified"
        group_docs[group_key].append(doc["document_id"])
        evidence[doc["document_id"]] = group_status
    _require(sum(map(len, group_docs.values())) == 35,
             "Grouping lost Phase-2 documents")
    # Largest groups first, deterministic seeded tie-breaking. This balances
    # document counts only; small sample precludes per-label stratification.
    ordered = sorted(group_docs, key=lambda g: (
        -len(group_docs[g]), _stable_int(seed, g)
    ))
    fold_docs = [[] for _ in range(folds)]
    fold_groups = [[] for _ in range(folds)]
    for group in ordered:
        target = min(range(folds), key=lambda i: (len(fold_docs[i]), i))
        fold_docs[target].extend(group_docs[group])
        fold_groups[target].append(group)
    assignments = []
    for fold_index, document_ids in enumerate(fold_docs):
        for docid in sorted(document_ids):
            assignments.append({
                "document_id": docid,
                "fold_index": fold_index,
                "linkage_evidence_status": evidence[docid],
                "ner_positive_spans": sum(labels_by_doc[docid].values()),
                "ner_labels_with_support": len(labels_by_doc[docid]),
            })
    _require(len(assignments) == 35 and
             len({x["document_id"] for x in assignments}) == 35,
             "Fold assignment duplicated or lost document")
    group_fold = {}
    for i, groups in enumerate(fold_groups):
        for group in groups:
            _require(group not in group_fold, "Group assigned to two folds")
            group_fold[group] = i
    for group, members in group_docs.items():
        _require(len({next(row["fold_index"] for row in assignments
                            if row["document_id"] == member)
                      for member in members}) == 1,
                 "Observed same-process candidate leaked across folds")

    return {
        "schema_version": SCHEMA,
        "scope": "phase_2_only",
        "seed": seed,
        "fold_count": folds,
        "assignments": sorted(assignments, key=lambda x: x["document_id"]),
        "fold_summaries": [{
            "fold_index": i,
            "documents": len(fold_docs[i]),
            "ner_positive_spans": sum(sum(labels_by_doc[docid].values())
                                      for docid in fold_docs[i]),
            "labels_with_support": len(set(
                label for docid in fold_docs[i] for label in labels_by_doc[docid]
            )),
            "candidate_or_uncertainty_groups": len(fold_groups[i]),
        } for i in range(folds)],
        "group_summary": {
            "candidate_or_uncertainty_groups": len(group_docs),
            "documents_with_candidate_unverified": sum(
                status == "shared_candidate_unverified" for status in evidence.values()
            ),
            "documents_with_unknown_singleton": sum(
                status == "unknown_singleton_not_verified" for status in evidence.values()
            ),
            "candidate_groups_with_multiple_docs": sum(
                len(members) > 1 for key, members in group_docs.items()
                if key.startswith("candidate:")
            ),
        },
        "grouping_verified": False,
        "split_leakage_absence_certified": False,
        "folds_are_provisional": True,
    }


def build_phase2_ab_protocol(
    preflight: dict, docs: list[dict], spans: list[dict],
    *, seed: int = 42, folds: int = 5,
) -> dict[str, Any]:
    _require(preflight["report"]["training_ready"] is False,
             "Expected provisional, positive-only source")
    partition = phase2_group_folds(docs, spans, seed=seed, folds=folds)
    phase2_ids = {doc["document_id"] for doc in docs if doc["phase"] == "phase_2"}
    positive_keys = {
        (row["document_id"], row["region_id"])
        for row in spans if row["task"] == "NER" and row["phase"] == "phase_2"
    }
    _require(len(positive_keys) == 1138, "Repeated Phase-2 NER positive identities")
    overlap = [p for p in preflight["overlap_rows"]
               if p["task"] == "NER" and p["document_id"] in phase2_ids]
    _require(len(overlap) == 31, "Unexpected Phase-2 NER overlap pairs")
    seen_pairs = set()
    involved = set()
    for pair in overlap:
        docid = pair["document_id"]
        left, right = pair["left_region_id"], pair["right_region_id"]
        _require(left != right, "Phase-2 overlap cannot refer to the same span twice")
        _require((docid, left) in positive_keys and (docid, right) in positive_keys,
                 "Phase-2 overlap references missing positive NER region")
        signature = (docid, *sorted((left, right)))
        _require(signature not in seen_pairs, "Repeated Phase-2 NER overlap pair")
        seen_pairs.add(signature)
        involved.add((docid, left))
        involved.add((docid, right))
    _require(len(involved) == 45, "Unexpected count of overlapping Phase-2 NER spans")
    return {
        "schema_version": SCHEMA,
        "kind": "exploratory_silver_phase2_ab_contract_not_gold",
        "source_manifest_sha256": preflight["report"]["source_manifest_sha256"],
        "source_training_ready": False,
        "phase": "phase_2",
        "documents": 35,
        "ner_positive_spans": 1138,
        "ner_labels_effective": 54,
        "ner_overlap_pairs": 31,
        "ner_positive_spans_in_overlap": 45,
        "arms": [
            {
                "id": "A", "experiments": ["NER01", "NER02"],
                "family": "flat_BILOU_token_classification",
                "encoders": list(ENCODERS),
                "source_overlap_policy": "retain_gold_inventory_mask_unrepresentable_for_flat_loss",
                "weak_negative_policy": "never_implicit_O_explicit_exploratory_ablation_only",
            },
            {
                "id": "B", "experiments": ["NER03"],
                "family": "overlap_capable_span_prediction",
                "variants": [
                    "efficient_global_pointer", "biaffine",
                    "gliner_zero_or_few_shot", "gliner_finetuned",
                ],
                "encoder_policy": "same_two_encoders_for_globalpointer_and_biaffine;"
                                  "gliner_own_checkpoint_and_regime",
                "overlap_support_certified": False,
                "weak_negative_policy": "uncertified_absence_not_gold_negative",
            },
        ],
        "partition": partition,
        "evaluation": {
            "shared_documents_and_fold_assignments": True,
            "primary_observable": "recall_against_available_positive_annotations",
            "additional": [
                "per_label_observed_positive_recall",
                "overlap_pair_and_affected_positive_recall",
                "prediction_yield_per_1000_tokens",
                "match_precision_against_incomplete_annotations_diagnostic_only",
                "training_compute_and_inference_latency",
            ],
            "actual_precision_f1_not_certified": True,
            "test_fold_used_for_hpo": False,
            "no_model_or_training_executed": True,
        },
        "no_manual_review_required": True,
        "gold_approval_inferred": False,
        "negative_O_labels_certified": 0,
        "training_ready": False,
        "interpretation": (
            "The same 35 Phase-2 documents and provisional folds are used by both arms. "
            "Known overlapping positives are preserved. Group evidence is unverified; "
            "unlabeled regions remain unknown unless an explicitly declared weak-O "
            "exploratory ablation is performed. No metric is a certified gold benchmark."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = Path("data/processed").resolve()
    source, dest = args.snapshot.resolve(), args.output.resolve()
    _require(source.is_relative_to(root) and dest.is_relative_to(root)
             and dest.suffix == ".json" and dest.parent.is_dir()
             and not dest.exists() and not dest.is_relative_to(source)
             and not source.is_relative_to(dest),
             "New private output must stay under data/processed separately from source")
    verified = assess_provisional_corpus(source)
    result = build_phase2_ab_protocol(
        verified, read_jsonl(source / "documents.jsonl"),
        read_jsonl(source / "annotations.jsonl"),
        seed=args.seed, folds=args.folds,
    )
    with dest.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "kind": result["kind"], "documents": result["documents"],
        "ner_positive_spans": result["ner_positive_spans"],
        "ner_overlap_pairs": result["ner_overlap_pairs"],
        "fold_summaries": result["partition"]["fold_summaries"],
        "group_summary": result["partition"]["group_summary"],
        "output": str(dest), "training_ready": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
