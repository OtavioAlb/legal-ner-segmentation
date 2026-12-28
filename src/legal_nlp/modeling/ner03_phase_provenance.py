"""NER03 provenance audit for positive overlap pairs, read-only.

No correction, deduplication, adjudication, negatives, labels, splits or text
exports. Distinguishes the Phase 1 harmonization from other NER overlaps,
without inferring whether a geometrical overlap is an annotation error.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .provisional_preflight import assess_provisional_corpus

LEGACY_VOTE = frozenset({
    "SEG_DECISAO_VOTO_VENCEDOR", "SEG_DECISAO_VOTO_VENCIDO"
})
RELATIONS = ("nested", "partial_overlap", "same_interval_different_label")
PHASES = ("phase_1", "phase_2")


def _require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def _sources(row: dict[str, Any]) -> list[dict[str, Any]]:
    origin = row.get("provenance")
    _require(isinstance(origin, dict), "Invalid canonical provenance")
    sources = origin.get("sources")
    _require(isinstance(sources, list) and bool(sources)
             and all(isinstance(s, dict) for s in sources),
             "Missing canonical source records")
    return sources


def _attributes(row: dict[str, Any]) -> dict[str, Any]:
    sources = _sources(row)
    converted = [s for s in sources if s.get("source_label") in LEGACY_VOTE]
    # A canonical span can merge legacy and ordinary original sources.
    # Preserve all lineage; flag this provenance condition instead of failing.
    original_ids = set()
    annotator_ids = set()
    selection = Counter()
    for s in sources:
        lineage = s.get("provenance")
        # Phase 1 source lineage is a nonempty list, Phase 2 is structurally
        # different. Never identify a reviewer from a bare integer or name.
        if isinstance(lineage, list):
            for item in lineage:
                _require(isinstance(item, dict), "Malformed source provenance")
                original_id = item.get("annotation_id")
                if original_id is not None:
                    original_ids.add(str(original_id))
                annotator_id = item.get("annotator_id")
                if annotator_id is not None:
                    annotator_ids.add(str(annotator_id))
                state = item.get("selection_status")
                if isinstance(state, str) and state:
                    selection[state] += 1
    return {
        "converted": bool(converted),
        "mixed_source_origins": 0 < len(converted) < len(sources),
        "source_records": len(sources),
        "original_ids": original_ids,
        "annotator_ids": annotator_ids,
        "selection": selection,
    }


def summarize_ner03_phase_provenance(
    annotations: list[dict], overlaps: list[dict], *,
    source_manifest_sha256: str,
) -> dict:
    """Summarize adjudicated positive geometries without classifying errors."""
    _require(isinstance(source_manifest_sha256, str)
             and len(source_manifest_sha256) == 64,
             "Missing source manifest checksum")
    indexed = {}
    span_by_phase = Counter()
    harmonized = Counter()
    mixed_source_spans = Counter()
    for row in annotations:
        if row["task"] != "NER":
            continue
        _require(row.get("phase") in PHASES, "Unexpected phase")
        key = (row["document_id"], row["region_id"])
        _require(key not in indexed, "Duplicate canonical NER identity")
        info = _attributes(row)
        indexed[key] = (row, info)
        span_by_phase[row["phase"]] += 1
        if info["converted"]:
            _require(row["phase"] == "phase_1", "Only Phase 1 can be harmonized")
            harmonized[row["label"]] += 1
        if info["mixed_source_origins"]:
            mixed_source_spans[row["phase"]] += 1

    _require(sum(span_by_phase.values()) == 3174
             and span_by_phase == {"phase_1": 2036, "phase_2": 1138},
             "Unexpected NER inventory by phase")
    relation_by_phase = Counter()
    category_by_phase = Counter()
    category_by_relation = Counter()
    label_pairs = Counter()
    same_label_pairs = Counter()
    per_region_degree = Counter()
    shared_original = Counter()
    annotator_relationship = Counter()
    original_selection = Counter()
    seen_pairs = set()
    for pair in overlaps:
        if pair["task"] != "NER":
            continue
        relation = pair["relation"]
        _require(relation in RELATIONS, "Unexpected NER relation")
        left_key = (pair["document_id"], pair["left_region_id"])
        right_key = (pair["document_id"], pair["right_region_id"])
        _require(left_key != right_key
                 and left_key in indexed and right_key in indexed,
                 "Overlapping pair must contain two known positive spans")
        pair_key = (left_key[0], *sorted((left_key[1], right_key[1])))
        _require(pair_key not in seen_pairs, "Duplicate overlap pair")
        seen_pairs.add(pair_key)
        left, li = indexed[left_key]
        right, ri = indexed[right_key]
        _require(left["phase"] == right["phase"], "Cross-phase overlap identity")
        phase = left["phase"]
        _require(pair_key[0].startswith(phase + ":"), "Phase/ID mismatch")
        expected_rel = ("same_interval_different_label" if
                        left["start"] == right["start"] and left["end"] == right["end"]
                        else "nested" if
                        ((left["start"] <= right["start"]
                          and left["end"] >= right["end"])
                         or (right["start"] <= left["start"]
                             and right["end"] >= left["end"]))
                        else "partial_overlap")
        _require(relation == expected_rel and
                 left["start"] < right["end"] and right["start"] < left["end"],
                 "Reported overlap does not match source geometry")
        converted = ("both_converted" if li["converted"] and ri["converted"]
                     else "one_converted" if li["converted"] or ri["converted"]
                     else "neither_converted")
        relation_by_phase[(phase, relation)] += 1
        category_by_phase[(phase, converted)] += 1
        category_by_relation[(phase, relation, converted)] += 1
        labels = tuple(sorted((left["label"], right["label"])))
        label_pairs[(phase, relation, *labels)] += 1
        if left["label"] == right["label"]:
            same_label_pairs[(phase, relation)] += 1
        per_region_degree[left_key] += 1
        per_region_degree[right_key] += 1
        if phase == "phase_1":
            shared = bool(li["original_ids"] & ri["original_ids"])
            shared_original["same_original_annotation_id" if shared
                            else "different_or_unavailable_original_annotation_ids"] += 1
            if li["annotator_ids"] and ri["annotator_ids"]:
                relationship = ("shared_annotator_id" if
                                li["annotator_ids"] & ri["annotator_ids"]
                                else "different_annotator_ids")
            else:
                relationship = "annotator_id_unavailable"
            annotator_relationship[relationship] += 1
            for evidence in (li["selection"], ri["selection"]):
                original_selection.update(evidence)

    _require(sum(relation_by_phase.values()) == 1518,
             "Unexpected NER overlap total")
    _require(sum(category_by_phase.values()) == 1518, "Lost overlap evidence")
    _require(sum(harmonized.values()) == 178, "Unexpected harmonization total")

    top = [{
        "phase": phase, "relation": relation,
        "labels": [a, b], "pairs": n,
    } for (phase, relation, a, b), n in
        sorted(label_pairs.items(), key=lambda x: (-x[1], x[0]))[:30]]
    most_connected = sorted(per_region_degree.values(), reverse=True)
    return {
        "schema_version": "ner03_phase_provenance.v1",
        "kind": "read_only_positive_overlap_provenance",
        "source_manifest_sha256": source_manifest_sha256,
        "ner_positive_spans": sum(span_by_phase.values()),
        "ner_spans_by_phase": dict(sorted(span_by_phase.items())),
        "legacy_vote_conversions": dict(sorted(harmonized.items())),
        "mixed_legacy_and_ordinary_sources_by_phase": dict(sorted(mixed_source_spans.items())),
        "overlap_pairs": len(seen_pairs),
        "overlap_pairs_by_phase_relation": [
            {"phase": phase, "relation": relation, "pairs": n}
            for (phase, relation), n in sorted(relation_by_phase.items())
        ],
        "overlap_pairs_by_phase_conversion": [
            {"phase": phase, "conversion": category, "pairs": n}
            for (phase, category), n in sorted(category_by_phase.items())
        ],
        "overlap_pairs_by_phase_relation_conversion": [
            {"phase": phase, "relation": rel, "conversion": cat, "pairs": n}
            for (phase, rel, cat), n in sorted(category_by_relation.items())
        ],
        "same_label_overlap_pairs": [
            {"phase": phase, "relation": rel, "pairs": n}
            for (phase, rel), n in sorted(same_label_pairs.items())
        ],
        "phase1_shared_original_annotation_ids": dict(sorted(shared_original.items())),
        "phase1_annotator_id_relationship": dict(sorted(annotator_relationship.items())),
        "phase1_source_selection_status_instances_in_pairs":
            dict(sorted(original_selection.items())),
        "highest_overlaps_involving_single_region": most_connected[0] if most_connected else 0,
        "top_30_label_pairs": top,
        "experimental_views": [
            {
                "id": "NER03-ALL", "included_phases": ["phase_1", "phase_2"],
                "positive_spans": sum(span_by_phase.values()),
                "overlap_pairs": len(seen_pairs),
                "legacy_vote_spans_included": sum(harmonized.values()),
                "sampling_policy": "all_canonical_positives",
                "execution_allowed": False,
            },
            {
                "id": "NER03-F1", "included_phases": ["phase_1"],
                "positive_spans": span_by_phase["phase_1"],
                "overlap_pairs": sum(n for (phase, _), n in
                                      relation_by_phase.items() if phase == "phase_1"),
                "legacy_vote_spans_included": sum(harmonized.values()),
                "sampling_policy": "phase_1_positive_only",
                "execution_allowed": False,
            },
            {
                "id": "NER03-F2", "included_phases": ["phase_2"],
                "positive_spans": span_by_phase["phase_2"],
                "overlap_pairs": sum(n for (phase, _), n in
                                      relation_by_phase.items() if phase == "phase_2"),
                "legacy_vote_spans_included": 0,
                "sampling_policy": "phase_2_positive_only",
                "execution_allowed": False,
            },
            {
                "id": "NER03-NO-LEGACY-VOTE",
                "included_phases": ["phase_1", "phase_2"],
                "positive_spans": sum(span_by_phase.values()) - sum(harmonized.values()),
                "overlap_pairs": sum(n for (phase, category), n in
                                     category_by_phase.items()
                                     if category == "neither_converted"),
                "legacy_vote_spans_included": 0,
                "sampling_policy": "ablation_only_no_relabeling_or_negative_generation",
                "execution_allowed": False,
            },
        ],
        "semantic_equivalence_certified": False,
        "annotation_error_inferred": False,
        "spans_deleted": 0,
        "negative_O_labels_constructed": 0,
        "training_ready": False,
        "formal_gold_approval": False,
        "splits_frozen": False,
        "interpretation": (
            "Provenance and geometry only. A shared source or annotator ID "
            "is not proof of erroneous or equivalent labels. "
            "All positive spans and same-task overlaps remain unchanged."
        ),
    }


def audit_ner03_phase_provenance(snapshot: str | Path) -> dict:
    source = Path(snapshot).resolve()
    data = assess_provisional_corpus(source)
    return summarize_ner03_phase_provenance(
        read_jsonl(source / "annotations.jsonl"), data["overlap_rows"],
        source_manifest_sha256=data["report"]["source_manifest_sha256"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    allowed = Path("data/processed").resolve()
    source = args.snapshot.resolve()
    _require(source.is_relative_to(allowed),
             "Snapshot must be a local corpus under data/processed")
    _require(output.suffix == ".json" and output.is_relative_to(allowed)
             and not output.is_relative_to(source)
             and not source.is_relative_to(output)
             and output.parent.is_dir(), "Output must be a separate local JSON under data/processed")
    result = audit_ner03_phase_provenance(args.snapshot)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    print(json.dumps({
        "ner_positive_spans": result["ner_positive_spans"],
        "legacy_vote_conversions": result["legacy_vote_conversions"],
        "overlap_pairs": result["overlap_pairs"],
        "overlap_pairs_by_phase_relation": result["overlap_pairs_by_phase_relation"],
        "overlap_pairs_by_phase_conversion":
            result["overlap_pairs_by_phase_conversion"],
        "same_label_overlap_pairs": result["same_label_overlap_pairs"],
        "phase1_shared_original_annotation_ids":
            result["phase1_shared_original_annotation_ids"],
        "phase1_annotator_id_relationship":
            result["phase1_annotator_id_relationship"],
        "highest_overlaps_involving_single_region":
            result["highest_overlaps_involving_single_region"],
        "training_ready": False,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
