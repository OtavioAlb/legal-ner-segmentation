"""Read-only raw-offset diagnosis and conservative atomic-boundary feasibility.

Every original token stays in the hypothetical encoder input. Overlapping
positive-length offsets are grouped for the geometry probe; zero-length and
whitespace-only tokens do not define candidate endpoints. No source offset
or annotation is edited. This is not a training adapter or a recall estimate.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import load_fast_tokenizer
from .phase2_ner_a_full_train import local_mlflow
from .phase2_ner_a_train import _require
from .phase2_ner_ab_protocol import ENCODERS, build_phase2_ab_protocol
from .provisional_preflight import assess_provisional_corpus
from .span_atomic_geometry import analyze_offsets, probe_positives



def audit_tokenizer(tokenizer, docs, annotations):
    counts, affected, feasibility = Counter(), Counter(), Counter()
    for doc in docs:
        text = doc["text"]
        positives = annotations.get(doc["document_id"], [])
        counts["documents_total"] += 1
        counts["known_positive_spans"] += len(positives)
        try:
            raw = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                            truncation=False, padding=False, return_attention_mask=False)
            stats, atoms = analyze_offsets(text, raw["input_ids"], raw["offset_mapping"])
        except (ValueError, TypeError, KeyError, RuntimeError):
            stats, atoms = Counter({"raw_tokenization_error": 1}), None
        counts.update(stats)
        affected.update({k: 1 for k, v in stats.items() if v})
        if atoms is None:
            counts["documents_blocked"] += 1
            feasibility["document_geometry_blocked"] += len(positives)
            continue
        counts["documents_scanned"] += 1
        feasibility.update(probe_positives(
            text, atoms, positives, raw_token_count=stats["raw_tokens"],
            special_token_count=tokenizer.num_special_tokens_to_add(pair=False)))
    _require(counts["documents_total"] == counts["documents_scanned"] + counts["documents_blocked"]
             and counts["known_positive_spans"] == sum(feasibility.values()),
             "Encoder diagnostic accounting mismatch")
    known = counts["known_positive_spans"]
    for key in ("documents_blocked", "documents_scanned", "zero_length_tokens",
                "whitespace_only_tokens", "leading_whitespace_tokens", "trailing_whitespace_tokens",
                "duplicate_nonempty_offset_tokens", "overlap_connected_tokens",
                "raw_nonmonotonic_start_tokens", "nonempty_nonmonotonic_start_tokens",
                "nonempty_nonmonotonic_end_tokens", "uncovered_nonwhitespace_characters",
                "malformed_offset_pairs", "out_of_bounds_or_reversed_offsets",
                "malformed_encoding", "raw_tokenization_error"):
        counts.setdefault(key, 0)
        if not key.startswith("documents_"):
            affected.setdefault(key, 0)
    for key in ("document_geometry_blocked", "atomic_boundary_mismatch",
                "uncovered_nonwhitespace_gap", "exceeds_candidate_width",
                "crosses_all_windows", "feasible_with_atomic_geometry"):
        feasibility.setdefault(key, 0)
    return {"counts": dict(sorted(counts.items())),
            "documents_with_raw_offset_property": dict(sorted(affected.items())),
            "atomic_geometry_probe": dict(sorted(feasibility.items())),
            "atomic_geometry_feasibility_fraction": (
                feasibility["feasible_with_atomic_geometry"] / known if known else None)}


def run(snapshot: Path, contract_path: Path, *, encoders: list[str],
        allow_download: bool = False):
    root = Path("data/processed").resolve()
    snapshot, contract_path = snapshot.resolve(), contract_path.resolve()
    _require(snapshot.is_relative_to(root) and contract_path.is_relative_to(root),
             "Private inputs must stay under data/processed")
    _require(bool(encoders) and len(set(encoders)) == len(encoders)
             and all(e in ENCODERS for e in encoders), "Invalid encoder selection")
    preflight = assess_provisional_corpus(snapshot)
    docs = read_jsonl(snapshot / "documents.jsonl")
    spans = read_jsonl(snapshot / "annotations.jsonl")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    _require(contract == build_phase2_ab_protocol(preflight, docs, spans, seed=42, folds=5),
             "Silver contract stale or altered")
    selected = [d for d in docs if d["phase"] == "phase_2"]
    annotations = defaultdict(list)
    for a in spans:
        if a["task"] == "NER" and a["phase"] == "phase_2":
            annotations[a["document_id"]].append(a)
    _require(len(selected) == 35 and sum(map(len, annotations.values())) == 1138,
             "Unexpected Phase-2 inventory")
    reports = []
    for key in encoders:
        start = perf_counter()
        params = {"encoder": key, "checkpoint": ENCODERS[key], "max_length": 512, "stride": 128,
                  "max_span_width": 512, "source_manifest_sha256":
                  preflight["report"]["source_manifest_sha256"]}
        with local_mlflow(True, root, params,
                          experiment_name="phase2_ner_raw_offset_diagnostics") as tracker:
            try:
                tokenizer = load_fast_tokenizer(ENCODERS[key], allow_download=allow_download)
            except (OSError, ImportError, RuntimeError, ValueError) as exc:
                result = {"encoder": key, "tokenizer_loaded": False,
                          "failure_type": type(exc).__name__}
            else:
                result = {"encoder": key, "tokenizer_loaded": True,
                          **audit_tokenizer(tokenizer, selected, annotations)}
            result["elapsed_seconds"] = perf_counter() - start
            result["mlflow_local_run_id"] = tracker["run_id"]
            metrics = {"tokenizer_loaded": int(result["tokenizer_loaded"]),
                       "elapsed_seconds": result["elapsed_seconds"]}
            for group in ("counts", "documents_with_raw_offset_property", "atomic_geometry_probe"):
                metrics.update({f"{group}_{k}": v for k, v in result.get(group, {}).items()})
            fraction = result.get("atomic_geometry_feasibility_fraction")
            if fraction is not None:
                metrics["atomic_geometry_feasibility_fraction"] = fraction
            tracker["log_metrics"](metrics, step=0)
        reports.append(result)
    return {"schema_version": "phase2_ner_raw_offset_diagnostics.v1",
            "phase": "phase_2", "documents": 35, "known_positive_spans": 1138,
            "encoders": reports, "diagnostic_only": True, "training_ready": False,
            "model_training_performed": False, "training_adapter_implemented": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoders", nargs="+", choices=tuple(ENCODERS), default=list(ENCODERS))
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    target = args.output.resolve()
    root = Path("data/processed").resolve()
    _require(target.is_relative_to(root) and not target.is_relative_to(args.snapshot.resolve())
             and target.suffix.lower() == ".json" and target.parent.is_dir()
             and not target.exists(), "Output must be a new JSON outside the private snapshot")
    result = run(args.snapshot, args.contract, encoders=args.encoders,
                 allow_download=args.allow_download)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({**result, "output": str(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
