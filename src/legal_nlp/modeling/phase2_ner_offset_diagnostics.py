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
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import load_fast_tokenizer
from .phase2_ner_a_full_train import local_mlflow
from .phase2_ner_a_train import _require
from .phase2_ner_ab_protocol import ENCODERS, build_phase2_ab_protocol
from .provisional_preflight import assess_provisional_corpus
from .token_alignment import plan_windows


@dataclass(frozen=True)
class Atom:
    start: int
    end: int
    first_token: int
    last_token: int  # inclusive, measured on the original raw token sequence


def analyze_offsets(text: str, ids, offsets) -> tuple[Counter, list[Atom] | None]:
    """Inspect raw offset geometry without feeding the full document to a model."""
    stats = Counter({"raw_tokens": len(ids) if isinstance(ids, (list, tuple)) else 0})
    if (not isinstance(ids, (list, tuple)) or not isinstance(offsets, (list, tuple))
            or len(ids) != len(offsets) or any(type(x) is not int for x in ids)):
        stats["malformed_encoding"] += 1
        return stats, None
    groups = []
    seen = set()
    previous_raw_start, previous_start, previous_end = -1, -1, -1
    invalid = False
    for index, pair in enumerate(offsets):
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(x) is not int for x in pair)):
            stats["malformed_offset_pairs"] += 1
            invalid = True
            continue
        start, end = pair
        if not 0 <= start <= end <= len(text):
            stats["out_of_bounds_or_reversed_offsets"] += 1
            invalid = True
            continue
        if start < previous_raw_start:
            stats["raw_nonmonotonic_start_tokens"] += 1
        previous_raw_start = start
        if start == end:
            stats["zero_length_tokens"] += 1
            if start == 0:
                stats["zero_length_at_start"] += 1
            elif start == len(text):
                stats["zero_length_at_end"] += 1
            else:
                stats["zero_length_internal"] += 1
            continue
        stats["nonempty_offset_tokens"] += 1
        if start < previous_start:
            stats["nonempty_nonmonotonic_start_tokens"] += 1
            invalid = True
        if end < previous_end:
            stats["nonempty_nonmonotonic_end_tokens"] += 1
        previous_start, previous_end = start, end
        if (start, end) in seen:
            stats["duplicate_nonempty_offset_tokens"] += 1
        seen.add((start, end))
        segment = text[start:end]
        if not segment.strip():
            stats["whitespace_only_tokens"] += 1
        else:
            stats["leading_whitespace_tokens"] += int(segment[0].isspace())
            stats["trailing_whitespace_tokens"] += int(segment[-1].isspace())
        if groups and start < groups[-1][1]:
            stats["overlap_connected_tokens"] += 1
            group = groups[-1]
            group[1] = max(group[1], end)
            group[3] = index
        else:
            groups.append([start, end, index, index])
    if invalid:
        return stats, None
    atoms = []
    cursor = 0
    missing = 0
    for start, end, first, last in groups:
        missing += sum(not c.isspace() for c in text[cursor:start])
        cursor = end
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start == end:
            stats["whitespace_only_groups"] += 1
            continue
        atoms.append(Atom(start, end, first, last))
        stats["atomic_nonwhitespace_groups"] += 1
    missing += sum(not c.isspace() for c in text[cursor:])
    stats["uncovered_nonwhitespace_characters"] = missing
    return stats, atoms


def probe_positives(text, atoms: list[Atom], positives, *, raw_token_count,
                    special_token_count, max_length=512, stride=128, max_width=512):
    """Check exact canonical character boundaries and complete raw-token windows."""
    starts = {a.start: i for i, a in enumerate(atoms)}
    ends = {a.end: i for i, a in enumerate(atoms)}
    _require(len(starts) == len(atoms) == len(ends), "Duplicate atomic endpoint")
    windows = plan_windows(raw_token_count, max_length=max_length, stride=stride,
                           special_tokens_count=special_token_count)
    counts = Counter()
    for pos in positives:
        start, end = pos["start"], pos["end"]
        _require(type(start) is int and type(end) is int and 0 <= start < end <= len(text),
                 "Invalid source positive bounds")
        if start not in starts or end not in ends:
            counts["atomic_boundary_mismatch"] += 1
            continue
        first, last = starts[start], ends[end]
        if first > last:
            counts["atomic_boundary_mismatch"] += 1
            continue
        if any(text[atoms[i].end:atoms[i + 1].start].strip() for i in range(first, last)):
            counts["uncovered_nonwhitespace_gap"] += 1
            continue
        left, right = atoms[first].first_token, atoms[last].last_token + 1
        if right - left > max_width:
            counts["exceeds_candidate_width"] += 1
        elif not any(w.start <= left and right <= w.end for w in windows):
            counts["crosses_all_windows"] += 1
        else:
            counts["feasible_with_atomic_geometry"] += 1
    _require(sum(counts.values()) == len(positives), "Positive feasibility accounting mismatch")
    return counts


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
