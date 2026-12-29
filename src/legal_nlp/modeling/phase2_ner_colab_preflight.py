"""Read-only, MLflow-tracked tokenizer compatibility audit for all NER encoders.

The audit uses original known spans to measure representability, never fabricates
negative coverage, and performs no model fit. An incompatible encoder is not
silently skipped during later training: its blocked document counts remain
visible against the complete positive inventory.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import TokenizerAdapterError, load_fast_tokenizer
from .phase2_ner_a_full_train import local_mlflow
from .phase2_ner_a_train import _require, label_vocabulary, prepare_silver_doc
from .phase2_ner_ab_protocol import ENCODERS, build_phase2_ab_protocol
from .phase2_ner_b_globalpointer import GEOMETRY_POLICIES, document_geometry, project_positives
from .phase2_ner_experiment_support import experiment_matrix, hardware_inventory
from .provisional_preflight import assess_provisional_corpus
from .token_atomic_bilou import TOKEN_GEOMETRY_POLICIES


def audit_encoder(tokenizer, docs, annotations, overlaps, vocabulary, *,
                  max_length=512, stride=128, max_width=512, span_geometry_policy="atomic_v1",
                  token_geometry_policy="atomic_v1"):
    """Assess each architecture independently; keep complete denominators."""
    _require(span_geometry_policy in GEOMETRY_POLICIES, "Unknown span geometry policy")
    _require(token_geometry_policy in TOKEN_GEOMETRY_POLICIES, "Unknown token geometry policy")
    labels = [tag[2:] for tag in vocabulary if tag.startswith("U-")]
    counts = {"token_bilou": Counter(), "span_globalpointer": Counter()}
    reasons = {key: Counter() for key in counts}
    for doc in docs:
        doc_id = doc["document_id"]
        positives = annotations.get(doc_id, [])
        for key in counts:
            counts[key]["documents_total"] += 1
            counts[key]["known_positive_spans"] += len(positives)
        try:
            _, projection = prepare_silver_doc(
                tokenizer, doc, positives, overlaps.get(doc_id, set()), vocabulary,
                max_length=max_length, stride=stride, pseudo_o_per_window=0,
                token_geometry_policy=token_geometry_policy)
        except TokenizerAdapterError as exc:
            counts["token_bilou"]["documents_blocked"] += 1
            counts["token_bilou"]["known_positive_spans_in_blocked_documents"] += len(positives)
            reasons["token_bilou"][type(exc).__name__] += 1
        else:
            row = counts["token_bilou"]
            row["documents_scanned"] += 1
            row["representable_known_positive_spans"] += projection["positive_projected_spans"]
            row["scanned_positive_spans"] += len(positives)
            reasons["token_bilou"].update({k: v for k, v in projection.items()
                                           if k.startswith("excluded:")})
        try:
            td, windows, ranges = document_geometry(
                tokenizer, doc, max_length=max_length, stride=stride, max_width=max_width,
                geometry_policy=span_geometry_policy)
            _, _, projection = project_positives(
                doc, td.offsets, windows, ranges, positives, labels, max_width,
                geometry_policy=span_geometry_policy)
        except TokenizerAdapterError as exc:
            counts["span_globalpointer"]["documents_blocked"] += 1
            counts["span_globalpointer"]["known_positive_spans_in_blocked_documents"] += len(positives)
            reasons["span_globalpointer"][type(exc).__name__] += 1
        else:
            row = counts["span_globalpointer"]
            row["documents_scanned"] += 1
            row["representable_known_positive_spans"] += projection["representable"]
            row["scanned_positive_spans"] += len(positives)
            reasons["span_globalpointer"].update({k: v for k, v in projection.items()
                                                  if k != "representable"})
    output = {}
    for key, row in counts.items():
        _require(row["documents_scanned"] + row["documents_blocked"] == row["documents_total"]
                 and row["scanned_positive_spans"]
                 + row["known_positive_spans_in_blocked_documents"] == row["known_positive_spans"],
                 "Preflight document/positive accounting mismatch")
        output[key] = {
            **{k: row[k] for k in (
                "documents_total", "documents_scanned", "documents_blocked",
                "known_positive_spans", "scanned_positive_spans",
                "known_positive_spans_in_blocked_documents",
                "representable_known_positive_spans")},
            "geometry_compatible_all_documents": row["documents_total"] > 0
                and row["documents_blocked"] == 0,
            "coverage_on_scanned_documents": row["representable_known_positive_spans"]
                / row["scanned_positive_spans"] if row["scanned_positive_spans"] else None,
            "known_inventory_coverage_lower_bound": row["representable_known_positive_spans"]
                / row["known_positive_spans"] if row["known_positive_spans"] else None,
            "reasons": dict(sorted(reasons[key].items())),
        }
    return output


def run(snapshot: Path, contract_path: Path, *, encoders: list[str],
        allow_download: bool = False, span_geometry_policy: str = "atomic_v1",
        token_geometry_policy: str = "atomic_v1") -> dict:
    _require(span_geometry_policy in GEOMETRY_POLICIES, "Unknown span geometry policy")
    _require(token_geometry_policy in TOKEN_GEOMETRY_POLICIES, "Unknown token geometry policy")
    root = Path("data/processed").resolve()
    snapshot, contract_path = snapshot.resolve(), contract_path.resolve()
    _require(snapshot.is_relative_to(root) and contract_path.is_relative_to(root),
             "Private inputs must stay under data/processed")
    _require(bool(encoders) and len(set(encoders)) == len(encoders)
             and all(e in ENCODERS for e in encoders), "Invalid encoder selection")
    preflight = assess_provisional_corpus(snapshot)
    docs = read_jsonl(snapshot / "documents.jsonl")
    anns = read_jsonl(snapshot / "annotations.jsonl")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    _require(contract == build_phase2_ab_protocol(preflight, docs, anns, seed=42, folds=5),
             "Silver contract stale or altered")
    selected = [d for d in docs if d["phase"] == "phase_2"]
    ids = {d["document_id"] for d in selected}
    annotations, overlaps = defaultdict(list), defaultdict(set)
    for a in anns:
        if a["phase"] == "phase_2" and a["task"] == "NER":
            annotations[a["document_id"]].append(a)
    for pair in preflight["overlap_rows"]:
        if pair["task"] == "NER" and pair["document_id"] in ids:
            overlaps[pair["document_id"]].update((pair["left_region_id"], pair["right_region_id"]))
    _require(len(ids) == 35 and sum(map(len, annotations.values())) == 1138,
             "Unexpected Phase-2 inventory")
    vocabulary = label_vocabulary(json.loads((snapshot / "effective_labels.json").read_text(
        encoding="utf-8"))["labels"])
    hardware = hardware_inventory()
    reports = []
    for key in encoders:
        started = perf_counter()
        params = {"encoder": key, "checkpoint": ENCODERS[key],
                  "phase": "phase_2", "max_length": 512, "stride": 128, "max_span_width": 512,
                  "preferred_runtime": hardware["preferred_runtime"],
                  "span_geometry_policy": span_geometry_policy,
                  "token_geometry_policy": token_geometry_policy,
                  "source_manifest_sha256": preflight["report"]["source_manifest_sha256"]}
        # Mandatory tracking for the new protocol; training is not started here.
        with local_mlflow(True, root, params,
                          experiment_name="phase2_ner_colab_geometry_preflight") as tracker:
            try:
                tokenizer = load_fast_tokenizer(ENCODERS[key], allow_download=allow_download)
            except (OSError, ImportError, RuntimeError, TokenizerAdapterError, ValueError) as exc:
                result = {"encoder": key, "tokenizer_loaded": False,
                          "failure_type": type(exc).__name__, "architectures": {},
                          "mlflow_local_run_id": tracker["run_id"]}
            else:
                result = {"encoder": key, "tokenizer_loaded": True,
                          "architectures": audit_encoder(tokenizer, selected, annotations,
                                                           overlaps, vocabulary,
                                                           span_geometry_policy=span_geometry_policy,
                                                           token_geometry_policy=token_geometry_policy),
                          "mlflow_local_run_id": tracker["run_id"]}
            result["elapsed_seconds"] = perf_counter() - started
            metrics = {"tokenizer_loaded": int(result["tokenizer_loaded"]),
                       "elapsed_seconds": result["elapsed_seconds"]}
            for architecture, row in result["architectures"].items():
                metrics.update({f"{architecture}_{k}": float(v) for k, v in row.items()
                                if type(v) in (int, float, bool)})
            tracker["log_metrics"](metrics, step=0)
        reports.append(result)
    return {"schema_version": "phase2_ner_colab_geometry_preflight.v3",
            "span_geometry_policy": span_geometry_policy,
            "token_geometry_policy": token_geometry_policy,
            "source_manifest_sha256": preflight["report"]["source_manifest_sha256"],
            "phase": "phase_2", "documents": 35, "known_positive_spans": 1138,
            "hardware": hardware, "encoders": reports, "planned_matrix": experiment_matrix(),
            "model_training_performed": False, "training_ready": False,
            "gold_approved": False, "precision": None, "f1": None,
            "negative_coverage_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoders", nargs="+", choices=tuple(ENCODERS), default=list(ENCODERS))
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--span-geometry-policy", choices=GEOMETRY_POLICIES, default="atomic_v1")
    parser.add_argument("--token-geometry-policy", choices=TOKEN_GEOMETRY_POLICIES,
                        default="atomic_v1")
    args = parser.parse_args()
    target = args.output.resolve()
    root = Path("data/processed").resolve()
    _require(target.is_relative_to(root) and not target.is_relative_to(args.snapshot.resolve())
             and target.suffix.lower() == ".json" and target.parent.is_dir()
             and not target.exists(), "Output must be a new JSON outside the private snapshot")
    result = run(args.snapshot, args.contract, encoders=args.encoders,
                 allow_download=args.allow_download, span_geometry_policy=args.span_geometry_policy,
                 token_geometry_policy=args.token_geometry_policy)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    summary = {k: result[k] for k in ("hardware", "encoders", "span_geometry_policy",
                                                   "token_geometry_policy", "training_ready")}
    print(json.dumps({**summary, "output": str(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
