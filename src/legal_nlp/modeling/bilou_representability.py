"""Read-only BILOU representability audit of a local *diagnostic* snapshot.

NEVER creates BILOU training examples, train/dev/test splits, or gold targets.
No document text, region identities, raw offsets or excerpts in report output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import (
    TokenizedDocument, decode_bilou, load_fast_tokenizer, tokenize_document,
)
from .token_alignment import AlignmentError, Span, project_bilou


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object manifest")
    return data


def _checked_inputs(snapshot: Path, harmonized: Path | None) -> tuple[list[dict], list[dict], dict]:
    source_manifest = _manifest(snapshot / "dataset_manifest.json")
    if source_manifest.get("kind") != "diagnostic_snapshot" or source_manifest.get("training_ready") is not False:
        raise ValueError("Only nontraining diagnostic snapshots are permitted")
    if source_manifest.get("splits_frozen") is not False:
        raise ValueError("Audit cannot run on frozen split snapshots")
    docs_path = snapshot / "documents.jsonl"
    annotations_path = snapshot / "annotations.jsonl"
    docs, source_rows = read_jsonl(docs_path), read_jsonl(annotations_path)
    if len(docs) != source_manifest.get("document_count") or len(source_rows) != source_manifest.get("annotation_count"):
        raise ValueError("Snapshot manifest counts do not match")
    ids = set()
    texts = {}
    for doc in docs:
        ident, text = doc["document_id"], doc["text"]
        if not isinstance(ident, str) or ident in ids or not ident or not isinstance(text, str):
            raise ValueError("Invalid or duplicate source document")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != doc["text_sha256"]:
            raise ValueError("Original document SHA-256 mismatch")
        ids.add(ident)
        texts[ident] = text
    for row in source_rows:
        ident = row["document_id"]
        if ident not in texts or row["task"] not in {"NER", "SEG"}:
            raise ValueError("Orphan annotation or unexpected task")
        a, b = row["start"], row["end"]
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(texts[ident]):
            raise ValueError("Invalid source character offsets")
        if row.get("text") != texts[ident][a:b]:
            raise ValueError("Source span-text mismatch")
        if row.get("status") not in {"consolidated", "pending_review", "rejected", "excluded_invalid"}:
            raise ValueError("Unknown audit status")

    if harmonized is None:
        return docs, source_rows, {
            "view": "snapshot_original_labels",
            "input_sha256": {
                name: _sha(snapshot / name)
                for name in ("dataset_manifest.json", "documents.jsonl", "annotations.jsonl")
            },
        }

    view_manifest_path = harmonized / "harmonization_manifest.json"
    view_manifest = _manifest(view_manifest_path)
    if (view_manifest.get("kind") != "derived_diagnostic_label_view"
            or view_manifest.get("training_ready") is not False
            or view_manifest.get("splits_frozen") is not False
            or view_manifest.get("formal_gold_approval") is not False):
        raise ValueError("Only a nontraining harmonization view is permitted")
    for name in ("dataset_manifest.json", "documents.jsonl", "annotations.jsonl"):
        if view_manifest.get("source_sha256", {}).get(name) != _sha(snapshot / name):
            raise ValueError("Harmonized view source checksum mismatch")
    rows_path = harmonized / "annotations_harmonized.jsonl"
    rows = read_jsonl(rows_path)
    if len(rows) != len(source_rows) or len(rows) != view_manifest.get("output_annotations"):
        raise ValueError("Harmonization record count mismatch")

    for original, mapped in zip(source_rows, rows):
        # The view is order preserving, and only phase-1 decision-vote labels
        # and their derived task are allowed to change.
        for key in ("phase", "document_id", "region_id", "start", "end", "text",
                    "status", "source_status", "provenance"):
            if mapped.get(key) != original.get(key):
                raise ValueError("Derived view changed immutable annotation data")
        if mapped.get("source_label") != original["label"] or mapped.get("source_task") != original["task"]:
            raise ValueError("Derived view lost original label provenance")
        label = original["label"]
        vote_map = {
            "SEG_DECISAO_VOTO_VENCEDOR": "ENT_DECISAO_VOTO_VENCEDOR",
            "SEG_DECISAO_VOTO_VENCIDO": "ENT_DECISAO_VOTO_VENCIDO",
        }
        expected_label = vote_map.get(label, label) if original["phase"] == "phase_1" else label
        expected_task = "NER" if expected_label.startswith("ENT_") else "SEG"
        if mapped["label"] != expected_label or mapped["task"] != expected_task:
            raise ValueError("Unexpected harmonization of labels")
    return docs, rows, {
        "view": "phase1_vote_harmonized",
        "input_sha256": {
            **{name: _sha(snapshot / name) for name in
               ("dataset_manifest.json", "documents.jsonl", "annotations.jsonl")},
            "harmonization_manifest.json": _sha(view_manifest_path),
            "annotations_harmonized.jsonl": _sha(rows_path),
        },
    }


def _reason(exc: Exception) -> str:
    """Fixed safe categories: never expose exception strings or private text."""
    if isinstance(exc, AlignmentError):
        msg = str(exc)
        if "Leading-whitespace" in msg:
            return "leading_whitespace"
        if "start boundary" in msg:
            return "start_boundary"
        if "end boundary" in msg:
            return "end_boundary"
        if "crosses span boundary" in msg:
            return "token_crosses_boundary"
        if "Ambiguous overlapping" in msg:
            return "token_offset_overlap"
        if "no tokenizer coverage" in msg:
            return "no_token_coverage"
        return "other_alignment"
    return "tokenizer_error"


def _oracle_internal_overlap_roundtrip(
    document: TokenizedDocument, text: str, span: Span,
) -> bool:
    """Probe exact *boundary geometry* for a single span, never training labels.

    Only invoked after strict projection rejected a non-whitespace *interior*
    token-offset overlap. Oracle BILOU tags are ephemeral. A successful
    round-trip proves neither learnability nor global flat-BILOU validity.
    """
    indices = [
        i for i, (a, b) in enumerate(document.offsets)
        if a < span.end and span.start < b
    ]
    if not indices:
        return False
    label = span.label
    tags = (["U-" + label] if len(indices) == 1 else
            ["B-" + label] + ["I-" + label] * (len(indices) - 2)
            + ["L-" + label])
    subset = TokenizedDocument(
        document_id=document.document_id,
        text_sha256=document.text_sha256,
        input_ids=tuple(document.input_ids[i] for i in indices),
        offsets=tuple(document.offsets[i] for i in indices),
    )
    try:
        return decode_bilou(
            subset, span.task, tags, source_text=text,
        ) == [span]
    except ValueError:
        return False


def _is_conflicting(records: list[dict]) -> tuple[set[int], Counter]:
    """Detect competing intervals within a document/task, including duplicates.

    Multiple records with identical label and geometry may represent separate
    sources; count them as same-signature multiplicity, not conflicting gold.
    Every different overlapping signature is a conflict for flat BILOU.
    """
    indexed = sorted(enumerate(records), key=lambda it: (it[1]["start"], it[1]["end"]))
    affected = set()
    by_sig: dict[tuple, list[int]] = defaultdict(list)
    for i, row in enumerate(records):
        by_sig[(row["label"], row["start"], row["end"])].append(i)
    duplicate_source_rows = sum(len(ix) - 1 for ix in by_sig.values())
    starts = [row["start"] for _, row in indexed]
    for position, (i, row) in enumerate(indexed):
        # Inspect only later spans whose starts precede the current end.
        # Avoid quadratic scans of nonoverlapping document regions.
        cutoff = bisect_left(starts, row["end"], lo=position + 1)
        for j, other in indexed[position + 1:cutoff]:
            if other["end"] <= row["start"]:
                continue
            if (row["label"], row["start"], row["end"]) == (
                other["label"], other["start"], other["end"]
            ):
                continue
            affected.update((i, j))
    return affected, Counter({"duplicate_signature_extra_records": duplicate_source_rows})


def analyze_representability(
    snapshot: Path,
    config: Path,
    *,
    harmonized: Path | None = None,
    allow_download: bool = False,
    tokenizer_loader=load_fast_tokenizer,
) -> dict[str, Any]:
    """Return aggregate audit only. Status is never interpreted as gold."""
    docs, records, origin = _checked_inputs(snapshot, harmonized)
    cfg = _manifest(config)
    if cfg.get("status") != "design_only" or cfg.get("training_ready") is not False:
        raise ValueError("Experiments must be design-only")
    entries = cfg["encoder_benchmark"]["encoders"]
    if len(entries) != 5 or len({e["key"] for e in entries}) != 5:
        raise ValueError("Expected five distinct encoder candidates")
    lookup = {d["document_id"]: d for d in docs}
    records_by_doc_task: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in records:
        task, label, status = row["task"], row["label"], row["status"]
        if task not in {"NER", "SEG"} or not label.startswith("ENT_" if task == "NER" else "SEG_"):
            raise ValueError("Task/label disagreement")
        if status in {"consolidated", "pending_review"}:
            records_by_doc_task[row["document_id"], task].append(row)
    conflict_by_doc_task = {}
    duplicates = Counter()
    for key, rows in records_by_doc_task.items():
        indexes, counts = _is_conflicting(rows)
        conflict_by_doc_task[key] = indexes
        duplicates.update(counts)

    overview = Counter((r["phase"], r["task"], r["status"]) for r in records)
    results = []
    for entry in entries:
        encoder = entry["key"]
        checkpoint = entry["checkpoint"]
        try:
            tokenizer = tokenizer_loader(checkpoint, allow_download=allow_download)
        except Exception:
            results.append({"encoder": encoder, "status": "tokenizer_load_failed"})
            continue
        counts = Counter()
        by_group = Counter()
        by_label = Counter()
        reasons = Counter()
        token_totals = Counter()
        overlap_oracle = Counter()
        overlap_oracle_by_seg_label = Counter()
        for doc in docs:
            ident, text = doc["document_id"], doc["text"]
            try:
                tokenized = tokenize_document(tokenizer, ident, text)
            except Exception:
                counts["documents_tokenization_failed"] += 1
                # No individual span is falsely counted as representable.
                for task in ("NER", "SEG"):
                    for row in records_by_doc_task.get((ident, task), []):
                        reasons["tokenizer_error"] += 1
                        by_group[(doc["phase"], task, row["status"], "tokenizer_error")] += 1
                        by_label[(task, row["label"], row["status"], "tokenizer_error")] += 1
                continue
            counts["documents_tokenized"] += 1
            token_totals["document_tokens"] += len(tokenized.input_ids)
            for task in ("NER", "SEG"):
                task_rows = records_by_doc_task.get((ident, task), [])
                conflicts = conflict_by_doc_task.get((ident, task), set())
                for i, row in enumerate(task_rows):
                    group = (doc["phase"], task, row["status"])
                    span = Span(ident, task, row["label"], row["start"], row["end"])
                    try:
                        project_bilou(text, ident, task, [span], tokenized.offsets)
                        reason = "individually_representable"
                    except AlignmentError as exc:
                        reason = _reason(exc)
                    if reason == "token_offset_overlap":
                        verdict = ("exact_oracle_roundtrip"
                                   if _oracle_internal_overlap_roundtrip(
                                       tokenized, text, span,
                                   ) else "not_exact_oracle_roundtrip")
                        overlap_oracle[(task, verdict)] += 1
                        if task == "SEG":
                            overlap_oracle_by_seg_label[(row["label"], verdict)] += 1
                    reasons[reason] += 1
                    by_group[(*group, reason)] += 1
                    by_label[(task, row["label"], row["status"], reason)] += 1
                    if i in conflicts:
                        counts["rows_with_structural_conflicts"] += 1
                        by_group[(*group, "structural_conflict")] += 1
                    else:
                        by_group[(*group, "no_structural_conflict")] += 1
                    if reason == "individually_representable" and i not in conflicts:
                        counts["no_local_obstruction_rows"] += 1
        results.append({
            "encoder": encoder,
            "status": "analyzed" if not counts["documents_tokenization_failed"] else "partial",
            "document_counts": dict(sorted(counts.items())),
            "token_totals": dict(sorted(token_totals.items())),
            "annotation_alignment": dict(sorted(reasons.items())),
            "by_phase_task_status": [
                {"phase": p, "task": task, "status": status, "category": category, "count": value}
                for (p, task, status, category), value in sorted(by_group.items())
            ],
            "by_label_status": [
                {"task": task, "label": label, "status": status,
                 "category": category, "count": value}
                for (task, label, status, category), value in sorted(by_label.items())
            ],
            "internal_overlap_oracle_probe": {
                "by_task": [
                    {"task": task, "verdict": verdict, "count": value}
                    for (task, verdict), value in sorted(overlap_oracle.items())
                ],
                "by_seg_label": [
                    {"label": label, "verdict": verdict, "count": value}
                    for (label, verdict), value in
                    sorted(overlap_oracle_by_seg_label.items())
                ],
                "interpretation": (
                    "Exact oracle round-trip tests source boundary recovery "
                    "under temporary synthetic tags only. It does not override "
                    "strict alignment, guarantee learnability or mark training "
                    "spans as eligible."
                ),
            },
        })
    return {
        "schema_version": "bilou_representability_diagnostic.v1",
        "kind": "read_only_aggregate_diagnostic",
        "training_ready": False,
        "gold_approval": False,
        "splits_frozen": False,
        "text_or_offsets_exported": False,
        "source": origin,
        "experiment_config_sha256": _sha(config),
        "documents": len(docs),
        "total_source_annotation_rows": len(records),
        "annotation_status_counts": [
            {"phase": phase, "task": task, "status": status, "count": n}
            for (phase, task, status), n in sorted(overview.items())
        ],
        "structural_duplicate_signature_extra_records": duplicates["duplicate_signature_extra_records"],
        "caveat": (
            "Individual BILOU representability does not imply safe flat-document projection: "
            "other spans can be pending, overlapping, nested or share signatures; "
            "even consolidated is not complete adjudicated gold. None of these "
            "counts authorizes training or converting absent spans to O."
        ),
        "encoders": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/model_experiments.v1.json"))
    parser.add_argument("--harmonized", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Diagnostic output already exists")
    # Outputs must remain in the ignored local data/processed tree.
    destination = args.output.resolve()
    base = Path("data/processed").resolve()
    if not destination.is_relative_to(base) or destination.suffix.lower() != ".json":
        raise ValueError("Output must be a JSON file under ignored data/processed")
    if not args.output.parent.is_dir():
        raise FileNotFoundError("Output parent directory must already exist")
    report = analyze_representability(
        args.snapshot, args.config,
        harmonized=args.harmonized, allow_download=args.allow_download,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({
        "output": str(args.output),
        "schema_version": report["schema_version"],
        "documents": report["documents"],
        "training_ready": False,
        "encoders": [
            {"encoder": item["encoder"], "status": item["status"]}
            for item in report["encoders"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
