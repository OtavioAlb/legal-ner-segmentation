"""Integrate validated Phase 1 spans and current Phase 2 cross-review decisions.

A positive-only diagnostic inventory, not a gold dataset or a training split.
Unreviewed text is unknown (never implicit negative supervision).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from ..io.jsonl import read_jsonl, write_jsonl
from .corpus_adapters import phase1_records
from .effective_taxonomy import effective_labels
from .phase2_cross_review_consolidation import consolidate, write_csv, write_json
from .vote_harmonization import PHASE1_VOTE_MAP


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def task_for(label):
    return "NER" if label.startswith("ENT_") else "SEG"


def build_provisional_corpus(phase1, inputs, projects, taxonomy, output, *, version,
                             expected_phase1=25, expected_phase2=35):
    phase1, inputs, taxonomy, output = map(Path, (phase1, inputs, taxonomy, output))
    projects = {key: Path(path) for key, path in projects.items()}
    if not version or not version.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid corpus version")
    if output.exists():
        raise FileExistsError("Immutable output already exists")
    if output.resolve().is_relative_to(inputs.resolve()):
        raise ValueError("Output must be outside inputs")
    config = json.loads(taxonomy.read_text(encoding="utf-8"))
    labels = effective_labels(config["labels"])
    historical = set(config["labels"])
    effective = set(labels)
    phase1_hash = sha(phase1)
    taxonomy_hash = sha(taxonomy)
    p1 = read_jsonl(phase1)
    if len(p1) != expected_phase1:
        raise ValueError("Unexpected Phase 1 document count")

    docmap = {}
    texts, acordaos = set(), set()

    def add_document(phase, local_id, acordao, source_id, content, **extra):
        if not isinstance(content, str) or not content:
            raise ValueError("Empty document text")
        local_id = str(local_id)
        key = f"{phase}:{local_id}"
        digest = text_sha(content)
        acordao = str(acordao).strip() if acordao is not None else ""
        if key in docmap or digest in texts or (acordao and acordao in acordaos):
            raise ValueError("Duplicate document identity/text; manual linkage required")
        texts.add(digest)
        if acordao:
            acordaos.add(acordao)
        docmap[key] = dict(document_id=key, phase=phase, source_document_id=local_id,
                           source_id=str(source_id), idacordao=acordao or None,
                           text=content, text_sha256=digest, **extra)

    for doc in p1:
        if doc.get("text_sha256") != text_sha(doc["text"]):
            raise ValueError("Phase 1 document checksum mismatch")
        process = doc.get("process_id")
        add_document("phase_1", doc["document_id"], doc.get("idacordao"),
                     doc["document_id"], doc["text"],
                     **({"process_id": process} if isinstance(process, str) and process.strip() else {}))

    # Always rerun the existing deterministic consolidator from private inputs;
    # do not trust a loose CSV/JSON of accepted spans as an independent input.
    with tempfile.TemporaryDirectory() as temp:
        phase2_out = Path(temp) / "phase2"
        p2summary = consolidate(inputs, phase2_out, taxonomy, projects)
        if p2summary["documents"] != expected_phase2:
            raise ValueError("Unexpected Phase 2 document count")
        raw = projects[11].read_bytes()
        if hashlib.sha256(raw).hexdigest() != p2summary["source_snapshot_sha256"]["11"]:
            raise ValueError("Phase 2 source changed during integration")
        for doc in json.loads(raw):
            local_id = str(doc["data"]["idacordao"])
            add_document("phase_2", local_id, local_id, local_id, doc["data"]["acordao"])
        if sum(d["phase"] == "phase_2" for d in docmap.values()) != expected_phase2:
            raise ValueError("Phase 2 document set mismatch")
        if sha(phase1) != phase1_hash or sha(taxonomy) != taxonomy_hash:
            raise ValueError("Input changed during integration")

        groups = defaultdict(list)
        seen_source = set()
        mapped = Counter()

        def add_span(document_id, source_id, label, start, end, excerpt, provenance, source_status):
            doc = docmap[document_id]
            phase = doc["phase"]
            if label not in historical:
                raise ValueError("Unknown historical label")
            target = PHASE1_VOTE_MAP.get(label, label) if phase == "phase_1" else label
            if target not in effective:
                raise ValueError("Unexpected legacy label in Phase 2")
            if (type(start) is not int or type(end) is not int
                    or not 0 <= start < end <= len(doc["text"])
                    or excerpt != doc["text"][start:end] or not excerpt.strip()):
                raise ValueError("Invalid span text/geometry")
            if not provenance or not isinstance(source_id, str) or not source_id:
                raise ValueError("Missing span lineage")
            source_key = (document_id, source_id)
            if source_key in seen_source:
                raise ValueError("Duplicate source identity")
            seen_source.add(source_key)
            if target != label:
                mapped[label] += 1
            groups[document_id, target, start, end].append({
                "source_region_id": source_id, "source_label": label,
                "source_task": task_for(label), "source_status": source_status,
                "provenance": provenance,
            })

        for row in phase1_records(p1):
            add_span("phase_1:" + row["document_id"], row["region_id"], row["label"],
                     row["start"], row["end"], row["text"], row["provenance"], row["source_status"])
        p2 = json.loads((phase2_out / "consolidado_fase2.json").read_text(encoding="utf-8"))
        if len(p2) != p2summary["total_unique"]:
            raise ValueError("Phase 2 output count mismatch")
        for row in p2:
            add_span("phase_2:" + row["idacordao"], row["span_id"], row["label"],
                     row["start"], row["end"], row["texto"], row["proveniencia"], row["origem"])

        rows = []
        for (docid, label, start, end), origins in sorted(groups.items()):
            doc = docmap[docid]
            identity = json.dumps([docid, label, start, end], ensure_ascii=False, separators=(",", ":"))
            rows.append(dict(document_id=docid, phase=doc["phase"], idacordao=doc["idacordao"],
                             region_id="pc_" + hashlib.sha256(identity.encode()).hexdigest()[:24],
                             task=task_for(label), label=label, start=start, end=end,
                             text=doc["text"][start:end], status="consolidated",
                             source_status="provisional_positive_only",
                             provenance={"sources": sorted(origins, key=lambda o: o["source_region_id"])}))
        counts = Counter((r["phase"], r["label"]) for r in rows)
        p2_count = sum(r["phase"] == "phase_2" for r in rows)
        if p2_count != p2summary["total_unique"]:
            raise ValueError("Unexpected extra Phase 2 deduplication")
        freq = []
        for label in sorted(effective):
            a, b = (counts[p, label] for p in ("phase_1", "phase_2"))
            freq.append(dict(task=task_for(label), label=label, phase_1=a, phase_2=b,
                             total=a+b, documents=len({r["document_id"] for r in rows if r["label"] == label})))
        freq.sort(key=lambda r: (r["task"], -r["total"], r["label"]))
        by_phase = Counter((r["phase"], r["task"]) for r in rows)
        manifest = {
            "schema_version": "1.0.0", "kind": "provisional_positive_inventory",
            "corpus_version": version, "training_ready": False, "splits_frozen": False,
            "formal_gold_approval": False, "unlabeled_policy": "unknown_not_negative",
            "document_count": len(docmap), "annotation_count": len(rows),
            "document_count_by_phase": dict(sorted(Counter(d["phase"] for d in docmap.values()).items())),
            "by_phase_task": [{"phase": p, "task": t, "count": c} for (p, t), c in sorted(by_phase.items())],
            "taxonomy_version": config["schema_version"],
            "effective_label_count": dict(Counter(task_for(label) for label in labels)),
            "historical_label_count": len(historical),
            "mapped_phase1_rows": dict(sorted(mapped.items())),
            "exact_duplicates_removed": len(seen_source)-len(rows),
            "phase2_pending_new_cases": p2summary["new_deferred"],
            "phase2_pending_adjudication": p2summary["decisions"].get("pending", 0),
            "phase2_excluded": p2summary["decisions"].get("exclude", 0),
            "phase1_pending_coverage": "not_established_by_document_spans",
            "overlap_policy": "retain_all_nonidentical_geometries_and_labels",
            "input_sha256": {"phase1_document_spans": phase1_hash, "taxonomy": taxonomy_hash,
                             "phase2_sources": p2summary["source_snapshot_sha256"],
                             "phase2_inputs": p2summary["input_sha256"]},
            "blockers": ["incomplete_annotation_coverage", "phase1_adjudication_not_established",
                         "phase2_stage3_deferred", "process_linkage_and_split_validation",
                         "encoder_representability_and_unknown_label_masking"],
        }
        output.mkdir(parents=True, exist_ok=False)
        write_jsonl(output / "documents.jsonl", sorted(docmap.values(), key=lambda d: d["document_id"]))
        write_jsonl(output / "annotations.jsonl", rows)
        write_csv(output / "frequencias_por_label.csv", freq)
        write_json(output / "effective_labels.json", {"schema_version": config["schema_version"],
                   "labels": labels, "legacy_mapping": PHASE1_VOTE_MAP})
        shutil.copytree(phase2_out, output / "phase2_evidence")
        manifest["output_sha256"] = {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()}
        write_json(output / "dataset_manifest.json", manifest)
        return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-document-spans", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--project-11", required=True, type=Path)
    parser.add_argument("--project-17", required=True, type=Path)
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/labels.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--version", required=True)
    args = parser.parse_args(argv)
    result = build_provisional_corpus(args.phase1_document_spans, args.inputs,
            {11: args.project_11, 17: args.project_17}, args.taxonomy,
            args.output, version=args.version)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
