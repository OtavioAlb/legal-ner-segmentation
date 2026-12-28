"""Private-corpus preflight contracts tested using only generated synthetic records."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import pytest

from legal_nlp.modeling.provisional_preflight import (
    ProvisionalPreflightError, assess_provisional_corpus, write_provisional_preflight,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                for row in rows), encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _refresh_manifest(source: Path, *, windows_paths: bool = False) -> None:
    manifest = json.loads((source / "dataset_manifest.json").read_text(encoding="utf-8"))
    manifest["output_sha256"] = {
        p.relative_to(source).as_posix().replace("/", "\\") if windows_paths
        else p.relative_to(source).as_posix(): _sha(p)
        for p in sorted(source.rglob("*"))
        if p.is_file() and p.name != "dataset_manifest.json"
    }
    _dump(source / "dataset_manifest.json", manifest)


def synthetic_snapshot(tmp_path: Path) -> Path:
    """60 artificial documents, 4394 synthetic spans; no judicial text."""
    source = tmp_path / "data" / "processed" / "synthetic_provisional"
    source.mkdir(parents=True)
    (source / "phase2_evidence").mkdir()
    (source / "phase2_evidence" / "synthetic_evidence.json").write_text(
        '{"synthetic":true}\n', encoding="utf-8",
    )
    ner = [f"ENT_SYNTHETIC_{i:02}" for i in range(54)]
    seg = [f"SEG_SYNTHETIC_{i:02}" for i in range(11)]
    labels = ner + seg
    _dump(source / "effective_labels.json", {
        "schema_version": "synthetic", "labels": labels,
        "legacy_mapping": {
            "SEG_DECISAO_VOTO_VENCEDOR": "ENT_DECISAO_VOTO_VENCEDOR",
            "SEG_DECISAO_VOTO_VENCIDO": "ENT_DECISAO_VOTO_VENCIDO",
        },
    })
    docs, anns = [], []
    # Match provisional phase/task counts. Offsets are deliberately separate
    # for NER and SEG to avoid accidental same-task overlap.
    totals = {
        "phase_1": {"NER": 2036, "SEG": 955},
        "phase_2": {"NER": 1138, "SEG": 265},
    }
    per_phase = {"phase_1": 25, "phase_2": 35}
    for phase, count in per_phase.items():
        for i in range(count):
            doc_id = f"{phase}:synthetic_{i:02}"
            content = f"only generated synthetic content {phase} {i:02} " + "x" * 1000
            doc = {
                "document_id": doc_id, "phase": phase,
                "idacordao": f"synthetic_{phase}_{i}",
                "text": content,
                "text_sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
            if phase == "phase_1" and i in (0, 1):
                doc["process_id"] = "0000001-22.2026.8.26.0100"
            docs.append(doc)
            for task, available_labels, base in [
                ("NER", ner, 100), ("SEG", seg, 600),
            ]:
                total = totals[phase][task]
                n = total // count + (i < total % count)
                for j in range(n):
                    start = base + j * 2
                    label = available_labels[(j + i) % len(available_labels)]
                    region = f"pc_{phase}_{i}_{task}_{j}"
                    anns.append({
                        "document_id": doc_id, "phase": phase,
                        "idacordao": doc["idacordao"],
                        "region_id": region, "task": task, "label": label,
                        "start": start, "end": start + 1,
                        "text": content[start:start + 1],
                        "status": "consolidated",
                        "source_status": "provisional_positive_only",
                        "provenance": {"sources": [{"source_region_id": region}]},
                    })
    assert len(anns) == 4394
    _jsonl(source / "documents.jsonl", docs)
    _jsonl(source / "annotations.jsonl", anns)
    with (source / "frequencias_por_label.csv").open(
        "w", newline="", encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "total"])
        writer.writeheader()
        for label in labels:
            writer.writerow({"label": label,
                             "total": sum(a["label"] == label for a in anns)})
    _dump(source / "dataset_manifest.json", {
        "schema_version": "1.0.0",
        "kind": "provisional_positive_inventory",
        "corpus_version": "synthetic_fixture",
        "training_ready": False, "splits_frozen": False,
        "formal_gold_approval": False,
        "unlabeled_policy": "unknown_not_negative",
        "document_count": 60, "annotation_count": 4394,
        "document_count_by_phase": {"phase_1": 25, "phase_2": 35},
        "effective_label_count": {"NER": 54, "SEG": 11},
        "by_phase_task": [
            {"phase": p, "task": t, "count": n}
            for p, by_task in totals.items() for t, n in by_task.items()
        ],
    })
    _refresh_manifest(source)
    return source


def test_provisional_preflight_blocks_training_and_preserves_positive_inventory(tmp_path):
    source = synthetic_snapshot(tmp_path)
    payload = assess_provisional_corpus(source)
    result = payload["report"]
    assert result["document_count"] == 60
    assert result["annotation_count"] == 4394
    assert result["positive_spans_by_task"] == {"NER": 3174, "SEG": 1220}
    assert result["label_count"] == {"NER": 54, "SEG": 11}
    assert result["document_task_rows"] == 120
    assert result["same_task_overlap_pairs"] == 0
    assert result["negative_O_labels_constructed"] == 0
    assert result["token_training_targets_constructed"] == 0
    assert result["training_ready"] is False
    assert result["splits_frozen"] is False
    assert all(not row["training_eligible"] and not row["negative_O_certified"]
               for row in payload["eligibility_rows"])
    assert result["process_candidate_duplicate_groups"] == 1
    assert result["process_candidate_documents_in_duplicate_groups"] == 2
    assert result["process_linkage_status"] == {
        "candidate_unverified": 2, "missing": 58,
    }


def test_preflight_writes_derived_files_and_checksums_without_text(tmp_path, monkeypatch):
    source = synthetic_snapshot(tmp_path)
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "data" / "processed" / "provisional_preflight"
    report = write_provisional_preflight(source, output)
    assert report["training_ready"] is False
    assert (output / "modeling_preflight_manifest.json").is_file()
    payload = json.loads((output / "modeling_preflight_manifest.json")
                         .read_text(encoding="utf-8"))
    for name, digest in payload["outputs_sha256"].items():
        assert _sha(output / name) == digest
    assert not (output / "annotations.jsonl").exists()
    assert "only generated synthetic content" not in "".join(
        p.read_text(encoding="utf-8") for p in output.iterdir() if p.is_file()
    )
    with pytest.raises(ProvisionalPreflightError, match="Output"):
        write_provisional_preflight(source, output)


def test_windows_manifest_relpaths_are_supported(tmp_path):
    source = synthetic_snapshot(tmp_path)
    _refresh_manifest(source, windows_paths=True)
    assert assess_provisional_corpus(source)["report"]["annotation_count"] == 4394


def test_rejects_modified_snapshot_without_regenerating_hashes(tmp_path):
    source = synthetic_snapshot(tmp_path)
    path = source / "annotations.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ProvisionalPreflightError, match="checksum mismatch"):
        assess_provisional_corpus(source)


def test_rejects_manifest_gold_promotion(tmp_path):
    source = synthetic_snapshot(tmp_path)
    path = source / "dataset_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["training_ready"] = True
    _dump(path, manifest)
    with pytest.raises(ProvisionalPreflightError, match="blocked status"):
        assess_provisional_corpus(source)


def test_rejects_implicit_negative_policy(tmp_path):
    source = synthetic_snapshot(tmp_path)
    path = source / "dataset_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["unlabeled_policy"] = "absent_is_O"
    _dump(path, manifest)
    with pytest.raises(ProvisionalPreflightError, match="unknown_not_negative"):
        assess_provisional_corpus(source)


def test_detects_same_task_overlaps_without_deleting_spans(tmp_path):
    source = synthetic_snapshot(tmp_path)
    path = source / "annotations.jsonl"
    anns = _read_jsonl(path)
    first, second = anns[0], anns[1]
    assert first["task"] == second["task"] == "NER"
    second["start"] = first["start"]
    second["end"] = first["end"]
    second["text"] = first["text"]
    _jsonl(path, anns)
    _refresh_manifest(source)
    result = assess_provisional_corpus(source)
    assert result["report"]["same_task_overlap_pairs"] == 1
    assert result["report"]["spans_affected_by_overlap"] == 2
    assert result["report"]["same_task_overlap_pairs_by_task_relation"] == [
        {"task": "NER", "relation": "same_interval_different_label", "pairs": 1}
    ]
    assert result["report"]["spans_affected_by_overlap_by_task"] == {
        "NER": 2, "SEG": 0,
    }
    assert result["overlap_rows"][0]["relation"] == "same_interval_different_label"
    assert result["report"]["annotation_count"] == 4394
    doc_id = first["document_id"]
    row = next(r for r in result["eligibility_rows"]
               if r["document_id"] == doc_id and r["task"] == "NER")
    assert row["positive_in_same_task_overlap"] == 2
    assert row["training_eligible"] is False


def test_missing_or_invalid_process_identity_remains_unverified(tmp_path):
    source = synthetic_snapshot(tmp_path)
    path = source / "documents.jsonl"
    docs = _read_jsonl(path)
    docs[0]["process_id"] = "incorrect-id"
    _jsonl(path, docs)
    _refresh_manifest(source)
    result = assess_provisional_corpus(source)["report"]
    assert result["process_linkage_status"]["invalid_format"] == 1
    assert result["approved_process_groups_constructed"] == 0


def test_requires_sufficient_evidence_and_effective_taxonomy(tmp_path):
    source = synthetic_snapshot(tmp_path)
    label_path = source / "effective_labels.json"
    taxonomy = json.loads(label_path.read_text(encoding="utf-8"))
    taxonomy["labels"].remove("SEG_SYNTHETIC_00")
    _dump(label_path, taxonomy)
    _refresh_manifest(source)
    with pytest.raises(ProvisionalPreflightError, match="65 unique"):
        assess_provisional_corpus(source)


def test_no_false_safe_output_outside_processed(tmp_path, monkeypatch):
    source = synthetic_snapshot(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ProvisionalPreflightError, match="separate ignored"):
        write_provisional_preflight(source, tmp_path / "public")


def test_provisional_cnj_header_candidates_are_never_group_approved(tmp_path):
    source = synthetic_snapshot(tmp_path)
    path = source / "documents.jsonl"
    docs = _read_jsonl(path)
    # String belongs to synthetic fixture only; may appear in a case citation.
    case = "1234567-89.2026.8.26.0100"
    docs[2]["text"] = case + " illustrative synthetic title " + docs[2]["text"]
    docs[2]["text_sha256"] = hashlib.sha256(
        docs[2]["text"].encode("utf-8")
    ).hexdigest()
    _jsonl(path, docs)
    # Existing spans are shifted by the injected prefix and must remain exact.
    span_path = source / "annotations.jsonl"
    anns = _read_jsonl(span_path)
    delta = len(case + " illustrative synthetic title ")
    for a in anns:
        if a["document_id"] == docs[2]["document_id"]:
            a["start"] += delta
            a["end"] += delta
    _jsonl(span_path, anns)
    _refresh_manifest(source)
    result = assess_provisional_corpus(source)
    candidate = next(r for r in result["process_rows"]
                     if r["document_id"] == docs[2]["document_id"])
    assert candidate["linkage_status"] == "header_unique_candidate_unverified"
    assert candidate["process_id_candidate"] == case
    assert candidate["group_approved"] == "false"
    assert candidate["document_candidate_count"] == 1
    assert result["report"]["approved_process_groups_constructed"] == 0


def test_multiple_cnj_in_header_does_not_guess_primary_case(tmp_path):
    source = synthetic_snapshot(tmp_path)
    path = source / "documents.jsonl"
    docs = _read_jsonl(path)
    prefix = ("1111111-22.2026.8.26.0100 "
              "2222222-33.2026.8.26.0100 synthetic header ")
    docs[2]["text"] = prefix + docs[2]["text"]
    docs[2]["text_sha256"] = hashlib.sha256(
        docs[2]["text"].encode("utf-8")
    ).hexdigest()
    _jsonl(path, docs)
    span_path = source / "annotations.jsonl"
    anns = _read_jsonl(span_path)
    for a in anns:
        if a["document_id"] == docs[2]["document_id"]:
            a["start"] += len(prefix)
            a["end"] += len(prefix)
    _jsonl(span_path, anns)
    _refresh_manifest(source)
    result = assess_provisional_corpus(source)
    candidate = next(r for r in result["process_rows"]
                     if r["document_id"] == docs[2]["document_id"])
    assert candidate["linkage_status"] == "header_multiple_candidates"
    assert candidate["process_id_candidate"] == ""
    assert candidate["header_candidate_count"] == 2


def test_nested_overlap_classification_is_orientation_independent(tmp_path):
    source = synthetic_snapshot(tmp_path)
    path = source / "annotations.jsonl"
    anns = _read_jsonl(path)
    first, second = anns[0], anns[1]
    # First is shorter; the second is wider. Both in NER task.
    second["start"] = first["start"]
    second["end"] = first["end"] + 2
    text = next(d["text"] for d in _read_jsonl(source / "documents.jsonl")
                if d["document_id"] == first["document_id"])
    second["text"] = text[second["start"]:second["end"]]
    _jsonl(path, anns)
    _refresh_manifest(source)
    result = assess_provisional_corpus(source)
    row = next(r for r in result["overlap_rows"]
               if {r["left_region_id"], r["right_region_id"]}
               == {first["region_id"], second["region_id"]})
    assert row["relation"] == "nested"
    assert result["report"]["same_task_overlap_pairs_by_task_relation"]
