"""Deterministic, read-only Phase 2 checkbox/label/offset audit.

Run: python -m legal_nlp.phase2_checkbox_consistency --project-11 FILE --project-17 FILE --output DIR
Output is private and local; no gold/adjudication is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

REVIEWERS = {3: "Tiago", 5: "Guilherme", 7: "Letícia", 8: "Emily", 9: "Giulia",
             10: "Teresa", 12: "Mariana"}
RULES = ("incorreto_label_igual", "limite_impreciso_offsets_iguais", "certo_label_diferente")
FIELDS = ("project", "idacordao", "task_id", "annotation_id", "region_id",
          "reviewer_group", "completed_by", "updated_by", "original_label",
          "evaluated_label", "original_start", "original_end", "evaluated_start",
          "evaluated_end", "checkbox", "inconsistency_type", "status")


def reviewer_group(completed_by: int, updated_by: int) -> str:
    if completed_by == 10 and updated_by == 3:
        return "Teresa (substituição por Tiago)"
    return REVIEWERS.get(completed_by, f"ID {completed_by}")


def _regions(items, types):
    out = defaultdict(lambda: defaultdict(list))
    for item in items:
        if item.get("type") in types and item.get("id") is not None:
            out[str(item["id"])][item["type"]].append(item)
    return out


def _value(parts, kind):
    entries = parts.get(kind, [])
    if len(entries) != 1:
        return None
    value = entries[0].get("value")
    return value if isinstance(value, dict) else None


def _one(value, key):
    values = value.get(key) if value else None
    return values[0] if isinstance(values, list) and len(values) == 1 else None


def _bounds(value):
    if not value:
        return None
    a, b = value.get("start"), value.get("end")
    if type(a) is int and type(b) is int and 0 <= a < b:
        return (a, b)
    return None


def audit(files: dict[int, Path]):
    findings, exceptions, provenance = [], [], {}
    seen, documents = set(), {}
    n_tasks = n_original = 0
    for project, path in sorted(files.items()):
        raw = path.read_bytes()
        tasks = json.loads(raw)
        if not isinstance(tasks, list):
            raise ValueError(f"Not a list of tasks: {path}")
        provenance[str(project)] = {"filename": path.name,
                                    "sha256": hashlib.sha256(raw).hexdigest(),
                                    "tasks": len(tasks)}
        n_tasks += len(tasks)
        documents[project] = set()
        for task in tasks:
            doc = str(task.get("data", {}).get("idacordao", ""))
            documents[project].add(doc)
            active = [a for a in task.get("annotations", [])
                      if not a.get("was_cancelled")]
            if len(active) != 1:
                raise ValueError(f"Project {project}, task {task.get('id')}: expected one active annotation")
            ann = active[0]
            if ann.get("project") != project:
                raise ValueError(f"Project mismatch for task {task.get('id')}")
            prediction = ann.get("prediction")
            if not isinstance(prediction, dict) or not isinstance(prediction.get("result"), list):
                raise ValueError(f"Missing original prediction for task {task.get('id')}")
            original = _regions(prediction["result"], {"labels"})
            evaluated = _regions(ann.get("result", []), {"labels", "choices"})
            completed = int(ann["completed_by"])
            updated = int(ann.get("updated_by") or completed)
            group = reviewer_group(completed, updated)
            for rid, parts in original.items():
                key = (project, doc, rid)
                if key in seen:
                    raise ValueError(f"Duplicated original region key: {key}")
                seen.add(key)
                n_original += 1
                o, ev = _value(parts, "labels"), evaluated.get(rid, {})
                e, choiceval = _value(ev, "labels"), _value(ev, "choices")
                ol, el, choice = _one(o, "labels"), _one(e, "labels"), _one(choiceval, "choices")
                ob, eb = _bounds(o), _bounds(e)
                base = dict(project=project, idacordao=doc, task_id=task.get("id"),
                            annotation_id=ann.get("id"), region_id=rid,
                            reviewer_group=group, completed_by=completed, updated_by=updated,
                            original_label=ol or "", evaluated_label=el or "",
                            original_start=ob[0] if ob else "",
                            original_end=ob[1] if ob else "",
                            evaluated_start=eb[0] if eb else "",
                            evaluated_end=eb[1] if eb else "", checkbox=choice or "")
                def exception(status):
                    exceptions.append({**base, "inconsistency_type": "", "status": status})
                if len(parts["labels"]) != 1 or ol is None or ob is None:
                    exception("original_invalid_or_ambiguous")
                    continue
                if "labels" not in ev:
                    exception("original_region_missing")
                    continue
                if len(ev["labels"]) != 1 or el is None:
                    exception("evaluated_region_invalid_or_ambiguous")
                    continue
                if eb is None:
                    exception("evaluated_offsets_invalid")
                if len(ev.get("choices", [])) > 1:
                    exception("multiple_checkbox_records")
                    continue
                if choice is None:
                    exception("checkbox_not_recorded")
                    continue
                if choice not in {"Certo", "Incorreto", "Limite impreciso"}:
                    exception("unknown_checkbox")
                    continue
                kind = None
                if choice == "Incorreto" and ol == el:
                    kind = RULES[0]
                elif choice == "Limite impreciso" and eb is not None and ob == eb:
                    kind = RULES[1]
                elif choice == "Certo" and ol != el:
                    kind = RULES[2]
                if kind:
                    findings.append({**base, "inconsistency_type": kind, "status": "inconsistent"})
            for rid, part in evaluated.items():
                if "labels" in part and rid not in original:
                    exceptions.append(dict(project=project, idacordao=doc, task_id=task.get("id"),
                                           annotation_id=ann.get("id"), region_id=rid,
                                           reviewer_group=group, completed_by=completed,
                                           updated_by=updated, inconsistency_type="",
                                           status="new_region_no_original_prediction"))
    findings.sort(key=lambda x: (x["reviewer_group"], x["project"], x["idacordao"], x["region_id"]))
    exceptions.sort(key=lambda x: (x["status"], x["project"], x["idacordao"], x["region_id"]))
    by_reviewer, by_project = defaultdict(Counter), defaultdict(Counter)
    for item in findings:
        by_reviewer[item["reviewer_group"]][item["inconsistency_type"]] += 1
        by_project[str(item["project"])][item["inconsistency_type"]] += 1
    def summary_counts(counter):
        return {k: {**{t: v[t] for t in RULES}, "total": sum(v.values())}
                for k, v in sorted(counter.items())}
    summary = dict(schema_version="1.0", snapshot="current_only_not_gold",
                   training_ready=False, files=provenance, tasks=n_tasks,
                   unique_documents=len(set().union(*documents.values())),
                   documents_per_project={str(k): len(v) for k, v in documents.items()},
                   same_documents_both_projects=documents.get(11) == documents.get(17),
                   original_regions_evaluated=n_original,
                   inconsistency_total=len(findings),
                   by_type={t: sum(x["inconsistency_type"] == t for x in findings) for t in RULES},
                   by_reviewer=summary_counts(by_reviewer),
                   by_project=summary_counts(by_project),
                   exception_total=len(exceptions),
                   exceptions_by_status=dict(sorted(Counter(x["status"] for x in exceptions).items())),
                   rules={RULES[0]: "Incorreto AND evaluated label == original label",
                          RULES[1]: "Limite impreciso AND (start,end) unchanged",
                          RULES[2]: "Certo AND evaluated label != original label"})
    return summary, findings, exceptions


def _csv(path: Path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-11", type=Path, required=True)
    parser.add_argument("--project-17", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary, findings, exceptions = audit({11: args.project_11, 17: args.project_17})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8")
    _csv(args.output / "inconsistencies.csv", findings)
    _csv(args.output / "exceptions.csv", exceptions)
    print(json.dumps({"inconsistencies": len(findings), "exceptions": len(exceptions),
                      "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
