"""Synthetic tests for current-only Phase 2 checkbox consistency."""
import json

from legal_nlp.phase2_checkbox_consistency import audit, main


def entry(rid, label=None, choice=None, start=0, end=5):
    if choice is None:
        return {"id": rid, "type": "labels",
                "value": {"labels": [label], "start": start, "end": end}}
    return {"id": rid, "type": "choices",
            "value": {"choices": [choice], "start": start, "end": end}}


def task(project, completed, updated):
    original = [entry(x, "ENT_A") for x in ("a", "b", "c", "d", "missing")]
    evaluated = [
        entry("a", "ENT_A"), entry("a", choice="Incorreto"),
        entry("b", "ENT_A"), entry("b", choice="Limite impreciso"),
        entry("c", "ENT_B"), entry("c", choice="Certo"),
        entry("d", "ENT_B"), entry("d", choice="Incorreto"),
        entry("new", "ENT_A"),
    ]
    return {"id": project, "data": {"idacordao": 321}, "annotations": [{
        "id": project, "project": project, "completed_by": completed,
        "updated_by": updated, "result": evaluated,
        "prediction": {"result": original},
    }]}


def test_three_rules_and_reviewer_separation(tmp_path):
    paths = {}
    for project, completed, updated in ((11, 10, 3), (17, 3, 3)):
        p = tmp_path / f"{project}.json"
        p.write_text(json.dumps([task(project, completed, updated)]), encoding="utf-8")
        paths[project] = p
    summary, findings, exceptions = audit(paths)
    assert summary["inconsistency_total"] == 6
    assert summary["by_type"] == {
        "incorreto_label_igual": 2,
        "limite_impreciso_offsets_iguais": 2,
        "certo_label_diferente": 2,
    }
    assert summary["exceptions_by_status"] == {
        "new_region_no_original_prediction": 2,
        "original_region_missing": 2,
    }
    assert summary["by_reviewer"]["Teresa (substituição por Tiago)"]["total"] == 3
    assert summary["by_reviewer"]["Tiago"]["total"] == 3
    assert not summary["training_ready"]
    out = tmp_path / "audit"
    assert main(["--project-11", str(paths[11]), "--project-17", str(paths[17]),
                 "--output", str(out)]) == 0
    assert (out / "summary.json").is_file()
    assert len((out / "inconsistencies.csv").read_text(encoding="utf-8-sig").splitlines()) == 7


def test_invalid_offsets_do_not_hide_label_rule(tmp_path):
    a = task(11, 7, 7)
    a["annotations"][0]["result"][0]["value"].pop("end")
    paths = {}
    for project, payload in ((11, a), (17, task(17, 3, 3))):
        p = tmp_path / f"{project}.json"
        p.write_text(json.dumps([payload]), encoding="utf-8")
        paths[project] = p
    summary, findings, exceptions = audit(paths)
    assert summary["inconsistency_total"] == 6
    assert any(x["status"] == "evaluated_offsets_invalid" for x in exceptions)
    assert any(x["region_id"] == "a" and x["project"] == 11 for x in findings)
