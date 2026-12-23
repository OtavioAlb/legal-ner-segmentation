"""Synthetic deterministic consolidation; no real exports or judicial text."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from legal_nlp.datasets.phase2_cross_review_consolidation import consolidate, write_csv

ACTIVE = "ENT_PARTE_ATIVA"
PASSIVE = "ENT_PARTE_PASSIVA"
SEG = "SEG_EXEMPLO"
DOC = "synthetic-1"


def variant(label, start=0, end=3):
    return dict(label=label, start=start, end=end)


def label_region(rid, geom):
    return {"id": rid, "type": "labels", "value": {
        "labels": [geom["label"]], "start": geom["start"], "end": geom["end"]}}


def checkbox(rid, value):
    return {"id": rid, "type": "choices", "value": {"choices": [value]}}


def fixture(root):
    inputs = root / "inputs"
    decisions = inputs / "decisoes"
    decisions.mkdir(parents=True)
    taxonomy = root / "labels.json"
    taxonomy.write_text(json.dumps({"labels": [ACTIVE, PASSIVE, SEG, "ENT_ZERO"]}))
    origins = {"base": variant(ACTIVE), "compound": variant(PASSIVE, 4, 7),
               "excluded": variant(PASSIVE, 8, 10), "pending": variant(SEG, 0, 10),
               "chosen": variant(SEG, 0, 5)}
    paths, hashes, filenames, reviews = {}, {}, {}, {}
    for project, owner in ((11, 8), (17, 7)):
        rv = dict(origins)
        if project == 17:
            rv["chosen"] = variant(SEG, 0, 6)
        rv["new"] = variant(ACTIVE)
        reviews[project] = rv
        result = [label_region(k, v) for k, v in rv.items()]
        result += [checkbox(k, "Certo") for k in rv]
        task = {"data": {"idacordao": DOC, "acordao": "abc def ij klmn"},
                "annotations": [{"project": project, "completed_by": owner,
                                 "updated_by": owner, "result": result,
                                 "prediction": {"result": [label_region(k, v)
                                                            for k, v in origins.items()]}}]}
        path = root / f"{project}.json"
        path.write_text(json.dumps([task]))
        paths[project] = path
        hashes[str(project)] = hashlib.sha256(path.read_bytes()).hexdigest()
        filenames[str(project)] = path.name
    cases, answers, rows = [], [], []
    for rid, original in origins.items():
        case_id = f"{DOC}::original::{rid}"
        a, b = reviews[11][rid], reviews[17][rid]
        row = dict(idacordao=DOC, grupo="Emily × Letícia", region_id_original=rid,
                   status="concordancia_estrita_provisoria" if rid == "base" else
                   "etapa_2_avaliacao_cruzada", avaliador_A="Emily", avaliador_B="Letícia",
                   checkbox_A="Certo", checkbox_B="Certo")
        for side, v in (("original", original), ("A", a), ("B", b)):
            row.update({f"{k}_{side}": val for k, val in v.items()})
        rows.append(row)
        if rid == "base":
            continue
        case = dict(id=case_id, doc=DOC, kind="original", reviewerA="Emily",
                    reviewerB="Letícia", original=dict(original, id=rid),
                    A=dict(a, id=rid), B=dict(b, id=rid))
        cases.append(case)
        action, final = {"compound": ("custom", variant(PASSIVE + " AND " + ACTIVE)),
                         "excluded": ("exclude", None), "pending": ("pending", None),
                         "chosen": ("B", b)}[rid]
        answers.append(dict(case_id=case_id, idacordao=DOC, kind="original", reviewerA="Emily",
                            reviewerB="Letícia", decision=action, final_annotation=final))
    payload = dict(review_stage="etapa2", texts={DOC: "abc def ij klmn"}, cases=cases,
                   source_sha256=hashes, source_filenames=filenames)
    (inputs / "avaliacao_cruzada_etapa2_GERAL_tiago_t.html").write_text(
        '<script id="payload" type="application/json">' + json.dumps(payload) + "</script>",
        encoding="utf-8")
    d = dict(schema_version="phase2-cross-review-decisions.v1", review_stage="etapa2",
             snapshot_sha256=hashes, source_filenames=filenames, case_count=len(cases),
             decisions=answers)
    decision_path = decisions / "synthetic.json"
    decision_path.write_text(json.dumps(d))
    write_csv(inputs / "regioes_originais_status.csv", rows)
    new = dict(idacordao=DOC, grupo="Emily × Letícia", caso_id=f"{DOC}::new::new",
               status="etapa_3_coincidencia_exata", region_id_A="new", region_id_B="new")
    for side in ("A", "B"):
        new.update({f"{k}_{side}": v for k, v in variant(ACTIVE).items()})
    write_csv(inputs / "regioes_novas_etapa3.csv", [new])
    return inputs, taxonomy, paths, decision_path


class TestCrossReview(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs, self.taxonomy, self.paths, self.decisions = fixture(self.root)

    def run_consolidation(self, name="out"):
        return consolidate(self.inputs, self.root / name, self.taxonomy, self.paths)

    def mutate(self, callback):
        payload = json.loads(self.decisions.read_text())
        callback(payload)
        self.decisions.write_text(json.dumps(payload))

    def test_consolidation_dedup_and_reproducibility(self):
        summary = self.run_consolidation()
        self.assertEqual(summary["total_unique"], 3)
        self.assertEqual(summary["by_task"], {"NER": 2, "SEG": 1})
        self.assertEqual(summary["duplicates_removed"], 1)
        self.assertEqual(summary["new_deferred_exact_match_consolidated"], 1)
        self.assertFalse(summary["training_ready"])
        self.assertEqual(summary["decisions"]["pending"], 1)
        self.assertEqual(summary["decisions"]["exclude"], 1)
        out = self.root / "out"
        rows = json.loads((out / "consolidado_fase2.json").read_text())
        active = next(r for r in rows if r["label"] == ACTIVE)
        self.assertEqual(len(active["proveniencia"]), 2)
        self.assertEqual(active["texto"], "abc")
        self.assertEqual(len(json.loads((out / "pendentes_adjudicacao.json").read_text())), 1)
        with (out / "frequencias_por_label.csv").open(encoding="utf-8-sig") as f:
            frequencies = {r["label"]: int(r["total"]) for r in csv.DictReader(f)}
        self.assertEqual(frequencies["ENT_ZERO"], 0)
        self.assertEqual(sum(frequencies.values()), 3)
        self.assertEqual(summary, self.run_consolidation("again"))
        self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()},
                         {p.name: p.read_bytes() for p in (self.root / "again").iterdir()})
        with self.assertRaises(FileExistsError):
            self.run_consolidation()

    def test_missing_decision_fails(self):
        self.mutate(lambda p: p["decisions"].pop())
        with self.assertRaisesRegex(ValueError, "Cobertura"):
            self.run_consolidation()
        self.assertFalse((self.root / "out").exists())

    def test_duplicate_decision_fails(self):
        self.mutate(lambda p: p["decisions"].append(p["decisions"][0]))
        with self.assertRaisesRegex(ValueError, "duplicada"):
            self.run_consolidation()

    def test_changed_raw_export_fails(self):
        self.paths[11].write_text(self.paths[11].read_text() + " ")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.run_consolidation()

    def test_changed_selected_variant_fails(self):
        self.mutate(lambda p: p["decisions"][-1]["final_annotation"].update(end=7))
        with self.assertRaisesRegex(ValueError, "Variante"):
            self.run_consolidation()

    def test_invalid_custom_offset_fails(self):
        self.mutate(lambda p: p["decisions"][0]["final_annotation"].update(end=999))
        with self.assertRaisesRegex(ValueError, "Offsets"):
            self.run_consolidation()

    def test_new_case_missing_fails(self):
        p = self.inputs / "regioes_novas_etapa3.csv"
        p.write_text(p.read_text(encoding="utf-8-sig").splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "New region coverage"):
            self.run_consolidation()


if __name__ == "__main__":
    unittest.main()
