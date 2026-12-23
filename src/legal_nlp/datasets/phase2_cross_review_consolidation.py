"""Consolidação determinística da fase 2, sem adjudicação automática.
Usa o manifesto privado da etapa 2 e valida os exports brutos. Nunca gera gold.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(p, rows, fields=None):
    fields = fields or list(rows[0])
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def write_json(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)+"\n", encoding="utf-8")

def require(cond, msg):
    if not cond:
        raise ValueError(msg)

def key_from(doc, ann):
    require(type(ann["start"]) is int and type(ann["end"]) is int, "Noninteger annotation offsets")
    return (str(doc), ann["label"], ann["start"], ann["end"])

def variant_csv(r, side):
    return {"label": r[f"label_{side}"], "start": int(r[f"start_{side}"]), "end": int(r[f"end_{side}"])}
    
def load_raw_projects(project_files, payload):
    """Check immutable raw exports, document texts, and original/reviewer region identities."""
    reviewer_names = {3: "Tiago", 5: "Guilherme", 7: "Letícia", 8: "Emily",
                      9: "Giulia", 10: "Teresa", 12: "Mariana"}
    originals, evaluated, owners, choices = {}, {}, {}, {}
    for project, path in sorted(project_files.items()):
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == payload["source_sha256"][str(project)],
                f"Raw export hash mismatch: project {project}")
        seen_docs = set()
        for task in json.loads(raw):
            doc = str(task["data"]["idacordao"])
            require(doc not in seen_docs and task["data"]["acordao"] == payload["texts"].get(doc),
                    "Duplicate document or text mismatch")
            seen_docs.add(doc)
            active = [a for a in task["annotations"] if not a.get("was_cancelled")]
            require(len(active) == 1 and active[0]["project"] == project,
                    "Expected one active review per project and document")
            ann = active[0]
            reviewer = ("Tiago (T)" if ann["completed_by"] == 10 and ann.get("updated_by") == 3
                        else reviewer_names[ann["completed_by"]])
            require((doc, reviewer) not in owners, "Ambiguous reviewer identity")
            owners[doc, reviewer] = project
            for kind, items in (("original", ann["prediction"]["result"]),
                                ("review", ann["result"])):
                target = originals if kind == "original" else evaluated
                for item in items:
                    if item["type"] == "choices" and kind == "review":
                        key = (project, doc, str(item["id"]))
                        choice = item["value"]["choices"]
                        require(key not in choices and len(choice) == 1, "Ambiguous raw checkbox")
                        choices[key] = choice[0]
                    if item["type"] != "labels":
                        continue
                    value = item["value"]
                    require(len(value["labels"]) == 1, "Unexpected multi-label source region")
                    k = (project, doc, str(item["id"]))
                    require(k not in target, "Duplicate raw region")
                    target[k] = dict(label=value["labels"][0], start=value["start"], end=value["end"])
        require(seen_docs == set(payload["texts"]), "Raw documents differ from manifest")
    return originals, evaluated, owners, choices


def consolidate(inputs, out, taxonomy, project_files):
    require(set(project_files) == {11, 17}, "Both review projects required")
    require(not out.resolve().is_relative_to(inputs.resolve()), "Output must be outside input directory")
    if out.exists():
        raise FileExistsError("Output snapshot must not already exist")
    html = inputs / "avaliacao_cruzada_etapa2_GERAL_tiago_t.html"
    payload = json.loads(re.search(r'<script[^>]*id="payload"[^>]*>(.*?)</script>',html.read_text(encoding="utf-8"),re.S)[1])
    require(payload["review_stage"] == "etapa2", "Expected stage 2 manifest")
    docs = payload["texts"]
    cases = {r["id"]:r for r in payload["cases"]}
    require(len(cases)==len(payload["cases"]), "IDs de casos duplicados no manifesto")
    require(all(not any(ord(c)>65535 for c in text) for text in docs.values()),"Offsets UTF-16 precisam de conversão explícita")
    label_list = json.loads(taxonomy.read_text(encoding="utf-8"))["labels"]
    labels = set(label_list)
    require(len(labels) == len(label_list) and all(l.startswith(("ENT_", "SEG_")) for l in labels),
            "Invalid canonical taxonomy")
    originals, evaluated, owners, choices = load_raw_projects(project_files, payload)
    status = read_csv(inputs/"regioes_originais_status.csv")
    new = read_csv(inputs/"regioes_novas_etapa3.csv")
    raw_decisions = {}
    for f in sorted((inputs/"decisoes").glob("*.json")):
        d=json.loads(f.read_text(encoding="utf-8-sig"))
        require(d["schema_version"]=="phase2-cross-review-decisions.v1" and d["review_stage"]=="etapa2",str(f))
        require(d["snapshot_sha256"]==payload["source_sha256"] and d["source_filenames"]==payload["source_filenames"],"Snapshot incompatível "+str(f))
        require(d["case_count"]==len(cases), "Quantidade de casos incompatível")
        for r in d["decisions"]:
            require(r["case_id"] not in raw_decisions,"Resposta duplicada: "+r["case_id"])
            raw_decisions[r["case_id"]]=(r,f.name)
    require(set(raw_decisions)==set(cases),"Cobertura de decisões incompleta ou IDs desconhecidos")
    require(len({(r["idacordao"],r["region_id_original"]) for r in status})==len(status),"IDs originais duplicados")
    require(set(cases)=={f'{r["idacordao"]}::original::{r["region_id_original"]}' for r in status if r["status"]=="etapa_2_avaliacao_cruzada"},"Divergência CSV/HTML")
    expected_originals = {(r["idacordao"], r["region_id_original"]) for r in status}
    for project in project_files:
        require({(d, rid) for p, d, rid in originals if p == project} == expected_originals,
                "Original region coverage differs from raw prediction")
    def validate(k):
        doc,l,a,b=k
        require(l in labels, "Label desconhecida: "+l)
        require(type(a) is int and type(b) is int, "Noninteger offsets")
        require(doc in docs and 0<=a<b<=len(docs[doc]),"Offsets inválidos: "+str(k))
        require(bool(docs[doc][a:b].strip()),"Span vazio: "+str(k))
    prov=defaultdict(list)
    audit=[]; pending=[]; normalized=[]
    for r in sorted(status,key=lambda r:(r["idacordao"],r["region_id_original"])):
        doc=r["idacordao"]; rid=r["region_id_original"]; caseid=f"{doc}::original::{rid}"
        original={"label":r["label_original"],"start":int(r["start_original"]),"end":int(r["end_original"])}
        for project in project_files:
            require(originals[project,doc,rid] == original, "Original differs from raw prediction")
        record={"case_id":caseid,"idacordao":doc,"region_id_original":rid,"original":original,"status_anterior":r["status"],"grupo":r["grupo"],"evidencia_auditoria":r}
        reviewers = [r["avaliador_"+side].replace("Teresa (substituição por Tiago)", "Tiago (T)")
                     for side in ("A", "B")]
        require({owners[doc, reviewer] for reviewer in reviewers} == {11, 17},
                "Expected both review projects per case")
        if r["status"]=="concordancia_estrita_provisoria":
            a,b=variant_csv(r,"A"),variant_csv(r,"B")
            require(a==b,"Concordância sem geometria igual: "+caseid)
            for side, variant in (("A", a), ("B", b)):
                reviewer = r["avaliador_"+side].replace("Teresa (substituição por Tiago)", "Tiago (T)")
                key = (owners[doc,reviewer],doc,rid)
                require(evaluated.get(key) == variant and choices.get(key) == r["checkbox_"+side],
                        "Prior agreement differs from raw review")
            checkbox = r["checkbox_A"]
            require(checkbox == r["checkbox_B"], "Prior agreement checkbox differs")
            require((checkbox == "Certo" and a == original)
                    or (checkbox == "Incorreto" and a["label"] != original["label"])
                    or (checkbox == "Limite impreciso" and
                        (a["start"], a["end"]) != (original["start"], original["end"])),
                    "Prior agreement inconsistent with original")
            decision="concordancia_anterior"; anns=[a]
            record.update(decision=decision,source_file="regioes_originais_status.csv")
        else:
            require(r["status"]=="etapa_2_avaliacao_cruzada","Status não previsto")
            d,f=raw_decisions[caseid]; c=cases[caseid]
            require((d["reviewerA"],d["reviewerB"],d["idacordao"],d["kind"])==(c["reviewerA"],c["reviewerB"],c["doc"],c["kind"]),"Identidade divergente "+caseid)
            require(original=={k:c["original"][k] for k in ("label","start","end")},"Original divergente "+caseid)
            require([c["reviewerA"], c["reviewerB"]] == reviewers, "Manifest/CSV reviewers differ")
            for side in ("A","B"):
                reviewer = c["reviewer"+side]
                raw_direct = evaluated.get((owners[doc,reviewer],doc,rid))
                require((c[side] is None) == (raw_direct is None), "Missing direct HTML variant")
                if c[side] is not None:
                    require(c[side]["id"] == rid, "Direct variant references another region")
                for v in ([c[side]] if c[side] else []) + c.get("related"+side, []):
                    require(evaluated.get((owners[doc,reviewer],doc,v["id"])) ==
                            {k:v[k] for k in ("label","start","end")}, "HTML variant differs from raw review")
            decision=d["decision"]; final=d["final_annotation"]
            record.update(decision=decision,source_file=f,decisao_exportada=d,variantes_html=c)
            if decision in ("pending","exclude"):
                require(final is None,"Decisão sem span deveria ter final nulo")
                anns=[]
                if decision=="pending": pending.append(record)
            elif decision in ("A","B","original","custom"):
                require(isinstance(final,dict),"Decisão sem span")
                if decision!="custom":
                    require(c[decision] is not None and final=={k:c[decision][k] for k in ("label","start","end")},"Variante não corresponde "+caseid)
                if final["label"]=="ENT_PARTE_PASSIVA AND ENT_PARTE_ATIVA":
                    require(decision=="custom","Label composta não autorizada")
                    anns=[dict(final,label=l) for l in ("ENT_PARTE_PASSIVA","ENT_PARTE_ATIVA")]
                    normalized.append(caseid)
                else:
                    anns=[final]
            else:
                raise ValueError("Decisão desconhecida "+decision)
        record["anotacoes_finais"]=anns
        audit.append(record)
        for ann in anns:
            k=key_from(doc,ann); validate(k)
            prov[k].append({"case_id":caseid,"decision":decision,"source_file":record["source_file"]})
    consolidated=[]; base=set(); revised=set()
    for k,origins in sorted(prov.items()):
        doc,label,start,end=k
        has_base=any(x["decision"]=="concordancia_anterior" for x in origins)
        has_review=any(x["decision"]!="concordancia_anterior" for x in origins)
        if has_base: base.add(k)
        if has_review: revised.add(k)
        consolidated.append({"span_id":"f2_"+hashlib.sha256(json.dumps(k,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()[:24],"idacordao":doc,"tarefa":"NER" if label.startswith("ENT_") else "SEG","label":label,"start":start,"end":end,"texto":docs[doc][start:end],"origem":"ambas" if has_base and has_review else "concordancia_anterior" if has_base else "avaliacao_cruzada","proveniencia":origins})
    # Não resolver nem incorporar casos novos, mesmo com igualdade de geometria; anotar correspondência para revisão posterior.
    new_rows=[]
    seen_new = set()
    require(len({r["caso_id"] for r in new}) == len(new), "Duplicate new case")
    for r in sorted(new,key=lambda r:r["caso_id"]):
        matches=[]
        doc = r["idacordao"]
        reviewers = r["grupo"].split(" × ")
        require(len(reviewers) == 2, "Ambiguous new case reviewers")
        sides = 0
        for side in ("A","B"):
            if r["label_"+side]:
                sides += 1
                reviewer = reviewers[0 if side == "A" else 1].replace(
                    "Teresa (substituição por Tiago)", "Tiago (T)")
                raw_key = (owners[doc,reviewer], doc, r["region_id_"+side])
                require(raw_key not in originals and raw_key not in seen_new
                        and evaluated.get(raw_key) == variant_csv(r,side), "New case differs from raw review")
                seen_new.add(raw_key)
                k=key_from(doc,variant_csv(r,side))
                if k in prov: matches.append(side)
        require((sides == 1 and r["status"] == "etapa_3_unilateral_pendente")
                or (sides == 2 and r["status"] == "etapa_3_coincidencia_exata"
                    and variant_csv(r,"A") == variant_csv(r,"B")), "Invalid stage 3 case")
        new_rows.append({**r,"correspondencia_exata_com_consolidado":"|".join(matches),"tratamento":"adiado_sem_incorporacao"})
    require(seen_new == set(evaluated) - set(originals), "New region coverage differs from raw exports")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"novas_anotacoes_adiadas.csv",new_rows, list(new[0])+["correspondencia_exata_com_consolidado","tratamento"] if new else ["caso_id","tratamento"])
    write_json(out/"consolidado_fase2.json",consolidated)
    write_csv(out/"consolidado_fase2.csv",[{**r,"proveniencia":json.dumps(r["proveniencia"],ensure_ascii=False,separators=(",",":"))} for r in consolidated], ["span_id","idacordao","tarefa","label","start","end","texto","origem","proveniencia"])
    write_json(out/"auditoria_casos_originais.json",audit)
    write_json(out/"pendentes_adjudicacao.json",pending)
    write_csv(out/"duplicatas_exatas.csv",[{"idacordao":k[0],"label":k[1],"start":k[2],"end":k[3],"ocorrencias_antes_deduplicacao":len(v),"proveniencia":json.dumps(v,ensure_ascii=False)} for k,v in sorted(prov.items()) if len(v)>1], ["idacordao","label","start","end","ocorrencias_antes_deduplicacao","proveniencia"])
    def count_labels(keys): return Counter(k[1] for k in keys)
    bcount,inc,final = map(count_labels,(base,revised-base,set(prov)))
    freq=[{"tarefa":"NER" if l.startswith("ENT_") else "SEG","label":l,"concordancia_anterior":bcount[l],"incremento_etapa2":inc[l],"total":final[l],"acordaos_com_label":len({k[0] for k in prov if k[1]==l})} for l in labels]
    freq.sort(key=lambda r:(r["tarefa"],-r["total"],r["label"]))
    write_csv(out/"frequencias_por_label.csv",freq)
    terms=Counter((r["label"],r["texto"]) for r in consolidated if r["tarefa"]=="NER")
    write_csv(out/"frequencias_termos_literais_ner.csv",[{"label":l,"termo_literal":t,"frequencia":n} for (l,t),n in sorted(terms.items(),key=lambda p:(p[0][0],-p[1],p[0][1]))], ["label","termo_literal","frequencia"])
    dc=Counter((r["idacordao"],r["tarefa"]) for r in consolidated)
    write_csv(out/"frequencias_por_acordao.csv",[{"idacordao":doc,"NER":dc[doc,"NER"],"SEG":dc[doc,"SEG"],"total":dc[doc,"NER"]+dc[doc,"SEG"]} for doc in sorted(docs)])
    # Sobreposições da mesma label SEG ficam registradas, não adjudicadas.
    groups=defaultdict(list)
    for r in consolidated:
        if r["tarefa"]=="SEG": groups[(r["idacordao"],r["label"])].append(r)
    overlap=[]
    for (doc,l),rr in sorted(groups.items()):
        for i,a in enumerate(rr):
            for b in rr[i+1:]:
                if max(a["start"],b["start"])<min(a["end"],b["end"]):
                    overlap.append({"idacordao":doc,"label":l,"span_id_A":a["span_id"],"start_A":a["start"],"end_A":a["end"],"span_id_B":b["span_id"],"start_B":b["start"],"end_B":b["end"]})
    write_csv(out/"sobreposicoes_mesma_label_SEG.csv",overlap,["idacordao","label","span_id_A","start_A","end_A","span_id_B","start_B","end_B"])
    summary={"scope":"fase2_exclusivamente","training_ready":False,"documents":len(docs),"original_cases":len(status),"review_cases":len(raw_decisions),"decisions":dict(Counter(r["decision"] for r in audit)),"normalized_compound_cases":normalized,"emitted_occurrences":sum(map(len,prov.values())),"duplicates_removed":sum(len(v)-1 for v in prov.values()),"base_unique":len(base),"review_unique":len(revised),"intersection_base_review":len(base&revised),"increment_unique":len(revised-base),"total_unique":len(prov),"by_task":dict(Counter(r["tarefa"] for r in consolidated)),"new_deferred":dict(Counter(r["status"] for r in new_rows)),"new_deferred_exact_match_consolidated":sum(bool(r["correspondencia_exata_com_consolidado"]) for r in new_rows),"same_label_SEG_overlapping_pairs":len(overlap),"taxonomy_labels":dict(Counter(r["tarefa"] for r in freq)),"labels_present":dict(Counter(r["tarefa"] for r in freq if r["total"])),"source_snapshot_sha256":payload["source_sha256"],"input_sha256":{str(f.relative_to(inputs)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted([html, inputs/"regioes_originais_status.csv", inputs/"regioes_novas_etapa3.csv", * (inputs/"decisoes").glob("*.json")])}}
    summary["taxonomy_sha256"] = hashlib.sha256(taxonomy.read_bytes()).hexdigest()
    write_json(out/"resumo_consolidacao.json",summary)
    return summary

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="Private directory with audit CSVs, HTML manifest and decisoes/*.json")
    parser.add_argument("--project-11", type=Path, required=True)
    parser.add_argument("--project-17", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, default=Path("configs/labels.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = consolidate(args.inputs, args.output, args.taxonomy,
                          {11: args.project_11, 17: args.project_17})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
