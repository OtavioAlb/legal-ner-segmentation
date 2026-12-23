# Consolidação determinística da avaliação cruzada (Fase 2)

A CLI reconstrói uma visão provisória dos spans originais com base na auditoria da
segunda verificação e nos JSONs exportados pelas duplas. Não reavalia semanticamente
os spans, não modifica os exports do Label Studio e não cria gold/splits.

## Insumos privados

Extraia o pacote local da avaliação cruzada em `data/interim/phase_2/`.
A pasta `consolidacao_fase2/inputs/` dentro do pacote contém:

- `regioes_originais_status.csv` (auditoria das regiões originais);
- `avaliacao_cruzada_etapa2_GERAL_tiago_t.html` (manifesto JSON embutido);
- `regioes_novas_etapa3.csv` (fila de casos novos);
- `decisoes/*.json` (exports de consenso).

O módulo exige também os dois exports brutos dos projetos 11 e 17 que originaram
o manifesto, e a taxonomia canônica `configs/labels.json`. Os nomes dos arquivos
de export podem variar; os bytes devem ser idênticos aos do snapshot declarado.
Não se deve versionar acórdãos, HTML, decisões, CSVs ou resultados privados.

## Comando (PowerShell)

A partir da raiz do repositório com a venv instalada:

```powershell
# Ajustar caminhos para a localização real dos arquivos.
$inputs = "data/interim/phase_2/consolidacao_fase2/inputs"
$raw = "data/raw/phase_2"

python -m pytest tests/unit/test_phase2_cross_review_consolidation.py -v
python -m pytest -q

python -m legal_nlp.datasets.phase2_cross_review_consolidation `
  --inputs $inputs `
  --project-11 "$raw/project-11-at-2026-12-11-13-59-9369f886.json" `
  --project-17 "$raw/project-17-at-2026-12-11-13-59-12deb7bd.json" `
  --taxonomy "configs/labels.json" `
  --output "data/processed/phase2_cross_review_2026_12_22"
```

O diretório de saída deve ser novo e não pode ficar dentro dos insumos. Use outro
diretório para repetir a execução. Ausência ou duplicação de resposta, divergência
de identidade, alteração de hash ou offsets finais inválidos interrompem a execução.

## Política

- Confere SHA-256 dos exports, textos integrais, cobertura de IDs originais,
  identidade dos dois avaliadores (incluindo substituição), variantes de geometria
  dos HTMLs e concordâncias anteriores contra as avaliações brutas.
- Aplica A/B/original somente se a geometria exportada corresponder à variante.
  Ajustes customizados exigem uma label canônica e offsets inteiros válidos.
- Interpreta exclusivamente a expressão composta acordada
  `ENT_PARTE_PASSIVA AND ENT_PARTE_ATIVA` como duas anotações independentes de
  igual geometria; não cria labels compostas nem divide outras expressões.
- Exclusões e pendências não emitem spans; permanecem na auditoria.
- Deduplica apenas igualdade exata (documento, label, start, end), retendo todas
  as origens. Não corrige sobreposições, não remove labels diferentes.
- Confere cobertura das ocorrências novas por projeto/região, mas mantém todos
  os casos de etapa 3 adiados. Sinaliza coincidências com a base consolidada.
- O texto final é sempre a fatia do documento imutável, não o campo de texto
  auxiliar de uma região Label Studio. Esta execução usa o manifesto anterior,
  não recria a classificação histórica de divergências nem substitui a quarentena
  global do pipeline. Documentos com caracteres fora do BMP são recusados para
  não misturar offsets JavaScript UTF-16 e Python.
- Frequência significa quantidade de spans únicos por label final, inclusive
  zeros da taxonomia canônica. Frequência literal agrupa por label e texto exato.
- `training_ready=false`; não substitui o snapshot conjunto Fases 1 e 2
  nem é uma autorização para treinamento definitivo.

## Resultados privados

- `consolidado_fase2.json` e `.csv`: spans com proveniência.
- `frequencias_por_label.csv`: concordância anterior, incremento líquido,
  total e número de documentos por label, inclusive zeros.
- `frequencias_termos_literais_ner.csv`, `frequencias_por_acordao.csv`.
- `auditoria_casos_originais.json`, `duplicatas_exatas.csv`,
  `pendentes_adjudicacao.json`, `novas_anotacoes_adiadas.csv`,
  `sobreposicoes_mesma_label_SEG.csv`.
- `resumo_consolidacao.json`: totais, hashes e indicadores de pendência.

Para conferir:

```powershell
$r = Get-Content "data/processed/phase2_cross_review_2026_12_22/resumo_consolidacao.json" -Raw | ConvertFrom-Json
$r.by_task
$r.total_unique
Import-Csv "data/processed/phase2_cross_review_2026_12_22/frequencias_por_label.csv" |
  Format-Table -AutoSize
```
