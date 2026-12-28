# Corpus provisório integrado — Fases 1 e 2

Este inventário integra os spans lógicos validados da Fase 1 com a
consolidação determinística da segunda verificação da Fase 2. Não é gold,
nem uma autorização para treino com negativos implícitos.

## Executar localmente (PowerShell)

Após integrar a PR e atualizar o checkout, ajustar os caminhos se necessário.
O diretório `consolidacao_fase2/inputs` é o mesmo pacote privado usado na
consolidação anterior (HTML, dois CSVs, sete JSONs de consenso).

```powershell
python -m pytest -q

$inputs = "data/interim/phase_2/consolidacao_fase2/inputs"
$raw = "data/raw/phase_2"
$out = "data/processed/provisional_2026_12_27"

python -m legal_nlp.datasets.provisional_corpus `
  --phase1-document-spans "data/interim/phase_1/document_dataset/document_spans.jsonl" `
  --inputs $inputs `
  --project-11 "$raw/project-11-at-2026-12-11-13-59-9369f886.json" `
  --project-17 "$raw/project-17-at-2026-12-11-13-59-12deb7bd.json" `
  --taxonomy "configs/labels.json" `
  --output $out `
  --version provisional_2026_12_27

$r = Get-Content "$out/dataset_manifest.json" -Raw | ConvertFrom-Json
$r.by_phase_task | Format-Table -AutoSize
$r.effective_label_count
Import-Csv "$out/frequencias_por_label.csv" | Format-Table -AutoSize
```

## Política

- Exige 25 e 35 documentos, rejeita colisão de identificadores de decisão
  e textos idênticos entre documentos. Valida o SHA-256 de cada texto da Fase 1
  e reexecuta o consolidado da Fase 2 diretamente contra os insumos privados
  e exports brutos da avaliação cruzada.
- O arquivo histórico `configs/labels.json` continua com 67 rótulos,
  para ingestão e rastreabilidade. A taxonomia efetiva derivada tem 54 ENT
  e 11 SEG. Os dois rótulos legados de decisão SEG são mapeados para ENT
  apenas nos spans da Fase 1. Na Fase 2, um rótulo final legado é recusado,
  não convertido silenciosamente. Os relatórios da consolidação da Fase 2
  usam a taxonomia efetiva.
- Deduplica igualdade exata após harmonizar (documento, label, start, end),
  mantendo todas as origens. Não adjudica sobreposições, limites divergentes
  ou labels diferentes. A Fase 1 não é considerada semanticamente completa:
  o arquivo document_spans não comprova cobertura ou adjudicação das famílias.
- A terceira verificação, exclusões e adjudicações da Fase 2 ficam em
  `phase2_evidence/`. Não emitem exemplos negativos; os 634 casos novos
  não são incorporados nesta versão.
- Nenhum texto, arquivo de consenso, corpus ou estatística privada deve
  ser versionado no Git. Reexecutar em diretório de saída novo.

## Saídas

- `documents.jsonl`, `annotations.jsonl`: inventário de positivos provisórios
  no formato de spans canônicos, com proveniência por origem.
- `effective_labels.json`: taxonomia efetiva e mapeamento legado.
- `frequencias_por_label.csv`: contagens únicas por fase, total e documentos,
  inclusive classes zeradas.
- `phase2_evidence/`: resultados e auditoria completa da consolidação da Fase 2.
- `dataset_manifest.json`: contagens, hashes dos insumos e saídas, bloqueadores.

O tipo `provisional_positive_inventory` é deliberadamente distinto do snapshot
diagnóstico prévio e do gold. Não deve ser passado diretamente às CLIs que
esperam um corpus completo de treinamento. A próxima etapa é estabelecer
política de elegibilidade/máscara de desconhecidos (por tarefa), grupos de
processo para splits e representabilidade dos encoders. Nenhuma região
não anotada recebe automaticamente classe O.
