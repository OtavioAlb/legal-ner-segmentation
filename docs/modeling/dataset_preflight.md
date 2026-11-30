# Pré-voo de datasets para NER01/NER02/SEG01 (sem treino)

Esta etapa **não cria datasets de treinamento**. Ela verifica se o diagnóstico
BILOU tem proveniência consistente com o corpus local e descreve os bloqueios
que ainda impedem um conjunto supervisionado reprodutível.

## Entradas imutáveis

- Snapshot Fase 1 + Fase 2 sob `data/processed/`:
  `documents.jsonl`, `annotations.jsonl`, `dataset_manifest.json`.
- Relatório agregado do módulo `bilou_representability`.
- `configs/model_experiments.v1.json` com os cinco encoders.

O pré-voo reaproveita `legal_nlp.datasets.readiness.analyze_readiness` para
inspecionar proveniência, integridade dos spans, status de avaliação, ausência
de vinculação por processo, quarentena e existência de partições.

Confere SHA-256 dos arquivos originais e da configuração, os cinco encoders,
os totais de spans e a cobertura por label. Não move ou normaliza offsets.

## Executar no PowerShell

Use a mesma versão de snapshot e o mesmo `configs/model_experiments.v1.json`
da etapa anterior.

```powershell
git fetch origin
git switch feat/modeling-dataset-preflight-guards
git pull --ff-only
python -m pytest -q

python -m legal_nlp.modeling.dataset_preflight `
  --snapshot "data/processed/diagnostic_2026_11_16_quarantine" `
  --representability "data/processed/diagnostic_bilou_representability_v1.json" `
  --output "data/processed/diagnostic_modeling_preflight_v1.json"
```

O relatório é salvo **apenas** no diretório ignorado `data/processed/`.
Não sobrescreve arquivos. A saída agregada não contém decisões judiciais,
anotações individualizadas, identificadores de documentos nem trechos.

## Leitura do relatório

- `individually_representable_rows` indica possibilidade de alinhamento de
  spans individualmente; NÃO é cobertura de corpus gold ou desempenho.
- `rows_without_observed_local_obstruction` é um limite superior bruto:
  ausência de conflito geométrico local não assegura completude de NER/SEG,
  especialmente quando faltam regiões, há pendências ou seções aninhadas.
- `blockers` agrupa falta de adjudicação, de aprovação formal, de divisão
  por processo, cobertura BILOU insuficiente e falhas de tokenizadores.
- A inferência de rótulo `O` em trechos não anotados é **proibida** nesta etapa.

O contrato exige explicitamente `training_ready=false` e
`gold_approval=false`. A conclusão de testes sintéticos não autoriza
treinamento. Futuros PRs devem introduzir um artefato de adjudicação
assinado/versionado e splits congelados antes de habilitar treinamento.

## Próximas decisões de pesquisa

Após análise do corpus diagnóstico real, comparar representabilidade por label
e por encoder. Documentar limitações do baseline BILOU para NER01/NER02 e,
especialmente, para SEG01. Para SEG02/SEG03, manter a perspectiva de seções
completas com fronteiras exatas e relações estruturais, em vez de reduzir a
tarefa ao mesmo modelo de NER.
