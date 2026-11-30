# Diagnóstico de representatividade BILOU (NER01, NER02, SEG01)

**Estado:** utilitário local, somente leitura. Não cria gold, datasets
supervisionados, treinos, folds, predições ou listas de regiões excluídas.

## Objetivo

Comparar os cinco tokenizadores já selecionados sobre as **mesmas** versões
imutáveis do corpus diagnóstico Fase 1 + Fase 2. Medir os casos em que uma
região, individualmente, pode ser representada como BILOU sem mover offsets.

Atenção: um span individualmente representável NÃO significa que o documento
possa ser convertido integralmente para BILOU plano. A existência de outra
região válida aninhada, sobreposta ou pendente impede inferir que os demais
tokens são verdadeiros negativos. A auditoria **não treina** e **não produz
target O**.

## Inputs

- Snapshot local sob `data/processed/` contendo `documents.jsonl`,
  `annotations.jsonl`, `dataset_manifest.json`.
- Preferencialmente, a visão harmonizada criada por
  `legal_nlp.datasets.vote_harmonization`: diretório com
  `annotations_harmonized.jsonl` e `harmonization_manifest.json`.
  A auditoria confere hashes e preservação de campos por região.
- Registro de encoders em `configs/model_experiments.v1.json`.

Confirma-se `training_ready=false` e `splits_frozen=false`.
O relatório não contém texto judicial, excertos, `document_id`, `region_id`
nem pares de offsets. O resultado é salvo apenas sob o diretório privado
ignorado `data/processed/`, sem sobrescrever arquivo existente.

## Executar (PowerShell)

```powershell
git fetch origin
git switch analysis/bilou-representability-five-encoders
git pull --ff-only
python -m pytest tests/unit/test_bilou_representability.py -v
python -m pytest -q

# Substitua pelos diretórios de snapshot e visão já existentes localmente.
python -m legal_nlp.modeling.bilou_representability `
  --snapshot "data/processed/diagnostic_2026_11_16_quarantine" `
  --harmonized "data/processed/SEU_DIRETORIO_DA_VISAO_HARMONIZADA" `
  --output "data/processed/diagnostic_bilou_representability_v1.json"
```

Se ainda não houver visão harmonizada, omita `--harmonized`, mas o relatório
passará a representar os labels originais, incluindo SEG de votos da Fase 1.
**Nunca trate os resultados de visões diferentes como diretamente comparáveis.**

O código tenta abrir os cinco tokenizadores do cache local. Para baixar
configurações dos tokenizadores faltantes, passe `--allow-download`;
nenhum peso do modelo é carregado. Use o mesmo snapshot para as cinco opções.

## Métricas diagnósticas

- Contagens por fase, tarefa e status (inclusive pendentes).
- `individually_representable` e motivos de inviabilidade por encoder.
- Regiões com sobreposições/aninhamento contra assinaturas distintas.
- Assinaturas geométricas repetidas (mesma label/start/end).
- Total agregado de subtokens por encoder e documentos tokenizados.
- Falhas de carregamento ou de tokenização são **explicitadas**, não
  confundidas com representatividade baixa.

`no_local_obstruction_rows` é apenas a interseção de representabilidade
individual e ausência de conflitos geométricos locais. **Não é elegibilidade
para treinamento**, não implica consenso entre avaliadores, não quantifica
ausência de anotações nem produz seleção automática de regiões.

## Diagnóstico adicional: recuperabilidade das sobreposições internas

A análise do snapshot com 60 acórdãos mostrou elevada frequência de
`token_offset_overlap` em segmentos longos, particularmente `SEG_FOLHA_ROSTO`,
`SEG_RELATORIO` e `SEG_FUNDAMENTO_DECISAO`, para encoders que não são BERTimbau.

O campo `internal_overlap_oracle_probe` é apenas uma **sonda geométrica**:
para uma região anteriormente rejeitada por sobreposição interna não branca,
constrói rótulos BILOU sintéticos/temporários a partir dos índices de tokens
que a intersectam e testa se o decoder recupera exatamente os offsets da
anotação. Os resultados são agregados por tarefa e label SEG:

- `exact_oracle_roundtrip`: limites externos recuperáveis nesta sonda,
  **não** equivalência semântica da sequência de tokens.
- `not_exact_oracle_roundtrip`: nem a reconstrução geométrica simplificada
  preservou os limites; exige inspeção técnica adicional.

Importante: sobreposições internas continuam sendo rejeitadas pela projeção
**estrita** `project_bilou`; a sonda não altera essa política, não autoriza
incluir a região em treino e não elimina a necessidade de decodificação válida,
proveniência, adjudicação ou rótulos negativos certificados. Comparações de
representatividade histórica continuam usando o campo antigo
`individually_representable`.

Use um **novo nome de saída** após atualizar a branch, preservando os
relatórios anteriores.

## Limitações

- Conserva o diagnóstico de `consolidated` versus `pending_review`;
  não presume que `consolidated` implica adjudicação humana final.
- Não realiza adjudicação de famílias SEG sobrepostas.
- Não valida a cobertura completa das 13 seções, só a geometria de spans.
- Não determina splits por processo judicial nem valida teste independente.
- Os dados dos acórdãos permanecem localmente e não devem ser
  enviados para o repositório público.
- Uma falha de carregamento de algum tokenizer não deve ser ignorada ao
  interpretar comparações entre encoders.
