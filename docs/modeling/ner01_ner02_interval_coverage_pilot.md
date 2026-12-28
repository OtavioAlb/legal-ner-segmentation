# NER01/NER02 — piloto de revisão da cobertura por intervalo

## Motivação

As 60 fichas de cobertura integral NER e as 60 fichas de identidade de
processo foram verificadas estruturalmente, mas permanecem **pendentes**.
Isso não invalida os 3.174 positivos NER. O objetivo deste piloto é
experimentar uma revisão explícita sobre intervalos menores, sem exigir
a revisão integral inicial de todos os acórdãos.

O procedimento **não** aprova gold, não transforma ausência de anotação
em `O`, não escolhe splits e não inicia treinamento. O protocolo de
verificação de processos da PR #52 permanece independente e necessário.

## Preparar cinco intervalos da Fase 2

```powershell
git fetch origin
git switch feature/ner01-ner02-interval-coverage-pilot
git pull --ff-only origin feature/ner01-ner02-interval-coverage-pilot
python -m pytest -q

python -m legal_nlp.modeling.ner01_ner02_interval_review `
  --mode prepare `
  --snapshot "data/processed/provisional_2026_12_28" `
  --output "data/processed/ner01_ner02_interval_pilot_v1.jsonl" `
  --pilot-documents 5 `
  --initial-characters 1200
```

A seleção é **determinística, distribuída pela ordem dos IDs da Fase 2**,
não aleatória, não estratificada por rótulo e não representa um split.
Propomos apenas `[0, min(1200, comprimento_do_documento))` em cinco
acórdãos, inicialmente com `status=pending`.

As linhas contêm identificadores privados de documento, offsets,
checksums e campos de revisão; o arquivo **deve permanecer em
`data/processed/`**. Não submeter ao Git.

## Protocolo de revisão

Para cada intervalo, um responsável deve inspecionar o texto original,
conferir se **todas as ocorrências das 54 classes NER** foram anotadas
naquele intervalo e registrar:
- `reviewed_labels`: todos os 54 nomes de label efetivos;
- `reviewer_identifier`, `evidence_reference` e `decision_rationale`;
- `status=attested_complete` apenas se a revisão realmente for completa.

Se houver lacunas, registrar `needs_review` ou `incomplete`. Atestações
com intervalo que corta uma anotação NER positiva são rejeitadas;
não ajustar os limites das anotações originais. Um revisor deve modificar
ou descartar a **proposta de intervalo** em trabalho posterior apropriado
e registrar nova evidência — o script não altera spans.

Revisar spans já marcados **não é prova automática de que os demais
tokens são negativos**, mesmo quando o documento inteiro foi adjudicado.
A revisão demanda inspeção exaustiva do intervalo com foco em ausências.

## Checar evidências sem gerar exemplos negativos

```powershell
python -m legal_nlp.modeling.ner01_ner02_interval_review `
  --mode check `
  --snapshot "data/processed/provisional_2026_12_28" `
  --review "data/processed/ner01_ner02_interval_pilot_v1.jsonl" `
  --output "data/processed/ner01_ner02_interval_check_v1.json"
```

O relatório agrega quantidade e extensões dos intervalos, status,
spans positivos existentes que os cruzam e número de limites cortados.
Não contém texto, IDs de processo/documento nem dados pessoais de revisores.
`training_ready=false`, `splits_created=0` e
`negative_O_labels_constructed=0` permanecem invariantes.

## Próxima decisão

Após observar a viabilidade da inspeção humana em cinco intervalos,
formalizar procedimento de controle de qualidade e política de cobertura
por classe e por trecho. Somente um *dataset gold aprovado* poderá
autorizar negativos, splits agrupados e execução supervisionada de
NER01/NER02. A cobertura parcial registrada aqui **não** remove
os positivos sobrepostos do inventário canônico.
