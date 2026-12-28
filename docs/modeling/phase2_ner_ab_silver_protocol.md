# NER A/B — comparação exploratória, somente Fase 2

## Decisão metodológica

**Sem nova revisão manual.** Fase 2 é o único conjunto inicial para
NER01, NER02 e NER03; Fase 1 é reservada para diagnóstico posterior de
mudança de domínio, sobreposições e eventual necessidade de curadoria.

Inventário verificado: 35 acórdãos da Fase 2, 1.138 spans NER, 54 labels
efetivas, 31 pares de sobreposição envolvendo 45 spans. No BERTimbau,
1.086/1.138 positivos (95,43%) passaram na auditoria geométrica
conservadora de BILOU. A representação plana não pode preservar todas
as sobreposições simultaneamente; o Ramo B deverá testar explicitamente
essa capacidade. A política conservadora não remove spans da fonte.

## Braços

**A — NER01/NER02:** BILOU plano com BERTimbau, RoBERTaLexPT,
NorBERTo, XLM-R e moBERTo. Cada encoder tem tokenização específica.
Regiões sem rótulo são desconhecidas. Uma ablação com `O` heurístico,
se implementada, exige opção explícita, proteção dos spans anotados,
registro da taxa de falsos negativos potenciais e relatório independente.

**B — NER03:** Efficient GlobalPointer e Biaffine com os mesmos dois
encoders escolhidos por critério pré-registrado no Ramo A; GLiNER
zero/few-shot e fine-tuned devem ser separados porque os regimes
não são equivalentes. É obrigatório verificar sobreposições aninhadas,
parciais e mesmo intervalo/diferentes labels de cada decoder concreto.
Não equiparar saída nominal de GLiNER à recuperação garantida.

## Mesmos documentos e folds

A CLI gera cinco folds determinísticos e iguais para todos os modelos.
Uma identidade CNJ extraída do cabeçalho/campo de origem cria um
**grupo candidato não verificado**; documentos sem candidato entram
como singletons *incertos*. Um mesmo candidato é sempre alocado ao
mesmo fold, mas isso **não certifica** ausência de vazamento. A divisão
é exploratória, não um split aprovado. Folds balanceiam número de
documentos, não necessariamente classe, porque n=35 é pequeno.
Registrar por fold número de positivos e suporte por label.

**Para comparação válida dos braços**, nunca usar o fold avaliado para
seleção de encoders, hiperparâmetros ou thresholds. Alternar folds de
avaliação, com seleção em treino/validação internos; se não for possível,
rotular a medição como comparação de desenvolvimento enviesada.

## O que é mensurável sem gold completo

- **Recall observado**: fração dos positivos anotados recuperados
  exatamente, document-global, por label, tamanho e sobreposição.
  Não é recall de todas as entidades existentes.
- **Taxa de match e yield de predições**: proxies de comportamento.
  Uma previsão fora do inventário **não é necessariamente falso positivo**.
- **Precision/F1 contra silver**, apenas como diagnósticos de
  concordância com anotações incompletas, nunca como precisão/F1 real.
- Tempo de treinamento/inferência, memória e estabilidade entre sementes
  em hardware e hiperparâmetros documentados.

O resultado do experimento será uma **comparação exploratória interna**,
não um benchmark gold. A ausência de negativos certificados afeta
as losses dos modelos token-based e span-based de formas diferentes;
isso deve constar expressamente das conclusões.

## Gerar contrato A/B local

```powershell
git fetch origin
git switch feature/phase2-ner-ab-silver-protocol
git pull --ff-only origin feature/phase2-ner-ab-silver-protocol
python -m pytest -q

python -m legal_nlp.modeling.phase2_ner_ab_protocol `
  --snapshot "data/processed/provisional_2026_12_28" `
  --output "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --folds 5 `
  --seed 42
```

O relatório privado contém `document_id`, fold e evidência de ligação;
deve permanecer sob `data/processed/` e não ser enviado ao Git.
Este incremento **gera apenas o contrato e os folds provisórios**,
sem treino ou avaliação.

## Critério para investigar a Fase 1 posteriormente

Após comparar A e B na Fase 2, medir em separado a *cobertura geométrica*
e o *recall observado* de positivos da Fase 1 sem ajustar modelos no
conjunto de diagnóstico. A Fase 1 tem 1.487 pares NER de sobreposição,
contra 31 na Fase 2; isso torna a Fase 1 uma análise de estresse de
representabilidade, não uma justificativa automática para descartar
essas regiões ou abrir nova revisão humana.

As fichas de revisão manual das PRs #52/#53 permanecem históricas e
**não são dependências deste contrato**.
