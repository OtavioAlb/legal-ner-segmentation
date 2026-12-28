# NER03 — auditoria de alinhamento de spans positivos

**Escopo:** executa somente localmente, somente leitura do corpus original,
sem aprendizado, sem construção de negativos, sem seleção de modelos e sem
alteração de offsets de qualquer anotação.

O diagnóstico usa os 3.174 spans positivos de NER do inventário
`provisional_2026_12_28`, revalida o manifesto e SHA-256 de todos os
arquivos do snapshot e analisa cada tokenizer rápido em escala de documento
completo. O arquivo JSON resultante contém somente contagens agregadas
por classe, fase e tipo de interseção; nunca textos ou IDs de acórdãos.

## Instalação e execução (PowerShell)

Na branch `feature/ner03-span-representability-probe`:

```powershell
python -m pip install -e ".[tokenization]"
python -m pytest -q

$source = "data/processed/provisional_2026_12_28"
$out = "data/processed/modeling_preflight_2026_12_28_v2"

python -m legal_nlp.modeling.ner03_span_probe `
  --snapshot $source `
  --output "$out/ner03_bertimbau_geometry.json" `
  --encoder bertimbau `
  --checkpoint neuralmind/bert-base-portuguese-cased `
  --max-length 512 --stride 128 --candidate-width 128
```

O padrão **não baixa modelos**: o tokenizer precisa estar no cache.
Para baixar explicitamente o tokenizer público caso necessário, repetir com
`--allow-download`; o corpus permanece sempre em `data/processed/`.
O destino deve ser inexistente, dentro de `data/processed/`.

Executar um arquivo por encoder com os checkpoints registrados em
`configs/model_experiments.v1.json`: `bertimbau`,
`robertalexpt`, `norberto`, `xlm_roberta`, `moberto`.
Os cinco são relevantes para GlobalPointer e Biaffine; nenhum é
considerado automaticamente o encoder de GLiNER, que requer checkpoint
e decodificador próprios.

## O que o relatório mede

- Alinhamento **exato** dos limites de caracteres com os subtokens:
  `exact_token_boundaries`; incompatibilidades separadas por motivo.
- Comprimento de cada span em subtokens, comparado ao limite experimental
  `--candidate-width`. O valor padrão 128 **não afirma** que GLiNER
  admite esse comprimento.
- Preservação de spans inteiros dentro de pelo menos uma janela com
  `max_length=512` e `stride=128`. Um span que atravessa todas as
  janelas não é redividido nem descartado silenciosamente.
- Totais agregados de spans por classe e fase e pares aninhados,
  parcialmente sobrepostos ou de intervalo idêntico na mesma tarefa,
  indicando quantos têm ambas as extremidades alinhadas e
  geometria compatível com o limite assumido.

## O que o relatório **não** mede

Este não é um teste de inferência do GlobalPointer, Biaffine ou GLiNER.
O tokenizer não prova que um **decodificador** devolve dois spans
aninhados, sobreposições parciais ou múltiplos rótulos no mesmo intervalo.
Essa etapa requer implementar e testar cada versão concreta da arquitetura,
com exemplos artificiais de recuperação exata de todos esses padrões.

Os campos `globalpointer_model_support_certified`,
`biaffine_model_support_certified` e
`gliner_decoder_support_certified` permanecem `false`. Nem mesmo
`ready_for_candidate_geometry_probe` autoriza treinamento.

A fonte é um inventário de **positivos** consolidados, não um gold
completo: regiões não marcadas não podem ser amostradas como negativas
sem uma política explícita de cobertura supervisionada. O relatório não
congela splits por processo, não gera classe `O`, loss ou métricas F1.

## Próximo incremento

Implementar testes de round-trip de saída de **cada decodificador**
(GlobalPointer, Biaffine e GLiNER), com nested, partial overlap,
same-interval multi-label, spans longos, janelas e labels raras.
A comparação de desempenho só deve ocorrer após política válida de
supervisão parcial, grupos judiciais e protocolo de avaliação.
