# Ramo A — avaliação exploratória de positivos conhecidos (NER01/NER02)

Continuação do PR #55. O smoke local de NER01/BERTimbau completou oito
atualizações de pesos; o relatório anterior não tinha inferência held-out,
e o checkpoint ajustado não foi persistido. O novo incremento mantém a
execução anterior como padrão e adiciona a opção `--evaluate-held-out`.

## Contrato metodológico

- Fonte: `data/processed/provisional_2026_12_28` e contrato A/B
  `phase2_ner_ab_silver_contract_v1.json` (35 documentos da Fase 2,
  1.138 positivos NER, cinco folds candidatos). A Fase 1 fica fora
  do treino e da avaliação deste experimento.
- Treino: mesmo orçamento do smoke anterior, no máximo oito janelas
  nesta execução, seed 42, positivos BILOU, desconhecidos `-100`,
  nenhuma geração implícita de `O`. O fold escolhido nunca prepara
  targets de treino nem participa do otimizador.
- Avaliação: o MESMO modelo atualizado em memória passa para
  `eval()` e `torch.no_grad()`; todas as janelas de todos os
  documentos do fold separado, inclusive as sem anotações conhecidas,
  são inferidas sem labels. A propriedade de tokens das janelas
  elimina duplicação; Viterbi BILOU global recompõe spans em offsets
  canônicos, sem ajustar limites com apoio do conjunto de avaliação.
- O relatório apresenta métricas agregadas globais e por cada uma das
  54 labels NER. Nenhum texto, ID, predição individual ou checkpoint
  é persistido. Não há calibração no held-out; trata-se de smoke
  funcional, não comparação de encoders.

## Métricas

| Campo | Denominador / significado |
|---|---|
| `known_positive_spans` | Todos os positivos conhecidos do fold, mesmo sobrepostos ou não alinháveis |
| `observed_exact_recall` | Positivos conhecidos recuperados exatamente (documento, label, início, fim) / todos os positivos conhecidos |
| `representable_known_positive_spans` | Subconjunto que satisfaz a política plana BILOU do treinador (isolado, estritamente alinhado e contido em uma janela, sem colisão) |
| `observed_exact_recall_representable` | Matches exatos desse subconjunto / tamanho do subconjunto |
| `representation_coverage` | Subconjunto representável / todos os positivos conhecidos |
| `unadjudicated_predictions` | Predições válidas únicas sem match exato conhecido; **não** são falsos positivos |
| `invalid_predicted_span_geometry` | Spans decodificados com geometria inválida (separados dos spans válidos) |

Quando falta suporte, recall e cobertura correspondentes são `null`, não
zero. A recuperação de positivos conhecidos não mede toda a população
de entidades. Mesmo uma predição com sobreposição a uma anotação
conhecida não é automaticamente negativa. Precisão, F1 e número de
falsos positivos permanecem `null` por ausência de cobertura negativa
certificada; os grupos CNJ continuam provisórios, não há certificação
de ausência de leakage. `training_ready=false` e `gold_approved=false`
permanecem invariantes.

No modo positive-only o modelo não recebe supervisão de classe O; portanto
a contagem de predições pode ser alta e o recall observado isolado não
demonstra qualidade de NER. O subconjunto representável descreve a
política do treinador, não um limite teórico para recuperar positivos.

## Execução local (PowerShell, venv já ativado)

```powershell
git fetch origin
git switch feature/phase2-ner-a-positive-known-eval
git pull --ff-only origin feature/phase2-ner-a-positive-known-eval

python -m pytest -q

python -m legal_nlp.modeling.phase2_ner_a_train `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --output "data/processed/ner01_phase2_fold0_positive_known_eval_smoke.json" `
  --experiment NER01 --encoder bertimbau `
  --held-out-fold 0 --max-train-windows 8 `
  --evaluate-held-out
```

Usar `--device cuda` somente se disponível. O novo nome de saída evita
sobrescrever o JSON do smoke anterior. Não habilitar pseudo-negativos
nesta rodada. O console exibe as contagens e recall observado; o JSON
local contém o relatório agregado completo (incluindo per-label).

**Critério operacional:** oito atualizações finitas, fold avaliado
completamente, `held_out_evaluation_performed=true`, contagens de
positivos conservadas no split, sem precisão/F1, sem gold e sem
`training_ready=true`. Não existe limiar mínimo de recall que transforme
este smoke em benchmark. A avaliação em dados reais deve ocorrer
localmente com a fonte privada do projeto.
