# NER A — treinamento silver completo com loss balanceada

Continuação do PR #56. O protocolo de smoke NER01/BERTimbau no fold 0
foi executado com a fonte privada `provisional_2026_12_28`.

| Smoke | Passos | Predições válidas | Matches exatos | Recall observado |
|---|---:|---:|---:|---:|
| Positive-only | 8 | 2.703 | 0 | 0 |
| Weak-O-16 | 8 | 1.093 | 0 | 0 |
| Weak-O-16 | 32 | 0 | 0 | 0 |

O resultado final é consistente com uma possível dominância da classe O,
mas não demonstra que todos os logits argmax sejam O nem estabelece a
causa. A loss dos smokes não é diretamente comparável quando muda a
supervisão, e a seleção ordenada das primeiras janelas não cobre o treino.

## Novo protocolo (exploratório)

- Fase 2 apenas: contrato A/B de 35 acórdãos, 1.138 positivos NER,
  cinco folds candidatos, seed do split 42. Recalcula o contrato a partir
  do snapshot verificado; rejeita contrato alterado. Fase 1 não entra na
  preparação de targets, otimização ou avaliação.
- Todas as janelas elegíveis (com ao menos um positivo plano representável)
  de cada documento do conjunto de treino, em cada época. Documentos
  sem janelas elegíveis são contabilizados explicitamente, sem inventar
  positivos. Nunca usa janelas somente O para treinar.
- Grupos de positivos conhecidos e O heurístico separados na função de
  perda. A loss de cada minibatch é
  `(mean_CE_positive + lambda * mean_CE_weak_O) / (1 + lambda)`
  quando ambos existem; se não há O, usa somente `mean_CE_positive`.
  Com lambda 0,25, a massa relativa dos pesos é 80% positivos e 20% O,
  independentemente do número de targets por grupo. As posições -100
  recebem peso zero. Esta é uma hipótese exploratória para reduzir
  dominância de pseudonegativos, não garantia de recall.
- Mantém a proteção de todos os positivos, inclusive sobrepostos e não
  alinhados, e a margem de três subtokens; O é automaticamente amostrado
  da área restante, nunca certificado. O máximo inicial é 16 por janela.
- Embaralhamento determinístico por seed/época, minibatches com padding
  mascarado, sem descarte do último lote; AdamW e clipping de gradiente
  (norma máxima 1). Orçamento inicial fixo de três épocas, batch size 2,
  learning rate 2e-5, seed 42. Não há parada precoce nem HPO.
- Logs por época: targets efetivos positivos/O, loss balanceada,
  loss positiva e O separadas, proporção de targets positivos cujo
  argmax é O, concordância de tags positivas durante treino. Essas são
  métricas online de treino, não validação.
- Avaliação opcional uma única vez após a última atualização, com
  decodificação BILOU global já validada, recall observado em positivos
  conhecidos e todos os spans representáveis, quantidade de predições
  não adjudicadas e taxa de argmax O em todos os subtokens do holdout.
  O fold 0 já foi observado nos smokes e é exclusivamente diagnóstico;
  não é um conjunto independente de seleção/avaliação científica.
- MLflow opcional, tracking SQLite local em
  `data/processed/mlflow_ner_a.sqlite` e somente métricas/parâmetros
  agregados. Nenhum texto, ID de documento, configuração com caminhos
  privados, predição individual, dataset ou modelo é logado.
- Não persiste checkpoint neste incremento. Não modifica o snapshot.
  Precisão, F1 e falsos positivos certificados continuam não estimáveis.
  `training_ready=false`, `gold_approved=false` e nenhuma revisão manual.
  A ligação entre processos continua candidata; ausência de leakage não
  é certificada. Caso seja feito HPO posteriormente, separar validação
  internamente nos folds de treino antes de uma avaliação independente.

## Execução local (PowerShell)

```powershell
git fetch origin
git switch feature/phase2-ner-a-balanced-full-train
git pull --ff-only origin feature/phase2-ner-a-balanced-full-train

python -m pytest -q
# Somente se o extra de tracking ainda não estiver instalado:
python -m pip install -e ".[experiment-tracking]"

$device = python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
python -m legal_nlp.modeling.phase2_ner_a_full_train `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --output "data/processed/ner01_phase2_fold0_balanced_full_e3.json" `
  --experiment NER01 --encoder bertimbau `
  --held-out-fold 0 --epochs 3 --batch-size 2 `
  --pseudo-o-per-window 16 --weak-o-weight 0.25 --acknowledge-weak-o `
  --device $device --evaluate-held-out --mlflow
```

Caso o checkpoint não esteja no cache, usar `--allow-download`. Se a
memória for insuficiente, reduzir `--batch-size 1` em uma nova execução
com nome distinto; isto muda o número de passos e a composição da loss
por lote, portanto deve ser registrado.

O treinador reporta `training_prepared` com número de janelas e passos
por época, seguido de três eventos `epoch_completed`. O total de passos
deve ser 3 × ceil(janelas elegíveis / batch size). As contagens efetivas
por época são calculadas nas janelas usadas pelo otimizador, não nos
candidatos de O de janelas descartadas. A taxa de argmax O e a taxa de
tags positivas ajudam a diagnosticar colapso, mas não equivalem a recall
de spans. Não impor um limiar de sucesso numérico ao fold observado.
