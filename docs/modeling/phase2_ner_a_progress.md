# NER A — progresso temporal e próximas execuções

Este incremento acrescenta observabilidade ao treinamento completo do PR
#57. **Não modifica** a preparação dos targets, amostragem weak-O, folds,
ponderação da loss, ordem das janelas, orçamento de épocas, batch size,
otimizador ou decodificação. A medição de tempo usa relógio monotônico;
em CUDA, sincroniza nas fronteiras das épocas para cronometração.

## Progresso

O CLI `phase2_ner_a_full_train` agora aceita:

- `--progress auto` (padrão CLI): mostra tqdm se stderr for interativo
  e a dependência estiver disponível.
- `--progress on`: força as barras de progresso; requer tqdm.
- `--progress off`: desativa barras; o relatório temporal permanece.

As barras são encaminhadas a stderr, enquanto os eventos JSON
`training_prepared` e `epoch_completed` e o resumo final permanecem
em stdout. A barra de preparação conta documentos de treino (inclusive
aqueles sem janelas elegíveis); a barra de treinamento conta os passos
efetivamente completados do otimizador em toda a execução, mostrando
época, loss balanceada média da época até aquele passo, tempo decorrido,
velocidade e ETA **do treinamento**. A avaliação opcional tem barra
separada, por documento held-out concluído. Sua duração não é incluída
na estimativa da barra de treinamento.

O relatório contém `timings`, com duração da validação da fonte,
tokenizer/configuração de anotações, preparação dos targets, preparação
do modelo e otimizador, treinamento, avaliação held-out (se executada),
tempo total até o retorno do treinador e média por passo. Cada
`epoch_history` registra `epoch_elapsed_seconds` e
`seconds_per_optimizer_step`. As métricas por época e os tempos das
etapas são logados no MLflow local quando ele está habilitado. Sem
persistência de texto, IDs de acórdãos, predições ou checkpoint.

## Rodada subsequente sugerida

Não repetir o fold 0 apenas para medir o tempo. Após o smoke e o primeiro
treinamento completo do fold 0, manter exatamente os hiperparâmetros já
utilizados e executar o próximo fold para investigar a estabilidade do
protocolo (exploratória; não usar os resultados held-out para HPO).
Os folds já observados não devem ser apresentados como teste independente
ou gold, e a incompletude das anotações continua impedindo precisão e F1
certificados.

```powershell
git fetch origin
git switch feature/phase2-ner-a-training-progress
git pull --ff-only origin feature/phase2-ner-a-training-progress
python -m pytest -q

# Somente se tqdm ainda não estiver presente:
python -m pip install -e ".[training-progress]"

$device = python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
python -m legal_nlp.modeling.phase2_ner_a_full_train `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --output "data/processed/ner01_phase2_fold1_balanced_full_e3.json" `
  --experiment NER01 --encoder bertimbau `
  --held-out-fold 1 --epochs 3 --batch-size 2 `
  --pseudo-o-per-window 16 --weak-o-weight 0.25 `
  --acknowledge-weak-o `
  --device $device --evaluate-held-out --mlflow --progress on
```

Usar novo nome de saída para cada fold; manter os parâmetros para uma
comparação exploratória consistente. Nenhuma revisão manual de anotações,
nenhum merge e nenhuma alteração no snapshot de origem.
