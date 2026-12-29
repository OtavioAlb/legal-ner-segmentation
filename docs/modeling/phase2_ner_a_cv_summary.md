# NER A — consolidação exploratória dos cinco folds

O agregador `legal_nlp.modeling.phase2_ner_a_cv_summary` recebe os
cinco **relatórios JSON completos** gerados por
`phase2_ner_a_full_train` e o contrato A/B original. Não realiza
novo treino/inferência, não modifica o snapshot nem transmite dados.
Os JSONs resumidos do console não contêm as métricas por label.

## Verificações

- Um único relatório completo por fold 0–4; mesma fonte (SHA do
  manifesto), configuração de treino, seed e inventário de labels.
- Documentos e positivos contabilizados conforme as atribuições do
  contrato; os cinco holdouts perfazem 35 documentos e 1.138 positivos.
- Todos os passos e épocas completados; consistência entre totais
  globais, por label, projeção plana e matches.
- Contabiliza tokens positivos utilizados em treino por label para
  identificar classes com suporte held-out mas sem target positivo
  de treino naquele fold (não confundir tokens com spans).
- Permite duração ausente nos relatórios anteriores à instrumentação
  tqdm; não inventa o tempo faltante.

## Saídas

- JSON consolidado com contagens, recall agregado conhecido e
  representável, média e desvio-padrão amostral entre os folds,
  métricas por fold, resumo por label e tempos medidos.
- CSV com as 54 labels efetivas, suporte conhecido/representável,
  matches, recall, cobertura, predições não adjudicadas e suporte de
  treino por fold. Recall de label sem suporte é nulo, não zero.

Não calcular precisão/F1 certificados ou inferir gold de anotações
incompletas. Predições sem match conhecido permanecem não adjudicadas.
O fold 0 foi consultado durante a definição do regime de treinamento;
esta rodada exploratória não constitui avaliação científica independente.
As ligações de processos continuam candidatas, não certificadas.

## Execução (PowerShell, sem retreinamento)

```powershell
git fetch origin
git switch feature/phase2-ner-a-cv-summary
git pull --ff-only origin feature/phase2-ner-a-cv-summary
python -m pytest -q

$reports = 0..4 | ForEach-Object {
    "data/processed/ner01_phase2_fold${_}_balanced_full_e3.json"
}

python -m legal_nlp.modeling.phase2_ner_a_cv_summary `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --reports $reports `
  --output "data/processed/ner01_phase2_balanced_e3_cv_summary.json" `
  --label-csv "data/processed/ner01_phase2_balanced_e3_cv_by_label.csv"
```

Os dois arquivos de saída são locais, com nomes novos, dentro de
`data/processed`. Estes resultados agregados podem ser utilizados para
identificar classes com baixo suporte, ausência de recuperação e
limitações de representabilidade. Não incluem texto, ID de documento
ou predição individual. Não reutilizar o holdout para selecionar
hiperparâmetros de uma avaliação pretensamente independente.
