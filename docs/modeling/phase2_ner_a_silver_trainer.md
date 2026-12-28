# Ramo A — smoke de treinamento real exploratório (NER01/NER02)

O primeiro treinamento sobre dados reais restringe-se aos **35 acórdãos da Fase 2**, sempre com um dos cinco folds do contrato A/B preservado como **não utilizado no treino**. A execução é apenas uma prova funcional de atualização de pesos em no máximo oito janelas. **Não se calcula F1, nem se salva modelo nesta versão.**

A fonte original permanece `provisional_positive_inventory`, com `training_ready=false`, sem aprovação gold e sem cobertura negativa. O snapshot original **nunca é alterado**.

## Supervisão

- Por padrão, a loss recebe **apenas tags positivas B/I/L/U** de spans geométrica e estritamente representáveis; todas as posições restantes são `-100`. O modelo não aprende a classe `O` nesse modo. A loss reduzida pode existir e ser finita, mas não representa um baseline NER útil para comparação de qualidade.
- Os spans positivos envolvidos nas sobreposições permanecem no inventário de origem e seus subtokens são protegidos. A cabeça BILOU plana não os recebe como targets simultâneos.
- A opção de `O` heurístico existe **somente** quando o usuário a habilita explicitamente: ela pode produzir falsos negativos porque as anotações são incompletas. Há uma margem protetora de três subtokens ao redor **de todos os positivos conhecidos**, incluindo os não projetáveis. O limite máximo é 64 subtokens `O` por janela, configurável.
- Janelas sem ao menos uma tag positiva nunca entram no treino, mesmo quando contêm `O` heurístico. Tokens de contexto duplicados nunca são supervisionados duas vezes.
- A loss em `O` heurístico está sujeita a ruído; qualquer comparação posterior deverá aplicar o mesmo protocolo e reportar sensibilidade ao hiperparâmetro de pseudo-negativos.

## Execução local

```powershell
git fetch origin
git switch feature/phase2-ner-a-silver-trainer
git pull --ff-only origin feature/phase2-ner-a-silver-trainer

python -m pytest -q

# Default: positivo apenas, sem pseudonegativos
python -m legal_nlp.modeling.phase2_ner_a_train `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --output "data/processed/ner01_phase2_fold0_positive_only_smoke.json" `
  --experiment NER01 --encoder bertimbau `
  --held-out-fold 0 --max-train-windows 8
```

Exemplo **alternativo e conscientemente ruidoso**, apenas se o objetivo
for verificar atualização de pesos com pseudo-`O`:

```powershell
python -m legal_nlp.modeling.phase2_ner_a_train `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --output "data/processed/ner01_phase2_fold0_weak_o_smoke.json" `
  --experiment NER01 --encoder bertimbau `
  --held-out-fold 0 --max-train-windows 8 `
  --pseudo-o-per-window 16 --acknowledge-weak-o
```

Caso um checkpoint público não esteja integralmente no cache, usar
`--allow-download`. Em GPU NVIDIA compatível, usar `--device cuda`;
CPU é o padrão e pode ser lento com 512 subtokens.

Para NER02, mudar `--experiment NER02` e `--encoder` para
`robertalexpt`, `norberto`, `xlm_roberta` ou `moberto`.

**Não reutilizar arquivo de saída existente**: JSON fica apenas em
`data/processed` ignorado pelo Git. Nenhum texto, ID de documento,
checkpoint ajustado ou predição é gravado.

## Limitações e próximos incrementos

1. Treinamento limitado a uma época / oito janelas para verificar efetivamente forward/backward do encoder com targets derivados de positivos locais.
2. O fold de avaliação é deixado completamente fora da preparação dos targets de treino e fora da otimização; **não há avaliação neste incremento**. Os grupos por processo são candidatos e não garantem ausência total de leakage.
3. Para comparar encoders como experimento, implementar treinamento com orçamento equivalente, múltiplas sementes, avaliação de recall observado e thresholds fixados sem usar o fold de avaliação. A métrica oficial de F1 de NER não é estimável sem cobertura certificada.
4. O Ramo B do NER03 deve reutilizar exatamente os mesmos documentos e folds. GlobalPointer e Biaffine devem ser testados sobre os mesmos encoders; GLiNER mantém checkpoint/regime distintos. Com ausência de negativos, perdas por spans também exigem política fraca explícita.

**Não há exigência de revisão manual**, mas isto reduz as inferências metodológicas permitidas a um estudo silver exploratório.
