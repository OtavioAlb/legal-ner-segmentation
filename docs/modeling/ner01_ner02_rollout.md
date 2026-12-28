# NER01 → NER02 → NER03: sequência de implementação

**Estado:** planejamento e smoke tests sintéticos. Não há permissão para
treinamento supervisionado sobre o inventário provisório de acórdãos.

## Experimentos NER01 e NER02

| Experimento | Modelo | Encoder | Conjunto |
|---|---|---|---|
| NER01 | token classification BILOU | BERTimbau | Fixture sintética NER |
| NER02 | token classification BILOU | RoBERTaLexPT | A mesma fixture sintética |
| NER02 | token classification BILOU | NorBERTo | A mesma fixture sintética |
| NER02 | token classification BILOU | XLM-R | A mesma fixture sintética |
| NER02 | token classification BILOU | moBERTo | A mesma fixture sintética |

Nesta etapa, estendemos o **executor sintético**, não o treinamento real.
O protocolo real deverá separar supervisão positiva confiável de regiões
desconhecidas, evitar falsas negativas e preservar o inventário canônico.
O BILOU plano não representa simultaneamente spans NER aninhados ou
sobrepostos. Não recortar, escolher nem apagar automaticamente os positivos
para criar exemplos BILOU. Os scores sintéticos não são scores de benchmark
do TJSP.

## Verificar localmente

```powershell
git fetch origin
git switch feature/ner01-ner02-baseline-readiness
git pull --ff-only origin feature/ner01-ner02-baseline-readiness
python -m pytest -q
python -m pip install -e ".[synthetic-smoke]"

# Sem download do checkpoint: testar contratos e geometria de dados artificiais
python -m legal_nlp.modeling.synthetic_baseline --help

# Execute as configurações de forma independente. Cada saída deve ser nova.
python -m legal_nlp.modeling.synthetic_experiment_runner `
  --run-config "configs/synthetic_ner02_robertalexpt.v1.yaml" `
  --registry "configs/model_experiments.v1.json" `
  --output "data/processed/synthetic_ner02_robertalexpt_v1.json" `
  --allow-download
```

As configurações adicionais são
`configs/synthetic_ner02_norberto.v1.yaml`,
`configs/synthetic_ner02_xlm_roberta.v1.yaml` e
`configs/synthetic_ner02_moberto.v1.yaml`. Para checar a pipeline
sem qualquer download de pesos, alterar **apenas no arquivo privado copiado
em data/processed** a opção `mode: validate`; não atualizar a configuração
versionada para simular treinamento concluído.

**Atenção:** `--allow-download` baixa pesos públicos; não transmite textos
privados. O runner sintético pode ser pesado em CPU. Para ativar rastreamento
MLflow, instalar `.[experiment-tracking]`, manter backend SQLite sob
`data/processed` e registrar somente métricas artificiais.

## Requisitos para experimentos reais

1. Congelar o protocolo de supervisão parcial: posição não anotada é
   `unknown`, não `O`. Demonstrar quais negativos são certificados.
2. Criar vistas BILOU *não destrutivas*, com contabilidade explícita da
   representabilidade, janelas e spans que não recebem supervisão plana.
   Nunca declarar a perda de representabilidade como perda de positivos canônicos.
3. Validar agrupamento por número de processo e impedir leakage em
   treino/dev/test. Não usar automaticamente o primeiro processo citado
   no texto como chave de grupo.
4. Escolher labels avaliáveis com suporte e cobertura suficientes. Não usar
   F1 em acórdãos parcialmente anotados como benchmark gold.
5. Congelar seeds, budget de otimização e parâmetros comparáveis; comparar
   os cinco encoders com MLflow local, sem documentos/trechos nos logs.
6. Iniciar NER03 (GlobalPointer, Biaffine e GLiNER) somente após registrar
   a linha de base, aproveitando os diagnósticos existentes dos PRs #45–#48.

Não remover spans sobrepostos da fonte, não relabelar regiões
sem supervisão e não usar o executor sintético para corpora reais.
