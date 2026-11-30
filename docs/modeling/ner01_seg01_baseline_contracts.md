# Preparação dos baselines NER01 e SEG01

Esta etapa **não treina** modelos e **não cria** datasets supervisionados.
O objetivo é registrar os contratos executáveis dos experimentos que serão
habilitados somente depois da aprovação do corpus gold e dos splits por processo.

| Experimento | Tarefa | Encoder(es) | Representação |
| --- | --- | --- | --- |
| NER01 | NER | BERTimbau | Classificação token-level BILOU |
| SEG01 | SEG | BERTimbau, RoBERTaLexPT, NorBERTo, XLM-R, moBERTo | Classificação token-level BILOU |

Os dois trabalhos usam offsets originais `[start,end)`, com tokenização
global e janelas de 512 tokens, stride de 128. A comparação científica deve
reportar micro/macro e métricas por label **em spans reconstruídos**, não
somente acurácia por token. O protocolo de métricas detalhado ainda deve ser
congelado antes de qualquer treino.

## Reproduzir o planejamento com o snapshot diagnóstico

Primeiro gere (ou reuse) o relatório `modeling_dataset_preflight.v1`
vinculado ao mesmo registro de experimentos e snapshot. A integridade é
checada por SHA-256:

```powershell
python -m legal_nlp.modeling.dataset_preflight `
  --snapshot "data/processed/diagnostic_2026_11_16_quarantine" `
  --representability "data/processed/diagnostic_bilou_representability_v4.json" `
  --experiments "configs/model_experiments.v1.json" `
  --output "data/processed/baseline_preflight_v1.json"
```

O caminho `diagnostic_bilou_representability_v4.json` é um exemplo.
Use o **arquivo real existente** gerado pelo benchmark que possua o SHA
da configuração e do snapshot atuais. A CLI rejeitará artefatos desatualizados.

Depois, gere os contratos:

```powershell
python -m legal_nlp.modeling.baseline_contracts `
  --preflight "data/processed/baseline_preflight_v1.json" `
  --config "configs/model_experiments.v1.json" `
  --output "data/processed/baseline_execution_contracts_v1.json"
```

Todos os arquivos novos ficam em `data/processed/`, que é ignorado pelo
Git. Não é permitida a sobrescrita silenciosa de resultados anteriores.

## Condições para liberar treinamento (não cumpridas)

1. Corpus gold versionado e adjudicado, incluindo prova da completude
   das anotações por documento/tarefa.
2. Splits train/dev/test agrupados por processo judicial verificado, sem
   leakage e com protocolo explícito de amostragem.
3. Certificação dos rótulos negativos `O`: ausência de anotação numa
   região pendente **não** implica verdadeiro negativo.
4. Política para spans aninhados/sobrepostos e limites inexatos; não
   descartar silenciosamente 26 spans incompatíveis no RoBERTaLexPT.
5. Experimentos fixados com seeds, ambiente, versão de tokenizer,
   hiperparâmetros, avaliação por documento e registro de proveniência.

A técnica de máscara de offsets vazios do RoBERTaLexPT fica em módulo
experimental, sem habilitar treinamento. Os experimentos de segmentação
SEG02/SEG03 seguem como candidatos para seções longas e hierárquicas.

**O código de planejamento falha fechado:** mesmo com uma lista de
bloqueadores incompleta, a saída permanece `training_ready=false`
e `execution_allowed=false`. Não produz rótulos BILOU ou pesos.
