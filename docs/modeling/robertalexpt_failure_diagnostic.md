# Diagnóstico das quatro falhas de tokenização do RoBERTaLexPT

O benchmark inicial identificou 56/60 documentos tokenizados e quatro
falhas ao tentar tokenização integral com `eduagarcia/RoBERTaLexPT-base`.
Isso NÃO permite inferir se a causa é extensão do documento, conteúdo,
configuração do tokenizer ou limite interno da biblioteca.

Este módulo diagnostica **somente localmente**, sem alterar o tokenizer nem
converter fontes judiciais em exemplos de treinamento. A primeira execução
classificou as quatro falhas como `invalid_or_nonmonotonic_offsets`, mensagem
que combina diversos critérios do adaptador e não determina a causa específica.
A versão v2 executa uma segunda tokenização **apenas dos documentos que
falharam** para contar separadamente intervalos vazios, invertidos,
limites fora do documento e inícios não monotônicos.

## Executar no PowerShell

```powershell
git fetch origin
git switch diagnostic/robertalexpt-document-tokenization-failures
git pull --ff-only
python -m pytest -q

python -m legal_nlp.modeling.robertalexpt_failure_diagnostic `
  --snapshot "data/processed/diagnostic_2026_11_16_quarantine" `
  --output "data/processed/robertalexpt_tokenizer_failure_diagnostic_v2.json"
```

A análise usa o tokenizer fast em cache, sem baixar dados por padrão.
Para permitir download apenas do tokenizer, usar `--allow-download`.
Não carrega pesos do modelo.

## Saída

- Número agregado de documentos que passaram e falharam.
- Falhas agrupadas por categoria fixa, por exemplo
  `tokenizer_value_error`, `tokenizer_runtime_error` ou
  `invalid_or_nonmonotonic_offsets`.
- Frequências por fase, faixa de comprimento e resultado.
- `raw_offset_replay`: agregados de documentos afetados e ocorrências
  de offsets inválidos por categoria, incluindo `zero_length`,
  `inverted_interval`, `negative_start`, `negative_end`,
  `end_beyond_document` e `nonmonotonic_start`.
- Replays que falham novamente são contabilizados por classe fixa de erro.
  Não se registram posições, offsets originais nem mensagens de exceções.
- SHA-256 do manifesto e dos documentos usados.

**Não inclui** textos judiciais, nomes, identificadores de documentos,
offsets, token IDs ou mensagens de exceção que possam conter texto original.
O relatório é gravado apenas em `data/processed/`, sem sobrescrever.

## Interpretação e próximos passos

Se as falhas se concentrarem em documentos longos ou em
`tokenizer_value_error`, testar com dados sintéticos de tamanho comparável,
antes de considerar chunking. Uma tokenização em fragmentos NÃO é
automaticamente equivalente a uma tokenização integral; precisará preservar
os offsets globais, lidar com subtokens nas fronteiras e provar round-trip.

Contagens de anomalias podem se sobrepor no mesmo token. A categoria
`nonmonotonic_start` significa que o início diminuiu em relação ao anterior,
não que os limites de todas as anotações sejam incorretos. **Não remover nem
ordenar tokens automaticamente.** A análise não determina sozinha a causa
exata. O encoder permanece
no benchmark, com diagnóstico incompleto, até que as quatro falhas sejam
explicadas e a política de tokenização validada.
