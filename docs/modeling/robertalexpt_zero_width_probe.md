# Contrafactual: offsets vazios no RoBERTaLexPT

Os 60 documentos geraram 4 rejeições na tokenização integral do RoBERTaLexPT:
**19 tokens** com offsets vazios (`start == end`), distribuídos pelos
4 documentos, sem outras classes de anomalia reportadas.

O módulo `robertalexpt_zero_width_probe` faz uma verificação diagnóstica
**somente leitura**. A sequência original de tokens **não é modificada**.
Para os documentos rejeitados por offsets, constrói uma cópia temporária
contendo apenas os tokens com offsets positivos e testa se cada span
`consolidated` ou `pending_review` pode ser reconstruído exatamente
a partir dessa geometria.

Isso **não é uma correção do tokenizer nem uma política de treinamento**:
a visão temporária não pode ser usada para gerar targets, remover tokens,
produzir verdadeiros negativos `O`, salvar predições ou alterar o gold.

## Execução local (PowerShell)

```powershell
git fetch origin
git switch diagnostic/robertalexpt-document-tokenization-failures
git pull --ff-only
python -m pytest -q

python -m legal_nlp.modeling.robertalexpt_zero_width_probe `
  --snapshot "data/processed/diagnostic_2026_11_16_quarantine" `
  --output "data/processed/robertalexpt_zero_width_geometry_probe_v1.json"
```

Nunca sobrescreva relatórios existentes; se v1 existir, use v2.

O relatório só inclui contagens agregadas de documentos e de spans por
tarefa/status, veredito de reconstrução exata, checksums e avisos.
Nenhum ID, texto, offset, token ID ou exceção privada é serializado.

## Cuidados de interpretação

- Recuperabilidade individual não demonstra projetabilidade global BILOU
  quando spans se sobrepõem ou aninham.
- Ignorar posições vazias numa visão temporária não prova que descartá-las
  seja seguro numa entrada real do encoder.
- O algoritmo de alinhamento estrito e o caminho de treinamento ficam
  inalterados.
- Ainda é necessário validar janelas, máscaras, decoder e impacto do
  tratamento de tokens vazios em testes sintéticos e no corpus adjudicado.

## Resultado da sondagem inicial e detalhamento v2

Na primeira execução real da sonda, os quatro documentos com 19
offsets vazios permitiram 278/304 reconstruções individuais exatas:
NER 215/223, SEG 63/81. Restam 26 anotações individualmente não
representáveis (8 NER, 18 SEG). A saída v1 não distinguia as causas.

A versão **v2** apresenta `span_failure_reasons_by_task_and_status`,
com categorias fixas do alinhador (por exemplo `start_boundary`,
`end_boundary`, `leading_whitespace`, `token_crosses_boundary`,
`no_token_coverage`, `decoder_rejection`). As contagens são agrupadas
por tarefa e status; nenhum trecho ou identificador é exportado.

```powershell
python -m legal_nlp.modeling.robertalexpt_zero_width_probe `
  --snapshot "data/processed/diagnostic_2026_11_16_quarantine" `
  --output "data/processed/robertalexpt_zero_width_geometry_probe_v2.json"
```

Esta classificação só decide a natureza das incompatibilidades
remanescentes. Não autoriza aceitar as 278 regiões para treinamento
nem tratar os tokens vazios como verdadeiros negativos.

## Prova de conceito com IDs e índices intactos

O módulo adicional `zero_width_token_map.py` mantém um objeto
`original` com **todos** os token IDs e offsets retornados pelo fast
tokenizer, incluindo intervalos vazios. Uma segunda visão, `positive`,
permite apenas a checagem geométrica, enquanto
`positive_to_original` registra o mapeamento aos índices globais.
A sequência original nunca é reordenada.

Os tokens vazios aparecem como `None` em
`lift_diagnostic_tags`: são **posições sem supervisão**, não rótulos
negativos `O`. O round-trip exato na visão geométrica é obrigatório e
falha quando o span não preserva os limites da anotação original.

Essas funções são intencionalmente diagnósticas, não uma API de
preparação para treinamento. Ainda seria necessário desenhar e testar
uma máscara de loss em janelas reais, validar o comportamento do
encoder com os IDs originais, e exigir gold adjudicado antes de
qualquer treino.

## Validação de janelas com a sequência original

O protótipo `window_zero_width_geometry_probe` aplica
`encode_windows` **à sequência original integral**, incluindo os tokens
com offsets vazios. O comprimento de cada janela respeita
`max_length`, descontados os tokens especiais, e o stride preserva o
contexto. São conferidos IDs globais e propriedade única da posição
original para impedir supervisão duplicada nas sobreposições.

O campo `valid_geometry_ownership_mask` marca apenas tokens de largura
positiva cuja janela é proprietária do índice global. O campo
`explicit_positive_span_probe_mask` restringe essa geometria aos
tokens **positivamente marcados** no oráculo experimental, sem converter
regiões não anotadas em negativos.

ATENÇÃO: `PreparedWindow.loss_mask` é um mecanismo de *ownership*,
não um `loss_mask` pronto para treinamento. As máscaras produzidas por
este módulo são diagnósticas e não são integradas à API de treino.
Os testes não carregam modelos nem executam backpropagation.
