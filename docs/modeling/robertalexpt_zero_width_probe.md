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
