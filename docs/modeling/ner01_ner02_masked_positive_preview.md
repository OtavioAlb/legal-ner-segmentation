# NER01 e NER02 — prévia de supervisão positiva mascarada

O inventário canônico contém 3.174 spans NER (Fase 1 = 2.036;
Fase 2 = 1.138), com 1.422 spans participantes de 1.518 pares de
sobreposição. Em BERTimbau, a auditoria geométrica conservadora encontrou
1.738 candidatos isolados, com limites alinhados e contidos numa janela:
652 na Fase 1 e 1.086 na Fase 2. **Isso não é autorização para treino.**

A nova CLI `ner01_ner02_masked_preview` constrói uma **prévia efêmera**
de tags BILOU positivas e de uma máscara de ignorados, sem gravar targets
nem dados identificáveis. Cada token não certificado recebe `-100`
(`ignore_index`); nenhum token recebe `O` como alvo de aprendizado.

## Regras conservadoras

- O preflight revalida o manifesto do snapshot e todos os seus SHA-256.
- Cada anotação NER permanece no inventário; pares sobrepostos são excluídos
  **apenas da projeção plana provisória**, nunca da fonte.
- Positivos isolados precisam de alinhamento exato, conter-se integralmente
  em uma janela e passar projeção BILOU seguida de decodificação idêntica
  em offsets de caracteres.
- Projeções que disputam um mesmo subtoken são ambas descartadas da
  **prévia**, preservando os positivos originais para arquiteturas de spans.
- Tokens desconhecidos (incluindo posições não anotadas), especiais e
  duplicações de contexto da janela mantêm máscara `-100`. A máscara
  de *ownership* de janela é independente da cobertura de supervisão.
- A CLI emite apenas contagens agregadas por fase e label. Não salva
  tokens, textos, offsets, IDs de acórdão, masks ou pesos.

## Executar localmente (PowerShell)

```powershell
git fetch origin
git switch feature/ner01-ner02-masked-positive-preview
git pull --ff-only origin feature/ner01-ner02-masked-positive-preview

python -m pytest -q

python -m legal_nlp.modeling.ner01_ner02_masked_preview `
  --snapshot "data/processed/provisional_2026_12_28" `
  --output "data/processed/ner01_bertimbau_masked_preview_v1.json" `
  --encoder bertimbau `
  --checkpoint "neuralmind/bert-base-portuguese-cased" `
  --max-length 512 `
  --stride 128
```

O tokenizer já pode estar em cache. `--allow-download` é opcional,
apenas para obter arquivos públicos ausentes.

## Limitações que permanecem

1. **Sem negativos certificados:** uma loss somente sobre positivos pode
   divergir ou produzir predições espúrias; não serve como benchmark.
2. **Sem splits por processo judicial verificado:** train/dev/test permanecem
   bloqueados para evitar vazamento.
3. **BILOU plano não preserva os 1.422 positivos que participam de
   sobreposições:** os candidatos reportados são um teto conservador e
   podem diminuir após round-trip e conflitos no nível dos subtokens.
4. **Aprovação formal do gold ainda ausente:** a Fase 2 adjudicada tem
   melhor compatibilidade geométrica, mas adjudicação de spans não
   comprova cobertura integral do documento.
5. **Ainda não é uma interface de treinamento:** não escrever
   `labels` na API Transformers, salvar estados ou iniciar
   `optimizer.step` a partir deste inventário.

Próximas etapas dependem de um protocolo aprovado para cobertura,
negativos e grupos por processo. NER01/02 poderão comparar os cinco
encoders sob as mesmas condições; somente então NER03 implementará
GlobalPointer, Biaffine e GLiNER.
