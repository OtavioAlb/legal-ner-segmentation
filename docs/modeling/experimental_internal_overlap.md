# Experimento: projeção BILOU com sobreposição interna de offsets

## Motivação

No diagnóstico de 60 acórdãos, o alinhamento estrito identificou rejeições por
`token_offset_overlap` para RoBERTaLexPT, NorBERTo, XLM-R e moBERTo. Os
**4.072 casos** somados entre os encoders foram recuperáveis por uma sondagem
que constrói tags BILOU sintéticas a partir dos limites gold conhecidos.
Isso mede *recuperabilidade geométrica condicionada às anotações de entrada*,
não desempenho do modelo, ausência de ambiguidades em inferência nem
adequação de um target supervisionado.

Potenciais coberturas individuais, incluindo os casos que passaram pela
sondagem: NorBERTo NER 96,86%, SEG 81,13%; moBERTo NER 98,66%, SEG 83,07%;
RoBERTaLexPT NER 88,94%, SEG 73,35% (quatro documentos sem tokenizar);
XLM-R NER 94,86%, SEG 75,94%. Não comparar as taxas de RoBERTaLexPT sem
considerar documentos faltantes.

## Política experimental

- `project_bilou(...)` **continua estrito por padrão**.
- Passar `allow_internal_token_overlaps=True` permite **apenas sobreposição
  de tokens dentro de um mesmo span**. A implementação preserva checks de
  início/fim, prefixos em branco, offset dentro do documento, task/label,
  conflitos entre regiões e proibição de sobreposições ou aninhamentos gold.
- Preferir `project_bilou_exact_boundary_probe(text, document, task, spans)`
  para diagnóstico. Essa função aplica o opt-in, exige o texto original
  (checksum SHA-256), reconstrói documento-global via decoder e **rejeita**
  qualquer divergência da sequência exata de spans.
- Se um token cobrir duas regiões diferentes, a validação falha.
- A função apenas produz tags **efêmeras para testes geométricos**. Não
  serializar essas tags como targets de treino, não marcar tokens não anotados
  como negativos verdadeiros e não promover `consolidated` a gold.

## Limitações

Uma reconstrução exata de offsets não implica representação semântica sem
ambiguidade. Em especial, tokenizadores que sobrepõem caracteres em subtokens
podem duplicar informação sem exigir deslocamento da fronteira externa.
Diferenciar esse efeito de um defeito real do tokenizer exige análise do
padrão dos offsets e dos tokens com material sintético, sem revelar conteúdo
dos acórdãos.

A abordagem não resolve os 771 registros pendentes, a quarentena, as
dificuldades de RoBERTaLexPT em quatro documentos, as divergências entre
avaliadores nem sobreposições estruturais de seções. Não substitui SEG02/SEG03.

## Verificação local

```powershell
git fetch origin
git switch experiment/bilou-boundary-exact-overlap
git pull --ff-only
python -m pytest tests/unit/test_experimental_overlap_alignment.py -v
python -m pytest -q
```

O experimento está deliberadamente fora da API de treinamento. Um eventual
benchmark supervisionado precisará de um contrato gold e splits aprovados.
