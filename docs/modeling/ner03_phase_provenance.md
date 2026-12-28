# NER03: auditoria de origem e visões por fase

**Status:** diagnóstico, somente leitura. Nenhuma ablação autoriza treinamento
ou alteração do corpus. O registro NER03-A/B/C1/C2 do PR #46 permanece intacto.

## Motivação empírica (inventário atual)

- 3.174 spans positivos NER: Fase 1 = 2.036, Fase 2 = 1.138.
- 1.518 pares geométricos sobrepostos, dentro do mesmo documento e tarefa:
  Fase 1 = 1.487; Fase 2 = 31.
- Relações Fase 1: nested = 1.378, partial_overlap = 67,
  same_interval_different_label = 42.
- Relações Fase 2: nested = 27, partial_overlap = 1,
  same_interval_different_label = 3.
- Harmonização histórica da Fase 1:
  `SEG_DECISAO_VOTO_VENCEDOR` → `ENT_DECISAO_VOTO_VENCEDOR` (151);
  `SEG_DECISAO_VOTO_VENCIDO` → `ENT_DECISAO_VOTO_VENCIDO` (27).
- Pares envolvendo os spans convertidos: 285 (157 com dois convertidos,
  128 com exatamente um convertido), 1.233 pares sem convertidos;
  todos permanecem como positivos canônicos.

**Contar pares não equivale a contar spans distintos**: um único trecho longo
pode originar dezenas de pares; as proporções por fase não podem ser tratadas
como taxas de erro. Sobreposição geométrica **não** desautoriza uma anotação
avaliada ou adjudicada. A auditoria não faz inferência semântica de erro.

## Visões diagnósticas controladas

| Identificador | Positivos NER | Fases | Uso |
|---|---:|---|---|
| NER03-ALL | 3.174 | 1+2 | Inventário integral, referência |
| NER03-F1 | 2.036 | 1 | Diagnóstico específico Fase 1 |
| NER03-F2 | 1.138 | 2 | Diagnóstico específico Fase 2 |
| NER03-NO-LEGACY-VOTE | 2.996 | 1+2 | Ablação *lógica* dos 178 spans com fonte SEG histórica |

A ablação apenas **define uma visão**, não apaga nem altera registros.
Spans ausentes da visão não são negativos. Se um span canônico tiver fontes
mistas (SEG convertida e ENT original), a ablação deve identificar essa
ambiguidade na análise de suporte da classe. Nenhuma das quatro visões equivale
a gold de avaliação nem pode gerar divisão de treino automaticamente.

### Critérios para comparar modelos futuramente

- GlobalPointer e Biaffine devem utilizar os mesmos encoders, splits e
  orçamento de otimização; GLiNER é um *checkpoint* independente, cujos regimes
  zero-shot e fine-tuning são comparações complementares.
- Primeiro o diagnóstico de representabilidade e decodificador; somente
  depois uma política de supervisão parcial com negativos certificados.
- Comparações entre F1 e F2 exigem reconhecer cobertura, suporte das
  classes e distribuições diferentes; não interpretar diferença de F1 como
  mérito da arquitetura sem protocolo equivalente.
- Fazer splits exclusivamente após verificar agrupamento por processo;
  **não congelar splits** por acórdão ou pelas fases separadamente.

## Executar localmente (PowerShell)

Na branch `feature/ner03-phase1-lineage-protocol`:

```powershell
python -m pytest -q

python -m legal_nlp.modeling.ner03_phase_provenance `
  --snapshot "data/processed/provisional_2026_12_28" `
  --output "data/processed/ner03_phase_provenance.json"
```

O arquivo JSON de saída contém somente contagens agregadas, classes, fases e
digest SHA-256 do manifesto; não inclui texto de acórdão, IDs de documentos,
nomes de revisores nem IDs de anotação. O arquivo de destino deve ser novo e
estar dentro de `data/processed` (ignorado no Git).

## Evidências a inspecionar

- `same_label_overlap_pairs`: quantos pares preservam a mesma classe.
- `phase1_shared_original_annotation_ids`: indício de fontes da mesma anotação
  original em spans lógicos distintos, **sem** concluir erro.
- `phase1_annotator_id_relationship`: coincidência ou diferença entre
  identificadores de anotadores nas fontes. Não revela identidade pessoal.
- `highest_overlaps_involving_single_region`: concentração de pares em um
  único span; importante para interpretar o número 1.487.
- `experimental_views`: totais esperados das quatro visões de pesquisa.

Análise adicional do revisor permanece necessária apenas se houver **nova
evidência concreta de inconsistência**, não como condição para preservar
as decisões consolidadas da Fase 2.
