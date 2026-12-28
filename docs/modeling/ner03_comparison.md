# NER03 — comparação de arquiteturas baseadas em spans

**Estado:** contrato experimental `design_only`, treinamento não autorizado.

## Objetivo

Comparar métodos que preservem os spans canônicos de NER e que não
descartem automaticamente entidades aninhadas, parcialmente sobrepostas ou
com a mesma geometria e classes diferentes. A referência atual é o
inventário provisório de 60 acórdãos, 3.174 spans NER e 54 labels efetivas,
incluindo 12 classes sem ocorrências. A Fase 2 preserva os positivos
consolidados por concordância ou avaliação cruzada, mesmo quando há
sobreposições geométricas. A ausência de uma região anotada **não prova**
que essa região seja negativa.

## Braços experimentais

| Braço | Arquitetura | Encoders | Papel |
|---|---|---|---|
| NER03-A | Efficient GlobalPointer | Top 2 da triagem NER01/02 | Modelo supervisionado de pares início/fim e classe |
| NER03-B | Biaffine Span Classifier | Mesmos top 2 | Alternativa supervisionada, controlando o encoder |
| NER03-C1 | GLiNER | Checkpoint pré-treinado próprio | Zero-shot / few-shot, **sem** reclassificar ausência como `O` |
| NER03-C2 | GLiNER | Mesmo checkpoint de C1 | Fine-tuning controlado, quando houver política de supervisão |

**Não declarar equivalência entre os quatro regimes.** C1 e C2 precisam de
métricas identificadas como transferência e fine-tuning; A e B formam a
comparação diretamente controlada de arquitetura. O NER04 continua reservado
para a hipótese de modelagem hierárquica.

## Protocolo de representabilidade obrigatório

Avaliar, por encoder e variante, a projeção de offsets canônicos para
subtokens, comprimento de spans, truncamento, janelas com comprimento
máximo de 512 tokens e sobreposição de 128, contiguidade, spans transversais
a janelas, capacidade de multirrótulo e recuperação exata de spans.

O GLiNER exige prova experimental por **versão de checkpoint e decodificador**
para as três geometrias de sobreposição: `nested`,
`partial_overlap` e `same_interval_different_label`. Configurações
nominais como `flat_ner=False` ou `multi_label=True` **não bastam**
para garantir o retorno de todas essas geometrias. Não converter
sobreposições impossíveis em um único span ou selecionar arbitrariamente
uma entidade como correta.

## Treinamento e avaliação

A seleção dos dois melhores encoders é específica de NER e deve utilizar
exatamente a mesma base/protocolo validado. No experimento principal,
registrar Precision, Recall, F1 de spans exatos, por label e estratificados
por geometria e comprimento. Além disso, relatar recall de
representabilidade, consumo de memória, latência e variância entre sementes.

**Bloqueadores em aberto:** grupos verificados por processo judicial;
particionamento seguro treino/validação/teste; cobertura para construção
de exemplos negativos confiáveis e avaliação; teste de decodificador do
GLiNER; análise de offsets/janelas para cada encoder; configuração final
de hiperparâmetros.

O objetivo é **começar pelo diagnóstico de representabilidade**, não
suspender toda a pesquisa até concluir a terceira revisão. Métodos
positivos/parcialmente supervisionados podem ser explorados em estudos
separados, sem apresentar desempenho como benchmark gold.

## Executar contrato local (apenas metadados)

Após gerar `modeling_preflight_2026_12_28_v2` com a branch de pré-flight
(PR #45), executar na nova branch:

```powershell
python -m legal_nlp.modeling.ner03_contracts `
  --preflight "data/processed/modeling_preflight_2026_12_28_v2/eligibility_report.json" `
  --registry "configs/model_experiments.v1.json" `
  --output "data/processed/modeling_preflight_2026_12_28_v2/ner03_comparison_contracts.json"
```

O arquivo de saída não contém textos nem regiões. O contrato confere
contagens e políticas; **não cria targets de treinamento** nem verifica
checkpoints baixados. Não reexecutar os antigos diagnósticos como se
fossem corpus gold.
