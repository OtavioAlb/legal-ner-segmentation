# NER01 / NER02: elegibilidade geométrica de positivos BILOU

Este diagnóstico dá continuidade aos **cinco smoke tests de treinamento sintético**
já concluídos pelo usuário: BERTimbau, RoBERTaLexPT, NorBERTo, XLM-R e moBERTo.
Todos carregaram modelos reais sobre apenas dois textos artificiais de treino;
F1 sintético igual a zero não é benchmark jurídico e não ordena encoders.

## Escopo

O inventário positivo local tem 3.174 spans NER em 60 acórdãos, sendo 2.036
na Fase 1 e 1.138 na Fase 2. A auditoria usa o mesmo preflight que verifica
hashes e proveniência do snapshot, os offsets globais reais de um tokenizer
rápido e janelas 512/stride 128. Produz apenas estatísticas agregadas por
classe e fase. **Não modifica o corpus, não monta labels O ou BILOU,
não treina modelo, não resolve conflitos e não escolhe subconjuntos de
anotações para treinamento.**

Para cada positivo:
- **Sobreposição:** participa de ao menos um dos 1.518 pares NER.
  Não o remover do gold para satisfazer a arquitetura plana.
- **Limites exatos:** span de caracteres representável pela tokenização
  *sem snap/correção* de offsets.
- **Cabe em uma janela:** um intervalo inteiro de subtokens aparece em ao
  menos uma janela. A tokenização global BILOU pode atravessar janelas:
  este é um critério **conservador**, não requisito universal de
  representabilidade quando usamos decodificação global.
- **Isolado, exato e dentro da janela:** condição necessária aproximada
  para um exemplo local sem colisão geométrica. Não suficiente para
  supervisão — negativos, cobertura, projeção round-trip e grupos por
  processo seguem pendentes.

### Executar localmente

Na branch `feature/ner01-ner02-positive-supervision-audit`:

```powershell
git fetch origin
git switch feature/ner01-ner02-positive-supervision-audit
git pull --ff-only origin feature/ner01-ner02-positive-supervision-audit

python -m pytest -q

python -m legal_nlp.modeling.ner01_ner02_positive_audit `
  --snapshot "data/processed/provisional_2026_12_28" `
  --output "data/processed/ner01_bertimbau_positive_geometry_v1.json" `
  --encoder bertimbau `
  --checkpoint "neuralmind/bert-base-portuguese-cased" `
  --max-length 512 --stride 128
```

O cache de tokenizer pode ser usado em modo offline. Em caso de checkpoint
ainda não presente, repetir com `--allow-download`, respeitando limites
do Hugging Face. A saída deve ter nome novo e ficar em `data/processed`
(ignorado no Git). **Não fazer commit de relatórios privados.**

Após BERTimbau, repetir com cada checkpoint de `configs/model_experiments.v1.json`
para RoBERTaLexPT, NorBERTo, XLM-R e moBERTo, mudando `--output` e
`--encoder` a cada execução.

## Próximas barreiras de engenharia

1. Validar a política de cobertura e supervisão parcial de cada família de
   labels; regiões não anotadas continuam **unknown**, não `O`.
2. Projetar uma estratégia explícita para positivos **não representáveis**
   em BILOU plano. Não escolher arbitrariamente rótulos concorrentes.
   Considerar multi-camada somente como ablação/arquitetura separada.
3. Validar identidade de processos para impedir leakage e fixar
   train/dev/test; nenhum split foi criado aqui.
4. Testar efetivamente round-trip de BILOU por checkpoint nos exemplos
   autorizados. `loss_mask` de janelas sobrepostas **não é** máscara de
   supervisão parcial.
5. Com gold/completude adequados, executar NER01 e NER02 em condições
   comparáveis com MLflow, mantendo F1 exato por span, label e fase.
6. Só então iniciar implementação dos decodificadores NER03 de
   GlobalPointer, Biaffine e GLiNER.

Os testes unitários deste incremento usam exclusivamente regiões e textos
artificiais.
