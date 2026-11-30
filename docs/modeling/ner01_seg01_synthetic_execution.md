# NER01 e SEG01: pipeline operacional exclusivamente sintético

Esta etapa implementa o fluxo de **preparação → projeção BILOU →
janelamento → validação global → avaliação exata por spans**. Um
`train-synthetic` opcional executa forward/backward de um modelo real
Hugging Face, mas **somente** com os três documentos sintéticos incorporados
no código. Não há argumento de caminho de dataset, leitura de acórdãos,
exportação de pesos nem promoção de gold.

## Contratos experimentais

| ID | Tarefa | Encoders aceitos |
| --- | --- | --- |
| NER01 | NER | BERTimbau |
| SEG01 | Segmentação | BERTimbau, RoBERTaLexPT, NorBERTo, XLM-R, moBERTo |

Os encoders são verificados contra `configs/model_experiments.v1.json`.
Apenas a validação **offline** usa um tokenizador sintético determinístico.
O treino sintético opt-in usa o checkpoint HF selecionado.

### 1. Validação offline (sem PyTorch nem rede)

```powershell
python -m pytest -q

python -m legal_nlp.modeling.synthetic_baseline `
  --experiment NER01 `
  --mode validate `
  --output "data/processed/ner01_synthetic_validation_v1.json"

python -m legal_nlp.modeling.synthetic_baseline `
  --experiment SEG01 `
  --mode validate `
  --output "data/processed/seg01_synthetic_validation_v1.json"
```

Os F1 iguais a 1 nessas validações são **round-trips de rótulos oráculo**
fornecidos em exemplos construídos artificialmente; **não** são scores de
nenhum modelo treinado. O relatório distingue claramente a validação
geométrica do treino.

### 2. Smoke test opcional com PyTorch + Transformers

É necessário instalar PyTorch (CPU/CUDA conforme ambiente) e
`transformers`, além de disponibilizar os checkpoints localmente, ou
autorizar explicitamente o download.

```powershell
python -m legal_nlp.modeling.synthetic_baseline `
  --experiment NER01 `
  --encoder bertimbau `
  --mode train-synthetic `
  --epochs 1 `
  --device cpu `
  --output "data/processed/ner01_hf_synthetic_smoke_v1.json"
```

Para SEG01, substituir `--experiment SEG01` e selecionar um encoder
registrado, como `--encoder robertalexpt`. O default é
`local_files_only=True`, sem rede. `--allow-download` autoriza download
dos artefatos públicos HF. O relatório não inclui textos nem salva pesos.

Este smoke usa `AutoModelForTokenClassification`, `AdamW`, gradientes,
mascara sobreposição de janelas via `loss_mask` e infere tags com Viterbi
BILOU global (não arredonda offsets). Predições sem alinhamento textual
continuam falhando explicitamente. Falhas de tokenização strict de um encoder
não são silenciosamente ajustadas: o código experimental de offsets vazios
continua isolado, fora dessa rota.

Apenas sintéticos têm anotação integral por construção. O `O` desses
sintéticos **não** pode ser extrapolado a acórdãos com revisão pendente.

## Métricas

`exact_span_scores` compara tuplas
`(document_id, label, start, end)` separadamente por tarefa.
Retorna TP/FP/FN, precisão, revocação e F1 micro, F1 macro e F1 por label.
Uma fronteira diferente é FP+FN, mesmo quando o texto e a classe se parecem.
Spans duplicados ou malformados são rejeitados.

## Restrições antes do treinamento científico

- Concluir novas regiões da Fase 2, adjudicar e certificar completude por
  tarefa/documento; anotações pendentes não produzem negativos.
- Resolver conflitos de geometria e definir política para sobreposição,
  hierarquia, espaços nas fronteiras e tokenizações incompatíveis.
- Fixar grupos por processo judicial e splits livres de vazamento.
- Aprovar dataset gold versionado, checksums, métricas e seeds.
- Implementar **outro** executor segregado, com aprovação explícita do gold,
  armazenamento de artefatos, logging/MLflow e treino/avaliação reais.

O presente módulo nunca aceita dataset real. Isso é intencional: ligar
diretamente um snapshot diagnóstico ao trainer seria metodologicamente
incorreto.

## 3. Configuração YAML e rastreamento MLflow opcional

Os arquivos `configs/synthetic_ner01.v1.yaml` e
`configs/synthetic_seg01.v1.yaml` têm esquema fechado:
`experiment`, `encoder`, `mode`, `training`, `window` e
`tracking`. O loader usa `yaml.safe_load` e rejeita campos novos,
caminhos de corpus, modos de treino real e endpoints remotos.
Somente `mode: validate` ou `mode: train-synthetic` é permitido.
O `batch_size` do smoke fica restrito a `1` (o loop atual ainda não
possui batching nem dynamic padding). São permitidas 1–3 épocas.

Instalação das dependências opcionais:

```powershell
python -m pip install -e ".[run-config]"
# Somente se quiser registrar as execuções no MLflow local:
python -m pip install -e ".[experiment-tracking]"
```

Executar NER01 e SEG01 com seus respectivos YAMLs:

```powershell
python -m legal_nlp.modeling.synthetic_experiment_runner `
  --run-config "configs/synthetic_ner01.v1.yaml" `
  --output "data/processed/ner01_yaml_synthetic_v1.json"

python -m legal_nlp.modeling.synthetic_experiment_runner `
  --run-config "configs/synthetic_seg01.v1.yaml" `
  --output "data/processed/seg01_yaml_synthetic_v1.json"
```

Para trocar para validação geométrica sem PyTorch, altere
`mode: train-synthetic` para `mode: validate` no YAML e use
outro nome de saída. Para executar com outro encoder permitido em
SEG01, altere `encoder` no arquivo YAML.

O runner registra loss média por época, configuração (seed, LR,
janelamento e hash SHA-256), quantidade de steps e F1 por spans no
JSON. O YAML parte de `tracking.enabled: false`. Para habilitar
MLflow, altere a opção para `true`, instale a dependência opcional
e defina `tracking.directory` sempre dentro de `data/processed/`
(ignorado pelo Git). O rastreamento usa **SQLite local** em
`tracking.directory/mlflow.db`, com URI `sqlite:///` construída a partir
do caminho absoluto e compatível com Windows e Linux; nenhum servidor
remoto é permitido. A inicialização do banco ocorre antes do treinamento:
erros de backend falham antes de carregar e treinar o Transformer. O MLflow registra somente parâmetros
controlados, médias de loss e métricas agregadas sintéticas;
não exporta textos, anotações, artefatos ou pesos.

O checkpoint público HF precisa estar no cache local, ou o download
deve ser autorizado de forma explícita com `--allow-download` em
`mode: train-synthetic`. Nenhuma dessas opções habilita treino real.

**Limites intencionais:** o código ainda não implementa treinamento
supervisionado por dataset real, early stopping, checkpointing, busca de
hiperparâmetros, GPUs distribuídas ou batching >1. Tais recursos devem
permanecer isolados até aprovação do gold e do protocolo científico.

### MLflow 3+: abrir a interface com o backend SQLite

O backend filesystem do MLflow pode estar em modo de manutenção e gerar
`MlflowException: The filesystem tracking backend ... maintenance mode`.
O runner usa SQLite em vez de habilitar `MLFLOW_ALLOW_FILE_STORE`.

```powershell
python -m mlflow ui --backend-store-uri "sqlite:///$(Join-Path (Resolve-Path 'data/processed/mlruns_synthetic').Path 'mlflow.db' | ForEach-Object { $_ -replace '\\','/' })"
```

Em caso de dificuldade com interpolação no PowerShell, a alternativa é:

```powershell
$db = (Join-Path (Resolve-Path "data/processed/mlruns_synthetic").Path "mlflow.db") -replace '\\', '/'
python -m mlflow ui --backend-store-uri "sqlite:///$db"
```

A interface fica normalmente em `http://127.0.0.1:5000`.
O diretório do YAML pode ter outro nome, mas a base sempre é
`mlflow.db` dentro dele. Não confunda essa base com os relatórios JSON
dos smoke tests.
