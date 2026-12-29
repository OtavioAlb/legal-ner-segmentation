# Phase 2 — fundamentos do pipeline de experimentação Colab

Primeira etapa incremental do protocolo exploratório com cinco encoders,
duas arquiteturas e Optuna. Esta etapa NÃO executa Optuna, early stopping,
checkpoint/resume nem treinamento XLA. A matriz planejada tem 50 pares
arquitetura/encoder/fold externo; a escolha da validação interna é
determinística, usando o próximo fold externo (módulo 5). Os três folds
restantes formam o treino interno. O fold externo nunca integra a validação
interna. A nova divisão ainda não está ligada aos treinadores de orçamento
fixo: será usada no protocolo HPO posterior. O NER01 de três épocas e seus
relatórios anteriores são preservados.

## Pré-flight obrigatório antes de treinamento longo

O CLI verifica o contrato silver existente e as geometrias das duas
arquiteturas para os cinco encoders, mantendo os 35 acórdãos e os 1.138
positivos no denominador. Mede representabilidade, não recall de modelo.
Documentos bloqueados por offsets inválidos ou pela política estrita do
GlobalPointer são contabilizados, e os seus IDs e textos não são exportados.
A cobertura nos documentos que puderam ser processados e o limite inferior
sobre o inventário total são distintos. Não iniciar um treinamento longo
de combinação com geometria bloqueada até corrigir a adaptação e repetir
o pré-flight, sem revisão manual de anotações.

O GlobalPointer agora aceita `--encoder` (os cinco IDs canônicos);
o padrão continua BERTimbau. A extensão da interface não constitui
certificação de compatibilidade dos outros tokenizers.

## MLflow

O pré-flight registra obrigatoriamente um run por encoder, incluindo as
falhas de carregamento, no experimento `phase2_ner_colab_geometry_preflight`.
Os treinadores legados, quando executados com `--mlflow`, registram agora
contagens e recall observado por label, cobertura, predições não
adjudicadas, métricas globais, loss e tempos. Métricas nulas são omitidas.
Não registrar texto, IDs de acórdãos, predições individuais ou F1/precisão
não verificados. O banco SQLite local permanece
`data/processed/mlflow_ner_a.sqlite`; nenhum dado é publicado no GitHub.
A persistência entre sessões Colab será implementada no orquestrador.

## Execução local (PowerShell)

Usar ambiente virtual existente e a branch `feature/phase2-ner-colab-foundation`:

```powershell
git fetch origin
git switch feature/phase2-ner-colab-foundation
git pull --ff-only origin feature/phase2-ner-colab-foundation
python -m pytest -q

# Caso os extras ainda não estejam instalados:
python -m pip install -e ".[tokenization,experiment-tracking]"

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
python -m legal_nlp.modeling.phase2_ner_colab_preflight `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --allow-download `
  --output "data/processed/phase2_ner_colab_preflight_$stamp.json"
```

A opção `--allow-download` autoriza o download dos tokenizers públicos; não
envia os acórdãos para Hugging Face. Remova-a para usar apenas o cache local.
Não sobrescreva relatórios anteriores.

## Hardware

A detecção informa TPU anuncia/detectada no runtime atual, GPU CUDA e CPU.
A prioridade planejada é TPU > GPU > CPU. A disponibilidade depende do
runtime; o código não altera a alocação de TPU/GPU no Colab. Detectar TPU
não garante compatibilidade de treino; os treinadores existentes ainda
suportam apenas CPU/CUDA. Na sessão TPU, não iniciar automaticamente
um treinamento legado na CPU. O suporte XLA exige integração, ajuste de
formas/sincronizações, e smoke em hardware real.

## Próximas etapas

1. Verificar resultados de compatibilidade dos cinco tokenizers e resolver
   geometrias incompatíveis sem alterar os spans originais.
2. Construir backend de treinamento TPU/CUDA/CPU e smoke real.
3. Ligar a validação interna aos loops de treino, com early stopping e
   checkpoints privados.
4. Integrar Optuna e MLflow, persistência e retomada no Colab.
5. Executar a matriz completa de estudos e os cinco folds externos.

## Diagnóstico dos offsets brutos após pré-flight

Quando a política geométrica estrita bloquear um tokenizer, não confundir
cobertura indeterminada com recall zero. O diagnóstico abaixo contabiliza
offsets vazios, espaços, duplicatas, sobreposições, inversões e lacunas
de caracteres. Também testa uma geometria atômica conservadora: grupos
de tokens sobrepostos, sem descartar os tokens do input do encoder,
e exclusão de espaços e offsets vazios apenas como endpoints. Mede
possibilidade de representar o span original exatamente e caber na janela.
Não é um adaptador de treinamento validado; não altera anotações ou token IDs.

```powershell
git pull --ff-only origin feature/phase2-ner-colab-foundation
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
python -m legal_nlp.modeling.phase2_ner_offset_diagnostics `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --allow-download `
  --output "data/processed/phase2_ner_offset_diagnostics_$stamp.json"
```

O experimento MLflow `phase2_ner_raw_offset_diagnostics` recebe apenas
contagens agregadas e a fração de viabilidade geométrica por encoder.
Não iniciar HPO com base apenas nessa fração; ainda é preciso integrar e
validar a geometria no treinamento e na inferência, além de resolver os
testes relacionados ao isolamento do PyTorch.

## Política atômica integrada ao GlobalPointer

O diagnóstico real dos cinco tokenizers motivou `atomic_v1`, agora
a política padrão do NER03 e do pré-flight. Cada sequência bruta conserva
todos os token IDs e posições originais, incluindo offsets vazios e tokens
de espaços. A geometria agrupa offsets de comprimento positivo que se
sobrepõem, e só admite endpoints atômicos exatos, depois de excluir espaços
das extremidades da geometria. A enumeração comprimida usa posições
originais de início e fim; não cria pares cruzando lacunas não brancas.
A projeção e a avaliação usam a mesma regra, com propriedade da primeira
janela que contém o span completo. Anotações originais permanecem intactas.
Positivos sobrepostos e multilabel continuam independentes. Negativos
fracos protegem todos os positivos conhecidos e seus arredores.

Para repetir a política anterior estrita, usar `--geometry-policy strict_v1`
no NER03 ou `--span-geometry-policy strict_v1` no pré-flight. A política
geométrica é registrada no relatório e no MLflow. Nesse primeiro estágio, a política BILOU ainda era estrita e RoBERTaLexPT
bloqueava documentos. A próxima seção descreve a extensão atômica ao
BILOU. Não afirmar que a nova representação melhora o recall preditivo
antes de treinamento real.

Repetir o pré-flight com saída de nome novo e `--span-geometry-policy atomic_v1`
para conferir a paridade entre diagnóstico e adaptador real:

```powershell
git pull --ff-only origin feature/phase2-ner-colab-foundation
python -m pytest -q
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
python -m legal_nlp.modeling.phase2_ner_colab_preflight `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --span-geometry-policy atomic_v1 `
  --output "data/processed/phase2_ner_colab_atomic_preflight_$stamp.json"
```

O smoke Torch executa as mesmas verificações em um interpretador Python
novo para evitar contaminação da cache global do Dynamo entre testes.
O subprocesso não ignora falhas: erros no forward, loss, backward,
otimizador ou avaliação fazem o teste pai falhar. Não é uma correção
da instalação do PyTorch caso o erro ocorra também em processo novo.

## Política atômica no BILOU (NER01/NER02)

O pré-flight passou a aceitar `--token-geometry-policy atomic_v1` (padrão)
e `--span-geometry-policy atomic_v1` simultaneamente. BILOU usa os mesmos
átomos geométricos do GlobalPointer, mas continua uma representação plana.
Cada átomo tem uma única posição de tag, associada ao primeiro token bruto
que intersecta a sua região não branca. Todos os tokens brutos, inclusive
offsets vazios, espaços e subtokens redundantes, permanecem no input; os
demais não recebem supervisão nem são decodificados como entidades.
Atribuição e decodificação são feitas na mesma sequência de átomos, com
limites de caracteres exatos. Lacunas não brancas separam a decodificação.
Positivos sobrepostos continuam excluídos da projeção plana; qualquer
átomo intersectando um positivo conhecido é protegido de O fraco, mesmo
se o positivo não puder ser projetado. Não há edição de anotações.

O treinador completo legado ainda usa `strict_v1` por padrão. Para a
nova política, selecionar explicitamente `--token-geometry-policy atomic_v1`
em `phase2_ner_a_full_train`. A geometria fica registrada nos parâmetros
do MLflow e no JSON. Os relatórios atômicos usam schema v2; o agregador CV
legado v1 não os combina com os resultados de três épocas anteriores.
O pré-flight usa schema v3 e registra as duas políticas. Ainda falta
validar os cinco tokenizers reais no BILOU, o treinamento com Torch e a
execução Colab com Optuna e aceleração. O pré-flight não altera
`training_ready=false` nem certifica precisão/F1.

```powershell
git pull --ff-only origin feature/phase2-ner-colab-foundation
python -m pytest -q
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
python -m legal_nlp.modeling.phase2_ner_colab_preflight `
  --snapshot "data/processed/provisional_2026_12_28" `
  --contract "data/processed/phase2_ner_ab_silver_contract_v1.json" `
  --span-geometry-policy atomic_v1 `
  --token-geometry-policy atomic_v1 `
  --output "data/processed/phase2_ner_colab_dual_atomic_preflight_$stamp.json"
```

## Backend de execução e smoke sintético

A geometria real foi confirmada para os 35 documentos e as duas
arquiteturas em todos os cinco encoders. A nova camada de execução é
`phase2_ner_accelerator`. Em modo automático, prioridade TPU > CUDA > CPU
no runtime disponível; não aloca nem troca o tipo de hardware do Colab.
Se a sessão anuncia TPU e a inicialização falha, o processo termina
explicitamente: não inicia treino na CPU por engano.

O backend nativo TorchTPU (`torch_tpu`) é preferido para novas
instalações, conforme as documentações oficiais do
[PyTorch](https://docs.pytorch.org/get-started/additional-platforms/) e
[Google Cloud](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu).
O PyTorch/XLA foi descontinuado; o adaptador XLA (API 2.8 ou posterior)
permanece para runtimes antigos que já o utilizam. A escolha explícita
`--tpu-backend torch_tpu` ou `--tpu-backend xla` evita misturar ambos
no mesmo processo; em modo automático, XLA é tentado somente se o
pacote nativo estiver ausente. Instalação nativa quebrada não é mascarada
por fallback. Não instalar dependências TPU no ambiente Windows/CUDA.
A implementação usa um dispositivo por processo, sem SPMD nem
treinamento distribuído; a eficiência e o suporte a operações reais
precisam ser medidos nas sessões Colab.

Os loops de treino BILOU e GlobalPointer aceitam o runtime e um
deslocamento de época sem modificar as CLIs antigas. Para TPU, o
comprimento e a dimensão de batch são fixos, com filas fictícias
sem supervisão. A loss esparsa do GlobalPointer usa máscaras de
pares fictícios; o denominador é o número de positivos/negativos
reais. A inferência de spans usa blocos preenchidos e remove os
pares fictícios antes de contar predições. As janelas e os textos
originais não são alterados. Por enquanto, usa-se precisão padrão
FP32; não habilitar AMP ou compilações opcionais antes do smoke
e do benchmark real. Não há descarte de último batch.

O CLI `phase2_ner_runtime_smoke` utiliza BERTs pequenos inicializados
aleatoriamente, quatro documentos sintéticos, duas labels, uma época,
um batch final incompleto, e os caminhos reais de projeção, loss,
backward, AdamW e avaliação completa de cada arquitetura. Verifica
explicitamente a alteração finita de parâmetros do head em ambas.
Não baixa checkpoints, não lê dados privados e não salva modelos.
O MLflow é obrigatório (experimento `phase2_ner_runtime_smoke`),
com parâmetros, ambiente, contagens, tempos e métricas agregadas.
O comando abaixo exercita também o caminho de formas fixas na CPU:

```powershell
git pull --ff-only origin feature/phase2-ner-colab-foundation
python -m pytest -q
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
python -m legal_nlp.modeling.phase2_ner_runtime_smoke `
  --runtime cpu `
  --exercise-fixed-shapes `
  --output "data/processed/phase2_ner_runtime_smoke_cpu_$stamp.json"
```

Na sessão Colab com GPU ou TPU, executar o mesmo módulo com
`--runtime cuda` ou `--runtime tpu` (respectivamente), sem a opção
`--exercise-fixed-shapes`, com nome de saída novo e prefixo
correspondente. Para runtime TPU novo consultar instrução de instalação
do PyTorch nativo na página oficial; não misturar versões incompatíveis
do torch e do plugin. O resultado identifica backend, dispositivo e
versões reais. Smoke sintético bem-sucedido não certifica capacidade de
treinar os cinco encoders reais, estabilidade de sessões, convergência
ou desempenho científico. O protocolo original continua silver,
`training_ready=false`. Checkpoints, Optuna, divisão interna ligada aos
loops e persistência/retomada Colab ainda são etapas posteriores.
