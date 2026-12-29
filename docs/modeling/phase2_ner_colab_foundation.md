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

## HPO completo: protocolo v1 e execução retomável

O módulo `phase2_ner_hpo` usa as duas arquiteturas atômicas nos cinco
encoders registrados. Para cada fold externo, treina em três folds e
faz validação interna no fold seguinte (módulo cinco). O corpus entregue
ao ajuste de hiperparâmetros não inclui documentos nem anotações do fold
externo. O inventário silver permanece fixo e o pré-flight dual atômico
precisa ter o mesmo hash de manifesto. As revisões dos checkpoints
públicos HF são fixadas por SHA por encoder no grupo. Hash das fontes,
contrato, geometria, orçamento de época e política de seleção ficam
congelados no protocolo; mudanças requerem um grupo novo.

### Espaço e seleção

Optuna TPE, maximização da utilidade exploratória, sem pruner externo:
learning rate log-uniforme de 5e-6 a 5e-5; batch 1/2/4; stride
64/128/256; negativos fracos 8/16/32/64 por janela; peso 0.1/0.25/0.5/1.
GlobalPointer também busca limiar de 0.35 a 0.90 em passos de 0.05.
Max length e largura de span permanecem em 512. Orçamento padrão 40
épocas, validação interna a cada 2 épocas e na última, mínimo de 8
épocas antes de early stopping, paciência de 5 avaliações consecutivas
sem melhora (10 épocas entre validações). O melhor epoch pode ser
anterior ao último; empate favorece a época mais antiga. O refit reinicia
o checkpoint público e treina todos os quatro folds de treino por
exatamente o número selecionado de épocas, sem usar o fold externo em
early stopping. Ties entre trials favorecem o primeiro trial.

Utilidade = (0,75 recall micro observado + 0,25 recall macro sobre
labels com positivos conhecidos) × min(1, 3×positivos/número de
predições). Se não houver predições, o fator é 1. É uma penalização
soft por volume de saída excessivo, NÃO F1, precisão ou classificação
de predições não adjudicadas como falsos positivos. Métricas originais,
utilidade e seus componentes ficam separados no MLflow. A escolha
do fator 3 e pesos micro/macro é um hiperparâmetro metodológico
fixo deste protocolo exploratório, não uma propriedade dos dados.

### Persistência

Cada grupo privado em `data/processed/phase2_ner_hpo/<group>` possui
`optuna.sqlite`, `mlflow_ner_a.sqlite`, protocolo, revisões dos
modelos, resultados agregados por trial e refit, e um lock de escritor
único. Um trial RUNNING é retomado com seus hiperparâmetros originais e
identidade do mesmo run MLflow. Em cada validação, no final e ao atingir
o orçamento suave, salva-se um checkpoint CPU de parâmetros+otimizador
e estado de épocas, validado pelo hash de identidade. Uma perda súbita
de sessão pode exigir repetir épocas após o último checkpoint; o MLflow
pode conter registros de tentativa repetida para esses passos. A
semente depende da época, porém a execução em hardware diferente não
é bit a bit idêntica. O orçamento em minutos não interrompe uma época
no meio. `--recover-lock` só após confirmar que o escritor anterior
não existe; `--abandon-running` marca apenas um estudo explicitamente
selecionado como FAIL, sem apagar o checkpoint. Nunca remover o lock
de um processo ativo. Trials completos mantêm JSON e métricas, não
os pesos enormes do checkpoint. Os refits preservam pesos com
`--keep-final-model` (opcional; dezenas de GB para todo o grid).

Ao finalizar um grupo real, **todos os 50 estudos** precisam ter pelo
menos a quantidade solicitada de trials completos, nenhum RUNNING.
Um plano imutável congela os 50 vencedores antes de qualquer avaliação
externa; novos trials no grupo ficam proibidos. O consolidado de CV
usa exclusivamente os cinco refits completos por arquitetura/encoder.
Não mistura resultados antigos NER01 ou schemas anteriores.

O armazenamento persistente do notebook é um Drive **privado** montado,
com um escritor por vez. SQLite e operações de renomeação em Drive FUSE
não oferecem as mesmas garantias de um disco local; fazer backup
periódico do grupo em repouso e encerrar sessões de forma limpa. O
backend de checkpoints apenas lê seus próprios arquivos locais via
`torch.load(weights_only=True)`; não copiar pesos externos não confiáveis
para o grupo. A pasta e o banco precisam continuar no mesmo caminho
absoluto em cada sessão para o MLflow. Trocar TPU/GPU/CPU não muda o
nome do grupo. Não publicar dados, banco ou pesos no GitHub.

### Validar a integração real em CPU (sintético, sem dados privados)

```powershell
git pull --ff-only origin feature/phase2-ner-colab-foundation
python -m pip install -e ".[hpo]"
python -m pytest -q
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
python -m legal_nlp.modeling.phase2_ner_hpo `
  --synthetic-smoke --group "hpo_smoke_$stamp" --mode all `
  --runtime cpu --trials 2 --max-epochs 2 --min-epochs 1 `
  --eval-every 1 --patience 1
```

Esperado: dois estudos artificiais (BILOU e GlobalPointer), dois trials
por estudo, refit e avaliação artificial cada, bases Optuna/MLflow reais.
O mesmo group permite recuperar uma interrupção. Testes sem Torch
validam política, separação, lock, retomada de trial simulado, congelamento
e consolidação, mas não certificam a biblioteca Optuna ou atualização
de modelo real; o smoke acima é obrigatório antes da execução completa.

### Colab

Usar o notebook `notebooks/phase2_ner_colab_optuna.ipynb` da branch de
trabalho. Abrir/copy para o Drive privado, selecionar TPU (v5e-1/v6e-1),
GPU ou CPU no menu e configurar `RUNTIME` explicitamente. Em uma mudança de
hardware, excluir/desconectar a sessão anterior e conectar uma sessão nova.

Executar as etapas em ordem:

1. Confirmar o hardware antes de qualquer instalação (JAX em subprocesso
   para TPU; teste CUDA para GPU). Se a TPU não inicializar nesse ponto,
   tentar uma sessão nova ou GPU; não forçar variáveis de topologia.
2. Montar o Drive, clonar/atualizar a branch sem descartar alterações e
   preparar os inputs privados. A extração do ZIP normaliza separadores
   do Windows, recusa caminhos inseguros e arquivos divergentes e não
   reextrai quando os inputs já estão presentes.
3. Vincular `data/processed`, instalar as dependências HPO e validar o
   backend em subprocesso independente. Instalar TorchTPU somente na
   sessão TPU nativa, se ausente; XLA é alternativa explícita preexistente.
4. Executar o smoke sintético das duas arquiteturas na sessão atual.
   O relatório deve confirmar o acelerador escolhido, atualização dos
   parâmetros das duas arquiteturas e ID de execução MLflow. Não há
   fallback silencioso para CPU.
5. Depois de revisar o smoke, habilitar `START_HPO = True` e manter
   `PILOT = True` para testar BERTimbau, ambas as arquiteturas, fold 0,
   um trial total por estudo e orçamento inicial de 60 minutos. O piloto
   pertence ao mesmo grupo definitivo `phase2_ner_hpo_v1`, mantendo o
   máximo de 40 épocas, mínimo de 8, avaliação a cada 2 e paciência de 5
   avaliações. Depois do piloto, `PILOT = False` amplia a matriz para os
   cinco encoders e cinco folds, com quatro trials iniciais por estudo
   (aumentar a meta antes do congelamento).
6. Executar os mesmos estudos em novas sessões conforme as cotas.
   As 50 combinações podem ser distribuídas por subsets durante o tuning,
   mas `--mode finalize` requer todos os estudos completos com a meta
   definida e congela a matriz inteira antes da avaliação externa.
   Habilitar `START_SUMMARY` somente após haver resultados de refits e
   nenhum treino em andamento.

Manter o mesmo grupo, política de épocas e caminho privado do Drive ao
retomar. Não publicar saídas de execução do notebook no GitHub. Os testes
`tests/unit/test_phase2_ner_colab_notebook.py` verificam a estrutura limpa,
a extração, a rejeição de conflitos/caminhos inválidos e os bloqueios do
smoke/HPO sem necessitar de corpus ou hardware externo; não certificam TPU.

A conclusão usa `phase2_ner_hpo_summary` para métricas agregadas JSON e
MLflow dos pares encoder/arquitetura que completaram os cinco folds.
Representabilidade e smoke computacional não tornam os dados gold:
`training_ready=false`, precisão/F1 e falsos positivos verificados
permanecem indisponíveis.
