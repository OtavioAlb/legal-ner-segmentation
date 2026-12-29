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
