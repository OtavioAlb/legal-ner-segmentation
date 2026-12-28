# PR #45 — preflight do corpus provisório para modelagem

O módulo `legal_nlp.modeling.provisional_preflight` consome o inventário
positivo provisório produzido por `legal_nlp.datasets.provisional_corpus`.
Ele **não prepara datasets supervisionados**, não infere anotações negativas,
não define splits, não instancia tokenizadores e não acessa checkpoints.

## Executar localmente (PowerShell)

Na branch de desenvolvimento do PR, com a pasta privada já gerada:

```powershell
python -m pytest -q

python -m legal_nlp.modeling.provisional_preflight `
  --snapshot "data/processed/provisional_2026_12_28" `
  --output "data/processed/modeling_preflight_2026_12_28"
```

O comando rejeita diretórios de saída existentes, não modifica arquivos de
entrada e exige que as saídas estejam sob `data/processed/` (ignorada pelo
Git). Se o diretório já existir, escolha um novo sufixo de versão em vez de
sobrescrever dados. O relatório da CLI contém apenas metadados agregados.

## Arquivos resultantes (exclusivamente locais)

| Arquivo | Conteúdo |
| --- | --- |
| `eligibility_report.json` | Contagens e 120 pares documento×tarefa; não certifica treinamento |
| `process_linkage_report.csv` | Identificador de decisão, candidato de processo quando explícito, estado da evidência |
| `overlap_conflicts.jsonl` | Pares de spans sobrepostos **na mesma tarefa**, sem texto, sem autocorreção |
| `label_support_report.csv` | Suporte em documentos e spans por cada uma das 65 classes |
| `modeling_preflight_manifest.json` | Hashes dos arquivos de saída e checksum do manifesto do corpus |

Nenhum documento, trecho textual, anotação original ou arquivo de revisão
é copiado para o destino. O relatório de sobreposição contém identificadores,
rótulos e offsets que são **dados derivados sensíveis**: também não deve ser
publicado no GitHub.

## Contratos de segurança

1. Aceita somente `kind: provisional_positive_inventory` com
   `training_ready=false`, `splits_frozen=false`,
   `formal_gold_approval=false` e `unlabeled_policy=unknown_not_negative`.
2. Revalida todos os SHA-256 dos arquivos listados no manifesto, os
   checksums de texto de documentos, o alinhamento exato de spans, as
   60 decisões (25+35), 4.394 spans e 54 rótulos NER + 11 SEG.
3. O status `consolidated` significa somente **positivo consolidado no
   inventário**. Não comprova ausência de outros spans no entorno.
   Assim, todos os documentos/tarefas mantêm
   `coverage_certified=false`, `negative_O_certified=false` e
   `training_eligible=false` nesta etapa.
4. Sobreposições e relações de contenção permanecem intactas. O relatório
   marca conflitos estruturais que um BILOU plano não consegue representar
   simultaneamente; interseções entre NER e SEG são analisadas separadamente.
5. `process_id` em formato CNJ é somente **candidato não verificado**.
   `idacordao` não constitui prova de identidade processual; documentos
   sem processo explícito ficam `missing` ou `invalid_format`.
   Não há grupos aprovados, fold de treino ou conjunto de teste.
6. O relatório não produz targets BILOU nem classe `O` para regiões não
   anotadas. `loss_mask` de janelamento existente não substitui máscara
   de cobertura supervisionada, ainda a implementar.

## Limitações e próximos incrementos

- O preflight é propositalmente **conservador**: não libera nenhum
  documento/tarefa para treinamento ou avaliação convencional.
- Uma próxima etapa deverá verificar identificação processual a partir de
  fontes aprovadas, congelar grupos anti-vazamento e declarar regiões de
  cobertura supervisionada com proveniência rastreável.
- O diagnóstico específico de representabilidade dos cinco encoders ainda
  precisa de adaptação para este novo inventário; o módulo atual não afirma
  haver compatibilidade de spans com todos os modelos.
- O corte de 10 documentos é um **sinalizador de suporte**, não exclusão
  automática de classes raras ou sem exemplos. Nenhuma métrica de desempenho
  é calculada neste preflight.

A CLI falha de maneira explícita se a versão de corpus, hashes, geometria,
labels ou demais invariantes não forem compatíveis. Não publique os arquivos
privados em branches, issues ou artefatos públicos de CI.

## Diagnóstico incremental após a primeira execução real

A execução inicial do corpus `provisional_2026_12_28` confirmou 60 decisões,
4.394 spans, 2.427 spans envolvidos em interseções na mesma tarefa, 3.519
pares de interseção e 82 pares documento/tarefa afetados. Todos os 60
documentos estavam sem `process_id` explícito.

A partir desse resultado, o preflight agrega também as interseções por
tarefa e relação (`nested`, `partial_overlap` e
`same_interval_different_label`). Relações aninhadas podem ser válidas na
anotação, mas são incompatíveis com uma única sequência BILOU plana se
ocorrerem **dentro da mesma tarefa**. Esses valores são diagnósticos, não
quantidades de erros de revisão.

Na identificação processual, além do campo `process_id` explícito,
o módulo procura **apenas candidatos** no formato CNJ no próprio texto
local. Um único candidato nos primeiros 2.500 caracteres é classificado
como `header_unique_candidate_unverified`; múltiplos candidatos no
cabeçalho ficam ambíguos, e ocorrências somente no corpo não são
promovidas a processo principal. A expressão regular não verifica os
dígitos de controle do CNJ. Nenhum grupo de processo é aprovado
automaticamente.

Como o diretório anterior de saída é imutável, gerar uma nova versão:

```powershell
python -m legal_nlp.modeling.provisional_preflight `
  --snapshot "data/processed/provisional_2026_12_28" `
  --output "data/processed/modeling_preflight_2026_12_28_v2"
```

O campo `same_task_overlap_pairs_by_task_relation` no JSON permite
verificar quanto da sobreposição pertence a NER ou SEG antes de
escolher arquitetura e estratégia de supervisão parcial.
