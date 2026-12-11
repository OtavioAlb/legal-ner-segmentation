# Auditoria determinística da coerência interna de checkbox — Fase 2

A rotina `legal_nlp.phase2_checkbox_consistency` recebe **dois exports atuais** do
Label Studio (projetos 11 e 17), sem consultar snapshots anteriores ou planilhas
históricas. O ponto de comparação é a `prediction.result` de cada tarefa,
preservada no próprio export. Os documentos são associados por `data.idacordao`;
cada região original é identificada por `(project, idacordao, region_id)`.

## Execução local (PowerShell)

Salve os arquivos **somente** em `data/raw/phase_2/`, fora do controle de versão.
Na branch `audit/phase2-current-checkbox-consistency`, execute:

```powershell
python -m legal_nlp.phase2_checkbox_consistency `
  --project-11 "data/raw/phase_2/project-11-at-2026-12-11-13-59-9369f886.json" `
  --project-17 "data/raw/phase_2/project-17-at-2026-12-11-13-59-12deb7bd.json" `
  --output "data/processed/phase2_checkbox_current_2026_12_11"
```

Saídas locais: `summary.json` (contagens, SHA-256, cobertura e regras),
`inconsistencies.csv` (identificadores + evidência da mudança) e
`exceptions.csv` (novas regiões, regiões desaparecidas, checkboxes ausentes
e offsets inválidos). Os CSVs não carregam texto de acórdãos nem observações,
mas contêm identificadores e **não devem ser publicados**.

## As três regras, sem inferência

1. `Incorreto` + label atual igual à label original.
2. `Limite impreciso` + limites `start/end` atuais iguais aos originais.
3. `Certo` + label atual diferente da original.

A avaliação tem precedência pela identidade `region_id`, nunca apenas por
`start/end` ou texto. Uma região excluída não é considerada corrigida:
vai para `original_region_missing`. Regiões criadas pelos avaliadores são
separadas em `new_region_no_original_prediction`. Falta de checkbox não é
discordância explícita. Se os offsets estiverem inválidos, a exceção é
registrada, mas uma regra exclusivamente de label continua verificável.

Atribuição: `completed_by=10, updated_by=3` é
**Teresa (substituição por Tiago)**; `completed_by=3, updated_by=3`
é **Tiago**. Outros grupos usam o autor original da avaliação.

## Semântica do resultado

O relatório mede **inconsistência interna de uma avaliação em relação à
prediction original**, não acordo entre os dois avaliadores, não aprovação
semântica e não adjudicação. `training_ready=false`; nada é promovido a
`gold`. O processamento é read-only; nenhum JSON de entrada é modificado.

A contagem de exceções é uma contagem de *registros de exceção*, não
necessariamente de regiões mutuamente exclusivas: uma região com offsets
inválidos pode também ser identificada por uma regra baseada em label.
