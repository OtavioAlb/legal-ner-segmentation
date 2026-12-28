# NER01/NER02 — comprovação de cobertura NER e identidade do processo

**Objetivo:** estabelecer evidências humanas verificáveis para as duas
dependências do treinamento real. Não converter automaticamente o inventário
provisório em gold ou transformar lacunas de anotação em exemplos negativos.

O corpus tem 60 documentos, 3.174 positivos NER e 54 labels NER efetivas.
A Fase 2 apresenta mais spans geometricamente compatíveis com BILOU plano,
mas isso **não comprova cobertura exaustiva das 54 classes**. Em particular,
o protocolo de adjudicação de positivos não assegura, isoladamente, que
todas as demais ocorrências foram avaliadas.

## Como executar

Na branch `feature/ner01-ner02-coverage-process-evidence`:

```powershell
git fetch origin
git switch feature/ner01-ner02-coverage-process-evidence
git pull --ff-only origin feature/ner01-ner02-coverage-process-evidence

python -m pytest -q

python -m legal_nlp.modeling.ner01_ner02_review_evidence `
  --mode prepare `
  --snapshot "data/processed/provisional_2026_12_28" `
  --output "data/processed/ner01_ner02_human_review_v1"
```

O comando cria três arquivos **locais, privados e ignorados no Git**:

- `ner_coverage_review.jsonl`: uma linha por documento, tarefa NER,
  status inicial `pending`. `reviewed_labels` só pode conter nomes das
  54 labels efetivas, extraídas do snapshot.
- `process_identity_review.jsonl`: uma linha por documento, com candidato
  ao número de processo e diagnóstico de sua origem (cabeçalho, corpo,
  campo de entrada). Candidato **não é identidade validada**.
- `review_manifest.json`: informa o SHA-256 do snapshot e status inicial.

Antes de marcar `attested_complete`, um revisor deve examinar o documento
integral em relação a **todas as 54 classes NER**, documentar
`reviewer_identifier`, `evidence_reference`, `decision_rationale` e
preencher `reviewed_labels` com todas as labels. Marcar este status não
certifica automaticamente o gold: exige protocolo formal e controle de
qualidade independente. Usar `incomplete` ou `needs_review` quando necessário.

Para `process_identity_review.jsonl`, confirmar manualmente o processo
**principal** do acórdão e registrar evidência. Uma citação jurisprudencial
no relatório ou voto não comprova o processo principal. Somente preencher
`approved_primary_process_id` quando status for `verified` e a fonte
sustentar o identificador CNJ. Demais statuses mantêm o campo vazio.
Mesmo processos de identificador distinto podem demandar agrupamento
jurídico adicional antes de qualquer split.

Após a revisão manual, conferir consistência (não é aprovação automática):

```powershell
python -m legal_nlp.modeling.ner01_ner02_review_evidence `
  --mode check `
  --snapshot "data/processed/provisional_2026_12_28" `
  --coverage-review "data/processed/ner01_ner02_human_review_v1/ner_coverage_review.jsonl" `
  --process-review "data/processed/ner01_ner02_human_review_v1/process_identity_review.jsonl" `
  --output "data/processed/ner01_ner02_review_check_v1.json"
```

O JSON de saída **agrega somente status por fase**, documentos com
as duas atestações e quantos processos verificados agrupam mais de um
acórdão. Não expõe ID de documento/processo, nomes de revisores nem texto.
Não cria splits, labels `O`, aprova gold ou autoriza treinamento.

## Portões para execução supervisionada real

1. Revisão documentada dos intervalos de cobertura ou dos documentos
   completos, por tarefa e por classe, com verificação independente.
   Esta versão exige 54 classes para uma atestação de documento inteiro;
   **não certifica intervalos parciais**.
2. Aprovação formal de gold e política explícita de negativos: onde pode
   existir `O` e onde continua `unknown`. Os atuais 171.564
   subtokens desconhecidos no BERTimbau **não são negativos**.
3. Grupos por processo e outros vínculos relevantes verificados,
   sem leakage; só depois congelar train/dev/test.
4. Política de supervisão BILOU em face dos 1.422 positivos sobrepostos.
   Não eliminar automaticamente esses positivos do corpus.
5. Métricas document-global por span exato, por fase e classe,
   somente em regiões com cobertura certificada.

**Sem preenchimento de evidências, todos os 60 documentos permanecem
pendentes, e nenhum deles pode ser usado como conjunto gold.**
