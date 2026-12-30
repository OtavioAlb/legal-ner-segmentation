# BERTimbau — conventional optimizer pilot (silver)

Branch `feature/phase2-ner-bertimbau-hpo-extended`, notebook
`notebooks/phase2_ner_colab_optuna.ipynb`. Use real group
`phase2_ner_hpo_bertimbau_extended_v1` only. Real experiments are restricted
by CLI to **BERTimbau, outer-fold index 0, internal tuning only**, for
GlobalPointer or BILOU; no outer refits, no other encoders, no concurrent writers.
Prior v1/v2 branches and all results remain unchanged.

Same corpus, nested partition, seed, atomic geometry, base loss, weak supervision,
span threshold grid and silver utility as the v2 protocol. No verified negatives,
precision or F1. The only added experimental factors are conventional optimizer
settings. The notebook copies the exact BERTimbau revision pin from the v2 group.

| Factor | Real search space |
| --- | --- |
| Learning rate | 5e-6 to 5e-5, log-uniform |
| Physical batch size | 1/2/4 |
| Weight decay | 0/0.001/0.01/0.05/0.1 |
| Warmup ratio | 0/0.03/0.06/0.1 |
| Scheduler | constant/linear/cosine |
| Gradient accumulation | 1/2/4 |
| Other weak parameters and stride | unchanged from v2 |

AdamW uses the same all-parameter decay scope as the original optimizer, now
explicitly set. No physical batch 8 until measured. Nominal effective batch size
is physical size × accumulation; partial final groups use their actual number of
microbatches. The balanced loss of each microbatch is unchanged and averaged in
each accumulation group. Gradient clipping and AdamW are applied **once per
optimizer update**, including the final partial group. The LR plan counts
optimizer updates (not forward passes): `ceil(microbatches/accumulation)` per
epoch times the maximum scheduled epochs. Warmup uses ceil of ratio × horizon,
with first update positive; linear/cosine decay reaches zero after the planned
horizon, or constant LR afterward. Early stopping does not retroactively alter
the horizon. Epoch checkpoints include the optimizer plan and completed updates;
resume rejects mismatched schedule, LR or epoch. Real outer refits are deliberately
not enabled; synthetic refits exercise the frozen threshold on artificial data.

A fresh control trial is enqueued on an empty real Optuna study, repeating the
best BERTimbau span v2 parameters (trial 3) or token v1 (trial 3) with AdamW
0.01, no warmup, constant LR, accumulation 1. This is a new run, not an imported
objective. Device nondeterminism can yield differences. Subsequent trials explore
the wider space; an initial four-trial pilot is not exhaustive or conclusive.

MLflow records every requested hyperparameter, optimizer policy, LR start/end,
actual update/microbatch counts, nominal effective batch, peak GPU memory and
silver metrics each epoch. JSON results preserve the optimizer plan and full
validation trajectory. Existing v2 MLflow/Optuna histories are untouched.

## Execution

1. Open the notebook from this branch, select CUDA (T4) or CPU, steps 1–6.
2. Step 7: base runtime smoke plus extended synthetic HPO in both arms, forced
   accumulation 2, decay .05, warmup .25, linear schedule. Verify parameter
   updates, update counts, LR decay, MLflow and span frozen threshold.
3. After the smoke, set `START_HPO = True` in step 8, keep BERTimbau/fold 0,
   GlobalPointer, four total trials (one matched control + three new), max 40
   epochs and soft 120-minute budget. Restart the same group if paused.
4. Step 9: inspect the results. Step 10: paths to SQLite DBs. BILOU can be
   separately requested by changing ARCHITECTURES; no expansion to other
   encoders until the pilot is reviewed.

No physical batch 8, TPU, external-fold evaluation, or parallelism yet. The
previous v2 branch remains the route for the other four encoders.
