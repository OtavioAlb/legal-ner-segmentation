# Phase 2 — GlobalPointer v2 (silver, experimental)

Use branch `feature/phase2-ner-span-v2`, notebook
`notebooks/phase2_ner_colab_optuna.ipynb` and group
`phase2_ner_hpo_span_v2`. The previous group
`phase2_ner_hpo_v1` and branch `feature/phase2-ner-colab-foundation`
remain intact. The v2 implementation/protocol digest is different; it
explicitly rejects the v1 group name. No previous Optuna trials, weights
or MLflow metrics are imported into v2. The notebook preserves the pinned
BERTimbau revision metadata from v1 when available.

## Rationale and protocol

The v1 pilot showed substantial overproduction of predictions on the
internal validation fold for GlobalPointer, even when using a high
threshold. In an incompletely annotated corpus, unmatched predictions
are **not** verified false positives. V2 controls prediction volume as an
engineering trade-off, not as a proxy for certified precision/F1.

The five registered encoders, atomic geometry, exact character-offset
matching, 54 effective labels, width-512 candidate ownership, nested
document folds and exploratory selection utility remain unchanged. The
BILOU implementation and its training search space remain unchanged.
The new protocol retains the full 50-study freeze requirement before
any real outer evaluation, so earlier v1 BILOU results cannot be mixed
into a v2 matrix. Methodological adaptation after the v1 inner-fold
pilot also means the eventual comparison is exploratory, not an
independent locked scientific benchmark.

### Dynamic weak supervision

- Prepare compact pools of candidate geometry once on training documents.
  Exclude all spans crossing known positives (including unprojectable
  annotations), the original three-token margin and special-token
  positions. Do not treat other types at a known positive geometry as
  negatives. Retain only positive-owner training windows, as in v1.
- Stratify by raw-token width (upper bounds 1, 4, 8, 16, 32, 64, 128,
  512). Allocate a balanced sample across nonempty strata, filling unused
  capacity, without replacement. Deterministic epoch-derived random seeds
  permit checkpoint resume without persisting random candidate lists.
- For at most 25% of selected weak geometries (rounded down, per window),
  select the highest maximum-type logits from a disjoint shortlist up to
  four times the hard budget. The remaining majority is random. Mining
  uses detached logits; only selected random and mined rows get loss.
- Both random and mined candidates are uncertain weak negatives. Mined
  rows have relative weight 0.5. For each geometry, average the all-label
  negative logistic loss and the mean of its four hardest labels (or
  fewer if the vocabulary is smaller), with equal mixture weights.
  Combine with explicit positive span/type loss using a tuned weak
  group weight. The stronger negative pressure is deliberately
  experimental; unknown true entities can still be penalized.

V2 search space for spans: learning rate and stride as in v1,
batch size 1/2/4, weak candidate budget 64/128/256/512 per window,
weak group weight 0.25/0.5/1/2. BILOU keeps the existing space.

### Threshold calibration

At each scheduled internal validation epoch, score all eligible candidate
geometries once and stream exact per-label counts for the predetermined
probability thresholds:
`0.35, 0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999,
0.9995, 0.9999, 0.99999, 0.999999`.

Choose the threshold by the existing silver utility: 75% micro observed
recall plus 25% supported-label macro observed recall, multiplied by
the soft prediction-volume penalty. For equal utility, prefer fewer
predictions and then higher threshold. Optuna optimizes training
hyperparameters, not an independently sampled threshold. The chosen
threshold and the whole calibration curve are saved at each internal
evaluation. The selected epoch and threshold are frozen before refitting;
the outer evaluation uses only that threshold, with no calibration or
epoch selection from the outer fold. Geometry remains exhaustive.

### Runtime and tracking

V2 span mining currently supports **CUDA/CPU** dynamic shapes. TPU is
not certified or enabled for this arm; the v1 TPU workflow remains
on its original branch. Each selected random/hard count, loss, selected
threshold and training/validation time are recorded in the result and
MLflow. CUDA epochs also record peak allocated and reserved memory in
MiB to inform later throughput/parallelism experiments. One writer per
study group remains mandatory; do not launch concurrent jobs against
the same Optuna/MLflow SQLite in Drive.

## Colab execution

1. In the v2 notebook select GPU T4 and `RUNTIME = "cuda"`
   (or explicitly CPU). Steps 1–6 validate the runtime, mount the Drive,
   clone the new branch into a separate directory, reuse/extract the
   private inputs, link data and install the dependencies.
2. Step 7 runs the base synthetic runtime smoke and a second *real v2*
   Optuna/MLflow synthetic smoke (one trial, two epochs, synthetic
   refit). It requires finite span-head parameter updates, actual hard
   mining, and the same frozen threshold in the synthetic outer
   evaluation. No private corpus or pretrained model download is used
   for the synthetic fit.
3. Only after both pass, set `START_HPO = True` in step 8, keep
   `PILOT = True`, `GROUP = "phase2_ner_hpo_span_v2"`, two trials,
   BERTimbau, GlobalPointer, fold 0; max 40 epochs, min 8, eval every
   2, patience 5 checks; soft budget 60 minutes. If it pauses, resume
   the same group and settings. Evaluate the tuning results in step 9,
   including selected threshold, known recall, prediction count/ratio,
   objective, timing and GPU peak memory.
4. Do not expand/finalize until the new pilot is reviewed. A useful
   engineering signal is substantial reduction of prediction volume
   while retaining known positives and increasing the silver objective;
   a high recall alone is insufficient. If v2 remains degenerate,
   preserve its results and revise under a new protocol, not in place.

Offline tests cover the weak geometry protection, width stratification,
resampling, bounded hard shortlist, calibration/tie policy, frozen
threshold integration, notebook setup and HPO gating. Real Torch
gradient/grid-count parity tests run when Torch is installed; the
Colab v2 smoke is still mandatory. No scientific precision/F1 or
certified gold status is claimed.
