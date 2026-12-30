"""Exploratory GlobalPointer v2: protected, resampled weak negatives.

The original span geometry, encoder head and exact-match inventory are unchanged.
Unannotated candidates are NOT verified negatives. Mining is restricted to
geometry disjoint from known positives (plus the original protective margin).
Thresholds are calibrated only on an inner validation fold; an outer refit must
receive a frozen threshold. CUDA/CPU dynamic-shape implementation, not TPU.
"""
from __future__ import annotations

import json
import math
import random
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from time import perf_counter

from .phase2_ner_a_full_train import epoch_batches
from .phase2_ner_a_train import _require
from .phase2_ner_accelerator import pad_window
from .phase2_ner_b_globalpointer import (
    candidate_pairs, document_geometry, project_positives, summarize,
)
from .phase2_ner_hpo_state import validation_objective

SPAN_POLICY = "stratified_resampled_weak_hard_v2"
WIDTH_LIMITS = (1, 4, 8, 16, 32, 64, 128, 512)
HARD_FRACTION = 0.25
HARD_POOL_MULTIPLIER = 4
HARD_WEIGHT = 0.5  # conservative relative to the random weak geometry
HARD_LABEL_TOP_K = 4
HARD_LABEL_MIX = 0.5
PROTECT_BUFFER = 3

# Probabilities, converted to logits without applying sigmoid to every score.
# Include a broad tail to allow calibration even for overconfident positive logits.
THRESHOLD_GRID = (0.35, 0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995,
                  0.999, 0.9995, 0.9999, 0.99999, 0.999999)


def protected_tokens(offsets, positives, *, buffer=PROTECT_BUFFER):
    """Replicate v1 protection, including unprojectable positives and neighbors."""
    _require(type(buffer) is int and buffer >= 0, "Invalid protection margin")
    nonempty = [(a, i) for i, (a, b) in enumerate(offsets) if a < b]
    starts = [a for a, _ in nonempty]
    protected = set()
    for pos in positives:
        touched = [i for i, (a, b) in enumerate(offsets)
                   if a < pos["end"] and pos["start"] < b]
        if not touched:
            at = bisect_left(starts, pos["start"])
            touched = [nonempty[k][1] for k in (at - 1, at) if 0 <= k < len(nonempty)]
        for index in touched:
            protected.update(range(max(0, index - buffer), min(len(offsets), index + buffer + 1)))
    return protected


@dataclass(frozen=True)
class WeakPool:
    """Compact, immutable-by-convention candidate pools grouped by raw-token width."""

    base: int
    buckets: tuple[array, ...]

    @property
    def sizes(self):
        return tuple(len(bucket) for bucket in self.buckets)

    @property
    def size(self):
        return sum(self.sizes)

    def sample(self, count, rng):
        """Balanced, without replacement across nonempty width strata."""
        _require(type(count) is int and count >= 0, "Invalid weak sample budget")
        total = min(count, self.size)
        quotas = [0] * len(self.buckets)
        active = [i for i, size in enumerate(self.sizes) if size]
        rng.shuffle(active)
        remaining = total
        while remaining:
            _require(bool(active), "Weak sampling quota mismatch")
            next_active = []
            for i in active:
                if remaining:
                    quotas[i] += 1
                    remaining -= 1
                if quotas[i] < len(self.buckets[i]):
                    next_active.append(i)
            active = next_active
        selected = []
        for bucket, size in zip(self.buckets, quotas):
            selected.extend(divmod(bucket[i], self.base)
                            for i in rng.sample(range(len(bucket)), size))
        rng.shuffle(selected)
        _require(len(selected) == total and len(set(selected)) == total,
                 "Repeated or incomplete weak sample")
        return selected


def build_weak_pool(window, ranges, protected, *, max_length):
    """Enumerate only safe geometries once; 32-bit packed pairs avoid tuple storage."""
    _require(1 <= max_length <= 512, "Invalid window length")
    prefix = [0]
    for index in window.global_token_indices:
        prefix.append(prefix[-1] + int(index is None or index in protected))
    buckets = tuple(array("I") for _ in WIDTH_LIMITS)
    for start, end in candidate_pairs(ranges):
        _require(0 <= start <= end < len(window.global_token_indices) <= max_length,
                 "Invalid candidate geometry")
        if prefix[end + 1] == prefix[start]:
            bucket = bisect_left(WIDTH_LIMITS, end - start + 1)
            buckets[bucket].append(start * max_length + end)
    return WeakPool(max_length, buckets)


def prepare_training_v2(tokenizer, docs, annotations, train_ids, held_ids, labels, *,
                        max_length, stride, max_width, weak_per_window, on_document=None):
    """Prepare positive-owner windows, not unannotated documents as negatives."""
    _require(bool(train_ids) and bool(held_ids) and train_ids.isdisjoint(held_ids)
             and type(weak_per_window) is int and 1 <= weak_per_window <= 512,
             "Invalid training split/weak budget")
    chosen = [doc for doc in docs if doc["document_id"] in train_ids]
    _require(len(chosen) == len(train_ids) and {d["document_id"] for d in chosen} == train_ids
             and all(d["phase"] == "phase_2" for d in chosen), "Invalid training selection")
    rows, projection, by_label, counts = [], Counter(), Counter(), Counter()
    pool_sizes = [0] * len(WIDTH_LIMITS)
    for doc in sorted(chosen, key=lambda d: d["document_id"]):
        positives = annotations.get(doc["document_id"], [])
        tokenized, windows, ranges = document_geometry(
            tokenizer, doc, max_length=max_length, stride=stride, max_width=max_width,
            geometry_policy="atomic_v1")
        targets, _, reasons = project_positives(
            doc, tokenized.offsets, windows, ranges, positives, labels, max_width,
            geometry_policy="atomic_v1")
        protected = protected_tokens(tokenized.offsets, positives)
        projection.update(reasons)
        counts["source_positive_spans"] += len(positives)
        counts["documents_contributing"] += bool(targets)
        for window, geometry in zip(windows, ranges):
            if not targets.get(window.index):
                continue
            positive = sorted(targets[window.index])
            pool = build_weak_pool(window, geometry, protected, max_length=max_length)
            # A projected positive must be protected across its entire geometry.
            for start, end, _ in positive:
                _require(any(g in protected for g in window.global_token_indices[start:end + 1]),
                         "Positive projection missing from protection")
            rows.append((window, positive, pool))
            by_label.update(label for _, _, label in positive)
            counts["weak_candidate_spans"] += min(weak_per_window, pool.size)
            counts["available_weak_candidates"] += pool.size
            for i, size in enumerate(pool.sizes):
                pool_sizes[i] += size
        if on_document:
            on_document()
    _require(bool(rows) and sum(len(p) for _, p, _ in rows) == projection["representable"],
             "No training positives or incomplete coverage")
    return rows, {
        "span_training_policy": SPAN_POLICY,
        "train_documents_prepared": len(chosen),
        "train_documents_contributing": counts["documents_contributing"],
        "eligible_training_windows": len(rows),
        "positive_span_type_targets_per_epoch": projection["representable"],
        "weak_candidate_spans_per_epoch": counts["weak_candidate_spans"],
        "weak_span_type_targets_per_epoch": counts["weak_candidate_spans"] * len(labels),
        "available_protected_weak_candidates": counts["available_weak_candidates"],
        "weak_pool_by_width_upper_bound": {str(k): v for k, v in zip(WIDTH_LIMITS, pool_sizes)},
        "positive_label_support_per_epoch": {label: by_label[i] for i, label in enumerate(labels)},
        "projection_counts": dict(projection),
        "weak_negatives_verified": False,
    }


def draw_weak_candidates(pool, budget, rng):
    """Random majority plus a disjoint, bounded shortlist for hard mining."""
    total = min(budget, pool.size)
    hard = math.floor(total * HARD_FRACTION)
    random_count = total - hard
    # Sampling a combined balanced pool and shuffling leaves both subsets
    # approximately balanced without enumerating or storing a second pool.
    combined = pool.sample(random_count + HARD_POOL_MULTIPLIER * hard, rng)
    return combined[:random_count], combined[random_count:], hard


def _negative_geometry_loss(torch, logits):
    """Average weak label BCE + a bounded hardest-label component per geometry."""
    losses = torch.nn.functional.softplus(logits)
    k = min(HARD_LABEL_TOP_K, logits.shape[1])
    hardest = losses.topk(k, dim=1).values.mean(dim=1)
    return (1 - HARD_LABEL_MIX) * losses.mean(dim=1) + HARD_LABEL_MIX * hardest


def span_loss_v2(torch, model, features, positive, weak_batches, *, weight, device):
    """Explicit positive span/type loss + conservative ranked weak geometry loss.

    Each entry is (random geometry triples, candidate shortlist triples, k).
    Mining is per window. Decisions use detached scores; gradients flow only
    through the explicitly selected weak candidates.
    """
    _require(bool(positive) and math.isfinite(weight) and weight > 0,
             "Invalid positive/weak loss configuration")
    p = torch.tensor(positive, dtype=torch.long, device=device)
    positive_logits = model.scores(features, p[:, 0], p[:, 1], p[:, 2]).gather(1, p[:, 3:4]).flatten()
    positive_loss = torch.nn.functional.softplus(-positive_logits).mean()

    random_rows = [triple for randoms, _, _ in weak_batches for triple in randoms]
    shortlists = [triple for _, shortlist, _ in weak_batches for triple in shortlist]
    _require(not {tuple(row[:3]) for row in positive}.intersection(random_rows + shortlists),
             "Known positive geometry entered weak mining")
    random_count, hard_count = len(random_rows), sum(k for _, _, k in weak_batches)
    if not random_count and not hard_count:
        return positive_loss, positive_loss, None, (0, 0, 0)
    # Forward shortlist scores only for ranking; selected geometry is then
    # rescored with gradients, avoiding a graph for every mining candidate.
    hard_rows = []
    if shortlists:
        with torch.no_grad():
            idx = torch.tensor(shortlists, dtype=torch.long, device=device)
            ranking = model.scores(features, idx[:, 0], idx[:, 1], idx[:, 2]).amax(dim=1)
            cursor = 0
            for _, shortlist, k in weak_batches:
                length = len(shortlist)
                _require(0 <= k <= length, "Hard shortlisting capacity mismatch")
                if k:
                    order = torch.argsort(ranking[cursor:cursor + length], descending=True, stable=True)
                    hard_rows.extend(shortlist[i] for i in order[:k].cpu().tolist())
                cursor += length
            _require(cursor == len(shortlists), "Hard shortlist accounting mismatch")
    selected = random_rows + hard_rows
    _require(len(hard_rows) == hard_count and len(set(selected)) == len(selected),
             "Weak mining repeated or omitted candidates")
    n = torch.tensor(selected, dtype=torch.long, device=device)
    logits = model.scores(features, n[:, 0], n[:, 1], n[:, 2])
    losses = _negative_geometry_loss(torch, logits)
    weak_loss = (losses[:random_count].sum() + HARD_WEIGHT * losses[random_count:].sum()) / (
        random_count + HARD_WEIGHT * hard_count)
    return (positive_loss + weight * weak_loss) / (1 + weight), positive_loss, weak_loss, (
        random_count, hard_count, len(shortlists))


def train_epoch_v2(runtime, model, optimizer, rows, *, epoch, batch_size, pad,
                   weak_per_window, weight, seed, progress, updates=None):
    """Epoch-derived RNG means resume at an epoch boundary regenerates the sample."""
    _require(runtime.kind in {"cpu", "cuda"} and not runtime.fixed_shapes,
             "Span v2 currently supports dynamic-shape CPU/CUDA, not TPU")
    _require(type(epoch) is int and epoch >= 1 and batch_size >= 1, "Invalid epoch")
    torch, device = runtime.torch, runtime.device
    rng = random.Random(seed + 1_000_003 * epoch)
    runtime.synchronize()
    if runtime.kind == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()
    model.train()
    total = Counter()
    expected_pos = sum(len(p) for _, p, _ in rows)
    expected_weak = sum(min(weak_per_window, pool.size) for _, _, pool in rows)
    if updates is not None:
        updates.begin_epoch(epoch)
    with progress.bar(total=math.ceil(len(rows) / batch_size),
                      desc=f"Span v2 epoch {epoch}", unit="step") as bar:
        for batch in epoch_batches(rows, batch_size, seed=seed, epoch=epoch - 1):
            length = max(len(window.input_ids) for window, _, _ in batch)
            padded = [pad_window(window.input_ids, window.attention_mask, pad_id=pad, length=length)
                      for window, _, _ in batch]
            ids, masks = [x[0] for x in padded], [x[1] for x in padded]
            positive = [(b, i, j, label) for b, (_, p, _) in enumerate(batch) for i, j, label in p]
            weak_batches = []
            for b, (_, _, pool) in enumerate(batch):
                randoms, shortlist, k = draw_weak_candidates(pool, weak_per_window, rng)
                weak_batches.append(([(b, i, j) for i, j in randoms],
                                     [(b, i, j) for i, j in shortlist], k))
            if updates is None:
                optimizer.zero_grad(set_to_none=True)
            features = model(torch.tensor(ids, device=device), torch.tensor(masks, device=device))
            loss, pos_loss, weak_loss, (random_count, hard_count, scored) = span_loss_v2(
                torch, model, features, positive, weak_batches, weight=weight, device=device)
            _require(bool(torch.isfinite(loss).item()), "Nonfinite span v2 loss")
            if updates is None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                runtime.optimizer_step(optimizer)
            else:
                updates.backward(loss)
            selected = random_count + hard_count
            total.update({"train_steps": 1, "windows_trained": len(batch),
                          "positive_span_type_targets": len(positive),
                          "weak_candidate_spans": selected, "random_weak_candidates": random_count,
                          "hard_weak_candidates": hard_count, "mining_candidates_scored": scored,
                          "loss": loss.item(), "positive_loss": pos_loss.item() * len(positive),
                          "weak_loss": weak_loss.item() * selected if weak_loss is not None else 0.})
            bar.set_postfix(loss=f"{total['loss'] / total['train_steps']:.4f}", refresh=False)
            bar.update()
    _require(total["windows_trained"] == len(rows) and total["positive_span_type_targets"] == expected_pos
             and total["weak_candidate_spans"] == expected_weak, "Incomplete span v2 epoch")
    runtime.synchronize()
    elapsed = perf_counter() - begin
    row = {"epoch": epoch, "train_steps": total["train_steps"],
           "windows_trained": total["windows_trained"], "positive_span_type_targets": expected_pos,
           "weak_candidate_spans": expected_weak, "random_weak_candidates": total["random_weak_candidates"],
           "hard_weak_candidates": total["hard_weak_candidates"],
           "mining_candidates_scored": total["mining_candidates_scored"],
           "mean_balanced_train_loss": total["loss"] / total["train_steps"],
           "mean_positive_target_loss": total["positive_loss"] / expected_pos,
           "mean_weak_target_loss": total["weak_loss"] / expected_weak if expected_weak else None,
           "epoch_elapsed_seconds": elapsed, "seconds_per_optimizer_step": elapsed / total["train_steps"]}
    if updates is not None:
        row.update(updates.finish_epoch(elapsed))
    if runtime.kind == "cuda":
        row.update(cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                   cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    progress.write(json.dumps({"event": "epoch_completed", "span_training_policy": SPAN_POLICY, **row}))
    return row


def evaluate_thresholds(runtime, model, tokenizer, docs, annotations, held_ids, labels, *,
                        max_length, stride, max_width, thresholds, progress, chunk_size=4096):
    """Exhaustive geometry, one score pass, streaming counts for every threshold."""
    _require(runtime.kind in {"cpu", "cuda"} and not runtime.fixed_shapes,
             "Span v2 evaluation currently supports CUDA/CPU")
    _require(type(chunk_size) is int and 1 <= chunk_size <= 4096 and bool(thresholds)
             and len(set(thresholds)) == len(thresholds)
             and all(math.isfinite(t) and 0 < t < 1 for t in thresholds), "Invalid threshold grid")
    torch, device = runtime.torch, runtime.device
    chosen = [d for d in docs if d["document_id"] in held_ids]
    _require(len(chosen) == len(held_ids) and {d["document_id"] for d in chosen} == held_ids
             and all(d["phase"] == "phase_2" for d in chosen), "Invalid evaluation split")
    known, representable, reasons = Counter(), Counter(), Counter()
    predicted = [Counter() for _ in thresholds]
    matches = [Counter() for _ in thresholds]
    cuts = torch.tensor([math.log(t / (1 - t)) for t in thresholds], device=device)
    candidate_total = 0
    runtime.synchronize()
    if runtime.kind == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()
    model.eval()
    with torch.no_grad(), progress.bar(total=len(chosen), desc="Span v2 threshold evaluation", unit="doc") as bar:
        for doc in chosen:
            tokenized, windows, ranges = document_geometry(
                tokenizer, doc, max_length=max_length, stride=stride, max_width=max_width,
                geometry_policy="atomic_v1")
            targets, doc_known, why = project_positives(
                doc, tokenized.offsets, windows, ranges, annotations.get(doc["document_id"], []),
                labels, max_width, geometry_policy="atomic_v1")
            known.update(doc_known)
            reasons.update(why)
            for window, geometry in zip(windows, ranges):
                reference = targets.get(window.index, set())
                representable.update(label for _, _, label in reference)
                by_pair = defaultdict(list)
                for i, j, label in reference:
                    by_pair[i, j].append(label)
                features = model(torch.tensor([window.input_ids], device=device),
                                 torch.tensor([window.attention_mask], device=device))
                pairs = list(candidate_pairs(geometry))
                for start in range(0, len(pairs), chunk_size):
                    chunk = pairs[start:start + chunk_size]
                    idx = torch.tensor(chunk, dtype=torch.long, device=device)
                    logits = model.scores(features, torch.zeros(len(chunk), dtype=torch.long, device=device),
                                          idx[:, 0], idx[:, 1])
                    _require(bool(torch.isfinite(logits).all().item()), "Nonfinite span v2 evaluation logits")
                    decisions = logits.unsqueeze(-1) >= cuts
                    counts = decisions.sum(dim=0).cpu().tolist()
                    for label, values in enumerate(counts):
                        for t, count in enumerate(values):
                            predicted[t][label] += count
                    refs = [(i, label) for i, pair in enumerate(chunk) for label in by_pair.get(pair, ())]
                    if refs:
                        index = torch.tensor(refs, dtype=torch.long, device=device)
                        hits = decisions[index[:, 0], index[:, 1]].cpu().tolist()
                        for (_, label), values in zip(refs, hits):
                            for t, hit in enumerate(values):
                                matches[t][label] += int(hit)
                    candidate_total += len(chunk)
            bar.update()
    runtime.synchronize()
    elapsed = perf_counter() - begin
    memory = ({"cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
               "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20}
              if runtime.kind == "cuda" else {})
    return {
        threshold: {**summarize(known, representable, hits, preds, labels),
                    "documents_evaluated": len(chosen), "candidate_spans_evaluated": candidate_total,
                    "candidate_span_type_pairs_evaluated": candidate_total * len(labels),
                    "projection_counts": dict(reasons), "decision_threshold": threshold,
                    "threshold_evaluation_elapsed_seconds": elapsed, **memory}
        for threshold, hits, preds in zip(thresholds, matches, predicted)
    }


def select_internal_threshold(reports, *, prediction_ratio_budget):
    """Choose only from inner validation. Deterministic tie: fewer predictions/high threshold."""
    _require(set(reports) == set(THRESHOLD_GRID), "Incomplete calibration grid")
    scored = []
    for threshold, report in sorted(reports.items()):
        _require(report["decision_threshold"] == threshold, "Threshold/report mismatch")
        score = validation_objective(report, prediction_ratio_budget=prediction_ratio_budget)
        scored.append({"threshold": threshold, "predicted_unique_spans": report["predicted_unique_spans"],
                       "observed_exact_recall": report["observed_exact_recall"], **score})
    winner = max(scored, key=lambda item: (item["selection_utility"], -item["predicted_unique_spans"],
                                          item["threshold"]))
    return {**reports[winner["threshold"]], "threshold_selection_scope": "internal_validation",
            "threshold_calibration": scored}


def frozen_internal_threshold(result):
    """Read the selected threshold from the winning internal epoch, not outer data."""
    rows = [row for row in result["history"] if row["epoch"] == result["best_epoch"]]
    _require(len(rows) == 1, "Missing winning threshold calibration epoch")
    validation = rows[0]["validation"]
    threshold = validation["decision_threshold"]
    _require(validation["threshold_selection_scope"] == "internal_validation"
             and threshold in THRESHOLD_GRID, "Threshold not selected on internal validation")
    _require(rows[0]["objective"]["selection_utility"] == result["best_score"],
             "Winning threshold objective mismatch")
    return threshold
