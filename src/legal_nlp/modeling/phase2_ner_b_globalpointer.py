"""NER03: fixed-budget Phase-2 silver span classifier (Efficient GlobalPointer-style).

Sparse, group-balanced logistic supervision, not the original multilabel
categorical cross-entropy. Unannotated span/type pairs remain unknown except
for explicitly acknowledged heuristic negatives. No checkpoint or text export.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import (TokenizerAdapterError, encode_windows,
                                   load_fast_tokenizer, tokenize_document)
from .ner03_span_probe import _geometry
from .phase2_ner_a_full_train import epoch_batches, local_mlflow
from .phase2_ner_a_train import _require, fold_partition, label_vocabulary
from .phase2_ner_ab_protocol import ENCODERS, build_phase2_ab_protocol
from .phase2_ner_experiment_support import silver_tracking_metrics
from .phase2_ner_accelerator import pad_indices, pad_window
from .progress import ProgressReporter
from .provisional_preflight import assess_provisional_corpus
from .span_atomic_geometry import (AtomicCandidateRanges, analyze_offsets,
                                   atomic_candidate_ranges, atomic_interval,
                                   tokenize_atomic_document)

GEOMETRY_POLICIES = ("atomic_v1", "strict_v1")


class SpanTokenizerGeometryError(TokenizerAdapterError):
    """Strict candidate ownership cannot represent this tokenizer geometry."""


def candidate_ranges(text, offsets, window, previous_end, max_width):
    """Yield (local start, first eligible local end, last eligible local end).

    A complete span is owned by the earliest window containing both endpoints.
    A nonwhitespace gap in source offsets cannot be crossed. The tokenizer's
    nonoverlapping offsets are required, ensuring unique character geometry.
    """
    start, end = window.token_start, window.token_end
    if start == end:
        return
    prefix = window.global_token_indices.index(start)
    stop = end - 1
    for i in range(end - 1, start - 1, -1):
        if i + 1 < end and text[offsets[i][1]:offsets[i + 1][0]].strip():
            stop = i
        low, high = max(i, previous_end), min(stop, i + max_width - 1)
        if low <= high:
            yield i - start + prefix, low - start + prefix, high - start + prefix


def candidate_pairs(ranges):
    if isinstance(ranges, AtomicCandidateRanges):
        yield from ranges.pairs()
        return
    for i, lo, hi in ranges:
        for j in range(lo, hi + 1):
            yield i, j


def document_geometry(tokenizer, doc, *, max_length, stride, max_width,
                      geometry_policy="atomic_v1"):
    """Geometry alone; no annotations used to enumerate candidate spans."""
    text = doc["text"]
    _require(geometry_policy in GEOMETRY_POLICIES, "Unknown span geometry policy")
    if geometry_policy == "atomic_v1":
        tokenized, atoms = tokenize_atomic_document(tokenizer, doc["document_id"], text)
    else:
        tokenized = tokenize_document(tokenizer, doc["document_id"], text)
        offsets = tokenized.offsets
        if not all(text[a:b].strip() and (i == 0 or offsets[i - 1][1] <= a)
                   for i, (a, b) in enumerate(offsets)):
            raise SpanTokenizerGeometryError(
                "NER03 requires nonoverlapping non-whitespace token offsets")
    windows = encode_windows(tokenizer, tokenized, max_length=max_length, stride=stride)
    ranges = []
    previous_end = 0
    for window in windows:
        if geometry_policy == "atomic_v1":
            ranges.append(atomic_candidate_ranges(text, atoms, window, previous_end, max_width))
        else:
            ranges.append(list(candidate_ranges(text, tokenized.offsets, window, previous_end,
                                                max_width)))
        previous_end = window.token_end
    return tokenized, windows, ranges


def candidate_contains(ranges, start, end):
    if isinstance(ranges, AtomicCandidateRanges):
        return ranges.contains(start, end)
    return any(a == start and lo <= end <= hi for a, lo, hi in ranges)

def project_positives(doc, offsets, windows, ranges, positives, labels, max_width, *,
                      geometry_policy="atomic_v1"):
    """Retain nested, partially overlapping and same-geometry multilabel spans."""
    label_ids = {label: i for i, label in enumerate(labels)}
    targets = defaultdict(set)
    reasons, known = Counter(), Counter()
    identities = set()
    _require(geometry_policy in GEOMETRY_POLICIES, "Unknown span geometry policy")
    if geometry_policy == "atomic_v1":
        _, atoms = analyze_offsets(doc["text"], [0] * len(offsets), offsets)
        _require(atoms is not None, "Invalid atomic projection geometry")
        starts = {a.start: i for i, a in enumerate(atoms)}
        ends = {a.end: i for i, a in enumerate(atoms)}
    for row in positives:
        _require(row["document_id"] == doc["document_id"] and row["task"] == "NER"
                 and row["phase"] == "phase_2" and row["label"] in label_ids,
                 "Unexpected positive annotation")
        _require(type(row["start"]) is int and type(row["end"]) is int
                 and 0 <= row["start"] < row["end"] <= len(doc["text"]),
                 "Invalid positive source bounds")
        identity = (row["start"], row["end"], row["label"])
        _require(identity not in identities, "Duplicate labelled positive geometry")
        identities.add(identity)
        label = label_ids[row["label"]]
        known[label] += 1
        if geometry_policy == "atomic_v1":
            bounds, reason = atomic_interval(doc["text"], atoms, starts, ends,
                                            row["start"], row["end"])
        else:
            bounds, reason = _geometry(doc["text"], offsets, row["start"], row["end"])
        if bounds is None:
            reasons[reason] += 1
            continue
        first, last = bounds
        if last - first > max_width:
            reasons["exceeds_candidate_width"] += 1
            continue
        for w, w_ranges in zip(windows, ranges):
            if w.token_start <= first and last <= w.token_end:
                i, j = w.global_token_indices.index(first), w.global_token_indices.index(last - 1)
                _require(candidate_contains(w_ranges, i, j),
                         "Positive projection disagrees with candidate ownership")
                targets[w.index].add((i, j, label))
                reasons["representable"] += 1
                break
        else:
            reasons["crosses_all_windows"] += 1
    _require(sum(reasons.values()) == len(positives)
             and sum(map(len, targets.values())) == reasons["representable"],
             "Positive accounting mismatch")
    return targets, known, reasons


def weak_candidates(window, ranges, offsets, positives, count, rng, *, buffer=3):
    """Sample geometry disjoint from all known positives and protected margins.

    Other entity labels at a positive geometry are not automatically negative.
    A positive that covers no token protects its nearest neighbors as well.
    """
    if not count:
        return []
    # Zero-length context tokens can have out-of-order anchors. Only nonempty
    # offsets form the monotone sequence used for nearest-neighbor protection.
    nonempty = [(a, i) for i, (a, b) in enumerate(offsets) if a < b]
    starts = [a for a, _ in nonempty]
    protected = set()
    for a in positives:
        touched = [i for i, (s, e) in enumerate(offsets) if s < a["end"] and a["start"] < e]
        if not touched:
            pos = bisect_left(starts, a["start"])
            touched = [nonempty[k][1] for k in (pos - 1, pos)
                       if 0 <= k < len(nonempty)]
        for i in touched:
            protected.update(range(max(0, i - buffer), min(len(offsets), i + buffer + 1)))
    # Prefix sum ensures no candidate crosses a protected subtoken.
    cumulative = [0]
    for g in window.global_token_indices:
        cumulative.append(cumulative[-1] + int(g is None or g in protected))
    safe = [(i, j) for i, j in candidate_pairs(ranges)
            if cumulative[j + 1] == cumulative[i]]
    return rng.sample(safe, min(count, len(safe)))


def prepare_training(tokenizer, docs, annotations, train_ids, held_ids, labels, *,
                     max_length, stride, max_width, weak_per_window, seed, on_document=None,
                     geometry_policy="atomic_v1"):
    _require(bool(train_ids) and bool(held_ids) and train_ids.isdisjoint(held_ids),
             "Invalid partition")
    chosen = [d for d in docs if d["document_id"] in train_ids]
    _require(len(chosen) == len(train_ids) and {d["document_id"] for d in chosen} == train_ids
             and all(d["phase"] == "phase_2" for d in chosen), "Invalid training selection")
    rows, counts, by_label = [], Counter(), Counter()
    rng = random.Random(seed)
    for doc in sorted(chosen, key=lambda d: d["document_id"]):
        positives = annotations.get(doc["document_id"], [])
        tokenized, windows, ranges = document_geometry(
            tokenizer, doc, max_length=max_length, stride=stride, max_width=max_width,
            geometry_policy=geometry_policy)
        targets, _, reasons = project_positives(
            doc, tokenized.offsets, windows, ranges, positives, labels, max_width,
            geometry_policy=geometry_policy)
        counts.update(reasons)
        counts["source_positive_spans"] += len(positives)
        counts["documents_contributing"] += bool(targets)
        for w, r in zip(windows, ranges):
            if not targets.get(w.index):
                continue
            positive = sorted(targets[w.index])
            weak = weak_candidates(w, r, tokenized.offsets, positives, weak_per_window, rng)
            _require(not {(i, j) for i, j, _ in positive}.intersection(weak),
                     "Negative overlaps positive target")
            rows.append((w, positive, weak))
            by_label.update(label for _, _, label in positive)
            counts["weak_candidate_spans"] += len(weak)
        if on_document:
            on_document()
    _require(bool(rows) and sum(len(p) for _, p, _ in rows) == counts["representable"],
             "No training positives or incomplete coverage")
    return rows, {
        "train_documents_prepared": len(chosen),
        "train_documents_contributing": counts["documents_contributing"],
        "eligible_training_windows": len(rows),
        "positive_span_type_targets_per_epoch": counts["representable"],
        "weak_candidate_spans_per_epoch": counts["weak_candidate_spans"],
        "weak_span_type_targets_per_epoch": counts["weak_candidate_spans"] * len(labels),
        "positive_label_support_per_epoch": {label: by_label[i] for i, label in enumerate(labels)},
        "projection_counts": dict(counts),
    }


def build_model(torch, encoder, num_labels, head_size=64):
    """Shared RoPE query/key score plus learned start/end biases for each type."""
    _require(head_size > 0 and head_size % 2 == 0 and num_labels > 0, "Invalid span head")

    class SpanModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            hidden = encoder.config.hidden_size
            self.qk = torch.nn.Linear(hidden, 2 * head_size)
            self.type_bias = torch.nn.Linear(2 * head_size, 2 * num_labels)

        def forward(self, input_ids, attention_mask):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            raw = self.qk(hidden)
            q, k = raw.chunk(2, dim=-1)
            start, end = self.type_bias(raw).chunk(2, dim=-1)
            positions = torch.arange(q.shape[1], device=q.device, dtype=q.dtype)
            frequencies = 10000 ** (-torch.arange(0, head_size, 2, device=q.device,
                                                   dtype=q.dtype) / head_size)
            angles = positions[:, None] * frequencies[None, :]
            sin, cos = angles.sin(), angles.cos()

            def rope(x):
                even, odd = x[..., ::2], x[..., 1::2]
                return torch.stack((even * cos - odd * sin, odd * cos + even * sin),
                                   dim=-1).flatten(-2)
            return rope(q), rope(k), start, end

        def scores(self, features, batch, first, last):
            q, k, start, end = features
            shared = (q[batch, first] * k[batch, last]).sum(dim=-1) / math.sqrt(head_size)
            return shared.unsqueeze(-1) + start[batch, first] + end[batch, last]

    return SpanModel()


def span_loss(torch, model, features, positive, weak, *, weight, device):
    """Only explicit positive pairs and sampled weak geometry receive loss."""
    p = torch.tensor(positive, dtype=torch.long, device=device)
    pl = model.scores(features, p[:, 0], p[:, 1], p[:, 2]).gather(1, p[:, 3:4]).flatten()
    positive_loss = torch.nn.functional.softplus(-pl).mean()
    if not weak:
        return positive_loss, positive_loss, None
    n = torch.tensor(weak, dtype=torch.long, device=device)
    nl = model.scores(features, n[:, 0], n[:, 1], n[:, 2])
    negative_loss = torch.nn.functional.softplus(nl).mean()
    return (positive_loss + weight * negative_loss) / (1 + weight), positive_loss, negative_loss


def padded_span_loss(torch, model, features, positive, weak, *, weight, device,
                     positive_capacity, weak_capacity):
    """Equivalent masked sparse BCE with bounded TPU target shapes."""
    p, pm = pad_indices(positive, capacity=positive_capacity, columns=4)
    n, nm = pad_indices(weak, capacity=weak_capacity, columns=3)
    p = torch.tensor(p, dtype=torch.long, device=device)
    n = torch.tensor(n, dtype=torch.long, device=device)
    pm = torch.tensor(pm, device=device)
    nm = torch.tensor(nm, device=device)
    pl = model.scores(features, p[:, 0], p[:, 1], p[:, 2]).gather(1, p[:, 3:4]).flatten()
    nl = model.scores(features, n[:, 0], n[:, 1], n[:, 2])
    positive_loss = (torch.nn.functional.softplus(-pl) * pm).sum() / pm.sum()
    negative_loss = ((torch.nn.functional.softplus(nl) * nm[:, None]).sum()
                     / (nm.sum().clamp(min=1) * nl.shape[1]))
    has_weak = (nm.sum() > 0).to(nl.dtype)
    return ((positive_loss + weight * negative_loss) / (1 + weight * has_weak),
            positive_loss, negative_loss if weak else None)


def train(torch, model, optimizer, rows, *, epochs, batch_size, pad, weight, seed,
          device, progress, tracker, runtime=None, max_length=512, start_epoch=0):
    _require(type(start_epoch) is int and start_epoch >= 0, "Invalid epoch offset")
    _require(runtime is None or runtime.device == device, "Runtime/device mismatch")
    fixed = runtime is not None and runtime.fixed_shapes
    positive_capacity = batch_size * max(len(p) for _, p, _ in rows)
    weak_capacity = max(1, batch_size * max(len(n) for _, _, n in rows))
    expected_pos = sum(len(p) for _, p, _ in rows)
    expected_weak = sum(len(n) for _, _, n in rows)
    history = []
    with progress.bar(total=epochs * math.ceil(len(rows) / batch_size),
                      desc="Training span model", unit="step") as bar:
        for epoch in range(start_epoch, start_epoch + epochs):
            if runtime is not None:
                runtime.synchronize()
            begin = perf_counter()
            model.train()
            total = Counter()
            for batch in epoch_batches(rows, batch_size, seed=seed, epoch=epoch):
                length = max_length if fixed else max(len(w.input_ids) for w, _, _ in batch)
                padded = [pad_window(w.input_ids, w.attention_mask, pad_id=pad, length=length)
                          for w, _, _ in batch]
                ids, mask = [i for i, _ in padded], [m for _, m in padded]
                if fixed:
                    while len(ids) < batch_size:
                        ids.append([ids[0][0]] + [pad] * (length - 1))
                        mask.append([1] + [0] * (length - 1))
                positive = [(b, i, j, label) for b, (_, p, _) in enumerate(batch) for i, j, label in p]
                weak = [(b, i, j) for b, (_, _, n) in enumerate(batch) for i, j in n]
                optimizer.zero_grad(set_to_none=True)
                features = model(torch.tensor(ids, device=device), torch.tensor(mask, device=device))
                if fixed:
                    loss, pl, nl = padded_span_loss(
                        torch, model, features, positive, weak, weight=weight, device=device,
                        positive_capacity=positive_capacity, weak_capacity=weak_capacity)
                else:
                    loss, pl, nl = span_loss(torch, model, features, positive, weak,
                                             weight=weight, device=device)
                _require(bool(torch.isfinite(loss).item()), "Nonfinite span training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                if runtime is None:
                    optimizer.step()
                else:
                    runtime.optimizer_step(optimizer)
                total.update({"train_steps": 1, "windows_trained": len(batch),
                              "positive_span_type_targets": len(positive),
                              "weak_candidate_spans": len(weak),
                              "loss": loss.item(), "positive_loss": pl.item() * len(positive),
                              "weak_loss": (nl.item() * len(weak)) if nl is not None else 0})
                bar.set_description_str(f"Training span epoch {epoch + 1}/{start_epoch + epochs}", refresh=False)
                bar.set_postfix(loss=f"{total['loss']/total['train_steps']:.4f}", refresh=False)
                bar.update()
            _require(total["windows_trained"] == len(rows)
                     and total["positive_span_type_targets"] == expected_pos
                     and total["weak_candidate_spans"] == expected_weak, "Incomplete epoch")
            if runtime is not None:
                runtime.synchronize()
            elapsed = perf_counter() - begin
            row = {"epoch": epoch + 1, "train_steps": total["train_steps"],
                   "windows_trained": total["windows_trained"],
                   "positive_span_type_targets": expected_pos, "weak_candidate_spans": expected_weak,
                   "mean_balanced_train_loss": total["loss"] / total["train_steps"],
                   "mean_positive_target_loss": total["positive_loss"] / expected_pos,
                   "mean_weak_target_loss": total["weak_loss"] / expected_weak if expected_weak else None,
                   "epoch_elapsed_seconds": elapsed,
                   "seconds_per_optimizer_step": elapsed / total["train_steps"]}
            history.append(row)
            progress.write(json.dumps({"event": "epoch_completed", **row}))
            if tracker:
                tracker["log_metrics"]({k: v for k, v in row.items() if k != "epoch" and v is not None},
                                       step=epoch + 1)
    return history


def summarize(known, representable, matches, predicted, labels):
    def row(k, r, m, p):
        _require(0 <= m <= r <= k and m <= p, "Invalid span evaluation counts")
        return {"known_positive_spans": k, "representable_known_positive_spans": r,
                "exact_known_matches": m, "exact_representable_matches": m,
                "known_positives_not_recovered": k - m,
                "unrepresentable_under_span_target_policy": k - r,
                "observed_exact_recall": m / k if k else None,
                "observed_exact_recall_representable": m / r if r else None,
                "representation_coverage": r / k if k else None,
                "predicted_unique_spans": p, "unadjudicated_predictions": p - m}
    by_label = {label: row(known[i], representable[i], matches[i], predicted[i])
                for i, label in enumerate(labels)}
    aggregate = row(sum(known.values()), sum(representable.values()),
                    sum(matches.values()), sum(predicted.values()))
    return {**aggregate, "by_label": by_label, "precision": None, "f1": None,
            "false_positives": None, "negative_coverage_verified": False,
            "unmatched_predictions_are_false_positives": False}


def evaluate(torch, model, tokenizer, docs, annotations, held_ids, labels, *,
             max_length, stride, max_width, threshold, device, progress,
             geometry_policy="atomic_v1", runtime=None, chunk_size=4096):
    """Exhaustively score candidates, stream counts; no top-k or annotation mask."""
    _require(runtime is None or runtime.device == device, "Runtime/device mismatch")
    _require(type(chunk_size) is int and 1 <= chunk_size <= 4096, "Invalid eval chunk size")
    fixed = runtime is not None and runtime.fixed_shapes
    known, representable, matches, predicted, reasons = (Counter() for _ in range(5))
    candidate_total = 0
    selected = [d for d in docs if d["document_id"] in held_ids]
    _require(len(selected) == len(held_ids) and {d["document_id"] for d in selected} == held_ids
             and all(d["phase"] == "phase_2" for d in selected), "Invalid holdout selection")
    model.eval()
    cutoff = math.log(threshold / (1 - threshold))
    with torch.no_grad(), progress.bar(total=len(selected), desc="Evaluating holdout", unit="doc") as bar:
        for doc in selected:
            tokenized, windows, ranges = document_geometry(
                tokenizer, doc, max_length=max_length, stride=stride, max_width=max_width,
                geometry_policy=geometry_policy)
            targets, doc_known, why = project_positives(
                doc, tokenized.offsets, windows, ranges, annotations.get(doc["document_id"], []),
                labels, max_width, geometry_policy=geometry_policy)
            known.update(doc_known)
            reasons.update(why)
            for w, r in zip(windows, ranges):
                reference = targets.get(w.index, set())
                representable.update(label for _, _, label in reference)
                by_pair = defaultdict(list)
                for i, j, label in reference:
                    by_pair[i, j].append(label)
                ids, mask = (pad_window(w.input_ids, w.attention_mask,
                                        pad_id=tokenizer.pad_token_id, length=max_length)
                             if fixed else (w.input_ids, w.attention_mask))
                features = model(torch.tensor([ids], device=device),
                                 torch.tensor([mask], device=device))
                # Materialize features once before scoring many chunks on a lazy device.
                if fixed:
                    runtime.synchronize()
                pairs = list(candidate_pairs(r))
                for start in range(0, len(pairs), chunk_size):
                    chunk = pairs[start:start + chunk_size]
                    inputs = (chunk + [(0, 0)] * (chunk_size - len(chunk))) if fixed else chunk
                    idx = torch.tensor(inputs, device=device)
                    logits = model.scores(features, torch.zeros(len(inputs), dtype=torch.long, device=device),
                                          idx[:, 0], idx[:, 1])
                    _require(bool(torch.isfinite(logits).all().item()), "Nonfinite evaluation logits")
                    decisions = logits >= cutoff
                    if fixed:
                        # Trim dummy pairs on CPU; never count their decisions or references.
                        decisions = decisions.detach().cpu()[:len(chunk)]
                    predicted.update({i: n for i, n in enumerate(decisions.sum(dim=0).tolist())})
                    # References are used only for counting matches AFTER scoring all candidates.
                    refs = [(q, label) for q, pair in enumerate(chunk) for label in by_pair.get(pair, ())]
                    if refs:
                        ref_idx = torch.tensor(refs, device="cpu" if fixed else device)
                        hit = decisions[ref_idx[:, 0], ref_idx[:, 1]].tolist()
                        matches.update(label for (_, label), yes in zip(refs, hit) if yes)
                    candidate_total += len(chunk)
            bar.update()
    return {**summarize(known, representable, matches, predicted, labels),
            "documents_evaluated": len(selected), "candidate_spans_evaluated": candidate_total,
            "candidate_span_type_pairs_evaluated": candidate_total * len(labels),
            "projection_counts": dict(reasons)}


def run(snapshot, contract_path, *, fold=0, epochs=3, batch_size=2, max_width=512,
        weak_per_window=16, weak_weight=.25, acknowledge_weak=False, threshold=.5,
        seed=42, learning_rate=2e-5, device="cpu", allow_download=False,
        use_mlflow=False, progress_mode="auto", encoder_key="bertimbau",
        geometry_policy="atomic_v1"):
    started = perf_counter()
    _require(encoder_key in ENCODERS, "Unregistered NER03 encoder")
    _require(geometry_policy in GEOMETRY_POLICIES, "Unknown span geometry policy")
    _require(1 <= epochs <= 50 and 1 <= batch_size <= 16 and 1 <= max_width <= 512
             and 1 <= weak_per_window <= 64 and 0 < weak_weight <= 1 and acknowledge_weak
             and 0 < threshold < 1 and 0 < learning_rate <= 1e-3 and seed >= 0
             and device in {"cpu", "cuda"}, "Invalid configuration or weak negatives not acknowledged")
    root = Path("data/processed").resolve()
    snapshot, contract_path = snapshot.resolve(), contract_path.resolve()
    _require(snapshot.is_relative_to(root) and contract_path.is_relative_to(root),
             "Private inputs must stay under data/processed")
    preflight = assess_provisional_corpus(snapshot)
    docs = read_jsonl(snapshot / "documents.jsonl")
    all_annotations = read_jsonl(snapshot / "annotations.jsonl")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    _require(contract == build_phase2_ab_protocol(preflight, docs, all_annotations, seed=42, folds=5),
             "Silver contract stale or altered")
    train_ids, held_ids = fold_partition(contract, docs, fold=fold)
    annotations = defaultdict(list)
    for a in all_annotations:
        if a["phase"] == "phase_2" and a["task"] == "NER":
            annotations[a["document_id"]].append(a)
    _require(sum(len(annotations[i]) for i in train_ids | held_ids) == contract["ner_positive_spans"],
             "Known positive inventory mismatch")
    vocabulary = label_vocabulary(json.loads((snapshot / "effective_labels.json").read_text(
        encoding="utf-8"))["labels"])
    labels = [tag[2:] for tag in vocabulary if tag.startswith("U-")]
    tokenizer = load_fast_tokenizer(ENCODERS[encoder_key], allow_download=allow_download)
    progress = ProgressReporter(progress_mode)
    geometry = {"max_length": 512, "stride": 128, "max_width": max_width,
                "geometry_policy": geometry_policy}
    with progress.bar(total=len(train_ids), desc="Preparing train documents", unit="doc") as bar:
        rows, coverage = prepare_training(tokenizer, docs, annotations, train_ids, held_ids, labels,
                                          **geometry, weak_per_window=weak_per_window, seed=seed,
                                          on_document=lambda: bar.update())
    _require(coverage["weak_candidate_spans_per_epoch"] > 0, "No eligible weak negatives")
    try:
        import torch
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError("Install synthetic-smoke dependencies") from exc
    _require(device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    encoder = AutoModel.from_pretrained(ENCODERS[encoder_key], local_files_only=not allow_download)
    model = build_model(torch, encoder, len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    params = {"experiment": "NER03", "architecture": "efficient_global_pointer_style_sparse_bce",
              "encoder": encoder_key, "phase": "phase_2", "held_out_fold": fold,
              "epochs": epochs, "batch_size": batch_size, "seed": seed, "split_seed": 42,
              "max_length": 512, "stride": 128, "max_span_width": max_width,
              "span_geometry_policy": geometry_policy,
              "weak_candidates_per_window": weak_per_window, "weak_negative_weight": weak_weight,
              "prediction_threshold": threshold, "learning_rate": learning_rate, "device": device}
    progress.write(json.dumps({"event": "training_prepared", **coverage,
                               "optimizer_steps_per_epoch": math.ceil(len(rows) / batch_size),
                               "total_optimizer_steps": epochs * math.ceil(len(rows) / batch_size),
                               "elapsed_setup_seconds": perf_counter() - started}))
    setup_seconds = perf_counter() - started
    with local_mlflow(use_mlflow, root, params) as tracker:
        t = perf_counter()
        history = train(torch, model, optimizer, rows, epochs=epochs, batch_size=batch_size,
                        pad=tokenizer.pad_token_id, weight=weak_weight, seed=seed,
                        device=device, progress=progress, tracker=tracker)
        training_seconds = perf_counter() - t
        t = perf_counter()
        ev = evaluate(torch, model, tokenizer, docs, annotations, held_ids, labels, **geometry,
                      threshold=threshold, device=device, progress=progress)
        evaluation_seconds = perf_counter() - t
        _require(ev["known_positive_spans"] + coverage["projection_counts"]["source_positive_spans"]
                 == contract["ner_positive_spans"], "Holdout positive inventory mismatch")
        timings = {"setup_seconds": setup_seconds, "training_seconds": training_seconds,
                   "heldout_evaluation_seconds": evaluation_seconds,
                   "total_elapsed_seconds": perf_counter() - started}
        if tracker:
            tracker["log_metrics"]({**timings, **silver_tracking_metrics(ev)}, step=epochs)
        run_id = tracker["run_id"] if tracker else None
    return {"schema_version": "phase2_ner_b_globalpointer_silver.v2", **params, **coverage,
            "source_manifest_sha256": preflight["report"]["source_manifest_sha256"],
            "epochs_completed": len(history), "train_steps": sum(r["train_steps"] for r in history),
            "epoch_history": history, "timings": timings, "held_out_evaluation_performed": True,
            "held_out_evaluation": ev, "mlflow_local_run_id": run_id,
            "progress_enabled": progress.enabled, "training_ready": False,
            "negative_coverage_verified": False, "precision": None, "f1": None,
            "gold_approved": False, "model_checkpoint_saved": False,
            "selection_on_holdout_in_current_run": False, "holdout_role": "exploratory_diagnostic_only",
            "holdout_previously_observed_in_ner01": True, "split_leakage_absence_certified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held-out-fold", type=int, default=0)
    parser.add_argument("--encoder", choices=tuple(ENCODERS), default="bertimbau")
    parser.add_argument("--geometry-policy", choices=GEOMETRY_POLICIES, default="atomic_v1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-span-width", type=int, default=512)
    parser.add_argument("--weak-candidates-per-window", type=int, default=16)
    parser.add_argument("--weak-negative-weight", type=float, default=.25)
    parser.add_argument("--acknowledge-weak-negatives", action="store_true")
    parser.add_argument("--prediction-threshold", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--progress", choices=("auto", "on", "off"), default="auto")
    args = parser.parse_args()
    target = args.output.resolve()
    root = Path("data/processed").resolve()
    _require(target.is_relative_to(root) and target.suffix == ".json"
             and target.parent.is_dir() and not target.exists()
             and not target.is_relative_to(args.snapshot.resolve()),
             "Output must be a new private JSON outside snapshot under data/processed")
    report = run(args.snapshot, args.contract, fold=args.held_out_fold, epochs=args.epochs,
                 batch_size=args.batch_size, max_width=args.max_span_width,
                 weak_per_window=args.weak_candidates_per_window,
                 weak_weight=args.weak_negative_weight,
                 acknowledge_weak=args.acknowledge_weak_negatives,
                 threshold=args.prediction_threshold, seed=args.seed,
                 learning_rate=args.learning_rate, device=args.device,
                 allow_download=args.allow_download, use_mlflow=args.mlflow, progress_mode=args.progress,
                 encoder_key=args.encoder, geometry_policy=args.geometry_policy)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    keys = ("experiment", "architecture", "encoder", "span_geometry_policy", "held_out_fold", "epochs_completed",
            "train_steps", "eligible_training_windows", "positive_span_type_targets_per_epoch",
            "weak_candidate_spans_per_epoch", "weak_span_type_targets_per_epoch", "timings",
            "training_ready", "mlflow_local_run_id")
    ev = {k: v for k, v in report["held_out_evaluation"].items() if k not in ("by_label", "projection_counts")}
    print(json.dumps({**{k: report[k] for k in keys}, **ev, "output": str(target)}, indent=2))


if __name__ == "__main__":
    main()
