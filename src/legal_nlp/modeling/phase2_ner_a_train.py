"""Opt-in HF training smoke on Phase-2 silver NER01/NER02.

This is a *real* backward/optimizer step on private locally held data but NOT
a benchmark or gold experiment. All unannotated characters are unknown by
default. Heuristic O is an explicitly acknowledged, potentially incorrect
assumption. No model artifacts, text, tokens, predictions or IDs are saved.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from ..io.jsonl import read_jsonl
from .hf_tokenizer_adapter import (
    decode_bilou, encode_windows, load_fast_tokenizer,
)
from .ner03_span_probe import _geometry
from .phase2_ner_ab_protocol import ENCODERS, SCHEMA as CONTRACT_SCHEMA
from .phase2_ner_a_evaluation import (
    WindowScores, infer_document_spans, positive_known_scores, reference_from_projected_rows,
)
from .provisional_preflight import assess_provisional_corpus
from .token_alignment import AlignmentError, Span, project_bilou
from .span_atomic_geometry import atomic_interval
from .token_atomic_bilou import token_geometry_view

IGNORE_INDEX = -100


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def label_vocabulary(effective_labels: list[str]) -> list[str]:
    labels = sorted(x for x in effective_labels if x.startswith("ENT_"))
    _require(len(labels) == 54 and len(set(labels)) == 54,
             "Expected 54 unique effective NER labels")
    return ["O"] + [prefix + "-" + label
                    for label in labels for prefix in ("B", "I", "L", "U")]


def fold_partition(contract: dict, docs: list[dict], *, fold: int) -> tuple[set[str], set[str]]:
    """Keep provisional candidate-linked groups in same fold."""
    _require(contract.get("schema_version") == CONTRACT_SCHEMA
             and contract.get("phase") == "phase_2"
             and contract.get("documents") == 35
             and contract.get("ner_positive_spans") == 1138
             and contract.get("partition", {}).get("grouping_verified") is False
             and type(fold) is int and 0 <= fold < 5,
             "Invalid provisional Phase-2 silver contract")
    assignments = contract["partition"]["assignments"]
    phase2_ids = {d["document_id"] for d in docs if d["phase"] == "phase_2"}
    assigned = {a["document_id"]: a["fold_index"] for a in assignments}
    _require(len(assignments) == 35 and len(assigned) == 35
             and set(assigned) == phase2_ids
             and all(type(i) is int and 0 <= i < 5 for i in assigned.values()),
             "Contract assignments do not match 35 Phase-2 documents")
    held_out = {docid for docid, i in assigned.items() if i == fold}
    train = phase2_ids - held_out
    _require(train and held_out and not train.intersection(held_out),
             "Training/evaluation folds overlap or are empty")
    return train, held_out


def prepare_silver_doc(
    tokenizer: Any, doc: dict, positives: list[dict], overlaps: set[str],
    vocabulary: list[str], *, max_length: int = 512, stride: int = 128,
    pseudo_o_per_window: int = 0, o_buffer: int = 3,
    token_geometry_policy: str = "strict_v1",
) -> tuple[list[tuple[Any, list[int]]], dict[str, int]]:
    """Conservatively project isolated exact positives; protect ALL positives.

    Every known positive character/token (including overlapped or unaligned)
    is protected from pseudo-O. No heuristic negative is generated unless
    pseudo_o_per_window is nonzero. All other labels are ignore_index=-100.
    """
    _require(type(pseudo_o_per_window) is int and 0 <= pseudo_o_per_window <= 64
             and type(o_buffer) is int and 0 <= o_buffer <= 64,
             "Invalid weak-O parameters")
    text, doc_id = doc["text"], doc["document_id"]
    tokenized, tag_view, representatives, atoms = token_geometry_view(
        tokenizer, doc_id, text, policy=token_geometry_policy)
    representative_set = set(representatives)
    if atoms is not None:
        starts = {a.start: i for i, a in enumerate(atoms)}
        ends = {a.end: i for i, a in enumerate(atoms)}
    windows = encode_windows(tokenizer, tokenized, max_length=max_length, stride=stride)
    lookup = {tag: i for i, tag in enumerate(vocabulary)}
    token_count = len(tokenized.input_ids)
    original_positives = set()
    for a in positives:
        _require(a["document_id"] == doc_id and a["task"] == "NER",
                 "Mixed document/task annotations")
        for idx, (start, end) in enumerate(tokenized.offsets):
            if start < a["end"] and a["start"] < end:
                original_positives.add(idx)
    # An unaligned positive can intersect the tail of an atom without
    # intersecting its representative's raw offset. Protect the whole atom
    # before applying the buffer so that it cannot be sampled as weak O.
    protection_base = set(original_positives)
    if atoms is not None:
        for atom in atoms:
            members = range(atom.first_token, atom.last_token + 1)
            if any(i in original_positives for i in members):
                protection_base.update(members)
    protected = set()
    for i in protection_base:
        protected.update(range(max(0, i-o_buffer), min(token_count, i+o_buffer+1)))
    assert original_positives <= protection_base <= protected
    candidates = {}
    discarded = Counter()
    for a in positives:
        rid = a["region_id"]
        if rid in overlaps:
            discarded["overlapping_positive"] += 1
            continue
        if atoms is None:
            interval, _reason = _geometry(text, tokenized.offsets, a["start"], a["end"])
        else:
            interval, _reason = atomic_interval(text, atoms, starts, ends, a["start"], a["end"])
        if interval is None:
            discarded["unaligned_positive"] += 1
            continue
        if not any(w.token_start <= interval[0] and interval[1] <= w.token_end
                   for w in windows):
            discarded["positive_crosses_window"] += 1
            continue
        span = Span(doc_id, "NER", a["label"], a["start"], a["end"])
        try:
            tags = project_bilou(text, doc_id, "NER", [span], tag_view.offsets)
            if decode_bilou(tag_view, "NER", tags, source_text=text) != [span]:
                discarded["positive_roundtrip_mismatch"] += 1
                continue
        except (AlignmentError, ValueError):
            discarded["positive_roundtrip_mismatch"] += 1
            continue
        candidates[rid] = {representatives[i]: tag for i, tag in enumerate(tags) if tag != "O"}
    competing = defaultdict(set)
    for rid, tags in candidates.items():
        for i in tags:
            competing[i].add(rid)
    collision_ids = set.union(*(ids for ids in competing.values()
                                if len(ids) > 1), set())
    for rid in collision_ids:
        candidates.pop(rid)
        discarded["token_collision_positive"] += 1
    source_labels = {}
    for tags in candidates.values():
        for i, tag in tags.items():
            _require(i in original_positives and i not in source_labels,
                     "Positive token collision or offset mismatch")
            source_labels[i] = tag
    prepared = []
    counts = Counter({
        "source_positive_spans": len(positives),
        "positive_projected_spans": len(candidates),
        "positive_not_projected_spans": len(positives) - len(candidates),
        "document_subtokens": token_count,
        "known_positive_subtokens_protected": len(original_positives),
        "extra_atomic_subtokens_protected": len(protection_base - original_positives),
        "window_count": len(windows),
        "tag_positions": len(representatives),
        "context_only_subtokens": token_count - len(representatives),
    })
    counts.update({"excluded:" + reason: count for reason, count in discarded.items()})
    for w in windows:
        targets = [IGNORE_INDEX] * len(w.input_ids)
        eligible_o = []
        for position, (global_idx, owns) in enumerate(
            zip(w.global_token_indices, w.loss_mask)
        ):
            if global_idx is None or not owns or global_idx not in representative_set:
                continue
            if global_idx in source_labels:
                targets[position] = lookup[source_labels[global_idx]]
                counts["positive_token_targets"] += 1
            elif global_idx not in protected:
                eligible_o.append(position)
        if pseudo_o_per_window:
            quota = min(pseudo_o_per_window, len(eligible_o))
            chosen = [eligible_o[j * len(eligible_o) // quota]
                      for j in range(quota)] if quota else []
            for position in chosen:
                _require(targets[position] == IGNORE_INDEX,
                         "Heuristic O would overwrite positive supervision")
                targets[position] = lookup["O"]
                counts["heuristic_o_token_targets"] += 1
        if any(target != IGNORE_INDEX and target != lookup["O"]
               for target in targets):
            prepared.append((w, targets))
    _require(counts["source_positive_spans"] ==
             counts["positive_projected_spans"] + counts["positive_not_projected_spans"],
             "Positive source accounting mismatch")
    _require(counts["positive_token_targets"] == len(source_labels),
             "Lost positive ownership across model windows")
    if pseudo_o_per_window == 0:
        _require(counts["heuristic_o_token_targets"] == 0,
                 "Generated O without explicit weak-negative opt-in")
    return prepared, dict(sorted(counts.items()))


def evaluate_positive_holdout(
    tokenizer: Any, docs: list[dict], train_ids: set[str], held_out_ids: set[str],
    annotation_by_doc: dict[str, list[dict]], overlap_by_doc: dict[str, set[str]],
    vocabulary: list[str], predict_window: WindowScores,
    *, max_length: int, stride: int, on_document: Callable[[], None] | None = None,
    token_geometry_policy: str = "strict_v1",
) -> dict:
    """Exclusive Phase-2 holdout inference; aggregate-only positive-known scoring."""
    _require(bool(held_out_ids) and bool(train_ids) and train_ids.isdisjoint(held_out_ids),
             "Held-out evaluation overlaps training or has an empty partition")
    selected_docs = [doc for doc in docs if doc["document_id"] in held_out_ids]
    _require(len(selected_docs) == len(held_out_ids)
             and {d["document_id"] for d in selected_docs} == held_out_ids
             and all(d["phase"] == "phase_2" for d in selected_docs),
             "Held-out document selection is invalid")
    known: set[Span] = set()
    representable: set[Span] = set()
    predictions: set[Span] = set()
    totals = Counter()
    projection_counts = Counter()
    for doc in sorted(selected_docs, key=lambda d: d["document_id"]):
        doc_id, text = doc["document_id"], doc["text"]
        tokenized, tag_view, representatives, atoms = token_geometry_view(
            tokenizer, doc_id, text, policy=token_geometry_policy)
        windows = encode_windows(tokenizer, tokenized, max_length=max_length, stride=stride)
        # Run inference on all windows, including documents/windows with
        # zero known positives. No labels, targets or test-selected thresholds.
        spans, invalid = infer_document_spans(
            tokenized, text, windows, vocabulary, predict_window,
            tag_view=tag_view if atoms is not None else None,
            representatives=representatives if atoms is not None else None,
        )
        predictions.update(spans)
        totals.update({"documents_evaluated": 1, "windows_evaluated": len(windows),
                       "subtokens_evaluated": len(tokenized.input_ids),
                       "tag_positions_evaluated": len(representatives),
                       "invalid_predicted_span_geometry": invalid})

        positives = annotation_by_doc.get(doc_id, [])
        _require(all(a["document_id"] == doc_id and a["task"] == "NER"
                     and a["phase"] == "phase_2" for a in positives),
                 "Mixed held-out annotation phase/document/task")
        reference = {Span(doc_id, "NER", a["label"], a["start"], a["end"])
                     for a in positives}
        _require(len(reference) == len(positives), "Duplicate known positive geometry")
        rows, counts = prepare_silver_doc(
            tokenizer, doc, positives, overlap_by_doc.get(doc_id, set()),
            vocabulary, max_length=max_length, stride=stride, pseudo_o_per_window=0,
            token_geometry_policy=token_geometry_policy,
        )
        projected = reference_from_projected_rows(
            tokenized, text, rows, vocabulary,
            tag_view=tag_view if atoms is not None else None,
            representatives=representatives if atoms is not None else None)
        _require(projected <= reference and len(projected) == counts["positive_projected_spans"],
                 "Projected holdout positive accounting mismatch")
        known.update(reference)
        representable.update(projected)
        projection_counts.update(counts)
        if on_document is not None:
            on_document()
    _require(totals["documents_evaluated"] == len(held_out_ids),
             "Incomplete held-out inference")
    metrics = positive_known_scores(
        known, representable, predictions,
        labels=[tag[2:] for tag in vocabulary if tag.startswith("U-")],
    )
    _require(len(known) == projection_counts["source_positive_spans"],
             "Known holdout positive count mismatch")
    return {
        **dict(totals),
        **metrics,
        "positive_projection_counts": dict(sorted(projection_counts.items())),
        "evaluation_scope": "phase_2_held_out_fold_only",
        "match_policy": "exact_document_label_character_offsets",
        "decoding": ("document_global_constrained_bilou" if token_geometry_policy == "strict_v1"
                     else "atomic_representative_constrained_bilou"),
        "token_geometry_policy": token_geometry_policy,
        "all_held_out_windows_evaluated": True,
        "threshold_selected_on_holdout": False,
        "optimizer_updates_on_holdout": False,
        "train_eval_document_ids_disjoint": True,
        "split_leakage_absence_certified": False,
        "scientific_benchmark": False,
    }


def train_fold_smoke(
    snapshot: Path, contract_path: Path, *, experiment: str, encoder: str,
    held_out_fold: int, max_train_windows: int = 8,
    pseudo_o_per_window: int = 0, acknowledge_weak_o: bool = False,
    allow_download: bool = False, device: str = "cpu",
    max_length: int = 512, stride: int = 128, learning_rate: float = 2e-5,
    seed: int = 42, evaluate_held_out: bool = False,
) -> dict:
    """Run bounded real training; optionally evaluate the untouched fold in memory."""
    _require(type(evaluate_held_out) is bool, "Invalid held-out evaluation option")
    _require((experiment == "NER01" and encoder == "bertimbau") or
             (experiment == "NER02" and encoder in ENCODERS and encoder != "bertimbau"),
             "Unregistered experiment/encoder combination")
    _require(type(max_train_windows) is int and 1 <= max_train_windows <= 32
             and device in {"cpu", "cuda"} and 0 < learning_rate <= 1e-3,
             "Invalid bounded smoke configuration")
    _require((pseudo_o_per_window == 0 and not acknowledge_weak_o) or
             (1 <= pseudo_o_per_window <= 64 and acknowledge_weak_o),
             "Heuristic O requires explicit opt-in with count")
    root = Path("data/processed").resolve()
    _require(snapshot.resolve().is_relative_to(root)
             and contract_path.resolve().is_relative_to(root),
             "Private source and partition contract must stay under data/processed")
    preflight = assess_provisional_corpus(snapshot)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    _require(contract.get("source_manifest_sha256") ==
             preflight["report"]["source_manifest_sha256"]
             and contract.get("partition", {}).get("seed") == seed
             and contract.get("partition", {}).get("fold_count") == 5,
             "Silver contract is stale or seed/fold count changed")
    docs = read_jsonl(snapshot / "documents.jsonl")
    train_ids, held_out_ids = fold_partition(contract, docs, fold=held_out_fold)
    _require(train_ids.isdisjoint(held_out_ids), "Leakage: held-out fold in train")
    tokenizer = load_fast_tokenizer(ENCODERS[encoder], allow_download=allow_download)
    labels = json.loads((snapshot / "effective_labels.json").read_text(encoding="utf-8"))["labels"]
    vocab = label_vocabulary(labels)
    annotation_by_doc = defaultdict(list)
    for a in read_jsonl(snapshot / "annotations.jsonl"):
        if a["task"] == "NER" and a["phase"] == "phase_2":
            annotation_by_doc[a["document_id"]].append(a)
    if evaluate_held_out:
        expected = sum(len(annotation_by_doc[doc_id]) for doc_id in train_ids | held_out_ids)
        _require(expected == contract["ner_positive_spans"],
                 "Phase-2 known positive inventory does not match contract")
    overlap_by_doc = defaultdict(set)
    overlap_scope = train_ids | held_out_ids if evaluate_held_out else train_ids
    for pair in preflight["overlap_rows"]:
        if pair["task"] == "NER" and pair["document_id"] in overlap_scope:
            overlap_by_doc[pair["document_id"]].update((
                pair["left_region_id"], pair["right_region_id"]
            ))
    selected = []
    totals = Counter()
    documents_prepared = 0
    for doc in sorted(docs, key=lambda d: d["document_id"]):
        if doc["document_id"] not in train_ids:
            continue
        rows, counts = prepare_silver_doc(
            tokenizer, doc, annotation_by_doc[doc["document_id"]],
            overlap_by_doc[doc["document_id"]], vocab,
            max_length=max_length, stride=stride,
            pseudo_o_per_window=pseudo_o_per_window,
        )
        totals.update(counts)
        documents_prepared += 1
        for window, targets in rows:
            if len(selected) < max_train_windows:
                selected.append((window, targets))
    _require(len(selected) > 0, "No training windows with positive targets")
    try:
        import torch
        from transformers import AutoModelForTokenClassification
    except ImportError as exc:
        raise RuntimeError("Install the existing synthetic-smoke torch/transformers extras") from exc
    _require(device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = AutoModelForTokenClassification.from_pretrained(
        ENCODERS[encoder], local_files_only=not allow_download,
        num_labels=len(vocab), id2label={i: tag for i, tag in enumerate(vocab)},
        label2id={tag: i for i, tag in enumerate(vocab)},
        ignore_mismatched_sizes=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    losses = []
    for window, labels in selected:
        optimizer.zero_grad()
        output = model(
            input_ids=torch.tensor([window.input_ids], device=device),
            attention_mask=torch.tensor([window.attention_mask], device=device),
            labels=torch.tensor([labels], device=device),
        )
        _require(bool(torch.isfinite(output.loss).item()), "Non-finite silver loss")
        output.loss.backward()
        optimizer.step()
        losses.append(float(output.loss.detach().cpu().item()))
    evaluation = None
    if evaluate_held_out:
        model.eval()

        def predict_window(window):
            output = model(
                input_ids=torch.tensor([window.input_ids], device=device),
                attention_mask=torch.tensor([window.attention_mask], device=device),
            )
            return output.logits[0].detach().cpu().tolist()

        with torch.no_grad():
            evaluation = evaluate_positive_holdout(
                tokenizer, docs, train_ids, held_out_ids, annotation_by_doc, overlap_by_doc,
                vocab, predict_window, max_length=max_length, stride=stride,
            )
        _require(evaluation["known_positive_spans"] + totals["source_positive_spans"] == expected,
                 "Train/holdout known positive accounting mismatch")
    return {
        "schema_version": ("phase2_ner_a_silver_train_eval_smoke.v1" if evaluate_held_out
                           else "phase2_ner_a_silver_train_smoke.v1"),
        "kind": ("real_hf_positive_known_holdout_smoke" if evaluate_held_out
                 else "real_hf_weak_supervision_train_smoke_no_evaluation"),
        "experiment": experiment, "encoder": encoder,
        "phase": "phase_2", "held_out_fold": held_out_fold,
        "train_document_count": len(train_ids),
        "held_out_document_count": len(held_out_ids),
        "documents_prepared": documents_prepared,
        "train_steps": len(losses), "mean_train_loss": sum(losses)/len(losses),
        "selected_training_windows": len(selected),
        "heuristic_o_per_window": pseudo_o_per_window,
        "heuristic_o_is_weak_assumption": bool(pseudo_o_per_window),
        "all_source_annotations_retained": True,
        "source_overlap_spans_not_used_as_flat_targets": True,
        "source_manifest_sha256": preflight["report"]["source_manifest_sha256"],
        "counts": dict(sorted(totals.items())),
        "held_out_evaluation_performed": evaluate_held_out,
        **({"held_out_evaluation": evaluation, "precision": None,
            "seed": seed, "max_length": max_length, "stride": stride,
            "learning_rate": learning_rate, "device": device} if evaluate_held_out else {}),
        "f1": None,
        "model_checkpoint_saved": False, "gold_approved": False,
        "training_ready": False,
        "interpretation": (
            ("Real private Phase-2 optimizer and positive-known holdout smoke; "
             "observed recall is not population recall, precision, F1 or a benchmark. "
             if evaluate_held_out else
             "Real private Phase-2 optimizer smoke only. No evaluation or scientific benchmark. ")
            + "Provisional process linkage may leak; weak O is not certified."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experiment", choices=("NER01", "NER02"), required=True)
    parser.add_argument("--encoder", choices=tuple(ENCODERS), required=True)
    parser.add_argument("--held-out-fold", type=int, default=0)
    parser.add_argument("--max-train-windows", type=int, default=8)
    parser.add_argument("--pseudo-o-per-window", type=int, default=0)
    parser.add_argument("--acknowledge-weak-o", action="store_true")
    parser.add_argument("--evaluate-held-out", action="store_true",
                        help="Evaluate all held-out windows after training; positive-known recall only")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    root = Path("data/processed").resolve()
    target = args.output.resolve()
    _require(target.is_relative_to(root) and target.suffix == ".json"
             and target.parent.is_dir() and not target.exists(),
             "Output must be a new private JSON under data/processed")
    report = train_fold_smoke(
        args.snapshot, args.contract, experiment=args.experiment,
        encoder=args.encoder, held_out_fold=args.held_out_fold,
        max_train_windows=args.max_train_windows,
        pseudo_o_per_window=args.pseudo_o_per_window,
        acknowledge_weak_o=args.acknowledge_weak_o,
        allow_download=args.allow_download, device=args.device,
        evaluate_held_out=args.evaluate_held_out,
    )
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps({
        "experiment": report["experiment"], "encoder": report["encoder"],
        "held_out_fold": report["held_out_fold"],
        "train_steps": report["train_steps"],
        "mean_train_loss": report["mean_train_loss"],
        "held_out_evaluation_performed": report["held_out_evaluation_performed"],
        **({key: report["held_out_evaluation"][key] for key in (
            "documents_evaluated", "known_positive_spans", "exact_known_matches",
            "observed_exact_recall", "representable_known_positive_spans",
            "exact_representable_matches", "observed_exact_recall_representable",
            "predicted_unique_spans", "unadjudicated_predictions",
        )} if args.evaluate_held_out else {}),
        "training_ready": False, "output": str(target),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

