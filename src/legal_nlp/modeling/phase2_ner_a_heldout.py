"""Held-out *observed-positive* diagnostics for exploratory Phase-2 NER A.

Strictly evaluates against available annotations, never against invented O.
The resulting observed recall is not recall against complete gold; unmatched
predictions are NOT labeled false positives. All predictions remain in memory.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from .hf_tokenizer_adapter import decode_bilou, encode_windows, tokenize_document
from .token_alignment import Span


def linear_bilou_decode(
    logits: Sequence[Sequence[float]], vocab: Sequence[str],
) -> list[str]:
    """Exact constrained BILOU Viterbi in O(tokens * vocabulary) time.

    State B/I can transition only to I/L of same label; O/L/U transition
    to O/B/U. No token-level boundary repair or implicit negative gold.
    """
    vocabulary = list(vocab)
    if not vocabulary or vocabulary[0] != "O" or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("Vocabulary must be unique and start with O")
    parsed = []
    by_label = {}
    for j, tag in enumerate(vocabulary):
        if tag == "O":
            parsed.append(("O", None))
            continue
        if len(tag) < 3 or tag[1] != "-" or tag[0] not in "BILU" or not tag[2:].startswith("ENT_"):
            raise ValueError("Malformed NER BILOU vocabulary")
        p, label = tag[0], tag[2:]
        parsed.append((p, label))
        by_label.setdefault(label, set()).add(p)
    if any(parts != {"B", "I", "L", "U"} for parts in by_label.values()):
        raise ValueError("Incomplete BILOU label set")
    if not logits:
        return []
    size = len(vocabulary)
    if any(len(row) != size for row in logits):
        raise ValueError("Logit width differs from vocabulary")
    negative_inf = float("-inf")
    previous = [float(value) if prefix in {"O", "B", "U"} else negative_inf
                for value, (prefix, _) in zip(logits[0], parsed)]
    pointers = []
    for row in logits[1:]:
        closed = max(
            (i for i, (p, _) in enumerate(parsed) if p in {"O", "L", "U"}),
            key=lambda i: previous[i],
        )
        open_by_label = {}
        for i, (p, label) in enumerate(parsed):
            if p in {"B", "I"} and (label not in open_by_label or
                                   previous[i] > previous[open_by_label[label]]):
                open_by_label[label] = i
        current = [negative_inf] * size
        back = [-1] * size
        for j, (p, label) in enumerate(parsed):
            prior = closed if p in {"O", "B", "U"} else open_by_label[label]
            if previous[prior] != negative_inf:
                current[j] = previous[prior] + float(row[j])
                back[j] = prior
        pointers.append(back)
        previous = current
    closed = [i for i, (p, _) in enumerate(parsed) if p in {"O", "L", "U"}]
    best = max(closed, key=lambda i: previous[i])
    if previous[best] == negative_inf:
        raise ValueError("No legal BILOU path")
    path = [best]
    for back in reversed(pointers):
        best = back[best]
        if best < 0:
            raise ValueError("Invalid BILOU backpointer")
        path.append(best)
    return [vocabulary[j] for j in reversed(path)]


def observed_positive_counts(
    originals: Sequence[Span], predictions: Sequence[Span],
    *, overlap_spans: set[tuple[str, str, int, int]] | None = None,
) -> dict:
    """Observed recall plus prediction yield; no precision or F1."""
    def signature(row: Span) -> tuple[str, str, int, int]:
        if row.task != "NER" or not row.label.startswith("ENT_"):
            raise ValueError("Expected positive NER character spans")
        return row.document_id, row.label, row.start, row.end
    known = {signature(s) for s in originals}
    found = {signature(s) for s in predictions}
    if len(known) != len(originals) or len(found) != len(predictions):
        raise ValueError("Duplicate positive signature")
    affected = set(overlap_spans or ())
    if not affected.issubset(known):
        raise ValueError("Overlap signature missing in known positives")
    matched = known & found
    label_counts: dict[str, dict] = {}
    for label in sorted({s[1] for s in known}):
        positives = {x for x in known if x[1] == label}
        hits = len(positives & found)
        label_counts[label] = {
            "known_positive_spans": len(positives),
            "exact_matches": hits,
            "observed_positive_recall": hits / len(positives),
        }
    return {
        "known_positive_spans": len(known),
        "exact_matches": len(matched),
        "observed_positive_recall": len(matched) / len(known) if known else None,
        "predictions_total": len(found),
        "predictions_unmatched_to_known_annotations": len(found - known),
        "unknown_predictions_are_false_positives": False,
        "affected_by_overlap_known_spans": len(affected),
        "affected_by_overlap_matches": len(affected & found),
        "affected_by_overlap_observed_recall": (
            len(affected & found) / len(affected) if affected else None
        ),
        "per_label": label_counts,
        "precision": None,
        "f1": None,
    }


def evaluate_heldout_documents(
    model: Any, tokenizer: Any, docs: list[dict],
    annotations: list[dict], overlaps: list[dict], vocab: list[str],
    *, device: str, max_length: int = 512, stride: int = 128,
) -> dict:
    """Inference after training, only over held-out docs, no persisted logits."""
    import torch
    by_doc: dict[str, list[dict]] = {}
    for a in annotations:
        by_doc.setdefault(a["document_id"], []).append(a)
    overlap_regions = {
        (p["document_id"], region)
        for p in overlaps for region in (p["left_region_id"], p["right_region_id"])
    }
    originals = []
    predictions = []
    affected = set()
    tokens_total = 0
    model.eval()
    with torch.no_grad():
        for doc in docs:
            docid, source_text = doc["document_id"], doc["text"]
            tokenized = tokenize_document(tokenizer, docid, source_text)
            tokens_total += len(tokenized.input_ids)
            windows = encode_windows(
                tokenizer, tokenized, max_length=max_length, stride=stride,
            )
            global_logits = [None] * len(tokenized.input_ids)
            for window in windows:
                matrix = model(
                    input_ids=torch.tensor([window.input_ids], device=device),
                    attention_mask=torch.tensor([window.attention_mask], device=device),
                ).logits[0].detach().cpu().tolist()
                for idx, owns, row in zip(
                    window.global_token_indices, window.loss_mask, matrix,
                ):
                    if not owns:
                        continue
                    if idx is None or global_logits[idx] is not None:
                        raise ValueError("Duplicate held-out token ownership")
                    global_logits[idx] = row
            if any(v is None for v in global_logits):
                raise ValueError("Missing held-out logits")
            tags = linear_bilou_decode(global_logits, vocab)
            predictions.extend(decode_bilou(
                tokenized, "NER", tags, source_text=source_text,
            ))
            for a in by_doc.get(docid, []):
                span = Span(docid, "NER", a["label"], a["start"], a["end"])
                originals.append(span)
                if (docid, a["region_id"]) in overlap_regions:
                    affected.add((docid, a["label"], a["start"], a["end"]))
    result = observed_positive_counts(originals, predictions, overlap_spans=affected)
    result["heldout_documents"] = len(docs)
    result["heldout_subtokens"] = tokens_total
    result["prediction_yield_per_1000_subtokens"] = (
        result["predictions_total"] * 1000 / tokens_total if tokens_total else None
    )
    result["evaluation_definition"] = "strict_document_global_exact_match_to_observed_positives_only"
    result["gold_coverage_certified"] = False
    return result
