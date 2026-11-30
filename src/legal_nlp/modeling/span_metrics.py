"""Document-global exact-span evaluation for NER and segmentation.

Comparison uses immutable document/task/label/start/end tuples, never token
accuracy. Duplicated predictions are rejected rather than silently dropped.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

from .token_alignment import Span


def _signatures(spans: Sequence[Span], task: str) -> set[tuple[str, str, int, int]]:
    result: set[tuple[str, str, int, int]] = set()
    for span in spans:
        if not isinstance(span, Span) or span.task != task:
            raise ValueError("Span task mismatch or malformed span")
        if not span.document_id or not span.label.startswith(
            "ENT_" if task == "NER" else "SEG_"
        ):
            raise ValueError("Invalid document identity or label")
        if type(span.start) is not int or type(span.end) is not int or not 0 <= span.start < span.end:
            raise ValueError("Invalid half-open character boundaries")
        key = (span.document_id, span.label, span.start, span.end)
        if key in result:
            raise ValueError("Duplicate span identity in evaluation input")
        result.add(key)
    return result


def exact_span_scores(
    gold: Sequence[Span],
    predicted: Sequence[Span],
    *,
    task: str,
) -> dict:
    """Return exact micro and per-label counts without assuming missing gold is O."""
    if task not in {"NER", "SEG"}:
        raise ValueError("Unknown evaluation task")
    truth = _signatures(gold, task)
    found = _signatures(predicted, task)
    all_labels = sorted({key[1] for key in truth | found})

    def score(tp: int, fp: int, fn: int) -> dict:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 8),
            "recall": round(recall, 8),
            "f1": round(f1, 8),
        }

    labels = {}
    counts = Counter()
    for label in all_labels:
        truth_label = {s for s in truth if s[1] == label}
        found_label = {s for s in found if s[1] == label}
        matched = truth_label & found_label
        result = score(
            len(matched), len(found_label - matched), len(truth_label - matched)
        )
        labels[label] = result
        for name in ("tp", "fp", "fn"):
            counts[name] += result[name]
    micro = score(counts["tp"], counts["fp"], counts["fn"])
    macro_f1 = (
        round(sum(result["f1"] for result in labels.values()) / len(labels), 8)
        if labels else 0.0
    )
    return {
        "schema_version": "exact_span_metrics.v1",
        "task": task,
        "evaluation_unit": "document_global_exact_character_span",
        "micro": micro,
        "macro_f1": macro_f1,
        "per_label": labels,
        "gold_count": len(truth),
        "predicted_count": len(found),
        "document_count": len({s[0] for s in truth | found}),
    }
