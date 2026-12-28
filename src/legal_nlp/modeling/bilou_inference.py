"""Constraint-aware BILOU decoding of model logits.

Viterbi enforces legal global transitions rather than silently replacing
invalid model outputs with O. This is a generic inference component, not a
claim that the diagnostic corpus has approved supervision.
"""
from __future__ import annotations

from typing import Sequence


def _parts(tag: str, task: str) -> tuple[str, str | None]:
    if tag == "O":
        return "O", None
    if (not isinstance(tag, str) or len(tag) < 3 or tag[1] != "-"
            or tag[0] not in "BILU"
            or not tag[2:].startswith("ENT_" if task == "NER" else "SEG_")):
        raise ValueError("Invalid BILOU vocabulary entry")
    return tag[0], tag[2:]


def constrained_bilou_decode(
    scores: Sequence[Sequence[float]],
    vocabulary: Sequence[str],
    *,
    task: str,
) -> list[str]:
    """Max-score globally legal BILOU path; no heuristic boundary snapping."""
    if task not in {"NER", "SEG"}:
        raise ValueError("Invalid task")
    vocab = list(vocabulary)
    if not vocab or len(set(vocab)) != len(vocab) or "O" not in vocab:
        raise ValueError("Invalid or duplicate BILOU vocabulary")
    parsed = [_parts(tag, task) for tag in vocab]
    for label in {label for _, label in parsed if label is not None}:
        if {p for p, l in parsed if l == label} != {"B", "I", "L", "U"}:
            raise ValueError("Each BILOU label must have B/I/L/U entries")
    if not scores:
        return []
    if any(len(row) != len(vocab) for row in scores):
        raise ValueError("Logit width does not match BILOU vocabulary")
    # Viterbi recurrence in O(tokens * vocabulary). All complete states
    # have identical outgoing transitions, while open states can only
    # continue/close the same label. Preserve the previous tie rule: the
    # first vocabulary index among equal-scoring legal predecessors wins.
    complete = [i for i, (prefix, _) in enumerate(parsed) if prefix in {"O", "L", "U"}]
    open_by_label: dict[str, list[int]] = {}
    for i, (prefix, label) in enumerate(parsed):
        if prefix in {"B", "I"} and label is not None:
            open_by_label.setdefault(label, []).append(i)

    neg_inf = float("-inf")
    previous = [
        float(value) if prefix in {"O", "B", "U"} else neg_inf
        for value, (prefix, _) in zip(scores[0], parsed)
    ]
    backpointers: list[list[int]] = []
    for row in scores[1:]:
        current_scores = [neg_inf] * len(vocab)
        pointers = [-1] * len(vocab)
        best_complete = max(complete, key=lambda i: previous[i])
        best_open = {label: max(indices, key=lambda i: previous[i])
                     for label, indices in open_by_label.items()}
        for j, (value, (prefix, label)) in enumerate(zip(row, parsed)):
            best = best_complete if prefix in {"O", "B", "U"} else best_open[label]
            if previous[best] != neg_inf:
                current_scores[j] = previous[best] + float(value)
                pointers[j] = best
        previous = current_scores
        backpointers.append(pointers)
    final_candidates = [
        i for i, (prefix, _) in enumerate(parsed)
        if prefix in {"O", "L", "U"} and previous[i] != neg_inf
    ]
    if not final_candidates:
        raise ValueError("No legal document-global BILOU path exists")
    current = max(final_candidates, key=lambda i: previous[i])
    path = [current]
    for pointers in reversed(backpointers):
        current = pointers[current]
        if current < 0:
            raise ValueError("Broken BILOU traceback")
        path.append(current)
    return [vocab[i] for i in reversed(path)]

