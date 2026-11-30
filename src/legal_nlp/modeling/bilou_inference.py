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
    # Viterbi recurrence. O/L/U are complete; B/I are open and can only
    # transition to the same-label I or L. End states must be complete.
    def legal(prev: int, current: int) -> bool:
        pp, pl = parsed[prev]
        cp, cl = parsed[current]
        if pp in {"O", "L", "U"}:
            return cp in {"O", "B", "U"}
        return cp in {"I", "L"} and pl == cl

    neg_inf = float("-inf")
    previous = [
        float(value) if prefix in {"O", "B", "U"} else neg_inf
        for value, (prefix, _) in zip(scores[0], parsed)
    ]
    backpointers: list[list[int]] = []
    for row in scores[1:]:
        current_scores = [neg_inf] * len(vocab)
        pointers = [-1] * len(vocab)
        for j, value in enumerate(row):
            valid_predecessors = [
                i for i in range(len(vocab))
                if previous[i] != neg_inf and legal(i, j)
            ]
            if valid_predecessors:
                best = max(valid_predecessors, key=lambda i: previous[i])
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
