"""Positive-known Phase-2 holdout evaluation; unknown predictions stay unknown."""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Sequence

from .bilou_inference import constrained_bilou_decode
from .hf_tokenizer_adapter import PreparedWindow, TokenizedDocument, decode_bilou
from .token_alignment import Span

WindowScores = Callable[[PreparedWindow], Sequence[Sequence[float]]]


def infer_document_spans(
    document: TokenizedDocument, text: str, windows: Sequence[PreparedWindow],
    vocabulary: Sequence[str], predict_window: WindowScores,
) -> tuple[set[Span], int]:
    """Infer every document token exactly once; no annotation input or masking."""
    scores: list[list[float] | None] = [None] * len(document.input_ids)
    for w in windows:
        if w.document_id != document.document_id:
            raise ValueError("Mixed evaluation document windows")
        logits = predict_window(w)
        if len(logits) != len(w.input_ids):
            raise ValueError("Window logit length mismatch")
        for index, owns, row in zip(w.global_token_indices, w.loss_mask, logits):
            if not owns:
                continue
            if (index is None or not 0 <= index < len(scores)
                    or scores[index] is not None):
                raise ValueError("Duplicate or invalid inference ownership")
            values = [float(value) for value in row]
            if len(values) != len(vocabulary) or not all(map(math.isfinite, values)):
                raise ValueError("Invalid or non-finite evaluation logits")
            scores[index] = values
    if any(row is None for row in scores):
        raise ValueError("Missing held-out token predictions")
    tags = constrained_bilou_decode(
        [row for row in scores if row is not None], vocabulary, task="NER",
    )
    decoded = decode_bilou(document, "NER", tags, source_text=text)
    # Whitespace-prefixed offsets may trim a predicted span to empty. Such
    # outputs are invalid geometry, not adjudicated negative examples.
    valid = {span for span in decoded if 0 <= span.start < span.end <= len(text)}
    invalid = sum(not 0 <= span.start < span.end <= len(text) for span in decoded)
    return valid, invalid


def reference_from_projected_rows(
    document: TokenizedDocument, text: str,
    rows: Sequence[tuple[PreparedWindow, Sequence[int]]],
    vocabulary: Sequence[str],
) -> set[Span]:
    """Recover exact positive-only target spans, never infer negatives from O.

    The default O in this temporary vector only serves as a decoding boundary.
    It is not a target, negative annotation, or evaluation mask.
    """
    tags = ["O"] * len(document.input_ids)
    seen = set()
    for window, targets in rows:
        if window.document_id != document.document_id or len(targets) != len(window.input_ids):
            raise ValueError("Invalid projected-reference window")
        for index, owns, value in zip(window.global_token_indices, window.loss_mask, targets):
            if value == -100:
                continue
            if (not owns or index is None or not 0 <= index < len(tags)
                    or index in seen or not 0 < value < len(vocabulary)):
                raise ValueError("Expected unique owned positive-only reference targets")
            tags[index] = vocabulary[value]
            seen.add(index)
    return set(decode_bilou(document, "NER", tags, source_text=text))


def positive_known_scores(
    known: set[Span], representable: set[Span], predicted: set[Span],
    *, labels: Sequence[str],
) -> dict:
    """Exact labelled character-span recall against known silver positives.

    Nonmatching predictions are unadjudicated. Even a nonmatch overlapping a
    known span cannot establish that a different annotation is absent.
    """
    if not representable <= known:
        raise ValueError("Representable reference must be a subset of known positives")
    valid_labels = set(labels)
    if len(valid_labels) != len(labels):
        raise ValueError("Duplicate evaluation labels")
    if any(s.task != "NER" or s.label not in valid_labels or not 0 <= s.start < s.end
           for s in known | predicted):
        raise ValueError("Invalid evaluation span or label")
    exact = predicted & known
    exact_representable = predicted & representable
    unknown = predicted - known

    def ratio(num: int, den: int) -> float | None:
        return num / den if den else None

    def summarize(k: int, r: int, m: int, mr: int, p: int, u: int) -> dict:
        return {
            "known_positive_spans": k,
            "representable_known_positive_spans": r,
            "unrepresentable_under_flat_target_policy": k - r,
            "exact_known_matches": m,
            "known_positives_not_recovered": k - m,
            "exact_representable_matches": mr,
            "observed_exact_recall": ratio(m, k),
            "observed_exact_recall_representable": ratio(mr, r),
            "representation_coverage": ratio(r, k),
            "predicted_unique_spans": p,
            "unadjudicated_predictions": u,
        }

    counters = [Counter(s.label for s in items)
                for items in (known, representable, exact, exact_representable, predicted, unknown)]
    result = summarize(len(known), len(representable), len(exact),
                       len(exact_representable), len(predicted), len(unknown))
    return {
        **result,
        "by_label": {label: summarize(*(counter[label] for counter in counters))
                     for label in sorted(labels)},
        "precision": None,
        "f1": None,
        "false_positives": None,
        "negative_coverage_verified": False,
        "unmatched_predictions_are_false_positives": False,
    }
