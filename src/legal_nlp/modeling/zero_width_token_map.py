"""Experimental lossless index map for fast-tokenizer zero-width offsets.

The original sequence of input_ids and offsets is preserved in memory. Only
an EPHEMERAL positive-width projection is used for geometrical BILOU checks.
Never emits training targets, changes source gold, or certifies 'O' negatives.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

from .experimental_overlap_alignment import project_bilou_exact_boundary_probe
from .hf_tokenizer_adapter import TokenizedDocument
from .token_alignment import Span


@dataclass(frozen=True)
class ZeroWidthTokenMap:
    """Document-global index map retaining every original tokenizer position."""

    original: TokenizedDocument
    positive: TokenizedDocument
    positive_to_original: tuple[int, ...]
    zero_width_positions: tuple[int, ...]

    @property
    def geometrically_valid_positions(self) -> tuple[bool, ...]:
        """Zero-width tokens cannot carry source-character span boundaries."""
        zeros = set(self.zero_width_positions)
        return tuple(i not in zeros for i in range(len(self.original.input_ids)))

    def lift_diagnostic_tags(self, tags: Sequence[str]) -> tuple[str | None, ...]:
        """Restore original-token geometry; None means MASK, never target O."""
        if len(tags) != len(self.positive.input_ids):
            raise ValueError("Positive-offset tag count mismatch")
        result: list[str | None] = [None] * len(self.original.input_ids)
        for i, original_i in enumerate(self.positive_to_original):
            result[original_i] = tags[i]
        return tuple(result)


def build_zero_width_token_map(
    tokenizer: Any, document_id: str, text: str,
) -> ZeroWidthTokenMap:
    """Read raw offsets once; reject every defect except intervals [k,k)."""
    if getattr(tokenizer, "is_fast", False) is not True:
        raise ValueError("Fast tokenizer required")
    if not document_id or not isinstance(document_id, str) or not isinstance(text, str):
        raise ValueError("Invalid source identity/text")
    raw = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True,
        truncation=False, padding=False, return_attention_mask=False,
    )
    ids = raw["input_ids"]
    offsets = raw["offset_mapping"]
    if (not isinstance(ids, (tuple, list))
            or not isinstance(offsets, (tuple, list))
            or len(ids) != len(offsets)):
        raise ValueError("Malformed tokenizer output")
    original_ids: list[int] = []
    original_offsets: list[tuple[int, int]] = []
    positive_indices: list[int] = []
    zero_positions: list[int] = []
    previous_start = -1
    for i, (token_id, pair) in enumerate(zip(ids, offsets)):
        if (type(token_id) is not int
                or not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(type(value) is not int for value in pair)):
            raise ValueError("Malformed tokenizer token/offset")
        start, end = pair
        if not 0 <= start <= end <= len(text) or start < previous_start:
            raise ValueError("Invalid or nonmonotonic tokenizer offsets")
        original_ids.append(token_id)
        original_offsets.append((start, end))
        previous_start = start
        if start == end:
            zero_positions.append(i)
        else:
            positive_indices.append(i)
    if not positive_indices:
        raise ValueError("No positive-width tokens available")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    original = TokenizedDocument(
        document_id, digest, tuple(original_ids), tuple(original_offsets),
    )
    positive = TokenizedDocument(
        document_id, digest,
        tuple(original_ids[i] for i in positive_indices),
        tuple(original_offsets[i] for i in positive_indices),
    )
    return ZeroWidthTokenMap(
        original=original,
        positive=positive,
        positive_to_original=tuple(positive_indices),
        zero_width_positions=tuple(zero_positions),
    )


def project_zero_width_exact_boundary_probe(
    token_map: ZeroWidthTokenMap,
    text: str,
    task: str,
    spans: Sequence[Span],
) -> tuple[str | None, ...]:
    """Exact source-span round-trip; mask empty offsets in ORIGINAL token order.

    The 'O' strings for unannotated positive-width tokens are geometrical
    placeholders ONLY and must NEVER be passed to supervised training.
    """
    positive_tags = project_bilou_exact_boundary_probe(
        text, token_map.positive, task, spans,
    )
    return token_map.lift_diagnostic_tags(positive_tags)
