"""Canonical atomic span geometry with original encoder token positions.

Overlapping positive-length source offsets form indivisible atoms. Zero-length
and whitespace-only offsets remain encoder context, never candidate endpoints.
Source text and user-provided annotation bounds are never edited.
"""
from __future__ import annotations

import hashlib
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass

from .hf_tokenizer_adapter import TokenizedDocument, TokenizerAdapterError
from .token_alignment import plan_windows


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Atom:
    start: int
    end: int
    first_token: int
    last_token: int  # inclusive, measured on the original raw token sequence


def analyze_offsets(text: str, ids, offsets) -> tuple[Counter, list[Atom] | None]:
    """Inspect raw offset geometry without feeding the full document to a model."""
    stats = Counter({"raw_tokens": len(ids) if isinstance(ids, (list, tuple)) else 0})
    if (not isinstance(ids, (list, tuple)) or not isinstance(offsets, (list, tuple))
            or len(ids) != len(offsets) or any(type(x) is not int for x in ids)):
        stats["malformed_encoding"] += 1
        return stats, None
    groups = []
    seen = set()
    previous_raw_start, previous_start, previous_end = -1, -1, -1
    invalid = False
    for index, pair in enumerate(offsets):
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(x) is not int for x in pair)):
            stats["malformed_offset_pairs"] += 1
            invalid = True
            continue
        start, end = pair
        if not 0 <= start <= end <= len(text):
            stats["out_of_bounds_or_reversed_offsets"] += 1
            invalid = True
            continue
        if start < previous_raw_start:
            stats["raw_nonmonotonic_start_tokens"] += 1
        previous_raw_start = start
        if start == end:
            stats["zero_length_tokens"] += 1
            if start == 0:
                stats["zero_length_at_start"] += 1
            elif start == len(text):
                stats["zero_length_at_end"] += 1
            else:
                stats["zero_length_internal"] += 1
            continue
        stats["nonempty_offset_tokens"] += 1
        if start < previous_start:
            stats["nonempty_nonmonotonic_start_tokens"] += 1
            invalid = True
        if end < previous_end:
            stats["nonempty_nonmonotonic_end_tokens"] += 1
        previous_start, previous_end = start, end
        if (start, end) in seen:
            stats["duplicate_nonempty_offset_tokens"] += 1
        seen.add((start, end))
        segment = text[start:end]
        if not segment.strip():
            stats["whitespace_only_tokens"] += 1
        else:
            stats["leading_whitespace_tokens"] += int(segment[0].isspace())
            stats["trailing_whitespace_tokens"] += int(segment[-1].isspace())
        if groups and start < groups[-1][1]:
            stats["overlap_connected_tokens"] += 1
            group = groups[-1]
            group[1] = max(group[1], end)
            group[3] = index
        else:
            groups.append([start, end, index, index])
    if invalid:
        return stats, None
    atoms = []
    cursor = 0
    missing = 0
    for start, end, first, last in groups:
        missing += sum(not c.isspace() for c in text[cursor:start])
        cursor = end
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start == end:
            stats["whitespace_only_groups"] += 1
            continue
        atoms.append(Atom(start, end, first, last))
        stats["atomic_nonwhitespace_groups"] += 1
    missing += sum(not c.isspace() for c in text[cursor:])
    stats["uncovered_nonwhitespace_characters"] = missing
    return stats, atoms


def probe_positives(text, atoms: list[Atom], positives, *, raw_token_count,
                    special_token_count, max_length=512, stride=128, max_width=512):
    """Check exact canonical character boundaries and complete raw-token windows."""
    starts = {a.start: i for i, a in enumerate(atoms)}
    ends = {a.end: i for i, a in enumerate(atoms)}
    _require(len(starts) == len(atoms) == len(ends), "Duplicate atomic endpoint")
    windows = plan_windows(raw_token_count, max_length=max_length, stride=stride,
                           special_tokens_count=special_token_count)
    counts = Counter()
    for pos in positives:
        start, end = pos["start"], pos["end"]
        _require(type(start) is int and type(end) is int and 0 <= start < end <= len(text),
                 "Invalid source positive bounds")
        bounds, reason = atomic_interval(text, atoms, starts, ends, start, end)
        if bounds is None:
            counts[reason] += 1
            continue
        left, right = bounds
        if right - left > max_width:
            counts["exceeds_candidate_width"] += 1
        elif not any(w.start <= left and right <= w.end for w in windows):
            counts["crosses_all_windows"] += 1
        else:
            counts["feasible_with_atomic_geometry"] += 1
    _require(sum(counts.values()) == len(positives), "Positive feasibility accounting mismatch")
    return counts


@dataclass(frozen=True)
class AtomicCandidateRanges:
    """Compressed candidate matrix; end positions may have holes in raw token space."""
    end_positions: tuple[int, ...]
    rows: tuple[tuple[int, int, int], ...]  # local start, inclusive end-index range

    def pairs(self):
        for start, low, high in self.rows:
            for end_index in range(low, high + 1):
                yield start, self.end_positions[end_index]

    def contains(self, start: int, end: int) -> bool:
        idx = bisect_left(self.end_positions, end)
        return (idx < len(self.end_positions) and self.end_positions[idx] == end
                and any(s == start and lo <= idx <= hi for s, lo, hi in self.rows))


def tokenize_atomic_document(tokenizer, document_id: str, text: str):
    """Build model input without dropping or fabricating any original token IDs."""
    if getattr(tokenizer, "is_fast", False) is not True:
        raise TokenizerAdapterError("A fast tokenizer with offset_mapping is mandatory")
    raw = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                    truncation=False, padding=False, return_attention_mask=False)
    ids, offsets = raw["input_ids"], raw["offset_mapping"]
    _, atoms = analyze_offsets(text, ids, offsets)
    if atoms is None:
        raise TokenizerAdapterError("Raw offsets have incompatible nonempty source geometry")
    tokenized = TokenizedDocument(
        document_id=document_id,
        text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        input_ids=tuple(ids), offsets=tuple(tuple(pair) for pair in offsets))
    return tokenized, atoms


def atomic_candidate_ranges(text: str, atoms: list[Atom], window, previous_end: int,
                            max_width: int) -> AtomicCandidateRanges:
    """Each exact atomic interval belongs to the earliest window containing it.

    The rows are compressed using indices into the (noncontiguous) end-token
    array. This avoids quadratic storage for whitespace and duplicate offsets.
    No candidate crosses a non-whitespace gap or a partially visible atom.
    """
    start, end = window.token_start, window.token_end
    eligible = [a for a in atoms if start <= a.first_token <= a.last_token < end]
    if not eligible:
        return AtomicCandidateRanges((), ())
    prefix = window.global_token_indices.index(start)
    raw_ends = [a.last_token for a in eligible]
    local_ends = tuple(i - start + prefix for i in raw_ends)
    rows = []
    stop = len(eligible) - 1
    for i in range(len(eligible) - 1, -1, -1):
        atom = eligible[i]
        if i + 1 < len(eligible) and text[atom.end:eligible[i + 1].start].strip():
            stop = i
        low = bisect_left(raw_ends, previous_end, lo=i)
        high = min(stop, bisect_right(raw_ends, atom.first_token + max_width - 1) - 1)
        if low <= high:
            rows.append((atom.first_token - start + prefix, low, high))
    return AtomicCandidateRanges(local_ends, tuple(rows))


def atomic_interval(text: str, atoms: list[Atom], starts: dict[int, int],
                    ends: dict[int, int], start: int, end: int):
    """Return an exact original raw-token interval, or a nonprojection reason."""
    if start not in starts or end not in ends:
        return None, "atomic_boundary_mismatch"
    first, last = starts[start], ends[end]
    if first > last:
        return None, "atomic_boundary_mismatch"
    if any(text[atoms[i].end:atoms[i+1].start].strip() for i in range(first, last)):
        return None, "uncovered_nonwhitespace_gap"
    return (atoms[first].first_token, atoms[last].last_token + 1), "exact_atomic_boundaries"
