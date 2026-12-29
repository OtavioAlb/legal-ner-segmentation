"""Atomic BILOU view over unchanged raw encoder input.

Only the first raw token intersecting each non-whitespace atom receives tags.
Other raw tokens (including whitespace and zero-length offsets) remain model
context, and never receive synthetic O or contribute a decoded entity.
"""
from __future__ import annotations

from .hf_tokenizer_adapter import TokenizedDocument, tokenize_document
from .span_atomic_geometry import tokenize_atomic_document

TOKEN_GEOMETRY_POLICIES = ("strict_v1", "atomic_v1")


def token_geometry_view(tokenizer, document_id: str, text: str, *, policy: str):
    """Return raw input, geometry-only tag view, raw representative indices, atoms."""
    if policy == "strict_v1":
        raw = tokenize_document(tokenizer, document_id, text)
        return raw, raw, tuple(range(len(raw.input_ids))), None
    if policy != "atomic_v1":
        raise ValueError("Unknown token geometry policy")
    raw, atoms = tokenize_atomic_document(tokenizer, document_id, text)
    representatives = []
    for atom in atoms:
        index = next((i for i in range(atom.first_token, atom.last_token + 1)
                      if raw.offsets[i][0] < raw.offsets[i][1]
                      and raw.offsets[i][0] < atom.end and atom.start < raw.offsets[i][1]), None)
        if index is None:
            raise ValueError("Atom has no intersecting nonempty representative")
        representatives.append(index)
    if any(a >= b for a, b in zip(representatives, representatives[1:])):
        raise ValueError("Atom representatives must be unique and increasing")
    view = TokenizedDocument(
        document_id=raw.document_id, text_sha256=raw.text_sha256,
        input_ids=tuple(raw.input_ids[i] for i in representatives),
        offsets=tuple((a.start, a.end) for a in atoms))
    return raw, view, tuple(representatives), atoms
