"""Opt-in *geometry-only* BILOU overlap experiment.

Never promotes pending spans to gold and does not create training datasets.
The default strict alignment policy remains unchanged.
"""
from __future__ import annotations

from typing import Sequence

from .hf_tokenizer_adapter import TokenizedDocument, decode_bilou
from .token_alignment import AlignmentError, Span, project_bilou


def project_bilou_exact_boundary_probe(
    text: str,
    document: TokenizedDocument,
    task: str,
    spans: Sequence[Span],
) -> list[str]:
    """Project opt-in BILOU and reject any non-identical decoded span sequence.

    One batch must contain only *explicitly supplied* spans from the same
    document/task. The source-text checksum is verified by the decoder.
    This probe deliberately does not deduce negative labels, adjudicate
    overlapping regions or authorize supervision. It returns ephemeral
    token tags for regression and geometry diagnostics ONLY.
    """
    expected = sorted(spans, key=lambda s: (s.start, s.end, s.label))
    # Strict geometry validation is performed before constructing token tags.
    tags = project_bilou(
        text, document.document_id, task, expected, document.offsets,
        allow_internal_token_overlaps=True,
    )
    recovered = decode_bilou(document, task, tags, source_text=text)
    if recovered != expected:
        raise AlignmentError(
            "Experimental internal-overlap projection failed exact "
            "document-global span round-trip"
        )
    return tags
