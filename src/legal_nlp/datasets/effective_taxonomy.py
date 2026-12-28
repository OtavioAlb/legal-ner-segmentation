"""Preserve the ingestion taxonomy; derive the effective supervised label space."""
from .vote_harmonization import PHASE1_VOTE_MAP


def effective_labels(labels):
    historical = list(labels)
    if (len(historical) != len(set(historical))
            or any(not isinstance(label, str) or not label.startswith(("ENT_", "SEG_"))
                   for label in historical)):
        raise ValueError("Invalid historical taxonomy")
    for source, target in PHASE1_VOTE_MAP.items():
        if source in historical and target not in historical:
            raise ValueError("Missing canonical target for legacy label")
    return [label for label in historical if label not in PHASE1_VOTE_MAP]
