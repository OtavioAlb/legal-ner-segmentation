"""BILOU inference uses global legal transitions and label continuity."""
import pytest

from legal_nlp.modeling.bilou_inference import constrained_bilou_decode


VOCAB = (
    "O",
    "B-ENT_CLASSE", "I-ENT_CLASSE", "L-ENT_CLASSE", "U-ENT_CLASSE",
    "B-ENT_ASSUNTO", "I-ENT_ASSUNTO", "L-ENT_ASSUNTO", "U-ENT_ASSUNTO",
)


def logits(preferred: str, value: float = 5.0) -> list[float]:
    row = [0.0] * len(VOCAB)
    row[VOCAB.index(preferred)] = value
    return row


def test_constrained_decoder_prevents_illegal_start_and_end():
    scores = [
        logits("I-ENT_CLASSE"),
        logits("B-ENT_CLASSE"),
        logits("L-ENT_CLASSE"),
        logits("I-ENT_ASSUNTO"),
    ]
    path = constrained_bilou_decode(scores, VOCAB, task="NER")
    assert path[0] not in {"I-ENT_CLASSE", "L-ENT_CLASSE"}
    assert path[-1] not in {"B-ENT_CLASSE", "I-ENT_ASSUNTO"}
    # The path must be legal under the same constraints as the source decoder.
    from legal_nlp.modeling.hf_tokenizer_adapter import TokenizedDocument, decode_bilou
    doc = TokenizedDocument("synthetic", "ignored", (1, 2, 3, 4),
                            ((0, 1), (1, 2), (2, 3), (3, 4)))
    decode_bilou(doc, "NER", path)


def test_constrained_decoder_preserves_high_score_complete_sequence():
    scores = [
        logits("B-ENT_CLASSE"), logits("I-ENT_CLASSE"),
        logits("L-ENT_CLASSE"), logits("U-ENT_ASSUNTO"),
        logits("O"),
    ]
    assert constrained_bilou_decode(scores, VOCAB, task="NER") == [
        "B-ENT_CLASSE", "I-ENT_CLASSE", "L-ENT_CLASSE",
        "U-ENT_ASSUNTO", "O",
    ]


def test_decoder_rejects_incomplete_label_vocabulary():
    with pytest.raises(ValueError, match="B/I/L/U"):
        constrained_bilou_decode([[1, 2]], ["O", "B-ENT_CLASSE"], task="NER")


def test_decoder_rejects_duplicate_tag_and_wrong_width():
    with pytest.raises(ValueError, match="duplicate"):
        constrained_bilou_decode([[1, 2]], ["O", "O"], task="NER")
    with pytest.raises(ValueError, match="width"):
        constrained_bilou_decode([[1.0, 2.0]], VOCAB, task="NER")


def test_decoder_rejects_task_label_mismatch():
    with pytest.raises(ValueError, match="vocabulary"):
        constrained_bilou_decode([[0.0] * len(VOCAB)], VOCAB, task="SEG")


def test_empty_scores_returns_no_tags():
    assert constrained_bilou_decode([], VOCAB, task="NER") == []
