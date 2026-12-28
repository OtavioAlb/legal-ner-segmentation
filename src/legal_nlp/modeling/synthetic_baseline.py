"""NER01 / NER02 / SEG01 synthetic-only BILOU pipeline and optional HF training smoke.

By construction, this CLI has NO dataset path, real-corpus reader, or gold
override. All samples are hardcoded synthetic text. It is never an authorized
training path for the TJSP diagnostic snapshot or pending annotations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .hf_tokenizer_adapter import (
    PreparedWindow, decode_bilou, encode_windows, load_fast_tokenizer,
    prepare_bilou_document, stitch_window_tags,
)
from .bilou_inference import constrained_bilou_decode
from .span_metrics import exact_span_scores
from .token_alignment import Span

SUPPORTED = {"NER01": "NER", "NER02": "NER", "SEG01": "SEG"}
SYNTHETIC_DOC_PREFIX = "synthetic_"


@dataclass(frozen=True)
class SyntheticExample:
    document_id: str
    text: str
    task: str
    spans: tuple[Span, ...]


class SyntheticCharacterTokenizer:
    """Deterministic dependency-free tokenizer for offline pipeline validation."""

    is_fast = True

    def __call__(self, text: str, **kwargs: Any) -> dict:
        if kwargs.get("add_special_tokens"):
            return {
                "input_ids": [100000, *[ord(c) for c in text], 100001],
                "special_tokens_mask": [1, *([0] * len(text)), 1],
            }
        return {
            "input_ids": [ord(c) for c in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        if pair:
            raise ValueError("Only single-sequence tokenization is supported")
        return 2


def _example(identifier: str, task: str, text: str, regions: list[tuple[str, str]]) -> SyntheticExample:
    if task not in {"NER", "SEG"} or not identifier.startswith(SYNTHETIC_DOC_PREFIX):
        raise ValueError("Synthetic fixture has invalid provenance")
    spans: list[Span] = []
    for label, phrase in regions:
        if text.count(phrase) != 1:
            raise ValueError("Synthetic span must match exactly one substring")
        start = text.index(phrase)
        spans.append(Span(identifier, task, label, start, start + len(phrase)))
    return SyntheticExample(identifier, text, task, tuple(sorted(spans, key=lambda s: s.start)))


def synthetic_fixtures(experiment: str) -> tuple[tuple[SyntheticExample, ...], tuple[SyntheticExample, ...]]:
    """Fully specified synthetic train/eval, with different document identities."""
    if experiment in ("NER01", "NER02"):
        train = (
            _example("synthetic_train_ner_1", "NER",
                     "O Código Civil disciplina obrigações.",
                     [("ENT_LEI_CODIFICADA", "Código Civil")]),
            _example("synthetic_train_ner_2", "NER",
                     "A inteligência artificial é discutida.",
                     [("ENT_TERMO_IA", "inteligência artificial")]),
        )
        evaluation = (
            _example("synthetic_eval_ner_1", "NER",
                     "A expressão Código Civil aparece aqui.",
                     [("ENT_LEI_CODIFICADA", "Código Civil")]),
        )
    elif experiment == "SEG01":
        train = (
            _example("synthetic_train_seg_1", "SEG",
                     "EMENTA. Relatório ilustrativo.",
                     [("SEG_EMENTA", "EMENTA."),
                      ("SEG_RELATORIO", "Relatório ilustrativo.")]),
            _example("synthetic_train_seg_2", "SEG",
                     "EMENTA. Fundamentação ilustrativa.",
                     [("SEG_EMENTA", "EMENTA."),
                      ("SEG_FUNDAMENTO_DECISAO", "Fundamentação ilustrativa.")]),
        )
        evaluation = (
            _example("synthetic_eval_seg_1", "SEG",
                     "EMENTA. Relatório criado para teste.",
                     [("SEG_EMENTA", "EMENTA."),
                      ("SEG_RELATORIO", "Relatório criado para teste.")]),
        )
    else:
        raise ValueError("Only NER01, NER02 and SEG01 are supported by this synthetic CLI")
    if {r.document_id for r in train} & {r.document_id for r in evaluation}:
        raise ValueError("Synthetic train/evaluation identifiers overlap")
    return train, evaluation


def label_inventory(examples: tuple[SyntheticExample, ...]) -> tuple[str, ...]:
    labels = sorted({s.label for item in examples for s in item.spans})
    return tuple(["O", *[
        f"{prefix}-{label}" for label in labels for prefix in ("B", "I", "L", "U")
    ]])


def prepare_synthetic(
    tokenizer: Any,
    examples: tuple[SyntheticExample, ...],
    vocab: tuple[str, ...],
    *,
    max_length: int,
    stride: int,
) -> list[tuple[SyntheticExample, Any, list[PreparedWindow], list[list[int]]]]:
    """Window globally before assigning ownership; -100 is ignore_index."""
    lookup = {tag: index for index, tag in enumerate(vocab)}
    prepared = []
    for sample in examples:
        if not sample.document_id.startswith(SYNTHETIC_DOC_PREFIX):
            raise ValueError("Non-synthetic document is prohibited")
        doc, windows = prepare_bilou_document(
            tokenizer, sample.document_id, sample.text, sample.task,
            sample.spans, max_length=max_length, stride=stride,
        )
        labels = []
        for window in windows:
            labels.append([
                lookup[tag] if owns and tag is not None else -100
                for tag, owns in zip(window.bilou_tags, window.loss_mask)
            ])
        expected = sorted(sample.spans, key=lambda s: (s.start, s.end, s.label))
        stitched = stitch_window_tags(
            windows, [
                [tag if tag is not None else "O" for tag in w.bilou_tags]
                for w in windows
            ], len(doc.input_ids),
        )
        if decode_bilou(doc, sample.task, stitched, source_text=sample.text) != expected:
            raise ValueError("Synthetic BILOU round-trip failed")
        prepared.append((sample, doc, windows, labels))
    return prepared


def validate_offline(experiment: str, *, max_length: int = 48, stride: int = 8) -> dict:
    train, evaluation = synthetic_fixtures(experiment)
    vocab = label_inventory(train)
    if not {span.label for e in evaluation for span in e.spans}.issubset({span.label for e in train for span in e.spans}):
        raise ValueError("Synthetic evaluation contains an unseen label")
    tokenizer = SyntheticCharacterTokenizer()
    train_rows = prepare_synthetic(
        tokenizer, train, vocab, max_length=max_length, stride=stride,
    )
    evaluation_rows = prepare_synthetic(
        tokenizer, evaluation, vocab, max_length=max_length, stride=stride,
    )
    gold = [span for sample in evaluation for span in sample.spans]
    recovered = []
    for sample, doc, windows, _ in evaluation_rows:
        stitched = stitch_window_tags(
            windows, [[t if t is not None else "O" for t in w.bilou_tags]
                      for w in windows],
            len(doc.input_ids),
        )
        recovered.extend(decode_bilou(
            doc, sample.task, stitched, source_text=sample.text,
        ))
    return {
        "schema_version": "synthetic_baseline_smoke.v1",
        "experiment": experiment,
        "mode": "offline_geometry_validation",
        "synthetic_only": True,
        "training_ready": False,
        "actual_training_performed": False,
        "train_documents": len(train_rows),
        "evaluation_documents": len(evaluation_rows),
        "train_windows": sum(len(windows) for _, _, windows, _ in train_rows),
        "evaluation_windows": sum(len(windows) for _, _, windows, _ in evaluation_rows),
        "vocab_size": len(vocab),
        "oracle_geometry_scores": exact_span_scores(
            gold, recovered, task=SUPPORTED[experiment],
        ),
        "caveat": "Perfect oracle reconstruction is not a trained model result.",
    }


def _registered_checkpoint(config: Path, experiment: str, encoder: str) -> str:
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if (cfg.get("status") != "design_only"
            or cfg.get("training_ready") is not False):
        raise ValueError("Only explicitly design-only registry is supported")
    contracts = {e["id"]: e for e in cfg["experiments"]}
    selected = contracts.get(experiment)
    if (experiment not in SUPPORTED or selected is None
            or selected.get("family") != "token_BILOU"
            or encoder not in selected.get("encoder_keys", [])):
        raise ValueError("Experiment/encoder pair is not registered")
    checkpoints = {e["key"]: e["checkpoint"] for e in cfg["encoder_benchmark"]["encoders"]}
    return checkpoints[encoder]


def train_synthetic_smoke(
    experiment: str, encoder: str, *,
    config: Path,
    allow_download: bool = False,
    epochs: int = 1,
    learning_rate: float = 2e-5,
    seed: int = 42,
    device: str = "cpu",
    max_length: int = 512,
    stride: int = 128,
) -> dict:
    """Optional real HF forward/backward smoke on synthetic-only examples.

    Uses no real corpus, checkpoint output directory, or MLflow connection.
    Caller must explicitly opt into this action via the CLI.
    """
    checkpoint = _registered_checkpoint(config, experiment, encoder)
    if type(epochs) is not int or epochs not in range(1, 4):
        raise ValueError("Synthetic smoke supports only 1-3 epochs")
    if not 0 < learning_rate <= 1e-3:
        raise ValueError("Learning rate outside synthetic smoke bounds")
    if device not in {"cpu", "cuda"}:
        raise ValueError("Only cpu or cuda device values are supported")
    try:
        import torch
        from transformers import AutoModelForTokenClassification
    except ImportError as exc:
        raise RuntimeError("Install optional torch and transformers to train synthetic smoke") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested but is unavailable")
    random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    tokenizer = load_fast_tokenizer(checkpoint, allow_download=allow_download)
    train, evaluation = synthetic_fixtures(experiment)
    vocab = label_inventory(train)
    if not {span.label for item in evaluation for span in item.spans}.issubset(
        {span.label for item in train for span in item.spans}
    ):
        raise ValueError("Synthetic evaluation contains unseen labels")
    vocab_to_id = {tag: i for i, tag in enumerate(vocab)}
    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint, local_files_only=not allow_download,
        num_labels=len(vocab),
        id2label={i: tag for i, tag in enumerate(vocab)},
        label2id=vocab_to_id,
        ignore_mismatched_sizes=True,
    )
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    prepared = prepare_synthetic(
        tokenizer, train, vocab, max_length=max_length, stride=stride,
    )
    train_steps = 0
    epoch_loss: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_total = 0.0
        epoch_steps = 0
        for _, _, windows, targets in prepared:
            for w, labels in zip(windows, targets):
                if not any(label != -100 for label in labels):
                    continue
                optimizer.zero_grad()
                outputs = model(
                    input_ids=torch.tensor([w.input_ids], device=device),
                    attention_mask=torch.tensor([w.attention_mask], device=device),
                    labels=torch.tensor([labels], device=device),
                )
                if not torch.isfinite(outputs.loss):
                    raise RuntimeError("Nonfinite synthetic training loss")
                epoch_total += float(outputs.loss.detach().cpu().item())
                outputs.loss.backward()
                optimizer.step()
                train_steps += 1
                epoch_steps += 1
        if epoch_steps == 0:
            raise RuntimeError("Synthetic epoch contained no trainable windows")
        epoch_loss.append(epoch_total / epoch_steps)
    model.eval()
    evaluation_rows = prepare_synthetic(
        tokenizer, evaluation, vocab, max_length=max_length, stride=stride,
    )
    predicted = []
    with torch.no_grad():
        for sample, doc, windows, _ in evaluation_rows:
            global_logits: list[list[float] | None] = [None] * len(doc.input_ids)
            for w in windows:
                window_logits = model(
                    input_ids=torch.tensor([w.input_ids], device=device),
                    attention_mask=torch.tensor([w.attention_mask], device=device),
                ).logits[0].tolist()
                for index, owns, row in zip(
                    w.global_token_indices, w.loss_mask, window_logits,
                ):
                    if not owns:
                        continue
                    if index is None or global_logits[index] is not None:
                        raise ValueError("Duplicate or invalid inference ownership")
                    global_logits[index] = row
            if any(row is None for row in global_logits):
                raise ValueError("Predicted token missing from document-global output")
            global_tags = constrained_bilou_decode(
                [row for row in global_logits if row is not None],
                vocab, task=sample.task,
            )
            predicted.extend(decode_bilou(
                doc, sample.task, global_tags, source_text=sample.text,
            ))
    gold = [span for sample in evaluation for span in sample.spans]
    return {
        "schema_version": "synthetic_baseline_smoke.v1",
        "mode": "hf_synthetic_training_smoke",
        "experiment": experiment,
        "encoder": encoder,
        "checkpoint": checkpoint,
        "synthetic_only": True,
        "training_ready": False,
        "real_corpus_accessed": False,
        "train_steps": train_steps,
        "epochs": epochs,
        "epoch_train_loss": epoch_loss,
        "learning_rate": learning_rate,
        "seed": seed,
        "max_length": max_length,
        "stride": stride,
        "torch_version": torch.__version__,
        "device": device,
        "evaluation": exact_span_scores(
            gold, predicted, task=SUPPORTED[experiment],
        ),
        "caveat": "Synthetic smoke scores cannot be used as a legal-NLP benchmark.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=sorted(SUPPORTED), required=True)
    parser.add_argument("--mode", choices=("validate", "train-synthetic"),
                        default="validate")
    parser.add_argument("--encoder", default="bertimbau")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/model_experiments.v1.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    _registered_checkpoint(args.config, args.experiment, args.encoder)
    if args.mode == "validate":
        if args.allow_download:
            parser.error("--allow-download is not relevant for offline validation")
        report = validate_offline(args.experiment)
    else:
        report = train_synthetic_smoke(
            args.experiment, args.encoder,
            config=args.config, allow_download=args.allow_download,
            epochs=args.epochs, device=args.device,
        )
    if args.output is not None:
        out = args.output.resolve()
        if (not out.is_relative_to(Path("data/processed").resolve())
                or out.suffix.lower() != ".json" or not out.parent.is_dir()):
            raise ValueError("Report must be a JSON file under ignored data/processed/")
        with out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, sort_keys=True, ensure_ascii=False, indent=2)
            stream.write("\n")
    # Geometry-only and synthetic text; the report contains no source documents.
    print(json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
