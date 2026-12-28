"""Progress is optional, aggregate-only, and does not change training data."""
from __future__ import annotations

import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from legal_nlp.modeling.phase2_ner_a_full_train import prepare_full_training
from legal_nlp.modeling.phase2_ner_a_train import evaluate_positive_holdout, label_vocabulary
from legal_nlp.modeling.progress import ProgressReporter
from legal_nlp.modeling.synthetic_baseline import SyntheticCharacterTokenizer

VOCAB = label_vocabulary([f"ENT_TEST_{i:02}" for i in range(54)])


class FakeTqdm:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.n = 0
        self.closed = False
        self.description = None
        self.postfix = None
        self.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def update(self, n=1):
        self.n += n

    def set_description_str(self, description, *, refresh=True):
        self.description = description

    def set_postfix(self, **kwargs):
        self.postfix = kwargs

    @staticmethod
    def write(message, *, file):
        print(message, file=file)


class ProgressTests(unittest.TestCase):
    def test_off_and_auto_noninteractive_do_not_require_tqdm(self):
        stdout = StringIO()
        with patch.dict(sys.modules, {"tqdm": None}), redirect_stdout(stdout):
            for mode in ("off", "auto"):
                reporter = ProgressReporter(mode, stream=StringIO())
                self.assertFalse(reporter.enabled)
                with reporter.bar(total=2, desc="test", unit="doc") as bar:
                    bar.update(1)
                    bar.set_description_str("test", refresh=False)
                    bar.set_postfix(loss="1.0", refresh=False)
                reporter.write(json.dumps({"event": mode}))
        self.assertEqual([json.loads(line)["event"] for line in stdout.getvalue().splitlines()],
                         ["off", "auto"])

    def test_forced_missing_dependency_fails_explicitly(self):
        with patch.dict(sys.modules, {"tqdm": None}):
            with self.assertRaisesRegex(RuntimeError, "Install tqdm"):
                ProgressReporter("on", stream=StringIO())
        with self.assertRaises(ValueError):
            ProgressReporter("invalid")

    def test_bars_use_stderr_and_events_stdout(self):
        FakeTqdm.instances.clear()
        stdout, stderr = StringIO(), StringIO()
        with (patch.dict(sys.modules, {"tqdm": SimpleNamespace(tqdm=FakeTqdm)}),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            reporter = ProgressReporter("on")
            self.assertTrue(reporter.enabled)
            with reporter.bar(total=2, desc="Training", unit="step") as bar:
                bar.set_description_str("Training epoch 1/2", refresh=False)
                bar.set_postfix(loss="1.0", refresh=False)
                bar.update()
                bar.update()
                reporter.write('{"event":"epoch_completed"}')
            self.assertTrue(bar.closed)
        self.assertEqual(bar.n, 2)
        self.assertEqual(bar.kwargs["total"], 2)
        self.assertIs(bar.kwargs["file"], stderr)
        self.assertEqual(json.loads(stdout.getvalue())["event"], "epoch_completed")

    def test_preparation_callback_counts_docs_including_zero_targets_and_same_rows(self):
        tokenizer = SyntheticCharacterTokenizer()
        docs = [{"document_id": i, "phase": "phase_2", "text": "ABCDEFGHIJKLMNO"}
                for i in ("train", "empty", "held")]
        positives = {"train": [{"document_id": "train", "phase": "phase_2", "task": "NER",
                                "region_id": "a", "label": "ENT_TEST_00", "start": 0, "end": 2}]}
        args = (tokenizer, docs, {"train", "empty"}, {"held"}, positives, {}, VOCAB)
        kwargs = {"max_length": 10, "stride": 3, "pseudo_o_per_window": 4}
        events = []
        without = prepare_full_training(*args, **kwargs)
        with_progress = prepare_full_training(*args, **kwargs, on_document=lambda: events.append(1))
        self.assertEqual(without, with_progress)
        self.assertEqual(len(events), 2)

    def test_holdout_callback_counts_docs_without_changing_scores(self):
        tokenizer = SyntheticCharacterTokenizer()
        docs = [{"document_id": i, "phase": "phase_2", "text": "ABCDEFGHIJKLMNO"}
                for i in ("train", "held1", "held2")]
        positives = {"held1": [{"document_id": "held1", "phase": "phase_2", "task": "NER",
                                "region_id": "b", "label": "ENT_TEST_00", "start": 0, "end": 1}]}

        def predict(window):
            return [[1.0] + [0.0] * (len(VOCAB) - 1) for _ in window.input_ids]

        args = (tokenizer, docs, {"train"}, {"held1", "held2"}, positives, {}, VOCAB, predict)
        events = []
        without = evaluate_positive_holdout(*args, max_length=10, stride=3)
        with_progress = evaluate_positive_holdout(*args, max_length=10, stride=3,
                                                 on_document=lambda: events.append(1))
        self.assertEqual(without, with_progress)
        self.assertEqual(len(events), 2)


if __name__ == "__main__":
    unittest.main()
