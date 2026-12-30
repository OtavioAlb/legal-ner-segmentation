"""Offline orchestration tests: no real corpus, Torch, Optuna or MLflow required."""
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from legal_nlp.modeling.phase2_ner_hpo import (
    ARCHITECTURES, ENCODERS, freeze_matrix, run_combo, synthetic_corpus,
)
from legal_nlp.modeling.phase2_ner_hpo_summary import aggregate
from legal_nlp.modeling.phase2_ner_hpo_state import (
    TrainingBudget, initial_state, record_epoch, validation_objective, read_json,
    write_json, immutable_json, single_writer, digest_json,
)


def evaluation(hits=3, predictions=5):
    return {"known_positive_spans": 4, "exact_known_matches": hits,
            "predicted_unique_spans": predictions, "by_label": {
                "ENT_A": {"known_positive_spans": 3, "exact_known_matches": min(hits, 3)},
                "ENT_B": {"known_positive_spans": 1, "exact_known_matches": max(0, hits - 3)},
                "ENT_C": {"known_positive_spans": 0, "exact_known_matches": 0}}}


class PolicyTests(unittest.TestCase):
    def test_utility_is_not_f1_and_penalizes_excess_prediction_volume(self):
        normal = validation_objective(evaluation())
        excessive = validation_objective(evaluation(predictions=120))
        self.assertEqual(normal["selection_micro_observed_recall"], .75)
        self.assertEqual(normal["selection_macro_observed_recall"], .5)
        self.assertEqual(normal["selection_utility"], .6875)
        self.assertAlmostEqual(excessive["selection_utility"], .06875)
        self.assertEqual(validation_objective(evaluation(hits=0, predictions=0))["selection_utility"], 0.)
        with self.assertRaises(ValueError):
            validation_objective(evaluation(hits=3, predictions=1))

    def test_early_stop_and_earliest_best_epoch(self):
        budget = TrainingBudget(max_epochs=10, min_epochs=4, eval_every=2, patience=1)
        state = initial_state()
        for epoch in range(1, 5):
            record_epoch(state, epoch=epoch, train={"epoch": epoch},
                         validation=evaluation() if epoch % 2 == 0 else None,
                         budget=budget, runtime={"kind": "cpu"})
        self.assertTrue(state["finished"])
        self.assertEqual(state["best_epoch"], 2)
        self.assertEqual(state["epochs_completed"], 4)
        with self.assertRaises(ValueError):
            record_epoch(state, epoch=5, train={"epoch": 5}, validation=None,
                         budget=budget, runtime={}, refit=False)

    def test_refit_cannot_use_outer_evaluation_to_stop(self):
        budget = TrainingBudget(max_epochs=2, min_epochs=2, eval_every=1, patience=1)
        state = initial_state()
        with self.assertRaises(ValueError):
            record_epoch(state, epoch=1, train={"epoch": 1}, validation=evaluation(),
                         budget=budget, runtime={}, refit=True)
        for epoch in (1, 2):
            record_epoch(state, epoch=epoch, train={"epoch": epoch}, validation=None,
                         budget=budget, runtime={}, refit=True)
        self.assertTrue(state["finished"])
        self.assertIsNone(state["best_epoch"])

    def test_outer_aggregate_uses_full_known_inventory_not_fold_means(self):
        rows = []
        for k in (228, 228, 228, 227, 227):
            counts = {"known_positive_spans": k, "representable_known_positive_spans": k,
                      "exact_known_matches": 100, "exact_representable_matches": 100,
                      "predicted_unique_spans": 250, "unadjudicated_predictions": 150}
            labels = {"ENT_A": dict(counts)}
            labels.update({f"ENT_{n:02}": {name: 0 for name in counts} for n in range(53)})
            rows.append({**counts, "by_label": labels})
        result = aggregate(rows)
        self.assertEqual(result["known_positive_spans"], 1138)
        self.assertEqual(result["observed_exact_recall"], 500/1138)
        self.assertEqual(result["macro_observed_recall_supported_labels"], 500/1138)
        self.assertIsNone(result["f1"])
        self.assertIsNone(result["precision"])
        with self.assertRaises(ValueError):
            aggregate(rows[:4])

    def test_matrix_freezes_all_winners_before_any_refit(self):
        protocol = {"test": "real-matrix"}
        digest = digest_json(protocol)
        study = FakeStudy()
        chosen = FakeTrial(0, {"learning_rate": 2e-5})
        chosen.state, chosen.value = "COMPLETE", .4
        study.trials.append(chosen)
        optuna = SimpleNamespace(load_study=lambda **_: study,
            trial=SimpleNamespace(TrialState=SimpleNamespace(COMPLETE="COMPLETE", RUNNING="RUNNING")))
        with tempfile.TemporaryDirectory() as tmp:
            group = Path(tmp)
            # Missing studies must not publish a partial freeze.
            with self.assertRaises(FileNotFoundError):
                freeze_matrix(optuna, group, protocol, 1, False)
            self.assertFalse((group / "finalization_plan.json").exists())
            for architecture in ARCHITECTURES:
                for encoder in ENCODERS:
                    for fold in range(5):
                        directory = group / architecture / encoder / f"fold_{fold}"
                        base = {"protocol": digest, "encoder": encoder,
                                "architecture": architecture, "outer_fold": fold,
                                "synthetic_only": False}
                        write_json(directory / "study_configuration.json", base)
                        result = {"identity": {**base, "parameters": chosen.params},
                                  "best_score": .4, "best_epoch": 2}
                        if architecture == "span_globalpointer":
                            result["best_decision_threshold"] = .99
                            result["history"] = [{"epoch": 2, "objective": {"selection_utility": .4},
                                                  "validation": {"decision_threshold": .99,
                                                    "threshold_selection_scope": "internal_validation"}}]
                        write_json(directory / "trial_00000" / "result.json", result)
            plan = freeze_matrix(optuna, group, protocol, 1, False)
            self.assertEqual(len(plan), 50)
            self.assertEqual(plan["span_globalpointer__bertimbau__fold0"]["decision_threshold"], .99)
            self.assertNotIn("decision_threshold", plan["token_bilou__bertimbau__fold0"])
            self.assertTrue((group / "finalization_plan.json").exists())
            self.assertEqual(freeze_matrix(optuna, group, protocol, 1, False), plan)
            with self.assertRaises(ValueError):
                freeze_matrix(optuna, group, protocol, 1, True)

    def test_metadata_and_writer_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "metadata.json"
            immutable_json(path, {"x": 1})
            immutable_json(path, {"x": 1})
            with self.assertRaises(ValueError):
                immutable_json(path, {"x": 2})
            with single_writer(root):
                with self.assertRaises(RuntimeError):
                    with single_writer(root):
                        pass
            self.assertFalse((root / ".writer.lock").exists())
            (root / ".writer.lock").write_text("stale")
            with single_writer(root, recover_lock=True):
                self.assertTrue((root / ".writer.lock").exists())


class FakeTrial:
    def __init__(self, number, params):
        self.number, self.params, self.state, self.value = number, params, "RUNNING", None


class FakeStudy:
    def __init__(self):
        self.trials = []

    def get_trials(self, deepcopy=False):
        return list(self.trials)

    def ask(self, fixed_distributions):
        trial = FakeTrial(len(self.trials), {k: v for k, v in fixed_distributions.items()})
        self.trials.append(trial)
        return trial

    def tell(self, number, value=None, state=None):
        trial = self.trials[number]
        trial.state, trial.value = state or "COMPLETE", value


class ResumeTests(unittest.TestCase):
    def test_pause_resume_and_frozen_refit_outer_only_after_tune(self):
        corpus, split, manifest = synthetic_corpus()
        study = FakeStudy()
        optuna = SimpleNamespace(
            create_study=lambda **_: study, load_study=lambda **_: study,
            trial=SimpleNamespace(TrialState=SimpleNamespace(RUNNING="RUNNING", COMPLETE="COMPLETE", FAIL="FAIL")),
            samplers=SimpleNamespace(TPESampler=lambda **_: None),
            distributions=SimpleNamespace(CategoricalDistribution=lambda values: values[0],
                                          FloatDistribution=lambda low, high, **_: low))
        budget = TrainingBudget(max_epochs=3, min_epochs=1, eval_every=1, patience=1)
        runtime = SimpleNamespace(kind="cpu", backend="torch")
        gate = {"pause_once": True, "expired": False, "restores": 0}
        evaluated, tracked, trained = [], {}, []

        class Engine:
            def __init__(self, runtime, corpus, train, ev, *a, **k):
                self.train, self.ev = train, ev
                self.preparation = {"train_documents_prepared": len(train)}
                assert {d["document_id"] for d in corpus.docs} == train | ev
                assert train.isdisjoint(ev)

            def train_epoch(self, epoch):
                trained.append((frozenset(self.train), epoch))
                if gate["pause_once"]:
                    gate["pause_once"], gate["expired"] = False, True
                return {"epoch": epoch, "mean_balanced_train_loss": .5}

            def evaluate(self):
                evaluated.append(frozenset(self.ev))
                return evaluation()

            def checkpoint(self, path, identity, state):
                write_json(path, {"identity": identity, "state": state})

            def restore(self, path, identity):
                item = read_json(path)
                assert item["identity"] == identity
                gate["restores"] += 1
                return item["state"]

        @contextmanager
        def tracking(enabled, group, params, *, experiment_name, resume_run_id):
            assert enabled
            if resume_run_id is None:
                run_id = str(len(tracked))
                tracked[run_id] = params
            else:
                run_id = resume_run_id
                assert tracked[run_id] == params
            yield {"run_id": run_id, "log_metrics": lambda *a, **k: None,
                   "set_tag": lambda *a, **k: None}

        def run(root, mode):
            return run_combo(
                optuna, root, corpus, split, "bertimbau", "token_bilou", 0,
                "synthetic", manifest, {"budget": budget.record()}, budget,
                trials=2, mode=mode, runtime=runtime, synthetic=True, allow_download=False,
                deadline=1, progress=None, keep_model=False, abandon_running=False)

        module = "legal_nlp.modeling.phase2_ner_hpo."
        with tempfile.TemporaryDirectory() as tmp, patch(module+"FitEngine", Engine), \
                patch(module+"local_mlflow", tracking), patch(module+"expired", lambda _: gate["expired"]):
            root = Path(tmp)
            self.assertFalse(run(root, "tune"))
            self.assertEqual(study.trials[0].state, "RUNNING")
            path = root / "token_bilou" / "bertimbau" / "fold_0"
            self.assertTrue((path / "trial_00000" / "latest.pt").exists())
            gate["expired"] = False
            self.assertTrue(run(root, "tune"))
            self.assertEqual(gate["restores"], 1)
            self.assertEqual(len(study.trials), 2)
            self.assertEqual([t.state for t in study.trials], ["COMPLETE"] * 2)
            self.assertTrue(all(ev == split["inner_validation"] for ev in evaluated))
            self.assertTrue(all(ids == split["inner_train"] for ids, _ in trained))
            self.assertFalse((path / "trial_00000" / "latest.pt").exists())
            self.assertTrue(run(root, "finalize"))
            self.assertEqual(evaluated[-1], split["outer_test"])
            self.assertEqual(trained[-1][0], split["outer_train"])
            self.assertEqual(trained[-1][1], 1)
            self.assertEqual(len(tracked), 3)
            self.assertTrue((path / "selection.json").exists())
            previous_evals = len(evaluated)
            self.assertTrue(run(root, "finalize"))
            self.assertEqual(len(evaluated), previous_evals)
            with self.assertRaises(ValueError):
                run(root, "tune")


if __name__ == "__main__":
    unittest.main()
