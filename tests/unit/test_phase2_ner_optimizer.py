"""Optimizer schedule, scope and accumulation tests; no private corpus."""
import importlib.util
import unittest
from types import SimpleNamespace

from legal_nlp.modeling.phase2_ner_hpo import (
    REAL_GROUP, baseline_parameters, check_extended_scope, distributions,
)
from legal_nlp.modeling.phase2_ner_optimizer import AccumulatedUpdates, UpdatePlan


def plan(**overrides):
    values = dict(learning_rate=.01, weight_decay=.01, warmup_ratio=.25,
                  lr_scheduler_type="linear", gradient_accumulation_steps=2,
                  batch_size=2, microbatches_per_epoch=3, epochs=4)
    values.update(overrides)
    return UpdatePlan(**values)


class ScheduleTests(unittest.TestCase):
    def test_count_actual_updates_not_microbatches(self):
        p = plan()
        self.assertEqual((p.updates_per_epoch, p.total_updates, p.warmup_updates), (2, 8, 2))
        self.assertEqual(p.record()["nominal_effective_batch_size"], 4)
        self.assertAlmostEqual(p.rate(0), .005)
        self.assertAlmostEqual(p.rate(1), .01)
        self.assertAlmostEqual(p.rate(2), .01)
        self.assertAlmostEqual(p.rate(7), .01 / 6)
        self.assertGreater(p.rate(3), p.rate(4))
        with self.assertRaises(ValueError):
            p.rate(8)

    def test_cosine_and_constant(self):
        p = plan(lr_scheduler_type="cosine", warmup_ratio=0)
        self.assertAlmostEqual(p.rate(0), .01)
        self.assertAlmostEqual(p.rate(4), .005)
        self.assertLess(p.rate(7), p.rate(6))
        constant = plan(lr_scheduler_type="constant", warmup_ratio=0)
        self.assertTrue(all(constant.rate(i) == .01 for i in range(8)))

    def test_both_architectures_and_separate_group(self):
        fake = SimpleNamespace(distributions=SimpleNamespace(
            CategoricalDistribution=tuple,
            FloatDistribution=lambda low, high, **k: (low, high)))
        for arch in ("span_globalpointer", "token_bilou"):
            space = distributions(fake, arch, synthetic=False)
            self.assertEqual(space["weight_decay"], (0., .001, .01, .05, .1))
            self.assertEqual(space["warmup_ratio"], (0., .03, .06, .1))
            self.assertEqual(space["lr_scheduler_type"], ("constant", "linear", "cosine"))
            self.assertEqual(space["gradient_accumulation_steps"], (1, 2, 4))
            self.assertEqual(set(space), set(baseline_parameters(arch)))
            for key, value in baseline_parameters(arch).items():
                if key == "learning_rate":
                    self.assertLessEqual(space[key][0], value)
                    self.assertLessEqual(value, space[key][1])
                else:
                    self.assertIn(value, space[key])
        check_extended_scope(REAL_GROUP, ["bertimbau"], [0], "tune", synthetic=False)
        for group, encs, folds, mode in [
            ("phase2_ner_hpo_span_v2", ["bertimbau"], [0], "tune"),
            (REAL_GROUP, ["norberto"], [0], "tune"),
            (REAL_GROUP, ["bertimbau"], [1], "tune"),
            (REAL_GROUP, ["bertimbau"], [0], "finalize"),
        ]:
            with self.assertRaises(ValueError):
                check_extended_scope(group, encs, folds, mode, synthetic=False)

    def test_partial_accumulation_and_checkpoint_resume(self):
        grads, steps, zeroes, clips = [], [], [], []
        class Loss:
            def __init__(self, value): self.value = value
            def __truediv__(self, divisor): return Loss(self.value / divisor)
            def backward(self): grads.append(self.value)
        class Optimizer:
            def __init__(self): self.param_groups = [{"lr": .01}]
            def zero_grad(self, **kw): zeroes.append(len(grads))
        optimizer = Optimizer()
        runtime = SimpleNamespace(kind="cpu", fixed_shapes=False,
            torch=SimpleNamespace(nn=SimpleNamespace(utils=SimpleNamespace(
                clip_grad_norm_=lambda *a, **kw: clips.append(len(grads))))),
            optimizer_step=lambda opt: steps.append(opt.param_groups[0]["lr"]))
        model = SimpleNamespace(parameters=lambda: [])
        p = plan()
        updates = AccumulatedUpdates(runtime, model, optimizer, p)
        updates.begin_epoch(1)
        with self.assertRaises(ValueError): updates.state_dict()
        for value in (2., 4., 6.): updates.backward(Loss(value))
        row = updates.finish_epoch(1.)
        self.assertEqual(grads, [1., 2., 6.])
        self.assertEqual(zeroes, [0, 2])
        self.assertEqual(clips, [2, 3])
        self.assertEqual(steps, [.005, .01])
        self.assertEqual((row["microbatch_steps"], row["train_steps"]), (3, 2))
        saved = updates.state_dict()
        resumed = AccumulatedUpdates(runtime, model, optimizer, p)
        resumed.load_state_dict(saved, epochs_completed=1)
        resumed.begin_epoch(2)
        for value in (2., 4., 6.): resumed.backward(Loss(value))
        self.assertEqual(resumed.finish_epoch(1.)["optimizer_updates_completed"], 4)
        self.assertEqual(steps, [p.rate(i) for i in range(4)])
        with self.assertRaises(ValueError):
            resumed.load_state_dict(saved, epochs_completed=2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch unavailable")
class TorchAccumulationTests(unittest.TestCase):
    def test_accumulation_matches_explicit_microbatch_average_with_tail(self):
        import torch
        model = torch.nn.Linear(1, 1, bias=False)
        reference = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.zero_()
        reference.load_state_dict(model.state_dict())
        a = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01, foreach=False)
        b = torch.optim.AdamW(reference.parameters(), lr=.01, weight_decay=.01, foreach=False)
        runtime = SimpleNamespace(kind="cpu", fixed_shapes=False, torch=torch,
                                  optimizer_step=lambda opt: opt.step())
        p = plan(epochs=1, warmup_ratio=0, lr_scheduler_type="constant")
        u = AccumulatedUpdates(runtime, model, a, p)
        x = torch.tensor([[1.], [2.], [3.]])
        y = torch.tensor([[.1], [.2], [.3]])
        u.begin_epoch(1)
        for i in range(3): u.backward((model(x[i:i+1])-y[i:i+1]).square().mean())
        u.finish_epoch(1.)
        for start, end in ((0, 2), (2, 3)):
            b.zero_grad(set_to_none=True)
            loss = (reference(x[start:end])-y[start:end]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), 1., error_if_nonfinite=True)
            b.step()
        self.assertTrue(torch.allclose(model.weight, reference.weight, rtol=1e-6, atol=1e-7))


if __name__ == "__main__":
    unittest.main()
