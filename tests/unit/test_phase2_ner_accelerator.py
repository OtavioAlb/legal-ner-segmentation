"""Offline runtime selection, padding contracts and optional numerical parity."""
import importlib.util
import sys
import unittest
from types import ModuleType, SimpleNamespace

from _mock_modules import patch_module_entries

from legal_nlp.modeling.phase2_ner_accelerator import (
    Runtime, pad_indices, pad_token_batch, pad_window, select_runtime,
)
from legal_nlp.modeling.phase2_ner_experiment_support import hardware_inventory
from legal_nlp.modeling.phase2_ner_runtime_smoke import (
    LABELS, MAX_LENGTH, STRIDE, VOCAB, SmokeTokenizer, fixtures,
)
from legal_nlp.modeling.phase2_ner_a_full_train import prepare_full_training
from legal_nlp.modeling.phase2_ner_b_globalpointer import (
    document_geometry, candidate_pairs, padded_span_loss, span_loss,
)


def fake_torch(*, cuda=False, native=False, synchronize=lambda: None):
    def device(value):
        return SimpleNamespace(type=value.split(":")[0], name=value)
    return SimpleNamespace(
        device=device,
        cuda=SimpleNamespace(is_available=lambda: cuda, device_count=lambda: int(cuda),
                             synchronize=lambda _: synchronize()),
        accelerator=SimpleNamespace(current_accelerator=lambda: device("tpu"),
                                    is_available=lambda: native, synchronize=synchronize))


class RuntimeSelectionTests(unittest.TestCase):
    def test_native_tpu_preferred_even_with_cuda(self):
        seen, sync = [], []
        torch = fake_torch(cuda=True, native=True, synchronize=lambda: sync.append(True))

        def importer(name):
            seen.append(name)
            return torch if name == "torch" else SimpleNamespace()

        rt = select_runtime(importer=importer, environ={"TPU_VISIBLE_DEVICES": "0"})
        self.assertEqual(rt.kind, "tpu")
        self.assertEqual(rt.backend, "torch_tpu")
        self.assertTrue(rt.fixed_shapes)
        self.assertEqual(seen, ["torch", "torch_tpu"])
        called = []
        rt.optimizer_step(SimpleNamespace(step=lambda: called.append(True)))
        self.assertEqual(called, [True])
        self.assertEqual(sync, [True])
        self.assertEqual(hardware_inventory(importer, {"TPU_VISIBLE_DEVICES": "0"})["tpu_backend"],
                         "torch_tpu")

    def test_absent_native_falls_back_to_legacy_xla(self):
        sync = []
        torch = fake_torch(cuda=True)
        xla_rt = SimpleNamespace(device_type=lambda: "TPU", is_spmd=lambda: False)
        xla = SimpleNamespace(device=lambda: SimpleNamespace(type="xla"),
                              sync=lambda *, wait: sync.append(wait))

        def importer(name):
            if name == "torch_tpu":
                raise ModuleNotFoundError("not installed", name="torch_tpu")
            return {"torch": torch, "torch_xla.runtime": xla_rt, "torch_xla": xla}[name]

        rt = select_runtime(importer=importer, environ={"PJRT_DEVICE": "TPU"})
        self.assertEqual(rt.backend, "xla")
        rt.synchronize()
        self.assertEqual(sync, [True])

    def test_broken_native_never_silently_falls_back_to_xla_or_cpu(self):
        seen = []

        def importer(name):
            seen.append(name)
            if name == "torch_tpu":
                raise ModuleNotFoundError("broken dependency", name="libtpu")
            return fake_torch(cuda=True)

        with self.assertRaises(ModuleNotFoundError):
            select_runtime(importer=importer, environ={"TPU_NAME": "advertised"})
        self.assertEqual(seen, ["torch", "torch_tpu"])
        self.assertEqual(select_runtime("cuda", importer=importer, environ={}).kind, "cuda")

    def test_gpu_and_cpu_do_not_import_tpu(self):
        seen = []

        def importer(name):
            seen.append(name)
            return fake_torch(cuda=True)

        self.assertEqual(select_runtime(importer=importer, environ={}).kind, "cuda")
        self.assertEqual(select_runtime("cpu", importer=importer, environ={}).kind, "cpu")
        self.assertEqual(seen, ["torch", "torch"])
        with self.assertRaises(RuntimeError):
            select_runtime("cuda", importer=lambda _: fake_torch(), environ={})


class StaticShapeTests(unittest.TestCase):
    def test_token_dummy_rows_have_no_supervision(self):
        collated = {"input_ids": [[1, 7, 2]], "attention_mask": [[1, 1, 1]],
                    "targets": [[-100, 2, -100]], "weights": [[0., 1., 0.]]}
        result = pad_token_batch(collated, pad_id=0, length=5, batch_size=2)
        self.assertEqual(result["input_ids"], [[1, 7, 2, 0, 0], [1, 0, 0, 0, 0]])
        self.assertEqual(result["attention_mask"], [[1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
        self.assertEqual(result["targets"][1], [-100] * 5)
        self.assertEqual(result["weights"][1], [0.] * 5)
        self.assertEqual(sum(map(sum, result["weights"])), 1.)
        self.assertEqual(collated["input_ids"], [[1, 7, 2]])
        with self.assertRaises(ValueError):
            pad_window([1, 2], [1], pad_id=0, length=3)

    def test_sparse_padding_has_exact_mask(self):
        idx, mask = pad_indices([(1, 2, 3, 4)], capacity=3, columns=4)
        self.assertEqual(idx, [[1, 2, 3, 4], [0] * 4, [0] * 4])
        self.assertEqual(mask, [1., 0., 0.])
        self.assertEqual(pad_indices([], capacity=1, columns=3), ([[0, 0, 0]], [0.]))
        with self.assertRaises(ValueError):
            pad_indices([(1,), (2,)], capacity=1, columns=1)

    def test_smoke_fixture_exercises_short_batch_and_all_candidates(self):
        docs, ann, train, held = fixtures()
        rows, counts = prepare_full_training(
            SmokeTokenizer(), docs, train, held, ann, {}, VOCAB,
            max_length=MAX_LENGTH, stride=STRIDE, pseudo_o_per_window=4,
            token_geometry_policy="atomic_v1")
        self.assertEqual(len(rows), 3)
        self.assertEqual(counts["positive_token_targets_per_epoch"], 8)
        self.assertEqual(counts["weak_o_token_targets_per_epoch"], 12)
        _, _, ranges = document_geometry(SmokeTokenizer(), docs[-1],
                                         max_length=MAX_LENGTH, stride=STRIDE, max_width=16)
        self.assertEqual(sum(len(list(candidate_pairs(r))) for r in ranges), 136)


class ModuleIsolationTests(unittest.TestCase):
    def test_mock_restores_only_named_modules_even_on_exception(self):
        existing = "_ner_test_existing"
        missing = "_ner_test_absent"
        loaded = "_ner_test_late_loaded"
        self.assertTrue(all(name not in sys.modules for name in (existing, missing, loaded)))
        original = ModuleType(existing)
        late = ModuleType(loaded)
        sys.modules[existing] = original
        try:
            with self.assertRaisesRegex(RuntimeError, "example"):
                with patch_module_entries({existing: None, missing: ModuleType(missing)}):
                    self.assertIsNone(sys.modules[existing])
                    self.assertIn(missing, sys.modules)
                    sys.modules[loaded] = late
                    raise RuntimeError("example")
            self.assertIs(sys.modules[existing], original)
            self.assertNotIn(missing, sys.modules)
            self.assertIs(sys.modules[loaded], late)
        finally:
            for name in (existing, missing, loaded):
                sys.modules.pop(name, None)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
class TorchParityTests(unittest.TestCase):
    def test_sparse_padding_preserves_loss_and_gradients(self):
        import torch

        class Head:
            def scores(self, logits, batch, first, last):
                return logits[batch, first, last]

        positive = [(0, 1, 2, 0), (0, 1, 2, 1), (1, 0, 1, 0)]
        for weak in ([], [(0, 2, 2)]):
            base = torch.linspace(-1.5, 1.5, 2 * 3 * 3 * len(LABELS)).reshape(
                2, 3, 3, len(LABELS))
            a, b = base.clone().requires_grad_(), base.clone().requires_grad_()
            loss, _, _ = span_loss(torch, Head(), a, positive, weak, weight=.25, device="cpu")
            padded, _, _ = padded_span_loss(
                torch, Head(), b, positive, weak, weight=.25, device="cpu",
                positive_capacity=8, weak_capacity=4)
            # Dense arithmetic only: torch.testing.assert_close may import
            # distributed DTensor even for CPU scalars on newer versions.
            # Check dtype/shape and finite elementwise numerical equivalence.
            self.assertEqual(loss.shape, padded.shape)
            self.assertEqual(loss.dtype, padded.dtype)
            self.assertTrue(torch.isfinite(loss).all().item())
            self.assertTrue(torch.isfinite(padded).all().item())
            self.assertTrue(torch.allclose(loss, padded, rtol=1e-6, atol=1e-7))
            loss.backward()
            padded.backward()
            self.assertEqual(a.grad.shape, b.grad.shape)
            self.assertEqual(a.grad.dtype, b.grad.dtype)
            self.assertTrue(torch.isfinite(a.grad).all().item())
            self.assertTrue(torch.isfinite(b.grad).all().item())
            self.assertTrue(torch.allclose(a.grad, b.grad, rtol=1e-6, atol=1e-7))


if __name__ == "__main__":
    unittest.main()
