"""Regression checks for the Colab entry point; no cloud hardware or corpus."""
import ast
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/phase2_ner_colab_optuna.ipynb"


def code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def source_containing(marker):
    matches = [
        "".join(cell["source"])
        for cell in code_cells()
        if marker in "".join(cell["source"])
    ]
    if len(matches) != 1:
        raise AssertionError(f"Expected one cell containing {marker!r}")
    return matches[0]


def fake_zip(path, additions=None):
    members = {
        r"provisional_2026_12_28\annotations.jsonl": b"{}\n",
        r"provisional_2026_12_28\documents.jsonl": b"{}\n",
        r"provisional_2026_12_28\dataset_manifest.json": b"{}",
        r"provisional_2026_12_28\effective_labels.json": b"{}",
        r"provisional_2026_12_28\phase2_evidence\sample.json": b"{}",
        "phase2_ner_ab_silver_contract_v1.json": b"{}",
        "phase2_ner_colab_dual_atomic_preflight_20261229_103822.json": b"{}",
    }
    members.update(additions or {})
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


class NotebookTests(unittest.TestCase):
    def test_clean_executable_cells_and_order(self):
        cells = code_cells()
        self.assertEqual(len(cells), 10)
        for i, cell in enumerate(cells):
            compile("".join(cell["source"]), f"cell-{i}", "exec")
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
        sources = ["".join(cell["source"]) for cell in cells]
        markers = [
            'torch.cuda.is_available()', 'drive.mount("/content/drive")',
            "def extract_private_zip(", "symlink_to(", '"pip", "install", "-e"',
            'torch.device({RUNTIME!r})', "def validate_smoke(",
            "START_HPO = False", "threshold_calibration", "START_SUMMARY = False",
        ]
        for marker, source in zip(markers, sources):
            self.assertIn(marker, source)

    def test_windows_zip_extracts_and_reopens_without_archive(self):
        cell = source_containing("def extract_private_zip(")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "phase2_colab_inputs_fixture.zip"
            fake_zip(archive)
            ns = {"HARDWARE_OK": True, "DRIVE_ROOT": root, "Path": Path}
            exec(cell, ns)
            self.assertTrue(ns["DATA_OK"])
            data = root / "processed"
            snapshot = data / "provisional_2026_12_28"
            self.assertTrue((snapshot / "phase2_evidence/sample.json").is_file())
            self.assertEqual((snapshot / "annotations.jsonl").read_bytes(), b"{}\n")
            self.assertFalse(any("\\" in p.name for p in data.rglob("*")))
            archive.unlink()
            exec(cell, ns)
            self.assertTrue(ns["DATA_OK"])

    def test_partial_extraction_matches_or_rejects_existing_content(self):
        cell = source_containing("def extract_private_zip(")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "phase2_colab_inputs_fixture.zip"
            fake_zip(archive)
            data = root / "processed"
            snapshot = data / "provisional_2026_12_28"
            snapshot.mkdir(parents=True)
            existing = snapshot / "annotations.jsonl"
            existing.write_bytes(b"different")
            ns = {"HARDWARE_OK": True, "DRIVE_ROOT": root, "Path": Path}
            with self.assertRaisesRegex(AssertionError, "Arquivo divergente"):
                exec(cell, ns)
            self.assertEqual(existing.read_bytes(), b"different")
            self.assertFalse((snapshot / "documents.jsonl").exists())
            existing.write_bytes(b"{}\n")
            exec(cell, ns)
            self.assertTrue(ns["DATA_OK"])

    def test_rejects_traversal_before_extracting(self):
        cell = source_containing("def extract_private_zip(")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_zip(root / "phase2_colab_inputs_fixture.zip", {r"..\escaped.txt": b"unsafe"})
            ns = {"HARDWARE_OK": True, "DRIVE_ROOT": root, "Path": Path}
            with self.assertRaisesRegex(ValueError, "Caminho inválido"):
                exec(cell, ns)
            self.assertFalse((root / "escaped.txt").exists())
            self.assertEqual(list((root / "processed").iterdir()), [])

    def test_hpo_and_summary_disabled_and_guarded(self):
        hpo = source_containing("START_HPO = False")
        summary = source_containing("START_SUMMARY = False")
        ns = {}
        exec(hpo, ns)
        exec(summary, ns)
        self.assertFalse(ns["START_HPO"])
        self.assertFalse(ns["START_SUMMARY"])
        self.assertEqual(ns["GROUP"], "phase2_ner_hpo_span_v2")
        self.assertEqual(ns["MAX_EPOCHS"], 40)
        self.assertEqual(ns["TRIALS"], 2)
        self.assertEqual(ns["ARCHITECTURES"], ["span_globalpointer"])
        self.assertEqual(ns["FOLDS"], [0])
        ns.update(HARDWARE_OK=True, DATA_OK=True, LINK_OK=True,
                  DEPENDENCIES_OK=True, BACKEND_OK=True, SMOKE_REPORT=None)
        with self.assertRaises(AssertionError):
            exec(hpo.replace("START_HPO = False", "START_HPO = True", 1), ns)
        ns.update(SMOKE_REPORT={"synthetic_runtime_smoke_passed": True}, SPAN_V2_SMOKE_OK=False)
        with self.assertRaises(AssertionError):
            exec(hpo.replace("START_HPO = False", "START_HPO = True", 1), ns)

    def test_smoke_rejects_cpu_fallback_and_missing_parameter_updates(self):
        tree = ast.parse(source_containing("def validate_smoke("))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "validate_smoke")
        ns = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<smoke>", "exec"), ns)
        validate = ns["validate_smoke"]
        report = {
            "schema_version": "phase2_ner_runtime_smoke.v1",
            "synthetic_only": True,
            "real_corpus_training_performed": False,
            "runtime": "tpu",
            "backend": "torch_tpu",
            "synthetic_runtime_smoke_passed": True,
            "mlflow_local_run_id": "synthetic-test-id",
            "fixed_shapes": True,
            "architectures": {
                "token_bilou": {"parameter_update_verified": True},
                "span_globalpointer": {"parameter_update_verified": True},
            },
        }
        validate(report, "tpu", "torch_tpu")
        self.assertRaises(AssertionError, validate, dict(report, runtime="cpu"), "tpu", "torch_tpu")
        self.assertRaises(AssertionError, validate, dict(report, fixed_shapes=False), "tpu", "torch_tpu")
        report["architectures"]["span_globalpointer"]["parameter_update_verified"] = False
        self.assertRaises(AssertionError, validate, report, "tpu", "torch_tpu")


if __name__ == "__main__":
    unittest.main()
