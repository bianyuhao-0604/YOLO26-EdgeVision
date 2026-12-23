import json
import os
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from training.evaluate import evaluate_model, extract_metrics, main, write_json_new


class EvaluateTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "model.pt"
        self.model.write_bytes(b"test-model")
        self.results = SimpleNamespace(
            box=SimpleNamespace(
                map=0.4,
                map50=0.6,
                map75=0.5,
                maps=[0.4, 0.3],
                mp=0.7,
                mr=0.8,
            ),
            names={0: "person", 1: "bus"},
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_extract_metrics_includes_per_class_values(self):
        metrics = extract_metrics(self.results)

        self.assertEqual(metrics["mAP50-95"], 0.4)
        self.assertEqual(metrics["mAP50"], 0.6)
        self.assertEqual(metrics["mAP75"], 0.5)
        self.assertEqual(metrics["precision"], 0.7)
        self.assertEqual(metrics["recall"], 0.8)
        self.assertEqual(
            metrics["per_class_mAP50-95"],
            {"person": 0.4, "bus": 0.3},
        )

    def test_extract_metrics_includes_area_ap_when_available(self):
        self.results.area_ap = {
            "metrics/mAP_small(B)": 0.2,
            "metrics/mAP_medium(B)": 0.4,
            "metrics/mAP_large(B)": 0.6,
        }
        metrics = extract_metrics(self.results)
        self.assertEqual(metrics["AP small"], 0.2)
        self.assertEqual(metrics["AP medium"], 0.4)
        self.assertEqual(metrics["AP large"], 0.6)

    def test_write_json_refuses_to_replace_existing_file(self):
        output = self.root / "report.json"
        write_json_new(output, {"value": 1})
        with self.assertRaises(FileExistsError):
            write_json_new(output, {"value": 2})

        self.assertEqual(json.loads(output.read_text()), {"value": 1})

    def test_evaluate_model_uses_common_val_contract_and_writes_report(self):
        calls = []

        def factory(path):
            model = SimpleNamespace()
            model.val = lambda **kwargs: (
                calls.append(kwargs) or self.results
            )
            return model

        output = self.root / "reports" / "baseline.json"
        report = evaluate_model(
            self.model,
            data="configs/coco_local.yaml",
            output=output,
            imgsz=640,
            batch=8,
            device="cpu",
            yolo_factory=factory,
        )

        self.assertEqual(report, output)
        self.assertEqual(calls[0]["data"], "configs/coco_local.yaml")
        self.assertEqual(calls[0]["project"], str(output.parent.resolve()))
        self.assertEqual(calls[0]["name"], output.stem)
        self.assertFalse(calls[0]["exist_ok"])
        payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["metrics"]["mAP50-95"], 0.4)
        self.assertEqual(payload["model"]["format"], "pt")
        self.assertEqual(len(payload["model"]["sha256"]), 64)

    def test_evaluate_model_refuses_existing_output_and_run_directory(self):
        output = self.root / "report.json"
        output.write_text("{}", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            evaluate_model(
                self.model, "data.yaml", output,
                yolo_factory=lambda path: self.fail("model loaded")
            )

        output.unlink()
        (self.root / "report").mkdir()
        with self.assertRaises(FileExistsError):
            evaluate_model(
                self.model, "data.yaml", output,
                yolo_factory=lambda path: self.fail("model loaded")
            )

    def test_main_parses_and_runs_evaluation(self):
        def factory(path):
            return SimpleNamespace(val=lambda **kwargs: self.results)

        output = self.root / "cli.json"
        main([
            "--model", str(self.model),
            "--data", "data.yaml",
            "--output", str(output),
            "--device", "cpu",
        ], yolo_factory=factory)

        self.assertTrue(output.is_file())

    def test_relative_output_uses_absolute_project_and_artifact_paths(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            calls = []

            def factory(path):
                return SimpleNamespace(
                    val=lambda **kwargs: calls.append(kwargs) or self.results
                )

            output = evaluate_model(
                Path("model.pt"), "data.yaml", Path("reports/relative.json"),
                yolo_factory=factory,
            )
            self.assertTrue(Path(calls[0]["project"]).is_absolute())
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(Path(payload["artifacts"]["run_dir"]).is_absolute())
        finally:
            os.chdir(previous)

    def test_fixed_onnx_rejects_batch_greater_than_one(self):
        model = self.root / "model.onnx"
        model.write_bytes(b"onnx")
        with self.assertRaises(ValueError):
            evaluate_model(
                model, "data.yaml", self.root / "onnx.json",
                batch=8,
                yolo_factory=lambda path: self.fail("model loaded"),
            )

    @patch("training.evaluate.metadata.version")
    def test_missing_package_metadata_is_recorded_as_unknown(self, version):
        version.side_effect = metadata.PackageNotFoundError
        output = evaluate_model(
            self.model, "data.yaml", self.root / "lightweight.json",
            yolo_factory=lambda path: SimpleNamespace(
                val=lambda **kwargs: self.results
            ),
        )
        payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["environment"]["torch"], "unknown")
        self.assertEqual(payload["environment"]["ultralytics"], "unknown")


if __name__ == "__main__":
    unittest.main()
