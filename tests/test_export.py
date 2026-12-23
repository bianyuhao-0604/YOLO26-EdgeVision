import json
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from export.export_onnx import copy_file_new, export_onnx, main


class ExportTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "model.pt"
        self.model.write_bytes(b"source-model")

    def tearDown(self):
        self.temp.cleanup()

    def test_copy_file_new_refuses_existing_destination(self):
        source = self.root / "source.onnx"
        source.write_bytes(b"onnx")
        destination = self.root / "destination.onnx"
        copy_file_new(source, destination)
        with self.assertRaises(FileExistsError):
            copy_file_new(source, destination)
        self.assertEqual(destination.read_bytes(), b"onnx")

    def test_dry_run_does_not_load_model_or_create_output(self):
        output = self.root / "candidate.onnx"
        result = export_onnx(
            self.model, output, dry_run=True,
            yolo_factory=lambda path: self.fail("model loaded")
        )
        self.assertEqual(result["config"]["opset"], 17)
        self.assertFalse(output.exists())

    def test_export_uses_temporary_copy_and_writes_manifest(self):
        calls = []

        def factory(path):
            def export(**kwargs):
                calls.append((path, kwargs))
                exported = Path(path).with_suffix(".onnx")
                exported.write_bytes(b"new-onnx")
                return str(exported)
            return SimpleNamespace(export=export)

        original = self.model.read_bytes()
        output = self.root / "artifacts" / "candidate.onnx"
        result = export_onnx(
            self.model, output, imgsz=640, batch=1,
            yolo_factory=factory,
        )

        self.assertEqual(output.read_bytes(), b"new-onnx")
        self.assertEqual(self.model.read_bytes(), original)
        self.assertNotEqual(Path(calls[0][0]).resolve(), self.model.resolve())
        self.assertEqual(calls[0][1]["format"], "onnx")
        self.assertFalse(calls[0][1]["dynamic"])
        self.assertFalse(calls[0][1]["nms"])
        manifest = json.loads(result["manifest"].read_text(encoding="utf-8"))
        self.assertEqual(manifest["output"]["sha256"], result["output_sha256"])

    def test_export_refuses_existing_output_or_manifest(self):
        output = self.root / "candidate.onnx"
        output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            export_onnx(self.model, output)

        output.unlink()
        output.with_suffix(".manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            export_onnx(self.model, output)

    def test_main_supports_dry_run(self):
        result = main([
            "--model", str(self.model),
            "--output", str(self.root / "cli.onnx"),
            "--dry-run",
        ])
        self.assertEqual(result["config"]["imgsz"], 640)

    @patch("training.evaluate.metadata.version")
    def test_export_handles_missing_package_versions(self, version):
        version.side_effect = metadata.PackageNotFoundError

        def factory(path):
            def export(**kwargs):
                exported = Path(path).with_suffix(".onnx")
                exported.write_bytes(b"onnx")
                return str(exported)
            return SimpleNamespace(export=export)

        output = self.root / "lightweight.onnx"
        result = export_onnx(self.model, output, yolo_factory=factory)
        payload = json.loads(result["manifest"].read_text(encoding="utf-8"))
        self.assertEqual(payload["environment"]["torch"], "unknown")
        self.assertEqual(payload["environment"]["ultralytics"], "unknown")


if __name__ == "__main__":
    unittest.main()
