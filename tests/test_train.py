import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from training.train import main, train_model


class TrainTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "model.pt"
        self.model.write_bytes(b"source-model")

    def tearDown(self):
        self.temp.cleanup()

    def test_dry_run_returns_configuration_without_loading_model(self):
        run_dir = self.root / "new-run"
        result = train_model(
            self.model, "data.yaml", run_dir,
            dry_run=True,
            yolo_factory=lambda path: self.fail("model loaded"),
        )

        self.assertEqual(result["config"]["data"], "data.yaml")
        self.assertEqual(result["config"]["project"], str(self.root.resolve()))
        self.assertEqual(result["config"]["name"], "new-run")
        self.assertFalse(result["config"]["exist_ok"])
        self.assertFalse(run_dir.exists())

    def test_existing_run_directory_is_rejected(self):
        run_dir = self.root / "existing"
        run_dir.mkdir()
        with self.assertRaises(FileExistsError):
            train_model(
                self.model, "data.yaml", run_dir,
                yolo_factory=lambda path: self.fail("model loaded")
            )

    def test_training_writes_provenance_manifest(self):
        calls = []

        def factory(path):
            def train(**kwargs):
                calls.append(kwargs)
                run_dir = Path(kwargs["project"]) / kwargs["name"]
                run_dir.mkdir(parents=True)
                return "fake-results"
            return SimpleNamespace(train=train)

        run_dir = self.root / "training-output"
        result = train_model(
            self.model, "data.yaml", run_dir,
            epochs=2, fraction=0.1, device="cpu",
            yolo_factory=factory,
        )

        self.assertEqual(calls[0]["epochs"], 2)
        self.assertEqual(calls[0]["fraction"], 0.1)
        manifest = json.loads(result["manifest"].read_text(encoding="utf-8"))
        self.assertEqual(manifest["source_model"]["sha256"], result["source_sha256"])
        self.assertEqual(manifest["config"]["device"], "cpu")

    def test_main_supports_dry_run(self):
        result = main([
            "--model", str(self.model),
            "--data", "data.yaml",
            "--run-dir", str(self.root / "cli-run"),
            "--dry-run",
        ])
        self.assertEqual(result["config"]["imgsz"], 640)

    def test_relative_run_directory_uses_absolute_project(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            result = train_model(
                Path("model.pt"), "data.yaml", Path("runs/relative"),
                dry_run=True,
            )
            self.assertTrue(Path(result["config"]["project"]).is_absolute())
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
