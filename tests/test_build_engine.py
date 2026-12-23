import tempfile
import unittest
from pathlib import Path

from export.build_engine import build_engine, build_trtexec_command, main


class BuildEngineTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.onnx = self.root / "model.onnx"
        self.onnx.write_bytes(b"onnx")

    def tearDown(self):
        self.temp.cleanup()

    def test_fp32_command_disables_tf32(self):
        command = build_trtexec_command(
            self.onnx, self.root / "model_fp32.engine", fp16=False
        )
        self.assertIn("--noTF32", command)
        self.assertNotIn("--fp16", command)

    def test_fp16_command_enables_fp16(self):
        command = build_trtexec_command(
            self.onnx, self.root / "model_fp16.engine", fp16=True
        )
        self.assertIn("--fp16", command)
        self.assertNotIn("--noTF32", command)

    def test_dry_run_does_not_execute(self):
        result = build_engine(
            self.onnx, self.root / "new.engine", dry_run=True,
            runner=lambda *args, **kwargs: self.fail("runner called")
        )
        self.assertTrue(
            any(arg.startswith("--saveEngine=") for arg in result["command"])
        )

    def test_existing_engine_is_rejected(self):
        engine = self.root / "existing.engine"
        engine.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            build_engine(self.onnx, engine)

    def test_build_invokes_trtexec(self):
        calls = []
        engine = self.root / "new.engine"

        def runner(command, check):
            calls.append((command, check))
            engine.write_bytes(b"engine")

        result = build_engine(self.onnx, engine, runner=runner)
        self.assertEqual(result, engine)
        self.assertTrue(calls[0][1])
        self.assertEqual(engine.read_bytes(), b"engine")

    def test_main_supports_dry_run(self):
        result = main([
            "--onnx", str(self.onnx),
            "--output", str(self.root / "cli.engine"),
            "--dry-run",
        ])
        self.assertIn("--noTF32", result["command"])


if __name__ == "__main__":
    unittest.main()
