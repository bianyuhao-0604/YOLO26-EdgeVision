import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks import benchmark_onnx, benchmark_tensorrt
from benchmarks.benchmark_utils import benchmark_detector, summarize_latencies


class BenchmarkTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image = np.zeros((8, 8, 3), dtype=np.uint8)
        self.calls = []

        def infer(image):
            self.calls.append(image)
            return [], {
                "preprocess_ms": 1.0,
                "inference_ms": 2.0,
                "postprocess_ms": 1.0,
                "total_ms": float(len(self.calls)),
            }

        self.detector = infer

    def tearDown(self):
        self.temp.cleanup()

    def test_summarize_latencies(self):
        result = summarize_latencies([1, 2, 3, 4])
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["mean_ms"], 2.5)
        self.assertEqual(result["p50_ms"], 2.5)
        self.assertAlmostEqual(result["p95_ms"], 3.85)
        self.assertEqual(result["fps"], 400.0)

    def test_benchmark_detector_warms_up_and_measures(self):
        result = benchmark_detector(
            self.detector, self.image, warmup=2, iterations=3
        )
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(result["total_ms"]["count"], 3)
        self.assertEqual(result["total_ms"]["mean_ms"], 4.0)
        self.assertEqual(result["component_mean_ms"]["inference_ms"], 2.0)

    def test_onnx_cli_writes_new_report(self):
        model = self.root / "model.onnx"
        model.write_bytes(b"onnx")
        output = self.root / "report.json"
        benchmark_onnx.main([
            "--model", str(model),
            "--image", "fake.jpg",
            "--output", str(output),
            "--warmup", "1",
            "--iterations", "2",
        ], detector_factory=lambda path, conf: self.detector,
           image_loader=lambda path: self.image)
        payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["backend"], "onnxruntime-cpu")
        self.assertEqual(payload["results"]["total_ms"]["count"], 2)
        with self.assertRaises(FileExistsError):
            benchmark_onnx.main([
                "--model", str(model), "--image", "fake.jpg",
                "--output", str(output), "--warmup", "0",
                "--iterations", "1",
            ], detector_factory=lambda path, conf: self.detector,
               image_loader=lambda path: self.image)

    def test_tensorrt_cli_closes_detector(self):
        engine = self.root / "model.engine"
        engine.write_bytes(b"engine")
        output = self.root / "report.json"
        closed = []

        class FakeDetector:
            def infer(self, image):
                return self_detections, self_timing

            def close(self):
                closed.append(True)

        self_detections = []
        self_timing = {
            "preprocess_ms": 1.0, "inference_ms": 2.0,
            "postprocess_ms": 1.0, "total_ms": 4.0,
        }
        benchmark_tensorrt.main([
            "--engine", str(engine), "--classes", "classes.yaml",
            "--image", "fake.jpg", "--output", str(output),
            "--warmup", "0", "--iterations", "1",
        ], detector_factory=lambda path, classes, conf: FakeDetector(),
           image_loader=lambda path: self.image)
        self.assertEqual(closed, [True])
        self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
