import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from deployment.jetson.camera_demo import LatestFrameCamera, main, run_camera


class FakeCapture:

    def __init__(self, frames=5):
        self.frames = list(range(frames))
        self.released = False
        self.settings = []

    def set(self, property_id, value):
        self.settings.append((property_id, value))
        return True

    def isOpened(self):
        return True

    def read(self):
        if not self.frames:
            return False, None
        value = self.frames.pop(0)
        return True, np.full((4, 4, 3), value, dtype=np.uint8)

    def release(self):
        self.released = True


class CameraTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_latest_frame_camera_captures_and_closes(self):
        capture = FakeCapture()
        camera = LatestFrameCamera(capture_factory=lambda source: capture)
        try:
            packet = camera.read(timeout=1)
            self.assertIsNotNone(packet)
            time.sleep(0.05)
            self.assertEqual(camera.captured, 5)
        finally:
            camera.close()
        self.assertTrue(capture.released)
        self.assertGreaterEqual(camera.dropped, 0)

    def test_run_camera_processes_frames_and_writes_new_summary(self):
        packets = iter([(1, np.zeros((4, 4, 3), dtype=np.uint8))])
        camera = type("FakeCamera", (), {
            "read": lambda self, timeout: next(packets, None),
            "dropped": 0,
            "captured": 1,
        })()
        detector = type("FakeDetector", (), {
            "infer": lambda self, image: ([], {
                "preprocess_ms": 1.0,
                "inference_ms": 2.0,
                "postprocess_ms": 1.0,
                "total_ms": 4.0,
            })
        })()
        output = self.root / "summary.json"
        result = run_camera(
            camera, detector, max_frames=1, output=output
        )
        self.assertEqual(result["frames"], 1)
        self.assertTrue(output.is_file())
        with self.assertRaises(FileExistsError):
            run_camera(camera, detector, max_frames=1, output=output)

    def test_main_closes_camera_and_detector(self):
        closed = []
        packets = iter([(1, np.zeros((4, 4, 3), dtype=np.uint8))])
        camera = type("FakeCamera", (), {
            "read": lambda self, timeout: next(packets, None),
            "dropped": 0,
            "captured": 1,
            "close": lambda self: closed.append("camera"),
        })()
        detector = type("FakeDetector", (), {
            "infer": lambda self, image: ([], {
                "preprocess_ms": 1.0,
                "inference_ms": 2.0,
                "postprocess_ms": 1.0,
                "total_ms": 4.0,
            }),
            "close": lambda self: closed.append("detector"),
        })()
        main([
            "--engine", "fake.engine", "--headless",
            "--max-frames", "1",
            "--output", str(self.root / "main-summary.json"),
        ], detector_factory=lambda *args: detector,
           camera_factory=lambda source, **kwargs: camera)
        self.assertEqual(closed, ["camera", "detector"])

    def test_camera_configures_capture_and_retries_temporary_failures(self):
        class IntermittentCapture(FakeCapture):
            def __init__(self):
                super().__init__(frames=0)
                self.calls = 0

            def read(self):
                self.calls += 1
                if self.calls == 1:
                    return False, None
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

        capture = IntermittentCapture()
        camera = LatestFrameCamera(
            capture_factory=lambda source: capture,
            width=640,
            height=480,
            fps=30,
            max_consecutive_failures=3,
        )
        try:
            packet = camera.read(timeout=1)
            self.assertIsNotNone(packet)
            self.assertGreaterEqual(camera.read_failures, 1)
            self.assertIn((cv2.CAP_PROP_FRAME_WIDTH, 640), capture.settings)
            self.assertIn((cv2.CAP_PROP_FRAME_HEIGHT, 480), capture.settings)
            self.assertIn((cv2.CAP_PROP_FPS, 30), capture.settings)
        finally:
            camera.close()

    def test_run_camera_supports_duration_limit(self):
        camera = type("FakeCamera", (), {
            "read": lambda self, timeout: (
                1, np.zeros((4, 4, 3), dtype=np.uint8)
            ),
            "dropped": 0,
            "captured": 1,
        })()
        detector = type("FakeDetector", (), {
            "infer": lambda self, image: ([], {
                "preprocess_ms": 1.0,
                "inference_ms": 2.0,
                "postprocess_ms": 1.0,
                "total_ms": 4.0,
            })
        })()
        result = run_camera(
            camera, detector, max_frames=0, duration=0.01
        )
        self.assertGreater(result["frames"], 0)
        self.assertGreaterEqual(result["elapsed_seconds"], 0.01)


if __name__ == "__main__":
    unittest.main()
