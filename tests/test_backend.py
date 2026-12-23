import base64
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.services.detection_service import DetectionService


class BackendTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.closed = []
        packets = iter([(1, np.zeros((4, 4, 3), dtype=np.uint8))])
        self.camera = type("FakeCamera", (), {
            "read": lambda self, timeout: next(packets, None),
            "captured": 1,
            "dropped": 0,
            "close": lambda self, closed=self.closed: closed.append("camera"),
        })()
        self.detector = type("FakeDetector", (), {
            "conf_threshold": 0.25,
            "infer": lambda self, image: ([], {
                "preprocess_ms": 1.0,
                "inference_ms": 2.0,
                "postprocess_ms": 1.0,
                "total_ms": 4.0,
            }),
            "close": lambda self, closed=self.closed: closed.append("detector"),
        })()

    def tearDown(self):
        self.temp.cleanup()

    def make_service(self):
        return DetectionService(
            detector_factory=lambda *args: self.detector,
            camera_factory=lambda source: self.camera,
        )

    def test_service_processes_latest_frame_and_stops(self):
        service = self.make_service()
        service.start("engine", "classes", 0)
        latest = service.get_latest(since=0, timeout=1)
        self.assertIsNotNone(latest)
        self.assertEqual(latest["frame_id"], 1)
        service.set_confidence(0.4)
        self.assertEqual(self.detector.conf_threshold, 0.4)
        self.assertEqual(service.status()["dropped_frames"], 0)
        service.stop()
        service.stop()
        self.assertEqual(self.closed, ["camera", "detector"])

    def test_service_rejects_duplicate_start_and_invalid_confidence(self):
        service = self.make_service()
        with self.assertRaises(ValueError):
            service.set_confidence(1.1)
        service.start("engine", "classes", 0)
        with self.assertRaises(RuntimeError):
            service.start("engine", "classes", 0)
        service.stop()

    @unittest.skipUnless(
        importlib.util.find_spec("fastapi"), "FastAPI is not installed"
    )
    def test_fastapi_health_start_config_and_stop(self):
        from fastapi.testclient import TestClient
        from backend.main import create_app

        service = self.make_service()
        client = TestClient(create_app(service))
        self.assertEqual(client.get("/health").status_code, 200)
        response = client.post("/api/start", json={
            "engine": "engine", "classes": "classes", "source": 0,
            "confidence": 0.25,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            client.patch("/api/config", json={"confidence": 0.4}).status_code,
            200,
        )
        self.assertEqual(client.post("/api/stop").status_code, 200)

    @unittest.skipUnless(
        importlib.util.find_spec("fastapi"), "FastAPI is not installed"
    )
    def test_fastapi_websocket_streams_jpeg(self):
        from fastapi.testclient import TestClient
        from backend.main import create_app

        client = TestClient(create_app(self.make_service()))
        response = client.post("/api/start", json={
            "engine": "engine", "classes": "classes", "source": 0,
            "confidence": 0.25,
        })
        self.assertEqual(response.status_code, 200)
        with client.websocket_connect("/ws/detections") as websocket:
            payload = websocket.receive_json()
        self.assertEqual(payload["frame_id"], 1)
        self.assertGreater(len(base64.b64decode(payload["image_jpeg"])), 0)
        client.post("/api/stop")


if __name__ == "__main__":
    unittest.main()
