import base64
import importlib.util
import json
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np


@unittest.skipUnless(
    importlib.util.find_spec("PyQt6") and importlib.util.find_spec("websocket"),
    "PyQt6 or websocket-client is not installed",
)
class GUITest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_window_updates_frame_and_calls_service_controls(self):
        from frontend.main import MainWindow

        window = MainWindow()
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        window.update_frame(image, {
            "frame_id": 3,
            "detections": [{
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.9,
                "bbox": [1, 1, 20, 20],
            }],
            "timing": {"total_ms": 4.0},
        })
        self.assertIn("3", window.status_label.text())
        self.assertIn("FPS", window.status_label.text())
        with patch("frontend.main.post_json") as request:
            window.start_service()
            window.stop_service()
            self.assertEqual(request.call_count, 2)
        window.close()

    def test_websocket_worker_decodes_frames(self):
        from frontend.main import WebSocketWorker

        ok, encoded = cv2.imencode(
            ".jpg", np.zeros((8, 8, 3), dtype=np.uint8)
        )
        payload = json.dumps({
            "frame_id": 1,
            "detections": [],
            "timing": {"total_ms": 4.0},
            "image_jpeg": base64.b64encode(encoded.tobytes()).decode("ascii"),
        })
        worker = WebSocketWorker("ws://fake")

        class Socket:
            def __init__(self):
                self.received = False
                self.closed = False

            def recv(self):
                self.received = True
                worker._running = False
                return payload

            def close(self):
                self.closed = True

        socket = Socket()
        worker._websocket_factory = lambda url: socket
        frames = []
        worker.frame_received.connect(
            lambda image, metadata: frames.append(metadata["frame_id"])
        )
        worker.run()
        self.assertEqual(frames, [1])
        self.assertTrue(socket.closed)


if __name__ == "__main__":
    unittest.main()
