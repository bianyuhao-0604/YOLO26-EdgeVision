import base64
import json
import unittest

import cv2
import numpy as np

from frontend.protocol import decode_frame, post_json


class FrontendProtocolTest(unittest.TestCase):

    def test_decode_frame_restores_jpeg_and_metadata(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        payload = {
            "frame_id": 7,
            "detections": [],
            "timing": {"total_ms": 4.0},
            "image_jpeg": base64.b64encode(encoded.tobytes()).decode("ascii"),
        }

        decoded, metadata = decode_frame(payload)
        self.assertEqual(decoded.shape, image.shape)
        self.assertEqual(metadata["frame_id"], 7)

    def test_post_json_uses_json_http_contract(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"running": true}'

        calls = []

        def opener(request):
            calls.append(request)
            return Response()

        result = post_json(
            "http://localhost:8000/api/start",
            {"engine": "model.engine"},
            opener=opener,
        )
        self.assertEqual(result, {"running": True})
        self.assertEqual(calls[0].get_method(), "POST")
        self.assertEqual(
            json.loads(calls[0].data.decode("utf-8"))["engine"],
            "model.engine",
        )


if __name__ == "__main__":
    unittest.main()
