import base64
import json
from urllib.request import Request, urlopen

import cv2
import numpy as np


def decode_frame(payload):
    encoded = base64.b64decode(payload["image_jpeg"])
    buffer = np.frombuffer(encoded, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Received an invalid JPEG frame")
    metadata = {
        "frame_id": payload["frame_id"],
        "detections": payload["detections"],
        "timing": payload["timing"],
    }
    return image, metadata


def post_json(url, payload, opener=urlopen):
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener(request) as response:
        return json.loads(response.read().decode("utf-8"))
