import unittest
from pathlib import Path

import cv2
import numpy as np

from inference.onnx_detector import ONNXDetector


ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = ROOT / "assets" / "demo" / "bus.jpg"
MODEL_PATHS = [
    ROOT / "deployment" / "models" / "yolo26n_baseline.onnx",
    ROOT / "deployment" / "models" / "yolo26n_coco_finetune.onnx",
]


@unittest.skipUnless(
    IMAGE_PATH.is_file() and all(path.is_file() for path in MODEL_PATHS),
    "Local ONNX models or the sample image are not available."
)
class ONNXIntegrationTest(unittest.TestCase):

    def test_models_have_compatible_io_and_finite_detections(self):
        image = cv2.imread(str(IMAGE_PATH))
        self.assertIsNotNone(image)
        signatures = []

        for model_path in MODEL_PATHS:
            with self.subTest(model=model_path.name):
                detector = ONNXDetector(str(model_path))
                signature = (
                    [(item.name, item.shape, item.type)
                     for item in detector.session.get_inputs()],
                    [(item.name, item.shape, item.type)
                     for item in detector.session.get_outputs()],
                )
                signatures.append(signature)

                tensor, ratio, left, top = detector.preprocess(image)
                output = detector.session.run(
                    detector.output_names,
                    {detector.input_name: tensor}
                )[0]

                self.assertEqual(tensor.shape, (1, 3, 640, 640))
                self.assertEqual(output.shape, (1, 1000, 6))
                self.assertEqual(output.dtype, np.float32)
                self.assertTrue(np.isfinite(output).all())

                detections = detector.postprocess(
                    output, ratio, left, top, image.shape
                )
                self.assertGreater(len(detections), 0)
                for detection in detections:
                    self.assertGreaterEqual(
                        detection["confidence"], detector.conf_threshold
                    )
                    self.assertTrue(np.isfinite(detection["bbox"]).all())

                rendered = detector.draw(image, detections)
                self.assertEqual(rendered.shape, image.shape)

        self.assertEqual(signatures[0], signatures[1])


if __name__ == "__main__":
    unittest.main()
