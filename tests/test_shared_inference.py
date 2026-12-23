import unittest

import numpy as np

from inference.onnx_detector import ONNXDetector
from inference.postprocess import postprocess_predictions
from inference.preprocess import preprocess_image


class SharedInferenceTest(unittest.TestCase):

    def test_shared_preprocess_matches_verified_onnx_preprocess(self):
        detector = ONNXDetector.__new__(ONNXDetector)
        detector.input_h = 8
        detector.input_w = 8
        image = np.arange(4 * 12 * 3, dtype=np.uint8).reshape(4, 12, 3)

        actual = preprocess_image(image, 8, 8)
        expected = detector.preprocess(image)

        self.assertTrue(np.array_equal(actual[0], expected[0]))
        self.assertEqual(actual[1:], expected[1:])

    def test_shared_postprocess_matches_verified_onnx_postprocess(self):
        detector = ONNXDetector.__new__(ONNXDetector)
        detector.conf_threshold = 0.25
        detector.names = {0: "person"}
        output = np.array([[
            [10, 20, 60, 90, 0.9, 0],
            [0, 0, 20, 20, np.nan, 0],
            [0, 0, 20, 20, 0.1, 0],
        ]], dtype=np.float32)
        args = (0.5, 4, 6, (200, 300, 3))

        actual = postprocess_predictions(
            output, *args, conf_threshold=0.25, names={0: "person"}
        )
        expected = detector.postprocess(output, *args)

        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
