import unittest

import numpy as np

from inference.onnx_detector import ONNXDetector


class PostprocessTest(unittest.TestCase):

    def setUp(self):
        self.detector = ONNXDetector.__new__(ONNXDetector)
        self.detector.conf_threshold = 0.25
        self.detector.names = {0: "person"}

    def test_filters_maps_and_clips_end_to_end_predictions(self):
        output = np.array([[
            [10, 20, 110, 120, 0.90, 0],
            [1, 1, 50, 50, 0.10, 0],
            [0, 0, 20, 20, np.nan, 0],
            [-20, -30, 400, 500, 0.80, 1],
            [0, 0, 0, 50, 0.70, 0],
        ]], dtype=np.float32)

        detections = self.detector.postprocess(
            output, ratio=1.0, left=0, top=0,
            original_shape=(200, 300, 3)
        )

        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]["class_name"], "person")
        self.assertEqual(detections[0]["bbox"], [10.0, 20.0, 110.0, 120.0])
        self.assertEqual(detections[1]["class_name"], "1")
        self.assertEqual(detections[1]["bbox"], [0.0, 0.0, 300.0, 200.0])

    def test_padding_and_resize_are_removed(self):
        output = np.array(
            [[[20, 30, 60, 90, 0.25, 0]]], dtype=np.float32
        )

        detections = self.detector.postprocess(
            output, ratio=0.5, left=10, top=20,
            original_shape=(200, 200, 3)
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["bbox"], [20.0, 20.0, 100.0, 140.0])
        self.assertEqual(detections[0]["confidence"], 0.25)

    def test_rejects_unexpected_output_shape(self):
        with self.assertRaises(ValueError):
            self.detector.postprocess(
                np.zeros((1, 84, 8400), dtype=np.float32),
                ratio=1.0, left=0, top=0,
                original_shape=(640, 640, 3)
            )


if __name__ == "__main__":
    unittest.main()
