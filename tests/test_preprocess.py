import unittest

import numpy as np

from inference.onnx_detector import ONNXDetector


class PreprocessTest(unittest.TestCase):

    def setUp(self):
        self.detector = ONNXDetector.__new__(ONNXDetector)
        self.detector.input_h = 4
        self.detector.input_w = 4

    def test_output_shape_dtype_and_rgb_conversion(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        image[:, :] = (0, 0, 255)

        tensor, ratio, left, top = self.detector.preprocess(image)

        self.assertEqual(tensor.shape, (1, 3, 4, 4))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        self.assertEqual((ratio, left, top), (2.0, 0, 0))
        self.assertEqual(float(tensor[0, 0, 0, 0]), 1.0)
        self.assertEqual(float(tensor[0, 2, 0, 0]), 0.0)

    def test_letterbox_uses_centered_gray_padding(self):
        image = np.zeros((2, 4, 3), dtype=np.uint8)

        tensor, ratio, left, top = self.detector.preprocess(image)

        self.assertEqual((ratio, left, top), (1.0, 0, 1))
        self.assertTrue(np.all(tensor[:, :, 0, :] == 114 / 255))
        self.assertTrue(np.all(tensor[:, :, 3, :] == 114 / 255))
        self.assertTrue(np.all(tensor[:, :, 1:3, :] == 0))


if __name__ == "__main__":
    unittest.main()
