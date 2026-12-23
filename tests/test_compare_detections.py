import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.compare_detections import (
    box_iou,
    compare_detections,
    compare_detectors,
    main,
)


class CompareDetectionsTest(unittest.TestCase):

    def detection(self, class_id=0, confidence=0.9, bbox=None):
        return {
            "class_id": class_id,
            "class_name": str(class_id),
            "confidence": confidence,
            "bbox": bbox or [0, 0, 10, 10],
        }

    def test_box_iou(self):
        self.assertAlmostEqual(
            box_iou([0, 0, 10, 10], [0, 0, 5, 10]), 0.5
        )
        self.assertEqual(box_iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)

    def test_compare_detections_matches_iou_and_confidence(self):
        reference = [self.detection()]
        candidate = [
            self.detection(confidence=0.8),
            self.detection(class_id=1, bbox=[20, 20, 30, 30]),
        ]
        result = compare_detections(reference, candidate)
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["missing"], 0)
        self.assertEqual(result["extra"], 1)
        self.assertEqual(result["class_mismatch"], 0)
        self.assertEqual(result["mean_iou"], 1.0)
        self.assertAlmostEqual(result["mean_confidence_delta"], 0.1)

    def test_compare_detections_counts_class_mismatch(self):
        result = compare_detections(
            [self.detection(class_id=0)],
            [self.detection(class_id=1)],
        )
        self.assertEqual(result["matched"], 0)
        self.assertEqual(result["class_mismatch"], 1)

    def test_compare_detectors_aggregates_images(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        detection = self.detection
        reference = type("Detector", (), {
            "infer": lambda self, image: ([detection()], {})
        })()
        candidate = type("Detector", (), {
            "infer": lambda self, image: ([detection()], {})
        })()
        result = compare_detectors(reference, candidate, [image, image])
        self.assertEqual(result["image_count"], 2)
        self.assertEqual(result["matched"], 2)
        self.assertEqual(len(result["per_image"]), 2)

    def test_main_writes_report_and_closes_detectors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference_path = root / "reference.engine"
            candidate_path = root / "candidate.engine"
            reference_path.write_bytes(b"reference")
            candidate_path.write_bytes(b"candidate")
            output = root / "report.json"
            closed = []
            image = np.zeros((8, 8, 3), dtype=np.uint8)
            detection = self.detection

            class Detector:
                def __init__(self, name):
                    self.name = name

                def infer(self, image):
                    return [detection()], {}

                def close(self):
                    closed.append(self.name)

            detector = Detector("detector")
            output_path = main([
                "--reference", str(reference_path),
                "--candidate", str(candidate_path),
                "--image", "fake.jpg",
                "--output", str(output),
            ], detector_factory=lambda *args: detector,
               image_loader=lambda path: image)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["results"]["matched"], 1)
            self.assertEqual(closed, ["detector", "detector"])


if __name__ == "__main__":
    unittest.main()
