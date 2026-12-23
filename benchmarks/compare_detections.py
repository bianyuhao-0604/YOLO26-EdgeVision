import argparse

import cv2
import numpy as np

from inference.tensorrt_detector import TensorRTDetector
from training.evaluate import write_json_new


def box_iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def compare_detections(reference, candidate, iou_threshold=0.5):
    pairs = []
    for ref_index, ref in enumerate(reference):
        for cand_index, cand in enumerate(candidate):
            iou = box_iou(ref["bbox"], cand["bbox"])
            if iou >= iou_threshold:
                pairs.append((iou, ref_index, cand_index))
    pairs.sort(reverse=True)

    used_reference = set()
    used_candidate = set()
    matched = 0
    class_mismatch = 0
    ious = []
    confidence_deltas = []
    for iou, ref_index, cand_index in pairs:
        if ref_index in used_reference or cand_index in used_candidate:
            continue
        used_reference.add(ref_index)
        used_candidate.add(cand_index)
        ref = reference[ref_index]
        cand = candidate[cand_index]
        if ref["class_id"] != cand["class_id"]:
            class_mismatch += 1
            continue
        matched += 1
        ious.append(iou)
        confidence_deltas.append(
            abs(float(ref["confidence"]) - float(cand["confidence"]))
        )

    return {
        "reference_count": len(reference),
        "candidate_count": len(candidate),
        "matched": matched,
        "missing": len(reference) - matched - class_mismatch,
        "extra": len(candidate) - matched - class_mismatch,
        "class_mismatch": class_mismatch,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "mean_confidence_delta": (
            float(np.mean(confidence_deltas)) if confidence_deltas else 0.0
        ),
    }


def compare_detectors(reference, candidate, images, iou_threshold=0.5):
    per_image = []
    for image in images:
        reference_detections, _ = reference.infer(image)
        candidate_detections, _ = candidate.infer(image)
        per_image.append(compare_detections(
            reference_detections,
            candidate_detections,
            iou_threshold=iou_threshold,
        ))

    keys = ["matched", "missing", "extra", "class_mismatch"]
    result = {key: sum(item[key] for item in per_image) for key in keys}
    matched_ious = [item["mean_iou"] for item in per_image if item["matched"]]
    result.update({
        "image_count": len(images),
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "per_image": per_image,
    })
    return result


def main(argv=None, detector_factory=None, image_loader=cv2.imread):
    parser = argparse.ArgumentParser(
        description="Compare two TensorRT engines on identical input images."
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--classes", default="configs/coco_local.yaml")
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    if detector_factory is None:
        detector_factory = TensorRTDetector
    reference = detector_factory(args.reference, args.classes, args.conf)
    candidate = detector_factory(args.candidate, args.classes, args.conf)
    try:
        images = []
        for path in args.image:
            image = image_loader(path)
            if image is None:
                raise FileNotFoundError(path)
            images.append(image)
        results = compare_detectors(
            reference, candidate, images, iou_threshold=args.iou
        )
    finally:
        reference.close()
        candidate.close()

    payload = {
        "schema_version": 1,
        "reference": args.reference,
        "candidate": args.candidate,
        "images": args.image,
        "iou_threshold": args.iou,
        "confidence": args.conf,
        "results": results,
        "metric_scope": "detection-consistency-not-coco-map",
    }
    output = write_json_new(args.output, payload)
    print(f"Detection comparison saved: {output}")
    return output


if __name__ == "__main__":
    main()
