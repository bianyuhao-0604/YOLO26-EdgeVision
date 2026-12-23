import numpy as np


def postprocess_predictions(
    output,
    ratio,
    left,
    top,
    original_shape,
    conf_threshold,
    names,
):
    if output.ndim != 3 or output.shape[-1] != 6:
        raise ValueError(f"Unexpected output shape: {output.shape}")

    predictions = output[0]
    valid = np.isfinite(predictions).all(axis=1)
    valid &= predictions[:, 4] >= conf_threshold
    predictions = predictions[valid]

    orig_h, orig_w = original_shape[:2]
    detections = []
    for row in predictions:
        x1, y1, x2, y2, confidence, class_id = row
        class_id = int(class_id)
        x1 = (x1 - left) / ratio
        y1 = (y1 - top) / ratio
        x2 = (x2 - left) / ratio
        y2 = (y2 - top) / ratio

        x1 = float(np.clip(x1, 0, orig_w))
        y1 = float(np.clip(y1, 0, orig_h))
        x2 = float(np.clip(x2, 0, orig_w))
        y2 = float(np.clip(y2, 0, orig_h))
        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": class_id,
            "class_name": names.get(class_id, str(class_id)),
            "confidence": float(confidence),
            "bbox": [x1, y1, x2, y2],
        })
    return detections
