import cv2
import numpy as np


def preprocess_image(image, input_h, input_w):
    orig_h, orig_w = image.shape[:2]
    ratio = min(input_w / orig_w, input_h / orig_h)
    new_w = round(orig_w * ratio)
    new_h = round(orig_h * ratio)
    resized = cv2.resize(image, (new_w, new_h))

    dw = input_w - new_w
    dh = input_h - new_h
    left = dw // 2
    right = dw - left
    top = dh // 2
    bottom = dh - top
    padded = cv2.copyMakeBorder(
        resized,
        top, bottom, left, right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    tensor = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = tensor.transpose(2, 0, 1)
    tensor = tensor.astype(np.float32) / 255.0
    tensor = np.expand_dims(tensor, axis=0)
    tensor = np.ascontiguousarray(tensor)
    return tensor, ratio, left, top
