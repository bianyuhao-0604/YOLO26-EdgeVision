
import argparse
import ast
import time

import cv2
import numpy as np
import onnxruntime as ort


class ONNXDetector:

    def __init__(self, model_path, conf_threshold=0.25):
        self.conf_threshold = conf_threshold

        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        input_info = self.session.get_inputs()[0]
        self.input_name = input_info.name
        self.input_h = int(input_info.shape[2])
        self.input_w = int(input_info.shape[3])

        self.output_names = [
            output.name
            for output in self.session.get_outputs()
        ]

        # 从 ONNX 元数据获取类别名称
        metadata = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(metadata.get("names", "{}"))

        if isinstance(names, list):
            names = dict(enumerate(names))

        self.names = {
            int(k): str(v) for k, v in names.items()
        }

        print("Model loaded:", model_path)
        print("Input shape:", input_info.shape)
        print("Execution provider:", self.session.get_providers())

    def preprocess(self, image):
        orig_h, orig_w = image.shape[:2]

        # 等比例缩放
        ratio = min(
            self.input_w / orig_w,
            self.input_h / orig_h
        )

        new_w = round(orig_w * ratio)
        new_h = round(orig_h * ratio)

        resized = cv2.resize(image, (new_w, new_h))

        # 计算 LetterBox 填充
        dw = self.input_w - new_w
        dh = self.input_h - new_h

        left = dw // 2
        right = dw - left
        top = dh // 2
        bottom = dh - top

        padded = cv2.copyMakeBorder(
            resized,
            top, bottom, left, right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )

        # BGR -> RGB
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

        # HWC -> CHW
        tensor = rgb.transpose(2, 0, 1)

        # UInt8 -> Float32，归一化
        tensor = tensor.astype(np.float32) / 255.0

        # 增加 Batch 维度
        tensor = np.expand_dims(tensor, axis=0)
        tensor = np.ascontiguousarray(tensor)

        return tensor, ratio, left, top

    def postprocess(self, output, ratio, left, top, original_shape):
        if output.ndim != 3 or output.shape[-1] != 6:
            raise ValueError(
                f"Unexpected output shape: {output.shape}"
            )

        predictions = output[0]

        # 过滤无效数值及低置信度结果
        valid = np.isfinite(predictions).all(axis=1)
        valid &= predictions[:, 4] >= self.conf_threshold
        predictions = predictions[valid]

        orig_h, orig_w = original_shape[:2]
        detections = []

        for row in predictions:
            x1, y1, x2, y2, confidence, class_id = row
            class_id = int(class_id)

            # 将模型坐标还原到原始图像
            x1 = (x1 - left) / ratio
            y1 = (y1 - top) / ratio
            x2 = (x2 - left) / ratio
            y2 = (y2 - top) / ratio

            # 防止检测框超出图像范围
            x1 = float(np.clip(x1, 0, orig_w))
            y1 = float(np.clip(y1, 0, orig_h))
            x2 = float(np.clip(x2, 0, orig_w))
            y2 = float(np.clip(y2, 0, orig_h))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "class_id": class_id,
                "class_name": self.names.get(
                    class_id, str(class_id)
                ),
                "confidence": float(confidence),
                "bbox": [x1, y1, x2, y2]
            })

        return detections

    def infer(self, image):
        start = time.perf_counter()

        tensor, ratio, left, top = self.preprocess(image)

        preprocess_end = time.perf_counter()

        outputs = self.session.run(
            self.output_names,
            {self.input_name: tensor}
        )

        inference_end = time.perf_counter()

        detections = self.postprocess(
            outputs[0],
            ratio,
            left,
            top,
            image.shape
        )

        end = time.perf_counter()

        timing = {
            "preprocess_ms":
                (preprocess_end - start) * 1000,
            "inference_ms":
                (inference_end - preprocess_end) * 1000,
            "postprocess_ms":
                (end - inference_end) * 1000,
            "total_ms":
                (end - start) * 1000
        }

        return detections, timing

    @staticmethod
    def draw(image, detections):
        result = image.copy()

        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox"])

            label = (
                f'{det["class_name"]} '
                f'{det["confidence"]:.2f}'
            )

            cv2.rectangle(
                result,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                result,
                label,
                (x1, max(15, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="deployment/models/yolo26n_coco_finetune.onnx"
    )

    parser.add_argument("--image", required=True)
    parser.add_argument("--conf", type=float, default=0.25)

    parser.add_argument(
        "--output",
        default="onnx_result.jpg"
    )

    args = parser.parse_args()

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    detector = ONNXDetector(args.model, args.conf)

    detections, timing = detector.infer(image)

    print("\nDetections:", len(detections))

    for det in detections:
        print(det)

    print("\nTiming:")
    for key, value in timing.items():
        print(f"{key}: {value:.2f} ms")

    result = detector.draw(image, detections)

    if not cv2.imwrite(args.output, result):
        raise RuntimeError("Failed to save result")

    print("\nResult saved:", args.output)
