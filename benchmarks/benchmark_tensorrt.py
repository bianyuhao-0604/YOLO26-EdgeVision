import argparse
import hashlib
import platform
from importlib import metadata
from pathlib import Path

import cv2

from benchmarks.benchmark_utils import benchmark_detector
from inference.tensorrt_detector import TensorRTDetector
from training.evaluate import write_json_new


def main(argv=None, detector_factory=None, image_loader=cv2.imread):
    parser = argparse.ArgumentParser(
        description="Benchmark repeated TensorRT inference on Jetson."
    )
    parser.add_argument("--engine", required=True)
    parser.add_argument("--classes", default="configs/coco_local.yaml")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args(argv)

    engine_path = Path(args.engine)
    if not engine_path.is_file():
        raise FileNotFoundError(engine_path)
    image = image_loader(args.image)
    if image is None:
        raise FileNotFoundError(args.image)
    if detector_factory is None:
        detector_factory = lambda path, classes, conf: TensorRTDetector(
            path, classes, conf
        )
    detector = detector_factory(
        str(engine_path), args.classes, args.conf
    )
    try:
        results = benchmark_detector(
            detector, image, warmup=args.warmup, iterations=args.iterations
        )
    finally:
        detector.close()

    payload = {
        "schema_version": 1,
        "backend": "tensorrt",
        "model": {
            "path": str(engine_path),
            "sha256": hashlib.sha256(engine_path.read_bytes()).hexdigest(),
        },
        "image": args.image,
        "configuration": {
            "confidence": args.conf,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "measurement": "repeated-single-image",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "tensorrt": (
                metadata.version("tensorrt")
                if "tensorrt" in {
                    distribution.metadata["Name"]
                    for distribution in metadata.distributions()
                }
                else "unknown"
            ),
        },
        "results": results,
    }
    output = write_json_new(args.output, payload)
    print(f"Benchmark report saved: {output}")
    return output


if __name__ == "__main__":
    main()
