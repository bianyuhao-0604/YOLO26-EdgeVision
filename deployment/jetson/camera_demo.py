import argparse
import queue
import threading
import time
from pathlib import Path

import cv2

from inference.onnx_detector import ONNXDetector
from inference.tensorrt_detector import TensorRTDetector
from training.evaluate import write_json_new


class LatestFrameCamera:

    def __init__(self, source=0, capture_factory=cv2.VideoCapture):
        self._capture = capture_factory(source)
        if not self._capture.isOpened():
            raise RuntimeError(f"Unable to open camera: {source}")
        self._queue = queue.Queue(maxsize=1)
        self._running = True
        self.captured = 0
        self.dropped = 0
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self):
        while self._running:
            ok, frame = self._capture.read()
            if not ok:
                self._running = False
                break
            self.captured += 1
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
            self._queue.put((self.captured, frame))

    def read(self, timeout=1.0):
        if not self._running and self._queue.empty():
            return None
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._running = False
        self._capture.release()
        self._thread.join(timeout=2.0)


def run_camera(
    camera,
    detector,
    display=False,
    max_frames=0,
    output=None,
    window_name="YOLO26-EdgeVision",
):
    output = Path(output) if output is not None else None
    if output is not None and output.exists():
        raise FileExistsError(output)
    frames = 0
    last_timing = {}
    start = time.perf_counter()
    while max_frames == 0 or frames < max_frames:
        packet = camera.read(timeout=0.5)
        if packet is None:
            break
        frame_id, frame = packet
        detections, last_timing = detector.infer(frame)
        rendered = ONNXDetector.draw(frame, detections)
        frames += 1

        if display:
            cv2.imshow(window_name, rendered)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    elapsed = time.perf_counter() - start
    result = {
        "frames": frames,
        "elapsed_seconds": elapsed,
        "end_to_end_fps": frames / elapsed if elapsed > 0 else 0.0,
        "captured_frames": camera.captured,
        "dropped_frames": camera.dropped,
        "last_frame_id": frame_id if frames else None,
        "last_timing": last_timing,
        "camera_status": "NOT TESTED" if frames == 0 else "EXECUTED",
    }
    if display:
        cv2.destroyAllWindows()
    if output is not None:
        write_json_new(output, result)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the Jetson TensorRT camera demo."
    )
    parser.add_argument("--engine", required=True)
    parser.add_argument("--classes", default="configs/coco_local.yaml")
    parser.add_argument("--source", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output")
    return parser.parse_args(argv)


def main(argv=None, detector_factory=None, camera_factory=LatestFrameCamera):
    args = parse_args(argv)
    source = int(args.source) if args.source.isdigit() else args.source
    if detector_factory is None:
        detector_factory = TensorRTDetector
    detector = detector_factory(args.engine, args.classes, args.conf)
    camera = camera_factory(source)
    try:
        result = run_camera(
            camera,
            detector,
            display=not args.headless,
            max_frames=args.max_frames,
            output=args.output,
        )
    finally:
        camera.close()
        detector.close()
    print(result)
    return result


if __name__ == "__main__":
    main()
