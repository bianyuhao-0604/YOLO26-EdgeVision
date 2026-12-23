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

    def __init__(
        self,
        source=0,
        capture_factory=cv2.VideoCapture,
        width=None,
        height=None,
        fps=None,
        max_consecutive_failures=30,
    ):
        self._capture = capture_factory(source)
        if not self._capture.isOpened():
            raise RuntimeError(f"Unable to open camera: {source}")
        for property_id, value in [
            (cv2.CAP_PROP_FRAME_WIDTH, width),
            (cv2.CAP_PROP_FRAME_HEIGHT, height),
            (cv2.CAP_PROP_FPS, fps),
        ]:
            if value is not None:
                self._capture.set(property_id, value)
        self._queue = queue.Queue(maxsize=1)
        self._running = True
        self.captured = 0
        self.dropped = 0
        self.read_failures = 0
        self.stopped_reason = None
        self._max_consecutive_failures = max_consecutive_failures
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self):
        consecutive_failures = 0
        while self._running:
            ok, frame = self._capture.read()
            if not ok:
                self.read_failures += 1
                consecutive_failures += 1
                if consecutive_failures >= self._max_consecutive_failures:
                    self.stopped_reason = "camera_read_failures"
                    self._running = False
                    break
                time.sleep(0.01)
                continue
            consecutive_failures = 0
            self.captured += 1
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
            self._queue.put((self.captured, frame))

    @property
    def running(self):
        return self._running

    def read(self, timeout=1.0):
        if not self._running and self._queue.empty():
            return None
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._running = False
        if self.stopped_reason is None:
            self.stopped_reason = "closed"
        self._capture.release()
        self._thread.join(timeout=2.0)


def run_camera(
    camera,
    detector,
    display=False,
    max_frames=0,
    duration=0,
    output=None,
    window_name="YOLO26-EdgeVision",
):
    output = Path(output) if output is not None else None
    if output is not None and output.exists():
        raise FileExistsError(output)
    frames = 0
    last_timing = {}
    start = time.perf_counter()
    while (
        (max_frames == 0 or frames < max_frames)
        and (duration == 0 or time.perf_counter() - start < duration)
    ):
        packet = camera.read(timeout=0.5)
        if packet is None:
            if getattr(camera, "running", False):
                continue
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
        "read_failures": getattr(camera, "read_failures", 0),
        "stopped_reason": getattr(camera, "stopped_reason", None),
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
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--max-read-failures", type=int, default=30)
    parser.add_argument("--duration", type=float, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--output")
    return parser.parse_args(argv)


def main(argv=None, detector_factory=None, camera_factory=LatestFrameCamera):
    args = parse_args(argv)
    source = int(args.source) if args.source.isdigit() else args.source
    if detector_factory is None:
        detector_factory = TensorRTDetector
    detector = detector_factory(args.engine, args.classes, args.conf)
    camera = camera_factory(
        source,
        width=args.width,
        height=args.height,
        fps=args.fps,
        max_consecutive_failures=args.max_read_failures,
    )
    try:
        result = run_camera(
            camera,
            detector,
            display=not args.headless,
            max_frames=args.max_frames,
            duration=args.duration,
            output=args.output,
        )
    finally:
        camera.close()
        detector.close()
    print(result)
    return result


if __name__ == "__main__":
    main()
