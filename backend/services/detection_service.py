import threading
import time

from deployment.jetson.camera_demo import LatestFrameCamera
from inference.tensorrt_detector import TensorRTDetector


class DetectionService:

    def __init__(
        self,
        detector_factory=TensorRTDetector,
        camera_factory=LatestFrameCamera,
    ):
        self._detector_factory = detector_factory
        self._camera_factory = camera_factory
        self._condition = threading.Condition()
        self._detector = None
        self._camera = None
        self._thread = None
        self._running = False
        self._frame = None
        self._detections = []
        self._timing = {}
        self._frame_id = 0
        self._confidence = 0.25
        self._error = None
        self._frames = 0
        self._started_at = None

    def start(self, engine, classes, source=0, confidence=0.25):
        with self._condition:
            if self._detector is not None:
                raise RuntimeError("Detection service is already started")
            self.set_confidence(confidence)
            self._detector = self._detector_factory(
                engine, classes, confidence
            )
            try:
                self._camera = self._camera_factory(source)
            except Exception:
                self._detector.close()
                self._detector = None
                raise
            self._running = True
            self._error = None
            self._frame_id = 0
            self._frames = 0
            self._started_at = time.perf_counter()
            self._thread = threading.Thread(
                target=self._run,
                name="detection-service",
                daemon=True,
            )
            self._thread.start()

    def _run(self):
        while self._running:
            packet = self._camera.read(timeout=0.5)
            if packet is None:
                with self._condition:
                    self._running = False
                    self._error = "Camera stream ended"
                    self._condition.notify_all()
                break
            frame_id, frame = packet
            detections, timing = self._detector.infer(frame)
            with self._condition:
                self._frame = frame
                self._detections = detections
                self._timing = timing
                self._frame_id = frame_id
                self._frames += 1
                self._condition.notify_all()

    def get_latest(self, since=0, timeout=1.0):
        with self._condition:
            if self._frame_id <= since and self._running:
                self._condition.wait(timeout=timeout)
            if self._frame_id <= since:
                return None
            return {
                "frame_id": self._frame_id,
                "frame": self._frame,
                "detections": self._detections,
                "timing": self._timing,
            }

    def set_confidence(self, confidence):
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        with self._condition:
            self._confidence = confidence
            if self._detector is not None:
                self._detector.conf_threshold = confidence

    def status(self):
        with self._condition:
            elapsed = (
                time.perf_counter() - self._started_at
                if self._started_at is not None else 0
            )
            return {
                "running": self._running,
                "frame_id": self._frame_id,
                "fps": self._frames / elapsed if elapsed > 0 else 0.0,
                "dropped_frames": (
                    self._camera.dropped if self._camera is not None else 0
                ),
                "confidence": self._confidence,
                "error": self._error,
            }

    def stop(self):
        with self._condition:
            self._running = False
            camera = self._camera
            detector = self._detector
            thread = self._thread
            self._camera = None
            self._detector = None
            self._thread = None
            self._condition.notify_all()
        if camera is not None:
            camera.close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        if detector is not None:
            detector.close()
