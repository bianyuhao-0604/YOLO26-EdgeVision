import json
import sys

import cv2
import websocket
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from frontend.protocol import decode_frame, post_json
from inference.onnx_detector import ONNXDetector


class WebSocketWorker(QThread):
    frame_received = pyqtSignal(object, object)
    error_occurred = pyqtSignal(str)

    def __init__(self, url, websocket_factory=websocket.create_connection):
        super().__init__()
        self.url = url
        self._websocket_factory = websocket_factory
        self._socket = None
        self._running = True

    def run(self):
        try:
            self._socket = self._websocket_factory(self.url)
            while self._running:
                payload = json.loads(self._socket.recv())
                image, metadata = decode_frame(payload)
                self.frame_received.emit(image, metadata)
        except Exception as error:
            if self._running:
                self.error_occurred.emit(str(error))
        finally:
            if self._socket is not None:
                self._socket.close()

    def stop(self):
        self._running = False
        if self._socket is not None:
            self._socket.close()
        self.wait(2000)


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO26-EdgeVision")
        self.worker = None
        self.video_label = QLabel("Disconnected")
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label = QLabel("Frame: - | Detections: - | Total: -")
        self.url_input = QLineEdit("ws://127.0.0.1:8000/ws/detections")
        self.api_input = QLineEdit("http://127.0.0.1:8000")
        self.confidence_input = QDoubleSpinBox()
        self.confidence_input.setRange(0, 1)
        self.confidence_input.setSingleStep(0.05)
        self.confidence_input.setValue(0.25)

        connect_button = QPushButton("Connect")
        connect_button.clicked.connect(self.connect_stream)
        start_button = QPushButton("Start service")
        start_button.clicked.connect(self.start_service)
        stop_button = QPushButton("Stop service")
        stop_button.clicked.connect(self.stop_service)

        controls = QHBoxLayout()
        controls.addWidget(self.api_input)
        controls.addWidget(self.url_input)
        controls.addWidget(self.confidence_input)
        controls.addWidget(connect_button)
        controls.addWidget(start_button)
        controls.addWidget(stop_button)
        layout = QVBoxLayout()
        layout.addLayout(controls)
        layout.addWidget(self.video_label)
        layout.addWidget(self.status_label)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def connect_stream(self):
        if self.worker is not None:
            self.worker.stop()
        self.worker = WebSocketWorker(self.url_input.text())
        self.worker.frame_received.connect(self.update_frame)
        self.worker.error_occurred.connect(self.show_error)
        self.worker.start()

    def start_service(self):
        try:
            post_json(
                f"{self.api_input.text()}/api/start",
                {
                    "engine": "deployment/engines/yolo26n_fp32.engine",
                    "classes": "configs/coco_local.yaml",
                    "source": 0,
                    "confidence": self.confidence_input.value(),
                },
            )
        except Exception as error:
            self.show_error(str(error))

    def stop_service(self):
        try:
            post_json(f"{self.api_input.text()}/api/stop", {})
        except Exception as error:
            self.show_error(str(error))

    def update_frame(self, image, metadata):
        rendered = ONNXDetector.draw(image, metadata["detections"])
        rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        qimage = QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()
        self.video_label.setPixmap(QPixmap.fromImage(qimage).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))
        self.status_label.setText(
            f"Frame: {metadata['frame_id']} | "
            f"Detections: {len(metadata['detections'])} | "
            f"Total: {metadata['timing']['total_ms']:.2f} ms | "
            f"FPS: {1000 / metadata['timing']['total_ms']:.2f}"
        )

    def show_error(self, message):
        self.status_label.setText(f"Error: {message}")

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
