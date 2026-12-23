import asyncio
import base64
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from backend.services.detection_service import DetectionService


class StartRequest(BaseModel):
    engine: str = "deployment/engines/yolo26n_fp32.engine"
    classes: str = "configs/coco_local.yaml"
    source: int = 0
    confidence: float = Field(default=0.25, ge=0, le=1)


class ConfigRequest(BaseModel):
    confidence: float = Field(ge=0, le=1)


def create_app(service=None):
    service = service or DetectionService()

    @asynccontextmanager
    async def lifespan(app):
        yield
        service.stop()

    app = FastAPI(title="YOLO26-EdgeVision", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "running": service.status()["running"]}

    @app.get("/api/status")
    def status():
        return service.status()

    @app.post("/api/start")
    def start(request: StartRequest):
        try:
            service.start(
                request.engine,
                request.classes,
                request.source,
                request.confidence,
            )
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return service.status()

    @app.post("/api/stop")
    def stop():
        service.stop()
        return service.status()

    @app.patch("/api/config")
    def config(request: ConfigRequest):
        service.set_confidence(request.confidence)
        return service.status()

    @app.websocket("/ws/detections")
    async def detections(websocket: WebSocket):
        await websocket.accept()
        frame_id = 0
        try:
            while True:
                latest = service.get_latest(since=frame_id, timeout=0.5)
                if latest is None:
                    await asyncio.sleep(0.05)
                    continue
                frame_id = latest["frame_id"]
                ok, encoded = cv2.imencode(".jpg", latest["frame"])
                if not ok:
                    continue
                await websocket.send_json({
                    "frame_id": frame_id,
                    "detections": latest["detections"],
                    "timing": latest["timing"],
                    "image_jpeg": base64.b64encode(
                        encoded.tobytes()
                    ).decode("ascii"),
                })
        except WebSocketDisconnect:
            return

    return app


app = create_app()
