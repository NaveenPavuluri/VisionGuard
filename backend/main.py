"""FastAPI backend for VisionGuard (laptop CPU + ONNX Runtime + SQLite + WebSocket)."""

from __future__ import annotations

import asyncio
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import psutil
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from database import VisionGuardDB, utc_now_iso
from inference_service import InferenceService
from schemas import (
    DeviceTelemetryIn,
    ProductSelectRequest,
    RuntimeSwitchRequest,
    SampleDetectRequest,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ORIGINALS_DIR = OUTPUTS_DIR / "inspections" / "originals"
HEATMAPS_DIR = OUTPUTS_DIR / "inspections" / "heatmaps"
REAL_SAMPLES_ROOT = PROJECT_ROOT / "ml" / "data" / "bottle" / "test"
SAMPLES_ROOT = REAL_SAMPLES_ROOT if REAL_SAMPLES_ROOT.exists() else (PROJECT_ROOT / "ml" / "data_mock" / "bottle" / "test")
DB_PATH = OUTPUTS_DIR / "visionguard.db"

ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="VisionGuard Edge-AI Inspection API",
    description=(
        "Real-time industrial anomaly detection & localization powered by "
        "Lightweight Vision Transformers (MobileViTv2 / TinyViT) + ONNX Runtime."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = VisionGuardDB(DB_PATH)
service = InferenceService(category=os.getenv("VISIONGUARD_CATEGORY", "bottle"))
hardware_summary = f"{platform.system()} {platform.release()} | {platform.processor() or platform.machine()} (CPU)"


class ConnectionManager:
    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, event: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(event)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


ws_manager = ConnectionManager()


def _sample_laptop_metrics(fps: float = 0.0) -> dict[str, Any]:
    mem = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=None)
    temp_c: Optional[float] = None
    try:
        if hasattr(psutil, "sensors_temperatures"):
            temps = psutil.sensors_temperatures() or {}
            for entries in temps.values():
                if entries:
                    temp_c = round(float(entries[0].current), 1)
                    break
    except Exception:
        temp_c = None

    return {
        "device_id": "LAPTOP-LOCAL",
        "device_name": "Host Laptop (CPU)",
        "status": "online",
        "cpu_percent": round(float(cpu_pct), 1),
        "memory_percent": round(float(mem.percent), 1),
        "memory_used_mb": round(float(mem.used) / (1024 * 1024), 1),
        "temperature_c": temp_c,
        "fps": round(float(fps), 2),
        "hardware_info": hardware_summary,
        "timestamp": utc_now_iso(),
    }


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 15 MB limit.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(
            status_code=400, detail="Invalid or unsupported image format."
        )
    return frame


def _persist_and_format(
    frame_bgr: np.ndarray,
    filename: str,
    product_id: str,
    device_id: str,
    source: str,
    label_hint: Optional[str] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        pred = service.predict_frame(frame_bgr)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    inspection_id = db.next_inspection_id()
    safe_name = f"{inspection_id}.png"
    orig_path = ORIGINALS_DIR / safe_name
    heat_path = HEATMAPS_DIR / safe_name
    cv2.imwrite(str(orig_path), frame_bgr)
    cv2.imwrite(str(heat_path), pred["heatmap_overlay_bgr"])
    total_ms = (time.perf_counter() - t0) * 1000.0

    record = {
        "inspection_id": inspection_id,
        "product_id": product_id,
        "device_id": device_id,
        "timestamp": utc_now_iso(),
        "status": pred["status"],
        "is_defective": pred["is_defective"],
        "anomaly_score": pred["anomaly_score"],
        "threshold": pred["threshold"],
        "uncertain_low": pred["uncertain_low"],
        "uncertain_high": pred["uncertain_high"],
        "confidence": pred["confidence"],
        "inference_ms": pred["inference_ms"],
        "total_latency_ms": round(max(total_ms, pred["total_latency_ms"]), 2),
        "source": source,
        "model_runtime": pred["model_runtime"],
        "image_filename": filename,
        "original_url": f"/images/originals/{safe_name}",
        "heatmap_url": f"/images/heatmaps/{safe_name}",
        "label_hint": label_hint,
    }
    db.insert_inspection(record)
    db.upsert_device(
        device_id=device_id,
        device_name="Laptop Edge Runner" if source != "upload" else "Host Laptop (API)",
        status="online",
        hardware_info=hardware_summary,
        last_seen=record["timestamp"],
    )
    return record


@app.on_event("startup")
async def _startup() -> None:
    psutil.cpu_percent(interval=None)
    db.upsert_device(
        device_id="LAPTOP-LOCAL",
        device_name="Host Laptop (CPU)",
        status="online",
        hardware_info=hardware_summary,
    )


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "timestamp": utc_now_iso(),
        "hardware": hardware_summary,
        "model": service.get_status(),
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    product_id: str = Form("PRODUCT-001"),
    device_id: str = Form("LAPTOP-LOCAL"),
    source: str = Form("upload"),
    label_hint: Optional[str] = Form(None),
) -> dict[str, Any]:
    raw = await file.read()
    frame_bgr = _decode_image_bytes(raw)
    record = _persist_and_format(
        frame_bgr=frame_bgr,
        filename=file.filename or "upload.png",
        product_id=product_id,
        device_id=device_id,
        source=source,
        label_hint=label_hint,
    )
    await ws_manager.broadcast({"type": "inspection", "payload": record})
    return record


@app.get("/samples")
def list_samples() -> dict[str, Any]:
    items: list[dict[str, str]] = []
    if SAMPLES_ROOT.exists():
        for defect_dir in sorted(p for p in SAMPLES_ROOT.iterdir() if p.is_dir()):
            for img in sorted(defect_dir.glob("*.png"))[:12]:
                rel = img.relative_to(SAMPLES_ROOT).as_posix()
                items.append(
                    {
                        "sample_path": rel,
                        "label": defect_dir.name,
                        "filename": img.name,
                    }
                )
    return {"root": str(SAMPLES_ROOT), "samples": items}


@app.post("/detect/sample")
async def detect_sample(req: SampleDetectRequest) -> dict[str, Any]:
    target = (SAMPLES_ROOT / req.sample_path).resolve()
    try:
        target.relative_to(SAMPLES_ROOT.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid sample path.") from exc
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found.")

    frame_bgr = cv2.imread(str(target))
    if frame_bgr is None:
        raise HTTPException(status_code=400, detail="Failed to decode sample image.")

    label_hint = target.parent.name
    record = _persist_and_format(
        frame_bgr=frame_bgr,
        filename=target.name,
        product_id=req.product_id,
        device_id=req.device_id,
        source="sample",
        label_hint=label_hint,
    )
    await ws_manager.broadcast({"type": "inspection", "payload": record})
    return record


@app.get("/results")
def get_results(
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    items, total = db.list_inspections(status=status, limit=limit, offset=offset)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@app.get("/results/{inspection_id}")
def get_result_detail(inspection_id: str) -> dict[str, Any]:
    item = db.get_inspection(inspection_id)
    if not item:
        raise HTTPException(status_code=404, detail="Inspection record not found.")
    return item


@app.get("/analytics")
def get_analytics() -> dict[str, Any]:
    return db.get_analytics()


@app.get("/model/benchmark")
def get_model_benchmark() -> dict[str, Any]:
    return {
        "model": service.get_status(),
        "benchmark": service.get_benchmark(),
    }


@app.post("/model/runtime")
async def switch_runtime(req: RuntimeSwitchRequest) -> dict[str, Any]:
    try:
        service.load_runtime(req.runtime)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    status = service.get_status()
    await ws_manager.broadcast({"type": "model_status", "payload": status})
    return status


@app.get("/products")
def list_products() -> dict[str, Any]:
    return {
        "active": service.category,
        "products": service.list_products(),
    }


@app.post("/products/select")
async def select_product(req: ProductSelectRequest) -> dict[str, Any]:
    try:
        service.switch_product(req.category)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    status = service.get_status()
    await ws_manager.broadcast({"type": "model_status", "payload": status})
    return status


@app.post("/products/train")
async def train_product(
    product_name: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    frames: list[np.ndarray] = []
    for f in files:
        raw = await f.read()
        if not raw:
            continue
        frames.append(_decode_image_bytes(raw))
    if len(frames) < 3:
        raise HTTPException(
            status_code=400,
            detail="Capture at least 3 normal (good) frames to train a product model.",
        )
    try:
        summary = await asyncio.to_thread(service.train_product, product_name, frames)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    status = service.get_status()
    await ws_manager.broadcast({"type": "model_status", "payload": status})
    return {"summary": summary, "model": status}


@app.post("/metrics/ingest")
async def ingest_metrics(payload: DeviceTelemetryIn) -> dict[str, Any]:
    ts = payload.timestamp or utc_now_iso()
    db.upsert_device(
        device_id=payload.device_id,
        device_name=payload.device_name,
        status=payload.status,
        hardware_info=payload.hardware_info or hardware_summary,
        last_seen=ts,
    )
    saved = db.insert_metric(
        device_id=payload.device_id,
        timestamp=ts,
        cpu_percent=payload.cpu_percent,
        memory_percent=payload.memory_percent,
        memory_used_mb=payload.memory_used_mb,
        temperature_c=payload.temperature_c,
        fps=payload.fps,
    )
    await ws_manager.broadcast({"type": "telemetry", "payload": saved})
    return saved


@app.get("/metrics")
def get_metrics(limit: int = Query(40, ge=1, le=200)) -> dict[str, Any]:
    analytics = db.get_analytics()
    avg_inf = analytics["avg_inference_ms"]
    est_fps = round(1000.0 / avg_inf, 2) if avg_inf > 0 else 0.0
    snapshot = _sample_laptop_metrics(fps=est_fps)
    history = db.list_metrics(limit=limit)
    devices = db.list_devices()
    return {
        "current": snapshot,
        "history": history,
        "devices": devices,
    }


@app.get("/camera/status")
def camera_status() -> dict[str, Any]:
    devices = db.list_devices()
    now = datetime.now(timezone.utc)
    edge_online = False
    for dev in devices:
        if dev["device_id"] == "LAPTOP-LOCAL":
            continue
        try:
            seen = datetime.fromisoformat(dev["last_seen"].replace("Z", "+00:00"))
            if (now - seen).total_seconds() < 15.0:
                edge_online = True
                break
        except Exception:
            pass
    return {
        "mode": "laptop_only",
        "edge_runner_connected": edge_online,
        "devices": devices,
    }


@app.get("/images/{kind}/{filename}")
def serve_image(kind: str, filename: str) -> FileResponse:
    if kind not in {"originals", "heatmaps"}:
        raise HTTPException(status_code=404, detail="Unknown image category.")
    base = ORIGINALS_DIR if kind == "originals" else HEATMAPS_DIR
    target = (base / filename).resolve()
    try:
        target.relative_to(base.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid filename.") from exc
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(str(target), media_type="image/png")


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    await ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "hello", "payload": {"model": service.get_status()}})
        while True:
            await asyncio.sleep(20)
            await ws.send_json({"type": "heartbeat", "payload": _sample_laptop_metrics()})
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)
