"""Laptop Edge Simulator & USB Webcam Runner for VisionGuard.

Simulates or runs a real industrial edge camera node on Windows/Linux:
  - --list-cameras : detect built-in and external USB cameras
  - webcam mode    : capture live frames from USB camera, crop square optionally,
                     stream to FastAPI (live WebSocket pushes to dashboard), and
                     auto-reconnect on USB disconnect
  - folder mode    : stream held-out test images like a conveyor belt
  - capture-normal : record clean `good` reference images from the USB camera to
                     adapt TinyViT-5M PatchCore to your real object & lighting
  - telemetry      : push real psutil CPU/RAM/FPS metrics to FastAPI
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_FOLDER = PROJECT_ROOT / "ml" / "data" / "bottle" / "test"
DEFAULT_FOLDER = (
    REAL_FOLDER if REAL_FOLDER.exists() else (PROJECT_ROOT / "ml" / "data_mock" / "bottle" / "test")
)


def _open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(index)

    if cap.isOpened():
        if width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Minimize stale frame buffering on USB cameras
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def list_cameras(max_index: int = 5) -> None:
    print(f"[Cameras] Probing indices 0..{max_index - 1}...")
    found = 0
    for idx in range(max_index):
        cap = _open_camera(idx, 0, 0)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                print(f"  - Index {idx}: AVAILABLE ({w}x{h})")
                found += 1
            else:
                print(f"  - Index {idx}: OPEN (frame read failed)")
            cap.release()
        else:
            print(f"  - Index {idx}: unavailable")
    if found == 0:
        print("[Cameras] No working cameras detected.")
    else:
        print(
            f"[Cameras] Detected {found} camera(s). "
            "Built-in webcam is usually index 0; plugged-in USB camera is usually index 1."
        )


def center_crop_square(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return frame[y0 : y0 + side, x0 : x0 + side]


def _post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_image(
    url: str,
    image_bytes: bytes,
    filename: str,
    device_id: str,
    product_id: str,
    source: str,
    label_hint: Optional[str] = None,
) -> dict:
    boundary = "----VisionGuardBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(f"--{boundary}\r\n".encode("utf-8"))
        parts.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode(
                "utf-8"
            )
        )

    add_field("device_id", device_id)
    add_field("product_id", product_id)
    add_field("source", source)
    if label_hint:
        add_field("label_hint", label_hint)

    parts.append(f"--{boundary}\r\n".encode("utf-8"))
    parts.append(
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode("utf-8")
    )
    parts.append(image_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _collect_telemetry(device_id: str, device_name: str, fps: float) -> dict:
    mem = psutil.virtual_memory()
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
        "device_id": device_id,
        "device_name": device_name,
        "status": "online",
        "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
        "memory_percent": round(float(mem.percent), 1),
        "memory_used_mb": round(float(mem.used) / (1024 * 1024), 1),
        "temperature_c": temp_c,
        "fps": round(float(fps), 2),
        "hardware_info": f"{platform.system()} {platform.release()} | {platform.machine()} ({device_name})",
    }


def _iter_folder_images(folder: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _draw_hud(
    frame: np.ndarray,
    status: str,
    score: float,
    threshold: float,
    inf_ms: float,
    inspection_id: str,
) -> np.ndarray:
    canvas = frame.copy()
    color = (
        (97, 106, 0)  # jade BGR
        if status == "PASS"
        else (26, 26, 186)  # defect BGR
        if status == "DEFECT"
        else (9, 83, 180)  # amber BGR
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (17, 24, 39), -1)
    text = f"{inspection_id} | {status} | score={score:.4f} (thr {threshold:.4f}) | {inf_ms:.1f}ms"
    cv2.putText(
        canvas, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA
    )
    cv2.rectangle(canvas, (2, 2), (canvas.shape[1] - 3, canvas.shape[0] - 3), color, 3)
    return canvas


def capture_normal_dataset(
    camera_index: int,
    out_dir: Path,
    count: int,
    interval: float,
    width: int,
    height: int,
    crop_square: bool,
    preview: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = _open_camera(camera_index, width, height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    print(
        f"[Capture] Recording {count} normal ('good') images from camera {camera_index} "
        f"-> '{out_dir}' every {interval:.1f}s. Keep your GOOD product steady inside the frame!"
    )
    saved = 0
    try:
        while saved < count:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[Capture] Frame read failed; retrying...")
                time.sleep(0.3)
                continue
            if crop_square:
                frame = center_crop_square(frame)
            fname = out_dir / f"{saved:03d}.png"
            cv2.imwrite(str(fname), frame)
            saved += 1
            print(f"[Capture] Saved {saved}/{count}: {fname.name} ({frame.shape[1]}x{frame.shape[0]})")
            if preview:
                hud = frame.copy()
                cv2.putText(
                    hud,
                    f"GOOD capture {saved}/{count} (press q to stop)",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 200, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("VisionGuard USB Capture", hud)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            if saved < count:
                time.sleep(max(0.05, interval))
    finally:
        cap.release()
        if preview:
            cv2.destroyAllWindows()
    print(f"[Capture] Done. Captured {saved} image(s) into '{out_dir}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionGuard laptop & USB camera edge runner.")
    parser.add_argument("--api", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--list-cameras", action="store_true", help="Probe available cameras and exit.")
    parser.add_argument(
        "--mode",
        type=str,
        default="webcam",
        choices=["webcam", "folder", "telemetry-only", "capture-normal"],
    )
    parser.add_argument("--folder", type=str, default=str(DEFAULT_FOLDER))
    parser.add_argument("--capture-dir", type=str, default=str(PROJECT_ROOT / "ml" / "data_usb" / "custom" / "train" / "good"))
    parser.add_argument("--device-id", type=str, default="")
    parser.add_argument("--camera-index", type=int, default=1, help="0=built-in laptop cam, 1=external USB cam")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--crop-square", action="store_true", help="Center-crop wide webcam frames to square")
    parser.add_argument("--preview", action="store_true", help="Show local OpenCV preview window (press q to quit)")
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--count", type=int, default=0, help="0 = run continuously")
    args = parser.parse_args()

    if args.list_cameras:
        list_cameras(max_index=5)
        return

    if args.mode == "capture-normal":
        target_count = args.count if args.count > 0 else 30
        capture_normal_dataset(
            camera_index=args.camera_index,
            out_dir=Path(args.capture_dir),
            count=target_count,
            interval=max(args.interval, 0.25),
            width=args.width,
            height=args.height,
            crop_square=args.crop_square,
            preview=args.preview,
        )
        return

    api_base = args.api.rstrip("/")
    device_id = args.device_id or (
        f"USB-CAM-{args.camera_index:02d}" if args.mode == "webcam" else "LAPTOP-EDGE-01"
    )
    device_name = (
        f"USB Camera (index {args.camera_index})"
        if args.mode == "webcam"
        else "Laptop Edge Runner"
    )

    psutil.cpu_percent(interval=None)
    print(
        f"[EdgeRunner] Mode={args.mode} | Device={device_id} | "
        f"API={api_base} | Interval={args.interval}s"
    )

    images: list[Path] = []
    cap: Optional[cv2.VideoCapture] = None
    if args.mode == "folder":
        images = _iter_folder_images(Path(args.folder))
        if not images:
            raise FileNotFoundError(f"No images found in {args.folder}")
        print(f"[EdgeRunner] Loaded {len(images)} images from {args.folder}")
    elif args.mode == "webcam":
        cap = _open_camera(args.camera_index, args.width, args.height)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {args.camera_index}. "
                "Run with --list-cameras to check available USB camera indices."
            )
        print(
            f"[EdgeRunner] Camera {args.camera_index} opened "
            f"({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
            f"crop_square={args.crop_square})"
        )

    idx = 0
    done = 0
    try:
        while True:
            t0 = time.perf_counter()
            fps = 0.0
            try:
                if args.mode == "folder":
                    img_path = images[idx % len(images)]
                    idx += 1
                    raw = img_path.read_bytes()
                    hint = img_path.parent.name
                    res = _post_image(
                        f"{api_base}/detect",
                        image_bytes=raw,
                        filename=img_path.name,
                        device_id=device_id,
                        product_id=f"PROD-{(idx % 999) + 1:03d}",
                        source="edge_folder",
                        label_hint=hint,
                    )
                    inf_ms = float(res.get("inference_ms", 0.0))
                    fps = 1000.0 / max(inf_ms, 1.0)
                    print(
                        f"[{res['inspection_id']}] {img_path.name} ({hint}) -> "
                        f"{res['status']} | score={res['anomaly_score']:.4f} | inf={inf_ms:.1f}ms"
                    )
                elif args.mode == "webcam":
                    if cap is None or not cap.isOpened():
                        print(f"[EdgeRunner] Reconnecting camera {args.camera_index}...")
                        cap = _open_camera(args.camera_index, args.width, args.height)
                        if not cap.isOpened():
                            time.sleep(2.0)
                            continue
                    # Flush one buffered frame for real-time freshness
                    cap.grab()
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        print("[EdgeRunner] USB camera frame lost; attempting reconnect...")
                        cap.release()
                        cap = None
                        time.sleep(1.5)
                        continue
                    if args.crop_square:
                        frame = center_crop_square(frame)
                    ok_enc, buf = cv2.imencode(".png", frame)
                    if not ok_enc:
                        continue
                    res = _post_image(
                        f"{api_base}/detect",
                        image_bytes=buf.tobytes(),
                        filename=f"usb_cam{args.camera_index}_{idx:05d}.png",
                        device_id=device_id,
                        product_id=f"CAM-{(idx % 999) + 1:03d}",
                        source="usb_camera",
                    )
                    idx += 1
                    inf_ms = float(res.get("inference_ms", 0.0))
                    fps = 1000.0 / max(inf_ms, 1.0)
                    print(
                        f"[{res['inspection_id']}] USB-CAM-{args.camera_index:02d} -> "
                        f"{res['status']} | score={res['anomaly_score']:.4f} | inf={inf_ms:.1f}ms"
                    )
                    if args.preview:
                        hud = _draw_hud(
                            frame,
                            status=res["status"],
                            score=float(res["anomaly_score"]),
                            threshold=float(res["threshold"]),
                            inf_ms=inf_ms,
                            inspection_id=res["inspection_id"],
                        )
                        cv2.imshow("VisionGuard USB Live", hud)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break

                telemetry = _collect_telemetry(device_id, device_name, fps=fps)
                _post_json(f"{api_base}/metrics/ingest", telemetry)
            except urllib.error.URLError as exc:
                print(f"[EdgeRunner] Backend unreachable: {exc}")
            except Exception as exc:
                print(f"[EdgeRunner] Error: {exc}")

            done += 1
            if args.count > 0 and done >= args.count:
                break

            elapsed = time.perf_counter() - t0
            sleep_for = max(0.05, args.interval - elapsed)
            time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\n[EdgeRunner] Stopped by user.")
    finally:
        if cap is not None:
            cap.release()
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
