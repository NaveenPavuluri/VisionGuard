"""Standalone ONNX Runtime inference wrapper for VisionGuard (zero PyTorch dependency)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


class VisionGuardONNX:
    """FastAPI-ready anomaly detection engine backed by ONNX Runtime."""

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)

        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config JSON not found: {self.config_path}")

        self.config: dict[str, Any] = json.loads(
            self.config_path.read_text(encoding="utf-8")
        )
        self.category: str = str(self.config.get("category", "unknown"))
        self.img_size: int = int(self.config.get("img_size", 224))
        self.threshold: float = float(self.config["threshold"])
        self.map_norm_low: float = float(self.config.get("map_norm_low", 0.0))
        self.map_norm_high: float = float(self.config.get("map_norm_high", 1.0))
        self.mean = np.array(
            self.config.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32
        ).reshape(1, 1, 3)
        self.std = np.array(
            self.config.get("std", [0.229, 0.224, 0.225]), dtype=np.float32
        ).reshape(1, 1, 3)

        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        interp = (
            cv2.INTER_AREA
            if (h > self.img_size or w > self.img_size)
            else cv2.INTER_LINEAR
        )
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=interp)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        return np.transpose(normalized, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    def _build_overlay(
        self, frame_bgr: np.ndarray, anomaly_map: np.ndarray
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        denom = max(self.map_norm_high - self.map_norm_low, 1e-6)
        norm = np.clip((anomaly_map - self.map_norm_low) / denom, 0.0, 1.0)
        resized = cv2.resize(norm, (w, h), interpolation=cv2.INTER_LINEAR)
        heat = cv2.applyColorMap((resized * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(frame_bgr, 0.58, heat, 0.42, 0)

    def predict(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected a valid BGR image array with shape (H, W, 3).")

        t0 = time.perf_counter()
        blob = self.preprocess(frame_bgr)
        anomaly_map, anomaly_score = self.session.run(None, {self.input_name: blob})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        score = float(anomaly_score[0])
        is_defective = bool(score >= self.threshold)
        overlay = self._build_overlay(frame_bgr, anomaly_map[0, 0])

        return {
            "anomaly_score": score,
            "is_defective": is_defective,
            "latency_ms": round(latency_ms, 3),
            "heatmap_overlay_bgr": overlay,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test VisionGuardONNX wrapper.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--save-overlay", type=str, default="")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    engine = VisionGuardONNX(args.model, args.config)
    result = engine.predict(frame)
    print(
        f"Category={engine.category} | Score={result['anomaly_score']:.4f} | "
        f"Threshold={engine.threshold:.4f} | Defective={result['is_defective']} | "
        f"Latency={result['latency_ms']:.2f} ms"
    )
    if args.save_overlay:
        out_path = Path(args.save_overlay)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), result["heatmap_overlay_bgr"])
        print(f"Saved overlay to '{out_path}'")


if __name__ == "__main__":
    main()
