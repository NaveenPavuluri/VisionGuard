"""Inference service wrapper around VisionGuardONNX with 3-state decision logic."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from inference_onnx import VisionGuardONNX  # noqa: E402


class InferenceService:
    """Thread-safe wrapper managing FP32 / INT8 ONNX VisionGuard engines."""

    def __init__(
        self,
        category: str = "bottle",
        weights_dir: Optional[Path] = None,
        uncertain_margin_ratio: float = 0.03,
    ) -> None:
        self.category = category
        mvtec_dir = ML_DIR / "weights_mvtec"
        self.weights_dir = weights_dir or (mvtec_dir if mvtec_dir.exists() else (ML_DIR / "weights"))
        self.uncertain_margin_ratio = uncertain_margin_ratio
        self._lock = threading.Lock()
        self.active_runtime: Literal["fp32", "int8"] = "fp32"
        self.engine: Optional[VisionGuardONNX] = None
        self.load_error: Optional[str] = None
        self.try_load_best()

    def _model_paths(self) -> dict[str, Path]:
        return {
            "config": self.weights_dir / f"{self.category}_config.json",
            "fp32": self.weights_dir / f"visionguard_{self.category}.onnx",
            "int8": self.weights_dir / f"visionguard_{self.category}_int8.onnx",
            "pytorch": self.weights_dir / f"{self.category}_mobilevitv2_100.pth",
        }

    def available_runtimes(self) -> list[str]:
        paths = self._model_paths()
        available: list[str] = []
        if paths["fp32"].exists():
            available.append("fp32")
        if paths["int8"].exists():
            available.append("int8")
        return available

    def try_load_best(self) -> bool:
        paths = self._model_paths()
        if not paths["config"].exists():
            self.load_error = f"Missing config: {paths['config']}"
            return False
        for runtime in ("fp32", "int8"):
            if paths[runtime].exists():
                return self.load_runtime(runtime)
        self.load_error = f"No exported ONNX model found in {self.weights_dir}"
        return False

    def load_runtime(self, runtime: Literal["fp32", "int8"]) -> bool:
        paths = self._model_paths()
        model_path = paths[runtime]
        config_path = paths["config"]
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model ({runtime}) not found: {model_path}")
        if not config_path.exists():
            raise FileNotFoundError(f"Model config not found: {config_path}")

        with self._lock:
            self.engine = VisionGuardONNX(model_path=model_path, config_path=config_path)
            self.active_runtime = runtime
            self.load_error = None
        return True

    def get_status(self) -> dict[str, Any]:
        paths = self._model_paths()
        loaded = self.engine is not None
        config = self.engine.config if self.engine else {}
        model_file = paths.get(self.active_runtime)
        size_mb = (
            round(model_file.stat().st_size / (1024 * 1024), 2)
            if model_file and model_file.exists()
            else None
        )
        return {
            "loaded": loaded,
            "error": self.load_error,
            "category": self.category,
            "backbone": config.get("backbone", "unknown"),
            "img_size": config.get("img_size", 224),
            "active_runtime": self.active_runtime if loaded else None,
            "available_runtimes": self.available_runtimes(),
            "model_size_mb": size_mb,
            "threshold": config.get("threshold"),
            "uncertain_margin_ratio": self.uncertain_margin_ratio,
            "training_metrics": config.get("metrics", {}),
        }

    def get_benchmark(self) -> dict[str, Any]:
        bench_path = self.weights_dir / f"{self.category}_benchmark.json"
        if bench_path.exists():
            return json.loads(bench_path.read_text(encoding="utf-8"))
        return {"available": False, "rows": []}

    def _classify_three_state(
        self, score: float, threshold: float, score_min: float, score_max: float
    ) -> tuple[str, float, float, float]:
        span = max(score_max - score_min, threshold * 0.25, 1e-4)
        margin = span * self.uncertain_margin_ratio
        low = threshold - margin
        high = threshold + margin

        if score < low:
            status = "PASS"
            dist = (low - score) / max(span, 1e-6)
            confidence = min(0.99, 0.72 + dist * 0.27)
        elif score > high:
            status = "DEFECT"
            dist = (score - high) / max(span, 1e-6)
            confidence = min(0.99, 0.72 + dist * 0.27)
        else:
            status = "UNCERTAIN"
            dist = abs(score - threshold) / max(margin, 1e-6)
            confidence = round(0.45 + dist * 0.14, 4)

        return status, round(float(confidence), 4), round(float(low), 5), round(float(high), 5)

    def predict_frame(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        if self.engine is None:
            loaded = self.try_load_best()
            if not loaded or self.engine is None:
                raise RuntimeError(self.load_error or "Model is not loaded.")

        t_start = time.perf_counter()
        with self._lock:
            result = self.engine.predict(frame_bgr)
            cfg = self.engine.config
            threshold = float(self.engine.threshold)
            runtime_label = f"onnx_{self.active_runtime}"
        total_ms = (time.perf_counter() - t_start) * 1000.0

        score = float(result["anomaly_score"])
        score_min = float(cfg.get("score_min", 0.0))
        score_max = float(cfg.get("score_max", max(threshold * 2.0, 1.0)))
        status, confidence, u_low, u_high = self._classify_three_state(
            score, threshold, score_min, score_max
        )

        return {
            "status": status,
            "is_defective": status == "DEFECT",
            "anomaly_score": round(score, 5),
            "threshold": round(threshold, 5),
            "uncertain_low": u_low,
            "uncertain_high": u_high,
            "confidence": confidence,
            "inference_ms": round(float(result["latency_ms"]), 2),
            "total_latency_ms": round(float(total_ms), 2),
            "model_runtime": runtime_label,
            "heatmap_overlay_bgr": result["heatmap_overlay_bgr"],
        }
