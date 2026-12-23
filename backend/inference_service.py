"""Inference service wrapper around VisionGuardONNX with multi-product support."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = PROJECT_ROOT / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from enroll_product import enroll_product_from_frames, sanitize_product_slug  # noqa: E402
from inference_onnx import VisionGuardONNX  # noqa: E402


class InferenceService:
    """Thread-safe wrapper managing multi-product FP32 / INT8 ONNX VisionGuard engines."""

    def __init__(
        self,
        category: str = "bottle",
        weights_dir: Optional[Path] = None,
        uncertain_margin_ratio: float = 0.03,
    ) -> None:
        self.category = category
        self.products_dir = ML_DIR / "weights_products"
        self.mvtec_dir = ML_DIR / "weights_mvtec"
        self.fallback_dir = ML_DIR / "weights"
        self.custom_data_dir = ML_DIR / "data_custom"
        self.custom_weights_dir = weights_dir
        self.uncertain_margin_ratio = uncertain_margin_ratio
        self._lock = threading.Lock()
        self.active_runtime: Literal["fp32", "int8"] = "fp32"
        self.engine: Optional[VisionGuardONNX] = None
        self.load_error: Optional[str] = None
        self.try_load_best()

    def _search_dirs(self) -> list[Path]:
        if self.custom_weights_dir is not None:
            return [self.custom_weights_dir]
        return [d for d in (self.products_dir, self.mvtec_dir, self.fallback_dir) if d.exists()]

    def _resolve_weights_dir(self, category: Optional[str] = None) -> Path:
        cat = category or self.category
        for d in self._search_dirs():
            if (d / f"{cat}_config.json").exists():
                return d
        if self.mvtec_dir.exists():
            return self.mvtec_dir
        return self.fallback_dir

    def _model_paths(self, category: Optional[str] = None) -> dict[str, Path]:
        cat = category or self.category
        wdir = self._resolve_weights_dir(cat)
        return {
            "config": wdir / f"{cat}_config.json",
            "fp32": wdir / f"visionguard_{cat}.onnx",
            "int8": wdir / f"visionguard_{cat}_int8.onnx",
        }

    def list_products(self) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for d in self._search_dirs():
            for cfg_path in sorted(d.glob("*_config.json")):
                cat = cfg_path.name[: -len("_config.json")]
                if cat in seen:
                    continue
                fp32_exists = (d / f"visionguard_{cat}.onnx").exists()
                int8_exists = (d / f"visionguard_{cat}_int8.onnx").exists()
                if not fp32_exists and not int8_exists:
                    continue
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                runtimes = []
                if fp32_exists:
                    runtimes.append("fp32")
                if int8_exists:
                    runtimes.append("int8")
                seen[cat] = {
                    "category": cat,
                    "display_name": cfg.get("display_name")
                    or cat.replace("_", " ").title(),
                    "backbone": cfg.get("backbone", "unknown"),
                    "dataset": cfg.get("dataset", ""),
                    "threshold": cfg.get("threshold"),
                    "runtimes": runtimes,
                    "is_active": cat == self.category,
                }
        return list(seen.values())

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
        self.load_error = f"No exported ONNX model found for '{self.category}'"
        return False

    def switch_product(self, category: str) -> bool:
        slug = sanitize_product_slug(category)
        paths = self._model_paths(slug)
        if not paths["config"].exists():
            raise FileNotFoundError(f"Product model '{slug}' not found.")
        self.category = slug
        return self.try_load_best()

    def train_product(self, product_name: str, frames_bgr: list[np.ndarray]) -> dict[str, Any]:
        target_dir = self.custom_weights_dir or self.products_dir
        summary = enroll_product_from_frames(
            product_name=product_name,
            frames_bgr=frames_bgr,
            weights_dir=target_dir,
            custom_data_dir=self.custom_data_dir,
        )
        self.category = summary["category"]
        self.try_load_best()
        return summary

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
            "display_name": config.get("display_name")
            or self.category.replace("_", " ").title(),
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
        wdir = self._resolve_weights_dir()
        bench_path = wdir / f"{self.category}_benchmark.json"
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
