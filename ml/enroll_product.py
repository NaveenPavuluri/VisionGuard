"""Enroll and train a PatchCore ViT anomaly detector for any industrial product.

Works strictly from normal ("good") frames captured via live camera or folder,
exports FP32 + dynamic INT8 ONNX models compatible with VisionGuardONNX,
and auto-calibrates the anomaly threshold from normal score statistics.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from dataset import IMAGENET_MEAN, IMAGENET_STD
from train_vit_memorybank import (
    MultiScalePatchExtractor,
    PatchCoreONNXModel,
    greedy_coreset_subsample,
)


def sanitize_product_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug or "custom_product"


def _preprocess_rgb(rgb: np.ndarray, img_size: int) -> torch.Tensor:
    h, w = rgb.shape[:2]
    interp = cv2.INTER_AREA if (h > img_size or w > img_size) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=interp)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (arr - mean) / std
    return torch.from_numpy(np.transpose(norm, (2, 0, 1))).float()


def _augment_normal_frames(
    frames_bgr: list[np.ndarray], min_count: int = 16
) -> list[np.ndarray]:
    """Add gentle flip/lighting variations when few normal frames are provided."""
    rgbs = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
    augmented = list(rgbs)
    if len(augmented) < min_count:
        for rgb in rgbs:
            augmented.append(cv2.flip(rgb, 1))
            if len(augmented) >= min_count * 2:
                break
    if len(augmented) < min_count:
        for rgb in rgbs:
            bright = np.clip(rgb.astype(np.float32) * 1.05, 0, 255).astype(np.uint8)
            dark = np.clip(rgb.astype(np.float32) * 0.95, 0, 255).astype(np.uint8)
            augmented.extend([bright, dark])
    return augmented


def enroll_product_from_frames(
    product_name: str,
    frames_bgr: list[np.ndarray],
    weights_dir: Path,
    custom_data_dir: Path | None = None,
    backbone: str = "tiny_vit_5m_224",
    img_size: int = 224,
    coreset_size: int = 1024,
    topk_score: int = 16,
) -> dict[str, Any]:
    """Train a PatchCore memory bank from normal BGR frames and export ONNX."""
    if len(frames_bgr) < 3:
        raise ValueError("Please provide at least 3 normal (good) frames to train.")

    t0 = time.perf_counter()
    slug = sanitize_product_slug(product_name)
    weights_dir.mkdir(parents=True, exist_ok=True)

    # Persist captured normal frames for reproducibility
    if custom_data_dir is not None:
        save_dir = custom_data_dir / slug / "train" / "good"
        save_dir.mkdir(parents=True, exist_ok=True)
        for idx, frame in enumerate(frames_bgr):
            cv2.imwrite(str(save_dir / f"{idx:03d}.png"), frame)

    rgb_frames = _augment_normal_frames(frames_bgr, min_count=16)
    tensors = torch.stack([_preprocess_rgb(rgb, img_size) for rgb in rgb_frames], dim=0)

    extractor = MultiScalePatchExtractor(backbone_name=backbone, out_indices=(1, 2))
    all_patches: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, tensors.shape[0], 16):
            batch = tensors[start : start + 16]
            fused = extractor(batch)
            b, c, hf, wf = fused.shape
            all_patches.append(fused.permute(0, 2, 3, 1).reshape(b * hf * wf, c))

    patch_tensor = torch.cat(all_patches, dim=0)
    memory_bank = greedy_coreset_subsample(
        patch_tensor, max_samples=min(coreset_size, patch_tensor.shape[0]), seed=42
    )

    model = PatchCoreONNXModel(
        extractor=extractor,
        memory_bank=memory_bank,
        img_size=img_size,
        topk_score=topk_score,
    )
    model.eval()

    # Calibrate threshold & heatmap bounds strictly on the normal training frames
    raw_tensors = torch.stack(
        [_preprocess_rgb(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), img_size) for f in frames_bgr],
        dim=0,
    )
    normal_scores: list[float] = []
    normal_maps: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, raw_tensors.shape[0], 16):
            amap, sc = model(raw_tensors[start : start + 16])
            normal_scores.extend(sc.cpu().numpy().tolist())
            normal_maps.append(amap.cpu().numpy())

    scores_arr = np.array(normal_scores, dtype=np.float32)
    maps_arr = np.concatenate(normal_maps, axis=0)
    s_mean = float(scores_arr.mean())
    s_std = float(scores_arr.std())
    s_max = float(scores_arr.max())
    s_min = float(scores_arr.min())

    # Unsupervised calibration: above normal max + statistical margin
    threshold = max(s_max * 1.32, s_mean + 4.5 * s_std, 0.025)
    map_low = float(np.percentile(maps_arr, 5))
    map_high = max(float(np.percentile(maps_arr, 99.5)) * 2.5, threshold * 2.0, map_low + 0.05)

    fp32_path = weights_dir / f"visionguard_{slug}.onnx"
    int8_path = weights_dir / f"visionguard_{slug}_int8.onnx"
    cfg_path = weights_dir / f"{slug}_config.json"

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["input"],
        output_names=["anomaly_map", "anomaly_score"],
        dynamic_axes={
            "input": {0: "batch"},
            "anomaly_map": {0: "batch"},
            "anomaly_score": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    fit_seconds = round(time.perf_counter() - t0, 2)
    config: dict[str, Any] = {
        "category": slug,
        "display_name": product_name.strip(),
        "backbone": f"{backbone} (PatchCore)",
        "method": "patchcore_memory_bank",
        "dataset": f"Live Enrollment ({len(frames_bgr)} normal frames)",
        "img_size": img_size,
        "coreset_size": int(memory_bank.shape[0]),
        "topk_score": topk_score,
        "threshold": round(float(threshold), 5),
        "map_norm_low": map_low,
        "map_norm_high": map_high,
        "score_min": s_min,
        "score_max": max(threshold * 2.5, s_max * 3.0),
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "metrics": {
            "normal_frames": len(frames_bgr),
            "normal_score_mean": round(s_mean, 5),
            "normal_score_max": round(s_max, 5),
            "fit_seconds": fit_seconds,
        },
    }
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return {
        "category": slug,
        "display_name": product_name.strip(),
        "fit_seconds": fit_seconds,
        "threshold": config["threshold"],
        "coreset_size": config["coreset_size"],
        "normal_frames": len(frames_bgr),
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
    }
