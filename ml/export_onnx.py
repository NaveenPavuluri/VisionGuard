"""ONNX FP32 export, numerical parity check, INT8 quantization, and CPU benchmark."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from model import SUPPORTED_BACKBONES, VisionGuardAnomalyModel


def _benchmark_callable(fn, warmup: int = 10, frames: int = 100) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(frames):
        fn()
    elapsed = time.perf_counter() - t0
    mean_ms = (elapsed / frames) * 1000.0
    fps = 1000.0 / max(mean_ms, 1e-9)
    return mean_ms, fps


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VisionGuard model to ONNX.")
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument(
        "--backbone",
        type=str,
        default="mobilevitv2_100",
        choices=list(SUPPORTED_BACKBONES),
    )
    parser.add_argument("--weights-dir", type=str, default="weights")
    parser.add_argument("--benchmark-frames", type=int, default=100)
    args = parser.parse_args()

    weights_dir = Path(args.weights_dir)
    ckpt_path = weights_dir / f"{args.category}_{args.backbone}.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Run train.py first."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    backbone = ckpt.get("backbone", args.backbone)
    img_size = int(ckpt.get("img_size", 224))
    bottleneck_dim = int(ckpt.get("bottleneck_dim", 96))
    topk_pixels = int(ckpt.get("topk_pixels", 32))

    print(
        f"[Export] Loading checkpoint: '{ckpt_path}' "
        f"(backbone={backbone}, img_size={img_size})"
    )
    model = VisionGuardAnomalyModel(
        backbone_name=backbone,
        img_size=img_size,
        bottleneck_dim=bottleneck_dim,
        topk_pixels=topk_pixels,
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    onnx_path = weights_dir / f"visionguard_{args.category}.onnx"
    onnx_int8_path = weights_dir / f"visionguard_{args.category}_int8.onnx"

    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    print(f"[Export] Exporting ONNX FP32 (opset=17) -> '{onnx_path}'")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["anomaly_map", "anomaly_score"],
        dynamic_axes={
            "input": {0: "batch"},
            "anomaly_map": {0: "batch"},
            "anomaly_score": {0: "batch"},
        },
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify numerical parity between PyTorch FP32 and ONNX FP32
    with torch.no_grad():
        pt_map, pt_score = model(dummy_input)
    pt_map_np = pt_map.numpy()
    pt_score_np = pt_score.numpy()

    sess_fp32 = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_map_np, onnx_score_np = sess_fp32.run(None, {"input": dummy_input.numpy()})

    max_map_diff = float(np.max(np.abs(pt_map_np - onnx_map_np)))
    max_score_diff = float(np.max(np.abs(pt_score_np - onnx_score_np)))
    map_ok = np.allclose(pt_map_np, onnx_map_np, rtol=1e-3, atol=1e-4)
    score_ok = np.allclose(pt_score_np, onnx_score_np, rtol=1e-3, atol=1e-4)
    if not (map_ok and score_ok):
        raise AssertionError(
            f"ONNX parity check failed: max_map_diff={max_map_diff:.3e}, "
            f"max_score_diff={max_score_diff:.3e}"
        )
    print(
        f"[Parity] np.allclose PASSED (rtol=0.001, atol=0.0001) | "
        f"max_map_diff={max_map_diff:.3e} | max_score_diff={max_score_diff:.3e}"
    )

    # Dynamic INT8 quantization (MatMul/Gemm only for broad ORT CPU compatibility)
    print(f"[Quantize] Generating dynamic INT8 model -> '{onnx_int8_path}'")
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    int8_mb = onnx_int8_path.stat().st_size / (1024 * 1024)
    print(f"[Quantize] Saved INT8 model ({int8_mb:.2f} MB)")

    sess_int8 = ort.InferenceSession(
        str(onnx_int8_path), providers=["CPUExecutionProvider"]
    )
    dummy_np = dummy_input.numpy()
    _, int8_score_np = sess_int8.run(None, {"input": dummy_np})

    pt_mb = ckpt_path.stat().st_size / (1024 * 1024)
    fp32_mb = onnx_path.stat().st_size / (1024 * 1024)

    frames = max(args.benchmark_frames, 1)
    pt_ms, pt_fps = _benchmark_callable(
        lambda: model(dummy_input), warmup=5, frames=frames
    )
    fp32_ms, fp32_fps = _benchmark_callable(
        lambda: sess_fp32.run(None, {"input": dummy_np}), warmup=5, frames=frames
    )
    int8_ms, int8_fps = _benchmark_callable(
        lambda: sess_int8.run(None, {"input": dummy_np}), warmup=5, frames=frames
    )

    print(f"\n=== {frames}-Frame CPU Benchmark (1x3x{img_size}x{img_size}) ===")
    print(f"{'Runtime':<16} | {'Size (MB)':>10} | {'Mean Latency (ms)':>18} | {'FPS':>8}")
    print("-" * 62)
    print(f"{'PyTorch FP32':<16} | {pt_mb:>10.2f} | {pt_ms:>18.2f} | {pt_fps:>8.2f}")
    print(f"{'ONNX FP32':<16} | {fp32_mb:>10.2f} | {fp32_ms:>18.2f} | {fp32_fps:>8.2f}")
    print(f"{'ONNX INT8':<16} | {int8_mb:>10.2f} | {int8_ms:>18.2f} | {int8_fps:>8.2f}")
    print(
        f"\nSample score drift (INT8 vs FP32): "
        f"|{float(int8_score_np[0]):.5f} - {float(onnx_score_np[0]):.5f}| = "
        f"{abs(float(int8_score_np[0]) - float(onnx_score_np[0])):.5f}"
    )

    import json

    bench_payload = {
        "available": True,
        "category": args.category,
        "backbone": backbone,
        "img_size": img_size,
        "frames": frames,
        "max_map_diff_fp32": round(max_map_diff, 8),
        "max_score_diff_fp32": round(max_score_diff, 8),
        "score_drift_int8_vs_fp32": round(
            abs(float(int8_score_np[0]) - float(onnx_score_np[0])), 8
        ),
        "rows": [
            {
                "runtime": "PyTorch FP32",
                "size_mb": round(pt_mb, 2),
                "mean_latency_ms": round(pt_ms, 2),
                "fps": round(pt_fps, 2),
            },
            {
                "runtime": "ONNX FP32",
                "size_mb": round(fp32_mb, 2),
                "mean_latency_ms": round(fp32_ms, 2),
                "fps": round(fp32_fps, 2),
            },
            {
                "runtime": "ONNX INT8",
                "size_mb": round(int8_mb, 2),
                "mean_latency_ms": round(int8_ms, 2),
                "fps": round(int8_fps, 2),
            },
        ],
    }
    bench_path = weights_dir / f"{args.category}_benchmark.json"
    bench_path.write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")
    print(f"[Benchmark] Saved JSON report -> '{bench_path}'")


if __name__ == "__main__":
    main()
