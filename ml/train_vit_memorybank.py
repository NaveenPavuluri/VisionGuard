"""High-accuracy ONNX-exportable PatchCore-style Memory Bank Anomaly Detector.

Uses a frozen Lightweight Vision Transformer backbone (TinyViT-5M or MobileViTv2)
plus a compact coreset memory bank of normal patch descriptors extracted strictly
from MVTec AD `train/good`. Exports cleanly to a single standalone ONNX file with
the exact same interface as VisionGuardONNX:
  - input         : (B, 3, H, W) float32 ImageNet-normalized
  - anomaly_map   : (B, 1, H, W) smoothed pixel-level anomaly heatmap
  - anomaly_score : (B,) image-level anomaly score
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

from dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataloaders


def _build_gaussian_kernel(kernel_size: int = 11, sigma: float = 3.0) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) * 0.5
    g1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, kernel_size, kernel_size)


class MultiScalePatchExtractor(nn.Module):
    """Extracts aligned multi-scale locally-pooled features from a frozen backbone."""

    def __init__(
        self,
        backbone_name: str = "tiny_vit_5m_224",
        out_indices: tuple[int, ...] = (1, 2),
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.out_indices = out_indices
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            features_only=True,
            out_indices=out_indices,
        )
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        # Local 3x3 average pooling smooths patch descriptors (PatchCore trick)
        smoothed = [F.avg_pool2d(f, kernel_size=3, stride=1, padding=1) for f in feats]
        target_hw = smoothed[0].shape[2:]
        aligned = [smoothed[0]]
        for f in smoothed[1:]:
            aligned.append(
                F.interpolate(f, size=target_hw, mode="bilinear", align_corners=False)
            )
        fused = torch.cat(aligned, dim=1)  # (B, C, Hf, Wf)
        return F.normalize(fused, p=2, dim=1, eps=1e-6)


class PatchCoreONNXModel(nn.Module):
    """Single-graph ONNX-exportable PatchCore detector using cosine distance."""

    def __init__(
        self,
        extractor: MultiScalePatchExtractor,
        memory_bank: torch.Tensor,  # (M, C), L2-normalized
        img_size: int = 224,
        topk_score: int = 16,
    ) -> None:
        super().__init__()
        self.extractor = extractor
        self.img_size = img_size
        self.topk_score = topk_score
        # Register transposed bank for fast MatMul: (C, M)
        self.register_buffer("bank_t", memory_bank.t().contiguous())
        self.register_buffer(
            "gauss_kernel", _build_gaussian_kernel(kernel_size=11, sigma=3.0)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused = self.extractor(x)  # (B, C, Hf, Wf), L2-normalized
        b, c, hf, wf = fused.shape
        # (B, Hf*Wf, C) @ (C, M) -> cosine similarity in [-1, 1]
        patches = fused.permute(0, 2, 3, 1).reshape(b, hf * wf, c)
        sim = torch.matmul(patches, self.bank_t)  # (B, N, M)
        max_sim, _ = torch.max(sim, dim=2)  # (B, N)
        # Cosine distance in [0, 1] (scaled to 0..1 cleanly)
        dist = torch.clamp(1.0 - max_sim, min=0.0)
        dist_map = dist.view(b, 1, hf, wf)

        # Upsample to image size & Gaussian smooth
        up_map = F.interpolate(
            dist_map,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        pad = 5  # (kernel_size - 1) // 2 for 11x11 kernel
        smooth_map = F.conv2d(up_map, self.gauss_kernel, padding=pad)

        # Image-level anomaly score: top-k mean over patch-level distances
        # (more sensitive to small real cracks/contamination than global mean)
        topk_n = min(self.topk_score, dist.shape[1])
        top_vals, _ = torch.topk(dist, k=topk_n, dim=1)
        score = 0.5 * dist.max(dim=1).values + 0.5 * top_vals.mean(dim=1)
        return smooth_map, score


def greedy_coreset_subsample(
    embeddings: torch.Tensor, max_samples: int, seed: int = 42
) -> torch.Tensor:
    """Fast k-center greedy coreset selection on CPU using cosine distance."""
    n = embeddings.shape[0]
    if n <= max_samples:
        return embeddings

    rng = torch.Generator().manual_seed(seed)
    # Random pre-filter if huge to keep greedy selection crisp on CPU
    if n > max_samples * 8:
        perm = torch.randperm(n, generator=rng)[: max_samples * 8]
        embeddings = embeddings[perm]
        n = embeddings.shape[0]

    # Pick random seed center
    first_idx = int(torch.randint(0, n, (1,), generator=rng).item())
    selected = [first_idx]
    min_dist = 1.0 - torch.matmul(embeddings, embeddings[first_idx])

    for _ in tqdm(range(1, max_samples), desc="Coreset selection", leave=False):
        next_idx = int(torch.argmax(min_dist).item())
        selected.append(next_idx)
        d = 1.0 - torch.matmul(embeddings, embeddings[next_idx])
        min_dist = torch.minimum(min_dist, d)

    return embeddings[selected].contiguous()


def save_val_strips(
    samples: list[dict],
    out_dir: Path,
    category: str,
    low: float,
    high: float,
    max_samples: int = 6,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    denom = max(high - low, 1e-6)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)

    good = [s for s in samples if s["label"] == 0][:2]
    bad = [s for s in samples if s["label"] == 1][: max_samples - len(good)]
    for idx, item in enumerate(good + bad, start=1):
        arr = item["image"].numpy().transpose(1, 2, 0)
        rgb = np.clip((arr * std + mean) * 255.0, 0, 255).astype(np.uint8)
        orig_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gt = (item["mask"].squeeze().numpy() * 255.0).astype(np.uint8)
        gt_bgr = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)
        amap = item["amap"].squeeze().numpy()
        norm_map = np.clip((amap - low) / denom, 0.0, 1.0)
        heat = cv2.applyColorMap((norm_map * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(orig_bgr, 0.56, heat, 0.44, 0)
        strip = np.hstack([orig_bgr, gt_bgr, overlay])
        txt = f"{item['defect']} | score={item['score']:.4f}"
        cv2.putText(strip, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(strip, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
        cv2.imwrite(str(out_dir / f"{category}_patchcore_{idx:02d}_{item['defect']}.png"), strip)


def _bench(fn, warmup: int = 8, frames: int = 60) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(frames):
        fn()
    elapsed = time.perf_counter() - t0
    mean_ms = (elapsed / frames) * 1000.0
    return mean_ms, 1000.0 / max(mean_ms, 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument("--backbone", type=str, default="tiny_vit_5m_224")
    parser.add_argument("--out-indices", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--coreset-size", type=int, default=2048)
    parser.add_argument("--topk-score", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--weights-dir", type=str, default="weights")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--benchmark-frames", type=int, default=60)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    train_loader, test_loader, cat_dir = build_dataloaders(
        data_dir=args.data_dir,
        category=args.category,
        img_size=args.img_size,
        batch_size=args.batch_size,
        mock=False,
    )
    print(
        f"[PatchCore] Category={args.category} | Backbone={args.backbone} | "
        f"Indices={args.out_indices} | Coreset={args.coreset_size} | "
        f"Train={len(train_loader.dataset)} normal | Test={len(test_loader.dataset)}"
    )

    extractor = MultiScalePatchExtractor(
        backbone_name=args.backbone, out_indices=tuple(args.out_indices)
    )

    # 1) Build memory bank strictly from train/good
    all_patches: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in tqdm(train_loader, desc="Extracting normal patches"):
            fused = extractor(batch["image"])  # (B, C, Hf, Wf)
            b, c, hf, wf = fused.shape
            patches = fused.permute(0, 2, 3, 1).reshape(b * hf * wf, c)
            all_patches.append(patches)

    bank_raw = torch.cat(all_patches, dim=0)
    print(f"[PatchCore] Total normal patch vectors: {tuple(bank_raw.shape)}")
    memory_bank = greedy_coreset_subsample(
        bank_raw, max_samples=args.coreset_size, seed=42
    )
    print(f"[PatchCore] Selected coreset memory bank: {tuple(memory_bank.shape)}")

    model = PatchCoreONNXModel(
        extractor=extractor,
        memory_bank=memory_bank,
        img_size=args.img_size,
        topk_score=args.topk_score,
    )
    model.eval()

    # 2) Evaluate on held-out MVTec AD test split
    img_scores: list[float] = []
    img_labels: list[int] = []
    px_scores: list[np.ndarray] = []
    px_labels: list[np.ndarray] = []
    records: list[dict] = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating test set"):
            amaps, scores = model(batch["image"])
            for i in range(batch["image"].shape[0]):
                s = float(scores[i].item())
                lbl = int(batch["label"][i].item())
                amap_i = amaps[i]
                mask_i = batch["mask"][i]
                img_scores.append(s)
                img_labels.append(lbl)
                px_scores.append(amap_i.numpy().ravel())
                px_labels.append((mask_i.numpy().ravel() > 0.5).astype(np.uint8))
                records.append(
                    {
                        "image": batch["image"][i],
                        "mask": mask_i,
                        "amap": amap_i,
                        "score": s,
                        "label": lbl,
                        "defect": batch["defect"][i],
                    }
                )

    y_true = np.array(img_labels, dtype=np.int32)
    y_score = np.array(img_scores, dtype=np.float32)
    p_true = np.concatenate(px_labels)
    p_score = np.concatenate(px_scores)

    img_auroc = float(roc_auc_score(y_true, y_score))
    px_auroc = float(roc_auc_score(p_true, p_score))

    fpr, tpr, roc_thrs = roc_curve(y_true, y_score)
    youden = tpr - fpr
    best_y_idx = int(np.argmax(youden))
    thr_youden = float(roc_thrs[best_y_idx])

    cand_thrs = np.unique(y_score)
    best_f1 = -1.0
    thr_f1 = thr_youden
    for t in cand_thrs:
        preds = (y_score >= t).astype(np.int32)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            thr_f1 = float(t)

    # Prefer F1-optimal threshold when balanced, print full metrics
    preds_opt = (y_score >= thr_f1).astype(np.int32)
    acc = float(accuracy_score(y_true, preds_opt))
    prec = float(precision_score(y_true, preds_opt, zero_division=0))
    rec = float(recall_score(y_true, preds_opt, zero_division=0))
    cm = confusion_matrix(y_true, preds_opt).tolist()

    # Per-defect recall breakdown
    per_defect: dict[str, str] = {}
    for dname in sorted({r["defect"] for r in records}):
        sub = [r for r in records if r["defect"] == dname]
        if dname == "good":
            ok = sum(1 for r in sub if r["score"] < thr_f1)
            per_defect[dname] = f"{ok}/{len(sub)} PASS"
        else:
            ok = sum(1 for r in sub if r["score"] >= thr_f1)
            per_defect[dname] = f"{ok}/{len(sub)} DEFECT"

    fit_sec = time.perf_counter() - t_all
    print(f"\n=== MVTec AD '{args.category}' Results ({args.backbone}) ===")
    print(f"Fit + Eval time   : {fit_sec:.1f} s")
    print(f"Image-level AUROC : {img_auroc:.4f}")
    print(f"Pixel-level AUROC : {px_auroc:.4f}")
    print(f"Accuracy          : {acc * 100:.2f}% ({int(round(acc * len(y_true)))}/{len(y_true)})")
    print(f"Precision         : {prec * 100:.2f}%")
    print(f"Recall            : {rec * 100:.2f}%")
    print(f"F1 Score          : {best_f1:.4f} (@ threshold={thr_f1:.4f})")
    print(f"Confusion Matrix  : {cm}  [[TN, FP], [FN, TP]]")
    print(f"Per-defect split  : {per_defect}")

    # Good vs defect score separation
    good_scores = y_score[y_true == 0]
    bad_scores = y_score[y_true == 1]
    print(
        f"Score ranges      : good=[{good_scores.min():.4f}, {good_scores.max():.4f}] | "
        f"defect=[{bad_scores.min():.4f}, {bad_scores.max():.4f}]"
    )

    if not args.export_onnx:
        return

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32 = weights_dir / f"visionguard_{args.category}.onnx"
    onnx_int8 = weights_dir / f"visionguard_{args.category}_int8.onnx"
    pth_path = weights_dir / f"{args.category}_{args.backbone}_patchcore.pth"

    torch.save({"model_state_dict": model.state_dict()}, pth_path)

    dummy = torch.randn(1, 3, args.img_size, args.img_size, dtype=torch.float32)
    print(f"\n[Export] Exporting ONNX FP32 -> '{onnx_fp32}'")
    torch.onnx.export(
        model,
        dummy,
        str(onnx_fp32),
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

    with torch.no_grad():
        pt_map, pt_score = model(dummy)
    sess_fp32 = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    ox_map, ox_score = sess_fp32.run(None, {"input": dummy.numpy()})
    max_map_diff = float(np.max(np.abs(pt_map.numpy() - ox_map)))
    max_score_diff = float(np.max(np.abs(pt_score.numpy() - ox_score)))
    print(
        f"[Parity] max_map_diff={max_map_diff:.3e} | max_score_diff={max_score_diff:.3e}"
    )

    print(f"[Quantize] Generating dynamic INT8 -> '{onnx_int8}'")
    quantize_dynamic(
        model_input=str(onnx_fp32),
        model_output=str(onnx_int8),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    sess_int8 = ort.InferenceSession(str(onnx_int8), providers=["CPUExecutionProvider"])
    _, ox_score_int8 = sess_int8.run(None, {"input": dummy.numpy()})
    drift = float(abs(float(ox_score_int8[0]) - float(ox_score[0])))

    # Evaluate INT8 directly on test set to verify accuracy honestly!
    int8_scores: list[float] = []
    for batch in test_loader:
        for i in range(batch["image"].shape[0]):
            inp = batch["image"][i : i + 1].numpy()
            _, sc = sess_int8.run(None, {"input": inp})
            int8_scores.append(float(sc[0]))
    int8_y = np.array(int8_scores, dtype=np.float32)
    int8_auroc = float(roc_auc_score(y_true, int8_y))
    int8_f1_best = max(
        float(f1_score(y_true, (int8_y >= t).astype(np.int32), zero_division=0))
        for t in np.unique(int8_y)
    )
    print(
        f"[INT8 Check] Image AUROC={int8_auroc:.4f} | Best F1={int8_f1_best:.4f} | "
        f"Sample drift={drift:.5f}"
    )

    # Benchmark CPU latency/FPS
    dummy_np = dummy.numpy()
    frames = max(args.benchmark_frames, 1)
    pt_ms, pt_fps = _bench(lambda: model(dummy), warmup=5, frames=frames)
    fp32_ms, fp32_fps = _bench(
        lambda: sess_fp32.run(None, {"input": dummy_np}), warmup=5, frames=frames
    )
    int8_ms, int8_fps = _bench(
        lambda: sess_int8.run(None, {"input": dummy_np}), warmup=5, frames=frames
    )

    pt_mb = pth_path.stat().st_size / (1024 * 1024)
    fp32_mb = onnx_fp32.stat().st_size / (1024 * 1024)
    int8_mb = onnx_int8.stat().st_size / (1024 * 1024)
    print(f"\n=== {frames}-Frame CPU Benchmark (1x3x{args.img_size}x{args.img_size}) ===")
    print(f"{'Runtime':<16} | {'Size (MB)':>10} | {'Mean Latency (ms)':>18} | {'FPS':>8}")
    print("-" * 62)
    print(f"{'PyTorch FP32':<16} | {pt_mb:>10.2f} | {pt_ms:>18.2f} | {pt_fps:>8.2f}")
    print(f"{'ONNX FP32':<16} | {fp32_mb:>10.2f} | {fp32_ms:>18.2f} | {fp32_fps:>8.2f}")
    print(f"{'ONNX INT8':<16} | {int8_mb:>10.2f} | {int8_ms:>18.2f} | {int8_fps:>8.2f}")

    low = float(np.percentile(p_score, 5))
    high = float(np.percentile(p_score, 99.5))
    config = {
        "category": args.category,
        "backbone": f"{args.backbone} (PatchCore)",
        "method": "patchcore_memory_bank",
        "dataset": "MVTec AD (real)",
        "img_size": args.img_size,
        "coreset_size": int(memory_bank.shape[0]),
        "topk_score": args.topk_score,
        "threshold": thr_f1,
        "threshold_f1": thr_f1,
        "threshold_youden": thr_youden,
        "map_norm_low": low,
        "map_norm_high": high,
        "score_min": float(y_score.min()),
        "score_max": float(y_score.max()),
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "metrics": {
            "image_auroc": round(img_auroc, 4),
            "pixel_auroc": round(px_auroc, 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "best_f1": round(best_f1, 4),
            "int8_image_auroc": round(int8_auroc, 4),
            "int8_best_f1": round(int8_f1_best, 4),
            "confusion_matrix": cm,
            "per_defect": per_defect,
            "fit_seconds": round(fit_sec, 1),
        },
    }
    cfg_path = weights_dir / f"{args.category}_config.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    bench_payload = {
        "available": True,
        "category": args.category,
        "backbone": f"{args.backbone} (PatchCore)",
        "dataset": "MVTec AD (real)",
        "img_size": args.img_size,
        "frames": frames,
        "max_map_diff_fp32": round(max_map_diff, 8),
        "max_score_diff_fp32": round(max_score_diff, 8),
        "score_drift_int8_vs_fp32": round(drift, 8),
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
    (weights_dir / f"{args.category}_benchmark.json").write_text(
        json.dumps(bench_payload, indent=2), encoding="utf-8"
    )
    save_val_strips(
        records,
        out_dir=Path(args.outputs_dir) / "val_samples",
        category=args.category,
        low=low,
        high=high,
        max_samples=6,
    )
    print(f"\n[Done] Saved config, benchmark & validation strips to '{weights_dir}' and '{args.outputs_dir}'")


if __name__ == "__main__":
    main()
