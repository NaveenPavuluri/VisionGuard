"""Training and evaluation script for VisionGuard anomaly detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from tqdm import tqdm

from dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataloaders
from model import SUPPORTED_BACKBONES, VisionGuardAnomalyModel


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def denormalize_to_bgr(img_tensor: torch.Tensor) -> np.ndarray:
    arr = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    rgb = np.clip((arr * std + mean) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_val_strips(
    samples: list[dict],
    out_dir: Path,
    category: str,
    low: float,
    high: float,
    max_samples: int = 5,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    denom = max(high - low, 1e-6)

    # Pick 1 good + up to 4 defective samples if available
    good_items = [s for s in samples if s["label"] == 0]
    defect_items = [s for s in samples if s["label"] == 1]
    selected = good_items[:1] + defect_items[: max_samples - len(good_items[:1])]
    if len(selected) < max_samples:
        for s in samples:
            if s not in selected:
                selected.append(s)
            if len(selected) >= max_samples:
                break

    for idx, item in enumerate(selected, start=1):
        orig_bgr = denormalize_to_bgr(item["image"])
        gt = (item["mask"].squeeze().numpy() * 255.0).astype(np.uint8)
        gt_bgr = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)

        amap = item["amap"].squeeze().numpy()
        norm_map = np.clip((amap - low) / denom, 0.0, 1.0)
        heat = cv2.applyColorMap((norm_map * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(orig_bgr, 0.58, heat, 0.42, 0)

        strip = np.hstack([orig_bgr, gt_bgr, overlay])
        label_text = f"{item['defect']} | score={item['score']:.3f}"
        cv2.putText(
            strip,
            label_text,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            strip,
            label_text,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
        out_path = out_dir / f"{category}_val_{idx:02d}_{item['defect']}.png"
        cv2.imwrite(str(out_path), strip)


@torch.no_grad()
def evaluate_model(
    model: VisionGuardAnomalyModel,
    test_loader,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    model.eval()
    img_scores: list[float] = []
    img_labels: list[int] = []
    px_scores_list: list[np.ndarray] = []
    px_labels_list: list[np.ndarray] = []
    records: list[dict] = []

    for batch in test_loader:
        images = batch["image"].to(device)
        masks = batch["mask"]
        labels = batch["label"]
        defects = batch["defect"]

        amaps, scores = model(images)
        amaps_cpu = amaps.cpu()
        scores_cpu = scores.cpu()

        for i in range(images.shape[0]):
            s = float(scores_cpu[i].item())
            lbl = int(labels[i].item())
            amap_i = amaps_cpu[i]
            mask_i = masks[i]
            img_scores.append(s)
            img_labels.append(lbl)
            px_scores_list.append(amap_i.numpy().ravel())
            px_labels_list.append((mask_i.numpy().ravel() > 0.5).astype(np.uint8))
            records.append(
                {
                    "image": batch["image"][i].cpu(),
                    "mask": mask_i.cpu(),
                    "amap": amap_i,
                    "score": s,
                    "label": lbl,
                    "defect": defects[i],
                }
            )

    y_true = np.array(img_labels, dtype=np.int32)
    y_score = np.array(img_scores, dtype=np.float32)
    image_auroc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0

    px_true = np.concatenate(px_labels_list)
    px_score = np.concatenate(px_scores_list)
    pixel_auroc = float(roc_auc_score(px_true, px_score)) if len(np.unique(px_true)) > 1 else 0.0

    # Youden's J threshold
    threshold_youden = float(np.median(y_score))
    best_youden = 0.0
    if len(np.unique(y_true)) > 1:
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        best_youden = float(j_scores[best_idx])
        threshold_youden = float(thresholds[best_idx])

    # Best F1 threshold
    candidates = np.unique(np.linspace(y_score.min(), y_score.max(), 101))
    best_f1 = 0.0
    threshold_f1 = threshold_youden
    for thr in candidates:
        f1 = float(f1_score(y_true, (y_score >= thr).astype(np.int32), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            threshold_f1 = float(thr)

    optimal_threshold = float(0.5 * (threshold_f1 + threshold_youden))
    low = float(np.percentile(px_score, 5))
    high = float(np.percentile(px_score, 99.5))

    metrics = {
        "image_auroc": image_auroc,
        "pixel_auroc": pixel_auroc,
        "best_f1": best_f1,
        "youden_j": best_youden,
        "threshold": optimal_threshold,
        "threshold_f1": threshold_f1,
        "threshold_youden": threshold_youden,
        "map_norm_low": low,
        "map_norm_high": high,
        "score_min": float(y_score.min()),
        "score_max": float(y_score.max()),
    }
    return metrics, records


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VisionGuard anomaly detector.")
    parser.add_argument("--data-dir", type=str, default="data_mock")
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument(
        "--backbone",
        type=str,
        default="mobilevitv2_100",
        choices=list(SUPPORTED_BACKBONES),
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bottleneck-dim", type=int, default=96)
    parser.add_argument("--topk-pixels", type=int, default=32)
    parser.add_argument("--weights-dir", type=str, default="weights")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    device = get_device()
    data_dir = args.data_dir
    if not args.mock and data_dir == "data_mock":
        data_dir = "data"

    train_loader, test_loader, _ = build_dataloaders(
        data_dir=data_dir,
        category=args.category,
        img_size=args.img_size,
        batch_size=args.batch_size,
        mock=args.mock,
    )

    print(
        f"[VisionGuard] Device={device} | Category={args.category} | "
        f"Backbone={args.backbone} | ImgSize={args.img_size} | Mock={args.mock}"
    )
    print(
        f"[VisionGuard] Train normal samples={len(train_loader.dataset)} | "
        f"Test samples={len(test_loader.dataset)}"
    )

    model = VisionGuardAnomalyModel(
        backbone_name=args.backbone,
        img_size=args.img_size,
        bottleneck_dim=args.bottleneck_dim,
        topk_pixels=args.topk_pixels,
        pretrained=not args.no_pretrained,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.student.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05
    )

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = weights_dir / f"{args.category}_{args.backbone}.pth"

    best_loss = float("inf")
    best_epoch = 0

    pbar = tqdm(range(1, args.epochs + 1), desc="Training", unit="epoch")
    for epoch in pbar:
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(images)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        epoch_loss = running_loss / max(n_batches, 1)
        pbar.set_postfix(loss=f"{epoch_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": args.backbone,
                    "category": args.category,
                    "img_size": args.img_size,
                    "bottleneck_dim": args.bottleneck_dim,
                    "topk_pixels": args.topk_pixels,
                    "best_loss": best_loss,
                    "best_epoch": best_epoch,
                },
                ckpt_path,
            )

    print(
        f"[VisionGuard] Best checkpoint saved to '{ckpt_path}' "
        f"(epoch={best_epoch}, loss={best_loss:.4f})"
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_metrics, records = evaluate_model(model, test_loader, device)
    print(f"[Evaluation] Image-level AUROC : {eval_metrics['image_auroc']:.4f}")
    print(f"[Evaluation] Pixel-level AUROC : {eval_metrics['pixel_auroc']:.4f}")
    print(
        f"[Evaluation] Optimal Threshold : {eval_metrics['threshold']:.4f} "
        f"(F1={eval_metrics['best_f1']:.4f} @ {eval_metrics['threshold_f1']:.4f}, "
        f"YoudenJ={eval_metrics['youden_j']:.4f} @ {eval_metrics['threshold_youden']:.4f})"
    )

    config = {
        "category": args.category,
        "backbone": args.backbone,
        "img_size": args.img_size,
        "bottleneck_dim": args.bottleneck_dim,
        "topk_pixels": args.topk_pixels,
        "threshold": eval_metrics["threshold"],
        "threshold_f1": eval_metrics["threshold_f1"],
        "threshold_youden": eval_metrics["threshold_youden"],
        "map_norm_low": eval_metrics["map_norm_low"],
        "map_norm_high": eval_metrics["map_norm_high"],
        "score_min": eval_metrics["score_min"],
        "score_max": eval_metrics["score_max"],
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "metrics": {
            "image_auroc": eval_metrics["image_auroc"],
            "pixel_auroc": eval_metrics["pixel_auroc"],
            "best_f1": eval_metrics["best_f1"],
            "youden_j": eval_metrics["youden_j"],
            "best_train_loss": best_loss,
            "best_epoch": best_epoch,
        },
        "checkpoint_path": str(ckpt_path.resolve()),
    }
    cfg_path = weights_dir / f"{args.category}_config.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[VisionGuard] Saved threshold config to '{cfg_path}'")

    val_dir = Path(args.outputs_dir) / "val_samples"
    save_val_strips(
        records,
        out_dir=val_dir,
        category=args.category,
        low=eval_metrics["map_norm_low"],
        high=eval_metrics["map_norm_high"],
        max_samples=5,
    )
    print(f"[VisionGuard] Saved 5 visual validation strips to '{val_dir}'")


if __name__ == "__main__":
    main()
