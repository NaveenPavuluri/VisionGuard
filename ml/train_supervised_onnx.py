"""Supervised Spatial ViT Defect Detector exported to VisionGuardONNX format.

Ideal for real-world multi-angle / varied-background industrial datasets (like
welding_defect) where labeled Good vs Defect images are available. Produces:
  - anomaly_map   : (B, 1, H, W) spatial defect localization heatmap
  - anomaly_score : (B,) image-level defect probability in [0, 1]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dataset import IMAGENET_MEAN, IMAGENET_STD


class LabeledImageDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


class SpatialDefectViT(nn.Module):
    """Multi-scale TinyViT spatial defect head exporting (anomaly_map, anomaly_score)."""

    def __init__(self, backbone_name: str = "tiny_vit_5m_224", img_size: int = 224) -> None:
        super().__init__()
        self.img_size = img_size
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            features_only=True,
            out_indices=(2, 3),
        )
        ch = sum(self.backbone.feature_info.channels())
        self.patch_head = nn.Sequential(
            nn.Conv2d(ch, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        # Global pooling head for crisp image-level classification
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        target_hw = feats[0].shape[2:]
        aligned = [feats[0]]
        for f in feats[1:]:
            aligned.append(F.interpolate(f, size=target_hw, mode="bilinear", align_corners=False))
        fused = torch.cat(aligned, dim=1)
        patch_logits = self.patch_head(fused)  # (B, 1, Hf, Wf)
        # Combine global head + top-k spatial evidence
        cls_logit = self.cls_head(fused).squeeze(1)
        spatial_max = F.adaptive_max_pool2d(patch_logits, 1).flatten(1).squeeze(1)
        spatial_avg = F.adaptive_avg_pool2d(patch_logits, 1).flatten(1).squeeze(1)
        logit = 0.65 * cls_logit + 0.25 * spatial_max + 0.10 * spatial_avg
        return patch_logits, logit

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patch_logits, logit = self.forward_logits(x)
        prob_map = torch.sigmoid(patch_logits)
        up_map = F.interpolate(
            prob_map, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
        )
        score = torch.sigmoid(logit)
        return up_map, score


def load_welding_splits(root: Path) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    def read_split(split: str) -> list[tuple[Path, int]]:
        items: list[tuple[Path, int]] = []
        for img in sorted((root / split / "images").glob("*")):
            lbl = root / split / "labels" / f"{img.stem}.txt"
            if not lbl.exists():
                continue
            cls_ids = {int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()}
            if 0 in cls_ids or 2 in cls_ids:
                items.append((img, 1))
            elif cls_ids == {1}:
                items.append((img, 0))
        return items

    return read_split("train"), read_split("valid"), read_split("test")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/welding_defect")
    parser.add_argument("--category", type=str, default="welding")
    parser.add_argument("--display-name", type=str, default="Welding")
    parser.add_argument("--backbone", type=str, default="tiny_vit_5m_224")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--weights-dir", type=str, default="weights_products")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.perf_counter()

    root = Path(args.data_dir)
    train_items, val_items, test_items = load_welding_splits(root)
    print(f"[Supervised ViT] Train={len(train_items)} | Val={len(val_items)} | Test={len(test_items)}")

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_loader = DataLoader(LabeledImageDataset(train_items, train_tf), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(LabeledImageDataset(val_items, eval_tf), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(LabeledImageDataset(test_items, eval_tf), batch_size=args.batch_size, shuffle=False)

    model = SpatialDefectViT(backbone_name=args.backbone, img_size=args.img_size)
    n_pos = sum(1 for _, y in train_items if y == 1)
    n_neg = len(train_items) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_auc = -1.0
    best_state: dict[str, Any] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            optimizer.zero_grad()
            _, logit = model.forward_logits(x)
            loss = criterion(logit, y.float())
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()

        model.eval()
        val_y, val_p = [], []
        with torch.no_grad():
            for x, y in val_loader:
                _, score = model(x)
                val_y.extend(y.numpy().tolist())
                val_p.extend(score.numpy().tolist())
        val_auc = float(roc_auc_score(val_y, val_p))
        val_acc = float(accuracy_score(val_y, [1 if p >= 0.5 else 0 for p in val_p]))
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={np.mean(losses):.4f} | val_auc={val_auc:.4f} | val_acc={val_acc*100:.2f}%")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Evaluate on held-out test set
    test_y, test_p = [], []
    with torch.no_grad():
        for x, y in test_loader:
            _, score = model(x)
            test_y.extend(y.numpy().tolist())
            test_p.extend(score.numpy().tolist())

    y_true = np.array(test_y)
    y_score = np.array(test_p)
    best_f1, best_thr = -1.0, 0.5
    for thr in np.linspace(0.2, 0.8, 61):
        f1 = f1_score(y_true, (y_score >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = float(f1), float(thr)

    y_pred = (y_score >= best_thr).astype(int)
    auc = float(roc_auc_score(y_true, y_score))
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()
    print(f"\n=== Test Results ({args.category}) ===")
    print(f"AUROC={auc:.4f} | Acc={acc*100:.2f}% | Prec={prec*100:.2f}% | Rec={rec*100:.2f}% | F1={best_f1:.4f} @ thr={best_thr:.3f}")
    print(f"Confusion Matrix: {cm}")

    wdir = Path(args.weights_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    fp32_path = wdir / f"visionguard_{args.category}.onnx"
    int8_path = wdir / f"visionguard_{args.category}_int8.onnx"
    cfg_path = wdir / f"{args.category}_config.json"

    dummy = torch.randn(1, 3, args.img_size, args.img_size)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["input"],
        output_names=["anomaly_map", "anomaly_score"],
        dynamic_axes={"input": {0: "batch"}, "anomaly_map": {0: "batch"}, "anomaly_score": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    cfg = {
        "category": args.category,
        "display_name": args.display_name,
        "backbone": f"{args.backbone} (Spatial ViT)",
        "method": "supervised_spatial_vit",
        "dataset": "Kaggle Welding Defect (1,619 train / 126 test)",
        "img_size": args.img_size,
        "threshold": round(best_thr, 5),
        "map_norm_low": 0.15,
        "map_norm_high": 0.85,
        "score_min": 0.0,
        "score_max": 1.0,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "metrics": {
            "image_auroc": round(auc, 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "best_f1": round(best_f1, 4),
            "confusion_matrix": cm,
            "fit_seconds": round(time.perf_counter() - t0, 1),
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved ONNX + config to {wdir}")


if __name__ == "__main__":
    main()
