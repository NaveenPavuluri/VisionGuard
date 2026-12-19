"""Dataset utilities for VisionGuard (MVTec AD layout + synthetic --mock generator)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def _render_normal_part(rng: np.random.Generator, img_size: int) -> np.ndarray:
    """Render a clean synthetic industrial bottle/disc top-view image (RGB uint8)."""
    img = np.full((img_size, img_size, 3), 232, dtype=np.uint8)
    noise = rng.normal(0, 3.0, (img_size, img_size, 3))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    cx = int(img_size * 0.5 + rng.integers(-3, 4))
    cy = int(img_size * 0.5 + rng.integers(-3, 4))
    outer_r = int(img_size * 0.36)
    mid_r = int(img_size * 0.25)
    inner_r = int(img_size * 0.13)

    shade = int(rng.integers(-6, 7))
    cv2.circle(img, (cx, cy), outer_r, (70 + shade, 82 + shade, 96 + shade), -1)
    cv2.circle(img, (cx, cy), mid_r, (148 + shade, 158 + shade, 168 + shade), -1)
    cv2.circle(img, (cx, cy), inner_r, (212 + shade, 218 + shade, 222 + shade), -1)
    cv2.circle(img, (cx, cy), outer_r, (42, 50, 60), 2)
    cv2.circle(img, (cx, cy), mid_r, (96, 106, 118), 2)
    return img


def _apply_scratch(
    rng: np.random.Generator, img: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw realistic scratch/gouge defects and return (defective_rgb, binary_mask)."""
    h, w, _ = img.shape
    out = img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    n_scratches = int(rng.integers(1, 3))
    for _ in range(n_scratches):
        angle = float(rng.uniform(0, np.pi))
        length = float(rng.uniform(h * 0.18, h * 0.36))
        cx = float(rng.uniform(w * 0.32, w * 0.68))
        cy = float(rng.uniform(h * 0.32, h * 0.68))
        dx = float(np.cos(angle) * length * 0.5)
        dy = float(np.sin(angle) * length * 0.5)
        p1 = (int(cx - dx), int(cy - dy))
        p2 = (int(cx + dx), int(cy + dy))
        thickness = int(rng.integers(3, 7))
        # High-contrast scratch color (bright metallic or dark gouge)
        color = (245, 50, 50) if rng.random() > 0.5 else (20, 22, 26)
        cv2.line(out, p1, p2, color, thickness, lineType=cv2.LINE_AA)
        cv2.line(mask, p1, p2, 255, thickness + 2, lineType=cv2.LINE_AA)

    mask = (mask > 127).astype(np.uint8) * 255
    return out, mask


def generate_mock_dataset(
    root_dir: Path,
    category: str = "bottle",
    img_size: int = 224,
    n_train: int = 40,
    n_test_good: int = 10,
    n_test_defect: int = 12,
    seed: int = 42,
) -> Path:
    """Create a synthetic MVTec AD-formatted dataset under `root_dir/<category>`."""
    cat_dir = root_dir / category
    train_good = cat_dir / "train" / "good"
    test_good = cat_dir / "test" / "good"
    test_scratch = cat_dir / "test" / "scratch"
    gt_scratch = cat_dir / "ground_truth" / "scratch"

    for d in (train_good, test_good, test_scratch, gt_scratch):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    for i in range(n_train):
        p = train_good / f"{i:03d}.png"
        if not p.exists():
            Image.fromarray(_render_normal_part(rng, img_size)).save(p)

    for i in range(n_test_good):
        p = test_good / f"{i:03d}.png"
        if not p.exists():
            Image.fromarray(_render_normal_part(rng, img_size)).save(p)

    for i in range(n_test_defect):
        p_img = test_scratch / f"{i:03d}.png"
        p_gt = gt_scratch / f"{i:03d}_mask.png"
        if not p_img.exists() or not p_gt.exists():
            base = _render_normal_part(rng, img_size)
            defective, mask = _apply_scratch(rng, base)
            Image.fromarray(defective).save(p_img)
            Image.fromarray(mask).save(p_gt)

    return cat_dir


class MVTecADDataset(Dataset):
    """MVTec AD dataset loader supporting both train (normal-only) and test splits."""

    def __init__(
        self,
        category_dir: Path | str,
        split: str = "train",
        img_size: int = 224,
    ) -> None:
        self.category_dir = Path(category_dir)
        self.split = split
        self.img_size = img_size

        if split not in {"train", "test"}:
            raise ValueError(f"Unsupported split '{split}'. Expected 'train' or 'test'.")

        self.img_transform = transforms.Compose(
            [
                transforms.Resize(
                    (img_size, img_size),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        self.mask_transform = transforms.Compose(
            [
                transforms.Resize(
                    (img_size, img_size),
                    interpolation=transforms.InterpolationMode.NEAREST,
                ),
                transforms.ToTensor(),
            ]
        )

        self.samples: list[tuple[Path, int, Path | None, str]] = []
        split_dir = self.category_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"MVTec split directory not found: {split_dir}")

        if split == "train":
            good_dir = split_dir / "good"
            if not good_dir.exists():
                raise FileNotFoundError(f"Missing train/good directory: {good_dir}")
            for img_path in sorted(p for p in good_dir.iterdir() if _is_image(p)):
                self.samples.append((img_path, 0, None, "good"))
        else:
            for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                defect_name = defect_dir.name
                is_defect = 0 if defect_name == "good" else 1
                gt_dir = self.category_dir / "ground_truth" / defect_name
                for img_path in sorted(p for p in defect_dir.iterdir() if _is_image(p)):
                    mask_path: Path | None = None
                    if is_defect and gt_dir.exists():
                        candidate_mask = gt_dir / f"{img_path.stem}_mask.png"
                        if candidate_mask.exists():
                            mask_path = candidate_mask
                        else:
                            alt_mask = gt_dir / img_path.name
                            if alt_mask.exists():
                                mask_path = alt_mask
                    self.samples.append((img_path, is_defect, mask_path, defect_name))

        if not self.samples:
            raise RuntimeError(f"No images found in {split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, label, mask_path, defect_name = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image_tensor = self.img_transform(image)

        if mask_path is not None:
            mask = Image.open(mask_path).convert("L")
            mask_tensor = (self.mask_transform(mask) > 0.5).float()
        else:
            mask_tensor = torch.zeros((1, self.img_size, self.img_size), dtype=torch.float32)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "path": str(img_path),
            "defect": defect_name,
        }


def resolve_category_dir(
    data_dir: str | Path, category: str, mock: bool, img_size: int = 224
) -> Path:
    """Resolve MVTec AD category folder, generating synthetic data if `mock=True`."""
    data_root = Path(data_dir)
    if mock:
        return generate_mock_dataset(data_root, category=category, img_size=img_size)
    cat_dir = data_root / category
    if not cat_dir.exists():
        raise FileNotFoundError(
            f"Dataset category directory not found: {cat_dir}. "
            "Pass --mock to generate a synthetic dataset for verification."
        )
    return cat_dir


def build_dataloaders(
    data_dir: str | Path,
    category: str = "bottle",
    img_size: int = 224,
    batch_size: int = 16,
    num_workers: int = 0,
    mock: bool = False,
) -> tuple[DataLoader, DataLoader, Path]:
    """Create train and test DataLoaders for the requested category."""
    cat_dir = resolve_category_dir(data_dir, category=category, mock=mock, img_size=img_size)
    train_ds = MVTecADDataset(cat_dir, split="train", img_size=img_size)
    test_ds = MVTecADDataset(cat_dir, split="test", img_size=img_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_loader, test_loader, cat_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify VisionGuard dataset loader.")
    parser.add_argument("--data-dir", type=str, default="data_mock")
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    train_loader, test_loader, cat_dir = build_dataloaders(
        data_dir=args.data_dir,
        category=args.category,
        img_size=args.img_size,
        batch_size=args.batch_size,
        mock=args.mock,
    )
    train_batch = next(iter(train_loader))
    test_batch = next(iter(test_loader))
    print(f"[Dataset] Directory   : {cat_dir}")
    print(f"[Dataset] Train count : {len(train_loader.dataset)} | batch={tuple(train_batch['image'].shape)}")
    print(f"[Dataset] Test count  : {len(test_loader.dataset)} | batch={tuple(test_batch['image'].shape)}")


if __name__ == "__main__":
    main()
