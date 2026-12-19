"""VisionGuard anomaly detection architecture (timm Teacher + Student distillation head)."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_BACKBONES = ("mobilevitv2_100", "tiny_vit_5m_224")


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StudentDistillationDecoder(nn.Module):
    """Lightweight reverse feature-distillation bottleneck & FPN decoder."""

    def __init__(
        self,
        feature_channels: Sequence[int],
        bottleneck_dim: int = 96,
    ) -> None:
        super().__init__()
        c1, c2, c3 = feature_channels
        self.proj1 = nn.Conv2d(c1, bottleneck_dim, kernel_size=1, bias=False)
        self.proj2 = nn.Conv2d(c2, bottleneck_dim, kernel_size=1, bias=False)
        self.proj3 = nn.Conv2d(c3, bottleneck_dim, kernel_size=1, bias=False)

        self.fuse = _ConvBlock(bottleneck_dim * 3, bottleneck_dim)

        self.dec3 = _ConvBlock(bottleneck_dim, c3)
        self.dec2 = _ConvBlock(bottleneck_dim + c3, c2)
        self.dec1 = _ConvBlock(bottleneck_dim + c2, c1)

    def forward(
        self, f1: torch.Tensor, f2: torch.Tensor, f3: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_hw = f3.shape[2:]
        p1 = F.interpolate(
            self.proj1(f1), size=target_hw, mode="bilinear", align_corners=False
        )
        p2 = F.interpolate(
            self.proj2(f2), size=target_hw, mode="bilinear", align_corners=False
        )
        p3 = self.proj3(f3)

        latent = self.fuse(torch.cat([p1, p2, p3], dim=1))

        s3 = self.dec3(latent)
        up2 = F.interpolate(s3, size=f2.shape[2:], mode="bilinear", align_corners=False)
        s2 = self.dec2(torch.cat([self.proj2(f2), up2], dim=1))
        up1 = F.interpolate(s2, size=f1.shape[2:], mode="bilinear", align_corners=False)
        s1 = self.dec1(torch.cat([self.proj1(f1), up1], dim=1))
        return s1, s2, s3


def _build_gaussian_kernel(kernel_size: int = 9, sigma: float = 2.0) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) * 0.5
    g1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, kernel_size, kernel_size)


class VisionGuardAnomalyModel(nn.Module):
    """ONNX-exportable Teacher-Student feature distillation anomaly detector.

    Trained strictly on normal (`good`) images. Outputs:
      - anomaly_map   : (B, 1, H, W) smoothed pixel-level anomaly heatmap
      - anomaly_score : (B,) scalar image-level anomaly score (top-k mean)
    """

    def __init__(
        self,
        backbone_name: str = "mobilevitv2_100",
        img_size: int = 224,
        bottleneck_dim: int = 96,
        topk_pixels: int = 32,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        self.bottleneck_dim = bottleneck_dim
        self.topk_pixels = topk_pixels

        self.teacher = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3),
        )
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()

        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            feats = self.teacher(dummy)
            channels = [int(f.shape[1]) for f in feats]

        self.feature_channels = channels
        self.student = StudentDistillationDecoder(
            feature_channels=channels,
            bottleneck_dim=bottleneck_dim,
        )
        self.register_buffer("gauss_kernel", _build_gaussian_kernel(kernel_size=9, sigma=2.0))

    def train(self, mode: bool = True) -> "VisionGuardAnomalyModel":
        super().train(mode)
        # Keep frozen teacher in eval mode at all times (stable BN stats)
        self.teacher.eval()
        return self

    def _cosine_anomaly_map(
        self, t: torch.Tensor, s: torch.Tensor, out_hw: Tuple[int, int]
    ) -> torch.Tensor:
        t_norm = F.normalize(t, p=2, dim=1, eps=1e-6)
        s_norm = F.normalize(s, p=2, dim=1, eps=1e-6)
        cos_dist = (1.0 - (t_norm * s_norm).sum(dim=1, keepdim=True)) * 0.5
        return F.interpolate(cos_dist, size=out_hw, mode="bilinear", align_corners=False)

    def forward_features(
        self, x: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
        with torch.no_grad():
            t1, t2, t3 = self.teacher(x)
        s1, s2, s3 = self.student(t1, t2, t3)
        return (t1, t2, t3), (s1, s2, s3)

    def compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        (t1, t2, t3), (s1, s2, s3) = self.forward_features(x)
        l1 = (1.0 - F.cosine_similarity(t1, s1, dim=1, eps=1e-6)).mean()
        l2 = (1.0 - F.cosine_similarity(t2, s2, dim=1, eps=1e-6)).mean()
        l3 = (1.0 - F.cosine_similarity(t3, s3, dim=1, eps=1e-6)).mean()
        return (l1 + l2 + l3) / 3.0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out_hw = (self.img_size, self.img_size)
        with torch.no_grad():
            t1, t2, t3 = self.teacher(x)
        s1, s2, s3 = self.student(t1, t2, t3)

        m1 = self._cosine_anomaly_map(t1, s1, out_hw)
        m2 = self._cosine_anomaly_map(t2, s2, out_hw)
        m3 = self._cosine_anomaly_map(t3, s3, out_hw)
        anomaly_map = (m1 + m2 + m3) / 3.0

        # Smooth heatmap with fixed Gaussian buffer (ONNX-friendly conv2d)
        pad = int(math.floor(self.gauss_kernel.shape[-1] / 2))
        anomaly_map = F.conv2d(anomaly_map, self.gauss_kernel, padding=pad)

        # Scalar image-level anomaly score via top-k mean over spatial pixels
        flat = anomaly_map.flatten(start_dim=1)
        topk_vals, _ = torch.topk(flat, k=self.topk_pixels, dim=1)
        anomaly_score = topk_vals.mean(dim=1)
        return anomaly_map, anomaly_score
