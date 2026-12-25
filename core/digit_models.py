"""
High-Capacity Digit Recognition Architectures & HOG Feature Extractors (11 Classes):
- Classes 0..9 : Actual digits 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 (enables multi-digit numbers 1..100+)
- Class 10     : Empty / noise / leftover grid-line artifact rejection class
1. SudokuResNetCBAM48 (PyTorch v3): Multi-Scale Stem + Residual CBAM (Channel SE + Spatial Attention) (48x48)
2. SudokuConvNeXtSE48 (PyTorch v3): Large-Kernel 5x5 Depthwise ConvNeXt + LayerNorm + SE Attention (48x48)
3. SudokuResNetCNN (PyTorch v2): Residual ConvNet + Squeeze-and-Excitation + Dual Avg/Max Pooling (32x32)
4. SudokuDigitCNN (Legacy 28x28 CNN kept for backward compatibility)
5. extract_hog_and_pixel_features (OpenCV HOG + spatial pixels -> 580-dim L2 vector for 32x32 KNN)
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH_SIZE = 32
PATCH_SIZE_V3 = 48
PATCH_SIZE_V7 = 64
NUM_CLASSES = 11
NOISE_CLASS = 10


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for emphasizing discriminative stroke features."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SpatialAttention(nn.Module):
    """CBAM spatial attention highlighting discriminative glyph landmarks (beaks, serifs, crossbars)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=pad, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sig(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class ResidualCBAMBlock(nn.Module):
    """Residual 3x3 block with BatchNorm, SiLU, Channel SE, and Spatial CBAM attention."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.sa = SpatialAttention(kernel_size=5)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.sa(self.se(out))
        return self.act(out + self.shortcut(x))


class SudokuResNetCBAM48(nn.Module):
    """v3 Backbone A: Multi-Scale 3x3+5x5 Stem + 4-Stage Residual CBAM (48x48 -> 11 classes)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem3 = nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False)
        self.stem5 = nn.Conv2d(1, 24, kernel_size=5, padding=2, bias=False)
        self.stem_norm = nn.Sequential(nn.BatchNorm2d(48), nn.SiLU(inplace=True))

        # 48x48 -> 24x24
        self.stage1 = nn.Sequential(
            ResidualCBAMBlock(48, 48),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.06),
        )
        # 24x24 -> 12x12
        self.stage2 = nn.Sequential(
            ResidualCBAMBlock(48, 96),
            ResidualCBAMBlock(96, 96),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
        )
        # 12x12 -> 6x6
        self.stage3 = nn.Sequential(
            ResidualCBAMBlock(96, 192),
            ResidualCBAMBlock(192, 192),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )
        # 6x6 refinement
        self.stage4 = nn.Sequential(
            ResidualCBAMBlock(192, 256),
            ResidualCBAMBlock(256, 256),
            nn.Dropout2d(0.20),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_norm(torch.cat([self.stem3(x), self.stem5(x)], dim=1))
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm for ConvNeXt blocks (uses fused F.layer_norm)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.permute(0, 2, 3, 1),
            (self.weight.shape[0],),
            self.weight,
            self.bias,
            self.eps,
        ).permute(0, 3, 1, 2)


class ConvNeXtSEBlock(nn.Module):
    """Large-kernel depthwise ConvNeXt block with inverted bottleneck, GELU, SE, and LayerScale."""

    def __init__(self, dim: int, kernel_size: int = 5, mlp_ratio: int = 3, layer_scale: float = 1e-4) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = LayerNorm2d(dim)
        hidden = dim * mlp_ratio
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.se = SEBlock(dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv2(self.act(self.pwconv1(x)))
        x = self.se(x)
        return shortcut + self.gamma[:, None, None] * x


class SudokuConvNeXtSE48(nn.Module):
    """v3 Backbone B: Modern Large-Kernel ConvNeXt-SE architecture (48x48 -> 11 classes)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, padding=1),
            LayerNorm2d(48),
            nn.GELU(),
        )
        # 48x48 -> 24x24
        self.stage1 = nn.Sequential(
            ConvNeXtSEBlock(48, kernel_size=5),
            LayerNorm2d(48),
            nn.Conv2d(48, 96, kernel_size=2, stride=2),
            nn.Dropout2d(0.06),
        )
        # 24x24 -> 12x12
        self.stage2 = nn.Sequential(
            ConvNeXtSEBlock(96, kernel_size=5),
            ConvNeXtSEBlock(96, kernel_size=5),
            LayerNorm2d(96),
            nn.Conv2d(96, 160, kernel_size=2, stride=2),
            nn.Dropout2d(0.10),
        )
        # 12x12 -> 6x6
        self.stage3 = nn.Sequential(
            ConvNeXtSEBlock(160, kernel_size=5),
            ConvNeXtSEBlock(160, kernel_size=5),
            ConvNeXtSEBlock(160, kernel_size=5),
            LayerNorm2d(160),
            nn.Conv2d(160, 256, kernel_size=2, stride=2),
            nn.Dropout2d(0.15),
        )
        # 6x6 refinement
        self.stage4 = nn.Sequential(
            ConvNeXtSEBlock(256, kernel_size=3),
            ConvNeXtSEBlock(256, kernel_size=3),
            nn.Dropout2d(0.20),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


class ViTAttention(nn.Module):
    """Explicit ONNX-friendly Multi-Head Self-Attention (avoids fused MHA quantization quirks)."""

    def __init__(self, dim: int = 256, num_heads: int = 8, attn_drop: float = 0.08, proj_drop: float = 0.10) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


class ViTBlock(nn.Module):
    """Pre-Norm Transformer Encoder Block with LayerScale for stable global glyph reasoning."""

    def __init__(self, dim: int = 256, num_heads: int = 8, mlp_ratio: int = 3, drop: float = 0.10) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ViTAttention(dim=dim, num_heads=num_heads, attn_drop=drop * 0.8, proj_drop=drop)
        self.gamma1 = nn.Parameter(1e-2 * torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )
        self.gamma2 = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.gamma1 * self.attn(self.norm1(x))
        x = x + self.gamma2 * self.mlp(self.norm2(x))
        return x


class SudokuConvViT48(nn.Module):
    """v5/v6/v7 Backbone C: Hybrid Convolutional Vision Transformer (ConvStem + 5-Layer 8-Head ViT).
    Supports both 48x48 (grid_tokens=36) and high-res 64x64 (grid_tokens=64) seamlessly!
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dim: int = 256,
        depth: int = 5,
        num_heads: int = 8,
        img_size: int = 48,
    ) -> None:
        super().__init__()
        self.img_size = img_size
        tok_side = img_size // 8  # 6 for 48x48 (36 tokens), 8 for 64x64 (64 tokens)
        # Local multi-scale stroke encoder: img_size -> /2 -> /4 -> /8
        self.conv_stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            ResidualSEBlock(32, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),
            ResidualSEBlock(64, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.08),
            ResidualSEBlock(128, dim),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + tok_side * tok_side, dim) * 0.02)
        self.pos_drop = nn.Dropout(0.08)
        self.blocks = nn.Sequential(*[ViTBlock(dim=dim, num_heads=num_heads, mlp_ratio=3, drop=0.10) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_stem(x)  # (B, dim, 6, 6)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 36, dim)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        seq = self.pos_drop(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        seq = self.norm(self.blocks(seq))
        cls_out = seq[:, 0]
        mean_out = seq[:, 1:].mean(dim=1)
        return self.head(torch.cat([cls_out, mean_out], dim=1))


# =============================================================================
# Model v7 Flagship Architectures (64x64 4-Family Teacher + Distilled Student)
# =============================================================================

class GRN2d(nn.Module):
    """Global Response Normalization (ConvNeXt-V2, Woo et al.) — prevents channel collapse."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Explicit sqrt(sum(x^2)+eps) for 100% FP16/ONNX numerical stability
        gx = torch.sqrt(torch.sum(x * x, dim=(2, 3), keepdim=True) + self.eps)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """ConvNeXt-V2 large-kernel depthwise block with GRN, SE, and LayerScale."""

    def __init__(self, dim: int, kernel_size: int = 7, mlp_ratio: int = 3, layer_scale: float = 1e-4) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = LayerNorm2d(dim)
        hidden = dim * mlp_ratio
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GRN2d(hidden)
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.se = SEBlock(dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.grn(self.act(self.pwconv1(x)))
        x = self.se(self.pwconv2(x))
        return shortcut + self.gamma[:, None, None] * x


class ECABlock(nn.Module):
    """Efficient Channel Attention (CVPR 2020) — zero-reduction local cross-channel gating."""

    def __init__(self, kernel_size: int = 5) -> None:
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg(x).squeeze(-1).transpose(1, 2)  # (B, 1, C)
        y = self.sig(self.conv(y)).transpose(1, 2).unsqueeze(-1)  # (B, C, 1, 1)
        return x * y


class DenseECALayer(nn.Module):
    """Bottleneck DenseNet layer with ECA attention preserving low-level edge micro-features."""

    def __init__(self, in_ch: int, growth: int) -> None:
        super().__init__()
        mid = growth * 4
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, growth, kernel_size=3, padding=1, bias=False),
            ECABlock(kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.net(x)], dim=1)


class DenseECABlock(nn.Module):
    def __init__(self, in_ch: int, num_layers: int, growth: int) -> None:
        super().__init__()
        layers = []
        ch = in_ch
        for _ in range(num_layers):
            layers.append(DenseECALayer(ch, growth))
            ch += growth
        self.block = nn.Sequential(*layers)
        self.out_ch = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SudokuResNetCBAM64(nn.Module):
    """v7 Teacher 1: High-Res 64x64 Multi-Scale (3+5+7) Stem + Wide 4-Stage Residual CBAM (~6.5M params)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem3 = nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False)
        self.stem5 = nn.Conv2d(1, 24, kernel_size=5, padding=2, bias=False)
        self.stem7 = nn.Conv2d(1, 16, kernel_size=7, padding=3, bias=False)
        self.stem_norm = nn.Sequential(nn.BatchNorm2d(64), nn.SiLU(inplace=True))

        # 64 -> 32
        self.stage1 = nn.Sequential(
            ResidualCBAMBlock(64, 64),
            ResidualCBAMBlock(64, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),
        )
        # 32 -> 16
        self.stage2 = nn.Sequential(
            ResidualCBAMBlock(64, 128),
            ResidualCBAMBlock(128, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.08),
        )
        # 16 -> 8
        self.stage3 = nn.Sequential(
            ResidualCBAMBlock(128, 256),
            ResidualCBAMBlock(256, 256),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.12),
        )
        # 8 -> 8
        self.stage4 = nn.Sequential(
            ResidualCBAMBlock(256, 352),
            ResidualCBAMBlock(352, 352),
            nn.Dropout2d(0.18),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(704, 320, bias=False),
            nn.BatchNorm1d(320),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(320, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_norm(torch.cat([self.stem3(x), self.stem5(x), self.stem7(x)], dim=1))
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


class SudokuConvNeXtV2_64(nn.Module):
    """v7 Teacher 2: High-Res 64x64 Large-Kernel (7x7) ConvNeXt-V2 with GRN & SE (~5.6M params)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            LayerNorm2d(64),
            nn.GELU(),
        )
        # 64 -> 32
        self.stage1 = nn.Sequential(
            ConvNeXtV2Block(64, kernel_size=7, mlp_ratio=4),
            ConvNeXtV2Block(64, kernel_size=7, mlp_ratio=4),
            LayerNorm2d(64),
            nn.Conv2d(64, 144, kernel_size=2, stride=2),
            nn.Dropout2d(0.05),
        )
        # 32 -> 16
        self.stage2 = nn.Sequential(
            ConvNeXtV2Block(144, kernel_size=7, mlp_ratio=4),
            ConvNeXtV2Block(144, kernel_size=7, mlp_ratio=4),
            LayerNorm2d(144),
            nn.Conv2d(144, 256, kernel_size=2, stride=2),
            nn.Dropout2d(0.10),
        )
        # 16 -> 8
        self.stage3 = nn.Sequential(
            ConvNeXtV2Block(256, kernel_size=7, mlp_ratio=4),
            ConvNeXtV2Block(256, kernel_size=7, mlp_ratio=4),
            ConvNeXtV2Block(256, kernel_size=7, mlp_ratio=4),
            LayerNorm2d(256),
            nn.Conv2d(256, 384, kernel_size=2, stride=2),
            nn.Dropout2d(0.15),
        )
        # 8 -> 8
        self.stage4 = nn.Sequential(
            ConvNeXtV2Block(384, kernel_size=5, mlp_ratio=4),
            ConvNeXtV2Block(384, kernel_size=5, mlp_ratio=4),
            nn.Dropout2d(0.20),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Linear(768, 384),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


class SudokuConvViT64(nn.Module):
    """v7 Teacher 3: High-Res 64x64 Multi-Scale ConvStem (64 tokens) + 6-Layer 8-Head ViT (~6.6M params)."""

    def __init__(self, num_classes: int = NUM_CLASSES, dim: int = 288, depth: int = 6, num_heads: int = 8) -> None:
        super().__init__()
        # 64 -> 32 -> 16 -> 8 (64 spatial tokens)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            ResidualSEBlock(48, 80),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),
            ResidualSEBlock(80, 160),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.08),
            ResidualSEBlock(160, dim),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 65, dim) * 0.02)
        self.pos_drop = nn.Dropout(0.08)
        self.blocks = nn.Sequential(*[ViTBlock(dim=dim, num_heads=num_heads, mlp_ratio=3, drop=0.10) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, 288),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(288, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_stem(x)  # (B, dim, 8, 8)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 64, dim)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        seq = self.pos_drop(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        seq = self.norm(self.blocks(seq))
        return self.head(torch.cat([seq[:, 0], seq[:, 1:].mean(dim=1)], dim=1))


class SudokuDenseECA64(nn.Module):
    """v7 Teacher 4: High-Res 64x64 DenseNet + Efficient Channel Attention (~3.8M params)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        # 64 -> 32
        self.db1 = DenseECABlock(64, num_layers=5, growth=36)  # -> 244
        self.tr1 = self._trans(self.db1.out_ch, 128, 0.05)
        # 32 -> 16
        self.db2 = DenseECABlock(128, num_layers=6, growth=44)  # -> 392
        self.tr2 = self._trans(self.db2.out_ch, 192, 0.08)
        # 16 -> 8
        self.db3 = DenseECABlock(192, num_layers=7, growth=48)  # -> 528
        self.tr3 = self._trans(self.db3.out_ch, 256, 0.12)
        # 8 -> 8
        self.db4 = DenseECABlock(256, num_layers=6, growth=56)  # -> 592
        self.final_norm = nn.Sequential(
            nn.BatchNorm2d(self.db4.out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.18),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(self.db4.out_ch * 2, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(384, num_classes),
        )

    @staticmethod
    def _trans(in_ch: int, out_ch: int, drop: float) -> nn.Sequential:
        return nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.AvgPool2d(2),
            nn.Dropout2d(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tr1(self.db1(self.stem(x)))
        x = self.tr2(self.db2(x))
        x = self.tr3(self.db3(x))
        x = self.final_norm(self.db4(x))
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


class MBConvSEBlock(nn.Module):
    """Fast mobile inverted residual depthwise-separable block with SE (zero LayerNorm/ViT overhead)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, expand: int = 3) -> None:
        super().__init__()
        mid = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        layers: list[nn.Module] = []
        if expand != 1:
            layers += [
                nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
            ]
        layers += [
            nn.Conv2d(mid, mid, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            SEBlock(mid, reduction=4),
            nn.Conv2d(mid, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return (x + out) if self.use_res else out


class SudokuApexStudent64(nn.Module):
    """v7 High-Capacity Distilled Single-Backbone Student (~9.5M params -> ~9.6 MB INT8 ONNX).

    Prioritizes MAXIMUM accuracy on BOTH printed & handwritten digits (beating v6 3-arch ensemble)
    while staying pure Conv+CBAM (no slow CPU ViT/LayerNorm2d) for ~2.5-3.5x faster Offline & AR!
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        # Preserve FULL 64x64 early stroke resolution (stride=1 multi-scale stem!)
        self.stem3 = nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False)
        self.stem5 = nn.Conv2d(1, 24, kernel_size=5, padding=2, bias=False)
        self.stem7 = nn.Conv2d(1, 16, kernel_size=7, padding=3, bias=False)
        self.stem_norm = nn.Sequential(nn.BatchNorm2d(72), nn.SiLU(inplace=True))

        # 64 -> 32
        self.stage1 = nn.Sequential(
            ResidualCBAMBlock(72, 72),
            ResidualCBAMBlock(72, 72),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.04),
        )
        # 32 -> 16
        self.stage2 = nn.Sequential(
            ResidualCBAMBlock(72, 144),
            ResidualCBAMBlock(144, 144),
            ResidualCBAMBlock(144, 144),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.06),
        )
        # 16 -> 8
        self.stage3 = nn.Sequential(
            ResidualCBAMBlock(144, 288),
            ResidualCBAMBlock(288, 288),
            ResidualCBAMBlock(288, 288),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
        )
        # 8 -> 8
        self.stage4 = nn.Sequential(
            ResidualCBAMBlock(288, 384),
            ResidualCBAMBlock(384, 384),
            nn.Dropout2d(0.14),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(768, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_norm(torch.cat([self.stem3(x), self.stem5(x), self.stem7(x)], dim=1))
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


class SudokuDenseECAFast64(nn.Module):
    """v7 4th Family Fast DenseNet + Efficient Channel Attention (~2.15M params, 64x64 native)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        # 64 -> 32
        self.db1 = DenseECABlock(48, num_layers=4, growth=28)  # -> 160
        self.tr1 = SudokuDenseECA64._trans(self.db1.out_ch, 80, 0.05)
        # 32 -> 16
        self.db2 = DenseECABlock(80, num_layers=5, growth=32)  # -> 240
        self.tr2 = SudokuDenseECA64._trans(self.db2.out_ch, 120, 0.08)
        # 16 -> 8
        self.db3 = DenseECABlock(120, num_layers=6, growth=36)  # -> 336
        self.tr3 = SudokuDenseECA64._trans(self.db3.out_ch, 168, 0.12)
        # 8 -> 8
        self.db4 = DenseECABlock(168, num_layers=5, growth=40)  # -> 368
        self.final_norm = nn.Sequential(
            nn.BatchNorm2d(self.db4.out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.18),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(self.db4.out_ch * 2, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.22),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tr1(self.db1(self.stem(x)))
        x = self.tr2(self.db2(x))
        x = self.tr3(self.db3(x))
        x = self.final_norm(self.db4(x))
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


# Backward-compatible alias
SudokuMobileV7Student64 = SudokuApexStudent64


# =============================================================================
# Model v8 Ultra-Max Architectures (5th & 6th Families: CoordMSNet + ConvNeXtV2)
# =============================================================================

class MultiScaleDilatedCBAMBlock(nn.Module):
    """Dual-branch standard (dil=1) + dilated (dil=2) residual block with SE & Spatial CBAM.
    Bridges broken ugly handwriting strokes & motion-blurred Camera AR edges cleanly.
    """

    def __init__(self, in_ch: int, out_ch: int, dil2: int = 2) -> None:
        super().__init__()
        half = out_ch // 2
        other = out_ch - half
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.b1 = nn.Conv2d(out_ch, half, kernel_size=3, padding=1, bias=False)
        self.b2 = nn.Conv2d(out_ch, other, kernel_size=3, padding=dil2, dilation=dil2, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.sa = SpatialAttention(kernel_size=5)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(torch.cat([self.b1(h), self.b2(h)], dim=1))
        out = self.sa(self.se(out))
        return self.act(out + self.shortcut(x))


class SudokuCoordMSNet48(nn.Module):
    """v8 Family #5: Coordinate-Aware (CoordConv x,y) + Multi-Scale Dilated CBAM (~3.4M params, 48x48).

    Explicit (x, y) spatial channels allow exact loop localization (6 vs 9, 5 vs 6) and instant rejection
    of edge-hugging Camera AR grid-line artifacts vs centered handwritten '1's. 100% ONNX-safe!
    """

    def __init__(self, num_classes: int = NUM_CLASSES, img_size: int = 48) -> None:
        super().__init__()
        yy = torch.linspace(-1.0, 1.0, img_size).view(1, 1, img_size, 1).expand(1, 1, img_size, img_size)
        xx = torch.linspace(-1.0, 1.0, img_size).view(1, 1, 1, img_size).expand(1, 1, img_size, img_size)
        self.register_buffer("coord_grid", torch.cat([xx, yy], dim=1), persistent=False)

        self.stem_d1 = nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False)
        self.stem_d2 = nn.Conv2d(3, 16, kernel_size=3, padding=2, dilation=2, bias=False)
        self.stem_d3 = nn.Conv2d(3, 16, kernel_size=3, padding=3, dilation=3, bias=False)
        self.stem_norm = nn.Sequential(nn.BatchNorm2d(56), nn.SiLU(inplace=True))

        # 48 -> 24
        self.stage1 = nn.Sequential(
            MultiScaleDilatedCBAMBlock(56, 64, dil2=2),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),
        )
        # 24 -> 12
        self.stage2 = nn.Sequential(
            MultiScaleDilatedCBAMBlock(64, 112, dil2=2),
            MultiScaleDilatedCBAMBlock(112, 112, dil2=2),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.08),
        )
        # 12 -> 6
        self.stage3 = nn.Sequential(
            MultiScaleDilatedCBAMBlock(112, 192, dil2=2),
            MultiScaleDilatedCBAMBlock(192, 192, dil2=2),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.12),
        )
        # 6 -> 6
        self.stage4 = nn.Sequential(
            ResidualCBAMBlock(192, 256),
            ResidualCBAMBlock(256, 256),
            nn.Dropout2d(0.18),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.22),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coords = self.coord_grid.expand(x.shape[0], -1, -1, -1).to(dtype=x.dtype)
        xc = torch.cat([x, coords], dim=1)
        h = self.stem_norm(torch.cat([self.stem_d1(xc), self.stem_d2(xc), self.stem_d3(xc)], dim=1))
        h = self.stage4(self.stage3(self.stage2(self.stage1(h))))
        feat = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.head(feat)


class SudokuConvNeXtV2_48(nn.Module):
    """v8 Family #6: Large-Kernel (7x7) ConvNeXt-V2 with GRN & SE (~3.1M params, 48x48).

    Patch-strided ConvNeXt-V2 stem (48->24) + wide 7x7 depthwise receptive field + Global Response
    Normalization (GRN) delivers 4x faster training/ONNX speed while resisting motion blur,
    screen Moire glare, and wild ugly handwriting warps.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        # 48 -> 24 overlapping anti-aliased stem
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 80, kernel_size=3, stride=2, padding=1),
            LayerNorm2d(80),
        )
        # 24 -> 12 (7x7 covers ~30% of the glyph in a single receptive step!)
        self.stage1 = nn.Sequential(
            ConvNeXtV2Block(80, kernel_size=7, mlp_ratio=3),
            ConvNeXtV2Block(80, kernel_size=7, mlp_ratio=3),
            LayerNorm2d(80),
            nn.Conv2d(80, 160, kernel_size=2, stride=2),
            nn.Dropout2d(0.06),
        )
        # 12 -> 6 (7x7 covers ~58% of the glyph!)
        self.stage2 = nn.Sequential(
            ConvNeXtV2Block(160, kernel_size=7, mlp_ratio=3),
            ConvNeXtV2Block(160, kernel_size=7, mlp_ratio=3),
            ConvNeXtV2Block(160, kernel_size=5, mlp_ratio=3),
            LayerNorm2d(160),
            nn.Conv2d(160, 288, kernel_size=2, stride=2),
            nn.Dropout2d(0.12),
        )
        # 6 -> 6 global semantic refinement
        self.stage3 = nn.Sequential(
            ConvNeXtV2Block(288, kernel_size=5, mlp_ratio=3),
            ConvNeXtV2Block(288, kernel_size=3, mlp_ratio=3),
            nn.Dropout2d(0.18),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.LayerNorm(576),
            nn.Linear(576, 288),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(288, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        feat = torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1)
        return self.head(feat)


class ResidualSEBlock(nn.Module):
    """Residual 3x3 block with BatchNorm, SiLU activation, and Squeeze-and-Excitation."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + self.shortcut(x))


class SudokuResNetCNN(nn.Module):
    """High-accuracy ResNet-SE (~1.25M params) for universal 32x32 digit recognition (0..9 + noise)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        # Stage 1: 32x32 -> 16x16
        self.stage1 = nn.Sequential(
            ResidualSEBlock(48, 64),
            ResidualSEBlock(64, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
        )
        # Stage 2: 16x16 -> 8x8
        self.stage2 = nn.Sequential(
            ResidualSEBlock(64, 128),
            ResidualSEBlock(128, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )
        # Stage 3: 8x8 -> global dual pooling (Avg + Max -> 512)
        self.stage3 = nn.Sequential(
            ResidualSEBlock(128, 256),
            ResidualSEBlock(256, 256),
            nn.Dropout2d(0.20),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(512, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.SiLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        avg_f = self.avg_pool(x).flatten(1)
        max_f = self.max_pool(x).flatten(1)
        return self.head(torch.cat([avg_f, max_f], dim=1))


class SudokuDigitCNN(nn.Module):
    """Legacy 28x28 CNN retained for backward compatibility with older checkpoints."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(0.15),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _create_hog_descriptor(patch_size: int = PATCH_SIZE) -> cv2.HOGDescriptor:
    if patch_size == 32:
        return cv2.HOGDescriptor(
            _winSize=(32, 32),
            _blockSize=(16, 16),
            _blockStride=(8, 8),
            _cellSize=(8, 8),
            _nbins=9,
        )
    return cv2.HOGDescriptor(
        _winSize=(28, 28),
        _blockSize=(14, 14),
        _blockStride=(7, 7),
        _cellSize=(7, 7),
        _nbins=9,
    )


def extract_hog_and_pixel_features(patches: np.ndarray, patch_size: int = PATCH_SIZE) -> np.ndarray:
    """Convert (N, H, W) float32 patches in [0, 1] into L2-normalized HOG+pixel vectors.

    - For 32x32: 324 HOG dims + 256 (16x16 pixels) = 580 dims.
    - For 28x28: 324 HOG dims + 196 (14x14 pixels) = 520 dims.
    """
    if patches.ndim == 2:
        patches = patches[None, :, :]
    n = patches.shape[0]
    pix_side = 16 if patch_size == 32 else 14
    feat_dim = 324 + pix_side * pix_side
    if n == 0:
        return np.empty((0, feat_dim), dtype=np.float32)

    hog = _create_hog_descriptor(patch_size)
    feats = np.empty((n, feat_dim), dtype=np.float32)

    for i in range(n):
        p = np.clip(patches[i], 0.0, 1.0)
        if p.shape[0] != patch_size or p.shape[1] != patch_size:
            p = cv2.resize(p.astype(np.float32), (patch_size, patch_size), interpolation=cv2.INTER_AREA)
        p_u8 = (p * 255.0).astype(np.uint8)
        hog_vec = hog.compute(p_u8).flatten()  # 324
        pix_vec = cv2.resize(p.astype(np.float32), (pix_side, pix_side), interpolation=cv2.INTER_AREA).flatten()

        hog_norm = np.linalg.norm(hog_vec) + 1e-6
        pix_norm = np.linalg.norm(pix_vec) + 1e-6
        combined = np.concatenate([hog_vec / hog_norm, 0.75 * (pix_vec / pix_norm)], axis=0)
        combined /= np.linalg.norm(combined) + 1e-6
        feats[i] = combined

    return feats
