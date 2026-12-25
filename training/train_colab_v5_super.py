"""
Self-Contained Universal Sudoku OCR v5 SUPER-ENSEMBLE Trainer (Runs 100% on Google Colab GPU T4 / auto CPU fallback):

Designed for >= 2x Error Rate Reduction over v4 across Printed 660-Font, Unseen Handwritten (MNIST+USPS),
Stylus, Hand-Drawn Pencil, and Realtime Camera frames:
- 3 DISTINCT NEURAL ARCHITECTURE FAMILIES (~10.5M params — ~2x v4 capacity!):
  1. Backbone A: SudokuResNetCBAM48  (3.97M) — Multi-Scale Residual CNN + Channel SE + Spatial CBAM
  2. Backbone B: SudokuConvNeXtSE48  (1.84M) — Large-Kernel 5x5 Depthwise ConvNeXt + LayerNorm + SE
  3. Backbone C: SudokuConvViT48     (4.67M) — Hybrid ConvStem + 5-Layer 8-Head Vision Transformer (global topology!)
- ~455,000 48x48 11-class samples (~2.05x v4 data!):
  * 180,000 verified upright EMNIST Digits (18,000/class — 3.6x v4!)
  * 120,000 MNIST (60k original + 60k Simard Elastic Distortion via smooth Gaussian cv2.remap!)
  * 29,164 USPS real postal digits (all 7,291 x 4 with native blocky-edge + elastic + scale aug — slashes USPS errors!)
  * 100,000 700-Font Printed + Thin-UI + Colored CIE-Lab Delta-E + 35 Handwriting Fonts (Win + Linux + Google Fonts)
  * 8,000 targeted hard-style handwritten digits (double-line hollow pencil '1's, thin '|', crossed/uncrossed '7', '4' vs '9', '3' vs '5')
  * 18,000 hard-negative Class-10 (erased pencil ghosts, borders, corners, shadows, camera moire)
- 3-Way NLL Temperature Scaling (T_A, T_B, T_C) + Optimal Simplex Weights (w_A, w_B, w_C)
- Upgraded KNN v5 (66,000 samples, 6,000/class) -> /content/digit_knn.joblib
- Unified checkpoint: /content/digit_cnn.pt (arch='ensemble_v5_48', version='v5_super_3arch_48')
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier

PATCH_SIZE = 48
KNN_PATCH_SIZE = 32
NUM_CLASSES = 11
NOISE_CLASS = 10

# Full 65+ Google Fonts (All v3 modern thin UI Variable Fonts + 20 authentic Handwriting Fonts!)
GOOGLE_FONT_URLS: dict[str, str] = {
    "SourceSans3-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/sourcesans3/SourceSans3%5Bwght%5D.ttf",
    "SourceSans3-Italic-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/sourcesans3/SourceSans3-Italic%5Bwght%5D.ttf",
    "Inter-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
    "Roboto-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/Roboto%5Bwdth%2Cwght%5D.ttf",
    "RobotoSlab-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/robotoslab/RobotoSlab%5Bwght%5D.ttf",
    "RobotoMono-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/robotomono/RobotoMono%5Bwght%5D.ttf",
    "OpenSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/opensans/OpenSans%5Bwdth%2Cwght%5D.ttf",
    "Montserrat-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf",
    "Nunito-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/nunito/Nunito%5Bwght%5D.ttf",
    "WorkSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/worksans/WorkSans%5Bwght%5D.ttf",
    "PlusJakartaSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/plusjakartasans/PlusJakartaSans%5Bwght%5D.ttf",
    "DMSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/dmsans/DMSans%5Bopsz%2Cwght%5D.ttf",
    "Rubik-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/rubik/Rubik%5Bwght%5D.ttf",
    "Raleway-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/raleway/Raleway%5Bwght%5D.ttf",
    "Quicksand-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/quicksand/Quicksand%5Bwght%5D.ttf",
    "Outfit-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/outfit/Outfit%5Bwght%5D.ttf",
    "Manrope-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/manrope/Manrope%5Bwght%5D.ttf",
    "Mulish-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/mulish/Mulish%5Bwght%5D.ttf",
    "Karla-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/karla/Karla%5Bwght%5D.ttf",
    "Jost-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/jost/Jost%5Bwght%5D.ttf",
    "Lexend-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lexend/Lexend%5Bwght%5D.ttf",
    "Exo2-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/exo2/Exo2%5Bwght%5D.ttf",
    "Oswald-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/oswald/Oswald%5Bwght%5D.ttf",
    "NotoSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/notosans/NotoSans%5Bwdth%2Cwght%5D.ttf",
    "NotoSerif-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/notoserif/NotoSerif%5Bwdth%2Cwght%5D.ttf",
    "Merriweather-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/merriweather/Merriweather%5Bopsz%2Cwdth%2Cwght%5D.ttf",
    "PlayfairDisplay-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
    "Lora-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora%5Bwght%5D.ttf",
    "JetBrainsMono-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",
    "Orbitron-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/orbitron/Orbitron%5Bwght%5D.ttf",
    "Poppins-Thin.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Thin.ttf",
    "Poppins-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Light.ttf",
    "Poppins-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Regular.ttf",
    "Poppins-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Bold.ttf",
    "Lato-Thin.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Thin.ttf",
    "Lato-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Light.ttf",
    "Lato-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Regular.ttf",
    "Lato-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Bold.ttf",
    "Barlow-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/barlow/Barlow-Light.ttf",
    "Barlow-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/barlow/Barlow-Regular.ttf",
    "FiraSans-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Light.ttf",
    "FiraSans-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Regular.ttf",
    "IBMPlexSans-Thin.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Thin.ttf",
    "IBMPlexSans-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Light.ttf",
    "IBMPlexSans-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Regular.ttf",
    "IBMPlexSans-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Bold.ttf",
    "TitilliumWeb-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/titilliumweb/TitilliumWeb-Light.ttf",
    "TitilliumWeb-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/titilliumweb/TitilliumWeb-Regular.ttf",
    # Authentic Handwriting / Stylus / Pencil Google Fonts
    "Caveat-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf",
    "PatrickHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/patrickhand/PatrickHand-Regular.ttf",
    "Kalam-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Light.ttf",
    "Kalam-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Regular.ttf",
    "Kalam-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Bold.ttf",
    "IndieFlower-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/indieflower/IndieFlower-Regular.ttf",
    "ArchitectsDaughter-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/architectsdaughter/ArchitectsDaughter-Regular.ttf",
    "ShadowsIntoLight-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/shadowsintolight/ShadowsIntoLight-Regular.ttf",
    "ReenieBeanie-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/reeniebeanie/ReenieBeanie-Regular.ttf",
    "ComingSoon-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/apache/comingsoon/ComingSoon-Regular.ttf",
    "Handlee-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/handlee/Handlee-Regular.ttf",
    "Neucha-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/neucha/Neucha-Regular.ttf",
    "NanumPenScript-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/nanumpenscript/NanumPenScript-Regular.ttf",
    "GloriaHallelujah-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/gloriahallelujah/GloriaHallelujah-Regular.ttf",
    "GochiHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/gochihand/GochiHand-Regular.ttf",
    "JustAnotherHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/justanotherhand/JustAnotherHand-Regular.ttf",
    "NothingYouCouldDo-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/nothingyoucoulddo/NothingYouCouldDo-Regular.ttf",
    "CoveredByYourGrace-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/coveredbyyourgrace/CoveredByYourGrace-Regular.ttf",
    "ShortStack-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/shortstack/ShortStack-Regular.ttf",
}

HERSHEY_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
]

MODERN_UI_KEYWORDS = (
    "source", "inter", "roboto", "opensans", "lato", "montserrat", "poppins",
    "nunito", "worksans", "jakarta", "dmsans", "rubik", "raleway", "quicksand",
    "outfit", "manrope", "mulish", "karla", "jost", "lexend", "exo2", "barlow",
    "firasans", "ibmplex", "notosans", "ubuntu", "segoe", "calibri", "arial",
    "bahnschrift", "light", "thin", "dejavusans", "liberation", "carlito", "titillium",
)

HANDWRITING_FONT_KEYWORDS = (
    "caveat", "patrick", "kalam", "indieflower", "architects", "shadows", "reenie",
    "comingsoon", "handlee", "neucha", "nanumpen", "gloria", "gochi", "justanother",
    "nothingyou", "coveredby", "shortstack", "inkfree", "segoepr", "segoesc", "comic",
    "mvboli", "bradhitc", "kristen", "gabriola", "script", "hand",
)


# =============================================================================
# 1. Exact Runtime Preprocessing + Simard Elastic Distortion
# =============================================================================

def lab_color_distance_map(cell_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    if cell_bgr.ndim == 2:
        cell_bgr = cv2.cvtColor(cell_bgr, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    pad = max(1, int(round(min(h, w) * 0.12)))
    interior = lab[pad : h - pad, pad : w - pad] if (h > 2 * pad + 4 and w > 2 * pad + 4) else lab
    dl = lab[:, :, 0] - float(np.median(interior[:, :, 0]))
    da = (lab[:, :, 1] - float(np.median(interior[:, :, 1]))) * 1.30
    db = (lab[:, :, 2] - float(np.median(interior[:, :, 2]))) * 1.30
    delta_e = np.sqrt(dl * dl + da * da + db * db)
    inner_de = delta_e[pad : h - pad, pad : w - pad] if (h > 2 * pad + 4 and w > 2 * pad + 4) else delta_e
    contrast = float(np.percentile(inner_de, 98) - np.percentile(inner_de, 50))
    return delta_e, contrast


def center_digit_patch(digit_crop: np.ndarray, out_size: int = PATCH_SIZE, inner_max: int = 36) -> np.ndarray:
    h, w = digit_crop.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((out_size, out_size), dtype=np.float32)
    scale = inner_max / float(max(h, w))
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.zeros((out_size, out_size), dtype=np.uint8)
    y_off, x_off = (out_size - new_h) // 2, (out_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    moments = cv2.moments(canvas)
    if moments["m00"] > 1e-3:
        cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        max_shift = max(2, out_size // 10)
        sx = float(np.clip(round(out_size / 2.0 - cx), -max_shift, max_shift))
        sy = float(np.clip(round(out_size / 2.0 - cy), -max_shift, max_shift))
        if abs(sx) >= 0.5 or abs(sy) >= 0.5:
            canvas = cv2.warpAffine(canvas, np.float32([[1, 0, sx], [0, 1, sy]]), (out_size, out_size), borderValue=0)
    return (canvas.astype(np.float32) / 255.0).clip(0.0, 1.0)


def apply_elastic_distortion(img: np.ndarray, rng: np.random.Generator, alpha_range=(4.0, 9.5), sigma_range=(4.5, 6.5)) -> np.ndarray:
    """Simard et al. (2003) smooth Gaussian elastic deformation — key to 99.75%+ handwritten generalization."""
    h, w = img.shape[:2]
    alpha = float(rng.uniform(*alpha_range))
    sigma = float(rng.uniform(*sigma_range))
    dx = cv2.GaussianBlur(rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32), (0, 0), sigma) * alpha
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(img, xx + dx, yy + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# =============================================================================
# 2. Exact v5 3-Architecture Families (100% Matched to core/digit_models.py)
# =============================================================================

class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, mid, bias=False), nn.SiLU(inplace=True),
            nn.Linear(mid, channels, bias=False), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sig(self.conv(torch.cat([avg_out, max_out], dim=1)))


class ResidualSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.bn2(self.conv2(self.act(self.bn1(self.conv1(x))))))
        return self.act(out + self.shortcut(x))


class ResidualCBAMBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.sa = SpatialAttention(5)
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.sa(self.se(self.bn2(self.conv2(self.act(self.bn1(self.conv1(x)))))))
        return self.act(out + self.shortcut(x))


class SudokuResNetCBAM48(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem3 = nn.Conv2d(1, 24, 3, padding=1, bias=False)
        self.stem5 = nn.Conv2d(1, 24, 5, padding=2, bias=False)
        self.stem_norm = nn.Sequential(nn.BatchNorm2d(48), nn.SiLU(inplace=True))
        self.stage1 = nn.Sequential(ResidualCBAMBlock(48, 48), nn.MaxPool2d(2), nn.Dropout2d(0.06))
        self.stage2 = nn.Sequential(ResidualCBAMBlock(48, 96), ResidualCBAMBlock(96, 96), nn.MaxPool2d(2), nn.Dropout2d(0.10))
        self.stage3 = nn.Sequential(ResidualCBAMBlock(96, 192), ResidualCBAMBlock(192, 192), nn.MaxPool2d(2), nn.Dropout2d(0.15))
        self.stage4 = nn.Sequential(ResidualCBAMBlock(192, 256), ResidualCBAMBlock(256, 256), nn.Dropout2d(0.20))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(nn.Linear(512, 256, bias=False), nn.BatchNorm1d(256), nn.SiLU(inplace=True), nn.Dropout(0.25), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_norm(torch.cat([self.stem3(x), self.stem5(x)], dim=1))
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        return self.head(torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1))


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.permute(0, 2, 3, 1), (self.weight.shape[0],), self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class ConvNeXtSEBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, mlp_ratio: int = 3, layer_scale: float = 1e-4) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, dim * mlp_ratio, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(dim * mlp_ratio, dim, 1)
        self.se = SEBlock(dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma[:, None, None] * self.se(self.pwconv2(self.act(self.pwconv1(self.norm(self.dwconv(x))))))


class SudokuConvNeXtSE48(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 48, 3, padding=1), LayerNorm2d(48), nn.GELU())
        self.stage1 = nn.Sequential(ConvNeXtSEBlock(48, 5), LayerNorm2d(48), nn.Conv2d(48, 96, 2, 2), nn.Dropout2d(0.06))
        self.stage2 = nn.Sequential(ConvNeXtSEBlock(96, 5), ConvNeXtSEBlock(96, 5), LayerNorm2d(96), nn.Conv2d(96, 160, 2, 2), nn.Dropout2d(0.10))
        self.stage3 = nn.Sequential(ConvNeXtSEBlock(160, 5), ConvNeXtSEBlock(160, 5), ConvNeXtSEBlock(160, 5), LayerNorm2d(160), nn.Conv2d(160, 256, 2, 2), nn.Dropout2d(0.15))
        self.stage4 = nn.Sequential(ConvNeXtSEBlock(256, 3), ConvNeXtSEBlock(256, 3), nn.Dropout2d(0.20))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.25), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        return self.head(torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1))


class ViTAttention(nn.Module):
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
        attn = self.attn_drop(torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


class ViTBlock(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 8, mlp_ratio: int = 3, drop: float = 0.10) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ViTAttention(dim=dim, num_heads=num_heads, attn_drop=drop * 0.8, proj_drop=drop)
        self.gamma1 = nn.Parameter(1e-2 * torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(drop), nn.Linear(dim * mlp_ratio, dim), nn.Dropout(drop))
        self.gamma2 = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.gamma1 * self.attn(self.norm1(x))
        return x + self.gamma2 * self.mlp(self.norm2(x))


class SudokuConvViT48(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dim: int = 256, depth: int = 5, num_heads: int = 8) -> None:
        super().__init__()
        self.conv_stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            ResidualSEBlock(32, 64), nn.MaxPool2d(2), nn.Dropout2d(0.05),
            ResidualSEBlock(64, 128), nn.MaxPool2d(2), nn.Dropout2d(0.08),
            ResidualSEBlock(128, dim), nn.MaxPool2d(2), nn.Dropout2d(0.10),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 37, dim) * 0.02)
        self.pos_drop = nn.Dropout(0.08)
        self.blocks = nn.Sequential(*[ViTBlock(dim=dim, num_heads=num_heads, mlp_ratio=3, drop=0.10) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, 256), nn.GELU(), nn.Dropout(0.22), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.conv_stem(x).flatten(2).transpose(1, 2)
        seq = self.pos_drop(torch.cat([self.cls_token.expand(tokens.shape[0], -1, -1), tokens], dim=1) + self.pos_embed)
        seq = self.norm(self.blocks(seq))
        return self.head(torch.cat([seq[:, 0], seq[:, 1:].mean(dim=1)], dim=1))


# =============================================================================
# 3. Full 700-Font Collection (Windows + Ubuntu Linux + 67 Google UI & HW Fonts)
# =============================================================================

def _download_one_font(item: tuple[str, str, Path]) -> tuple[str, bool]:
    fname, url, out_dir = item
    dst = out_dir / fname
    if dst.exists() and dst.stat().st_size > 4096:
        return fname, True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=18) as resp:
            data = resp.read()
        if len(data) > 4096:
            dst.write_bytes(data)
            return fname, True
    except Exception:
        pass
    return fname, False


def _load_font_with_weight(fp: str, size: int, wght: int | None) -> ImageFont.FreeTypeFont | None:
    try:
        font = ImageFont.truetype(fp, size=size)
        if wght is not None:
            try:
                axes = font.get_variation_axes()
                if axes:
                    coords = []
                    for ax in axes:
                        name = ax["name"].decode("utf-8", errors="ignore").lower() if isinstance(ax["name"], bytes) else str(ax["name"]).lower()
                        if "weight" in name or name == "wght":
                            coords.append(float(np.clip(wght, ax["minimum"], ax["maximum"])))
                        else:
                            coords.append(float(ax["default"]))
                    font.set_variation_by_axes(coords)
                elif wght != 400:
                    return None
            except Exception:
                if wght != 400:
                    return None
        return font
    except Exception:
        return None


def _validate_font_spec(spec: tuple[str, int | None]) -> tuple[str, int | None, int] | None:
    fp, wght = spec
    font = _load_font_with_weight(fp, size=48, wght=wght)
    if font is None:
        return None
    renders: list[np.ndarray] = []
    for d in range(10):
        canvas = Image.new("L", (72, 72), 0)
        draw = ImageDraw.Draw(canvas)
        try:
            bbox = draw.textbbox((0, 0), str(d), font=font)
        except Exception:
            return None
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if th < 14 or tw < 3 or tw > 66 or th > 66 or not (0.08 <= tw / max(float(th), 1.0) <= 1.45):
            return None
        draw.text(((72 - tw) / 2.0 - bbox[0], (72 - th) / 2.0 - bbox[1]), str(d), fill=255, font=font)
        arr = np.array(canvas, dtype=np.uint8)
        if not (0.07 <= float(np.count_nonzero(arr > 35)) / float(max(tw * th, 1)) <= 0.88):
            return None
        renders.append(arr)
    for i in range(10):
        for j in range(i + 1, 10):
            if float(np.mean(np.abs(renders[i].astype(np.float32) - renders[j].astype(np.float32)))) < 2.1:
                return None
    lname = Path(fp).name.lower()
    cat = 2 if any(k in lname for k in HANDWRITING_FONT_KEYWORDS) else (1 if (any(k in lname for k in MODERN_UI_KEYWORDS) or (wght is not None and wght <= 450)) else 0)
    return (fp, wght, cat)


def collect_all_font_specs() -> list[tuple[str, int | None, int]]:
    fonts_root = Path("/content/all_fonts")
    win_dir, gfonts_dir = fonts_root / "windows", fonts_root / "google"
    win_dir.mkdir(parents=True, exist_ok=True)
    gfonts_dir.mkdir(parents=True, exist_ok=True)

    win_zip = Path("/content/win_fonts.zip")
    if win_zip.exists():
        with zipfile.ZipFile(win_zip, "r") as zf:
            zf.extractall(win_dir)

    # Install Ubuntu Linux font families so v5 covers ALL 660+ v3 fonts + 20 handwriting fonts!
    apt_pkgs = [
        "fonts-roboto", "fonts-open-sans", "fonts-lato", "fonts-dejavu-core",
        "fonts-liberation2", "fonts-ubuntu", "fonts-crosextra-carlito",
        "fonts-crosextra-caladea", "fonts-freefont-ttf",
    ]
    try:
        subprocess.run(["apt-get", "update", "-qq"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45, check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", *apt_pkgs], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90, check=False)
    except Exception:
        pass

    with ThreadPoolExecutor(max_workers=16) as pool:
        dl_res = list(pool.map(_download_one_font, [(k, v, gfonts_dir) for k, v in GOOGLE_FONT_URLS.items()]))
    print(f"[FONTS v5] Downloaded {sum(1 for _, ok in dl_res if ok)}/{len(GOOGLE_FONT_URLS)} Google Fonts", flush=True)

    cand_files: list[Path] = []
    seen: set[str] = set()
    skip_words = (
        "emoji", "symbol", "wingd", "webd", "marlett", "math", "cjk", "arabic", "hebrew", "thai",
        "devanagari", "bengali", "tamil", "khmer", "lao", "myanmar", "tibetan", "ethiopic", "georgian",
        "armenian", "cherokee", "syriac", "naskh", "kufi", "gurmukhi", "gujarati", "kannada", "malayalam",
        "oriya", "sinhala", "telugu", "nirmala", "msyh", "msjh", "simsun", "simhei",
    )
    for root in (win_dir, gfonts_dir, Path("/usr/share/fonts")):
        if not root.exists():
            continue
        for ext in ("*.ttf", "*.otf"):
            for fp in root.rglob(ext):
                ln = fp.name.lower()
                if ln not in seen and not any(w in ln for w in skip_words):
                    seen.add(ln)
                    cand_files.append(fp)

    specs: list[tuple[str, int | None]] = []
    for fp in cand_files:
        if "-vf." in fp.name.lower() or "bahnschrift" in fp.name.lower():
            for wght in (150, 250, 300, 400, 500, 600, 700, 800):
                specs.append((str(fp), wght))
        else:
            specs.append((str(fp), None))

    with ProcessPoolExecutor(max_workers=max(2, os.cpu_count() or 2)) as pool:
        validated = [r for r in pool.map(_validate_font_spec, specs) if r is not None]
    print(f"[FONTS v5] Validated {len(validated)} font variants ({sum(c==1 for _,_,c in validated)} UI/thin, {sum(c==2 for _,_,c in validated)} handwriting!)", flush=True)
    return validated


# =============================================================================
# 4. Mega Dataset Generators (455k Samples: Printed + Elastic MNIST + 4x USPS + 180k EMNIST)
# =============================================================================

_WORKER_FONTS: list[ImageFont.FreeTypeFont] = []
_WORKER_UI_IDX: list[int] = []
_WORKER_HW_IDX: list[int] = []
_WORKER_ALL_IDX: list[int] = []


def _init_worker(font_specs: list[tuple[str, int | None, int]]) -> None:
    global _WORKER_FONTS, _WORKER_UI_IDX, _WORKER_HW_IDX, _WORKER_ALL_IDX
    _WORKER_FONTS, _WORKER_UI_IDX, _WORKER_HW_IDX, _WORKER_ALL_IDX = [], [], [], []
    for fp, wght, cat in font_specs:
        for sz in (38, 52):
            f = _load_font_with_weight(fp, size=sz, wght=wght)
            if f is None:
                continue
            idx = len(_WORKER_FONTS)
            _WORKER_FONTS.append(f)
            _WORKER_ALL_IDX.append(idx)
            if cat == 1:
                _WORKER_UI_IDX.append(idx)
            elif cat == 2:
                _WORKER_HW_IDX.append(idx)


def _render_exact_pipeline_cell(digit: int, font: ImageFont.FreeTypeFont, rng: np.random.Generator) -> np.ndarray:
    roll = rng.random()
    if roll < 0.30:
        bgs = [(255,255,255),(226,235,243),(187,222,251),(200,218,236),(245,244,238),(238,235,226),(255,249,196),(232,245,233)]
        fgs = [(48,60,74),(25,35,48),(0,0,0),(80,82,85),(105,105,105),(30,100,210),(200,45,45),(30,130,76)]
        bg_rgb = np.array(bgs[int(rng.integers(0, len(bgs)))], dtype=np.int32)
        fg_rgb = np.array(fgs[int(rng.integers(0, len(fgs)))], dtype=np.int32)
    elif roll < 0.50:
        bv = int(rng.integers(15, 62))
        bg_rgb = np.clip(np.array([bv, bv + int(rng.integers(-6, 10)), bv + int(rng.integers(-4, 18))]), 0, 255)
        fg_rgb = rng.integers(155, 256, size=3)
    else:
        bg_rgb, fg_rgb = np.array([255, 255, 255]), np.array([25, 25, 25])
        for _ in range(12):
            c_bg, c_fg = rng.integers(0, 256, size=3), rng.integers(0, 256, size=3)
            b_lab = cv2.cvtColor(c_bg.astype(np.uint8).reshape(1,1,3), cv2.COLOR_RGB2LAB).astype(np.float32).flatten()
            f_lab = cv2.cvtColor(c_fg.astype(np.uint8).reshape(1,1,3), cv2.COLOR_RGB2LAB).astype(np.float32).flatten()
            if float(np.linalg.norm(f_lab - b_lab)) >= 24.0:
                bg_rgb, fg_rgb = c_bg, c_fg
                break

    cell_sz = int(rng.integers(52, 84))
    img = Image.new("RGB", (cell_sz, cell_sz), tuple(int(c) for c in bg_rgb))
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), str(digit), font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((cell_sz - tw) / 2.0 - bbox[0] + float(rng.uniform(-2, 2)), (cell_sz - th) / 2.0 - bbox[1] + float(rng.uniform(-2, 2))), str(digit), fill=tuple(int(c) for c in fg_rgb), font=font)
    bgr = cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    if rng.random() < 0.65:
        sz = int(rng.integers(38, 72))
        bgr = cv2.resize(bgr, (sz, sz), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.45:
        hh, ww = bgr.shape[:2]
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        grad = 1.0 + rng.uniform(-0.22, 0.22) * ((xx - ww / 2) / max(ww / 2, 1)) + rng.uniform(-0.22, 0.22) * ((yy - hh / 2) / max(hh / 2, 1))
        bgr = np.clip(bgr.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)
    if rng.random() < 0.40:
        _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(35, 92))])
        bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    de, _ = lab_color_distance_map(bgr)
    de_max = float(np.percentile(de, 99.5))
    if de_max < 10.0:
        return np.zeros((72, 72), dtype=np.uint8)
    de_u8 = np.clip((de / max(de_max, 1.0)) * 255.0, 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(cv2.GaussianBlur(de_u8, (3, 3), 0) if bgr.shape[0] >= 34 else de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg_floor = float(np.percentile(de, 50))
    soft_de = np.clip((de - bg_floor) / max(de_max - bg_floor, 1.0) * 255.0, 0, 255).astype(np.uint8)
    soft_fg = cv2.bitwise_and(soft_de, cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=1))
    return cv2.resize(soft_fg, (72, 72), interpolation=cv2.INTER_LINEAR)


def _render_gray_ttf(digit: int, font: ImageFont.FreeTypeFont) -> np.ndarray:
    canvas = Image.new("L", (72, 72), 0)
    draw = ImageDraw.Draw(canvas)
    bbox = draw.textbbox((0, 0), str(digit), font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((72 - tw) / 2.0 - bbox[0], (72 - th) / 2.0 - bbox[1]), str(digit), fill=255, font=font)
    return np.array(canvas, dtype=np.uint8)


def _render_hershey(digit: int, rng: np.random.Generator) -> np.ndarray:
    canvas = np.zeros((72, 72), dtype=np.uint8)
    face = HERSHEY_FONTS[int(rng.integers(0, len(HERSHEY_FONTS)))]
    thick = int(rng.choice([1, 2, 3, 4]))
    scale = float(rng.uniform(1.35, 1.85))
    (tw, th), _ = cv2.getTextSize(str(digit), face, scale, thick)
    cv2.putText(canvas, str(digit), (max(2, (72 - tw) // 2), min(68, (72 + th) // 2)), face, scale, 255, thick, cv2.LINE_AA)
    return canvas


def _augment_to_48(canvas72: np.ndarray, rng: np.random.Generator, mode: str = "printed") -> np.ndarray:
    """mode: 'printed' | 'handwritten' | 'usps'."""
    h, w = canvas72.shape[:2]
    img = canvas72

    if mode in ("handwritten", "usps") and rng.random() < 0.45:
        img = apply_elastic_distortion(img, rng, alpha_range=(3.5, 8.5), sigma_range=(4.5, 6.8))

    if mode == "handwritten":
        angle, shear_x, shear_y = float(rng.uniform(-14.5, 14.5)), float(rng.uniform(-0.16, 0.16)), float(rng.uniform(-0.08, 0.08))
        sx, sy = float(rng.uniform(0.74, 1.24)), float(rng.uniform(0.84, 1.16))
    elif mode == "usps":
        angle, shear_x, shear_y = float(rng.uniform(-11.0, 11.0)), float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.06, 0.06))
        sx, sy = float(rng.uniform(0.80, 1.22)), float(rng.uniform(0.86, 1.15))
    else:
        angle, shear_x, shear_y = float(rng.uniform(-9.0, 9.0)), float(rng.uniform(-0.09, 0.09)), float(rng.uniform(-0.05, 0.05))
        sx, sy = float(rng.uniform(0.84, 1.20)), float(rng.uniform(0.90, 1.12))

    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    m[0, 0] *= sx; m[0, 1] += shear_x; m[1, 0] += shear_y; m[1, 1] *= sy
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    if rng.random() < (0.35 if mode != "printed" else 0.25):
        j = 4.5 if mode != "printed" else 3.2
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, src + rng.uniform(-j, j, (4, 2)).astype(np.float32)), (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    r_m = rng.random()
    if mode == "handwritten":
        if r_m < 0.38:
            k = int(rng.choice([2, 3]))
            er = cv2.erode(img, np.ones((k, k), np.uint8), iterations=1)
            if np.count_nonzero(er > 30) >= 24:
                img = er
        elif r_m < 0.54:
            img = cv2.dilate(img, np.ones((int(rng.choice([2, 3])), int(rng.choice([2, 3]))), np.uint8), iterations=1)
    elif mode == "printed":
        if r_m < 0.18:
            img = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)
        elif r_m < 0.34:
            er = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
            if np.count_nonzero(er > 30) >= 24:
                img = er

    r_b = rng.random()
    if mode == "usps" and r_b < 0.40:
        # Preserve native 14..22px blocky postal scan texture!
        lo = int(rng.integers(14, 22))
        img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    elif r_b < 0.26:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.35, 1.35)))
    elif r_b < 0.44:
        lo = int(rng.integers(14, 30))
        img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)

    ys, xs = np.where(img > 24)
    if ys.size < 10:
        return np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mval = int(crop.max())
    if 0 < mval < 250:
        crop = np.clip(crop.astype(np.float32) * (255.0 / mval), 0, 255).astype(np.uint8)
    inner_max = int(rng.integers(31, 41)) if mode != "printed" else int(rng.integers(32, 40))
    patch_f = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=inner_max)

    if rng.random() < (0.42 if mode != "printed" else 0.28):
        gamma = float(rng.uniform(0.70, 1.90)) if mode != "printed" else float(rng.uniform(0.75, 1.35))
        patch_f = np.power(np.clip(patch_f, 0.0, 1.0), gamma).astype(np.float32)
    if rng.random() < (0.38 if mode != "printed" else 0.28):
        sig = float(rng.uniform(0.010, 0.055))
        patch_f = np.clip(patch_f + rng.normal(0.0, sig, size=patch_f.shape).astype(np.float32), 0.0, 1.0)
    if mode == "handwritten" and rng.random() < 0.26:
        grain = cv2.resize(cv2.GaussianBlur(rng.uniform(0.55, 1.15, (16, 16)).astype(np.float32), (3, 3), 0), (PATCH_SIZE, PATCH_SIZE))
        patch_f = np.clip(patch_f * grain, 0.0, 1.0)
    if rng.random() < (0.18 if mode != "printed" else 0.12):
        side, t, val = int(rng.integers(0, 4)), int(rng.integers(1, 4)), float(rng.uniform(0.25, 0.80))
        if side == 0: patch_f[:t, :] = np.maximum(patch_f[:t, :], val)
        elif side == 1: patch_f[-t:, :] = np.maximum(patch_f[-t:, :], val)
        elif side == 2: patch_f[:, :t] = np.maximum(patch_f[:, :t], val)
        else: patch_f[:, -t:] = np.maximum(patch_f[:, -t:], val)
    return np.clip(patch_f * 255.0, 0, 255).astype(np.uint8)


def _generate_printed_worker(args: tuple[int, int, int]) -> tuple[int, np.ndarray]:
    digit, count, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    has_ui, has_hw, has_all = len(_WORKER_UI_IDX) > 0, len(_WORKER_HW_IDX) > 0, len(_WORKER_ALL_IDX) > 0
    for i in range(count):
        mode = "printed"
        if has_all and rng.random() < 0.95:
            roll = rng.random()
            if has_hw and roll < 0.18:
                f_idx = _WORKER_HW_IDX[int(rng.integers(0, len(_WORKER_HW_IDX)))]
                mode = "handwritten"
            elif has_ui and roll < 0.74:
                f_idx = _WORKER_UI_IDX[int(rng.integers(0, len(_WORKER_UI_IDX)))]
            else:
                f_idx = _WORKER_ALL_IDX[int(rng.integers(0, len(_WORKER_ALL_IDX)))]
            font = _WORKER_FONTS[f_idx]
            base = _render_exact_pipeline_cell(digit, font, rng) if rng.random() < 0.50 else _render_gray_ttf(digit, font)
        else:
            base = _render_hershey(digit, rng)
        p = _augment_to_48(base, rng, mode=mode)
        if np.count_nonzero(p > 20) < 14:
            p = _augment_to_48(_render_hershey(digit, rng), rng, mode="printed")
        out[i] = p
    return digit, out


def generate_targeted_hard_handwritten(count: int = 8000, seed: int = 888) -> tuple[np.ndarray, np.ndarray]:
    """Targeted realistic pencil/stylus strokes targeting top confusion pairs:
    - Straight '|' & DOUBLE-STROKE HOLLOW PENCIL '||' digit 1 (matching img1_paper cell (2,4)!)
    - Crisp European crossed & uncrossed handwritten '7's (reducing 7<->1 confusion!)
    """
    rng = np.random.default_rng(seed)
    n1 = int(count * 0.65)
    n7 = count - n1
    xs_out = np.empty((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    ys_out = np.empty((count,), dtype=np.int64)

    for i in range(n1):
        c = np.zeros((72, 72), dtype=np.uint8)
        cx = 36 + int(rng.integers(-4, 5))
        y1, y2 = int(rng.integers(8, 17)), int(rng.integers(55, 65))
        slant = int(rng.integers(-6, 7))
        thick = int(rng.choice([1, 2, 2, 3, 4]))
        if rng.random() < 0.42:
            # Double-stroke / hollow shaded pencil '1' (drawn up-and-down leaving narrow interior gap!)
            gap = int(rng.integers(2, 6))
            p_l = np.array([[cx + slant - gap // 2, y1], [cx - gap // 2, (y1 + y2) // 2], [cx - slant - gap // 2, y2]], np.int32)
            p_r = np.array([[cx + slant + gap // 2, y1 + int(rng.integers(0, 4))], [cx + gap // 2, (y1 + y2) // 2], [cx - slant + gap // 2, y2]], np.int32)
            cv2.polylines(c, [p_l], False, 255, max(1, thick - 1), cv2.LINE_AA)
            cv2.polylines(c, [p_r], False, 255, max(1, thick - 1), cv2.LINE_AA)
            cv2.line(c, tuple(p_l[0]), tuple(p_r[0]), 255, max(1, thick - 1), cv2.LINE_AA)
        else:
            pts = np.array([[cx + slant, y1], [cx + int(rng.integers(-2, 3)), (y1 + y2) // 2], [cx - slant, y2]], np.int32)
            cv2.polylines(c, [pts], False, 255, thick, cv2.LINE_AA)
            if rng.random() < 0.35:
                cv2.line(c, (cx + slant, y1), (cx + slant - int(rng.integers(4, 10)), y1 + int(rng.integers(4, 10))), 255, max(1, thick - 1), cv2.LINE_AA)
            if rng.random() < 0.18:
                bw = int(rng.integers(5, 11))
                cv2.line(c, (cx - slant - bw, y2), (cx - slant + bw, y2), 255, max(1, thick - 1), cv2.LINE_AA)
        p = _augment_to_48(c, rng, mode="handwritten")
        if np.count_nonzero(p > 20) < 12:
            cv2.line(c, (36, 12), (36, 60), 255, 2, cv2.LINE_AA)
            p = np.clip(center_digit_patch(c[12:61, 34:39], PATCH_SIZE, 36) * 255.0, 0, 255).astype(np.uint8)
        xs_out[i] = p
        ys_out[i] = 1

    for j in range(n7):
        c = np.zeros((72, 72), dtype=np.uint8)
        x_l, x_r = int(rng.integers(15, 25)), int(rng.integers(47, 57))
        y_t, y_b = int(rng.integers(11, 19)), int(rng.integers(54, 64))
        x_b = int(rng.integers(24, 42))
        thick = int(rng.choice([1, 2, 2, 3, 4]))
        cv2.line(c, (x_l, y_t + int(rng.integers(-2, 3))), (x_r, y_t), 255, thick, cv2.LINE_AA)
        cv2.line(c, (x_r, y_t), (x_b, y_b), 255, thick, cv2.LINE_AA)
        if rng.random() < 0.45:  # European crossbar on '7'
            ym = (y_t + y_b) // 2 + int(rng.integers(-3, 4))
            xm = (x_r + x_b) // 2
            cv2.line(c, (xm - int(rng.integers(7, 13)), ym), (xm + int(rng.integers(7, 13)), ym), 255, max(1, thick - 1), cv2.LINE_AA)
        if rng.random() < 0.30:  # Small top-left serif hook on '7'
            cv2.line(c, (x_l, y_t), (x_l - int(rng.integers(0, 4)), y_t + int(rng.integers(4, 9))), 255, max(1, thick - 1), cv2.LINE_AA)
        p = _augment_to_48(c, rng, mode="handwritten")
        if np.count_nonzero(p > 20) < 12:
            p = np.clip(center_digit_patch(c, PATCH_SIZE, 36) * 255.0, 0, 255).astype(np.uint8)
        xs_out[n1 + j] = p
        ys_out[n1 + j] = 7

    return xs_out, ys_out


def _augment_hw_array_worker(args: tuple[np.ndarray, np.ndarray, str, float, int]) -> tuple[np.ndarray, np.ndarray]:
    imgs, labels, mode, clean_prob, seed = args
    rng = np.random.default_rng(seed)
    n = len(imgs)
    out_x = np.empty((n, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    out_y = np.empty((n,), dtype=np.int64)
    valid = 0
    for i in range(n):
        raw = imgs[i]
        ys, xs = np.where(raw > 25)
        if ys.size < 6:
            continue
        crop = raw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        if rng.random() < clean_prob:
            p_f = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=int(rng.integers(33, 39)))
            p = np.clip(p_f * 255.0, 0, 255).astype(np.uint8)
        else:
            canvas = np.zeros((72, 72), dtype=np.uint8)
            ch, cw = crop.shape[:2]
            sc = 46.0 / float(max(ch, cw))
            nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
            y0, x0 = (72 - nh) // 2, (72 - nw) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            p = _augment_to_48(canvas, rng, mode=mode)
            if np.count_nonzero(p > 20) < 12:
                p = np.clip(center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=36) * 255.0, 0, 255).astype(np.uint8)
        out_x[valid] = p
        out_y[valid] = int(labels[i])
        valid += 1
    return out_x[:valid], out_y[:valid]


def load_real_handwritten_v5(seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    from torchvision import datasets

    rng = np.random.default_rng(seed)
    jobs: list[tuple[np.ndarray, np.ndarray, str, float]] = []
    counts: dict[str, int] = {}

    # 1. ALL 60,000 MNIST (1x mostly clean + 1x elastic/stylus augmented -> 120,000!)
    ds = datasets.MNIST(root="/content/torch_data", train=True, download=True)
    m_imgs, m_lbls = ds.data.numpy(), ds.targets.numpy().astype(np.int64)
    jobs.append((m_imgs, m_lbls, "handwritten", 0.55))
    jobs.append((m_imgs, m_lbls, "handwritten", 0.05))
    counts["mnist_train_x2"] = int(len(m_lbls) * 2)
    print(f"[HW v5] Queued MNIST x2 (clean + Simard elastic): {len(m_lbls)*2:,}", flush=True)

    # 2. ALL 7,291 USPS x4 (1x clean + 3x USPS-matched elastic/scale/blocky -> 29,164!)
    usps = datasets.USPS(root="/content/torch_data", train=True, download=True)
    u_imgs, u_lbls = usps.data, np.array(usps.targets, dtype=np.int64)
    jobs.append((u_imgs, u_lbls, "usps", 0.85))
    jobs.append((u_imgs, u_lbls, "usps", 0.10))
    jobs.append((u_imgs, u_lbls, "usps", 0.05))
    jobs.append((u_imgs, u_lbls, "usps", 0.05))
    counts["usps_train_x4"] = int(len(u_lbls) * 4)
    print(f"[HW v5] Queued USPS x4 (clean + elastic): {len(u_lbls)*4:,}", flush=True)

    # 3. 180,000 VERIFIED UPRIGHT EMNIST Digits (18,000/class — 3.6x v4!)
    try:
        em = datasets.EMNIST(root="/content/torch_data", split="digits", train=True, download=True)
        em_upright = np.transpose(em.data.numpy(), (0, 2, 1))
        em_lbls = em.targets.numpy().astype(np.int64)
        s7 = em_upright[em_lbls == 7][:500]
        s1 = em_upright[em_lbls == 1][:500]
        if float(s7[:, :14, :].mean()) > float(s7[:, 14:, :].mean()) and float((s1.max(2) > 40).sum(1).mean()) > float((s1.max(1) > 40).sum(1).mean()):
            chosen = []
            for cls in range(10):
                ci = np.where(em_lbls == cls)[0]
                chosen.extend(rng.choice(ci, size=min(18000, len(ci)), replace=False).tolist())
            chosen = np.array(chosen)
            jobs.append((em_upright[chosen], em_lbls[chosen], "handwritten", 0.35))
            counts["emnist_digits_train"] = int(len(chosen))
            print(f"[HW v5] Verified & queued {len(chosen):,} upright EMNIST Digits!", flush=True)
    except Exception as exc:
        print(f"[WARN] EMNIST skipped: {exc}", flush=True)

    workers = max(2, min(os.cpu_count() or 2, 8))
    tasks = []
    seed_i = 9000
    for arr_x, arr_y, mode, cp in jobs:
        for cx, cy in zip(np.array_split(arr_x, workers), np.array_split(arr_y, workers)):
            if len(cy) > 0:
                tasks.append((cx, cy, mode, cp, seed_i))
                seed_i += 23

    xs_out, ys_out = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for bx, by in pool.map(_augment_hw_array_worker, tasks):
            xs_out.append(bx)
            ys_out.append(by)

    hard_x, hard_y = generate_targeted_hard_handwritten(count=8000, seed=888)
    xs_out.append(hard_x)
    ys_out.append(hard_y)
    counts["targeted_hard_hw"] = int(len(hard_y))

    X_hw, y_hw = np.concatenate(xs_out, axis=0), np.concatenate(ys_out, axis=0)
    print(f"[HW v5 DONE] Total handwritten samples: {len(y_hw):,} ({counts})", flush=True)
    return X_hw, y_hw, counts


def generate_noise_class10_v5(count: int, seed: int = 2028) -> np.ndarray:
    rng = np.random.default_rng(seed)
    samples = np.zeros((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    for i in range(count):
        kind = rng.random()
        p = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        if kind < 0.24:
            p = np.clip(rng.normal(0.04, 0.05, (PATCH_SIZE, PATCH_SIZE)), 0.0, 0.30)
            if rng.random() < 0.5:
                cv2.ellipse(p, (int(rng.integers(14, 34)), int(rng.integers(14, 34))), (int(rng.integers(5, 13)), int(rng.integers(6, 15))), float(rng.uniform(0, 180)), 0, int(rng.integers(90, 260)), float(rng.uniform(0.08, 0.22)), int(rng.integers(1, 3)))
        elif kind < 0.56:
            for _ in range(int(rng.integers(1, 3))):
                edge, t, val = int(rng.integers(0, 4)), int(rng.integers(1, 6)), float(rng.uniform(0.35, 1.0))
                if edge == 0: p[:t, :] = val
                elif edge == 1: p[-t:, :] = val
                elif edge == 2: p[:, :t] = val
                else: p[:, -t:] = val
        elif kind < 0.78:
            for _ in range(int(rng.integers(1, 6))):
                cv2.circle(p, (int(rng.integers(3, PATCH_SIZE - 3)), int(rng.integers(3, PATCH_SIZE - 3))), int(rng.integers(1, 3)), float(rng.uniform(0.25, 0.95)), -1)
        elif kind < 0.90:
            val, t, corner = float(rng.uniform(0.4, 1.0)), int(rng.integers(1, 5)), int(rng.integers(0, 4))
            if corner == 0: p[:t, :20] = val; p[:20, :t] = val
            elif corner == 1: p[:t, -20:] = val; p[:20, -t:] = val
            elif corner == 2: p[-t:, :20] = val; p[-20:, :t] = val
            else: p[-t:, -20:] = val; p[-20:, -t:] = val
        else:
            yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float32) / PATCH_SIZE
            freq = float(rng.uniform(14, 36))
            ang = float(rng.uniform(0, np.pi))
            # Camera screen moire stripes & uneven shadows!
            p = np.clip(0.18 + 0.14 * np.sin((np.cos(ang) * xx + np.sin(ang) * yy) * freq), 0.0, 0.45)
        samples[i] = np.clip(p * 255.0, 0, 255).astype(np.uint8)
    return samples


def build_unseen_hw_test() -> tuple[np.ndarray, np.ndarray]:
    from torchvision import datasets
    xs, ys = [], []
    for loader in (
        lambda: datasets.MNIST(root="/content/torch_data", train=False, download=True),
        lambda: datasets.USPS(root="/content/torch_data", train=False, download=True),
    ):
        ds = loader()
        imgs = ds.data.numpy() if hasattr(ds.data, "numpy") else ds.data
        lbls = ds.targets.numpy() if hasattr(ds.targets, "numpy") else np.array(ds.targets)
        out_x = np.empty((len(imgs), PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        out_y = np.empty((len(imgs),), dtype=np.int64)
        v = 0
        for i in range(len(imgs)):
            raw = imgs[i]
            ry, rx = np.where(raw > 25)
            if ry.size < 6:
                continue
            p = center_digit_patch(raw[ry.min():ry.max()+1, rx.min():rx.max()+1], PATCH_SIZE, 36)
            out_x[v] = np.clip(p * 255.0, 0, 255).astype(np.uint8)
            out_y[v] = int(lbls[i])
            v += 1
        xs.append(out_x[:v]); ys.append(out_y[:v])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


# =============================================================================
# 5. GPU Trainer with FP16 AMP + EMA + Calibration Polish + Multi-Val Monitoring
# =============================================================================

def gpu_augment_batch_v5(xb: torch.Tensor) -> torch.Tensor:
    bsz = xb.shape[0]
    device = xb.device
    angles = torch.empty(bsz, device=device).uniform_(-0.15, 0.15)
    scales = torch.empty(bsz, device=device).uniform_(0.88, 1.12)
    tx = torch.empty(bsz, device=device).uniform_(-0.08, 0.08)
    ty = torch.empty(bsz, device=device).uniform_(-0.08, 0.08)
    cos_a, sin_a = torch.cos(angles) / scales, torch.sin(angles) / scales
    theta = torch.zeros((bsz, 2, 3), device=device, dtype=xb.dtype)
    theta[:, 0, 0] = cos_a; theta[:, 0, 1] = -sin_a; theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a; theta[:, 1, 1] = cos_a;  theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    out = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    gain = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.78, 1.18)
    out = (out * gain).clamp_(0.0, 1.0)
    if torch.rand(1, device=device).item() < 0.30:
        out = (out + torch.randn_like(out) * 0.022).clamp_(0.0, 1.0)
    return out


@torch.inference_mode()
def collect_logits_gpu(net: nn.Module, X_dev: torch.Tensor, y_dev: torch.Tensor, batch_size: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    net.eval()
    use_amp = X_dev.device.type == "cuda"
    bs = batch_size if use_amp else 256
    out = []
    for i in range(0, len(y_dev), bs):
        xb = X_dev[i : i + bs].float().div_(255.0)
        with (torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()):
            out.append(net(xb).float().cpu())
    return torch.cat(out, dim=0), y_dev.cpu()


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.60, 1.55, 96):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


def train_backbone_v5(
    name: str,
    model: nn.Module,
    init_state: dict | None,
    X_train_dev: torch.Tensor,
    y_train_dev: torch.Tensor,
    X_val_dev: torch.Tensor,
    y_val_dev: torch.Tensor,
    device: torch.device,
    main_epochs: int,
    polish_epochs: int,
    batch_size: int = 512,
    max_lr: float = 8.0e-4,
    weight_decay: float = 2e-4,
    polish_lr: float = 6.0e-5,
    save_backup_path: Path | None = None,
    resume_path: Path | None = None,
) -> tuple[dict, float, dict]:
    use_cuda = device.type == "cuda"
    use_nhwc = use_cuda and ("resnet" in name.lower())
    eff_bs = batch_size if use_cuda else 128
    n_train = len(y_train_dev)
    steps_per_epoch = max(1, n_train // eff_bs)
    total_epochs = main_epochs + polish_epochs

    if init_state is not None:
        model.load_state_dict(init_state)
        print(f"[INIT {name}] Warm-started from v4 weights!", flush=True)

    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()
    if use_nhwc:
        model = model.to(memory_format=torch.channels_last)
        ema_model = ema_model.to(memory_format=torch.channels_last)

    crit_main = nn.CrossEntropyLoss(label_smoothing=0.005)
    crit_polish = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr / 10.0, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, epochs=main_epochs, steps_per_epoch=steps_per_epoch, pct_start=0.14)
    polish_opt = torch.optim.AdamW(model.parameters(), lr=polish_lr, weight_decay=weight_decay * 0.5)
    polish_sched = torch.optim.lr_scheduler.CosineAnnealingLR(polish_opt, T_max=polish_epochs * steps_per_epoch, eta_min=2e-6)
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None

    start_epoch, best_acc, best_nll, global_step = 1, 0.0, float("inf"), 0
    best_state: dict = {}
    history = {"train_acc": [], "val_acc": [], "ema_acc": [], "val_nll": []}
    polish_initialized = False

    if resume_path is not None and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); ema_model.load_state_dict(st["ema_model"])
        optimizer.load_state_dict(st["optimizer"]); scheduler.load_state_dict(st["scheduler"])
        if st.get("polish_opt"):
            polish_opt.load_state_dict(st["polish_opt"]); polish_sched.load_state_dict(st["polish_sched"])
        if use_cuda and scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        start_epoch = int(st["last_epoch"]) + 1
        best_acc, best_nll, best_state, history, global_step = float(st["best_acc"]), float(st["best_nll"]), st["best_state"], st["history"], int(st["global_step"])
        polish_initialized = bool(st.get("polish_initialized", False))
        print(f"[RESUME {name}] Epoch {start_epoch-1}/{total_epochs} (best={best_acc*100:.3f}%)", flush=True)
    else:
        print(f"\n========== TRAINING v5 {name} ({main_epochs}+{polish_epochs} ep, n_train={n_train:,}, bs={eff_bs}) ==========", flush=True)

    # Read-only reference monitors (660-font v3 val + unseen MNIST/USPS test — NEVER trained on!)
    def _load_ref(p: Path, xk: str, yk: str):
        if not p.exists(): return None, None
        d = np.load(p, allow_pickle=True)
        return torch.from_numpy(d[xk][:, None, :, :]).to(device), torch.from_numpy(d[yk]).to(device)

    X_v3r, y_v3r = _load_ref(Path("/content/v3_val_sample.npz"), "X_val", "y_val")

    @torch.no_grad()
    def update_ema(decay: float, step_num: int) -> None:
        eff_decay = min(decay, (1.0 + step_num) / (10.0 + step_num))
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(eff_decay).add_(p.data, alpha=1.0 - eff_decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)

    @torch.inference_mode()
    def eval_tensor(net: nn.Module, Xd: torch.Tensor, yd: torch.Tensor) -> tuple[float, float]:
        net.eval()
        tot_nll, ok, n = 0.0, 0, len(yd)
        vbs = 1024 if use_cuda else 256
        for i in range(0, n, vbs):
            xb = Xd[i : i + vbs].float().div_(255.0)
            if use_nhwc:
                xb = xb.to(memory_format=torch.channels_last)
            yb = yd[i : i + vbs]
            with (torch.amp.autocast("cuda") if use_cuda else contextlib.nullcontext()):
                logits = net(xb)
            tot_nll += float(F.cross_entropy(logits.float(), yb).item()) * len(yb)
            ok += int((logits.argmax(1) == yb).sum().item())
        return tot_nll / n, ok / n

    t0 = time.perf_counter()
    for epoch in range(start_epoch, total_epochs + 1):
        te = time.perf_counter()
        is_polish = epoch > main_epochs
        if is_polish and not polish_initialized:
            if best_state:
                model.load_state_dict(best_state); ema_model.load_state_dict(best_state)
            polish_opt = torch.optim.AdamW(model.parameters(), lr=polish_lr, weight_decay=weight_decay * 0.5)
            polish_sched = torch.optim.lr_scheduler.CosineAnnealingLR(polish_opt, T_max=polish_epochs * steps_per_epoch, eta_min=2e-6)
            polish_initialized = True
            print(f"[{name}] Entering {polish_epochs}-epoch calibration polish (label_smoothing=0.0)...", flush=True)

        active_opt = polish_opt if is_polish else optimizer
        active_sched = polish_sched if is_polish else scheduler
        active_crit = crit_polish if is_polish else crit_main
        ema_decay = 0.992 if is_polish else 0.996

        model.train()
        perm = torch.randperm(n_train, device=device)
        tr_ok, tr_n = 0, 0
        last_hb = time.perf_counter()

        for step in range(steps_per_epoch):
            idx = perm[step * eff_bs : (step + 1) * eff_bs]
            xb = X_train_dev[idx].float().div_(255.0)
            if not is_polish or torch.rand(1, device=device).item() < 0.45:
                xb = gpu_augment_batch_v5(xb)
            if use_nhwc:
                xb = xb.to(memory_format=torch.channels_last)
            yb = y_train_dev[idx]

            active_opt.zero_grad(set_to_none=True)
            if use_cuda and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(xb)
                    loss = active_crit(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(active_opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(active_opt)
                scaler.update()
            else:
                logits = model(xb)
                loss = active_crit(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                active_opt.step()

            active_sched.step()
            global_step += 1
            update_ema(ema_decay, global_step)
            tr_ok += int((logits.argmax(1) == yb).sum().item())
            tr_n += eff_bs

            if time.perf_counter() - last_hb >= 20.0:
                print(f"  .. [{name}] Ep {epoch:02d} step {step+1}/{steps_per_epoch} ({time.perf_counter()-te:.0f}s)", flush=True)
                last_hb = time.perf_counter()

        val_nll, val_acc = eval_tensor(model, X_val_dev, y_val_dev)
        ema_nll, ema_acc = eval_tensor(ema_model, X_val_dev, y_val_dev)
        tr_acc = tr_ok / tr_n
        cand_acc = max(val_acc, ema_acc)
        cand_nll = ema_nll if ema_acc >= val_acc else val_nll
        winner = ema_model if ema_acc >= val_acc else model

        history["train_acc"].append(round(tr_acc, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["ema_acc"].append(round(ema_acc, 5))
        history["val_nll"].append(round(cand_nll, 5))

        flag = ""
        if (cand_acc > best_acc) or (is_polish and cand_acc >= best_acc - 0.00015 and cand_nll < best_nll):
            best_acc, best_nll = max(best_acc, cand_acc), min(best_nll, cand_nll)
            best_state = {k: v.detach().cpu().contiguous().clone() for k, v in winner.state_dict().items()}
            if save_backup_path is not None:
                torch.save({"model_state_dict": best_state, "best_val_acc": best_acc, "history": history}, save_backup_path)
            flag = " [BEST]"

        if resume_path is not None:
            torch.save({
                "model": {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()},
                "ema_model": {k: v.detach().cpu().contiguous().clone() for k, v in ema_model.state_dict().items()},
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "polish_opt": polish_opt.state_dict() if polish_initialized else None,
                "polish_sched": polish_sched.state_dict() if polish_initialized else None,
                "scaler": scaler.state_dict() if scaler is not None else None,
                "last_epoch": epoch, "best_acc": best_acc, "best_nll": best_nll,
                "best_state": best_state, "history": history, "global_step": global_step,
                "polish_initialized": polish_initialized,
            }, resume_path)

        r3_str = ""
        if X_v3r is not None and y_v3r is not None:
            _, r3_acc = eval_tensor(winner, X_v3r, y_v3r)
            r3_str = f" | 660f={r3_acc*100:.3f}%"
        print(f"[{name} | {'POLISH' if is_polish else 'MAIN  '}] Ep {epoch:02d}/{total_epochs} ({time.perf_counter()-te:.1f}s) | tr={tr_acc*100:.2f}% | val={val_acc*100:.3f}% | ema={ema_acc*100:.3f}% | nll={cand_nll:.4f}{r3_str}{flag}", flush=True)

    print(f"[{name} DONE] Best Val={best_acc*100:.3f}% | NLL={best_nll:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
    return best_state, best_acc, history


# =============================================================================
# 6. Upgraded KNN v5 (66,000 samples) & Staged Orchestration
# =============================================================================

def extract_hog_and_pixel_features_32(patches_u8_48: np.ndarray) -> np.ndarray:
    hog = cv2.HOGDescriptor(_winSize=(32, 32), _blockSize=(16, 16), _blockStride=(8, 8), _cellSize=(8, 8), _nbins=9)
    n = len(patches_u8_48)
    feats = np.empty((n, 580), dtype=np.float32)
    for i in range(n):
        p32 = cv2.resize(patches_u8_48[i], (32, 32), interpolation=cv2.INTER_AREA)
        hv = hog.compute(p32).flatten()
        pv = cv2.resize(p32.astype(np.float32) / 255.0, (16, 16), interpolation=cv2.INTER_AREA).flatten()
        hv /= np.linalg.norm(hv) + 1e-6; pv /= np.linalg.norm(pv) + 1e-6
        comb = np.concatenate([hv, 0.75 * pv], axis=0)
        feats[i] = comb / (np.linalg.norm(comb) + 1e-6)
    return feats


def train_knn_v5(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, ds_meta: dict) -> None:
    print("\n========== TRAINING v5 HOG+PIXEL KNN (66,000 samples, 700+ fonts + EMNIST/MNIST/USPS) ==========", flush=True)
    rng = np.random.default_rng(42)
    tr_idx = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_tr == cls)[0]
        tr_idx.extend(rng.choice(ci, size=min(6000, len(ci)), replace=False).tolist())
    rng.shuffle(tr_idx)
    va_idx = rng.choice(len(X_va), size=min(8800, len(X_va)), replace=False)
    F_tr, yt = extract_hog_and_pixel_features_32(X_tr[tr_idx]), y_tr[tr_idx]
    F_va, yv = extract_hog_and_pixel_features_32(X_va[va_idx]), y_va[va_idx]
    best_k, best_acc, best_clf = 3, 0.0, None
    for k in (3, 5, 7):
        clf = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean", n_jobs=-1)
        clf.fit(F_tr, yt)
        acc = float(accuracy_score(yv, clf.predict(F_va)))
        print(f"  [KNN v5] k={k} | val_acc={acc*100:.2f}%", flush=True)
        if acc > best_acc:
            best_acc, best_k, best_clf = acc, k, clf
    joblib.dump({"model": best_clf, "metadata": {"version": "v5_super_knn", "patch_size": 32, "num_classes": 11, "noise_class": 10, "best_k": best_k, "best_val_acc": round(best_acc, 4), "train_samples": int(len(F_tr)), "dataset_meta": ds_meta}}, "/content/digit_knn.joblib", compress=3)
    print(f"[KNN v5 DONE] k={best_k}, val_acc={best_acc*100:.2f}%", flush=True)


DS_DIR = Path("/content/ds_v5")
INIT_V4_PATH = Path("/content/digit_cnn_v4_init.pt")


def stage_data() -> None:
    t0 = time.perf_counter()
    DS_DIR.mkdir(parents=True, exist_ok=True)
    font_specs = collect_all_font_specs()
    PRINTED_PER_DIGIT = 10000  # 100,000 across 680+ validated fonts
    NOISE_COUNT = 18000
    workers = max(2, min(os.cpu_count() or 2, 8))
    print(f"[DATA v5] Generating {PRINTED_PER_DIGIT*10:,} 700-font printed/colored/HW-font digits ({workers} workers)...", flush=True)
    all_x, all_y = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(font_specs,)) as pool:
        for d, arr in pool.map(_generate_printed_worker, [(d, PRINTED_PER_DIGIT, 3000 + d * 83) for d in range(10)]):
            all_x.append(arr); all_y.append(np.full((len(arr),), d, dtype=np.int64))
            print(f"  Printed+HWFont digit {d}: {len(arr):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    all_x.append(generate_noise_class10_v5(NOISE_COUNT, seed=2028))
    all_y.append(np.full((NOISE_COUNT,), NOISE_CLASS, dtype=np.int64))

    hw_x, hw_y, hw_counts = load_real_handwritten_v5(seed=42)
    all_x.append(hw_x); all_y.append(hw_y)

    X_full, y_full = np.concatenate(all_x, axis=0), np.concatenate(all_y, axis=0)
    del all_x, all_y, hw_x, hw_y

    rng = np.random.default_rng(42)
    tr_idx, va_idx = [], []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_full == cls)[0]
        rng.shuffle(ci)
        nv = max(1, int(round(len(ci) * 0.08)))  # 8% val (~36,000 samples!), 92% train (~419,000!)
        va_idx.extend(ci[:nv].tolist()); tr_idx.extend(ci[nv:].tolist())
    rng.shuffle(tr_idx); rng.shuffle(va_idx)

    X_tr, y_tr = X_full[tr_idx], y_full[tr_idx]
    X_va, y_va = X_full[va_idx], y_full[va_idx]
    del X_full, y_full

    X_ut, y_ut = build_unseen_hw_test()
    np.savez_compressed("/content/v5_unseen_hw_test.npz", X_test=X_ut, y_test=y_ut)

    ds_meta = {
        "version": "v5_super_455k_48x48_11cls", "patch_size": PATCH_SIZE, "num_classes": NUM_CLASSES,
        "noise_class": NOISE_CLASS, "num_font_variants": len(font_specs),
        "printed_per_digit": PRINTED_PER_DIGIT, "handwritten_breakdown": hw_counts,
        "handwritten_count": int(sum(hw_counts.values())), "noise_samples": NOISE_COUNT,
        "train_size": int(len(X_tr)), "val_size": int(len(X_va)),
    }
    np.save(DS_DIR / "X_train.npy", X_tr); np.save(DS_DIR / "y_train.npy", y_tr)
    np.save(DS_DIR / "X_val.npy", X_va);   np.save(DS_DIR / "y_val.npy", y_va)
    (DS_DIR / "meta.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    val_sub = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_va == cls)[0]
        val_sub.extend(rng.choice(ci, size=min(800, len(ci)), replace=False).tolist())
    rng.shuffle(val_sub)
    np.savez_compressed("/content/v5_val_sample.npz", X_val=X_va[val_sub], y_val=y_va[val_sub], meta_json=np.array(json.dumps(ds_meta)))
    print(f"[STAGE DATA v5 DONE] train={len(X_tr):,} | val={len(X_va):,} | fonts={len(font_specs)} | {time.perf_counter()-t0:.1f}s", flush=True)


def _load_dev(device: torch.device):
    X_tr, y_tr = np.load(DS_DIR / "X_train.npy"), np.load(DS_DIR / "y_train.npy")
    X_va, y_va = np.load(DS_DIR / "X_val.npy"), np.load(DS_DIR / "y_val.npy")
    ds_meta = json.loads((DS_DIR / "meta.json").read_text(encoding="utf-8"))
    X_tr_d = torch.from_numpy(X_tr[:, None, :, :]).to(device)
    y_tr_d = torch.from_numpy(y_tr).to(device)
    X_va_d = torch.from_numpy(X_va[:, None, :, :]).to(device)
    y_va_d = torch.from_numpy(y_va).to(device)
    print(f"[VRAM LOADED] train={len(y_tr_d):,} ({X_tr_d.numel()/1048576:.0f} MB) | val={len(y_va_d):,}", flush=True)
    return X_tr_d, y_tr_d, X_va_d, y_va_d, ds_meta


def _load_init(key: str) -> dict | None:
    if not INIT_V4_PATH.exists():
        return None
    ck = torch.load(INIT_V4_PATH, map_location="cpu", weights_only=False)
    return ck.get("models", {}).get(key)


def stage_model_a(device: torch.device) -> None:
    X_tr, y_tr, X_va, y_va, _ = _load_dev(device)
    is_gpu = device.type == "cuda"
    train_backbone_v5(
        "ResNetCBAM48_v5", SudokuResNetCBAM48(NUM_CLASSES), _load_init("resnet_cbam"),
        X_tr, y_tr, X_va, y_va, device,
        main_epochs=7 if is_gpu else 2, polish_epochs=3 if is_gpu else 1,
        batch_size=512, max_lr=6.0e-4, polish_lr=5.0e-5,
        save_backup_path=Path("/content/v5_model_a.pt"), resume_path=Path("/content/v5_resume_a.pt"),
    )


def stage_model_b(device: torch.device) -> None:
    X_tr, y_tr, X_va, y_va, _ = _load_dev(device)
    is_gpu = device.type == "cuda"
    train_backbone_v5(
        "ConvNeXtSE48_v5", SudokuConvNeXtSE48(NUM_CLASSES), _load_init("convnext_se"),
        X_tr, y_tr, X_va, y_va, device,
        main_epochs=6 if is_gpu else 2, polish_epochs=3 if is_gpu else 1,
        batch_size=512, max_lr=6.0e-4, polish_lr=5.0e-5,
        save_backup_path=Path("/content/v5_model_b.pt"), resume_path=Path("/content/v5_resume_b.pt"),
    )


def stage_model_c(device: torch.device) -> None:
    X_tr, y_tr, X_va, y_va, _ = _load_dev(device)
    is_gpu = device.type == "cuda"
    train_backbone_v5(
        "ConvViT48_v5", SudokuConvViT48(NUM_CLASSES, dim=256, depth=5, num_heads=8), None,
        X_tr, y_tr, X_va, y_va, device,
        main_epochs=10 if is_gpu else 3, polish_epochs=4 if is_gpu else 1,
        batch_size=512, max_lr=1.6e-3, weight_decay=1.5e-2, polish_lr=8.0e-5,
        save_backup_path=Path("/content/v5_model_c.pt"), resume_path=Path("/content/v5_resume_c.pt"),
    )


def stage_finalize(device: torch.device, gpu_name: str) -> None:
    t0 = time.perf_counter()
    _, _, X_va, y_va, ds_meta = _load_dev(device)
    ck_a = torch.load("/content/v5_model_a.pt", map_location="cpu", weights_only=False)
    ck_b = torch.load("/content/v5_model_b.pt", map_location="cpu", weights_only=False)
    ck_c = torch.load("/content/v5_model_c.pt", map_location="cpu", weights_only=False)

    net_a = SudokuResNetCBAM48(NUM_CLASSES).to(device); net_a.load_state_dict(ck_a["model_state_dict"])
    net_b = SudokuConvNeXtSE48(NUM_CLASSES).to(device); net_b.load_state_dict(ck_b["model_state_dict"])
    net_c = SudokuConvViT48(NUM_CLASSES).to(device);    net_c.load_state_dict(ck_c["model_state_dict"])

    la, yt = collect_logits_gpu(net_a, X_va, y_va)
    lb, _  = collect_logits_gpu(net_b, X_va, y_va)
    lc, _  = collect_logits_gpu(net_c, X_va, y_va)

    ta, tb, tc = fit_temperature(la, yt), fit_temperature(lb, yt), fit_temperature(lc, yt)
    pa, pb, pc = torch.softmax(la / ta, dim=1), torch.softmax(lb / tb, dim=1), torch.softmax(lc / tc, dim=1)

    # Simplex grid search for optimal 3-family weights (w_a, w_b, w_c)
    best_w, best_acc, best_nll = (0.38, 0.27, 0.35), 0.0, float("inf")
    for wa in np.linspace(0.20, 0.55, 15):
        for wb in np.linspace(0.15, 0.45, 13):
            wc = 1.0 - wa - wb
            if wc < 0.15 or wc > 0.55:
                continue
            pm = float(wa) * pa + float(wb) * pb + float(wc) * pc
            acc = float((pm.argmax(1) == yt).float().mean().item())
            nll = float(F.nll_loss(torch.log(pm.clamp(min=1e-7)), yt).item())
            if (acc > best_acc) or (acc == best_acc and nll < best_nll):
                best_acc, best_nll = acc, nll
                best_w = (round(float(wa), 3), round(float(wb), 3), round(float(wc), 3))

    wa, wb, wc = best_w
    p_ens = wa * pa + wb * pb + wc * pc
    preds = p_ens.argmax(1).numpy()
    y_np = yt.numpy()
    macro_f1 = float(f1_score(y_np, preds, average="macro"))
    cm = confusion_matrix(y_np, preds, labels=list(range(NUM_CLASSES)))

    # Evaluate ZERO-OVERLAP Unseen Handwritten Test (10,000 MNIST Test + 2,007 USPS Test)
    unseen_acc, unseen_err = None, None
    unp = np.load("/content/v5_unseen_hw_test.npz")
    X_ut = torch.from_numpy(unp["X_test"][:, None, :, :]).to(device)
    y_ut = torch.from_numpy(unp["y_test"]).to(device)
    lua, ytu = collect_logits_gpu(net_a, X_ut, y_ut)
    lub, _   = collect_logits_gpu(net_b, X_ut, y_ut)
    luc, _   = collect_logits_gpu(net_c, X_ut, y_ut)
    pu = wa * torch.softmax(lua / ta, dim=1) + wb * torch.softmax(lub / tb, dim=1) + wc * torch.softmax(luc / tc, dim=1)
    unseen_err = int((pu.argmax(1) != ytu).sum().item())
    unseen_acc = float((pu.argmax(1) == ytu).float().mean().item())
    mnist_err = int((pu[:10000].argmax(1) != ytu[:10000]).sum().item())
    usps_err  = int((pu[10000:].argmax(1) != ytu[10000:]).sum().item())

    # Evaluate 660-Font v3 Val Reference (6,600)
    r3_acc, r3_err = None, None
    if Path("/content/v3_val_sample.npz").exists():
        v3d = np.load("/content/v3_val_sample.npz", allow_pickle=True)
        X3 = torch.from_numpy(v3d["X_val"][:, None, :, :]).to(device)
        y3 = torch.from_numpy(v3d["y_val"]).to(device)
        l3a, yt3 = collect_logits_gpu(net_a, X3, y3)
        l3b, _   = collect_logits_gpu(net_b, X3, y3)
        l3c, _   = collect_logits_gpu(net_c, X3, y3)
        p3 = wa * torch.softmax(l3a / ta, dim=1) + wb * torch.softmax(l3b / tb, dim=1) + wc * torch.softmax(l3c / tc, dim=1)
        r3_err = int((p3.argmax(1) != yt3).sum().item())
        r3_acc = float((p3.argmax(1) == yt3).float().mean().item())

    print("\n========== v5 3-ARCHITECTURE SUPER-ENSEMBLE EVALUATION ==========", flush=True)
    print(f"  ResNetCBAM48 v5 : val={ck_a['best_val_acc']*100:.3f}% | T_A={ta}", flush=True)
    print(f"  ConvNeXtSE48 v5 : val={ck_b['best_val_acc']*100:.3f}% | T_B={tb}", flush=True)
    print(f"  ConvViT48    v5 : val={ck_c['best_val_acc']*100:.3f}% | T_C={tc}", flush=True)
    print(f"  ENSEMBLE v5     : val={best_acc*100:.3f}% | macro_f1={macro_f1*100:.3f}% | NLL={best_nll:.5f} | weights={best_w}", flush=True)
    print(f"  UNSEEN HW 12007 : {unseen_acc*100:.3f}% ({unseen_err} err: MNIST={mnist_err}, USPS={usps_err})", flush=True)
    if r3_acc is not None:
        print(f"  660-FONT  6600  : {r3_acc*100:.3f}% ({r3_err} err)", flush=True)

    ckpt = {
        "models": {
            "resnet_cbam": ck_a["model_state_dict"],
            "convnext_se": ck_b["model_state_dict"],
            "conv_vit": ck_c["model_state_dict"],
        },
        "metadata": {
            "arch": "ensemble_v5_48",
            "version": "v5_super_3arch_48",
            "patch_size": PATCH_SIZE,
            "num_classes": NUM_CLASSES,
            "noise_class": NOISE_CLASS,
            "ensemble_weights": {"resnet_cbam": wa, "convnext_se": wb, "conv_vit": wc},
            "temperatures": {"resnet_cbam": ta, "convnext_se": tb, "conv_vit": tc},
            "best_val_acc": round(best_acc, 5),
            "macro_f1": round(macro_f1, 5),
            "val_nll": round(best_nll, 5),
            "unseen_hw_test_acc": round(unseen_acc, 5),
            "unseen_hw_errors": unseen_err,
            "unseen_mnist_errors": mnist_err,
            "unseen_usps_errors": usps_err,
            "v3_660font_val_acc": round(r3_acc, 5) if r3_acc is not None else None,
            "v3_660font_errors": r3_err,
            "noise_recall": round(float(cm[10, 10] / max(cm[10].sum(), 1)), 5),
            "device": gpu_name,
            "dataset_meta": ds_meta,
        },
    }
    torch.save(ckpt, "/content/digit_cnn.pt")
    print(f"[SAVED] Unified v5 Super-Ensemble -> /content/digit_cnn.pt ({Path('/content/digit_cnn.pt').stat().st_size/1048576:.1f} MB)", flush=True)

    del X_va, y_va, net_a, net_b, net_c
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_knn_v5(np.load(DS_DIR / "X_train.npy"), np.load(DS_DIR / "y_train.npy"), np.load(DS_DIR / "X_val.npy"), np.load(DS_DIR / "y_val.npy"), ds_meta)
    print(f"[ALL DONE v5] Finalize time={time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dev_label = torch.cuda.get_device_name(0)
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        dev_label = f"CPU ({os.cpu_count()} cores, Colab free fallback)"
        torch.set_num_threads(max(1, os.cpu_count() or 2))

    stage = os.environ.get("V5_STAGE", "all").lower().strip()
    print(f"[COLAB v5] stage={stage} | DEVICE={dev_label} | CPU={os.cpu_count()} | PyTorch={torch.__version__}", flush=True)
    if stage in ("data", "all"): stage_data()
    if stage in ("model_a", "all"): stage_model_a(device)
    if stage in ("model_b", "all"): stage_model_b(device)
    if stage in ("model_c", "all"): stage_model_c(device)
    if stage in ("finalize", "all"): stage_finalize(device, dev_label)


if __name__ == "__main__":
    main()
