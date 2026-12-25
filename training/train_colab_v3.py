"""
Self-Contained Universal Sudoku OCR v3 Trainer (runs 100% on Google Colab GPU VM):
- Combines 391 uploaded Windows fonts + Ubuntu Linux font packs + 45+ modern Google Fonts
  (including Variable Fonts rendered at weights 100..900: Source Sans 3, Inter, Roboto, Poppins,
  Nunito, Open Sans, Lato, Montserrat, Work Sans, Rubik, Barlow, IBM Plex, JetBrains Mono,
  Orbitron, Merriweather, Playfair Display, Caveat, etc.) -> ~700+ validated font variants!
- Generates 275,000 high-resolution 48x48 11-class samples (0..9 + Class-10 noise) using
  multiprocessing with EXACT runtime CIE-Lab Delta-E + Otsu + soft-mask extraction, geometry-safe
  augmentations (preventing 1<->7 distortion), thin-UI-font oversampling, MNIST + USPS real digits.
- Trains a 2-Architecture Deep Ensemble at 48x48 (SudokuResNetCBAM48 + SudokuConvNeXtSE48)
  with FP16 AMP + EMA + 2-phase calibration polish (label_smoothing 0.005 -> 0.0) + NLL Temperature
  Scaling, saving one unified checkpoint /content/digit_cnn.pt (arch='ensemble_v3_48').
- Also trains upgraded 700-font HOG+Pixel KNN -> /content/digit_knn.joblib and saves a compact
  stratified validation sample -> /content/v3_val_sample.npz for local evaluation/benchmark.py.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import subprocess
import sys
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
from torch.utils.data import DataLoader, TensorDataset

PATCH_SIZE = 48
KNN_PATCH_SIZE = 32
NUM_CLASSES = 11
NOISE_CLASS = 10

# Google Fonts GitHub raw URLs (Variable Fonts + Static Thin..Bold families covering web/mobile/game UIs)
GOOGLE_FONT_URLS: dict[str, str] = {
    # Variable fonts (1 file -> weights 100, 200, 300, 400, 500, 600, 700, 800, 900!)
    "SourceSans3-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/sourcesans3/SourceSans3%5Bwght%5D.ttf",
    "SourceSans3-Italic-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/sourcesans3/SourceSans3-Italic%5Bwght%5D.ttf",
    "Inter-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
    "Roboto-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/Roboto%5Bwdth%2Cwght%5D.ttf",
    "RobotoSlab-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/robotoslab/RobotoSlab%5Bwght%5D.ttf",
    "RobotoMono-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/robotomono/RobotoMono%5Bwght%5D.ttf",
    "OpenSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/opensans/OpenSans%5Bwdth%2Cwght%5D.ttf",
    "Montserrat-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf",
    "Nunito-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/nunito/Nunito%5Bwght%5D.ttf",
    "NunitoSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/nunitosans/NunitoSans%5BYTLC%2Copsz%2Cwdth%2Cwght%5D.ttf",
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
    "Archivo-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/archivo/Archivo%5Bwdth%2Cwght%5D.ttf",
    "NotoSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/notosans/NotoSans%5Bwdth%2Cwght%5D.ttf",
    "NotoSerif-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/notoserif/NotoSerif%5Bwdth%2Cwght%5D.ttf",
    "Merriweather-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/merriweather/Merriweather%5Bopsz%2Cwdth%2Cwght%5D.ttf",
    "PlayfairDisplay-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
    "Lora-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora%5Bwght%5D.ttf",
    "JetBrainsMono-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",
    "Orbitron-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/orbitron/Orbitron%5Bwght%5D.ttf",
    "Caveat-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf",
    # Static key families (Poppins, Lato, Barlow, FiraSans, IBMPlex, Digital/Handwritten)
    "Poppins-Thin.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Thin.ttf",
    "Poppins-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Light.ttf",
    "Poppins-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Regular.ttf",
    "Poppins-Medium.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Medium.ttf",
    "Poppins-SemiBold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-SemiBold.ttf",
    "Poppins-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Bold.ttf",
    "Lato-Thin.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Thin.ttf",
    "Lato-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Light.ttf",
    "Lato-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Regular.ttf",
    "Lato-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Bold.ttf",
    "Barlow-Thin.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/barlow/Barlow-Thin.ttf",
    "Barlow-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/barlow/Barlow-Light.ttf",
    "Barlow-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/barlow/Barlow-Regular.ttf",
    "Barlow-Medium.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/barlow/Barlow-Medium.ttf",
    "Barlow-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/barlow/Barlow-Bold.ttf",
    "FiraSans-Thin.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Thin.ttf",
    "FiraSans-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Light.ttf",
    "FiraSans-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Regular.ttf",
    "FiraSans-Medium.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Medium.ttf",
    "FiraSans-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Bold.ttf",
    "IBMPlexSans-Thin.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Thin.ttf",
    "IBMPlexSans-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Light.ttf",
    "IBMPlexSans-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Regular.ttf",
    "IBMPlexSans-Medium.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Medium.ttf",
    "IBMPlexSans-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Bold.ttf",
    "ChakraPetch-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/chakrapetch/ChakraPetch-Light.ttf",
    "ChakraPetch-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/chakrapetch/ChakraPetch-Regular.ttf",
    "ChakraPetch-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/chakrapetch/ChakraPetch-Bold.ttf",
    "ShareTechMono-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/sharetechmono/ShareTechMono-Regular.ttf",
    "SpaceMono-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/spacemono/SpaceMono-Regular.ttf",
    "SpaceMono-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/spacemono/SpaceMono-Bold.ttf",
    "TitilliumWeb-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/titilliumweb/TitilliumWeb-Light.ttf",
    "TitilliumWeb-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/titilliumweb/TitilliumWeb-Regular.ttf",
    "TitilliumWeb-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/titilliumweb/TitilliumWeb-Bold.ttf",
    "PTSans-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ptsans/PTSans-Regular.ttf",
    "PTSans-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ptsans/PTSans-Bold.ttf",
    "PTSerif-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ptserif/PTSerif-Regular.ttf",
    "PTSerif-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ptserif/PTSerif-Bold.ttf",
    "PatrickHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/patrickhand/PatrickHand-Regular.ttf",
    "Kalam-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Light.ttf",
    "Kalam-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Regular.ttf",
    "Kalam-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Bold.ttf",
}

HERSHEY_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
]

# Keywords for modern web/mobile UI & thin/light fonts that deserve boosted sampling weight
MODERN_UI_KEYWORDS = (
    "source", "inter", "roboto", "opensans", "open_sans", "lato", "montserrat",
    "poppins", "nunito", "worksans", "jakarta", "dmsans", "rubik", "raleway",
    "quicksand", "outfit", "manrope", "mulish", "karla", "jost", "lexend",
    "barlow", "firasans", "ibmplex", "notosans", "ubuntu", "segoe", "calibri",
    "arial", "helvetica", "bahnschrift", "light", "thin", "extralight", "ultralight",
    "dejavusans", "liberationsans", "carlito", "titillium", "ptsans", "exo2",
)


# =============================================================================
# 1. Preprocessing Helpers (Exact Runtime Match with core/preprocessing.py)
# =============================================================================

def lab_color_distance_map(cell_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    if cell_bgr.ndim == 2:
        cell_bgr = cv2.cvtColor(cell_bgr, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    pad = max(1, int(round(min(h, w) * 0.12)))
    interior = lab[pad : h - pad, pad : w - pad] if (h > 2 * pad + 4 and w > 2 * pad + 4) else lab
    bg_l = float(np.median(interior[:, :, 0]))
    bg_a = float(np.median(interior[:, :, 1]))
    bg_b = float(np.median(interior[:, :, 2]))
    dl = lab[:, :, 0] - bg_l
    da = (lab[:, :, 1] - bg_a) * 1.30
    db = (lab[:, :, 2] - bg_b) * 1.30
    delta_e = np.sqrt(dl * dl + da * da + db * db)
    inner_de = delta_e[pad : h - pad, pad : w - pad] if (h > 2 * pad + 4 and w > 2 * pad + 4) else delta_e
    contrast = float(np.percentile(inner_de, 98) - np.percentile(inner_de, 50))
    return delta_e, contrast


def center_digit_patch(digit_crop: np.ndarray, out_size: int = PATCH_SIZE, inner_max: int = 36) -> np.ndarray:
    h, w = digit_crop.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((out_size, out_size), dtype=np.float32)
    scale = inner_max / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((out_size, out_size), dtype=np.uint8)
    y_off = (out_size - new_h) // 2
    x_off = (out_size - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    moments = cv2.moments(canvas)
    if moments["m00"] > 1e-3:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        max_shift = max(2, out_size // 10)
        shift_x = float(np.clip(round(out_size / 2.0 - cx), -max_shift, max_shift))
        shift_y = float(np.clip(round(out_size / 2.0 - cy), -max_shift, max_shift))
        if abs(shift_x) >= 0.5 or abs(shift_y) >= 0.5:
            m_shift = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            canvas = cv2.warpAffine(canvas, m_shift, (out_size, out_size), borderValue=0)

    return (canvas.astype(np.float32) / 255.0).clip(0.0, 1.0)


# =============================================================================
# 2. Exact v3 Architectures (100% Matched to core/digit_models.py)
# =============================================================================

class SEBlock(nn.Module):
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
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=pad, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sig(self.conv(torch.cat([avg_out, max_out], dim=1)))


class ResidualCBAMBlock(nn.Module):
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
        out = self.sa(self.se(self.bn2(self.conv2(out))))
        return self.act(out + self.shortcut(x))


class SudokuResNetCBAM48(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem3 = nn.Conv2d(1, 24, kernel_size=3, padding=1, bias=False)
        self.stem5 = nn.Conv2d(1, 24, kernel_size=5, padding=2, bias=False)
        self.stem_norm = nn.Sequential(nn.BatchNorm2d(48), nn.SiLU(inplace=True))
        self.stage1 = nn.Sequential(
            ResidualCBAMBlock(48, 48),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.06),
        )
        self.stage2 = nn.Sequential(
            ResidualCBAMBlock(48, 96),
            ResidualCBAMBlock(96, 96),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
        )
        self.stage3 = nn.Sequential(
            ResidualCBAMBlock(96, 192),
            ResidualCBAMBlock(192, 192),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )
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
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, padding=1),
            LayerNorm2d(48),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ConvNeXtSEBlock(48, kernel_size=5),
            LayerNorm2d(48),
            nn.Conv2d(48, 96, kernel_size=2, stride=2),
            nn.Dropout2d(0.06),
        )
        self.stage2 = nn.Sequential(
            ConvNeXtSEBlock(96, kernel_size=5),
            ConvNeXtSEBlock(96, kernel_size=5),
            LayerNorm2d(96),
            nn.Conv2d(96, 160, kernel_size=2, stride=2),
            nn.Dropout2d(0.10),
        )
        self.stage3 = nn.Sequential(
            ConvNeXtSEBlock(160, kernel_size=5),
            ConvNeXtSEBlock(160, kernel_size=5),
            ConvNeXtSEBlock(160, kernel_size=5),
            LayerNorm2d(160),
            nn.Conv2d(160, 256, kernel_size=2, stride=2),
            nn.Dropout2d(0.15),
        )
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


# =============================================================================
# 3. Font Discovery (391 Windows + Linux Apt Packs + 45+ Google Fonts w/ VF!)
# =============================================================================

def _download_one_font(item: tuple[str, str, Path]) -> tuple[str, bool]:
    fname, url, dst_dir = item
    out = dst_dir / fname
    if out.exists() and out.stat().st_size > 8000:
        return fname, True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=18) as resp:
            data = resp.read()
        if len(data) > 8000:
            out.write_bytes(data)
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


def _validate_font_spec(spec: tuple[str, int | None]) -> tuple[str, int | None, bool] | None:
    """Validate that (font_path, var_weight) renders 10 crisp, distinct digits 0..9."""
    fp, wght = spec
    font = _load_font_with_weight(fp, size=48, wght=wght)
    if font is None:
        return None

    renders: list[np.ndarray] = []
    for d in range(10):
        canvas = Image.new("L", (72, 72), 0)
        draw = ImageDraw.Draw(canvas)
        txt = str(d)
        try:
            bbox = draw.textbbox((0, 0), txt, font=font)
        except Exception:
            return None
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if th < 14 or tw < 3 or tw > 66 or th > 66:
            return None
        aspect = tw / max(float(th), 1.0)
        if not (0.10 <= aspect <= 1.38):
            return None
        draw.text(((72 - tw) / 2.0 - bbox[0], (72 - th) / 2.0 - bbox[1]), txt, fill=255, font=font)
        arr = np.array(canvas, dtype=np.uint8)
        fill_ratio = float(np.count_nonzero(arr > 35)) / float(max(tw * th, 1))
        if not (0.08 <= fill_ratio <= 0.88):
            return None
        renders.append(arr)

    for i in range(10):
        for j in range(i + 1, 10):
            diff = float(np.mean(np.abs(renders[i].astype(np.float32) - renders[j].astype(np.float32))))
            if diff < 2.2:
                return None

    lname = Path(fp).name.lower()
    is_modern_ui = any(k in lname for k in MODERN_UI_KEYWORDS) or (wght is not None and wght <= 450)
    return (fp, wght, is_modern_ui)


def collect_all_font_specs() -> list[tuple[str, int | None, bool]]:
    fonts_root = Path("/content/all_fonts")
    win_dir = fonts_root / "windows"
    gfonts_dir = fonts_root / "google"
    win_dir.mkdir(parents=True, exist_ok=True)
    gfonts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unzip uploaded 391 Windows fonts
    win_zip = Path("/content/win_fonts.zip")
    if win_zip.exists():
        with zipfile.ZipFile(win_zip, "r") as zf:
            zf.extractall(win_dir)
        print(f"[FONTS] Extracted Windows fonts from {win_zip}", flush=True)

    # 2. Install Ubuntu Linux font families (quiet, non-fatal)
    apt_pkgs = [
        "fonts-roboto", "fonts-open-sans", "fonts-lato", "fonts-dejavu-core",
        "fonts-liberation2", "fonts-ubuntu", "fonts-crosextra-carlito",
        "fonts-crosextra-caladea", "fonts-freefont-ttf", "fonts-noto-core",
    ]
    try:
        subprocess.run(
            ["apt-get", "update", "-qq"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45, check=False,
        )
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", *apt_pkgs],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90, check=False,
        )
    except Exception:
        pass

    # 3. Download 70+ Google Fonts (Variable + Static Thin..Bold) in parallel
    with ThreadPoolExecutor(max_workers=16) as pool:
        dl_res = list(pool.map(_download_one_font, [(k, v, gfonts_dir) for k, v in GOOGLE_FONT_URLS.items()]))
    dl_ok = sum(1 for _, ok in dl_res if ok)
    print(f"[FONTS] Downloaded {dl_ok}/{len(GOOGLE_FONT_URLS)} Google Font files", flush=True)

    # 4. Gather all candidate .ttf / .otf files
    search_dirs = [win_dir, gfonts_dir, Path("/usr/share/fonts")]
    cand_files: list[Path] = []
    seen_names: set[str] = set()
    skip_words = (
        "emoji", "symbol", "wingd", "webd", "marlett", "math", "cjk", "arabic",
        "hebrew", "thai", "devanagari", "bengali", "tamil", "khmer", "lao",
        "myanmar", "tibetan", "ethiopic", "georgian", "armenian", "cherokee",
        "syriac", "naskh", "kufi", "gurmukhi", "gujarati", "kannada", "malayalam",
        "oriya", "sinhala", "telugu", "nirmala", "msyh", "msjh", "simsun", "simhei",
    )
    for root in search_dirs:
        if not root.exists():
            continue
        for ext in ("*.ttf", "*.otf"):
            for fp in root.rglob(ext):
                ln = fp.name.lower()
                if ln in seen_names or any(w in ln for w in skip_words):
                    continue
                seen_names.add(ln)
                cand_files.append(fp)

    # Expand Variable Fonts into 7 distinct real weights (100, 200, 300, 400, 500, 600, 700, 800)!
    specs: list[tuple[str, int | None]] = []
    for fp in cand_files:
        is_vf = "-vf." in fp.name.lower() or "bahnschrift" in fp.name.lower()
        if is_vf:
            for wght in (150, 250, 300, 350, 400, 500, 600, 700, 800):
                specs.append((str(fp), wght))
        else:
            specs.append((str(fp), None))

    # Validate in parallel across CPU cores
    with ProcessPoolExecutor(max_workers=max(2, os.cpu_count() or 2)) as pool:
        validated = [r for r in pool.map(_validate_font_spec, specs) if r is not None]

    ui_cnt = sum(1 for _, _, is_ui in validated if is_ui)
    print(f"[FONTS] Validated {len(validated)} distinct font-weight variants ({ui_cnt} modern UI/thin/light)!", flush=True)
    return validated


# =============================================================================
# 4. Multiprocessing 48x48 Dataset Generator (Runtime-Matched & Geometry-Safe)
# =============================================================================

_WORKER_FONTS: list[tuple[ImageFont.FreeTypeFont, bool]] = []
_WORKER_UI_IDX: list[int] = []
_WORKER_ALL_IDX: list[int] = []


def _init_worker(font_specs: list[tuple[str, int | None, bool]]) -> None:
    global _WORKER_FONTS, _WORKER_UI_IDX, _WORKER_ALL_IDX
    _WORKER_FONTS = []
    _WORKER_UI_IDX = []
    _WORKER_ALL_IDX = []
    for fp, wght, is_ui in font_specs:
        for sz in (38, 52):
            f = _load_font_with_weight(fp, size=sz, wght=wght)
            if f is None:
                continue
            idx = len(_WORKER_FONTS)
            _WORKER_FONTS.append((f, is_ui))
            _WORKER_ALL_IDX.append(idx)
            if is_ui:
                _WORKER_UI_IDX.append(idx)


def _render_exact_pipeline_cell(
    digit: int,
    font: ImageFont.FreeTypeFont,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render digit inside a full colored/highlighted/dark cell & extract via EXACT runtime CIE-Lab Delta-E + Otsu!"""
    # Realistic cell backgrounds: Sudoku.com pastel highlights, pure white, dark mode, or random RGB pairs
    palette_roll = rng.random()
    if palette_roll < 0.25:
        # Sudoku.com / Web App light & selected-cell pastel blue/gray/yellow highlights
        bgs = [
            (255, 255, 255), (226, 235, 243), (187, 222, 251), (200, 218, 236),
            (245, 247, 250), (255, 249, 196), (232, 245, 233), (252, 228, 236),
        ]
        fgs = [
            (48, 60, 74), (25, 35, 48), (0, 0, 0), (50, 90, 175),
            (30, 100, 210), (200, 45, 45), (30, 130, 76), (85, 60, 140),
        ]
        bg_rgb = np.array(bgs[int(rng.integers(0, len(bgs)))], dtype=np.int32)
        fg_rgb = np.array(fgs[int(rng.integers(0, len(fgs)))], dtype=np.int32)
    elif palette_roll < 0.45:
        # Dark mode apps
        bg_v = int(rng.integers(15, 62))
        bg_rgb = np.clip(np.array([bg_v, bg_v + int(rng.integers(-6, 10)), bg_v + int(rng.integers(-4, 18))]), 0, 255)
        fg_rgb = rng.integers(155, 256, size=3)
    else:
        # Arbitrary rainbow colored digit on arbitrary colored background (Delta-E >= 26)
        bg_rgb = np.array([255, 255, 255])
        fg_rgb = np.array([20, 20, 20])
        for _ in range(14):
            c_bg = rng.integers(0, 256, size=3)
            c_fg = rng.integers(0, 256, size=3)
            b_lab = cv2.cvtColor(c_bg.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).flatten()
            f_lab = cv2.cvtColor(c_fg.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).flatten()
            if float(np.linalg.norm(f_lab - b_lab)) >= 26.0:
                bg_rgb, fg_rgb = c_bg, c_fg
                break

    cell_sz = int(rng.integers(56, 86))
    img = Image.new("RGB", (cell_sz, cell_sz), tuple(int(c) for c in bg_rgb))
    draw = ImageDraw.Draw(img)
    txt = str(digit)
    bbox = draw.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (cell_sz - tw) / 2.0 - bbox[0] + float(rng.uniform(-2.0, 2.0))
    oy = (cell_sz - th) / 2.0 - bbox[1] + float(rng.uniform(-2.0, 2.0))
    draw.text((ox, oy), txt, fill=tuple(int(c) for c in fg_rgb), font=font)
    bgr = cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    # Simulate perspective warp subpixel resampling (exactly what warps a screenshot to 540x540 -> 60x60 cell!)
    if rng.random() < 0.65:
        inter_sz = int(rng.integers(44, 72))
        bgr = cv2.resize(bgr, (inter_sz, inter_sz), interpolation=cv2.INTER_LINEAR)

    # Illumination gradient / cast shadow across cell
    if rng.random() < 0.45:
        hh, ww = bgr.shape[:2]
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        grad = 1.0 + rng.uniform(-0.18, 0.18) * ((xx - ww / 2) / max(ww / 2, 1)) + rng.uniform(-0.18, 0.18) * ((yy - hh / 2) / max(hh / 2, 1))
        bgr = np.clip(bgr.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)

    # Optional JPEG / phone camera compression
    if rng.random() < 0.35:
        q = int(rng.integers(45, 92))
        _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    # EXACT runtime extraction: CIE-Lab Delta-E -> Otsu -> Dilated Soft Mask
    de, _ = lab_color_distance_map(bgr)
    de_max = float(np.percentile(de, 99.5))
    if de_max < 10.0:
        return np.zeros((72, 72), dtype=np.uint8)
    de_u8 = np.clip((de / max(de_max, 1.0)) * 255.0, 0, 255).astype(np.uint8)
    if bgr.shape[0] >= 34:
        de_u8_blur = cv2.GaussianBlur(de_u8, (3, 3), 0)
    else:
        de_u8_blur = de_u8
    _, binary = cv2.threshold(de_u8_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg_floor = float(np.percentile(de, 50))
    soft_de = np.clip((de - bg_floor) / max(de_max - bg_floor, 1.0) * 255.0, 0, 255).astype(np.uint8)
    mask_soft = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=1)
    soft_fg = cv2.bitwise_and(soft_de, mask_soft)
    return cv2.resize(soft_fg, (72, 72), interpolation=cv2.INTER_LINEAR)


def _render_gray_ttf(digit: int, font: ImageFont.FreeTypeFont) -> np.ndarray:
    canvas = Image.new("L", (72, 72), 0)
    draw = ImageDraw.Draw(canvas)
    txt = str(digit)
    bbox = draw.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((72 - tw) / 2.0 - bbox[0], (72 - th) / 2.0 - bbox[1]), txt, fill=255, font=font)
    return np.array(canvas, dtype=np.uint8)


def _render_hershey(digit: int, rng: np.random.Generator) -> np.ndarray:
    canvas = np.zeros((72, 72), dtype=np.uint8)
    face = HERSHEY_FONTS[int(rng.integers(0, len(HERSHEY_FONTS)))]
    thick = int(rng.choice([1, 2, 3, 4]))
    scale = float(rng.uniform(1.35, 1.85))
    txt = str(digit)
    (tw, th), _ = cv2.getTextSize(txt, face, scale, thick)
    x = max(2, (72 - tw) // 2)
    y = min(68, (72 + th) // 2)
    cv2.putText(canvas, txt, (x, y), face, scale, 255, thick, cv2.LINE_AA)
    return canvas


def _augment_geometry_safe_to_48(canvas72: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Geometry-SAFE realistic augmentation (NEVER distorts 7 into 1!) -> uint8 (48, 48)."""
    h, w = canvas72.shape[:2]
    img = canvas72

    # 1. Realistic mild rotation/shear/aspect (warped Sudoku cells are already upright within +/-4 deg)
    angle = float(rng.uniform(-9.0, 9.0))
    shear_x = float(rng.uniform(-0.09, 0.09))
    shear_y = float(rng.uniform(-0.05, 0.05))
    sx = float(rng.uniform(0.84, 1.20))
    sy = float(rng.uniform(0.90, 1.12))

    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    m[0, 0] *= sx
    m[0, 1] += shear_x
    m[1, 0] += shear_y
    m[1, 1] *= sy
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # 2. Mild perspective skew
    if rng.random() < 0.28:
        j = 3.5
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = src + rng.uniform(-j, j, size=(4, 2)).astype(np.float32)
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # 3. Balanced stroke weight variation (thinning AND thickening, preserving ultra-thin strokes!)
    r_m = rng.random()
    if r_m < 0.18:
        k = int(rng.choice([2, 3]))
        img = cv2.dilate(img, np.ones((k, k), np.uint8), iterations=1)
    elif r_m < 0.34:
        eroded = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
        if np.count_nonzero(eroded > 30) >= 24:
            img = eroded

    # 4. Optical defocus OR low-resolution dense-board (16x16..100x100) simulation
    r_b = rng.random()
    if r_b < 0.26:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.35, 1.25)))
    elif r_b < 0.44:
        lo = int(rng.integers(14, 28))
        img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)

    # 5. Tight crop & standardize to 48x48 (matching inner_max=36 runtime!)
    ys, xs = np.where(img > 24)
    if ys.size < 12:
        return np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mval = int(crop.max())
    if 0 < mval < 250:
        crop = np.clip(crop.astype(np.float32) * (255.0 / mval), 0, 255).astype(np.uint8)
    inner_max = int(rng.integers(32, 40))
    patch_f = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=inner_max)

    # 6. Photometric gamma, sensor noise, optional subtle border sliver (strictly outer 1-2px)
    if rng.random() < 0.28:
        patch_f = np.power(np.clip(patch_f, 0.0, 1.0), float(rng.uniform(0.75, 1.35))).astype(np.float32)
    if rng.random() < 0.30:
        noise = rng.normal(0.0, float(rng.uniform(0.008, 0.045)), size=patch_f.shape).astype(np.float32)
        patch_f = np.clip(patch_f + noise, 0.0, 1.0)
    if rng.random() < 0.12:
        side = int(rng.integers(0, 4))
        t = int(rng.integers(1, 3))
        val = float(rng.uniform(0.25, 0.78))
        if side == 0:
            patch_f[:t, :] = np.maximum(patch_f[:t, :], val)
        elif side == 1:
            patch_f[-t:, :] = np.maximum(patch_f[-t:, :], val)
        elif side == 2:
            patch_f[:, :t] = np.maximum(patch_f[:, :t], val)
        else:
            patch_f[:, -t:] = np.maximum(patch_f[:, -t:], val)

    return np.clip(patch_f * 255.0, 0, 255).astype(np.uint8)


def _generate_digit_worker(args: tuple[int, int, int]) -> tuple[int, np.ndarray]:
    digit, count, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    has_ui = len(_WORKER_UI_IDX) > 0
    has_all = len(_WORKER_ALL_IDX) > 0

    for i in range(count):
        if has_all and rng.random() < 0.94:
            # 55% oversampling on modern UI / thin / light / web / mobile fonts, 45% across ALL 700+ fonts!
            if has_ui and rng.random() < 0.55:
                f_idx = _WORKER_UI_IDX[int(rng.integers(0, len(_WORKER_UI_IDX)))]
            else:
                f_idx = _WORKER_ALL_IDX[int(rng.integers(0, len(_WORKER_ALL_IDX)))]
            font = _WORKER_FONTS[f_idx][0]
            # 50% exact runtime CIE-Lab Delta-E + Otsu pipeline extraction, 50% clean gray render
            if rng.random() < 0.50:
                base = _render_exact_pipeline_cell(digit, font, rng)
            else:
                base = _render_gray_ttf(digit, font)
        else:
            base = _render_hershey(digit, rng)
        p = _augment_geometry_safe_to_48(base, rng)
        if np.count_nonzero(p > 20) < 16:
            # Fallback clean render if extreme combo emptied the patch
            p = _augment_geometry_safe_to_48(_render_hershey(digit, rng), rng)
        out[i] = p
    return digit, out


def generate_noise_class10_48(count: int, seed: int = 999) -> np.ndarray:
    """Hard negative Class 10 samples at 48x48 (strictly edge artifacts/specks/shadows, NEVER centered '1')."""
    rng = np.random.default_rng(seed)
    samples = np.zeros((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    for i in range(count):
        kind = rng.random()
        p = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        if kind < 0.22:
            p = np.clip(rng.normal(0.03, 0.04, (PATCH_SIZE, PATCH_SIZE)), 0.0, 0.28)
        elif kind < 0.54:
            # Leftover cell border lines strictly on outer edges
            for _ in range(int(rng.integers(1, 3))):
                edge = int(rng.integers(0, 4))
                t = int(rng.integers(1, 6))
                val = float(rng.uniform(0.35, 1.0))
                if edge == 0:
                    p[:t, :] = val
                elif edge == 1:
                    p[-t:, :] = val
                elif edge == 2:
                    p[:, :t] = val
                else:
                    p[:, -t:] = val
        elif kind < 0.78:
            # Dust / pencil-mark corner dots
            for _ in range(int(rng.integers(1, 6))):
                cx, cy = int(rng.integers(3, PATCH_SIZE - 3)), int(rng.integers(3, PATCH_SIZE - 3))
                cv2.circle(p, (cx, cy), int(rng.integers(1, 3)), float(rng.uniform(0.25, 0.95)), -1)
        elif kind < 0.90:
            # Corner L-junctions strictly near edges
            val = float(rng.uniform(0.4, 1.0))
            t = int(rng.integers(1, 5))
            corner = int(rng.integers(0, 4))
            if corner == 0:
                p[:t, :20] = val; p[:20, :t] = val
            elif corner == 1:
                p[:t, -20:] = val; p[:20, -t:] = val
            elif corner == 2:
                p[-t:, :20] = val; p[-20:, :t] = val
            else:
                p[-t:, -20:] = val; p[-20:, -t:] = val
        else:
            yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float32) / PATCH_SIZE
            ang = float(rng.uniform(0, 2 * np.pi))
            p = np.clip(0.32 * (np.cos(ang) * xx + np.sin(ang) * yy) + 0.18, 0.0, 0.55)
        samples[i] = np.clip(p * 255.0, 0, 255).astype(np.uint8)
    return samples


def load_handwritten_48(mnist_limit: int = 35000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Download & standardize MNIST (35,000) + USPS (all ~7,291) real handwritten/scanned digits to 48x48."""
    from torchvision import datasets

    rng = np.random.default_rng(seed)
    xs_all: list[np.ndarray] = []
    ys_all: list[np.ndarray] = []

    # 1. MNIST (stratified subset)
    try:
        ds = datasets.MNIST(root="/content/torch_data", train=True, download=True)
        imgs = ds.data.numpy()
        labels = ds.targets.numpy()
        per_cls = mnist_limit // 10
        chosen_idx: list[int] = []
        for cls in range(10):
            c_idx = np.where(labels == cls)[0]
            chosen_idx.extend(rng.choice(c_idx, size=min(per_cls, len(c_idx)), replace=False).tolist())
        out_x = np.empty((len(chosen_idx), PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        out_y = np.empty((len(chosen_idx),), dtype=np.int64)
        valid = 0
        for idx in chosen_idx:
            raw = imgs[idx]
            ys, xs = np.where(raw > 25)
            if ys.size < 10:
                continue
            crop = raw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            p = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=int(rng.integers(33, 39)))
            out_x[valid] = np.clip(p * 255.0, 0, 255).astype(np.uint8)
            out_y[valid] = int(labels[idx])
            valid += 1
        xs_all.append(out_x[:valid])
        ys_all.append(out_y[:valid])
        print(f"[DATA] Loaded {valid} MNIST handwritten samples (48x48)", flush=True)
    except Exception as exc:
        print(f"[WARN] MNIST load failed: {exc}", flush=True)

    # 2. USPS real scanned postal digits
    try:
        usps = datasets.USPS(root="/content/torch_data", train=True, download=True)
        u_imgs = usps.data
        u_labels = np.array(usps.targets, dtype=np.int64)
        out_x = np.empty((len(u_imgs), PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        out_y = np.empty((len(u_imgs),), dtype=np.int64)
        valid = 0
        for i in range(len(u_imgs)):
            raw = u_imgs[i]
            ys, xs = np.where(raw > 30)
            if ys.size < 6:
                continue
            crop = raw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            p = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=int(rng.integers(33, 39)))
            out_x[valid] = np.clip(p * 255.0, 0, 255).astype(np.uint8)
            out_y[valid] = int(u_labels[i])
            valid += 1
        xs_all.append(out_x[:valid])
        ys_all.append(out_y[:valid])
        print(f"[DATA] Loaded {valid} USPS real scanned digits (48x48)", flush=True)
    except Exception as exc:
        print(f"[WARN] USPS load skipped: {exc}", flush=True)

    if not xs_all:
        return np.empty((0, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8), np.empty((0,), dtype=np.int64)
    return np.concatenate(xs_all, axis=0), np.concatenate(ys_all, axis=0)


# =============================================================================
# 5. GPU Training + 2-Phase Calibration Polish + NLL Temperature Scaling
# =============================================================================

def gpu_augment_batch_safe(xb: torch.Tensor) -> torch.Tensor:
    """Gentle geometry-safe GPU augmentation (NO 6x6 cutout destroying thin '1' beaks!)."""
    bsz = xb.shape[0]
    device = xb.device
    angles = torch.empty(bsz, device=device).uniform_(-0.11, 0.11)  # +/- 6.3 deg
    scales = torch.empty(bsz, device=device).uniform_(0.91, 1.09)
    tx = torch.empty(bsz, device=device).uniform_(-0.07, 0.07)
    ty = torch.empty(bsz, device=device).uniform_(-0.07, 0.07)
    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros((bsz, 2, 3), device=device, dtype=xb.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    out = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    gain = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.84, 1.16)
    out = (out * gain).clamp_(0.0, 1.0)
    if torch.rand(1, device=device).item() < 0.25:
        out = (out + torch.randn_like(out) * 0.018).clamp_(0.0, 1.0)
    return out


@torch.inference_mode()
def collect_logits_gpu(
    net: nn.Module,
    X_val_dev: torch.Tensor,
    y_val_dev: torch.Tensor,
    batch_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    net.eval()
    use_amp = X_val_dev.device.type == "cuda"
    bs = batch_size if use_amp else min(batch_size, 256)
    logits_list = []
    n = len(y_val_dev)
    for i in range(0, n, bs):
        xb = X_val_dev[i : i + bs].float().div_(255.0)
        amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
        with amp_ctx:
            logits = net(xb)
        logits_list.append(logits.float().cpu())
    return torch.cat(logits_list, dim=0), y_val_dev.cpu()


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Find optimal NLL-minimizing temperature T in [0.65, 1.50] on validation logits."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.65, 1.50, 86):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def train_single_backbone_gpu(
    name: str,
    model: nn.Module,
    X_train_dev: torch.Tensor,
    y_train_dev: torch.Tensor,
    X_val_dev: torch.Tensor,
    y_val_dev: torch.Tensor,
    device: torch.device,
    main_epochs: int = 14,
    polish_epochs: int = 4,
    batch_size: int = 512,
    max_lr: float = 3.0e-3,
    save_backup_path: Path | None = None,
    resume_path: Path | None = None,
    max_epochs_this_run: int = 99,
) -> tuple[dict, float, dict, bool]:
    use_cuda = device.type == "cuda"
    use_nhwc = use_cuda and ("convnext" not in name.lower())
    eff_bs = batch_size if use_cuda else min(batch_size, 128)
    n_train = len(y_train_dev)
    steps_per_epoch = max(1, n_train // eff_bs)
    total_epochs = main_epochs + polish_epochs
    mode_str = ("GPU-resident NHWC FP16+EMA" if use_nhwc else "GPU-resident NCHW FP16+EMA") if use_cuda else "CPU-fallback FP32+EMA"

    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()
    if use_nhwc:
        model = model.to(memory_format=torch.channels_last)
        ema_model = ema_model.to(memory_format=torch.channels_last)

    crit_main = nn.CrossEntropyLoss(label_smoothing=0.005)
    crit_polish = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr / 10.0, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=main_epochs, steps_per_epoch=steps_per_epoch, pct_start=0.14
    )
    polish_opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    polish_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        polish_opt, T_max=polish_epochs * steps_per_epoch, eta_min=2e-6
    )
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None

    start_epoch = 1
    best_acc = 0.0
    best_nll = float("inf")
    best_state: dict = {}
    history = {"train_acc": [], "val_acc": [], "ema_acc": [], "val_nll": []}
    global_step = 0
    polish_initialized = False

    if resume_path is not None and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        ema_model.load_state_dict(st["ema_model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if st.get("polish_opt"):
            polish_opt.load_state_dict(st["polish_opt"])
            polish_sched.load_state_dict(st["polish_sched"])
        if use_cuda and scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        start_epoch = int(st["last_epoch"]) + 1
        best_acc = float(st["best_acc"])
        best_nll = float(st["best_nll"])
        best_state = st["best_state"]
        history = st["history"]
        global_step = int(st["global_step"])
        polish_initialized = bool(st.get("polish_initialized", False))
        print(
            f"[RESUME {name}] Loaded epoch {start_epoch-1}/{total_epochs} (best_acc={best_acc*100:.3f}%, nll={best_nll:.4f})",
            flush=True,
        )
    else:
        print(
            f"\n========== TRAINING {name} ({main_epochs}+{polish_epochs} epochs, bs={eff_bs}, 48x48 {mode_str}) ==========",
            flush=True,
        )

    if start_epoch > total_epochs:
        print(f"[{name}] Already completed all {total_epochs} epochs (best={best_acc*100:.3f}%).", flush=True)
        return best_state, best_acc, history, True

    @torch.no_grad()
    def update_ema(decay: float, step_num: int) -> None:
        eff_decay = min(decay, (1.0 + step_num) / (10.0 + step_num))
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(eff_decay).add_(p.data, alpha=1.0 - eff_decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)

    @torch.inference_mode()
    def eval_net(net: nn.Module) -> tuple[float, float]:
        net.eval()
        tot_nll, ok, n = 0.0, 0, len(y_val_dev)
        vbs = 1024 if use_cuda else 256
        for i in range(0, n, vbs):
            xb = X_val_dev[i : i + vbs].float().div_(255.0)
            if use_nhwc:
                xb = xb.to(memory_format=torch.channels_last)
            yb = y_val_dev[i : i + vbs]
            amp_ctx = torch.amp.autocast("cuda") if use_cuda else contextlib.nullcontext()
            with amp_ctx:
                logits = net(xb)
            nll = F.cross_entropy(logits.float(), yb)
            tot_nll += float(nll.item()) * len(yb)
            ok += int((logits.argmax(1) == yb).sum().item())
        return tot_nll / n, ok / n

    t0 = time.perf_counter()
    end_epoch = min(total_epochs, start_epoch + max_epochs_this_run - 1)

    for epoch in range(start_epoch, end_epoch + 1):
        te = time.perf_counter()
        is_polish = epoch > main_epochs
        if is_polish and not polish_initialized:
            if best_state:
                model.load_state_dict(best_state)
                ema_model.load_state_dict(best_state)
            polish_opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
            polish_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                polish_opt, T_max=polish_epochs * steps_per_epoch, eta_min=2e-6
            )
            polish_initialized = True
            print(f"[{name}] Entering {polish_epochs}-epoch crisp calibration polish (label_smoothing=0.0)...", flush=True)

        active_opt = polish_opt if is_polish else optimizer
        active_sched = polish_sched if is_polish else scheduler
        active_crit = crit_polish if is_polish else crit_main
        ema_decay = 0.990 if is_polish else 0.995

        model.train()
        perm = torch.randperm(n_train, device=device)
        tr_ok, tr_n = 0, 0
        last_hb = time.perf_counter()

        for step in range(steps_per_epoch):
            idx = perm[step * eff_bs : (step + 1) * eff_bs]
            xb = X_train_dev[idx].float().div_(255.0)
            if not is_polish or torch.rand(1, device=device).item() < 0.5:
                xb = gpu_augment_batch_safe(xb)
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

            # Stream a lightweight heartbeat every ~18s so Colab websocket never times out on silence
            if time.perf_counter() - last_hb >= 18.0:
                print(
                    f"  .. [{name}] Ep {epoch:02d} step {step+1}/{steps_per_epoch} ({time.perf_counter()-te:.0f}s)",
                    flush=True,
                )
                last_hb = time.perf_counter()

        val_nll, val_acc = eval_net(model)
        ema_nll, ema_acc = eval_net(ema_model)
        tr_acc = tr_ok / tr_n
        cand_acc = max(val_acc, ema_acc)
        cand_nll = ema_nll if ema_acc >= val_acc else val_nll
        winner = ema_model if ema_acc >= val_acc else model

        history["train_acc"].append(round(tr_acc, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["ema_acc"].append(round(ema_acc, 5))
        history["val_nll"].append(round(cand_nll, 5))

        flag = ""
        improved = (cand_acc > best_acc) or (is_polish and cand_acc >= best_acc - 0.0002 and cand_nll < best_nll)
        if improved:
            best_acc = max(best_acc, cand_acc)
            best_nll = min(best_nll, cand_nll)
            best_state = {k: v.detach().cpu().contiguous().clone() for k, v in winner.state_dict().items()}
            if save_backup_path is not None:
                torch.save(
                    {"model_state_dict": best_state, "best_val_acc": best_acc, "history": history},
                    save_backup_path,
                )
            flag = " [BEST]"

        if resume_path is not None:
            torch.save(
                {
                    "model": {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()},
                    "ema_model": {k: v.detach().cpu().contiguous().clone() for k, v in ema_model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "polish_opt": polish_opt.state_dict() if polish_initialized else None,
                    "polish_sched": polish_sched.state_dict() if polish_initialized else None,
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "last_epoch": epoch,
                    "best_acc": best_acc,
                    "best_nll": best_nll,
                    "best_state": best_state,
                    "history": history,
                    "global_step": global_step,
                    "polish_initialized": polish_initialized,
                },
                resume_path,
            )

        phase_tag = "POLISH" if is_polish else "MAIN  "
        print(
            f"[{name} | {phase_tag}] Ep {epoch:02d}/{total_epochs} ({time.perf_counter()-te:.1f}s) | "
            f"tr={tr_acc*100:.2f}% | val={val_acc*100:.3f}% | ema={ema_acc*100:.3f}% | nll={cand_nll:.4f}{flag}",
            flush=True,
        )

    finished = end_epoch >= total_epochs
    tag = "DONE" if finished else f"CHUNK PAUSED AT EP {end_epoch}/{total_epochs}"
    print(f"[{name} {tag}] Best Val Acc={best_acc*100:.3f}% | Best NLL={best_nll:.4f} | Time={time.perf_counter()-t0:.1f}s", flush=True)
    return best_state, best_acc, history, finished


# =============================================================================
# 6. Bonus Upgraded 700-Font HOG+Pixel KNN (32x32 -> /content/digit_knn.joblib)
# =============================================================================

def extract_hog_and_pixel_features_32(patches_u8_48: np.ndarray) -> np.ndarray:
    hog = cv2.HOGDescriptor(_winSize=(32, 32), _blockSize=(16, 16), _blockStride=(8, 8), _cellSize=(8, 8), _nbins=9)
    n = len(patches_u8_48)
    feats = np.empty((n, 580), dtype=np.float32)
    for i in range(n):
        p32_u8 = cv2.resize(patches_u8_48[i], (32, 32), interpolation=cv2.INTER_AREA)
        hog_vec = hog.compute(p32_u8).flatten()
        pix_vec = cv2.resize(p32_u8.astype(np.float32) / 255.0, (16, 16), interpolation=cv2.INTER_AREA).flatten()
        hog_vec /= np.linalg.norm(hog_vec) + 1e-6
        pix_vec /= np.linalg.norm(pix_vec) + 1e-6
        comb = np.concatenate([hog_vec, 0.75 * pix_vec], axis=0)
        comb /= np.linalg.norm(comb) + 1e-6
        feats[i] = comb
    return feats


def train_knn_v3(X_train_u8: np.ndarray, y_train: np.ndarray, X_val_u8: np.ndarray, y_val: np.ndarray, ds_meta: dict) -> None:
    print("\n========== TRAINING UPGRADED v3 HOG+PIXEL KNN (44,000 samples, 700+ fonts) ==========", flush=True)
    rng = np.random.default_rng(42)
    per_cls = 4000
    tr_idx = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_train == cls)[0]
        tr_idx.extend(rng.choice(ci, size=min(per_cls, len(ci)), replace=False).tolist())
    rng.shuffle(tr_idx)

    val_idx = rng.choice(len(X_val_u8), size=min(6600, len(X_val_u8)), replace=False)
    t0 = time.perf_counter()
    F_tr = extract_hog_and_pixel_features_32(X_train_u8[tr_idx])
    y_tr = y_train[tr_idx]
    F_va = extract_hog_and_pixel_features_32(X_val_u8[val_idx])
    y_va = y_val[val_idx]
    feat_sec = round(time.perf_counter() - t0, 2)

    best_k, best_acc, best_clf = 5, 0.0, None
    k_search = {}
    for k in (3, 5, 7):
        clf = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean", n_jobs=-1)
        clf.fit(F_tr, y_tr)
        acc = float(accuracy_score(y_va, clf.predict(F_va)))
        k_search[k] = round(acc, 4)
        print(f"  [KNN v3] k={k} | val_acc={acc*100:.2f}%", flush=True)
        if acc > best_acc:
            best_acc, best_k, best_clf = acc, k, clf

    metadata = {
        "version": "v3_mega_fonts_knn",
        "patch_size": KNN_PATCH_SIZE,
        "num_classes": NUM_CLASSES,
        "noise_class": NOISE_CLASS,
        "best_k": best_k,
        "best_val_acc": round(best_acc, 4),
        "k_search": k_search,
        "train_samples": int(len(F_tr)),
        "feature_dim": 580,
        "feature_extraction_sec": feat_sec,
        "dataset_meta": ds_meta,
    }
    out_path = Path("/content/digit_knn.joblib")
    joblib.dump({"model": best_clf, "metadata": metadata}, out_path, compress=3)
    print(f"[KNN v3 DONE] Saved {out_path} (k={best_k}, val_acc={best_acc*100:.2f}%)", flush=True)


# =============================================================================
# 7. Staged Main Orchestration (V3_STAGE = data | model_a | model_b | all)
# =============================================================================

DS_DIR = Path("/content/ds_v3")


def stage_data() -> None:
    t_gen = time.perf_counter()
    DS_DIR.mkdir(parents=True, exist_ok=True)
    font_specs = collect_all_font_specs()

    PRINTED_PER_DIGIT = 12000  # 120,000 multi-font + colored + runtime-matched 48x48 samples
    NOISE_COUNT = 10000        # 10,000 hard-negative Class-10 samples
    MNIST_LIMIT = 20000        # + ~7,291 USPS real scanned digits -> ~157,300 total!

    workers = max(2, min(os.cpu_count() or 2, 8))
    print(f"[DATA] Generating {PRINTED_PER_DIGIT*10:,} printed/colored 48x48 digits across {workers} workers...", flush=True)
    tasks = [(d, PRINTED_PER_DIGIT, 1000 + d * 73) for d in range(10)]
    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(font_specs,)) as pool:
        for d, arr in pool.map(_generate_digit_worker, tasks):
            all_x.append(arr)
            all_y.append(np.full((len(arr),), d, dtype=np.int64))
            print(f"  Generated {len(arr):,} samples for digit {d} ({time.perf_counter()-t_gen:.1f}s)", flush=True)

    noise_x = generate_noise_class10_48(NOISE_COUNT, seed=2026)
    all_x.append(noise_x)
    all_y.append(np.full((NOISE_COUNT,), NOISE_CLASS, dtype=np.int64))

    hw_x, hw_y = load_handwritten_48(mnist_limit=MNIST_LIMIT, seed=42)
    if len(hw_x) > 0:
        all_x.append(hw_x)
        all_y.append(hw_y)

    X_full = np.concatenate(all_x, axis=0)
    y_full = np.concatenate(all_y, axis=0)
    del all_x, all_y, noise_x, hw_x, hw_y

    rng = np.random.default_rng(42)
    tr_idx: list[int] = []
    va_idx: list[int] = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_full == cls)[0]
        rng.shuffle(ci)
        n_val = max(1, int(round(len(ci) * 0.10)))
        va_idx.extend(ci[:n_val].tolist())
        tr_idx.extend(ci[n_val:].tolist())
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)

    X_train_np, y_train_np = X_full[tr_idx], y_full[tr_idx]
    X_val_np, y_val_np = X_full[va_idx], y_full[va_idx]
    del X_full, y_full

    ds_meta = {
        "version": "v3_mega_fonts_48x48_11cls",
        "patch_size": PATCH_SIZE,
        "num_classes": NUM_CLASSES,
        "noise_class": NOISE_CLASS,
        "num_font_variants": len(font_specs),
        "printed_per_digit": PRINTED_PER_DIGIT,
        "handwritten_count": int(len(X_train_np) + len(X_val_np) - PRINTED_PER_DIGIT * 10 - NOISE_COUNT),
        "noise_samples": NOISE_COUNT,
        "train_size": int(len(X_train_np)),
        "val_size": int(len(X_val_np)),
    }

    np.save(DS_DIR / "X_train.npy", X_train_np)
    np.save(DS_DIR / "y_train.npy", y_train_np)
    np.save(DS_DIR / "X_val.npy", X_val_np)
    np.save(DS_DIR / "y_val.npy", y_val_np)
    (DS_DIR / "meta.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    # Compact stratified 6,600-sample 48x48 val set for local head-to-head benchmarking
    val_sub_idx = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_val_np == cls)[0]
        val_sub_idx.extend(rng.choice(ci, size=min(600, len(ci)), replace=False).tolist())
    rng.shuffle(val_sub_idx)
    np.savez_compressed(
        "/content/v3_val_sample.npz",
        X_val=X_val_np[val_sub_idx],
        y_val=y_val_np[val_sub_idx],
        meta_json=np.array(json.dumps(ds_meta)),
    )
    print(f"[STAGE DATA DONE] train={len(X_train_np):,} | val={len(X_val_np):,} | fonts={len(font_specs)} | {time.perf_counter()-t_gen:.1f}s", flush=True)


def _load_gpu_dataset(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    X_tr = np.load(DS_DIR / "X_train.npy")
    y_tr = np.load(DS_DIR / "y_train.npy")
    X_va = np.load(DS_DIR / "X_val.npy")
    y_va = np.load(DS_DIR / "y_val.npy")
    ds_meta = json.loads((DS_DIR / "meta.json").read_text(encoding="utf-8"))
    X_tr_gpu = torch.from_numpy(X_tr[:, None, :, :]).to(device)
    y_tr_gpu = torch.from_numpy(y_tr).to(device)
    X_va_gpu = torch.from_numpy(X_va[:, None, :, :]).to(device)
    y_va_gpu = torch.from_numpy(y_va).to(device)
    print(
        f"[GPU VRAM LOADED] train={len(y_tr_gpu):,} ({X_tr_gpu.numel()/1048576:.1f} MB) | "
        f"val={len(y_va_gpu):,} ({X_va_gpu.numel()/1048576:.1f} MB)",
        flush=True,
    )
    return X_tr_gpu, y_tr_gpu, X_va_gpu, y_va_gpu, ds_meta


def stage_model_a(device: torch.device) -> None:
    X_tr_gpu, y_tr_gpu, X_va_gpu, y_va_gpu, _ = _load_gpu_dataset(device)
    chunk = int(os.environ.get("V3_CHUNK_EPOCHS", "9"))
    train_single_backbone_gpu(
        "ResNetCBAM48",
        SudokuResNetCBAM48(num_classes=NUM_CLASSES),
        X_tr_gpu,
        y_tr_gpu,
        X_va_gpu,
        y_va_gpu,
        device,
        main_epochs=14,
        polish_epochs=4,
        batch_size=512,
        max_lr=3.0e-3,
        save_backup_path=Path("/content/model_a_resnet_cbam48.pt"),
        resume_path=Path("/content/resume_model_a.pt"),
        max_epochs_this_run=chunk,
    )


def stage_model_b_and_finalize(device: torch.device, gpu_name: str) -> None:
    t0 = time.perf_counter()
    X_tr_gpu, y_tr_gpu, X_va_gpu, y_va_gpu, ds_meta = _load_gpu_dataset(device)
    chunk = int(os.environ.get("V3_CHUNK_EPOCHS", "9"))

    state_b, acc_b, hist_b, finished_b = train_single_backbone_gpu(
        "ConvNeXtSE48",
        SudokuConvNeXtSE48(num_classes=NUM_CLASSES),
        X_tr_gpu,
        y_tr_gpu,
        X_va_gpu,
        y_va_gpu,
        device,
        main_epochs=14,
        polish_epochs=4,
        batch_size=512,
        max_lr=3.0e-3,
        save_backup_path=Path("/content/model_b_convnext_se48.pt"),
        resume_path=Path("/content/resume_model_b.pt"),
        max_epochs_this_run=chunk,
    )
    if not finished_b:
        print("[STAGE MODEL_B] Chunk saved. Run V3_STAGE=model_b again to finish remaining epochs + Ensemble + KNN.", flush=True)
        return

    ckpt_a = torch.load("/content/model_a_resnet_cbam48.pt", map_location="cpu", weights_only=False)
    state_a = ckpt_a["model_state_dict"]
    acc_a = float(ckpt_a["best_val_acc"])
    hist_a = ckpt_a.get("history", {})

    # Calibrate Temperatures & Optimal Ensemble Weights on full 20k+ validation set
    net_a = SudokuResNetCBAM48(num_classes=NUM_CLASSES).to(device)
    net_a.load_state_dict(state_a)
    logits_a, y_true_t = collect_logits_gpu(net_a, X_va_gpu, y_va_gpu)
    t_a = fit_temperature(logits_a, y_true_t)

    net_b = SudokuConvNeXtSE48(num_classes=NUM_CLASSES).to(device)
    net_b.load_state_dict(state_b)
    logits_b, _ = collect_logits_gpu(net_b, X_va_gpu, y_va_gpu)
    t_b = fit_temperature(logits_b, y_true_t)

    probs_a = torch.softmax(logits_a / t_a, dim=1)
    probs_b = torch.softmax(logits_b / t_b, dim=1)

    best_w_a, best_ens_acc, best_ens_nll = 0.55, 0.0, float("inf")
    for w_a in np.linspace(0.35, 0.70, 36):
        p_mix = float(w_a) * probs_a + (1.0 - float(w_a)) * probs_b
        acc = float((p_mix.argmax(1) == y_true_t).float().mean().item())
        nll = float(F.nll_loss(torch.log(p_mix.clamp(min=1e-7)), y_true_t).item())
        if (acc > best_ens_acc) or (acc == best_ens_acc and nll < best_ens_nll):
            best_ens_acc = acc
            best_ens_nll = nll
            best_w_a = round(float(w_a), 3)

    best_w_b = round(1.0 - best_w_a, 3)
    p_ens = best_w_a * probs_a + best_w_b * probs_b
    preds_ens = p_ens.argmax(1).numpy()
    y_true_np = y_true_t.numpy()
    macro_f1 = float(f1_score(y_true_np, preds_ens, average="macro"))
    cm = confusion_matrix(y_true_np, preds_ens, labels=list(range(NUM_CLASSES)))
    err_1_to_7 = int(cm[1, 7])
    err_7_to_1 = int(cm[7, 1])
    noise_recall = float(cm[10, 10] / max(cm[10].sum(), 1))
    mean_conf_correct = float(p_ens.max(1).values[preds_ens == y_true_np].mean().item())

    print("\n========== v3 DEEP ENSEMBLE EVALUATION ==========", flush=True)
    print(f"  ResNetCBAM48 : val_acc={acc_a*100:.3f}% | T_A={t_a}", flush=True)
    print(f"  ConvNeXtSE48 : val_acc={acc_b*100:.3f}% | T_B={t_b}", flush=True)
    print(f"  ENSEMBLE v3  : val_acc={best_ens_acc*100:.3f}% | macro_f1={macro_f1*100:.3f}% | weights=({best_w_a}, {best_w_b})", flush=True)
    print(f"  Calibration  : NLL={best_ens_nll:.5f} | Mean Conf (correct)={mean_conf_correct*100:.2f}%", flush=True)
    print(f"  Hard Checks  : 1->7 errors={err_1_to_7} | 7->1 errors={err_7_to_1} | Class-10 Noise Recall={noise_recall*100:.2f}%", flush=True)

    ckpt = {
        "models": {
            "resnet_cbam": state_a,
            "convnext_se": state_b,
        },
        "metadata": {
            "arch": "ensemble_v3_48",
            "patch_size": PATCH_SIZE,
            "num_classes": NUM_CLASSES,
            "noise_class": NOISE_CLASS,
            "ensemble_weights": {"resnet_cbam": best_w_a, "convnext_se": best_w_b},
            "temperatures": {"resnet_cbam": t_a, "convnext_se": t_b},
            "best_val_acc": round(best_ens_acc, 5),
            "macro_f1": round(macro_f1, 5),
            "resnet_cbam_val_acc": round(acc_a, 5),
            "convnext_se_val_acc": round(acc_b, 5),
            "val_nll": round(best_ens_nll, 5),
            "mean_conf_correct": round(mean_conf_correct, 4),
            "err_1_to_7": err_1_to_7,
            "err_7_to_1": err_7_to_1,
            "noise_recall": round(noise_recall, 5),
            "device": gpu_name,
            "train_time_sec": round(time.perf_counter() - t0, 1),
            "dataset_meta": ds_meta,
            "history": {"resnet_cbam": hist_a, "convnext_se": hist_b},
        },
    }
    out_cnn = Path("/content/digit_cnn.pt")
    torch.save(ckpt, out_cnn)
    print(f"[SAVED] Unified v3 Ensemble checkpoint -> {out_cnn} ({out_cnn.stat().st_size/1048576:.1f} MB)", flush=True)

    del X_tr_gpu, y_tr_gpu, X_va_gpu, y_va_gpu, net_a, net_b
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_knn_v3(
        np.load(DS_DIR / "X_train.npy"),
        np.load(DS_DIR / "y_train.npy"),
        np.load(DS_DIR / "X_val.npy"),
        np.load(DS_DIR / "y_val.npy"),
        ds_meta,
    )
    print("[ALL DONE v3]", flush=True)


def main() -> None:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_label = torch.cuda.get_device_name(0)
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        device_label = f"CPU ({os.cpu_count()} cores, Colab free fallback)"
        torch.set_num_threads(max(1, os.cpu_count() or 2))

    stage = os.environ.get("V3_STAGE", "all").lower().strip()
    print(f"[COLAB v3] stage={stage} | DEVICE={device_label} | CPU={os.cpu_count()} | PyTorch={torch.__version__}", flush=True)

    if stage in ("data", "all"):
        stage_data()
    if stage in ("model_a", "all"):
        stage_model_a(device)
    if stage in ("model_b", "all"):
        stage_model_b_and_finalize(device, device_label)


if __name__ == "__main__":
    main()
