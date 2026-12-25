"""
Self-Contained Universal Sudoku OCR v4 Trainer — Handwriting + Phone-Camera + 660-Font Boost
(Runs 100% on Google Colab GPU T4 VM with automatic Colab CPU fallback!):

Upgrades v3 -> v4 by fine-tuning directly from the converged v3 Deep Ensemble (ResNetCBAM48 + ConvNeXtSE48):
- 4.6x MORE real handwritten digits:
  * ALL 60,000 MNIST (train=True)
  * ALL 7,291 USPS postal digits (train=True)
  * 50,000 EMNIST Digits (split='digits', train=True, explicitly transposed upright & auto-verified!)
    (Graceful fallback if EMNIST mirror is down: extra augmented MNIST+USPS + Google handwriting fonts!)
  * +4,000 dedicated straight/slanted stylus & pencil '1' strokes ('|', '/', '\\', subtle hook)
- Realistic Handwriting / Stylus / Pencil Augmentations:
  * Stroke thinning (erosion -> 1-2px thin tablet stylus & sharp pencil strokes!)
  * Stronger slant/rotation (+/-14 deg, shear +/-0.16, aspect stretch 0.72..1.25)
  * Faint pencil contrast + paper grain noise + phone-camera defocus/downscale + stray neighbor edge ink
- Retains 80,000 660-font printed + CIE-Lab Delta-E + thin-UI-font samples (zero forgetting on Sudoku.com!)
- Adds 14,000 Class-10 hard negatives including faint erased-pencil ghosts, grid edges, shadows & dust
- Evaluates on BOTH mixed v4 validation AND 100% untouched MNIST Test (10,000) + USPS Test (2,007)!
- Outputs: /content/digit_cnn.pt (arch='ensemble_v3_48', version='v4_handwritten_boost'),
           /content/digit_knn.joblib, and /content/v4_val_sample.npz.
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

# Google Fonts including EXTRA real-handwriting families + core modern thin UI fonts
GOOGLE_FONT_URLS: dict[str, str] = {
    # Modern UI Variable Fonts (weights 150..800)
    "SourceSans3-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/sourcesans3/SourceSans3%5Bwght%5D.ttf",
    "Inter-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
    "Roboto-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/Roboto%5Bwdth%2Cwght%5D.ttf",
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
    "NotoSans-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/notosans/NotoSans%5Bwdth%2Cwght%5D.ttf",
    "NotoSerif-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/notoserif/NotoSerif%5Bwdth%2Cwght%5D.ttf",
    "JetBrainsMono-VF.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",
    "Poppins-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Light.ttf",
    "Poppins-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Regular.ttf",
    "Poppins-Bold.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Bold.ttf",
    "Lato-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Light.ttf",
    "Lato-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/lato/Lato-Regular.ttf",
    "IBMPlexSans-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Light.ttf",
    "IBMPlexSans-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/ibmplexsans/IBMPlexSans-Regular.ttf",
    "FiraSans-Light.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Light.ttf",
    "FiraSans-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/firasans/FiraSans-Regular.ttf",
    # Authentic Handwriting / Stylus / Pencil Google Fonts!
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
    "HomemadeApple-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/apache/homemadeapple/HomemadeApple-Regular.ttf",
    "GloriaHallelujah-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/gloriahallelujah/GloriaHallelujah-Regular.ttf",
    "GoChiHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/gochihand/GochiHand-Regular.ttf",
    "JustAnotherHand-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/justanotherhand/JustAnotherHand-Regular.ttf",
    "NothingYouCouldDo-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/nothingyoucoulddo/NothingYouCouldDo-Regular.ttf",
    "CoveredByYourGrace-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/coveredbyyourgrace/CoveredByYourGrace-Regular.ttf",
    "ShortStack-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/shortstack/ShortStack-Regular.ttf",
}

HERSHEY_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
]

MODERN_UI_KEYWORDS = (
    "source", "inter", "roboto", "opensans", "lato", "montserrat", "poppins",
    "nunito", "worksans", "jakarta", "dmsans", "rubik", "raleway", "quicksand",
    "outfit", "notosans", "ubuntu", "segoe", "calibri", "arial", "bahnschrift",
    "light", "thin", "dejavusans", "liberation", "ibmplex", "firasans",
)

HANDWRITING_FONT_KEYWORDS = (
    "caveat", "patrick", "kalam", "indieflower", "architects", "shadows",
    "reenie", "comingsoon", "handlee", "neucha", "nanumpen", "homemade",
    "gloria", "gochi", "justanother", "nothingyou", "coveredby", "shortstack",
    "inkfree", "segoepr", "segoesc", "comic", "mvboli", "bradhitc", "kristen",
    "gabriola", "pristina", "script", "hand",
)


# =============================================================================
# 1. Exact Runtime Preprocessing Helpers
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
# 2. Exact v3/v4 Dual-Backbone Architectures (100% Matched to core/digit_models.py)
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
        self.stage1 = nn.Sequential(ResidualCBAMBlock(48, 48), nn.MaxPool2d(2), nn.Dropout2d(0.06))
        self.stage2 = nn.Sequential(ResidualCBAMBlock(48, 96), ResidualCBAMBlock(96, 96), nn.MaxPool2d(2), nn.Dropout2d(0.10))
        self.stage3 = nn.Sequential(ResidualCBAMBlock(96, 192), ResidualCBAMBlock(192, 192), nn.MaxPool2d(2), nn.Dropout2d(0.15))
        self.stage4 = nn.Sequential(ResidualCBAMBlock(192, 256), ResidualCBAMBlock(256, 256), nn.Dropout2d(0.20))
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
        self.stem = nn.Sequential(nn.Conv2d(1, 48, kernel_size=3, padding=1), LayerNorm2d(48), nn.GELU())
        self.stage1 = nn.Sequential(ConvNeXtSEBlock(48, 5), LayerNorm2d(48), nn.Conv2d(48, 96, 2, 2), nn.Dropout2d(0.06))
        self.stage2 = nn.Sequential(ConvNeXtSEBlock(96, 5), ConvNeXtSEBlock(96, 5), LayerNorm2d(96), nn.Conv2d(96, 160, 2, 2), nn.Dropout2d(0.10))
        self.stage3 = nn.Sequential(ConvNeXtSEBlock(160, 5), ConvNeXtSEBlock(160, 5), ConvNeXtSEBlock(160, 5), LayerNorm2d(160), nn.Conv2d(160, 256, 2, 2), nn.Dropout2d(0.15))
        self.stage4 = nn.Sequential(ConvNeXtSEBlock(256, 3), ConvNeXtSEBlock(256, 3), nn.Dropout2d(0.20))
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
# 3. Font Collection (Windows + Linux + Google UI & Handwriting Fonts)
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
    """Validate font renders 10 crisp digits; returns (path, wght, category: 0=general, 1=modern_ui, 2=handwriting)."""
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
        if th < 14 or tw < 3 or tw > 66 or th > 66:
            return None
        aspect = tw / max(float(th), 1.0)
        if not (0.08 <= aspect <= 1.45):
            return None
        draw.text(((72 - tw) / 2.0 - bbox[0], (72 - th) / 2.0 - bbox[1]), str(d), fill=255, font=font)
        arr = np.array(canvas, dtype=np.uint8)
        fill_ratio = float(np.count_nonzero(arr > 35)) / float(max(tw * th, 1))
        if not (0.07 <= fill_ratio <= 0.88):
            return None
        renders.append(arr)
    for i in range(10):
        for j in range(i + 1, 10):
            if float(np.mean(np.abs(renders[i].astype(np.float32) - renders[j].astype(np.float32)))) < 2.1:
                return None

    lname = Path(fp).name.lower()
    if any(k in lname for k in HANDWRITING_FONT_KEYWORDS):
        cat = 2
    elif any(k in lname for k in MODERN_UI_KEYWORDS) or (wght is not None and wght <= 450):
        cat = 1
    else:
        cat = 0
    return (fp, wght, cat)


def collect_all_font_specs() -> list[tuple[str, int | None, int]]:
    fonts_root = Path("/content/all_fonts")
    win_dir = fonts_root / "windows"
    gfonts_dir = fonts_root / "google"
    win_dir.mkdir(parents=True, exist_ok=True)
    gfonts_dir.mkdir(parents=True, exist_ok=True)

    win_zip = Path("/content/win_fonts.zip")
    if win_zip.exists():
        with zipfile.ZipFile(win_zip, "r") as zf:
            zf.extractall(win_dir)
        print(f"[FONTS] Extracted Windows fonts from {win_zip}", flush=True)

    with ThreadPoolExecutor(max_workers=16) as pool:
        dl_res = list(pool.map(_download_one_font, [(k, v, gfonts_dir) for k, v in GOOGLE_FONT_URLS.items()]))
    print(f"[FONTS] Downloaded {sum(1 for _, ok in dl_res if ok)}/{len(GOOGLE_FONT_URLS)} Google Font files", flush=True)

    search_dirs = [win_dir, gfonts_dir, Path("/usr/share/fonts")]
    cand_files: list[Path] = []
    seen: set[str] = set()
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
                if ln in seen or any(w in ln for w in skip_words):
                    continue
                seen.add(ln)
                cand_files.append(fp)

    specs: list[tuple[str, int | None]] = []
    for fp in cand_files:
        is_vf = "-vf." in fp.name.lower() or "bahnschrift" in fp.name.lower()
        if is_vf:
            for wght in (200, 300, 400, 500, 600, 700):
                specs.append((str(fp), wght))
        else:
            specs.append((str(fp), None))

    with ProcessPoolExecutor(max_workers=max(2, os.cpu_count() or 2)) as pool:
        validated = [r for r in pool.map(_validate_font_spec, specs) if r is not None]

    ui_cnt = sum(1 for _, _, c in validated if c == 1)
    hw_cnt = sum(1 for _, _, c in validated if c == 2)
    print(f"[FONTS] Validated {len(validated)} font variants ({ui_cnt} modern UI/thin, {hw_cnt} handwriting fonts!)", flush=True)
    return validated


# =============================================================================
# 4. Printed + Handwriting/Stylus/Pencil Dataset Generators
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
    palette_roll = rng.random()
    if palette_roll < 0.30:
        bgs = [
            (255, 255, 255), (226, 235, 243), (187, 222, 251), (200, 218, 236),
            (245, 244, 238), (238, 235, 226), (255, 249, 196), (232, 245, 233),
        ]
        fgs = [
            (48, 60, 74), (25, 35, 48), (0, 0, 0), (80, 82, 85), (105, 105, 105),
            (30, 100, 210), (200, 45, 45), (30, 130, 76),
        ]
        bg_rgb = np.array(bgs[int(rng.integers(0, len(bgs)))], dtype=np.int32)
        fg_rgb = np.array(fgs[int(rng.integers(0, len(fgs)))], dtype=np.int32)
    elif palette_roll < 0.50:
        bg_v = int(rng.integers(15, 62))
        bg_rgb = np.clip(np.array([bg_v, bg_v + int(rng.integers(-6, 10)), bg_v + int(rng.integers(-4, 18))]), 0, 255)
        fg_rgb = rng.integers(155, 256, size=3)
    else:
        bg_rgb, fg_rgb = np.array([255, 255, 255]), np.array([25, 25, 25])
        for _ in range(12):
            c_bg = rng.integers(0, 256, size=3)
            c_fg = rng.integers(0, 256, size=3)
            b_lab = cv2.cvtColor(c_bg.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).flatten()
            f_lab = cv2.cvtColor(c_fg.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).flatten()
            if float(np.linalg.norm(f_lab - b_lab)) >= 24.0:
                bg_rgb, fg_rgb = c_bg, c_fg
                break

    cell_sz = int(rng.integers(54, 84))
    img = Image.new("RGB", (cell_sz, cell_sz), tuple(int(c) for c in bg_rgb))
    draw = ImageDraw.Draw(img)
    txt = str(digit)
    bbox = draw.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (cell_sz - tw) / 2.0 - bbox[0] + float(rng.uniform(-2.0, 2.0))
    oy = (cell_sz - th) / 2.0 - bbox[1] + float(rng.uniform(-2.0, 2.0))
    draw.text((ox, oy), txt, fill=tuple(int(c) for c in fg_rgb), font=font)
    bgr = cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    if rng.random() < 0.65:
        inter_sz = int(rng.integers(40, 72))
        bgr = cv2.resize(bgr, (inter_sz, inter_sz), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.45:
        hh, ww = bgr.shape[:2]
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        grad = 1.0 + rng.uniform(-0.20, 0.20) * ((xx - ww / 2) / max(ww / 2, 1)) + rng.uniform(-0.20, 0.20) * ((yy - hh / 2) / max(hh / 2, 1))
        bgr = np.clip(bgr.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)
    if rng.random() < 0.40:
        q = int(rng.integers(38, 92))
        _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    de, _ = lab_color_distance_map(bgr)
    de_max = float(np.percentile(de, 99.5))
    if de_max < 10.0:
        return np.zeros((72, 72), dtype=np.uint8)
    de_u8 = np.clip((de / max(de_max, 1.0)) * 255.0, 0, 255).astype(np.uint8)
    de_u8_blur = cv2.GaussianBlur(de_u8, (3, 3), 0) if bgr.shape[0] >= 34 else de_u8
    _, binary = cv2.threshold(de_u8_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bg_floor = float(np.percentile(de, 50))
    soft_de = np.clip((de - bg_floor) / max(de_max - bg_floor, 1.0) * 255.0, 0, 255).astype(np.uint8)
    mask_soft = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=1)
    soft_fg = cv2.bitwise_and(soft_de, mask_soft)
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


def _augment_to_48(canvas72: np.ndarray, rng: np.random.Generator, handwritten_mode: bool = False) -> np.ndarray:
    """Realistic augmentation -> uint8 (48, 48).
    In handwritten_mode: stronger slant/rotation, aggressive stroke thinning (tablet stylus & sharp pencil!),
    faint pencil gamma/texture, and occasional stray neighboring-cell edge strokes!
    """
    h, w = canvas72.shape[:2]
    img = canvas72

    if handwritten_mode:
        angle = float(rng.uniform(-14.5, 14.5))
        shear_x = float(rng.uniform(-0.16, 0.16))
        shear_y = float(rng.uniform(-0.08, 0.08))
        sx = float(rng.uniform(0.74, 1.24))
        sy = float(rng.uniform(0.84, 1.16))
    else:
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

    if rng.random() < (0.35 if handwritten_mode else 0.25):
        j = 4.5 if handwritten_mode else 3.2
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = src + rng.uniform(-j, j, size=(4, 2)).astype(np.float32)
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Stroke thickness variation: crucial for converting thick MNIST/EMNIST strokes into thin stylus/pencil strokes!
    r_m = rng.random()
    if handwritten_mode:
        if r_m < 0.42:
            # Thinning (1 or 2 iterations of 2x2 / 3x3 erosion while preserving connected stroke)
            k = int(rng.choice([2, 3]))
            iters = int(rng.choice([1, 1, 2])) if k == 2 else 1
            eroded = cv2.erode(img, np.ones((k, k), np.uint8), iterations=iters)
            if np.count_nonzero(eroded > 30) >= 24:
                img = eroded
        elif r_m < 0.58:
            k = int(rng.choice([2, 3]))
            img = cv2.dilate(img, np.ones((k, k), np.uint8), iterations=1)
    else:
        if r_m < 0.18:
            k = int(rng.choice([2, 3]))
            img = cv2.dilate(img, np.ones((k, k), np.uint8), iterations=1)
        elif r_m < 0.34:
            eroded = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
            if np.count_nonzero(eroded > 30) >= 24:
                img = eroded

    # Optical defocus / phone-camera blur / low-res photo resize
    r_b = rng.random()
    if r_b < 0.28:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.35, 1.35)))
    elif r_b < 0.46:
        lo = int(rng.integers(14, 30))
        img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)

    ys, xs = np.where(img > 24)
    if ys.size < 10:
        return np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mval = int(crop.max())
    if 0 < mval < 250:
        crop = np.clip(crop.astype(np.float32) * (255.0 / mval), 0, 255).astype(np.uint8)
    inner_max = int(rng.integers(30, 41)) if handwritten_mode else int(rng.integers(32, 40))
    patch_f = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=inner_max)

    # Faint pencil stroke contrast & paper texture noise
    if rng.random() < (0.45 if handwritten_mode else 0.28):
        gamma = float(rng.uniform(0.70, 1.95)) if handwritten_mode else float(rng.uniform(0.75, 1.35))
        patch_f = np.power(np.clip(patch_f, 0.0, 1.0), gamma).astype(np.float32)
    if rng.random() < (0.42 if handwritten_mode else 0.30):
        sig = float(rng.uniform(0.012, 0.062)) if handwritten_mode else float(rng.uniform(0.008, 0.045))
        patch_f = np.clip(patch_f + rng.normal(0.0, sig, size=patch_f.shape).astype(np.float32), 0.0, 1.0)
    # Occasional pencil-stroke unevenness (mild multiplicative paper grain)
    if handwritten_mode and rng.random() < 0.30:
        grain = cv2.GaussianBlur(rng.uniform(0.55, 1.15, size=(16, 16)).astype(np.float32), (3, 3), 0)
        grain = cv2.resize(grain, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
        patch_f = np.clip(patch_f * grain, 0.0, 1.0)
    # Optional outer-edge border sliver or tiny neighbor stylus poke (strictly outer 1-3px)
    if rng.random() < (0.20 if handwritten_mode else 0.12):
        side = int(rng.integers(0, 4))
        t = int(rng.integers(1, 4)) if handwritten_mode else int(rng.integers(1, 3))
        val = float(rng.uniform(0.25, 0.82))
        if side == 0:
            patch_f[:t, :] = np.maximum(patch_f[:t, :], val)
        elif side == 1:
            patch_f[-t:, :] = np.maximum(patch_f[-t:, :], val)
        elif side == 2:
            patch_f[:, :t] = np.maximum(patch_f[:, :t], val)
        else:
            patch_f[:, -t:] = np.maximum(patch_f[:, -t:], val)

    return np.clip(patch_f * 255.0, 0, 255).astype(np.uint8)


def _generate_printed_worker(args: tuple[int, int, int]) -> tuple[int, np.ndarray]:
    digit, count, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    has_ui = len(_WORKER_UI_IDX) > 0
    has_hw = len(_WORKER_HW_IDX) > 0
    has_all = len(_WORKER_ALL_IDX) > 0

    for i in range(count):
        is_hw_font = False
        if has_all and rng.random() < 0.95:
            roll = rng.random()
            if has_hw and roll < 0.22:
                f_idx = _WORKER_HW_IDX[int(rng.integers(0, len(_WORKER_HW_IDX)))]
                is_hw_font = True
            elif has_ui and roll < 0.72:
                f_idx = _WORKER_UI_IDX[int(rng.integers(0, len(_WORKER_UI_IDX)))]
            else:
                f_idx = _WORKER_ALL_IDX[int(rng.integers(0, len(_WORKER_ALL_IDX)))]
            font = _WORKER_FONTS[f_idx]
            base = _render_exact_pipeline_cell(digit, font, rng) if rng.random() < 0.50 else _render_gray_ttf(digit, font)
        else:
            base = _render_hershey(digit, rng)
        p = _augment_to_48(base, rng, handwritten_mode=is_hw_font)
        if np.count_nonzero(p > 20) < 14:
            p = _augment_to_48(_render_hershey(digit, rng), rng, handwritten_mode=False)
        out[i] = p
    return digit, out


def generate_straight_handwritten_ones(count: int = 4000, seed: int = 777) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic straight & slightly slanted pencil/stylus digit '1' strokes ('|', '/', '\\', small hook)."""
    rng = np.random.default_rng(seed)
    out = np.empty((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    for i in range(count):
        c = np.zeros((72, 72), dtype=np.uint8)
        cx = 36 + int(rng.integers(-4, 5))
        y1 = int(rng.integers(8, 18))
        y2 = int(rng.integers(54, 65))
        slant = int(rng.integers(-7, 8))
        thick = int(rng.choice([1, 2, 2, 3, 4]))
        # Slightly curved or wavy pencil/stylus vertical stroke
        mid_x = cx + int(rng.integers(-2, 3))
        mid_y = (y1 + y2) // 2
        pts = np.array([[cx + slant, y1], [mid_x, mid_y], [cx - slant, y2]], dtype=np.int32)
        cv2.polylines(c, [pts], False, 255, thick, cv2.LINE_AA)
        # Optional tiny handwritten top tick (35%) and optional base serif (18%)
        if rng.random() < 0.35:
            hx = cx + slant - int(rng.integers(3, 9))
            hy = y1 + int(rng.integers(3, 9))
            cv2.line(c, (cx + slant, y1), (hx, hy), 255, max(1, thick - 1), cv2.LINE_AA)
        if rng.random() < 0.18:
            bw = int(rng.integers(4, 10))
            cv2.line(c, (cx - slant - bw, y2), (cx - slant + bw, y2), 255, max(1, thick - 1), cv2.LINE_AA)
        p = _augment_to_48(c, rng, handwritten_mode=True)
        if np.count_nonzero(p > 20) < 12:
            cv2.line(c, (36, 12), (36, 60), 255, 2, cv2.LINE_AA)
            p = np.clip(center_digit_patch(c[12:61, 34:39], PATCH_SIZE, 36) * 255.0, 0, 255).astype(np.uint8)
        out[i] = p
    return out, np.ones((count,), dtype=np.int64)


def _augment_hw_array_worker(args: tuple[np.ndarray, np.ndarray, int]) -> tuple[np.ndarray, np.ndarray]:
    imgs, labels, seed = args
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
        # Embed cleanly in 72x72 before running full stylus/pencil augmentation!
        crop = raw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        canvas = np.zeros((72, 72), dtype=np.uint8)
        ch, cw = crop.shape[:2]
        sc = 46.0 / float(max(ch, cw))
        nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
        y0, x0 = (72 - nh) // 2, (72 - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

        # 25% crisp standardized real sample, 75% stylus/pencil/slant/blur augmented!
        if rng.random() < 0.25:
            p_f = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=int(rng.integers(32, 39)))
            p = np.clip(p_f * 255.0, 0, 255).astype(np.uint8)
        else:
            p = _augment_to_48(canvas, rng, handwritten_mode=True)
            if np.count_nonzero(p > 20) < 12:
                p_f = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=36)
                p = np.clip(p_f * 255.0, 0, 255).astype(np.uint8)
        out_x[valid] = p
        out_y[valid] = int(labels[i])
        valid += 1
    return out_x[:valid], out_y[:valid]


def load_real_handwritten_v4(seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load & stylus/pencil-augment ALL 60k MNIST + ALL 7.3k USPS + 50k upright EMNIST Digits!"""
    from torchvision import datasets

    rng = np.random.default_rng(seed)
    raw_imgs_list: list[np.ndarray] = []
    raw_lbls_list: list[np.ndarray] = []
    counts = {"mnist_train": 0, "usps_train": 0, "emnist_digits_train": 0}

    # 1. ALL 60,000 MNIST train
    try:
        ds = datasets.MNIST(root="/content/torch_data", train=True, download=True)
        imgs = ds.data.numpy()
        lbls = ds.targets.numpy().astype(np.int64)
        raw_imgs_list.append(imgs)
        raw_lbls_list.append(lbls)
        counts["mnist_train"] = int(len(lbls))
        print(f"[HW] Loaded ALL {len(lbls):,} MNIST train digits", flush=True)
    except Exception as exc:
        print(f"[WARN] MNIST load failed: {exc}", flush=True)

    # 2. ALL 7,291 USPS train (oversample 2x since real scanned digits are super realistic!)
    try:
        usps = datasets.USPS(root="/content/torch_data", train=True, download=True)
        u_imgs = usps.data
        u_lbls = np.array(usps.targets, dtype=np.int64)
        raw_imgs_list.extend([u_imgs, u_imgs])
        raw_lbls_list.extend([u_lbls, u_lbls])
        counts["usps_train"] = int(len(u_lbls) * 2)
        print(f"[HW] Loaded {len(u_lbls):,} USPS train digits (x2 -> {len(u_lbls)*2:,})", flush=True)
    except Exception as exc:
        print(f"[WARN] USPS load skipped: {exc}", flush=True)

    # 3. 50,000 EMNIST Digits (split='digits', train=True) — NOTE: torchvision EMNIST is transposed!
    emnist_ok = False
    try:
        em = datasets.EMNIST(root="/content/torch_data", split="digits", train=True, download=True)
        em_imgs = em.data.numpy()
        em_lbls = em.targets.numpy().astype(np.int64)
        # Transpose (N, H, W) -> (N, W, H) to make upright!
        em_upright = np.transpose(em_imgs, (0, 2, 1))
        # Auto-sanity check: digit '7' must have more ink in TOP half than BOTTOM half, and digit '1' taller than wide!
        s7 = em_upright[em_lbls == 7][:500]
        top_ink = float(s7[:, :14, :].mean())
        bot_ink = float(s7[:, 14:, :].mean())
        s1 = em_upright[em_lbls == 1][:500]
        h1 = float((s1.max(axis=2) > 40).sum(axis=1).mean())
        w1 = float((s1.max(axis=1) > 40).sum(axis=1).mean())
        print(f"[HW] EMNIST orientation verify: '7' top/bot={top_ink:.1f}/{bot_ink:.1f}, '1' h/w={h1:.1f}/{w1:.1f}", flush=True)
        if top_ink > bot_ink and h1 > w1:
            per_cls = 5000  # 50,000 balanced across 0..9
            chosen = []
            for cls in range(10):
                ci = np.where(em_lbls == cls)[0]
                chosen.extend(rng.choice(ci, size=min(per_cls, len(ci)), replace=False).tolist())
            chosen = np.array(chosen)
            raw_imgs_list.append(em_upright[chosen])
            raw_lbls_list.append(em_lbls[chosen])
            counts["emnist_digits_train"] = int(len(chosen))
            emnist_ok = True
            print(f"[HW] Verified & loaded {len(chosen):,} upright EMNIST Digits!", flush=True)
        else:
            print("[WARN] EMNIST orientation check failed; skipping EMNIST.", flush=True)
    except Exception as exc:
        print(f"[WARN] EMNIST download/load skipped ({exc}); using augmented 2nd pass of MNIST+USPS instead!", flush=True)

    if not emnist_ok and counts["mnist_train"] > 0:
        # Fallback if EMNIST mirror unreachable: add extra 45,000 stylus/pencil-augmented pass of MNIST!
        m_imgs = raw_imgs_list[0]
        m_lbls = raw_lbls_list[0]
        idx = rng.choice(len(m_lbls), size=min(45000, len(m_lbls)), replace=False)
        raw_imgs_list.append(m_imgs[idx])
        raw_lbls_list.append(m_lbls[idx])
        counts["mnist_extra_aug"] = int(len(idx))

    # Parallelize stylus/pencil augmentation across CPU workers!
    workers = max(2, min(os.cpu_count() or 2, 8))
    tasks = []
    seed_i = 5000
    for arr_x, arr_y in zip(raw_imgs_list, raw_lbls_list):
        chunks_x = np.array_split(arr_x, workers)
        chunks_y = np.array_split(arr_y, workers)
        for cx, cy in zip(chunks_x, chunks_y):
            if len(cy) > 0:
                tasks.append((cx, cy, seed_i))
                seed_i += 17

    xs_out, ys_out = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for bx, by in pool.map(_augment_hw_array_worker, tasks):
            xs_out.append(bx)
            ys_out.append(by)

    # Add 4,000 dedicated straight/slanted pencil & stylus '1' strokes!
    ones_x, ones_y = generate_straight_handwritten_ones(count=4000, seed=777)
    xs_out.append(ones_x)
    ys_out.append(ones_y)
    counts["synthetic_straight_1s"] = int(len(ones_y))

    X_hw = np.concatenate(xs_out, axis=0)
    y_hw = np.concatenate(ys_out, axis=0)
    print(f"[HW DONE] Total augmented handwritten/stylus/pencil samples: {len(y_hw):,} ({counts})", flush=True)
    return X_hw, y_hw, counts


def generate_noise_class10_v4(count: int, seed: int = 2027) -> np.ndarray:
    """Hard negative Class 10 at 48x48: outer borders, erased-pencil ghosts, dust, corner L-junctions, shadows."""
    rng = np.random.default_rng(seed)
    samples = np.zeros((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    for i in range(count):
        kind = rng.random()
        p = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        if kind < 0.22:
            # Paper grain / low-contrast erased pencil ghosts (matches empty cells with erased numbers!)
            p = np.clip(rng.normal(0.04, 0.05, (PATCH_SIZE, PATCH_SIZE)), 0.0, 0.30)
            if rng.random() < 0.5:
                # Very faint ghostly curve
                cv2.ellipse(
                    p,
                    (int(rng.integers(14, 34)), int(rng.integers(14, 34))),
                    (int(rng.integers(5, 13)), int(rng.integers(6, 15))),
                    float(rng.uniform(0, 180)), 0, int(rng.integers(90, 260)),
                    float(rng.uniform(0.08, 0.22)), int(rng.integers(1, 3)),
                )
        elif kind < 0.54:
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
            for _ in range(int(rng.integers(1, 6))):
                cx, cy = int(rng.integers(3, PATCH_SIZE - 3)), int(rng.integers(3, PATCH_SIZE - 3))
                cv2.circle(p, (cx, cy), int(rng.integers(1, 3)), float(rng.uniform(0.25, 0.95)), -1)
        elif kind < 0.90:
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


def build_unseen_handwritten_test() -> tuple[np.ndarray, np.ndarray]:
    """Build 100% UNTOUCHED real handwritten test benchmark (MNIST Test 10,000 + USPS Test 2,007)."""
    from torchvision import datasets

    xs, ys = [], []
    for name, loader in [
        ("MNIST_test", lambda: datasets.MNIST(root="/content/torch_data", train=False, download=True)),
        ("USPS_test", lambda: datasets.USPS(root="/content/torch_data", train=False, download=True)),
    ]:
        try:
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
                crop = raw[ry.min() : ry.max() + 1, rx.min() : rx.max() + 1]
                p = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=36)
                out_x[v] = np.clip(p * 255.0, 0, 255).astype(np.uint8)
                out_y[v] = int(lbls[i])
                v += 1
            xs.append(out_x[:v])
            ys.append(out_y[:v])
            print(f"[UNSEEN TEST] Standardized {v:,} untouched {name} digits", flush=True)
        except Exception as exc:
            print(f"[WARN] {name} failed: {exc}", flush=True)
    if not xs:
        return np.empty((0, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8), np.empty((0,), dtype=np.int64)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


# =============================================================================
# 5. GPU Fine-Tuning from v3 + Calibration Polish + NLL Temperature Scaling
# =============================================================================

def gpu_augment_batch_v4(xb: torch.Tensor) -> torch.Tensor:
    bsz = xb.shape[0]
    device = xb.device
    angles = torch.empty(bsz, device=device).uniform_(-0.14, 0.14)  # +/- 8 deg
    scales = torch.empty(bsz, device=device).uniform_(0.89, 1.11)
    tx = torch.empty(bsz, device=device).uniform_(-0.08, 0.08)
    ty = torch.empty(bsz, device=device).uniform_(-0.08, 0.08)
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

    gain = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.78, 1.18)
    out = (out * gain).clamp_(0.0, 1.0)
    if torch.rand(1, device=device).item() < 0.30:
        out = (out + torch.randn_like(out) * 0.022).clamp_(0.0, 1.0)
    return out


@torch.inference_mode()
def collect_logits_gpu(net: nn.Module, X_val_dev: torch.Tensor, y_val_dev: torch.Tensor, batch_size: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    net.eval()
    use_amp = X_val_dev.device.type == "cuda"
    bs = batch_size if use_amp else min(batch_size, 256)
    logits_list = []
    for i in range(0, len(y_val_dev), bs):
        xb = X_val_dev[i : i + bs].float().div_(255.0)
        amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
        with amp_ctx:
            logits = net(xb)
        logits_list.append(logits.float().cpu())
    return torch.cat(logits_list, dim=0), y_val_dev.cpu()


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.65, 1.50, 86):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def finetune_backbone_gpu(
    name: str,
    model: nn.Module,
    init_state: dict | None,
    X_train_dev: torch.Tensor,
    y_train_dev: torch.Tensor,
    X_val_dev: torch.Tensor,
    y_val_dev: torch.Tensor,
    device: torch.device,
    main_epochs: int = 7,
    polish_epochs: int = 3,
    batch_size: int = 512,
    max_lr: float = 9.0e-4,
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
    mode_str = ("GPU FP16+EMA" if use_cuda else "CPU-fallback FP32+EMA")

    if init_state is not None:
        model.load_state_dict(init_state)
        print(f"[INIT {name}] Warm-started from v3 weights!", flush=True)

    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()
    if use_nhwc:
        model = model.to(memory_format=torch.channels_last)
        ema_model = ema_model.to(memory_format=torch.channels_last)

    crit_main = nn.CrossEntropyLoss(label_smoothing=0.005)
    crit_polish = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr / 10.0, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=main_epochs, steps_per_epoch=steps_per_epoch, pct_start=0.15
    )
    polish_opt = torch.optim.AdamW(model.parameters(), lr=8.0e-5, weight_decay=1e-4)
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
        print(f"[RESUME {name}] Epoch {start_epoch-1}/{total_epochs} (best={best_acc*100:.3f}%)", flush=True)
    else:
        print(f"\n========== FINE-TUNING v4 {name} ({main_epochs}+{polish_epochs} ep, bs={eff_bs}, {mode_str}) ==========", flush=True)

    if start_epoch > total_epochs:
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
            tot_nll += float(F.cross_entropy(logits.float(), yb).item()) * len(yb)
            ok += int((logits.argmax(1) == yb).sum().item())
        return tot_nll / n, ok / n

    if start_epoch == 1:
        init_nll, init_acc = eval_net(model)
        print(f"[{name} | PRE-v4 BASELINE] v3 zero-shot on v4 val: acc={init_acc*100:.3f}% | nll={init_nll:.4f}", flush=True)

    # Optional read-only 660-font regression guard monitor (NEVER trained on!)
    v3_ref_path = Path("/content/v3_val_sample.npz")
    X_v3_ref, y_v3_ref = None, None
    if v3_ref_path.exists():
        _ref = np.load(v3_ref_path, allow_pickle=True)
        X_v3_ref = torch.from_numpy(_ref["X_val"][:, None, :, :]).to(device)
        y_v3_ref = torch.from_numpy(_ref["y_val"]).to(device)

    @torch.inference_mode()
    def eval_v3_ref(net: nn.Module) -> float | None:
        if X_v3_ref is None or y_v3_ref is None:
            return None
        net.eval()
        ok, n = 0, len(y_v3_ref)
        vbs = 1024 if use_cuda else 256
        for i in range(0, n, vbs):
            xb = X_v3_ref[i : i + vbs].float().div_(255.0)
            if use_nhwc:
                xb = xb.to(memory_format=torch.channels_last)
            amp_ctx = torch.amp.autocast("cuda") if use_cuda else contextlib.nullcontext()
            with amp_ctx:
                logits = net(xb)
            ok += int((logits.argmax(1) == y_v3_ref[i : i + vbs]).sum().item())
        return ok / n

    t0 = time.perf_counter()
    end_epoch = min(total_epochs, start_epoch + max_epochs_this_run - 1)

    for epoch in range(start_epoch, end_epoch + 1):
        te = time.perf_counter()
        is_polish = epoch > main_epochs
        if is_polish and not polish_initialized:
            if best_state:
                model.load_state_dict(best_state)
                ema_model.load_state_dict(best_state)
            polish_opt = torch.optim.AdamW(model.parameters(), lr=8.0e-5, weight_decay=1e-4)
            polish_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                polish_opt, T_max=polish_epochs * steps_per_epoch, eta_min=2e-6
            )
            polish_initialized = True
            print(f"[{name}] Entering {polish_epochs}-epoch calibration polish (label_smoothing=0.0)...", flush=True)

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
                xb = gpu_augment_batch_v4(xb)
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

            if time.perf_counter() - last_hb >= 18.0:
                print(f"  .. [{name}] Ep {epoch:02d} step {step+1}/{steps_per_epoch} ({time.perf_counter()-te:.0f}s)", flush=True)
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
                torch.save({"model_state_dict": best_state, "best_val_acc": best_acc, "history": history}, save_backup_path)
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

        tag = "POLISH" if is_polish else "MAIN  "
        ref_acc = eval_v3_ref(winner)
        ref_str = f" | v3_660f={ref_acc*100:.3f}%" if ref_acc is not None else ""
        print(
            f"[{name} | {tag}] Ep {epoch:02d}/{total_epochs} ({time.perf_counter()-te:.1f}s) | "
            f"tr={tr_acc*100:.2f}% | val={val_acc*100:.3f}% | ema={ema_acc*100:.3f}% | nll={cand_nll:.4f}{ref_str}{flag}",
            flush=True,
        )

    finished = end_epoch >= total_epochs
    print(f"[{name} {'DONE' if finished else 'PAUSED'}] Best Val={best_acc*100:.3f}% | NLL={best_nll:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
    return best_state, best_acc, history, finished


# =============================================================================
# 6. Upgraded v4 HOG+Pixel KNN (Printed + Handwritten)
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


def train_knn_v4(X_train_u8: np.ndarray, y_train: np.ndarray, X_val_u8: np.ndarray, y_val: np.ndarray, ds_meta: dict) -> None:
    print("\n========== TRAINING v4 HOG+PIXEL KNN (44,000 samples, Printed + Handwritten) ==========", flush=True)
    rng = np.random.default_rng(42)
    tr_idx = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_train == cls)[0]
        tr_idx.extend(rng.choice(ci, size=min(4000, len(ci)), replace=False).tolist())
    rng.shuffle(tr_idx)
    val_idx = rng.choice(len(X_val_u8), size=min(6600, len(X_val_u8)), replace=False)

    t0 = time.perf_counter()
    F_tr = extract_hog_and_pixel_features_32(X_train_u8[tr_idx])
    y_tr = y_train[tr_idx]
    F_va = extract_hog_and_pixel_features_32(X_val_u8[val_idx])
    y_va = y_val[val_idx]
    feat_sec = round(time.perf_counter() - t0, 2)

    best_k, best_acc, best_clf = 3, 0.0, None
    k_search = {}
    for k in (3, 5, 7):
        clf = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean", n_jobs=-1)
        clf.fit(F_tr, y_tr)
        acc = float(accuracy_score(y_va, clf.predict(F_va)))
        k_search[k] = round(acc, 4)
        print(f"  [KNN v4] k={k} | val_acc={acc*100:.2f}%", flush=True)
        if acc > best_acc:
            best_acc, best_k, best_clf = acc, k, clf

    metadata = {
        "version": "v4_handwritten_boost_knn",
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
    print(f"[KNN v4 DONE] Saved {out_path} (k={best_k}, val_acc={best_acc*100:.2f}%)", flush=True)


# =============================================================================
# 7. Staged Execution (V4_STAGE = data | model_a | model_b | all)
# =============================================================================

DS_DIR = Path("/content/ds_v4")
INIT_V3_PATH = Path("/content/digit_cnn_v3_init.pt")


def stage_data() -> None:
    t_gen = time.perf_counter()
    DS_DIR.mkdir(parents=True, exist_ok=True)
    font_specs = collect_all_font_specs()

    PRINTED_PER_DIGIT = 8000   # 80,000 printed + CIE-Lab + handwriting fonts (prevents any UI-font regression!)
    NOISE_COUNT = 14000        # 14,000 hard negatives (incl. erased-pencil ghosts & border slivers)

    workers = max(2, min(os.cpu_count() or 2, 8))
    print(f"[DATA v4] Generating {PRINTED_PER_DIGIT*10:,} printed/colored/handwriting-font 48x48 digits ({workers} workers)...", flush=True)
    tasks = [(d, PRINTED_PER_DIGIT, 2000 + d * 79) for d in range(10)]
    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(font_specs,)) as pool:
        for d, arr in pool.map(_generate_printed_worker, tasks):
            all_x.append(arr)
            all_y.append(np.full((len(arr),), d, dtype=np.int64))
            print(f"  Printed+HWFont digit {d}: {len(arr):,} ({time.perf_counter()-t_gen:.1f}s)", flush=True)

    noise_x = generate_noise_class10_v4(NOISE_COUNT, seed=2027)
    all_x.append(noise_x)
    all_y.append(np.full((NOISE_COUNT,), NOISE_CLASS, dtype=np.int64))

    hw_x, hw_y, hw_counts = load_real_handwritten_v4(seed=42)
    all_x.append(hw_x)
    all_y.append(hw_y)

    X_full = np.concatenate(all_x, axis=0)
    y_full = np.concatenate(all_y, axis=0)
    del all_x, all_y, noise_x, hw_x, hw_y

    rng = np.random.default_rng(42)
    tr_idx, va_idx = [], []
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

    # Also prepare 100% untouched MNIST Test (10k) + USPS Test (2k) for zero-overlap handwritten benchmark!
    X_hw_test, y_hw_test = build_unseen_handwritten_test()
    np.savez_compressed("/content/v4_unseen_hw_test.npz", X_test=X_hw_test, y_test=y_hw_test)

    ds_meta = {
        "version": "v4_handwritten_boost_48x48_11cls",
        "patch_size": PATCH_SIZE,
        "num_classes": NUM_CLASSES,
        "noise_class": NOISE_CLASS,
        "num_font_variants": len(font_specs),
        "printed_per_digit": PRINTED_PER_DIGIT,
        "handwritten_breakdown": hw_counts,
        "handwritten_count": int(sum(hw_counts.values())),
        "noise_samples": NOISE_COUNT,
        "train_size": int(len(X_train_np)),
        "val_size": int(len(X_val_np)),
        "unseen_hw_test_size": int(len(y_hw_test)),
    }

    np.save(DS_DIR / "X_train.npy", X_train_np)
    np.save(DS_DIR / "y_train.npy", y_train_np)
    np.save(DS_DIR / "X_val.npy", X_val_np)
    np.save(DS_DIR / "y_val.npy", y_val_np)
    (DS_DIR / "meta.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    val_sub_idx = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_val_np == cls)[0]
        val_sub_idx.extend(rng.choice(ci, size=min(600, len(ci)), replace=False).tolist())
    rng.shuffle(val_sub_idx)
    np.savez_compressed(
        "/content/v4_val_sample.npz",
        X_val=X_val_np[val_sub_idx],
        y_val=y_val_np[val_sub_idx],
        meta_json=np.array(json.dumps(ds_meta)),
    )
    print(f"[STAGE DATA v4 DONE] train={len(X_train_np):,} | val={len(X_val_np):,} | unseen_hw_test={len(y_hw_test):,} | {time.perf_counter()-t_gen:.1f}s", flush=True)


def _load_gpu_dataset(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    X_tr = np.load(DS_DIR / "X_train.npy")
    y_tr = np.load(DS_DIR / "y_train.npy")
    X_va = np.load(DS_DIR / "X_val.npy")
    y_va = np.load(DS_DIR / "y_val.npy")
    ds_meta = json.loads((DS_DIR / "meta.json").read_text(encoding="utf-8"))
    X_tr_dev = torch.from_numpy(X_tr[:, None, :, :]).to(device)
    y_tr_dev = torch.from_numpy(y_tr).to(device)
    X_va_dev = torch.from_numpy(X_va[:, None, :, :]).to(device)
    y_va_dev = torch.from_numpy(y_va).to(device)
    print(f"[VRAM LOADED] train={len(y_tr_dev):,} ({X_tr_dev.numel()/1048576:.1f} MB) | val={len(y_va_dev):,}", flush=True)
    return X_tr_dev, y_tr_dev, X_va_dev, y_va_dev, ds_meta


def _load_v3_init(key: str) -> dict | None:
    if not INIT_V3_PATH.exists():
        return None
    ck = torch.load(INIT_V3_PATH, map_location="cpu", weights_only=False)
    return ck.get("models", {}).get(key)


def stage_model_a(device: torch.device) -> None:
    X_tr, y_tr, X_va, y_va, _ = _load_gpu_dataset(device)
    is_gpu = device.type == "cuda"
    main_ep = 9 if is_gpu else 3
    pol_ep = 4 if is_gpu else 1
    chunk = int(os.environ.get("V4_CHUNK_EPOCHS", str(main_ep + pol_ep)))
    finetune_backbone_gpu(
        "ResNetCBAM48_v4",
        SudokuResNetCBAM48(num_classes=NUM_CLASSES),
        _load_v3_init("resnet_cbam"),
        X_tr, y_tr, X_va, y_va, device,
        main_epochs=main_ep, polish_epochs=pol_ep, batch_size=512, max_lr=6.5e-4,
        save_backup_path=Path("/content/v4_model_a.pt"),
        resume_path=Path("/content/v4_resume_a.pt"),
        max_epochs_this_run=chunk,
    )


def stage_model_b_and_finalize(device: torch.device, gpu_name: str) -> None:
    t0 = time.perf_counter()
    X_tr, y_tr, X_va, y_va, ds_meta = _load_gpu_dataset(device)
    is_gpu = device.type == "cuda"
    main_ep = 9 if is_gpu else 3
    pol_ep = 4 if is_gpu else 1
    chunk = int(os.environ.get("V4_CHUNK_EPOCHS", str(main_ep + pol_ep)))

    state_b, acc_b, hist_b, finished_b = finetune_backbone_gpu(
        "ConvNeXtSE48_v4",
        SudokuConvNeXtSE48(num_classes=NUM_CLASSES),
        _load_v3_init("convnext_se"),
        X_tr, y_tr, X_va, y_va, device,
        main_epochs=main_ep, polish_epochs=pol_ep, batch_size=512, max_lr=6.5e-4,
        save_backup_path=Path("/content/v4_model_b.pt"),
        resume_path=Path("/content/v4_resume_b.pt"),
        max_epochs_this_run=chunk,
    )
    if not finished_b:
        print("[STAGE MODEL_B v4] Chunk saved; rerun V4_STAGE=model_b to finish.", flush=True)
        return

    ckpt_a = torch.load("/content/v4_model_a.pt", map_location="cpu", weights_only=False)
    state_a = ckpt_a["model_state_dict"]
    acc_a = float(ckpt_a["best_val_acc"])
    hist_a = ckpt_a.get("history", {})

    net_a = SudokuResNetCBAM48(num_classes=NUM_CLASSES).to(device)
    net_a.load_state_dict(state_a)
    logits_a, y_true_t = collect_logits_gpu(net_a, X_va, y_va)
    t_a = fit_temperature(logits_a, y_true_t)

    net_b = SudokuConvNeXtSE48(num_classes=NUM_CLASSES).to(device)
    net_b.load_state_dict(state_b)
    logits_b, _ = collect_logits_gpu(net_b, X_va, y_va)
    t_b = fit_temperature(logits_b, y_true_t)

    probs_a = torch.softmax(logits_a / t_a, dim=1)
    probs_b = torch.softmax(logits_b / t_b, dim=1)

    best_w_a, best_ens_acc, best_ens_nll = 0.50, 0.0, float("inf")
    for w_a in np.linspace(0.35, 0.70, 36):
        p_mix = float(w_a) * probs_a + (1.0 - float(w_a)) * probs_b
        acc = float((p_mix.argmax(1) == y_true_t).float().mean().item())
        nll = float(F.nll_loss(torch.log(p_mix.clamp(min=1e-7)), y_true_t).item())
        if (acc > best_ens_acc) or (acc == best_ens_acc and nll < best_ens_nll):
            best_ens_acc, best_ens_nll, best_w_a = acc, nll, round(float(w_a), 3)

    best_w_b = round(1.0 - best_w_a, 3)
    p_ens = best_w_a * probs_a + best_w_b * probs_b
    preds_ens = p_ens.argmax(1).numpy()
    y_true_np = y_true_t.numpy()
    macro_f1 = float(f1_score(y_true_np, preds_ens, average="macro"))
    cm = confusion_matrix(y_true_np, preds_ens, labels=list(range(NUM_CLASSES)))
    noise_recall = float(cm[10, 10] / max(cm[10].sum(), 1))
    mean_conf_correct = float(p_ens.max(1).values[preds_ens == y_true_np].mean().item())

    # Evaluate ZERO-OVERLAP Unseen Handwritten Test (MNIST Test 10,000 + USPS Test 2,007)!
    unseen_hw_acc = None
    unseen_npz_path = Path("/content/v4_unseen_hw_test.npz")
    if unseen_npz_path.exists():
        unp = np.load(unseen_npz_path)
        X_ut = torch.from_numpy(unp["X_test"][:, None, :, :]).to(device)
        y_ut = torch.from_numpy(unp["y_test"]).to(device)
        la_u, yt_u = collect_logits_gpu(net_a, X_ut, y_ut)
        lb_u, _ = collect_logits_gpu(net_b, X_ut, y_ut)
        p_u = best_w_a * torch.softmax(la_u / t_a, dim=1) + best_w_b * torch.softmax(lb_u / t_b, dim=1)
        unseen_hw_acc = float((p_u.argmax(1) == yt_u).float().mean().item())
        print(f"  UNSEEN HW TEST (MNIST+USPS Test, 0% overlap): {unseen_hw_acc*100:.3f}% ({int((p_u.argmax(1)!=yt_u).sum())} errors / {len(yt_u):,})", flush=True)

    print("\n========== v4 HANDWRITTEN+CAMERA DEEP ENSEMBLE EVALUATION ==========", flush=True)
    print(f"  ResNetCBAM48 v4 : val_acc={acc_a*100:.3f}% | T_A={t_a}", flush=True)
    print(f"  ConvNeXtSE48 v4 : val_acc={acc_b*100:.3f}% | T_B={t_b}", flush=True)
    print(f"  ENSEMBLE v4     : val_acc={best_ens_acc*100:.3f}% | macro_f1={macro_f1*100:.3f}% | weights=({best_w_a}, {best_w_b})", flush=True)
    print(f"  Calibration     : NLL={best_ens_nll:.5f} | Mean Conf={mean_conf_correct*100:.2f}% | Noise Recall={noise_recall*100:.2f}%", flush=True)

    ckpt = {
        "models": {"resnet_cbam": state_a, "convnext_se": state_b},
        "metadata": {
            "arch": "ensemble_v3_48",
            "version": "v4_handwritten_boost",
            "patch_size": PATCH_SIZE,
            "num_classes": NUM_CLASSES,
            "noise_class": NOISE_CLASS,
            "ensemble_weights": {"resnet_cbam": best_w_a, "convnext_se": best_w_b},
            "temperatures": {"resnet_cbam": t_a, "convnext_se": t_b},
            "best_val_acc": round(best_ens_acc, 5),
            "unseen_hw_test_acc": round(unseen_hw_acc, 5) if unseen_hw_acc is not None else None,
            "macro_f1": round(macro_f1, 5),
            "resnet_cbam_val_acc": round(acc_a, 5),
            "convnext_se_val_acc": round(acc_b, 5),
            "val_nll": round(best_ens_nll, 5),
            "mean_conf_correct": round(mean_conf_correct, 4),
            "err_1_to_7": int(cm[1, 7]),
            "err_7_to_1": int(cm[7, 1]),
            "noise_recall": round(noise_recall, 5),
            "device": gpu_name,
            "train_time_sec": round(time.perf_counter() - t0, 1),
            "dataset_meta": ds_meta,
            "history": {"resnet_cbam": hist_a, "convnext_se": hist_b},
        },
    }
    out_cnn = Path("/content/digit_cnn.pt")
    torch.save(ckpt, out_cnn)
    print(f"[SAVED] Unified v4 Ensemble -> {out_cnn} ({out_cnn.stat().st_size/1048576:.1f} MB)", flush=True)

    del X_tr, y_tr, X_va, y_va, net_a, net_b
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_knn_v4(
        np.load(DS_DIR / "X_train.npy"),
        np.load(DS_DIR / "y_train.npy"),
        np.load(DS_DIR / "X_val.npy"),
        np.load(DS_DIR / "y_val.npy"),
        ds_meta,
    )
    print("[ALL DONE v4]", flush=True)


def main() -> None:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_label = torch.cuda.get_device_name(0)
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        device_label = f"CPU ({os.cpu_count()} cores, Colab free fallback)"
        torch.set_num_threads(max(1, os.cpu_count() or 2))

    stage = os.environ.get("V4_STAGE", "all").lower().strip()
    print(f"[COLAB v4] stage={stage} | DEVICE={device_label} | CPU={os.cpu_count()} | PyTorch={torch.__version__}", flush=True)
    if stage in ("data", "all"):
        stage_data()
    if stage in ("model_a", "all"):
        stage_model_a(device)
    if stage in ("model_b", "all"):
        stage_model_b_and_finalize(device, device_label)


if __name__ == "__main__":
    main()
