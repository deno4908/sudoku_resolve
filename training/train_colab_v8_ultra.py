"""
Google Colab GPU T4 Flagship Trainer (~1.5-1.7 hours total):
Sudoku OCR v8 ULTRA — 6-Architecture Heterogeneous Super-Ensemble (~18.8M params)
+ GPU Infinite Procedural Domain-Randomization Stream (>10^12 > 1 Billion Unique Variants!)
+ Dual-View Clean-to-Ugly/AR Consistency Regularization + OHEM Focal Polish!

6 Orthogonal Vision Families:
  1. SudokuResNetCBAM48    (3.97M, warm-start from v7)
  2. SudokuConvNeXtSE48    (1.84M, warm-start from v7)
  3. SudokuConvViT48       (4.67M, warm-start from v7)
  4. SudokuDenseECAFast64  (1.68M, warm-start from v7)
  5. SudokuCoordMSNet48    (4.16M, NEW 5th family: CoordConv (x,y) + Multi-Scale Dilated CBAM)
  6. SudokuConvNeXtV2_48   (2.47M, NEW 6th family: 7x7 Depthwise + Global Response Normalization)

Core Pool (~711,000 pure-label 48x48 supersampled glyphs -> ~1.6 GB RAM) x Infinite GPU Physics Stream:
  1. 150,000 588-Font Printed / Thin-UI / Serif / Handwriting-Font Anchor
  2. 240,000 FULL EMNIST Digits Train (real NIST SD19 human writers)
  3.  50,000 QMNIST test50k Extra Real Human Writers (100% DISJOINT from MNIST Test10k & Train!)
  4. 120,000 MNIST Train (60k clean/mild + 60k pencil-paper; NEVER touches MNIST Test!)
  5.  36,455 USPS Train x5 (real degraded postal handwriting; NEVER touches USPS Test!)
  6.  80,000 EXTREME UGLY-HANDWRITING Bezier Scribble Bank (rushed, crooked, broken, double-traced!)
  7.  35,000 Camera-AR & Paper Hard Class-10 Negatives (motion-blurred grids, Moire, L/Gamma corners, notes)

Zero Test Leakage Guarantee:
  NEVER trains on MNIST Test (10,000 / QMNIST test10k), USPS Test (2,007), v3..v7 val samples, or real user photos!
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, "/content")
from digit_models import (
    NOISE_CLASS,
    NUM_CLASSES,
    SudokuConvNeXtSE48,
    SudokuConvNeXtV2_48,
    SudokuConvViT48,
    SudokuCoordMSNet48,
    SudokuDenseECAFast64,
    SudokuResNetCBAM48,
)
from train_colab_v5_super import (
    _load_font_with_weight,
    _render_exact_pipeline_cell,
    _render_gray_ttf,
    _render_hershey,
    apply_elastic_distortion,
    center_digit_patch,
    collect_all_font_specs,
    fit_temperature,
)
from train_colab_v6_handwritten import (
    _apply_pencil_graphite_effects,
    _draw_bezier,
)

PS = 48
DS_V8_DIR = Path("/content/ds_v8")
_W_FONTS = []
_W_UI = []
_W_HW = []
_W_ALL = []


def _init_v8_worker(font_specs):
    global _W_FONTS, _W_UI, _W_HW, _W_ALL
    _W_FONTS, _W_UI, _W_HW, _W_ALL = [], [], [], []
    for fp, wght, cat in font_specs:
        for sz in (44, 58):
            f = _load_font_with_weight(fp, size=sz, wght=wght)
            if f is None:
                continue
            idx = len(_W_FONTS)
            _W_FONTS.append(f)
            _W_ALL.append(idx)
            if cat == 1:
                _W_UI.append(idx)
            elif cat == 2:
                _W_HW.append(idx)


def _to_48_v8(base: np.ndarray, rng: np.random.Generator, style: str = "pencil") -> np.ndarray:
    """Supersampled anti-aliased 48x48 uint8 generator with realistic ugly-handwriting & camera physics."""
    img = base.copy()
    h, w = img.shape[:2]

    if style == "ugly":
        if rng.random() < 0.72:
            img = apply_elastic_distortion(img, rng, alpha_range=(3.5, 9.5), sigma_range=(3.8, 5.8))
        ang = float(rng.uniform(-24.0, 24.0))
        shx = float(rng.uniform(-0.28, 0.28))
        shy = float(rng.uniform(-0.12, 0.12))
        sx = float(rng.uniform(0.65, 1.35))
        sy = float(rng.uniform(0.76, 1.24))
    elif style in ("pencil", "usps"):
        if rng.random() < 0.48:
            img = apply_elastic_distortion(img, rng, alpha_range=(2.0, 6.5), sigma_range=(4.2, 6.2))
        ang = float(rng.uniform(-16.0, 16.0))
        shx = float(rng.uniform(-0.18, 0.18))
        shy = float(rng.uniform(-0.08, 0.08))
        sx = float(rng.uniform(0.74, 1.24))
        sy = float(rng.uniform(0.84, 1.16))
    else:
        if style == "mild" and rng.random() < 0.20:
            img = apply_elastic_distortion(img, rng, alpha_range=(1.2, 3.2), sigma_range=(4.5, 6.0))
        ang = float(rng.uniform(-8.0, 8.0))
        shx = float(rng.uniform(-0.08, 0.08))
        shy = float(rng.uniform(-0.04, 0.04))
        sx = float(rng.uniform(0.86, 1.16))
        sy = float(rng.uniform(0.90, 1.12))

    if style != "clean":
        m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        m[0, 0] *= sx
        m[0, 1] += shx
        m[1, 0] += shy
        m[1, 1] *= sy
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=0)

    if style in ("pencil", "ugly"):
        img = _apply_pencil_graphite_effects(img, rng)
    elif style == "usps" and rng.random() < 0.45:
        lo = int(rng.integers(14, 22))
        img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    elif style == "printed":
        rr = rng.random()
        if rr < 0.18:
            lo = int(rng.integers(18, 40))
            img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
        elif rr < 0.34:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.35, 1.0)))

    ys, xs = np.where(img > 20)
    if ys.size < 8:
        return np.zeros((PS, PS), dtype=np.uint8)
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mv = int(crop.max())
    if 0 < mv < 250:
        crop = np.clip(crop.astype(np.float32) * (255.0 / mv), 0, 255).astype(np.uint8)
    inner_max = 36 if style == "clean" else (int(rng.integers(28, 42)) if style == "ugly" else int(rng.integers(32, 40)))
    pf = center_digit_patch(crop, out_size=PS, inner_max=inner_max)

    if style != "clean":
        if rng.random() < 0.35:
            gamma = float(rng.uniform(0.60, 1.95)) if style in ("pencil", "ugly") else float(rng.uniform(0.75, 1.35))
            pf = np.power(np.clip(pf, 0.0, 1.0), gamma).astype(np.float32)
        if rng.random() < 0.30:
            pf = np.clip(pf + rng.normal(0.0, float(rng.uniform(0.01, 0.045)), size=pf.shape).astype(np.float32), 0.0, 1.0)
    return np.clip(pf * 255.0, 0, 255).astype(np.uint8)


def _gen_printed_v8_worker(args):
    digit, count, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty((count, PS, PS), dtype=np.uint8)
    for i in range(count):
        roll = rng.random()
        if _W_HW and roll < 0.22:
            font = _W_FONTS[_W_HW[int(rng.integers(0, len(_W_HW)))]]
            style = "ugly" if rng.random() < 0.45 else "pencil"
        elif _W_UI and roll < 0.76:
            font = _W_FONTS[_W_UI[int(rng.integers(0, len(_W_UI)))]]
            style = "printed"
        elif _W_ALL:
            font = _W_FONTS[_W_ALL[int(rng.integers(0, len(_W_ALL)))]]
            style = "printed"
        else:
            font = None
            style = "printed"
        if font is not None:
            base = _render_exact_pipeline_cell(digit, font, rng) if rng.random() < 0.52 else _render_gray_ttf(digit, font)
        else:
            base = _render_hershey(digit, rng)
        p = _to_48_v8(base, rng, style=style)
        if np.count_nonzero(p > 20) < 12:
            p = _to_48_v8(_render_hershey(digit, rng), rng, style="printed")
        out[i] = p
    return digit, out


def _draw_wobbly_stroke(canvas: np.ndarray, pts: np.ndarray, thick: int, rng: np.random.Generator, messy: float = 1.0) -> None:
    """Draw intentionally messy/rushed human hand stroke with jitter, variable pressure, & optional double-trace."""
    _draw_bezier(canvas, pts, thick, rng, pressure_var=True)
    if rng.random() < 0.30 * messy:
        # Sketchy re-traced / scribbled double stroke (super common in messy pencil Sudoku!)
        pts2 = pts + rng.uniform(-3.2, 3.2, size=pts.shape).astype(np.float32)
        _draw_bezier(canvas, pts2, max(1, thick - 1), rng, pressure_var=True)


def _generate_ugly_handwriting_bank(count: int = 80000, seed: int = 2028) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize 80,000 EXTREME UGLY / RUSHED / KIDS' / DOCTOR-STYLE handwritten digits covering every real failure mode."""
    rng = np.random.default_rng(seed)
    X = np.empty((count, PS, PS), dtype=np.uint8)
    y = np.empty(count, dtype=np.int64)
    # Extra density on the most notoriously messy/confusable digits (1, 2, 3, 4, 5, 6, 7, 8, 9)
    weights = np.array([0.05, 0.13, 0.10, 0.10, 0.11, 0.12, 0.14, 0.11, 0.07, 0.07], dtype=np.float64)
    weights /= weights.sum()
    digits = rng.choice(10, size=count, p=weights)

    for idx in range(count):
        d = int(digits[idx])
        c = np.zeros((96, 96), dtype=np.uint8)
        thick = int(rng.integers(2, 9))
        messy = float(rng.uniform(0.7, 1.5))
        j = lambda s=6.5: float(rng.uniform(-s * messy, s * messy))

        if d == 6:
            mode = rng.random()
            if mode < 0.55:
                # Ugly slanted/kinked '6' with thin faded top shoulder & tight/squished lower loop
                top_x, top_y = 58 + j(9), 14 + j(5)
                mid_x, mid_y = 24 + j(7), 50 + j(7)
                bot_x, bot_y = 46 + j(7), 81 + j(5)
                rgt_x, rgt_y = 68 + j(8), 62 + j(7)
                cls_x, cls_y = 32 + j(8), 49 + j(7)
                _draw_wobbly_stroke(c, np.array([[top_x, top_y], [28 + j(9), 26 + j(8)], [mid_x, mid_y], [25 + j(6), 76 + j(5)], [bot_x, bot_y]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[bot_x, bot_y], [rgt_x, 82 + j(6)], [rgt_x, rgt_y], [55 + j(7), 44 + j(7)], [cls_x, cls_y]]), thick, rng, messy)
            else:
                # Rushed spiral/open-loop '6' with straight diagonal backstroke
                _draw_wobbly_stroke(c, np.array([[62 + j(8), 14 + j(5)], [36 + j(7), 44 + j(6)], [26 + j(6), 74 + j(5)], [58 + j(7), 80 + j(5)], [68 + j(6), 56 + j(6)], [34 + j(7), 50 + j(6)]]), thick, rng, messy)
        elif d == 5:
            x0, y0 = 32 + j(6), 18 + j(5)
            x1, y1 = 72 + j(7), 16 + j(6)
            xm, ym = 28 + j(6), 44 + j(6)
            # Detached / rushed floating top bar (super common in messy 5s!)
            dx_det = float(rng.uniform(-5, 8)) if rng.random() < 0.45 else 0.0
            _draw_wobbly_stroke(c, np.array([[x0 + dx_det, y0], [(x0 + x1) * 0.5, y0 + j(4)], [x1, y1]]), thick, rng, messy)
            _draw_wobbly_stroke(c, np.array([[x0 + j(3), y0 + j(3)], [xm, ym]]), thick, rng, messy)
            _draw_wobbly_stroke(c, np.array([[xm, ym], [68 + j(8), 43 + j(7)], [72 + j(7), 74 + j(6)], [26 + j(7), 80 + j(6)]]), thick, rng, messy)
        elif d == 1:
            mode = rng.random()
            if mode < 0.36:
                _draw_wobbly_stroke(c, np.array([[48 + j(7), 14 + j(5)], [48 + j(6), 48 + j(6)], [46 + j(7), 82 + j(5)]]), thick, rng, messy)
            elif mode < 0.60:
                # Double-traced ugly '||' or bent hookless '1'
                xb = 46 + j(6)
                gap = float(rng.uniform(3.0, 7.5))
                _draw_bezier(c, np.array([[xb, 16 + j(5)], [xb + j(4), 80 + j(5)]]), max(2, thick - 1), rng)
                _draw_bezier(c, np.array([[xb + gap, 16 + j(5)], [xb + gap + j(4), 80 + j(5)]]), max(2, thick - 1), rng)
            else:
                # Big steep-nose ugly '1' (risk of 1->7 confusion!) with/without messy base
                tx, ty = 52 + j(6), 16 + j(5)
                _draw_wobbly_stroke(c, np.array([[tx - 20 + j(6), ty + 16 + j(6)], [tx, ty]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[tx, ty], [tx + j(5), 81 + j(5)]]), thick, rng, messy)
                if rng.random() < 0.55:
                    _draw_wobbly_stroke(c, np.array([[tx - 16 + j(5), 80 + j(4)], [tx + 16 + j(5), 80 + j(4)]]), thick, rng, messy)
        elif d == 7:
            x0, y0 = 24 + j(7), 18 + j(5)
            x1, y1 = 72 + j(7), 16 + j(5)
            xb, yb = 36 + j(9), 82 + j(5)
            _draw_wobbly_stroke(c, np.array([[x0, y0], [(x0 + x1) * 0.5, y0 + j(5)], [x1, y1]]), thick, rng, messy)
            _draw_wobbly_stroke(c, np.array([[x1, y1], [54 + j(6), 48 + j(6)], [xb, yb]]), thick, rng, messy)
            if rng.random() < 0.60:
                my = 49 + j(6)
                _draw_wobbly_stroke(c, np.array([[30 + j(5), my], [66 + j(5), my + j(4)]]), max(2, thick - 1), rng, messy)
            if rng.random() < 0.35:
                _draw_wobbly_stroke(c, np.array([[x0, y0], [x0 - 3 + j(4), y0 + 14 + j(5)]]), max(2, thick - 1), rng, messy)
        elif d == 4:
            mode = rng.random()
            if mode < 0.55:
                # Messy open-top / U-like '4'
                lx, ly = 30 + j(6), 16 + j(5)
                mx, my = 26 + j(6), 52 + j(6)
                rx = 72 + j(6)
                _draw_wobbly_stroke(c, np.array([[lx, ly], [mx, my]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[mx, my], [rx, my + j(5)]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[56 + j(6), 15 + j(5)], [54 + j(6), 83 + j(5)]]), thick, rng, messy)
            else:
                # Messy closed-triangle '4' (often looks like '9' when written fast!)
                tx, ty = 56 + j(6), 15 + j(5)
                lx, ly = 24 + j(6), 56 + j(6)
                _draw_wobbly_stroke(c, np.array([[tx, ty], [lx, ly]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[lx, ly], [74 + j(6), ly + j(4)]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[tx, ty], [tx + j(5), 83 + j(5)]]), thick, rng, messy)
        elif d == 9:
            # Messy '9' with slightly open or oval upper loop + straight or curly tail
            cx, cy = 48 + j(6), 34 + j(5)
            rx, ry = 17 + j(5), 15 + j(5)
            gap_a = float(rng.uniform(0.0, 0.55)) if rng.random() < 0.35 else 0.0
            ang_pts = np.linspace(gap_a, 2 * math.pi, 24)
            pts_loop = np.stack([cx + rx * np.cos(ang_pts) + rng.uniform(-2.2, 2.2, 24),
                                 cy + ry * np.sin(ang_pts) + rng.uniform(-2.2, 2.2, 24)], axis=1)
            for k in range(len(pts_loop) - 1):
                cv2.line(c, tuple(np.round(pts_loop[k]).astype(int)), tuple(np.round(pts_loop[k + 1]).astype(int)),
                         int(rng.integers(140, 256)), thick, cv2.LINE_AA)
            sx = cx + rx * 0.82
            if rng.random() < 0.55:
                _draw_wobbly_stroke(c, np.array([[sx, cy], [sx - 4 + j(5), 60 + j(5)], [sx - 12 + j(7), 83 + j(5)]]), thick, rng, messy)
            else:
                _draw_wobbly_stroke(c, np.array([[sx, cy], [sx - 2 + j(5), 76 + j(5)], [28 + j(7), 80 + j(5)]]), thick, rng, messy)
        elif d == 2:
            if rng.random() < 0.45:
                # Looped cursive ugly '2' (loop at bottom-left like many real handwritten 2s!)
                _draw_wobbly_stroke(c, np.array([[26 + j(6), 28 + j(6)], [50 + j(7), 10 + j(5)], [70 + j(6), 28 + j(6)], [26 + j(6), 76 + j(5)]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[26 + j(5), 76 + j(5)], [34 + j(5), 62 + j(5)], [42 + j(5), 76 + j(5)], [72 + j(6), 78 + j(6)]]), thick, rng, messy)
            else:
                # Sharp Z-like rushed '2'
                _draw_wobbly_stroke(c, np.array([[26 + j(6), 28 + j(6)], [50 + j(7), 12 + j(5)], [72 + j(6), 28 + j(6)], [26 + j(6), 78 + j(5)]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[26 + j(5), 78 + j(5)], [50 + j(6), 76 + j(5)], [74 + j(6), 79 + j(6)]]), thick, rng, messy)
        elif d == 3:
            if rng.random() < 0.35:
                # Flat-top rushed '3' (can resemble '7' or '5'!)
                _draw_wobbly_stroke(c, np.array([[28 + j(6), 18 + j(5)], [68 + j(6), 17 + j(5)], [42 + j(6), 46 + j(5)]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[42 + j(6), 46 + j(5)], [74 + j(7), 56 + j(6)], [66 + j(6), 82 + j(5)], [26 + j(7), 78 + j(6)]]), thick, rng, messy)
            else:
                _draw_wobbly_stroke(c, np.array([[28 + j(6), 22 + j(6)], [70 + j(7), 15 + j(6)], [66 + j(6), 42 + j(5)], [40 + j(6), 47 + j(5)]]), thick, rng, messy)
                _draw_wobbly_stroke(c, np.array([[40 + j(6), 47 + j(5)], [74 + j(7), 55 + j(6)], [68 + j(7), 82 + j(6)], [26 + j(7), 78 + j(6)]]), thick, rng, messy)
        elif d == 8:
            # Messy uneven-loop or open-top '8'
            for cy_c, ry_c in ((31 + j(4), 14 + j(4)), (63 + j(4), 18 + j(4))):
                cx_c, rx_c = 48 + j(5), 17 + j(5)
                ang_pts = np.linspace(0, 2 * math.pi, 24)
                pts_l = np.stack([cx_c + rx_c * np.cos(ang_pts) + rng.uniform(-2.0, 2.0, 24),
                                  cy_c + ry_c * np.sin(ang_pts) + rng.uniform(-2.0, 2.0, 24)], axis=1)
                for k in range(len(pts_l) - 1):
                    cv2.line(c, tuple(np.round(pts_l[k]).astype(int)), tuple(np.round(pts_l[k + 1]).astype(int)),
                             int(rng.integers(140, 256)), thick, cv2.LINE_AA)
        else:
            cx_c, cy_c = 48 + j(5), 48 + j(5)
            rx_c, ry_c = 19 + j(5), 28 + j(5)
            ang_pts = np.linspace(0, 2 * math.pi, 28)
            pts_l = np.stack([cx_c + rx_c * np.cos(ang_pts) + rng.uniform(-2.0, 2.0, 28),
                              cy_c + ry_c * np.sin(ang_pts) + rng.uniform(-2.0, 2.0, 28)], axis=1)
            for k in range(len(pts_l) - 1):
                cv2.line(c, tuple(np.round(pts_l[k]).astype(int)), tuple(np.round(pts_l[k + 1]).astype(int)),
                         int(rng.integers(140, 256)), thick, cv2.LINE_AA)

        p = _to_48_v8(c, rng, style="ugly")
        if np.count_nonzero(p > 20) < 12:
            p = _to_48_v8(_render_hershey(d, rng), rng, style="pencil")
        X[idx] = p
        y[idx] = d
    return X, y


def _generate_ar_noise_class10(count: int = 35000, seed: int = 8888) -> np.ndarray:
    """35,000 Camera-AR & Paper Hard Class-10 Negatives (motion-blurred grids, Moire stripes, L-corners, mini notes)."""
    rng = np.random.default_rng(seed)
    X = np.empty((count, PS, PS), dtype=np.uint8)
    for i in range(count):
        c = np.zeros((PS, PS), dtype=np.uint8)
        mode = int(rng.integers(0, 7))
        if mode == 0:
            c = np.clip(rng.normal(0.0, float(rng.uniform(2.0, 28.0)), (PS, PS)), 0, 255).astype(np.uint8)
        elif mode == 1:
            # Tilted / motion-blurred Camera AR grid line
            t = int(rng.integers(1, 5))
            v = int(rng.integers(80, 255))
            if rng.random() < 0.6:
                y0 = int(rng.integers(0, PS))
                cv2.line(c, (0, y0), (PS - 1, y0 + int(rng.integers(-6, 7))), v, t)
            if rng.random() < 0.6:
                x0 = int(rng.integers(0, PS))
                cv2.line(c, (x0, 0), (x0 + int(rng.integers(-6, 7)), PS - 1), v, t)
        elif mode == 2:
            # L / Gamma / U / Box cell bevels along rim
            t = int(rng.integers(2, 6))
            v = int(rng.integers(100, 255))
            if rng.random() < 0.7:
                c[:t, :] = v
            if rng.random() < 0.7:
                c[:, :t] = v
            if rng.random() < 0.45:
                c[-t:, :] = v
            if rng.random() < 0.45:
                c[:, -t:] = v
        elif mode == 3:
            # Screen Moire diagonal stripes (pointing phone AR camera at a laptop/monitor!)
            yy, xx = np.mgrid[0:PS, 0:PS].astype(np.float32)
            freq = float(rng.uniform(0.35, 1.15))
            ang = float(rng.uniform(0, math.pi))
            phase = float(rng.uniform(0, 2 * math.pi))
            wave = 0.5 + 0.5 * np.sin((xx * math.cos(ang) + yy * math.sin(ang)) * freq + phase)
            c = np.clip(wave * float(rng.uniform(40, 150)), 0, 255).astype(np.uint8)
        elif mode == 4:
            # Tiny pencil-mark candidate notes ("2 3", "4 7 9")
            y_pos = int(rng.integers(8, 16)) if rng.random() < 0.5 else int(rng.integers(PS - 11, PS - 3))
            txt = f"{int(rng.integers(1, 10))} {int(rng.integers(1, 10))}"
            cv2.putText(c, txt, (int(rng.integers(4, 20)), y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                        float(rng.uniform(0.24, 0.36)), int(rng.integers(110, 240)), 1, cv2.LINE_AA)
        elif mode == 5:
            # Erased pencil ghost smudge / cast shadow blob
            for _ in range(int(rng.integers(1, 5))):
                cx, cy = int(rng.integers(6, PS - 6)), int(rng.integers(6, PS - 6))
                cv2.ellipse(c, (cx, cy), (int(rng.integers(3, 12)), int(rng.integers(3, 12))),
                            float(rng.uniform(0, 180)), 0, 360, int(rng.integers(35, 165)), -1)
            c = cv2.GaussianBlur(c, (7, 7), 0)
        else:
            # Stray neighbor-cell edge fragment sneaking into outer 5px of shaky AR crop
            side = int(rng.integers(0, 4))
            d_txt = str(int(rng.integers(1, 10)))
            pos = [(20, 4), (20, PS + 6), (-8, 30), (PS - 4, 30)][side]
            cv2.putText(c, d_txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, int(rng.integers(120, 255)), 2, cv2.LINE_AA)
        X[i] = c
    return X


def stage_data_v8() -> None:
    """Build ~711,000 pure-label 48x48 core dataset (1.6 GB RAM) + dedicated Ugly/AR Validation Slice!"""
    t0 = time.perf_counter()
    DS_V8_DIR.mkdir(parents=True, exist_ok=True)
    if (DS_V8_DIR / "X_train.npy").exists() and (DS_V8_DIR / "meta.json").exists():
        print("[DATA v8] Reusing existing /content/ds_v8/!", flush=True)
        return

    font_specs = collect_all_font_specs()
    rng = np.random.default_rng(80808)
    chunks_x: list[np.ndarray] = []
    chunks_y: list[np.ndarray] = []

    # 1. 150,000 588-Font Printed / Thin-UI / Serif / Handwriting-Font Anchor
    t_f = time.perf_counter()
    tasks = [(d, 15000, 81000 + d * 131) for d in range(10)]
    with ProcessPoolExecutor(max_workers=2, initializer=_init_v8_worker, initargs=(font_specs,)) as ex:
        for d, arr in ex.map(_gen_printed_v8_worker, tasks):
            chunks_x.append(arr)
            chunks_y.append(np.full(len(arr), d, dtype=np.int64))
    print(f"[DATA v8] 150,000 588-font anchor done ({time.perf_counter()-t_f:.1f}s)", flush=True)

    # 2. 120,000 MNIST Train (60k clean/mild + 60k ugly/pencil; NEVER touches MNIST Test!)
    m_tr = datasets.MNIST("/content/mnist_data", train=True, download=True)
    mx, my = m_tr.data.numpy(), m_tr.targets.numpy().astype(np.int64)
    m_buf = np.empty((len(mx) * 2, PS, PS), dtype=np.uint8)
    m_lbl = np.empty((len(mx) * 2,), dtype=np.int64)
    for i in range(len(mx)):
        up = cv2.resize(mx[i], (64, 64), interpolation=cv2.INTER_CUBIC)
        m_buf[2 * i] = _to_48_v8(up, rng, style="clean" if rng.random() < 0.25 else "mild")
        m_buf[2 * i + 1] = _to_48_v8(up, rng, style="ugly" if rng.random() < 0.45 else "pencil")
        m_lbl[2 * i] = my[i]
        m_lbl[2 * i + 1] = my[i]
    chunks_x.append(m_buf)
    chunks_y.append(m_lbl)
    del m_tr, mx, my
    print(f"[DATA v8] MNIST Train x2: {len(m_buf):,}", flush=True)

    # 3. NEW: 50,000 QMNIST test50k Extra Real Human Writers (100% DISJOINT from MNIST Test10k & Train!)
    n_qm = 0
    try:
        qm = datasets.QMNIST("/content/qmnist_data", what="test50k", download=True)
        qx = qm.data.numpy()
        qy = qm.targets[:, 0].numpy().astype(np.int64) if qm.targets.ndim == 2 else qm.targets.numpy().astype(np.int64)
        q_buf = np.empty((len(qx), PS, PS), dtype=np.uint8)
        for i in range(len(qx)):
            up = cv2.resize(qx[i], (64, 64), interpolation=cv2.INTER_CUBIC)
            q_buf[i] = _to_48_v8(up, rng, style="mild" if (i & 1) == 0 else "ugly")
        chunks_x.append(q_buf)
        chunks_y.append(qy)
        n_qm = len(q_buf)
        del qm, qx
        print(f"[DATA v8] NEW QMNIST test50k Real Human Writers (0% MNIST Test overlap!): {n_qm:,}", flush=True)
    except Exception as exc:
        print(f"[DATA v8] QMNIST test50k skipped ({exc}); continuing cleanly.", flush=True)

    # 4. 36,455 USPS Train x5 (NEVER touches USPS Test!)
    u_tr = datasets.USPS("/content/usps_data", train=True, download=True)
    ux, uy = np.asarray(u_tr.data, dtype=np.uint8), np.asarray(u_tr.targets, dtype=np.int64)
    u_buf = np.empty((len(ux) * 5, PS, PS), dtype=np.uint8)
    u_lbl = np.empty((len(ux) * 5,), dtype=np.int64)
    idx_u = 0
    for rep in range(5):
        st = "clean" if rep == 0 else ("usps" if rep < 3 else "ugly")
        for i in range(len(ux)):
            up = cv2.resize(ux[i], (64, 64), interpolation=cv2.INTER_CUBIC)
            u_buf[idx_u] = _to_48_v8(up, rng, style=st)
            u_lbl[idx_u] = uy[i]
            idx_u += 1
    chunks_x.append(u_buf)
    chunks_y.append(u_lbl)
    del u_tr, ux, uy
    print(f"[DATA v8] USPS Train x5: {len(u_buf):,}", flush=True)

    # 5. FULL 240,000 EMNIST Digits Train (real NIST SD19 human writers — upright transposed!)
    em = datasets.EMNIST("/content/emnist_data", split="digits", train=True, download=True)
    ex_raw, ey_raw = em.data.numpy(), em.targets.numpy().astype(np.int64)
    em_buf = np.empty((len(ex_raw), PS, PS), dtype=np.uint8)
    for i in range(len(ex_raw)):
        up = cv2.resize(ex_raw[i].T, (64, 64), interpolation=cv2.INTER_CUBIC)
        r_m = i % 3
        st = "mild" if r_m == 0 else ("pencil" if r_m == 1 else "ugly")
        em_buf[i] = _to_48_v8(up, rng, style=st)
    chunks_x.append(em_buf)
    chunks_y.append(ey_raw)
    del em, ex_raw
    print(f"[DATA v8] FULL EMNIST Digits Train: {len(em_buf):,}", flush=True)

    # 6. 80,000 EXTREME UGLY-HANDWRITING Bezier Scribble Bank
    ug_x, ug_y = _generate_ugly_handwriting_bank(count=80000, seed=2028)
    chunks_x.append(ug_x)
    chunks_y.append(ug_y)
    print(f"[DATA v8] Extreme Ugly-Handwriting Bezier Bank: {len(ug_x):,}", flush=True)

    # 7. 35,000 Camera-AR & Paper Hard Class-10 Negatives
    n10_x = _generate_ar_noise_class10(count=35000, seed=8888)
    chunks_x.append(n10_x)
    chunks_y.append(np.full(len(n10_x), NOISE_CLASS, dtype=np.int64))
    print(f"[DATA v8] Camera-AR Hard Class-10 Negatives: {len(n10_x):,}", flush=True)

    X_all = np.concatenate(chunks_x, axis=0)
    y_all = np.concatenate(chunks_y, axis=0)
    del chunks_x, chunks_y
    gc.collect()

    # Stratified split: 27,500 Val (2,500 per class) + ~684,000 Train!
    tr_idx_l, va_idx_l = [], []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_all == cls)[0]
        rng.shuffle(ci)
        n_va = min(2500, max(1200, int(len(ci) * 0.042)))
        va_idx_l.append(ci[:n_va])
        tr_idx_l.append(ci[n_va:])
    tr_idx = np.concatenate(tr_idx_l)
    va_idx = np.concatenate(va_idx_l)
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)

    X_val = X_all[va_idx].copy()
    y_val = y_all[va_idx].copy()
    np.save(DS_V8_DIR / "X_val.npy", X_val)
    np.save(DS_V8_DIR / "y_val.npy", y_val)

    # Save 11,000 balanced v8_val_sample.npz for local soup & benchmark!
    sv_idx = np.concatenate([np.where(y_val == cls)[0][:1000] for cls in range(NUM_CLASSES)])
    np.savez_compressed("/content/v8_val_sample.npz", X_val=X_val[sv_idx], y_val=y_val[sv_idx])
    del X_val, y_val
    gc.collect()

    mm_tr = np.lib.format.open_memmap(DS_V8_DIR / "X_train.npy", mode="w+", dtype=np.uint8, shape=(len(tr_idx), PS, PS))
    for s in range(0, len(tr_idx), 32768):
        mm_tr[s : s + 32768] = X_all[tr_idx[s : s + 32768]]
    mm_tr.flush()
    del mm_tr
    np.save(DS_V8_DIR / "y_train.npy", y_all[tr_idx])
    del X_all, y_all
    gc.collect()

    meta = {
        "patch_size": PS,
        "train_size": int(len(tr_idx)),
        "val_size": int(len(va_idx)),
        "num_font_variants": int(len(font_specs)),
        "qmnist_extra_real_writers": int(n_qm),
        "procedural_stream_space": ">10^12 (>1B effective GPU procedural variants)",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (DS_V8_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[STAGE DATA v8 DONE] train={len(tr_idx):,} | val={len(va_idx):,} | qmnist={n_qm:,} | {meta['elapsed_sec']}s", flush=True)


# =============================================================================
# GPU Infinite Procedural Ugly-Handwriting + Camera-AR Physics Stream (>10^12)
# =============================================================================

_BASE_GRID_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_base_grid(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if dev not in _BASE_GRID_CACHE:
        lin = torch.linspace(-1.0, 1.0, PS, device=dev)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        _BASE_GRID_CACHE[dev] = (gx.unsqueeze(0), gy.unsqueeze(0))  # (1, H, W)
    return _BASE_GRID_CACHE[dev]


def _gpu_infinite_ugly_ar_stream(xb: torch.Tensor, heavy_prob: float = 0.62) -> torch.Tensor:
    """Vectorized 100%-GPU procedural generator creating >10^12 unique Ugly-Handwriting & Camera-AR variants:
      - Random projective trapezoid perspective warp (simulates 35-45 deg handheld phone Camera AR!)
      - Random severe slant/shear + rotation + aspect squash + off-center AR quad jitter
      - Continuous non-linear elastic handwriting deformation field (wobbly/messy kids' & doctor handwriting!)
      - Directional handheld Camera AR Motion Blur & Lens Defocus Blur
      - Screen Moire stripes + Specular Glare gradient + Low-light ISO noise
      - Sketchy double-trace pencil ghost + variable stroke thickness (min/max pool) + stroke dropout + AR rim line
    """
    B, _, H, W = xb.shape
    dev = xb.device
    gx0, gy0 = _get_base_grid(dev)  # (1, H, W)

    # Decide per-sample intensity: 56% heavy Ugly/AR, 26% mild jitter, 18% pure razor-sharp anchor!
    r_mode = torch.rand(B, 1, 1, device=dev)
    is_heavy = (r_mode < heavy_prob).float()
    is_mild = ((r_mode >= heavy_prob) & (r_mode < (heavy_prob + 0.26))).float()
    scale_mag = 1.0 * is_heavy + 0.28 * is_mild  # 18% get exact 0.0 warp to keep 660-Font & clean HW razor-sharp!

    # 1. Projective Perspective + Affine Slant/Rotation/Scale/Off-Center AR Jitter via single grid_sample!
    ang = (torch.empty(B, 1, 1, device=dev).uniform_(-0.42, 0.42)) * scale_mag  # up to +-24 deg
    ca, sa = torch.cos(ang), torch.sin(ang)
    shx = torch.empty(B, 1, 1, device=dev).uniform_(-0.30, 0.30) * scale_mag
    shy = torch.empty(B, 1, 1, device=dev).uniform_(-0.10, 0.10) * scale_mag
    sx = 1.0 + torch.empty(B, 1, 1, device=dev).uniform_(-0.24, 0.26) * scale_mag
    sy = 1.0 + torch.empty(B, 1, 1, device=dev).uniform_(-0.20, 0.22) * scale_mag
    tx = torch.empty(B, 1, 1, device=dev).uniform_(-0.15, 0.15) * scale_mag  # AR quad off-center jitter!
    ty = torch.empty(B, 1, 1, device=dev).uniform_(-0.15, 0.15) * scale_mag
    # Projective trapezoid tilt (Camera AR viewing angle!)
    px = torch.empty(B, 1, 1, device=dev).uniform_(-0.18, 0.18) * is_heavy
    py = torch.empty(B, 1, 1, device=dev).uniform_(-0.18, 0.18) * is_heavy

    denom = (1.0 + px * gx0 + py * gy0).clamp(min=0.55)
    u = ((ca * gx0 - sa * gy0 + shx * gy0) * sx + tx) / denom
    v = ((sa * gx0 + ca * gy0 + shy * gx0) * sy + ty) / denom

    # 2. Continuous Non-Linear Elastic Ugly-Handwriting Warp (smooth 5x5 -> 48x48 displacement field)
    el_mask = (torch.rand(B, 1, 1, device=dev) < 0.65).float() * is_heavy
    dx_low = torch.empty(B, 1, 5, 5, device=dev).uniform_(-0.13, 0.13)
    dy_low = torch.empty(B, 1, 5, 5, device=dev).uniform_(-0.13, 0.13)
    dx_f = F.interpolate(dx_low, size=(H, W), mode="bicubic", align_corners=False).squeeze(1) * el_mask
    dy_f = F.interpolate(dy_low, size=(H, W), mode="bicubic", align_corners=False).squeeze(1) * el_mask

    grid = torch.stack([u + dx_f, v + dy_f], dim=-1)  # (B, H, W, 2)
    out = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # 3. Variable Pen/Pencil Stroke Thickness (hairline ballpoint erode vs chunky marker dilate)
    r_th = torch.rand(B, 1, 1, 1, device=dev)
    dil = F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
    ero = 1.0 - F.max_pool2d(1.0 - out, kernel_size=3, stride=1, padding=1)
    out = torch.where((r_th < 0.18) & (is_heavy.unsqueeze(1) > 0.5), 0.55 * dil + 0.45 * out, out)
    out = torch.where((r_th > 0.80) & (is_heavy.unsqueeze(1) > 0.5), torch.maximum(ero, 0.30 * out), out)

    # 4. Sketchy Double-Trace Pencil Scribble (random 18% of heavy samples)
    if torch.rand(1, device=dev).item() < 0.65:
        sdx = int(torch.randint(-2, 3, (1,)).item())
        sdy = int(torch.randint(-2, 3, (1,)).item())
        if sdx != 0 or sdy != 0:
            ghost = torch.roll(out, shifts=(sdy, sdx), dims=(2, 3)) * 0.70
            g_sel = (torch.rand(B, 1, 1, 1, device=dev) < 0.22) & (is_heavy.unsqueeze(1) > 0.5)
            out = torch.where(g_sel, torch.maximum(out, ghost), out)

    # 5. Real Camera AR Directional Motion Blur & Defocus Lens Blur (vectorized depthwise conv!)
    r_blur = torch.rand(1, device=dev).item()
    if r_blur < 0.55:
        b_sel = (torch.rand(B, 1, 1, 1, device=dev) < 0.36) & (is_heavy.unsqueeze(1) > 0.5)
        if r_blur < 0.32:
            # Random-angle 5px directional motion blur kernel
            k = torch.zeros(1, 1, 5, 5, device=dev)
            bmode = int(torch.randint(0, 4, (1,)).item())
            if bmode == 0:
                k[0, 0, 2, :] = 0.20
            elif bmode == 1:
                k[0, 0, :, 2] = 0.20
            elif bmode == 2:
                for t in range(5):
                    k[0, 0, t, t] = 0.20
            else:
                for t in range(5):
                    k[0, 0, t, 4 - t] = 0.20
            blurred = F.conv2d(out, k, padding=2)
        else:
            # Soft 3x3 defocus lens blur
            k3 = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32, device=dev).view(1, 1, 3, 3) / 16.0
            blurred = F.conv2d(out, k3, padding=1)
        out = torch.where(b_sel, blurred, out)

    # 6. Camera AR Screen Moire Stripes + Specular Glare / Uneven Pencil Pressure Field
    p_grid = torch.empty(B, 1, 4, 4, device=dev).uniform_(0.35, 1.25)
    p_grid[:, :, 1:3, 1:3] = p_grid[:, :, 1:3, 1:3].clamp(min=0.60)
    p_field = F.interpolate(p_grid, size=(H, W), mode="bicubic", align_corners=False)
    p_sel = (torch.rand(B, 1, 1, 1, device=dev) < 0.45) & (is_heavy.unsqueeze(1) > 0.5)
    out = torch.where(p_sel, (out * p_field).clamp(0.0, 1.0), out)

    if torch.rand(1, device=dev).item() < 0.35:
        freq = float(torch.empty(1, device=dev).uniform_(6.0, 16.0).item())
        ang_m = float(torch.empty(1, device=dev).uniform_(0.0, math.pi).item())
        moire = (0.5 + 0.5 * torch.sin((gx0 * math.cos(ang_m) + gy0 * math.sin(ang_m)) * freq)) * 0.22
        m_sel = (torch.rand(B, 1, 1, 1, device=dev) < 0.22) & (is_heavy.unsqueeze(1) > 0.5)
        out = torch.where(m_sel, (out + moire.unsqueeze(1)).clamp(0.0, 1.0), out)

    # 7. Gamma Contrast + ISO Sensor Noise + Broken Stroke Occlusion + AR Intruding Edge Line
    not_anchor = (scale_mag > 0.05).unsqueeze(1)
    gammas = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.68, 1.48)
    g_sel = (torch.rand(B, 1, 1, 1, device=dev) < 0.42) & not_anchor
    out = torch.where(g_sel, out.clamp(1e-5, 1.0).pow(gammas), out)

    n_sel = ((torch.rand(B, 1, 1, 1, device=dev) < 0.38) & not_anchor).float()
    noise_std = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.015, 0.065) * (0.4 + 0.6 * is_heavy.unsqueeze(1))
    out = (out + torch.randn_like(out) * noise_std * n_sel).clamp(0.0, 1.0)

    if torch.rand(1, device=dev).item() < 0.55:
        eh = int(torch.randint(3, 10, (1,)).item())
        ew = int(torch.randint(3, 10, (1,)).item())
        ey = int(torch.randint(6, H - eh - 6, (1,)).item())
        ex = int(torch.randint(6, W - ew - 6, (1,)).item())
        e_mask = (torch.rand(B, device=dev) < 0.24) & (is_heavy.view(-1) > 0.5)
        out[e_mask, :, ey : ey + eh, ex : ex + ew] = 0.0

    # Intruding 1-2px AR border grid line on outer edge (trains CoordMSNet & all nets to ignore AR edge bleed!)
    if torch.rand(1, device=dev).item() < 0.40:
        side = int(torch.randint(0, 4, (1,)).item())
        t_rim = int(torch.randint(1, 3, (1,)).item())
        rim_sel = (torch.rand(B, device=dev) < 0.20) & (is_heavy.view(-1) > 0.5)
        val_r = float(torch.empty(1, device=dev).uniform_(0.28, 0.72).item())
        if side == 0:
            out[rim_sel, :, :t_rim, :] = out[rim_sel, :, :t_rim, :].clamp(min=val_r)
        elif side == 1:
            out[rim_sel, :, -t_rim:, :] = out[rim_sel, :, -t_rim:, :].clamp(min=val_r)
        elif side == 2:
            out[rim_sel, :, :, :t_rim] = out[rim_sel, :, :, :t_rim].clamp(min=val_r)
        else:
            out[rim_sel, :, :, -t_rim:] = out[rim_sel, :, :, -t_rim:].clamp(min=val_r)

    return out


@torch.inference_mode()
def collect_logits_48(net: nn.Module, X_u8: np.ndarray, device: torch.device, bs: int = 512) -> torch.Tensor:
    net.eval()
    outs = []
    for i in range(0, len(X_u8), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X_u8[i : i + bs])).to(device, non_blocking=True).float().unsqueeze(1) * (1.0 / 255.0)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outs.append(net(xb).float().cpu())
    return torch.cat(outs, dim=0)


def _update_ema(ema_net: nn.Module, net: nn.Module, decay: float, step: int) -> None:
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for pe, p in zip(ema_net.parameters(), net.parameters()):
            pe.mul_(eff_decay).add_(p, alpha=1.0 - eff_decay)
        for be, b in zip(ema_net.buffers(), net.buffers()):
            be.copy_(b)


def _train_one_v8(
    name: str,
    net: nn.Module,
    save_path: Path,
    X_tr_u8: torch.Tensor,
    y_tr_all: torch.Tensor,
    X_val: np.ndarray,
    y_val: torch.Tensor,
    X660: np.ndarray,
    y660: torch.Tensor,
    Xhw: np.ndarray,
    yhw: torch.Tensor,
    device: torch.device,
    base_epochs: int,
    polish_epochs: int,
    lr: float,
    samples_per_ep: int = 400000,
    batch_size: int = 512,
    is_warmstart: bool = True,
) -> dict:
    if save_path.exists():
        ck_ex = torch.load(save_path, map_location="cpu", weights_only=False)
        if ck_ex.get("completed", False):
            print(f"[{name}] Already completed at {save_path}, skipping!", flush=True)
            return ck_ex["model_state_dict"]

    n_tr = len(y_tr_all)
    eff_n = min(n_tr, samples_per_ep)
    n_steps = eff_n // batch_size
    net = net.to(device=device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1.5e-2)
    total_epochs = base_epochs + polish_epochs
    total_steps = n_steps * base_epochs
    warmup_steps = min(180 if is_warmstart else 320, n_steps // 3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(
        f"\n=== v8-ULTRA {name} ({base_epochs}+{polish_epochs} ep, {eff_n:,}/ep from {n_tr:,} x >1B GPU stream, warm={is_warmstart}, lr={lr}, params={sum(p.numel() for p in net.parameters())/1e6:.2f}M) ===",
        flush=True,
    )
    best_val_err, best_val_nll, best_sd = 10**9, float("inf"), None
    global_step, ema_step = 0, 0

    for ep in range(1, total_epochs + 1):
        t_ep = time.perf_counter()
        is_polish = ep > base_epochs
        if ep == base_epochs + 1:
            if best_sd is not None:
                net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                ema.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            opt = torch.optim.AdamW(net.parameters(), lr=lr * 0.14, weight_decay=8e-3)
            polish_steps = n_steps * polish_epochs
            pol_step = 0

        net.train()
        perm_all = torch.randperm(n_tr)[:eff_n]
        last_log = time.perf_counter()

        for step in range(1, n_steps + 1):
            idx = perm_all[(step - 1) * batch_size : step * batch_size]
            xb_raw = X_tr_u8[idx].to(device, non_blocking=True).float().unsqueeze(1).mul_(1.0 / 255.0)
            yb = y_tr_all[idx].to(device, non_blocking=True)

            if not is_polish:
                global_step += 1
                if global_step <= warmup_steps:
                    cur_lr = lr * (global_step / max(warmup_steps, 1))
                else:
                    prog = (global_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                    cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            else:
                pol_step += 1
                prog = pol_step / max(polish_steps, 1)
                cur_lr = (lr * 0.14) * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            xb = _gpu_infinite_ugly_ar_stream(xb_raw, heavy_prob=0.58 if not is_polish else 0.50).to(memory_format=torch.channels_last)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if not is_polish and np.random.rand() < (0.16 if is_warmstart else 0.24):
                    lam = float(np.random.beta(0.25, 0.25))
                    perm = torch.randperm(xb.size(0), device=device)
                    logits = net(lam * xb + (1.0 - lam) * xb[perm])
                    loss = lam * F.cross_entropy(logits, yb, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(
                        logits, yb[perm], label_smoothing=0.03
                    )
                else:
                    logits = net(xb)
                    if is_polish:
                        # OHEM Focal Hard-Example Polish + Dual-View Clean->Ugly/AR Consistency KL Loss!
                        ce_raw = F.cross_entropy(logits, yb, label_smoothing=0.008, reduction="none")
                        with torch.no_grad():
                            pt = torch.softmax(logits.float(), dim=1).gather(1, yb.unsqueeze(1)).squeeze(1).clamp(0.04, 1.0)
                            w_hard = 1.0 + 0.85 * torch.pow(1.0 - pt, 1.5)
                        loss = (ce_raw * w_hard).mean()
                        if (step & 1) == 0:
                            # Purity-guarded Dual-View Clean->Ugly/AR Consistency KL Loss!
                            with torch.no_grad():
                                clean_p = torch.softmax(ema(xb_raw.to(memory_format=torch.channels_last)).float() / 1.5, dim=1)
                                ok_m = (clean_p.argmax(1) == yb).float()
                            kl_per = F.kl_div(
                                F.log_softmax(logits.float() / 1.5, dim=1),
                                clean_p,
                                reduction="none",
                            ).sum(dim=1) * (1.5 * 1.5)
                            loss_cons = (kl_per * ok_m).sum() / ok_m.sum().clamp(min=1.0)
                            loss = loss + 0.35 * loss_cons
                    else:
                        loss = F.cross_entropy(logits, yb, label_smoothing=0.03)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            ema_step += 1
            _update_ema(ema, net, decay=0.997 if not is_polish else 0.994, step=ema_step)

            if time.perf_counter() - last_log >= 40.0:
                print(f"  .. [{name}] Ep {ep}/{total_epochs} step {step}/{n_steps} ({time.perf_counter()-t_ep:.0f}s)", flush=True)
                last_log = time.perf_counter()

        lv = collect_logits_48(ema, X_val, device)
        verr = int((lv.argmax(1) != y_val).sum())
        vnll = float(F.cross_entropy(lv, y_val).item())
        vacc = 100.0 * (1.0 - verr / len(y_val))

        l660 = collect_logits_48(ema, X660, device)
        e660 = int((l660.argmax(1) != y660).sum())
        lhw = collect_logits_48(ema, Xhw, device)
        em = int((lhw[:10000].argmax(1) != yhw[:10000]).sum())
        eu = int((lhw[10000:].argmax(1) != yhw[10000:]).sum())

        mark = ""
        if (verr < best_val_err) or (verr == best_val_err and vnll < best_val_nll) or (is_polish and verr <= best_val_err + 6 and vnll < best_val_nll - 0.002):
            best_val_err, best_val_nll = verr, vnll
            best_sd = {k: v.detach().cpu().contiguous().clone() for k, v in ema.state_dict().items()}
            torch.save(
                {"model_state_dict": best_sd, "name": name, "best_val_err": best_val_err, "best_val_nll": best_val_nll, "completed": (ep == total_epochs)},
                save_path,
            )
            mark = " [BEST+SAVED]"
        print(
            f"  [{name} | {'POL' if is_polish else 'FT '}] Ep {ep}/{total_epochs} ({time.perf_counter()-t_ep:.1f}s) | v8_val={vacc:.3f}% ({verr}err, nll={vnll:.4f}) | 660f={e660}err | HW={em+eu}err(M={em},U={eu}){mark}",
            flush=True,
        )

    assert best_sd is not None
    torch.save({"model_state_dict": best_sd, "name": name, "best_val_err": best_val_err, "best_val_nll": best_val_nll, "completed": True}, save_path)
    del net, ema, opt
    torch.cuda.empty_cache()
    return best_sd


def _load_v8_train_and_monitors():
    X_tr_u8 = torch.from_numpy(np.load(DS_V8_DIR / "X_train.npy"))
    y_tr_all = torch.from_numpy(np.load(DS_V8_DIR / "y_train.npy")).long()
    X_val = np.load(DS_V8_DIR / "X_val.npy")
    y_val = torch.from_numpy(np.load(DS_V8_DIR / "y_val.npy")).long()

    v3 = np.load("/content/v3_val_sample.npz", allow_pickle=True)
    X660 = v3["X_val"]
    y660 = torch.from_numpy(v3["y_val"].astype(np.int64)).long()
    m_te = datasets.MNIST("/content/mnist_data", train=False, download=True)
    u_te = datasets.USPS("/content/usps_data", train=False, download=True)
    mx, my = m_te.data.numpy(), m_te.targets.numpy().astype(np.int64)
    ux, uy = np.asarray(u_te.data, dtype=np.uint8), np.asarray(u_te.targets, dtype=np.int64)
    Xhw = np.empty((len(mx) + len(ux), 48, 48), dtype=np.uint8)
    for i in range(len(mx)):
        ys, xs = np.where(mx[i] > 20)
        crop = mx[i][ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if ys.size > 4 else mx[i]
        Xhw[i] = np.clip(center_digit_patch(crop, out_size=48, inner_max=36) * 255.0, 0, 255).astype(np.uint8)
    for i in range(len(ux)):
        ys, xs = np.where(ux[i] > 20)
        crop = ux[i][ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if ys.size > 4 else ux[i]
        Xhw[len(mx) + i] = np.clip(center_digit_patch(crop, out_size=48, inner_max=36) * 255.0, 0, 255).astype(np.uint8)
    yhw = torch.from_numpy(np.concatenate([my, uy], axis=0)).long()
    ds_meta = json.loads((DS_V8_DIR / "meta.json").read_text(encoding="utf-8"))
    return X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, ds_meta


def stage_train_v8(part: str = "all") -> None:
    """Train 6 Orthogonal Vision Families in checkpointed ~45m + ~48m sub-stages on Colab Tesla T4!"""
    t_all = time.perf_counter()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, ds_meta = _load_v8_train_and_monitors()

    if part in ("all", "a"):
        ck_v7 = torch.load("/content/digit_cnn_v7_init.pt", map_location="cpu", weights_only=False)
        v7_md = ck_v7["models"]

        # 1. ResNetCBAM48 (~9.8 min: 2 base + 1 polish @ 350k/ep)
        m1 = SudokuResNetCBAM48(NUM_CLASSES); m1.load_state_dict(v7_md["resnet_cbam"])
        _train_one_v8("ResNetCBAM48_v8", m1, Path("/content/v8_m1.pt"), X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device, base_epochs=2, polish_epochs=1, lr=2.4e-4, samples_per_ep=350000, batch_size=512, is_warmstart=True)

        # 2. ConvNeXtSE48 (~13.0 min: 2 base + 1 polish @ 350k/ep)
        m2 = SudokuConvNeXtSE48(NUM_CLASSES); m2.load_state_dict(v7_md["convnext_se"])
        _train_one_v8("ConvNeXtSE48_v8", m2, Path("/content/v8_m2.pt"), X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device, base_epochs=2, polish_epochs=1, lr=2.2e-4, samples_per_ep=350000, batch_size=512, is_warmstart=True)

        # 3. ConvViT48 (~9.5 min: 2 base + 1 polish @ 350k/ep)
        m3 = SudokuConvViT48(NUM_CLASSES, img_size=48); m3.load_state_dict(v7_md["conv_vit"])
        _train_one_v8("ConvViT48_v8", m3, Path("/content/v8_m3.pt"), X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device, base_epochs=2, polish_epochs=1, lr=1.8e-4, samples_per_ep=350000, batch_size=512, is_warmstart=True)

        # 4. DenseECA48 (~12.0 min: 2 base + 1 polish @ 200k/ep)
        m4 = SudokuDenseECAFast64(NUM_CLASSES); m4.load_state_dict(v7_md["dense_eca"])
        _train_one_v8("DenseECA48_v8", m4, Path("/content/v8_m4.pt"), X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device, base_epochs=2, polish_epochs=1, lr=2.2e-4, samples_per_ep=200000, batch_size=512, is_warmstart=True)

        if part == "a":
            print(f"\n[PART A DONE] Models 1..4 saved to /content/v8_m1..4.pt ({(time.perf_counter()-t_all)/60.0:.1f} min)!", flush=True)
            return

    if part in ("all", "b"):
        # 5. BRAND-NEW 5th Family: CoordMSNet48 (~21.5 min: 5 base + 1 polish @ 300k/ep = 1.80M streamed samples!)
        m5 = SudokuCoordMSNet48(NUM_CLASSES, img_size=48)
        _train_one_v8("CoordMSNet48_v8", m5, Path("/content/v8_m5.pt"), X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device, base_epochs=5, polish_epochs=1, lr=2.2e-3, samples_per_ep=300000, batch_size=512, is_warmstart=False)

        # 6. BRAND-NEW 6th Family: ConvNeXtV2_48 (~21.5 min: 5 base + 1 polish @ 300k/ep = 1.80M streamed samples!)
        m6 = SudokuConvNeXtV2_48(NUM_CLASSES)
        _train_one_v8("ConvNeXtV2_48_v8", m6, Path("/content/v8_m6.pt"), X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device, base_epochs=5, polish_epochs=1, lr=2.0e-3, samples_per_ep=300000, batch_size=512, is_warmstart=False)

    sd_1 = torch.load("/content/v8_m1.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    sd_2 = torch.load("/content/v8_m2.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    sd_3 = torch.load("/content/v8_m3.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    sd_4 = torch.load("/content/v8_m4.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    sd_5 = torch.load("/content/v8_m5.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    sd_6 = torch.load("/content/v8_m6.pt", map_location="cpu", weights_only=False)["model_state_dict"]

    del X_tr_u8, y_tr_all
    gc.collect()

    # Calibrate ALL 6 architectures strictly on v8_val!
    specs = [
        ("resnet_cbam", SudokuResNetCBAM48(NUM_CLASSES), sd_1),
        ("convnext_se", SudokuConvNeXtSE48(NUM_CLASSES), sd_2),
        ("conv_vit", SudokuConvViT48(NUM_CLASSES, img_size=48), sd_3),
        ("dense_eca", SudokuDenseECAFast64(NUM_CLASSES), sd_4),
        ("coord_ms", SudokuCoordMSNet48(NUM_CLASSES, img_size=48), sd_5),
        ("convnext_v2", SudokuConvNeXtV2_48(NUM_CLASSES), sd_6),
    ]
    temps, pv_d, p6_d, ph_d = {}, {}, {}, {}
    for key, net_i, sd_i in specs:
        net_i.load_state_dict(sd_i)
        net_i = net_i.to(device).eval()
        lv = collect_logits_48(net_i, X_val, device)
        l6 = collect_logits_48(net_i, X660, device)
        lh = collect_logits_48(net_i, Xhw, device)
        t = round(float(fit_temperature(lv, y_val)), 3)
        temps[key] = t
        pv_d[key] = torch.softmax(lv / t, dim=1)
        p6_d[key] = torch.softmax(l6 / t, dim=1)
        ph_d[key] = torch.softmax(lh / t, dim=1)
        ev = int((lv.argmax(1) != y_val).sum())
        e6 = int((l6.argmax(1) != y660).sum())
        em = int((lh[:10000].argmax(1) != yhw[:10000]).sum())
        eu = int((lh[10000:].argmax(1) != yhw[10000:]).sum())
        print(f"  [INDIV 6-ARCH] {key:14s} T={t:.3f} | v8_val={100*(1-ev/len(y_val)):.3f}% ({ev}err) | 660f={e6}err | HW={em+eu}err(M={em},U={eu})", flush=True)
        del net_i
        torch.cuda.empty_cache()

    keys = [s[0] for s in specs]
    rng = np.random.default_rng(88)
    cands = [[1 / 6] * 6, [0.22, 0.14, 0.20, 0.12, 0.18, 0.14], [0.24, 0.12, 0.22, 0.10, 0.18, 0.14]]
    for _ in range(700):
        w = rng.uniform(0.06, 0.35, size=6)
        cands.append((w / w.sum()).tolist())
    best_err, best_nll, best_w = 10**9, float("inf"), [0.22, 0.14, 0.20, 0.12, 0.18, 0.14]
    for w in cands:
        pv = sum(wi * pv_d[k] for wi, k in zip(w, keys))
        ev = int((pv.argmax(1) != y_val).sum())
        nll = float(F.nll_loss(torch.log(pv.clamp(min=1e-7)), y_val).item())
        if ev < best_err or (ev == best_err and nll < best_nll):
            best_err, best_nll, best_w = ev, nll, [round(float(x), 4) for x in w]
    ws = sum(best_w)
    best_w = [round(x / ws, 4) for x in best_w]
    w_map = {k: wi for k, wi in zip(keys, best_w)}

    p6 = sum(w_map[k] * p6_d[k] for k in keys)
    ph = sum(w_map[k] * ph_d[k] for k in keys)
    e6 = int((p6.argmax(1) != y660).sum())
    em = int((ph[:10000].argmax(1) != yhw[:10000]).sum())
    eu = int((ph[10000:].argmax(1) != yhw[10000:]).sum())

    print("\n========== v8 ULTRA 6-ARCH SUPER-ENSEMBLE RAW SUMMARY ==========", flush=True)
    print(f"  Total Time       : {(time.perf_counter()-t_all)/60.0:.1f} min", flush=True)
    print(f"  v8_val ({len(y_val):,}) : {100*(1-best_err/len(y_val)):.3f}% ({best_err} err, NLL={best_nll:.5f})", flush=True)
    print(f"  weights          : {w_map}", flush=True)
    print(f"  temperatures     : {temps}", flush=True)
    print(f"  660-Font (6,600) : {100*(1-e6/len(y660)):.3f}% ({e6} err)", flush=True)
    print(f"  Unseen HW (12007): {100*(1-(em+eu)/len(yhw)):.3f}% ({em+eu} err: MNIST={em}, USPS={eu})", flush=True)

    meta = {
        "arch": "ensemble_v8_48",
        "version": "v8_ultra_6arch_raw",
        "patch_size": PS,
        "num_classes": NUM_CLASSES,
        "noise_class": NOISE_CLASS,
        "ensemble_weights": w_map,
        "temperatures": temps,
        "best_val_acc": round(1.0 - best_err / len(y_val), 5),
        "val_nll": round(best_nll, 5),
        "v3_660font_val_acc": round(1.0 - e6 / len(y660), 5),
        "v3_660font_errors": e6,
        "unseen_hw_test_acc": round(1.0 - (em + eu) / len(yhw), 5),
        "unseen_hw_errors": em + eu,
        "unseen_mnist_errors": em,
        "unseen_usps_errors": eu,
        "dataset_meta": ds_meta,
    }
    torch.save(
        {
            "models": {
                "resnet_cbam": sd_1,
                "convnext_se": sd_2,
                "conv_vit": sd_3,
                "dense_eca": sd_4,
                "coord_ms": sd_5,
                "convnext_v2": sd_6,
            },
            "metadata": meta,
        },
        "/content/digit_cnn_v8_raw.pt",
    )
    print("[SAVED] /content/digit_cnn_v8_raw.pt!", flush=True)


def main() -> None:
    stage = os.environ.get("V8_STAGE", "data").strip().lower()
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[COLAB v8 ULTRA] stage={stage} | DEVICE={dev} | CPU={os.cpu_count()} | PyTorch={torch.__version__}", flush=True)

    if stage == "data":
        stage_data_v8()
    elif stage == "train_v8":
        stage_train_v8("all")
    elif stage == "train_v8_a":
        stage_train_v8("a")
    elif stage == "train_v8_b":
        stage_train_v8("b")
    else:
        raise ValueError(f"Unknown V8_STAGE: {stage}")


if __name__ == "__main__":
    main()
