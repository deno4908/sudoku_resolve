"""
Google Colab GPU T4 Flagship Trainer:
Sudoku OCR v7 ("Apex") — 64x64 4-Architecture Heterogeneous Super-Ensemble (~23.7M params)
+ High-Capacity Distilled Single-Backbone Student (SudokuApexStudent64, 10.92M params)!

Dataset (~600,000 native 64x64 leak-free samples):
  1. 120,000 588+ Font Printed / Thin-UI / Serif / Handwriting-Font Anchor (native 64x64 + micro-cell scale jitter)
  2. 240,000 FULL EMNIST Digits Train (4x v6! 120k clean/mild + 120k graphite pencil/paper/ruled-line)
  3. 120,000 MNIST Train (60k clean/mild + 60k graphite pencil/paper/glare/ruled-line)
  4.  43,746 USPS Train x6 (degraded low-res postal scans)
  5. ~30,000 SVHN Real-World Camera Digits (Train split ONLY, filtered strictly for clean centered single digits!)
  6.  40,000 Targeted Hard-Pair Hand-Drawn Bezier + Lined-Notebook-Paper + Broken/Crossed Strokes
  7.  25,000 Class-10 Hard Negatives (erased smudges, L/Gamma/box corners, pencil-mark notes, ruled intersections)

Zero Test Leakage Guarantee:
  NEVER trains on MNIST Test (10,000), USPS Test (2,007), v3_val_sample (6,600),
  v4/v5/v6 val samples, or ANY real user board!

7 Independent Resumable Stages (set V7_STAGE env var):
  data | m1_resnet | m2_convnextv2 | m3_convvit | m4_denseeca | distill_student | calibrate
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
    PATCH_SIZE_V7,
    SudokuApexStudent64,
    SudokuConvNeXtSE48,
    SudokuConvNeXtV2_64,
    SudokuConvViT48,
    SudokuConvViT64,
    SudokuDenseECA64,
    SudokuDenseECAFast64,
    SudokuResNetCBAM48,
    SudokuResNetCBAM64,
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

PS = PATCH_SIZE_V7  # 64
DS_V7_DIR = Path("/content/ds_v7")
_W_FONTS = []
_W_UI = []
_W_HW = []
_W_ALL = []


def _init_v7_worker(font_specs):
    global _W_FONTS, _W_UI, _W_HW, _W_ALL
    _W_FONTS, _W_UI, _W_HW, _W_ALL = [], [], [], []
    for fp, wght, cat in font_specs:
        for sz in (46, 62):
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


def _to_64_v7(base: np.ndarray, rng: np.random.Generator, style: str = "pencil") -> np.ndarray:
    """Standardize any white-on-black digit crop into crisp 64x64 uint8 with domain-faithful physics.

    style: 'clean' | 'mild' | 'pencil' | 'usps' | 'printed' | 'svhn'
    """
    img = base.copy()
    h, w = img.shape[:2]

    if style in ("pencil", "usps") and rng.random() < 0.48:
        img = apply_elastic_distortion(img, rng, alpha_range=(2.2, 6.8), sigma_range=(4.4, 6.4))
    elif style == "mild" and rng.random() < 0.20:
        img = apply_elastic_distortion(img, rng, alpha_range=(1.2, 3.2), sigma_range=(4.5, 6.0))

    if style == "pencil":
        ang = float(rng.uniform(-16.0, 16.0))
        shx = float(rng.uniform(-0.18, 0.18))
        shy = float(rng.uniform(-0.08, 0.08))
        sx = float(rng.uniform(0.74, 1.25))
        sy = float(rng.uniform(0.84, 1.16))
    elif style == "usps":
        ang = float(rng.uniform(-10.0, 10.0))
        shx = float(rng.uniform(-0.11, 0.11))
        shy = float(rng.uniform(-0.05, 0.05))
        sx = float(rng.uniform(0.84, 1.18))
        sy = float(rng.uniform(0.88, 1.14))
    elif style == "svhn":
        ang = float(rng.uniform(-9.0, 9.0))
        shx = float(rng.uniform(-0.10, 0.10))
        shy = float(rng.uniform(-0.04, 0.04))
        sx = float(rng.uniform(0.86, 1.16))
        sy = float(rng.uniform(0.90, 1.12))
    else:
        ang = float(rng.uniform(-7.5, 7.5))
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

    if style == "pencil":
        img = _apply_pencil_graphite_effects(img, rng)
    elif style == "usps" and rng.random() < 0.45:
        lo = int(rng.integers(14, 22))
        img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    elif style == "printed":
        r_res = rng.random()
        if r_res < 0.18:
            # Multi-scale resolution jitter: mimics 16x16 / 25x25 / 100x100 tiny cells or 48->64 upscaling
            lo = int(rng.integers(18, 44))
            img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
        elif r_res < 0.36:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.35, 1.05)))

    ys, xs = np.where(img > 20)
    if ys.size < 10:
        return np.zeros((PS, PS), dtype=np.uint8)
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mv = int(crop.max())
    if 0 < mv < 250:
        crop = np.clip(crop.astype(np.float32) * (255.0 / mv), 0, 255).astype(np.uint8)
    inner_max = 48 if style == "clean" else int(rng.integers(42, 54))
    pf = center_digit_patch(crop, out_size=PS, inner_max=inner_max)

    if style != "clean":
        if rng.random() < 0.36:
            gamma = float(rng.uniform(0.64, 1.90)) if style == "pencil" else float(rng.uniform(0.75, 1.38))
            pf = np.power(np.clip(pf, 0.0, 1.0), gamma).astype(np.float32)
        if rng.random() < 0.32:
            pf = np.clip(pf + rng.normal(0.0, float(rng.uniform(0.01, 0.045)), size=pf.shape).astype(np.float32), 0.0, 1.0)
        # Occasional stray notebook ruled line remnant or grid stub on pencil style
        if style == "pencil":
            rr = rng.random()
            if rr < 0.12:
                side, t, val = int(rng.integers(0, 4)), int(rng.integers(1, 4)), float(rng.uniform(0.20, 0.68))
                if side == 0:
                    pf[:t, :] = np.maximum(pf[:t, :], val)
                elif side == 1:
                    pf[-t:, :] = np.maximum(pf[-t:, :], val)
                elif side == 2:
                    pf[:, :t] = np.maximum(pf[:, :t], val)
                else:
                    pf[:, -t:] = np.maximum(pf[:, -t:], val)
            elif rr < 0.20:
                # Faint horizontal notebook ruled line crossing background
                ry = int(rng.integers(10, PS - 10))
                lh = int(rng.integers(1, 3))
                val = float(rng.uniform(0.14, 0.42))
                pf[ry : ry + lh, :] = np.maximum(pf[ry : ry + lh, :], val)
    return np.clip(pf * 255.0, 0, 255).astype(np.uint8)


def _gen_printed_v7_worker(args):
    digit, count, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty((count, PS, PS), dtype=np.uint8)
    for i in range(count):
        roll = rng.random()
        if _W_HW and roll < 0.20:
            font = _W_FONTS[_W_HW[int(rng.integers(0, len(_W_HW)))]]
            style = "pencil" if rng.random() < 0.65 else "mild"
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
        p = _to_64_v7(base, rng, style=style)
        if np.count_nonzero(p > 20) < 16:
            p = _to_64_v7(_render_hershey(digit, rng), rng, style="printed")
        out[i] = p
    return digit, out


def _generate_handdrawn_bank_64(count: int = 40000, seed: int = 2027) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize 40,000 high-res 64x64 Bezier hand-drawn confusion-pair strokes (6<->5, 1<->7, 4<->9, 3<->8, 2<->7)."""
    rng = np.random.default_rng(seed)
    X = np.empty((count, PS, PS), dtype=np.uint8)
    y = np.empty(count, dtype=np.int64)
    # Extra emphasis on hardest real-world confusion digits (6, 5, 1, 7, 4, 9, 2, 3, 8, 0)
    weights = np.array([0.05, 0.14, 0.09, 0.09, 0.11, 0.12, 0.15, 0.11, 0.07, 0.07], dtype=np.float64)
    weights /= weights.sum()
    digits = rng.choice(10, size=count, p=weights)

    for idx in range(count):
        d = int(digits[idx])
        c = np.zeros((96, 96), dtype=np.uint8)
        thick = int(rng.integers(3, 8))
        j = lambda s=4.0: float(rng.uniform(-s, s))

        if d == 6:
            # High curved/kinked top hook + closed or slightly-open bottom loop (crucial 6 vs 5 disambiguation!)
            top_x = 56 + j(8)
            top_y = 14 + j(4)
            mid_x = 24 + j(6)
            mid_y = 48 + j(7)
            bot_x = 46 + j(6)
            bot_y = 80 + j(4)
            rgt_x = 68 + j(7)
            rgt_y = 62 + j(6)
            cls_x = 34 + j(7)
            cls_y = 49 + j(6)
            pts1 = np.array([[top_x, top_y], [28 + j(8), 24 + j(7)], [mid_x, mid_y], [26 + j(5), 76 + j(4)], [bot_x, bot_y]])
            pts2 = np.array([[bot_x, bot_y], [rgt_x, 82 + j(5)], [rgt_x, rgt_y], [56 + j(6), 44 + j(6)], [cls_x, cls_y]])
            _draw_bezier(c, pts1, thick, rng)
            _draw_bezier(c, pts2, thick, rng)
        elif d == 5:
            # Distinct flat/slanted top bar + sharp left vertical corner + open lower belly
            x0, y0 = 32 + j(5), 18 + j(4)
            x1, y1 = 68 + j(6), 17 + j(5)
            xm, ym = 30 + j(5), 44 + j(5)
            pts_top = np.array([[x0, y0], [(x0 + x1) * 0.5, y0 + j(3)], [x1, y1]])
            pts_stem = np.array([[x0 + j(2), y0 + j(2)], [xm, ym]])
            pts_belly = np.array([[xm, ym], [66 + j(7), 44 + j(6)], [70 + j(6), 74 + j(5)], [28 + j(6), 79 + j(5)]])
            _draw_bezier(c, pts_top, thick, rng)
            _draw_bezier(c, pts_stem, thick, rng)
            _draw_bezier(c, pts_belly, thick, rng)
        elif d == 1:
            mode = rng.random()
            if mode < 0.42:
                # Pure straight/slanted vertical stroke
                pts = np.array([[48 + j(6), 14 + j(4)], [48 + j(5), 48 + j(5)], [47 + j(6), 82 + j(4)]])
                _draw_bezier(c, pts, thick, rng)
            elif mode < 0.68:
                # Double-traced '||' pencil '1' (like img1_paper (2,4)!)
                x_base = 46 + j(5)
                gap = float(rng.uniform(3.0, 6.5))
                _draw_bezier(c, np.array([[x_base, 16 + j(4)], [x_base + j(3), 80 + j(4)]]), max(2, thick - 1), rng)
                _draw_bezier(c, np.array([[x_base + gap, 16 + j(4)], [x_base + gap + j(3), 80 + j(4)]]), max(2, thick - 1), rng)
            else:
                # Classic serif '1' with steep nose + optional base
                tx, ty = 50 + j(5), 16 + j(4)
                _draw_bezier(c, np.array([[tx - 16 + j(5), ty + 14 + j(5)], [tx, ty]]), thick, rng)
                _draw_bezier(c, np.array([[tx, ty], [tx + j(4), 80 + j(4)]]), thick, rng)
                if rng.random() < 0.55:
                    _draw_bezier(c, np.array([[tx - 15 + j(4), 80 + j(3)], [tx + 15 + j(4), 80 + j(3)]]), thick, rng)
        elif d == 7:
            x0, y0 = 26 + j(6), 18 + j(4)
            x1, y1 = 68 + j(6), 17 + j(4)
            xb, yb = 38 + j(8), 81 + j(4)
            _draw_bezier(c, np.array([[x0, y0], [(x0 + x1) * 0.5, y0 + j(3)], [x1, y1]]), thick, rng)
            _draw_bezier(c, np.array([[x1, y1], [54 + j(5), 48 + j(5)], [xb, yb]]), thick, rng)
            if rng.random() < 0.55:
                # European crossbar
                my = 49 + j(5)
                _draw_bezier(c, np.array([[34 + j(4), my], [64 + j(4), my + j(3)]]), max(2, thick - 1), rng)
            if rng.random() < 0.30:
                _draw_bezier(c, np.array([[x0, y0], [x0 - 2 + j(3), y0 + 12 + j(4)]]), max(2, thick - 1), rng)
        elif d == 4:
            if rng.random() < 0.55:
                # Open-top handwritten '4'
                lx, ly = 32 + j(5), 17 + j(4)
                mx, my = 28 + j(5), 52 + j(5)
                rx = 68 + j(5)
                _draw_bezier(c, np.array([[lx, ly], [mx, my]]), thick, rng)
                _draw_bezier(c, np.array([[mx, my], [rx, my + j(3)]]), thick, rng)
                _draw_bezier(c, np.array([[56 + j(5), 16 + j(4)], [55 + j(5), 82 + j(4)]]), thick, rng)
            else:
                # Closed triangular '4'
                tx, ty = 56 + j(5), 16 + j(4)
                lx, ly = 26 + j(5), 56 + j(5)
                _draw_bezier(c, np.array([[tx, ty], [lx, ly]]), thick, rng)
                _draw_bezier(c, np.array([[lx, ly], [72 + j(5), ly + j(3)]]), thick, rng)
                _draw_bezier(c, np.array([[tx, ty], [tx + j(4), 82 + j(4)]]), thick, rng)
        elif d == 9:
            # Closed upper loop + descending stem (straight or hooked)
            cx, cy = 48 + j(5), 34 + j(4)
            rx, ry = 17 + j(4), 15 + j(4)
            ang_pts = np.linspace(0, 2 * math.pi, 24)
            pts_loop = np.stack([cx + rx * np.cos(ang_pts) + rng.uniform(-1.5, 1.5, 24),
                                 cy + ry * np.sin(ang_pts) + rng.uniform(-1.5, 1.5, 24)], axis=1)
            for k in range(len(pts_loop) - 1):
                cv2.line(c, tuple(np.round(pts_loop[k]).astype(int)), tuple(np.round(pts_loop[k + 1]).astype(int)),
                         int(rng.integers(150, 256)), thick, cv2.LINE_AA)
            sx = cx + rx * 0.85
            if rng.random() < 0.55:
                _draw_bezier(c, np.array([[sx, cy], [sx - 4 + j(4), 60 + j(4)], [sx - 12 + j(6), 82 + j(4)]]), thick, rng)
            else:
                _draw_bezier(c, np.array([[sx, cy], [sx - 2 + j(4), 76 + j(4)], [30 + j(6), 80 + j(4)]]), thick, rng)
        elif d == 2:
            _draw_bezier(c, np.array([[28 + j(5), 30 + j(5)], [48 + j(6), 12 + j(4)], [70 + j(5), 28 + j(6)], [28 + j(5), 78 + j(4)]]), thick, rng)
            _draw_bezier(c, np.array([[28 + j(4), 78 + j(4)], [50 + j(5), 77 + j(4)], [72 + j(5), 78 + j(5)]]), thick, rng)
        elif d == 3:
            _draw_bezier(c, np.array([[30 + j(5), 22 + j(5)], [68 + j(6), 15 + j(5)], [66 + j(5), 42 + j(4)], [42 + j(5), 47 + j(4)]]), thick, rng)
            _draw_bezier(c, np.array([[42 + j(5), 47 + j(4)], [72 + j(6), 54 + j(5)], [68 + j(6), 80 + j(5)], [28 + j(6), 77 + j(5)]]), thick, rng)
        elif d == 8:
            for cy_c, ry_c in ((32 + j(3), 15 + j(3)), (63 + j(3), 17 + j(3))):
                cx_c, rx_c = 48 + j(4), 17 + j(4)
                ang_pts = np.linspace(0, 2 * math.pi, 24)
                pts_l = np.stack([cx_c + rx_c * np.cos(ang_pts), cy_c + ry_c * np.sin(ang_pts)], axis=1)
                for k in range(len(pts_l) - 1):
                    cv2.line(c, tuple(np.round(pts_l[k]).astype(int)), tuple(np.round(pts_l[k + 1]).astype(int)),
                             int(rng.integers(150, 256)), thick, cv2.LINE_AA)
        else:
            cx_c, cy_c = 48 + j(4), 48 + j(4)
            rx_c, ry_c = 19 + j(4), 28 + j(4)
            ang_pts = np.linspace(0, 2 * math.pi, 28)
            pts_l = np.stack([cx_c + rx_c * np.cos(ang_pts), cy_c + ry_c * np.sin(ang_pts)], axis=1)
            for k in range(len(pts_l) - 1):
                cv2.line(c, tuple(np.round(pts_l[k]).astype(int)), tuple(np.round(pts_l[k + 1]).astype(int)),
                         int(rng.integers(150, 256)), thick, cv2.LINE_AA)

        p = _to_64_v7(c, rng, style="pencil")
        if np.count_nonzero(p > 20) < 16:
            p = _to_64_v7(_render_hershey(d, rng), rng, style="pencil")
        X[idx] = p
        y[idx] = d
    return X, y


def _generate_noise_class10_64(count: int = 25000, seed: int = 7777) -> np.ndarray:
    """Generate 25,000 Class-10 hard negatives at 64x64 (grid lines, L/Gamma/box corners, mini notes, paper smudges)."""
    rng = np.random.default_rng(seed)
    X = np.empty((count, PS, PS), dtype=np.uint8)
    for i in range(count):
        c = np.zeros((PS, PS), dtype=np.uint8)
        mode = int(rng.integers(0, 6))
        if mode == 0:
            # Blank + faint paper grain / Gaussian sensor noise
            c = np.clip(rng.normal(0.0, float(rng.uniform(2.0, 22.0)), (PS, PS)), 0, 255).astype(np.uint8)
        elif mode == 1:
            # Grid line / notebook ruled line / L-corner / box border artifact
            t = int(rng.integers(1, 5))
            v = int(rng.integers(80, 255))
            if rng.random() < 0.5:
                y0 = int(rng.integers(0, PS))
                cv2.line(c, (0, y0), (PS - 1, y0 + int(rng.integers(-3, 4))), v, t)
            if rng.random() < 0.6:
                x0 = int(rng.integers(0, PS))
                cv2.line(c, (x0, 0), (x0 + int(rng.integers(-3, 4)), PS - 1), v, t)
        elif mode == 2:
            # L / Gamma / U border frame along outer rim
            t = int(rng.integers(2, 6))
            v = int(rng.integers(100, 255))
            if rng.random() < 0.7:
                c[:t, :] = v
            if rng.random() < 0.7:
                c[:, :t] = v
            if rng.random() < 0.4:
                c[-t:, :] = v
            if rng.random() < 0.4:
                c[:, -t:] = v
        elif mode == 3:
            # Erased pencil ghost smudge / faint blob
            for _ in range(int(rng.integers(1, 5))):
                cx, cy = int(rng.integers(8, PS - 8)), int(rng.integers(8, PS - 8))
                cv2.ellipse(
                    c, (cx, cy), (int(rng.integers(3, 14)), int(rng.integers(3, 14))),
                    float(rng.uniform(0, 180)), 0, 360, int(rng.integers(35, 160)), -1
                )
            c = cv2.GaussianBlur(c, (7, 7), 0)
        elif mode == 4:
            # Tiny Sudoku pencil-mark candidate note pair in top/bottom corner
            y_pos = int(rng.integers(10, 20)) if rng.random() < 0.5 else int(rng.integers(PS - 14, PS - 4))
            txt = f"{int(rng.integers(1, 10))} {int(rng.integers(1, 10))}"
            cv2.putText(c, txt, (int(rng.integers(6, 26)), y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                        float(rng.uniform(0.30, 0.46)), int(rng.integers(120, 240)), 1, cv2.LINE_AA)
        else:
            # Scattered dust specks / tiny stray fragments
            for _ in range(int(rng.integers(2, 10))):
                cv2.circle(c, (int(rng.integers(2, PS - 2)), int(rng.integers(2, PS - 2))),
                           int(rng.integers(1, 4)), int(rng.integers(70, 230)), -1)
        X[i] = c
    return X


def _extract_clean_svhn_train(max_keep: int = 34000, seed: int = 31415) -> tuple[np.ndarray, np.ndarray]:
    """Download SVHN Train ONLY and filter strictly for crisp centered single-digit real-world camera crops."""
    rng = np.random.default_rng(seed)
    try:
        sv = datasets.SVHN("/content/svhn_data", split="train", download=True)
    except Exception as exc:
        print(f"[DATA v7] SVHN download skipped ({exc}); continuing without SVHN.", flush=True)
        return np.empty((0, PS, PS), dtype=np.uint8), np.empty((0,), dtype=np.int64)

    # sv.data is (N, 3, 32, 32) uint8 RGB; labels in 0..9 (torchvision maps SVHN '10' -> 0 already!)
    imgs_rgb = np.transpose(sv.data, (0, 2, 3, 1))
    labels = np.asarray(sv.labels, dtype=np.int64) % 10
    order = rng.permutation(len(labels))
    kept_x: list[np.ndarray] = []
    kept_y: list[int] = []

    for idx in order:
        if len(kept_x) >= max_keep:
            break
        rgb = imgs_rgb[idx]
        # Crop strictly to center 72% horizontally to strip adjacent house digits on left/right edges!
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        sub = bgr[2:30, 5:27]  # 28x22 focused on center digit
        lab = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB).astype(np.float32)
        border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        de = np.sqrt(
            (lab[:, :, 0] - bg[0]) ** 2
            + ((lab[:, :, 1] - bg[1]) * 1.25) ** 2
            + ((lab[:, :, 2] - bg[2]) * 1.25) ** 2
        )
        p98, p50 = float(np.percentile(de, 98)), float(np.percentile(de, 50))
        if (p98 - p50) < 26.0:
            continue
        de_u8 = np.clip((de - p50) / max(p98 - p50, 1.0) * 255.0, 0, 255).astype(np.uint8)
        _, bw = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg_frac = float(np.count_nonzero(bw)) / float(bw.size)
        if not (0.08 <= fg_frac <= 0.62):
            continue
        # Keep only centered component(s) touching the inner 60% zone
        num_l, lmap, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
        clean = np.zeros_like(bw)
        sh, sw = bw.shape
        for l_id in range(1, num_l):
            area = int(stats[l_id, cv2.CC_STAT_AREA])
            cx, cy = float(cents[l_id][0]), float(cents[l_id][1])
            if area >= 12 and (sw * 0.18 <= cx <= sw * 0.82) and (sh * 0.12 <= cy <= sh * 0.88):
                clean[lmap == l_id] = 255
        if cv2.countNonZero(clean) < 18:
            continue
        soft = cv2.bitwise_and(de_u8, cv2.dilate(clean, np.ones((3, 3), np.uint8), iterations=1))
        up = cv2.resize(soft, (64, 64), interpolation=cv2.INTER_CUBIC)
        p = _to_64_v7(up, rng, style="svhn")
        if np.count_nonzero(p > 20) >= 24:
            kept_x.append(p)
            kept_y.append(int(labels[idx]))

    if not kept_x:
        return np.empty((0, PS, PS), dtype=np.uint8), np.empty((0,), dtype=np.int64)
    return np.stack(kept_x, axis=0), np.array(kept_y, dtype=np.int64)


def stage_data_v7() -> None:
    """Generate ~600,000 native 64x64 strictly leak-free multi-source dataset to /content/ds_v7/."""
    t0 = time.perf_counter()
    DS_V7_DIR.mkdir(parents=True, exist_ok=True)
    if (DS_V7_DIR / "X_train.npy").exists() and (DS_V7_DIR / "meta.json").exists():
        print("[DATA v7] Reusing existing /content/ds_v7/!", flush=True)
        return

    font_specs = collect_all_font_specs()
    rng = np.random.default_rng(70707)
    chunks_x: list[np.ndarray] = []
    chunks_y: list[np.ndarray] = []

    # 1. 150,000 native 64x64 588-font Printed / UI / Handwriting-Font Anchor (2.5x v6, 100% pure labels!)
    t_f = time.perf_counter()
    tasks = [(d, 15000, 71000 + d * 131) for d in range(10)]
    with ProcessPoolExecutor(max_workers=2, initializer=_init_v7_worker, initargs=(font_specs,)) as ex:
        for d, arr in ex.map(_gen_printed_v7_worker, tasks):
            chunks_x.append(arr)
            chunks_y.append(np.full(len(arr), d, dtype=np.int64))
    print(f"[DATA v7] 150,000 64x64 588-font printed/UI anchor done ({time.perf_counter()-t_f:.1f}s)", flush=True)

    # 2. 120,000 MNIST Train (60k clean/mild + 60k pencil-paper; NEVER touches MNIST Test!)
    m_tr = datasets.MNIST("/content/mnist_data", train=True, download=True)
    mx = m_tr.data.numpy()
    my = m_tr.targets.numpy().astype(np.int64)
    m_buf = np.empty((len(mx) * 2, PS, PS), dtype=np.uint8)
    m_lbl = np.empty((len(mx) * 2,), dtype=np.int64)
    for i in range(len(mx)):
        up = cv2.resize(mx[i], (PS, PS), interpolation=cv2.INTER_CUBIC)
        m_buf[2 * i] = _to_64_v7(up, rng, style="clean" if rng.random() < 0.25 else "mild")
        m_buf[2 * i + 1] = _to_64_v7(up, rng, style="pencil")
        m_lbl[2 * i] = my[i]
        m_lbl[2 * i + 1] = my[i]
    chunks_x.append(m_buf)
    chunks_y.append(m_lbl)
    del m_tr, mx, my
    print(f"[DATA v7] MNIST Train x2 (clean/mild + pencil-paper): {len(m_buf):,}", flush=True)

    # 3. 43,746 USPS Train x6 (NEVER touches USPS Test!)
    u_tr = datasets.USPS("/content/usps_data", train=True, download=True)
    ux = np.asarray(u_tr.data, dtype=np.uint8)
    uy = np.asarray(u_tr.targets, dtype=np.int64)
    u_buf = np.empty((len(ux) * 6, PS, PS), dtype=np.uint8)
    u_lbl = np.empty((len(ux) * 6,), dtype=np.int64)
    idx_u = 0
    for rep in range(6):
        st = "clean" if rep == 0 else ("usps" if rep < 4 else "pencil")
        for i in range(len(ux)):
            up = cv2.resize(ux[i], (PS, PS), interpolation=cv2.INTER_CUBIC)
            u_buf[idx_u] = _to_64_v7(up, rng, style=st)
            u_lbl[idx_u] = uy[i]
            idx_u += 1
    chunks_x.append(u_buf)
    chunks_y.append(u_lbl)
    del u_tr, ux, uy
    print(f"[DATA v7] USPS Train x6: {len(u_buf):,}", flush=True)

    # 4. FULL 240,000 EMNIST Digits Train (4x v6!! Upright-transposed real NIST handwriting!)
    em = datasets.EMNIST("/content/emnist_data", split="digits", train=True, download=True)
    ex_raw = em.data.numpy()
    ey_raw = em.targets.numpy().astype(np.int64)
    n_em = len(ex_raw)
    em_buf = np.empty((n_em, PS, PS), dtype=np.uint8)
    for i in range(n_em):
        # EMNIST images are transposed relative to upright orientation
        up = cv2.resize(ex_raw[i].T, (PS, PS), interpolation=cv2.INTER_CUBIC)
        st = "mild" if (i & 1) == 0 else "pencil"
        em_buf[i] = _to_64_v7(up, rng, style=st)
    chunks_x.append(em_buf)
    chunks_y.append(ey_raw)
    del em, ex_raw
    print(f"[DATA v7] FULL EMNIST Digits Train (4x v6): {n_em:,}", flush=True)

    # 5. Pure-Label Policy: skip noisy adjacent-digit SVHN house crops (eliminates ~10% label noise!)
    sv_x = np.empty((0, PS, PS), dtype=np.uint8)
    print("[DATA v7] Pure-label mode active (0 noisy SVHN crops -> crisp printed + handwriting!)", flush=True)

    # 6. 40,000 Targeted Hard-Pair Hand-Drawn Bezier + Lined-Paper Strokes
    hd_x, hd_y = _generate_handdrawn_bank_64(count=40000, seed=2027)
    chunks_x.append(hd_x)
    chunks_y.append(hd_y)
    print(f"[DATA v7] Hand-Drawn Confusion-Pair Bezier Bank: {len(hd_x):,}", flush=True)

    # 7. 25,000 Class-10 Hard Negatives
    n10_x = _generate_noise_class10_64(count=25000, seed=7777)
    chunks_x.append(n10_x)
    chunks_y.append(np.full(len(n10_x), NOISE_CLASS, dtype=np.int64))
    print(f"[DATA v7] Class-10 Hard Negatives: {len(n10_x):,}", flush=True)

    X_all = np.concatenate(chunks_x, axis=0)
    y_all = np.concatenate(chunks_y, axis=0)
    del chunks_x, chunks_y
    gc.collect()

    # Stratified 95.5% Train / 4.5% Val split (~28,000 Val)
    tr_idx_l, va_idx_l = [], []
    for cls in range(NUM_CLASSES):
        c_idx = np.where(y_all == cls)[0]
        rng.shuffle(c_idx)
        n_va = min(2500, max(1000, int(len(c_idx) * 0.045)))
        va_idx_l.append(c_idx[:n_va])
        tr_idx_l.append(c_idx[n_va:])
    tr_idx = np.concatenate(tr_idx_l)
    va_idx = np.concatenate(va_idx_l)
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)

    X_val = X_all[va_idx].copy()
    y_val = y_all[va_idx].copy()
    np.save(DS_V7_DIR / "X_val.npy", X_val)
    np.save(DS_V7_DIR / "y_val.npy", y_val)

    # Save 11,000-sample balanced v7_val_sample.npz for local evaluation & soup calibration
    sv_idx_l = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_val == cls)[0]
        sv_idx_l.append(ci[:1000])
    sv_idx = np.concatenate(sv_idx_l)
    np.savez_compressed("/content/v7_val_sample.npz", X_val=X_val[sv_idx], y_val=y_val[sv_idx])
    del X_val, y_val
    gc.collect()

    # Stream X_train directly into a .npy memmap file so peak RAM stays < 5.5 GB!
    mm_tr = np.lib.format.open_memmap(DS_V7_DIR / "X_train.npy", mode="w+", dtype=np.uint8, shape=(len(tr_idx), PS, PS))
    for s in range(0, len(tr_idx), 32768):
        mm_tr[s : s + 32768] = X_all[tr_idx[s : s + 32768]]
    mm_tr.flush()
    del mm_tr
    np.save(DS_V7_DIR / "y_train.npy", y_all[tr_idx])
    del X_all, y_all
    gc.collect()

    meta = {
        "patch_size": PS,
        "train_size": int(len(tr_idx)),
        "val_size": int(len(va_idx)),
        "num_font_variants": int(len(font_specs)),
        "svhn_samples": int(len(sv_x)),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (DS_V7_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[STAGE DATA v7 DONE] train={len(tr_idx):,} | val={len(va_idx):,} | fonts={len(font_specs)} | {meta['elapsed_sec']}s",
        flush=True,
    )


class MemmapU8Dataset(torch.utils.data.Dataset):
    """Memory-mapped 64x64 uint8 dataset with fast vectorized random GPU-ready tensor output."""

    def __init__(self, x_path: Path, y_path: Path, augment: bool = False) -> None:
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        img = np.array(self.X[idx], dtype=np.float32) * (1.0 / 255.0)
        if self.augment:
            # Lightweight on-the-fly micro-shift / brightness / random erasing for infinite variety
            if np.random.rand() < 0.45:
                dx = int(np.random.randint(-3, 4))
                dy = int(np.random.randint(-3, 4))
                img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
                if dy > 0:
                    img[:dy, :] = 0.0
                elif dy < 0:
                    img[dy:, :] = 0.0
                if dx > 0:
                    img[:, :dx] = 0.0
                elif dx < 0:
                    img[:, dx:] = 0.0
            if np.random.rand() < 0.35:
                g = float(np.random.uniform(0.78, 1.28))
                img = np.power(np.clip(img, 0.0, 1.0), g)
            if np.random.rand() < 0.18:
                # Tiny random stroke occlusion (forces network to use global structure!)
                eh = int(np.random.randint(4, 11))
                ew = int(np.random.randint(4, 11))
                ey = int(np.random.randint(8, PS - eh - 8))
                ex = int(np.random.randint(8, PS - ew - 8))
                img[ey : ey + eh, ex : ex + ew] = 0.0
        return torch.from_numpy(img[None, :, :]), int(self.y[idx])


def _load_eval_monitors() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load untouched monitoring benchmarks (660-Font Val + 12,007 Unseen MNIST+USPS Test) resized to 64x64.
    Used STRICTLY for logging / monitoring — NEVER for training or early-stopping selection!
    """
    v3 = np.load("/content/v3_val_sample.npz", allow_pickle=True)
    X660 = np.stack([cv2.resize(im, (PS, PS), interpolation=cv2.INTER_CUBIC) for im in v3["X_val"]], axis=0)
    y660 = v3["y_val"].astype(np.int64)

    m_te = datasets.MNIST("/content/mnist_data", train=False, download=True)
    u_te = datasets.USPS("/content/usps_data", train=False, download=True)
    mx = m_te.data.numpy()
    my = m_te.targets.numpy().astype(np.int64)
    ux = np.asarray(u_te.data, dtype=np.uint8)
    uy = np.asarray(u_te.targets, dtype=np.int64)

    hw_x = np.empty((len(mx) + len(ux), PS, PS), dtype=np.uint8)
    for i in range(len(mx)):
        ys, xs = np.where(mx[i] > 20)
        crop = mx[i][ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if ys.size > 4 else mx[i]
        hw_x[i] = np.clip(center_digit_patch(crop, out_size=PS, inner_max=48) * 255.0, 0, 255).astype(np.uint8)
    for i in range(len(ux)):
        ys, xs = np.where(ux[i] > 20)
        crop = ux[i][ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] if ys.size > 4 else ux[i]
        hw_x[len(mx) + i] = np.clip(center_digit_patch(crop, out_size=PS, inner_max=48) * 255.0, 0, 255).astype(np.uint8)
    hw_y = np.concatenate([my, uy], axis=0)
    return X660, y660, hw_x, hw_y


@torch.inference_mode()
def collect_logits_64(net: nn.Module, X_u8: np.ndarray, device: torch.device, bs: int = 512) -> torch.Tensor:
    net.eval()
    outs = []
    for i in range(0, len(X_u8), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X_u8[i : i + bs])).to(device, non_blocking=True).float().unsqueeze(1) * (1.0 / 255.0)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outs.append(net(xb).float().cpu())
    return torch.cat(outs, dim=0)


def _gpu_augment_batch(xb: torch.Tensor) -> torch.Tensor:
    """Ultra-fast vectorized GPU batch augmentation (micro-shift, gamma, random stroke erasing) — zero CPU bottleneck!"""
    B = xb.shape[0]
    dev = xb.device
    # 1. Vectorized random shift (+-3px) on 45% of batch
    if torch.rand(1, device=dev).item() < 0.70:
        dx = int(torch.randint(-3, 4, (1,)).item())
        dy = int(torch.randint(-3, 4, (1,)).item())
        if dx != 0 or dy != 0:
            mask_s = (torch.rand(B, 1, 1, 1, device=dev) < 0.55)
            rolled = torch.roll(xb, shifts=(dy, dx), dims=(2, 3))
            if dy > 0:
                rolled[:, :, :dy, :] = 0.0
            elif dy < 0:
                rolled[:, :, dy:, :] = 0.0
            if dx > 0:
                rolled[:, :, :, :dx] = 0.0
            elif dx < 0:
                rolled[:, :, :, dx:] = 0.0
            xb = torch.where(mask_s, rolled, xb)
    # 2. Vectorized per-sample gamma jitter
    g_mask = (torch.rand(B, 1, 1, 1, device=dev) < 0.40)
    gammas = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.76, 1.30)
    xb = torch.where(g_mask, xb.clamp(1e-5, 1.0).pow(gammas), xb)
    # 3. Random small stroke occlusion (forces global structure reasoning)
    if torch.rand(1, device=dev).item() < 0.50:
        eh = int(torch.randint(4, 11, (1,)).item())
        ew = int(torch.randint(4, 11, (1,)).item())
        ey = int(torch.randint(8, PS - eh - 8, (1,)).item())
        ex = int(torch.randint(8, PS - ew - 8, (1,)).item())
        e_mask = (torch.rand(B, device=dev) < 0.25)
        xb[e_mask, :, ey : ey + eh, ex : ex + ew] = 0.0
    return xb


def _update_ema(ema_net: nn.Module, net: nn.Module, decay: float, step: int) -> None:
    # Timm-style EMA warmup so early epochs aren't dragged down by random init weights!
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for pe, p in zip(ema_net.parameters(), net.parameters()):
            pe.mul_(eff_decay).add_(p, alpha=1.0 - eff_decay)
        for be, b in zip(ema_net.buffers(), net.buffers()):
            be.copy_(b)


def train_single_backbone_v7(
    name: str,
    model_cls,
    save_path: Path,
    base_epochs: int = 5,
    polish_epochs: int = 2,
    lr: float = 2.0e-3,
    weight_decay: float = 2e-2,
    batch_size: int = 512,
) -> None:
    if save_path.exists():
        ck_ex = torch.load(save_path, map_location="cpu", weights_only=False)
        if ck_ex.get("completed", False):
            print(f"[{name}] Already completed at {save_path}, skipping!", flush=True)
            return

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load entire 2.44 GB uint8 X_train directly into Colab RAM (12.7 GB available) -> 2.5x faster than disk mmap!
    X_tr_u8 = torch.from_numpy(np.load(DS_V7_DIR / "X_train.npy"))
    y_tr_all = torch.from_numpy(np.load(DS_V7_DIR / "y_train.npy")).long()
    n_tr = len(y_tr_all)
    n_steps = n_tr // batch_size

    X_val = np.load(DS_V7_DIR / "X_val.npy")
    y_val = torch.from_numpy(np.load(DS_V7_DIR / "y_val.npy")).long()
    X660, y660_np, Xhw, yhw_np = _load_eval_monitors()
    y660 = torch.from_numpy(y660_np).long()
    yhw = torch.from_numpy(yhw_np).long()

    net = model_cls(num_classes=NUM_CLASSES).to(device=device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    total_epochs = base_epochs + polish_epochs
    total_steps = n_steps * base_epochs
    warmup_steps = min(400, n_steps // 2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(
        f"\n=== TRAIN v7 {name} ({base_epochs}+{polish_epochs} ep, n={n_tr:,}, bs={batch_size}, steps/ep={n_steps}, lr={lr}, params={sum(p.numel() for p in net.parameters())/1e6:.2f}M) ===",
        flush=True,
    )

    best_val_err = 10**9
    best_val_nll = float("inf")
    best_sd = None
    global_step = 0
    ema_step = 0

    for ep in range(1, total_epochs + 1):
        t_ep = time.perf_counter()
        is_polish = ep > base_epochs
        if ep == base_epochs + 1:
            if best_sd is not None:
                net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                ema.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            opt = torch.optim.AdamW(net.parameters(), lr=lr * 0.08, weight_decay=weight_decay * 0.5)
            polish_steps = n_steps * polish_epochs
            pol_step = 0

        net.train()
        perm_all = torch.randperm(n_tr)
        last_log = time.perf_counter()
        for step in range(1, n_steps + 1):
            idx = perm_all[(step - 1) * batch_size : step * batch_size]
            xb = X_tr_u8[idx].to(device, non_blocking=True).float().unsqueeze(1).mul_(1.0 / 255.0)
            xb = _gpu_augment_batch(xb).to(memory_format=torch.channels_last)
            yb = y_tr_all[idx].to(device, non_blocking=True)

            if not is_polish:
                global_step += 1
                if global_step <= warmup_steps:
                    cur_lr = lr * (global_step / max(warmup_steps, 1))
                else:
                    prog = (global_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                    cur_lr = lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            else:
                pol_step += 1
                prog = pol_step / max(polish_steps, 1)
                cur_lr = (lr * 0.08) * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if not is_polish and np.random.rand() < 0.28:
                    lam = float(np.random.beta(0.25, 0.25))
                    perm = torch.randperm(xb.size(0), device=device)
                    xm = lam * xb + (1.0 - lam) * xb[perm]
                    logits = net(xm)
                    loss = lam * F.cross_entropy(logits, yb, label_smoothing=0.04) + (1.0 - lam) * F.cross_entropy(
                        logits, yb[perm], label_smoothing=0.04
                    )
                else:
                    logits = net(xb)
                    if is_polish:
                        ce_raw = F.cross_entropy(logits, yb, label_smoothing=0.01, reduction="none")
                        with torch.no_grad():
                            pt = torch.softmax(logits.float(), dim=1).gather(1, yb.unsqueeze(1)).squeeze(1).clamp(0.05, 1.0)
                            w_hard = 1.0 + 0.75 * torch.pow(1.0 - pt, 1.5)
                        loss = (ce_raw * w_hard).mean()
                    else:
                        loss = F.cross_entropy(logits, yb, label_smoothing=0.04)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            ema_step += 1
            _update_ema(ema, net, decay=0.998 if not is_polish else 0.995, step=ema_step)

            if time.perf_counter() - last_log >= 40.0:
                print(f"  .. [{name}] Ep {ep}/{total_epochs} step {step}/{n_steps} ({time.perf_counter()-t_ep:.0f}s) lr={cur_lr:.6f}", flush=True)
                last_log = time.perf_counter()

        # Evaluate EMA checkpoint strictly on v7_val for model selection (log 660-Font & HW strictly for telemetry!)
        lv = collect_logits_64(ema, X_val, device)
        verr = int((lv.argmax(1) != y_val).sum())
        vnll = float(F.cross_entropy(lv, y_val).item())
        vacc = 100.0 * (1.0 - verr / len(y_val))

        l660 = collect_logits_64(ema, X660, device)
        e660 = int((l660.argmax(1) != y660).sum())
        lhw = collect_logits_64(ema, Xhw, device)
        em = int((lhw[:10000].argmax(1) != yhw[:10000]).sum())
        eu = int((lhw[10000:].argmax(1) != yhw[10000:]).sum())

        tag = "POL" if is_polish else "TRN"
        mark = ""
        if (verr < best_val_err) or (verr == best_val_err and vnll < best_val_nll) or (is_polish and verr <= best_val_err + 3 and vnll < best_val_nll - 0.002):
            best_val_err, best_val_nll = verr, vnll
            best_sd = {k: v.detach().cpu().contiguous().clone() for k, v in ema.state_dict().items()}
            # Crash-proof: save immediately on every new BEST!
            torch.save(
                {"model_state_dict": best_sd, "name": name, "best_val_err": best_val_err, "best_val_nll": best_val_nll, "epoch": ep, "completed": (ep == total_epochs)},
                save_path,
            )
            mark = " [BEST+SAVED]"

        print(
            f"  [{name} | {tag}] Ep {ep}/{total_epochs} ({time.perf_counter()-t_ep:.1f}s) | v7_val={vacc:.3f}% ({verr}err, nll={vnll:.4f}) | 660f={e660}err | HW={em+eu}err(M={em},U={eu}){mark}",
            flush=True,
        )

    assert best_sd is not None
    torch.save(
        {"model_state_dict": best_sd, "name": name, "best_val_err": best_val_err, "best_val_nll": best_val_nll, "completed": True},
        save_path,
    )
    print(f"[SAVED FINAL] {save_path} ({save_path.stat().st_size/1048576:.1f} MB)", flush=True)


def stage_distill_student_v7() -> None:
    """Consistent-View Knowledge Distillation (Beyer et al., CVPR 2022) from 4-Arch 64x64 Teacher -> SudokuApexStudent64."""
    save_path = Path("/content/v7_m5_student64.pt")
    if save_path.exists():
        ck_ex = torch.load(save_path, map_location="cpu", weights_only=False)
        if ck_ex.get("completed", False):
            print(f"[ApexStudent64] Already completed at {save_path}, skipping!", flush=True)
            return

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_specs = [
        ("resnet_cbam_64", SudokuResNetCBAM64, Path("/content/v7_m1_resnet64.pt"), 0.30),
        ("convnextv2_64", SudokuConvNeXtV2_64, Path("/content/v7_m2_convnextv2_64.pt"), 0.24),
        ("conv_vit_64", SudokuConvViT64, Path("/content/v7_m3_convvit64.pt"), 0.24),
        ("dense_eca_64", SudokuDenseECA64, Path("/content/v7_m4_denseeca64.pt"), 0.22),
    ]
    teachers = []
    t_weights = []
    for k, cls, pth, w in teacher_specs:
        ck = torch.load(pth, map_location=device, weights_only=False)
        m = cls(num_classes=NUM_CLASSES).to(device=device, memory_format=torch.channels_last).eval()
        m.load_state_dict(ck["model_state_dict"])
        for p in m.parameters():
            p.requires_grad_(False)
        teachers.append(m)
        t_weights.append(w)
    w_sum = sum(t_weights)
    t_weights = [w / w_sum for w in t_weights]

    X_tr_u8 = torch.from_numpy(np.load(DS_V7_DIR / "X_train.npy"))
    y_tr_all = torch.from_numpy(np.load(DS_V7_DIR / "y_train.npy")).long()
    n_tr = len(y_tr_all)
    batch_size = 512
    n_steps = n_tr // batch_size

    X_val = np.load(DS_V7_DIR / "X_val.npy")
    y_val = torch.from_numpy(np.load(DS_V7_DIR / "y_val.npy")).long()
    X660, y660_np, Xhw, yhw_np = _load_eval_monitors()
    y660 = torch.from_numpy(y660_np).long()
    yhw = torch.from_numpy(yhw_np).long()

    student = SudokuApexStudent64(num_classes=NUM_CLASSES).to(device=device, memory_format=torch.channels_last)
    ema = copy.deepcopy(student).eval()
    base_epochs, polish_epochs = 5, 2
    total_epochs = base_epochs + polish_epochs
    lr = 2.0e-3
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1.5e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    T_kd = 2.5
    alpha_kd = 0.72
    total_steps = n_steps * base_epochs
    warmup_steps = 400
    global_step = 0
    ema_step = 0

    print(
        f"\n=== DISTILL v7 SudokuApexStudent64 ({base_epochs}+{polish_epochs} ep, bs={batch_size}, params={sum(p.numel() for p in student.parameters())/1e6:.2f}M, T_kd={T_kd}) ===",
        flush=True,
    )
    best_val_err, best_val_nll, best_sd = 10**9, float("inf"), None

    for ep in range(1, total_epochs + 1):
        t_ep = time.perf_counter()
        is_polish = ep > base_epochs
        if ep == base_epochs + 1:
            if best_sd is not None:
                student.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                ema.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            opt = torch.optim.AdamW(student.parameters(), lr=lr * 0.08, weight_decay=8e-3)
            polish_steps = n_steps * polish_epochs
            pol_step = 0

        student.train()
        perm_all = torch.randperm(n_tr)
        last_log = time.perf_counter()
        for step in range(1, n_steps + 1):
            idx = perm_all[(step - 1) * batch_size : step * batch_size]
            xb = X_tr_u8[idx].to(device, non_blocking=True).float().unsqueeze(1).mul_(1.0 / 255.0)
            xb = _gpu_augment_batch(xb).to(memory_format=torch.channels_last)
            yb = y_tr_all[idx].to(device, non_blocking=True)

            if not is_polish:
                global_step += 1
                if global_step <= warmup_steps:
                    cur_lr = lr * (global_step / max(warmup_steps, 1))
                else:
                    prog = (global_step - warmup_steps) / max(total_steps - warmup_steps, 1)
                    cur_lr = lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            else:
                pol_step += 1
                prog = pol_step / max(polish_steps, 1)
                cur_lr = (lr * 0.08) * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                t_logits = None
                for tm, tw in zip(teachers, t_weights):
                    tl = tm(xb).float() * tw
                    t_logits = tl if t_logits is None else (t_logits + tl)
                t_soft = torch.softmax(t_logits / T_kd, dim=1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                s_logits = student(xb)
                loss_kd = F.kl_div(
                    F.log_softmax(s_logits.float() / T_kd, dim=1),
                    t_soft,
                    reduction="batchmean",
                ) * (T_kd * T_kd)
                loss_ce = F.cross_entropy(s_logits, yb, label_smoothing=0.01 if is_polish else 0.02)
                loss = alpha_kd * loss_kd + (1.0 - alpha_kd) * loss_ce

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ema_step += 1
            _update_ema(ema, student, decay=0.998 if not is_polish else 0.995, step=ema_step)

            if time.perf_counter() - last_log >= 40.0:
                print(f"  .. [ApexStudent64] Ep {ep}/{total_epochs} step {step}/{n_steps} ({time.perf_counter()-t_ep:.0f}s)", flush=True)
                last_log = time.perf_counter()

        lv = collect_logits_64(ema, X_val, device)
        verr = int((lv.argmax(1) != y_val).sum())
        vnll = float(F.cross_entropy(lv, y_val).item())
        vacc = 100.0 * (1.0 - verr / len(y_val))

        l660 = collect_logits_64(ema, X660, device)
        e660 = int((l660.argmax(1) != y660).sum())
        lhw = collect_logits_64(ema, Xhw, device)
        em = int((lhw[:10000].argmax(1) != yhw[:10000]).sum())
        eu = int((lhw[10000:].argmax(1) != yhw[10000:]).sum())

        mark = ""
        if (verr < best_val_err) or (verr == best_val_err and vnll < best_val_nll):
            best_val_err, best_val_nll = verr, vnll
            best_sd = {k: v.detach().cpu().contiguous().clone() for k, v in ema.state_dict().items()}
            torch.save(
                {"model_state_dict": best_sd, "name": "apex_student_64", "best_val_err": best_val_err, "best_val_nll": best_val_nll, "epoch": ep, "completed": (ep == total_epochs)},
                save_path,
            )
            mark = " [BEST+SAVED]"
        print(
            f"  [ApexStudent64 | {'POL' if is_polish else 'KD '}] Ep {ep}/{total_epochs} ({time.perf_counter()-t_ep:.1f}s) | v7_val={vacc:.3f}% ({verr}err, nll={vnll:.4f}) | 660f={e660}err | HW={em+eu}err(M={em},U={eu}){mark}",
            flush=True,
        )

    assert best_sd is not None
    torch.save(
        {"model_state_dict": best_sd, "name": "apex_student_64", "best_val_err": best_val_err, "best_val_nll": best_val_nll, "completed": True},
        save_path,
    )
    print(f"[SAVED FINAL] {save_path} ({save_path.stat().st_size/1048576:.1f} MB)", flush=True)


def stage_calibrate_v7() -> None:
    """Calibrate per-backbone temperatures & optimal ensemble weights strictly on v7_val, saving Teacher & Student checkpoints."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_val = np.load(DS_V7_DIR / "X_val.npy")
    y_val = torch.from_numpy(np.load(DS_V7_DIR / "y_val.npy")).long()
    X660, y660_np, Xhw, yhw_np = _load_eval_monitors()
    y660 = torch.from_numpy(y660_np).long()
    yhw = torch.from_numpy(yhw_np).long()
    ds_meta = json.loads((DS_V7_DIR / "meta.json").read_text(encoding="utf-8"))

    specs = [
        ("resnet_cbam_64", SudokuResNetCBAM64, Path("/content/v7_m1_resnet64.pt")),
        ("convnextv2_64", SudokuConvNeXtV2_64, Path("/content/v7_m2_convnextv2_64.pt")),
        ("conv_vit_64", SudokuConvViT64, Path("/content/v7_m3_convvit64.pt")),
        ("dense_eca_64", SudokuDenseECA64, Path("/content/v7_m4_denseeca64.pt")),
    ]
    if Path("/content/v7_m5_student64.pt").exists():
        specs.append(("apex_student_64", SudokuApexStudent64, Path("/content/v7_m5_student64.pt")))

    sds, temps, pv_dict, p660_dict, phw_dict = {}, {}, {}, {}, {}
    for key, cls, pth in specs:
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        sds[key] = ck["model_state_dict"]
        net = cls(num_classes=NUM_CLASSES).to(device).eval()
        net.load_state_dict(sds[key])
        lv = collect_logits_64(net, X_val, device)
        l660 = collect_logits_64(net, X660, device)
        lhw = collect_logits_64(net, Xhw, device)
        t = fit_temperature(lv, y_val)
        temps[key] = round(float(t), 3)
        pv_dict[key] = torch.softmax(lv / t, dim=1)
        p660_dict[key] = torch.softmax(l660 / t, dim=1)
        phw_dict[key] = torch.softmax(lhw / t, dim=1)
        ev = int((lv.argmax(1) != y_val).sum())
        e6 = int((l660.argmax(1) != y660).sum())
        em = int((lhw[:10000].argmax(1) != yhw[:10000]).sum())
        eu = int((lhw[10000:].argmax(1) != yhw[10000:]).sum())
        print(f"  [INDIV] {key:18s} T={temps[key]:.3f} | v7_val={100*(1-ev/len(y_val)):.3f}% ({ev}err) | 660f={e6}err | HW={em+eu}err(M={em},U={eu})", flush=True)
        del net
        torch.cuda.empty_cache()

    # Optimize 4-Arch Teacher weights strictly on v7_val (NLL + Error minimization)
    t_keys = ["resnet_cbam_64", "convnextv2_64", "conv_vit_64", "dense_eca_64"]
    best_err, best_nll, best_w = 10**9, float("inf"), [0.28, 0.24, 0.24, 0.24]
    rng = np.random.default_rng(42)
    cand_ws = [[0.25, 0.25, 0.25, 0.25], [0.30, 0.24, 0.24, 0.22], [0.32, 0.22, 0.22, 0.24], [0.28, 0.22, 0.26, 0.24]]
    for _ in range(400):
        w = rng.uniform(0.12, 0.45, size=4)
        w = (w / w.sum()).tolist()
        cand_ws.append(w)

    for w in cand_ws:
        pv = sum(wi * pv_dict[k] for wi, k in zip(w, t_keys))
        ev = int((pv.argmax(1) != y_val).sum())
        nll = float(F.nll_loss(torch.log(pv.clamp(min=1e-7)), y_val).item())
        if ev < best_err or (ev == best_err and nll < best_nll):
            best_err, best_nll = ev, nll
            best_w = [round(float(x), 4) for x in w]

    ws = sum(best_w)
    best_w = [round(x / ws, 4) for x in best_w]
    w_map = {k: wi for k, wi in zip(t_keys, best_w)}
    t_map = {k: temps[k] for k in t_keys}

    p660 = sum(w_map[k] * p660_dict[k] for k in t_keys)
    phw = sum(w_map[k] * phw_dict[k] for k in t_keys)
    e660 = int((p660.argmax(1) != y660).sum())
    em = int((phw[:10000].argmax(1) != yhw[:10000]).sum())
    eu = int((phw[10000:].argmax(1) != yhw[10000:]).sum())

    print("\n========== v7 APEX 4-ARCH 64x64 TEACHER SUMMARY ==========", flush=True)
    print(f"  v7_val ({len(y_val):,}) : {100*(1-best_err/len(y_val)):.3f}% ({best_err} err, NLL={best_nll:.5f})", flush=True)
    print(f"  weights          : {w_map}", flush=True)
    print(f"  temperatures     : {t_map}", flush=True)
    print(f"  660-Font (6,600) : {100*(1-e660/len(y660)):.3f}% ({e660} err)", flush=True)
    print(f"  Unseen HW (12007): {100*(1-(em+eu)/len(yhw)):.3f}% ({em+eu} err: MNIST={em}, USPS={eu})", flush=True)

    teacher_meta = {
        "arch": "ensemble_v7_64",
        "version": "v7_apex_4arch_64",
        "patch_size": PS,
        "num_classes": NUM_CLASSES,
        "noise_class": NOISE_CLASS,
        "ensemble_weights": w_map,
        "temperatures": t_map,
        "best_val_acc": round(1.0 - best_err / len(y_val), 5),
        "val_nll": round(best_nll, 5),
        "v3_660font_val_acc": round(1.0 - e660 / len(y660), 5),
        "v3_660font_errors": e660,
        "unseen_hw_test_acc": round(1.0 - (em + eu) / len(yhw), 5),
        "unseen_hw_errors": em + eu,
        "unseen_mnist_errors": em,
        "unseen_usps_errors": eu,
        "dataset_meta": ds_meta,
    }
    torch.save(
        {"models": {k: sds[k] for k in t_keys}, "metadata": teacher_meta},
        "/content/digit_cnn_v7_teacher.pt",
    )
    print("[SAVED] /content/digit_cnn_v7_teacher.pt!", flush=True)

    if "apex_student_64" in sds:
        sv_err = int((pv_dict["apex_student_64"].argmax(1) != y_val).sum())
        se660 = int((p660_dict["apex_student_64"].argmax(1) != y660).sum())
        sem = int((phw_dict["apex_student_64"][:10000].argmax(1) != yhw[:10000]).sum())
        seu = int((phw_dict["apex_student_64"][10000:].argmax(1) != yhw[10000:]).sum())
        student_meta = {
            "arch": "apex_student_64",
            "version": "v7_apex_student_64",
            "patch_size": PS,
            "num_classes": NUM_CLASSES,
            "noise_class": NOISE_CLASS,
            "temperature": temps["apex_student_64"],
            "best_val_acc": round(1.0 - sv_err / len(y_val), 5),
            "v3_660font_val_acc": round(1.0 - se660 / len(y660), 5),
            "v3_660font_errors": se660,
            "unseen_hw_test_acc": round(1.0 - (sem + seu) / len(yhw), 5),
            "unseen_hw_errors": sem + seu,
            "dataset_meta": ds_meta,
        }
        torch.save(
            {"model_state_dict": sds["apex_student_64"], "metadata": student_meta},
            "/content/digit_cnn_v7_student.pt",
        )
        print(
            f"[SAVED] /content/digit_cnn_v7_student.pt | v7_val={100*(1-sv_err/len(y_val)):.3f}% | 660f={se660}err | HW={sem+seu}err(M={sem},U={seu})",
            flush=True,
        )


def _interpolate_vit_pos_embed(sd48: dict, target_side: int = 8) -> dict:
    """Upgrade ConvViT48 (6x6=36 tokens) checkpoint to native 64x64 (8x8=64 tokens) via bicubic pos_embed interpolation."""
    sd = {k: v.clone() for k, v in sd48.items()}
    if "pos_embed" in sd and sd["pos_embed"].shape[1] == 37:
        pe = sd["pos_embed"].float()
        cls_pe = pe[:, :1, :]
        grid_pe = pe[:, 1:, :].reshape(1, 6, 6, -1).permute(0, 3, 1, 2)
        grid_up = F.interpolate(grid_pe, size=(target_side, target_side), mode="bicubic", align_corners=False)
        grid_up = grid_up.permute(0, 2, 3, 1).reshape(1, target_side * target_side, -1)
        sd["pos_embed"] = torch.cat([cls_pe, grid_up], dim=1).to(sd["pos_embed"].dtype)
    return sd


def _train_one_apex60(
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
    batch_size: int = 512,
    is_warmstart: bool = True,
) -> dict:
    if save_path.exists():
        ck_ex = torch.load(save_path, map_location="cpu", weights_only=False)
        if ck_ex.get("completed", False):
            print(f"[{name}] Already completed at {save_path}, skipping!", flush=True)
            return ck_ex["model_state_dict"]

    n_tr = len(y_tr_all)
    n_steps = n_tr // batch_size
    net = net.to(device=device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1.5e-2)
    total_epochs = base_epochs + polish_epochs
    total_steps = n_steps * base_epochs
    warmup_steps = min(220 if is_warmstart else 350, n_steps // 3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(
        f"\n=== APEX-60m {name} ({base_epochs}+{polish_epochs} ep, warm={is_warmstart}, bs={batch_size}, lr={lr}, params={sum(p.numel() for p in net.parameters())/1e6:.2f}M) ===",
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
        perm_all = torch.randperm(n_tr)
        last_log = time.perf_counter()
        for step in range(1, n_steps + 1):
            idx = perm_all[(step - 1) * batch_size : step * batch_size]
            xb = X_tr_u8[idx].to(device, non_blocking=True).float().unsqueeze(1).mul_(1.0 / 255.0)
            xb = _gpu_augment_batch(xb).to(memory_format=torch.channels_last)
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

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if not is_polish and np.random.rand() < (0.20 if is_warmstart else 0.28):
                    lam = float(np.random.beta(0.25, 0.25))
                    perm = torch.randperm(xb.size(0), device=device)
                    logits = net(lam * xb + (1.0 - lam) * xb[perm])
                    loss = lam * F.cross_entropy(logits, yb, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(
                        logits, yb[perm], label_smoothing=0.03
                    )
                else:
                    logits = net(xb)
                    if is_polish:
                        ce_raw = F.cross_entropy(logits, yb, label_smoothing=0.008, reduction="none")
                        with torch.no_grad():
                            pt = torch.softmax(logits.float(), dim=1).gather(1, yb.unsqueeze(1)).squeeze(1).clamp(0.05, 1.0)
                            w_hard = 1.0 + 0.70 * torch.pow(1.0 - pt, 1.5)
                        loss = (ce_raw * w_hard).mean()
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

        lv = collect_logits_64(ema, X_val, device)
        verr = int((lv.argmax(1) != y_val).sum())
        vnll = float(F.cross_entropy(lv, y_val).item())
        vacc = 100.0 * (1.0 - verr / len(y_val))

        l660 = collect_logits_64(ema, X660, device)
        e660 = int((l660.argmax(1) != y660).sum())
        lhw = collect_logits_64(ema, Xhw, device)
        em = int((lhw[:10000].argmax(1) != yhw[:10000]).sum())
        eu = int((lhw[10000:].argmax(1) != yhw[10000:]).sum())

        mark = ""
        if (verr < best_val_err) or (verr == best_val_err and vnll < best_val_nll) or (is_polish and verr <= best_val_err + 4 and vnll < best_val_nll - 0.002):
            best_val_err, best_val_nll = verr, vnll
            best_sd = {k: v.detach().cpu().contiguous().clone() for k, v in ema.state_dict().items()}
            torch.save(
                {"model_state_dict": best_sd, "name": name, "best_val_err": best_val_err, "best_val_nll": best_val_nll, "completed": (ep == total_epochs)},
                save_path,
            )
            mark = " [BEST+SAVED]"
        print(
            f"  [{name} | {'POL' if is_polish else 'FT '}] Ep {ep}/{total_epochs} ({time.perf_counter()-t_ep:.1f}s) | v7_val={vacc:.3f}% ({verr}err, nll={vnll:.4f}) | 660f={e660}err | HW={em+eu}err(M={em},U={eu}){mark}",
            flush=True,
        )

    assert best_sd is not None
    torch.save({"model_state_dict": best_sd, "name": name, "best_val_err": best_val_err, "best_val_nll": best_val_nll, "completed": True}, save_path)
    del net, ema, opt
    torch.cuda.empty_cache()
    return best_sd


def stage_train_60m_v7() -> None:
    """High-Efficiency ~60-Minute Flagship v7 Trainer on ALL 596,621 Native 64x64 Samples:
      1. ResNetCBAM48@64   (warm-start from v6, 3+1 ep ~12 min)
      2. ConvNeXtSE48@64   (warm-start from v6, 3+1 ep ~15 min)
      3. ConvViT48@64      (warm-start from v6 w/ bicubic 6x6->8x8 pos_embed, 3+1 ep ~13 min)
      4. DenseECAFast64    (brand-new 4th architecture family trained fresh, 4+1 ep ~15 min)
    Calibrates all 4 backbones strictly on v7_val and saves /content/digit_cnn_v7_apex.pt!
    """
    t_all = time.perf_counter()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr_u8 = torch.from_numpy(np.load(DS_V7_DIR / "X_train.npy"))
    y_tr_all = torch.from_numpy(np.load(DS_V7_DIR / "y_train.npy")).long()
    X_val = np.load(DS_V7_DIR / "X_val.npy")
    y_val = torch.from_numpy(np.load(DS_V7_DIR / "y_val.npy")).long()
    X660, y660_np, Xhw, yhw_np = _load_eval_monitors()
    y660 = torch.from_numpy(y660_np).long()
    yhw = torch.from_numpy(yhw_np).long()
    ds_meta = json.loads((DS_V7_DIR / "meta.json").read_text(encoding="utf-8"))

    ck_v6 = torch.load("/content/digit_cnn_v6_init.pt", map_location="cpu", weights_only=False)
    v6_md = ck_v6["models"]

    # 1. ResNetCBAM @ 64x64 (warm-start from v6)
    m_a = SudokuResNetCBAM48(NUM_CLASSES)
    m_a.load_state_dict(v6_md["resnet_cbam"])
    sd_a = _train_one_apex60(
        "ResNetCBAM_64_v7", m_a, Path("/content/v7_apex_a.pt"),
        X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device,
        base_epochs=3, polish_epochs=1, lr=3.5e-4, batch_size=512, is_warmstart=True,
    )

    # 2. ConvNeXtSE @ 64x64 (warm-start from v6)
    m_b = SudokuConvNeXtSE48(NUM_CLASSES)
    m_b.load_state_dict(v6_md["convnext_se"])
    sd_b = _train_one_apex60(
        "ConvNeXtSE_64_v7", m_b, Path("/content/v7_apex_b.pt"),
        X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device,
        base_epochs=3, polish_epochs=1, lr=3.0e-4, batch_size=512, is_warmstart=True,
    )

    # 3. ConvViT @ 64x64 (warm-start from v6 w/ bicubic pos_embed 6x6 -> 8x8)
    m_c = SudokuConvViT48(NUM_CLASSES, img_size=PS)
    m_c.load_state_dict(_interpolate_vit_pos_embed(v6_md["conv_vit"], target_side=8))
    sd_c = _train_one_apex60(
        "ConvViT_64_v7", m_c, Path("/content/v7_apex_c.pt"),
        X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device,
        base_epochs=3, polish_epochs=1, lr=2.4e-4, batch_size=512, is_warmstart=True,
    )

    # 4. Brand-New 4th Family: DenseNet-ECA @ 64x64 (trained from scratch!)
    m_d = SudokuDenseECAFast64(NUM_CLASSES)
    sd_d = _train_one_apex60(
        "DenseECA_64_v7", m_d, Path("/content/v7_apex_d.pt"),
        X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device,
        base_epochs=4, polish_epochs=1, lr=2.4e-3, batch_size=512, is_warmstart=False,
    )

    # Calibrate all 4 backbones strictly on v7_val (26,125 samples)
    del X_tr_u8, y_tr_all
    gc.collect()
    specs = [
        ("resnet_cbam", SudokuResNetCBAM48(NUM_CLASSES), sd_a),
        ("convnext_se", SudokuConvNeXtSE48(NUM_CLASSES), sd_b),
        ("conv_vit_64", SudokuConvViT48(NUM_CLASSES, img_size=PS), sd_c),
        ("dense_eca_fast_64", SudokuDenseECAFast64(NUM_CLASSES), sd_d),
    ]
    temps, pv_d, p6_d, ph_d = {}, {}, {}, {}
    for key, net_i, sd_i in specs:
        net_i.load_state_dict(sd_i)
        net_i = net_i.to(device).eval()
        lv = collect_logits_64(net_i, X_val, device)
        l6 = collect_logits_64(net_i, X660, device)
        lh = collect_logits_64(net_i, Xhw, device)
        t = round(float(fit_temperature(lv, y_val)), 3)
        temps[key] = t
        pv_d[key] = torch.softmax(lv / t, dim=1)
        p6_d[key] = torch.softmax(l6 / t, dim=1)
        ph_d[key] = torch.softmax(lh / t, dim=1)
        ev = int((lv.argmax(1) != y_val).sum())
        e6 = int((l6.argmax(1) != y660).sum())
        em = int((lh[:10000].argmax(1) != yhw[:10000]).sum())
        eu = int((lh[10000:].argmax(1) != yhw[10000:]).sum())
        print(f"  [INDIV 4-ARCH] {key:18s} T={t:.3f} | v7_val={100*(1-ev/len(y_val)):.3f}% ({ev}err) | 660f={e6}err | HW={em+eu}err(M={em},U={eu})", flush=True)
        del net_i
        torch.cuda.empty_cache()

    keys = [s[0] for s in specs]
    rng = np.random.default_rng(42)
    cands = [[0.25, 0.25, 0.25, 0.25], [0.30, 0.22, 0.24, 0.24], [0.32, 0.22, 0.26, 0.20], [0.28, 0.24, 0.28, 0.20]]
    for _ in range(500):
        w = rng.uniform(0.10, 0.45, size=4)
        cands.append((w / w.sum()).tolist())
    best_err, best_nll, best_w = 10**9, float("inf"), [0.28, 0.22, 0.26, 0.24]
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

    print("\n========== v7 APEX 60-MIN 4-ARCH 64x64 SUMMARY ==========", flush=True)
    print(f"  Total Time       : {(time.perf_counter()-t_all)/60.0:.1f} min", flush=True)
    print(f"  v7_val ({len(y_val):,}) : {100*(1-best_err/len(y_val)):.3f}% ({best_err} err, NLL={best_nll:.5f})", flush=True)
    print(f"  weights          : {w_map}", flush=True)
    print(f"  temperatures     : {temps}", flush=True)
    print(f"  660-Font (6,600) : {100*(1-e6/len(y660)):.3f}% ({e6} err)", flush=True)
    print(f"  Unseen HW (12007): {100*(1-(em+eu)/len(yhw)):.3f}% ({em+eu} err: MNIST={em}, USPS={eu})", flush=True)

    meta = {
        "arch": "ensemble_v7_apex64",
        "version": "v7_apex_4arch_64",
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
                "resnet_cbam": sd_a,
                "convnext_se": sd_b,
                "conv_vit_64": sd_c,
                "dense_eca_fast_64": sd_d,
            },
            "metadata": meta,
        },
        "/content/digit_cnn_v7_apex.pt",
    )
    print("[SAVED] /content/digit_cnn_v7_apex.pt!", flush=True)


def _gpu_augment_batch_sz(xb: torch.Tensor, sz: int) -> torch.Tensor:
    """Ultra-fast vectorized GPU batch augmentation for any target spatial size (48 or 64)."""
    B = xb.shape[0]
    dev = xb.device
    if torch.rand(1, device=dev).item() < 0.70:
        dx = int(torch.randint(-2, 3, (1,)).item())
        dy = int(torch.randint(-2, 3, (1,)).item())
        if dx != 0 or dy != 0:
            mask_s = (torch.rand(B, 1, 1, 1, device=dev) < 0.55)
            rolled = torch.roll(xb, shifts=(dy, dx), dims=(2, 3))
            if dy > 0:
                rolled[:, :, :dy, :] = 0.0
            elif dy < 0:
                rolled[:, :, dy:, :] = 0.0
            if dx > 0:
                rolled[:, :, :, :dx] = 0.0
            elif dx < 0:
                rolled[:, :, :, dx:] = 0.0
            xb = torch.where(mask_s, rolled, xb)
    g_mask = (torch.rand(B, 1, 1, 1, device=dev) < 0.40)
    gammas = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.76, 1.28)
    xb = torch.where(g_mask, xb.clamp(1e-5, 1.0).pow(gammas), xb)
    if torch.rand(1, device=dev).item() < 0.45:
        eh = int(torch.randint(3, max(5, sz // 6), (1,)).item())
        ew = int(torch.randint(3, max(5, sz // 6), (1,)).item())
        ey = int(torch.randint(6, sz - eh - 6, (1,)).item())
        ex = int(torch.randint(6, sz - ew - 6, (1,)).item())
        e_mask = (torch.rand(B, device=dev) < 0.22)
        xb[e_mask, :, ey : ey + eh, ex : ex + ew] = 0.0
    return xb


@torch.inference_mode()
def collect_logits_48(net: nn.Module, X_u8: np.ndarray, device: torch.device, bs: int = 512) -> torch.Tensor:
    net.eval()
    outs = []
    for i in range(0, len(X_u8), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X_u8[i : i + bs])).to(device, non_blocking=True).float().unsqueeze(1) * (1.0 / 255.0)
        if xb.shape[-1] != 48:
            xb = F.interpolate(xb, size=(48, 48), mode="area")
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outs.append(net(xb).float().cpu())
    return torch.cat(outs, dim=0)


def _train_one_1h_48(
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
    samples_per_ep: int = 380000,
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
    warmup_steps = min(180 if is_warmstart else 300, n_steps // 3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(
        f"\n=== v7-1H {name} ({base_epochs}+{polish_epochs} ep, {eff_n:,}/ep from {n_tr:,}, warm={is_warmstart}, lr={lr}, params={sum(p.numel() for p in net.parameters())/1e6:.2f}M) ===",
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
            xb64 = X_tr_u8[idx].to(device, non_blocking=True).float().unsqueeze(1).mul_(1.0 / 255.0)
            # Supersampled anti-aliased 64->48 on GPU (sharper than native 48x48, 2x faster!)
            xb = F.interpolate(xb64, size=(48, 48), mode="area")
            xb = _gpu_augment_batch_sz(xb, 48).to(memory_format=torch.channels_last)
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

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if not is_polish and np.random.rand() < (0.18 if is_warmstart else 0.25):
                    lam = float(np.random.beta(0.25, 0.25))
                    perm = torch.randperm(xb.size(0), device=device)
                    logits = net(lam * xb + (1.0 - lam) * xb[perm])
                    loss = lam * F.cross_entropy(logits, yb, label_smoothing=0.03) + (1.0 - lam) * F.cross_entropy(
                        logits, yb[perm], label_smoothing=0.03
                    )
                else:
                    logits = net(xb)
                    if is_polish:
                        ce_raw = F.cross_entropy(logits, yb, label_smoothing=0.008, reduction="none")
                        with torch.no_grad():
                            pt = torch.softmax(logits.float(), dim=1).gather(1, yb.unsqueeze(1)).squeeze(1).clamp(0.05, 1.0)
                            w_hard = 1.0 + 0.70 * torch.pow(1.0 - pt, 1.5)
                        loss = (ce_raw * w_hard).mean()
                    else:
                        loss = F.cross_entropy(logits, yb, label_smoothing=0.03)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            ema_step += 1
            _update_ema(ema, net, decay=0.997 if not is_polish else 0.994, step=ema_step)

            if time.perf_counter() - last_log >= 35.0:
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
        if (verr < best_val_err) or (verr == best_val_err and vnll < best_val_nll) or (is_polish and verr <= best_val_err + 4 and vnll < best_val_nll - 0.002):
            best_val_err, best_val_nll = verr, vnll
            best_sd = {k: v.detach().cpu().contiguous().clone() for k, v in ema.state_dict().items()}
            torch.save(
                {"model_state_dict": best_sd, "name": name, "best_val_err": best_val_err, "best_val_nll": best_val_nll, "completed": (ep == total_epochs)},
                save_path,
            )
            mark = " [BEST+SAVED]"
        print(
            f"  [{name} | {'POL' if is_polish else 'FT '}] Ep {ep}/{total_epochs} ({time.perf_counter()-t_ep:.1f}s) | v7_val={vacc:.3f}% ({verr}err, nll={vnll:.4f}) | 660f={e660}err | HW={em+eu}err(M={em},U={eu}){mark}",
            flush=True,
        )

    assert best_sd is not None
    torch.save({"model_state_dict": best_sd, "name": name, "best_val_err": best_val_err, "best_val_nll": best_val_nll, "completed": True}, save_path)
    del net, ema, opt
    torch.cuda.empty_cache()
    return best_sd


def stage_train_v7_1h() -> None:
    """Guaranteed <=60-Minute 4-Architecture Super-Ensemble v7 (Supersampled 64->48 on 596,621 samples):
      1. ResNetCBAM48_v7  (warm-start from v6, 3+1 ep ~10 min)
      2. ConvNeXtSE48_v7  (warm-start from v6, 3+1 ep ~13 min)
      3. ConvViT48_v7     (warm-start from v6, 3+1 ep ~11 min)
      4. DenseECA48_v7    (BRAND-NEW 4th architecture family trained fresh, 5+1 ep ~16 min)
    Total ~52 minutes on Colab Tesla T4! Enables exact v7+v6 Weight-Space Soup + 4th-Arch Stacking!
    """
    t_all = time.perf_counter()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr_u8 = torch.from_numpy(np.load(DS_V7_DIR / "X_train.npy"))
    y_tr_all = torch.from_numpy(np.load(DS_V7_DIR / "y_train.npy")).long()
    X_val = np.load(DS_V7_DIR / "X_val.npy")
    y_val = torch.from_numpy(np.load(DS_V7_DIR / "y_val.npy")).long()

    # Load native 48x48 eval monitors (ZERO test leakage — logging only!)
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
    ds_meta = json.loads((DS_V7_DIR / "meta.json").read_text(encoding="utf-8"))

    ck_v6 = torch.load("/content/digit_cnn_v6_init.pt", map_location="cpu", weights_only=False)
    v6_md = ck_v6["models"]

    # 1. ResNetCBAM48: resume from saved pre-checkpoint (if uploaded) for 1+1 clean polish (~6.5m) else 3+1 from v6
    m_a = SudokuResNetCBAM48(NUM_CLASSES)
    pre_a = Path("/content/v7_1h_a_pre.pt")
    if pre_a.exists():
        print("[M1] Resuming ResNetCBAM48_v7 from saved checkpoint /content/v7_1h_a_pre.pt (1+1 clean polish)!", flush=True)
        m_a.load_state_dict(torch.load(pre_a, map_location="cpu", weights_only=False)["model_state_dict"])
        m1_base, m1_pol, m1_lr = 1, 1, 1.1e-4
    else:
        m_a.load_state_dict(v6_md["resnet_cbam"])
        m1_base, m1_pol, m1_lr = 3, 1, 2.4e-4
    sd_a = _train_one_1h_48(
        "ResNetCBAM48_v7", m_a, Path("/content/v7_1h_a.pt"),
        X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device,
        base_epochs=m1_base, polish_epochs=m1_pol, lr=m1_lr, samples_per_ep=380000, batch_size=512, is_warmstart=True,
    )

    # 2. ConvNeXtSE48 (warm-start from v6)
    m_b = SudokuConvNeXtSE48(NUM_CLASSES)
    m_b.load_state_dict(v6_md["convnext_se"])
    sd_b = _train_one_1h_48(
        "ConvNeXtSE48_v7", m_b, Path("/content/v7_1h_b.pt"),
        X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device,
        base_epochs=3, polish_epochs=1, lr=2.2e-4, samples_per_ep=380000, batch_size=512, is_warmstart=True,
    )

    # 3. ConvViT48 (warm-start from v6)
    m_c = SudokuConvViT48(NUM_CLASSES, img_size=48)
    m_c.load_state_dict(v6_md["conv_vit"])
    sd_c = _train_one_1h_48(
        "ConvViT48_v7", m_c, Path("/content/v7_1h_c.pt"),
        X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device,
        base_epochs=3, polish_epochs=1, lr=1.8e-4, samples_per_ep=380000, batch_size=512, is_warmstart=True,
    )

    # 4. Brand-New 4th Architecture Family: DenseNet-ECA (fresh on all 596k supersampled data!)
    m_d = SudokuDenseECAFast64(NUM_CLASSES)
    sd_d = _train_one_1h_48(
        "DenseECA48_v7", m_d, Path("/content/v7_1h_d.pt"),
        X_tr_u8, y_tr_all, X_val, y_val, X660, y660, Xhw, yhw, device,
        base_epochs=5, polish_epochs=1, lr=2.4e-3, samples_per_ep=380000, batch_size=512, is_warmstart=False,
    )

    del X_tr_u8, y_tr_all
    gc.collect()

    specs = [
        ("resnet_cbam", SudokuResNetCBAM48(NUM_CLASSES), sd_a),
        ("convnext_se", SudokuConvNeXtSE48(NUM_CLASSES), sd_b),
        ("conv_vit", SudokuConvViT48(NUM_CLASSES, img_size=48), sd_c),
        ("dense_eca", SudokuDenseECAFast64(NUM_CLASSES), sd_d),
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
        print(f"  [INDIV 4-ARCH] {key:14s} T={t:.3f} | v7_val={100*(1-ev/len(y_val)):.3f}% ({ev}err) | 660f={e6}err | HW={em+eu}err(M={em},U={eu})", flush=True)
        del net_i
        torch.cuda.empty_cache()

    keys = [s[0] for s in specs]
    rng = np.random.default_rng(42)
    cands = [[0.25, 0.25, 0.25, 0.25], [0.32, 0.22, 0.24, 0.22], [0.35, 0.20, 0.25, 0.20], [0.30, 0.20, 0.25, 0.25]]
    for _ in range(500):
        w = rng.uniform(0.10, 0.45, size=4)
        cands.append((w / w.sum()).tolist())
    best_err, best_nll, best_w = 10**9, float("inf"), [0.32, 0.22, 0.24, 0.22]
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

    print("\n========== v7 1-HOUR 4-ARCH SUPER-ENSEMBLE RAW SUMMARY ==========", flush=True)
    print(f"  Total Time       : {(time.perf_counter()-t_all)/60.0:.1f} min", flush=True)
    print(f"  v7_val ({len(y_val):,}) : {100*(1-best_err/len(y_val)):.3f}% ({best_err} err, NLL={best_nll:.5f})", flush=True)
    print(f"  weights          : {w_map}", flush=True)
    print(f"  temperatures     : {temps}", flush=True)
    print(f"  660-Font (6,600) : {100*(1-e6/len(y660)):.3f}% ({e6} err)", flush=True)
    print(f"  Unseen HW (12007): {100*(1-(em+eu)/len(yhw)):.3f}% ({em+eu} err: MNIST={em}, USPS={eu})", flush=True)

    meta = {
        "arch": "ensemble_v7_48",
        "version": "v7_4arch_raw",
        "patch_size": 48,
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
                "resnet_cbam": sd_a,
                "convnext_se": sd_b,
                "conv_vit": sd_c,
                "dense_eca": sd_d,
            },
            "metadata": meta,
        },
        "/content/digit_cnn_v7_1h_raw.pt",
    )
    print("[SAVED] /content/digit_cnn_v7_1h_raw.pt!", flush=True)


def main() -> None:
    stage = os.environ.get("V7_STAGE", "data").strip().lower()
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[COLAB v7 APEX] stage={stage} | DEVICE={dev} | CPU={os.cpu_count()} | PyTorch={torch.__version__}", flush=True)

    if stage == "data":
        stage_data_v7()
    elif stage == "train_1h":
        stage_train_v7_1h()
    elif stage == "train_60m":
        stage_train_60m_v7()
    elif stage == "m1_resnet":
        train_single_backbone_v7("ResNetCBAM64_v7", SudokuResNetCBAM64, Path("/content/v7_m1_resnet64.pt"), base_epochs=5, polish_epochs=2, lr=2.2e-3, batch_size=512)
    elif stage == "m2_convnextv2":
        train_single_backbone_v7("ConvNeXtV2_64_v7", SudokuConvNeXtV2_64, Path("/content/v7_m2_convnextv2_64.pt"), base_epochs=5, polish_epochs=2, lr=1.8e-3, batch_size=384)
    elif stage == "m3_convvit":
        train_single_backbone_v7("ConvViT64_v7", SudokuConvViT64, Path("/content/v7_m3_convvit64.pt"), base_epochs=5, polish_epochs=2, lr=1.4e-3, batch_size=512)
    elif stage == "m4_denseeca":
        train_single_backbone_v7("DenseECA64_v7", SudokuDenseECA64, Path("/content/v7_m4_denseeca64.pt"), base_epochs=5, polish_epochs=2, lr=2.0e-3, batch_size=384)
    elif stage == "distill_student":
        stage_distill_student_v7()
    elif stage == "calibrate":
        stage_calibrate_v7()
    else:
        raise ValueError(f"Unknown V7_STAGE: {stage}")


if __name__ == "__main__":
    main()
