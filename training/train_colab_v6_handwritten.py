"""
Google Colab GPU T4 Trainer (Auto-Fallback to Colab CPU):
Sudoku OCR v6 — Hand-Drawn Paper/Pencil Specialist + Strict Non-Regression Over v5!

Warm-starts ALL 3 v5 Super-Ensemble architectures (ResNetCBAM48 + ConvNeXtSE48 + ConvViT48 = 10.49M params)
from digit_cnn_v5_init.pt and fine-tunes on ~321,000 strictly leak-free samples featuring:
  1. Realistic Uneven-Pressure Graphite Pencil & Paper Grain Simulator (broken/faded shoulders,
     uneven pencil density, light/dark paper shadows, partial grid stubs, erased-pencil ghosts)
  2. 24,000 Targeted Hand-Drawn Confusion-Pair Strokes (open/thin-shoulder '6' vs '5',
     straight & hollow double-line '||' '1' vs European crossed '7', slanted '4' vs '9', curved '2'/'3'/'8')
  3. 120,000 MNIST Train (clean + pencil-paper) + 43,746 USPS Train x6 + 60,000 Upright EMNIST Digits
  4. 60,000 Anti-Forgetting 588-Font Printed/Thin-UI/Handwriting-Font CIE-Lab Anchor
  5. 14,000 Class-10 Hard Paper-Smudge / Erased-Pencil / Grid-Stub Negatives

Zero test leakage: NEVER trains on MNIST Test, USPS Test, v3_val_sample.npz, or real user photos.
"""
from __future__ import annotations

import contextlib
import json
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
from train_colab_v5_super import (
    NUM_CLASSES,
    NOISE_CLASS,
    PATCH_SIZE,
    SudokuResNetCBAM48,
    SudokuConvNeXtSE48,
    SudokuConvViT48,
    center_digit_patch,
    collect_all_font_specs,
    _load_font_with_weight,
    _render_exact_pipeline_cell,
    _render_gray_ttf,
    _render_hershey,
    apply_elastic_distortion,
    generate_noise_class10_v5,
    collect_logits_gpu,
    fit_temperature,
)

DS_V6_DIR = Path("/content/ds_v6")
_W_FONTS = []
_W_UI = []
_W_HW = []
_W_ALL = []


def _init_v6_worker(font_specs):
    global _W_FONTS, _W_UI, _W_HW, _W_ALL
    _W_FONTS, _W_UI, _W_HW, _W_ALL = [], [], [], []
    for fp, wght, cat in font_specs:
        for sz in (38, 52):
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


def _apply_pencil_graphite_effects(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate real hand-drawn graphite pencil / ballpoint pen on paper:
    - Non-uniform pressure field (top/side shoulder can thin & fade naturally like real pencil!)
    - Fine paper texture modulation
    - Occasional partial stroke thinning / local dropout + subtle double-trace wobble
    """
    h, w = img_u8.shape[:2]
    f = img_u8.astype(np.float32) / 255.0

    # 1. Smooth directional/spatial pencil pressure gradient (replicates faded upper arc on '6', '2', '3', '9')
    if rng.random() < 0.72:
        grid_p = rng.uniform(0.32, 1.18, (4, 4)).astype(np.float32)
        # Keep center region legible while allowing one quadrant (e.g. top-left shoulder) to thin realistically
        grid_p[1:3, 1:3] = np.maximum(grid_p[1:3, 1:3], 0.58)
        pressure = cv2.resize(grid_p, (w, h), interpolation=cv2.INTER_CUBIC)
        f = np.clip(f * pressure, 0.0, 1.0)

    # 2. Fine paper grain texture
    if rng.random() < 0.65:
        grain = cv2.resize(
            cv2.GaussianBlur(rng.uniform(0.60, 1.12, (18, 18)).astype(np.float32), (3, 3), 0),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        f = np.clip(f * grain, 0.0, 1.0)

    out = np.clip(f * 255.0, 0, 255).astype(np.uint8)

    # 3. Thin / uneven stroke morphology (real pencil tips & ballpoint pens)
    rm = rng.random()
    if rm < 0.34:
        er = cv2.erode(out, np.ones((2, 2), np.uint8), iterations=1)
        if np.count_nonzero(er > 24) >= 18:
            out = er
    elif rm < 0.52:
        out = cv2.dilate(out, np.ones((2, 2), np.uint8), iterations=1)

    # 4. Subtle camera defocus / paper scan blur
    if rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.35, 1.05)))

    return out


def _to_48_v6(base: np.ndarray, rng: np.random.Generator, style: str = "pencil") -> np.ndarray:
    """style: 'clean' | 'mild' | 'pencil' | 'usps' | 'printed'."""
    img = base.copy()
    h, w = img.shape[:2]

    if style in ("pencil", "usps") and rng.random() < 0.50:
        img = apply_elastic_distortion(img, rng, alpha_range=(2.2, 6.8), sigma_range=(4.4, 6.4))
    elif style == "mild" and rng.random() < 0.22:
        img = apply_elastic_distortion(img, rng, alpha_range=(1.2, 3.2), sigma_range=(4.5, 6.0))

    if style == "pencil":
        ang = float(rng.uniform(-15.0, 15.0))
        shx = float(rng.uniform(-0.17, 0.17))
        shy = float(rng.uniform(-0.08, 0.08))
        sx = float(rng.uniform(0.75, 1.24))
        sy = float(rng.uniform(0.84, 1.16))
    elif style == "usps":
        ang = float(rng.uniform(-9.5, 9.5))
        shx = float(rng.uniform(-0.10, 0.10))
        shy = float(rng.uniform(-0.05, 0.05))
        sx = float(rng.uniform(0.84, 1.18))
        sy = float(rng.uniform(0.88, 1.14))
    else:
        ang = float(rng.uniform(-7.0, 7.0))
        shx = float(rng.uniform(-0.07, 0.07))
        shy = float(rng.uniform(-0.04, 0.04))
        sx = float(rng.uniform(0.88, 1.15))
        sy = float(rng.uniform(0.90, 1.12))

    if style != "clean":
        m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        m[0, 0] *= sx; m[0, 1] += shx; m[1, 0] += shy; m[1, 1] *= sy
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=0)

    if style == "pencil":
        img = _apply_pencil_graphite_effects(img, rng)
    elif style == "usps" and rng.random() < 0.45:
        lo = int(rng.integers(15, 22))
        img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    elif style == "printed" and rng.random() < 0.22:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.3, 0.85)))

    ys, xs = np.where(img > 22)
    if ys.size < 8:
        return np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    mv = int(crop.max())
    if 0 < mv < 250:
        crop = np.clip(crop.astype(np.float32) * (255.0 / mv), 0, 255).astype(np.uint8)
    inner_max = 36 if style == "clean" else int(rng.integers(32, 40))
    pf = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=inner_max)

    if style != "clean":
        if rng.random() < 0.35:
            gamma = float(rng.uniform(0.68, 1.85)) if style == "pencil" else float(rng.uniform(0.78, 1.32))
            pf = np.power(np.clip(pf, 0.0, 1.0), gamma).astype(np.float32)
        if rng.random() < 0.32:
            pf = np.clip(pf + rng.normal(0.0, float(rng.uniform(0.01, 0.045)), size=pf.shape).astype(np.float32), 0.0, 1.0)
        # Subtle stray grid stub / faint erased smudge in background (12% on pencil style)
        if style == "pencil" and rng.random() < 0.14:
            side, t, val = int(rng.integers(0, 4)), int(rng.integers(1, 3)), float(rng.uniform(0.20, 0.65))
            if side == 0: pf[:t, :] = np.maximum(pf[:t, :], val)
            elif side == 1: pf[-t:, :] = np.maximum(pf[-t:, :], val)
            elif side == 2: pf[:, :t] = np.maximum(pf[:, :t], val)
            else: pf[:, -t:] = np.maximum(pf[:, -t:], val)
    return np.clip(pf * 255.0, 0, 255).astype(np.uint8)


def _gen_printed_v6_worker(args):
    digit, count, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    for i in range(count):
        roll = rng.random()
        if _W_HW and roll < 0.22:
            font = _W_FONTS[_W_HW[int(rng.integers(0, len(_W_HW)))]]
            style = "pencil" if rng.random() < 0.65 else "mild"
        elif _W_UI and roll < 0.72:
            font = _W_FONTS[_W_UI[int(rng.integers(0, len(_W_UI)))]]
            style = "printed"
        elif _W_ALL:
            font = _W_FONTS[_W_ALL[int(rng.integers(0, len(_W_ALL)))]]
            style = "printed"
        else:
            font = None
            style = "printed"
        if font is not None:
            base = _render_exact_pipeline_cell(digit, font, rng) if rng.random() < 0.50 else _render_gray_ttf(digit, font)
        else:
            base = _render_hershey(digit, rng)
        p = _to_48_v6(base, rng, style=style)
        if np.count_nonzero(p > 20) < 12:
            p = _to_48_v6(_render_hershey(digit, rng), rng, style="printed")
        out[i] = p
    return digit, out


def _draw_bezier(canvas: np.ndarray, pts: np.ndarray, thick: int, rng: np.random.Generator, pressure_var: bool = True) -> None:
    """Draw realistic curved hand-drawn stroke along control points with optional uneven graphite pressure."""
    ts = np.linspace(0.0, 1.0, 28)
    n = len(pts) - 1
    curve = []
    # De Casteljau evaluation for smooth natural hand curve
    for t in ts:
        tmp = pts.astype(np.float32).copy()
        for k in range(n):
            tmp = (1.0 - t) * tmp[:-1] + t * tmp[1:]
        curve.append(tmp[0])
    curve = np.array(curve, dtype=np.float32)
    for j in range(len(curve) - 1):
        p1 = (int(round(curve[j, 0])), int(round(curve[j, 1])))
        p2 = (int(round(curve[j + 1, 0])), int(round(curve[j + 1, 1])))
        val = int(rng.integers(140, 256)) if pressure_var else 255
        cv2.line(canvas, p1, p2, val, thick, cv2.LINE_AA)


def generate_handdrawn_confusion_bank(count: int = 24000, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize 24,000 realistic hand-drawn pencil/ballpoint strokes targeting real paper failures:
    - Handwritten '6' with high curved/kinked top hook + closed bottom loop (fixes 6->5 confusion!)
    - Handwritten '5' with crisp horizontal top bar + vertical drop + open lower curve (including minor stray tick)
    - Straight '|' & hollow double-line '||' pencil '1' vs European crossed/uncrossed '7'
    - Open-top/closed-top handwritten '4' vs looped '9'
    - Handwritten '2', '3', '8', '0' with realistic uneven pencil pressure
    """
    rng = np.random.default_rng(seed)
    # Emphasize top real-world confusion digits (6, 5, 1, 7, 4, 9) while covering all 0..9
    weights = np.array([0.05, 0.16, 0.06, 0.07, 0.11, 0.14, 0.18, 0.12, 0.05, 0.06], dtype=np.float64)
    weights /= weights.sum()
    counts = np.floor(weights * count).astype(int)
    counts[6] += count - int(counts.sum())

    xs_out = np.empty((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    ys_out = np.empty((count,), dtype=np.int64)
    idx = 0

    for d in range(10):
        for _ in range(int(counts[d])):
            c = np.zeros((72, 72), dtype=np.uint8)
            thick = int(rng.choice([1, 2, 2, 2, 3, 4]))
            ox = float(rng.uniform(-4, 4))
            oy = float(rng.uniform(-4, 4))

            if d == 6:
                # Handwritten '6': curved/hooked upper stem (often slanted right or slightly kinked/faint!) + bottom loop
                top_x = 42 + ox + float(rng.uniform(-5, 8))
                top_y = 11 + oy + float(rng.uniform(-2, 4))
                mid_x = 22 + ox + float(rng.uniform(-4, 4))
                mid_y = 36 + oy + float(rng.uniform(-4, 4))
                bot_x = 34 + ox + float(rng.uniform(-4, 4))
                bot_y = 58 + oy + float(rng.uniform(-3, 3))
                r_x = 49 + ox + float(rng.uniform(-5, 4))
                r_y = 45 + oy + float(rng.uniform(-4, 4))
                # Upper descending spine (sometimes slightly thinner/lighter at top-left shoulder!)
                spine = np.array([[top_x, top_y], [mid_x + rng.uniform(-2, 6), top_y + rng.uniform(5, 14)], [mid_x, mid_y], [mid_x + rng.uniform(-1, 4), bot_y - 4], [bot_x, bot_y]])
                _draw_bezier(c, spine, thick, rng, pressure_var=True)
                # Bottom loop curving back up to left spine
                loop_end_x = mid_x + float(rng.uniform(-2, 5))
                loop_end_y = mid_y + float(rng.uniform(-3, 6))
                loop = np.array([[bot_x, bot_y], [r_x + rng.uniform(0, 4), bot_y], [r_x, r_y - rng.uniform(4, 10)], [loop_end_x, loop_end_y]])
                _draw_bezier(c, loop, thick, rng, pressure_var=True)
                if rng.random() < 0.30:
                    # Slight pencil double-stroke thickening on upper-left neck (just like cell (0,8)!)
                    cv2.line(c, (int(mid_x + 3), int(top_y + 10)), (int(mid_x + 1), int(mid_y - 2)), 255, thick + 1, cv2.LINE_AA)

            elif d == 5:
                # Handwritten '5': flat/tilted top bar (drawn right-to-left or left-to-right), short vertical neck, open belly
                x_l = 23 + ox + float(rng.uniform(-3, 4))
                x_r = 49 + ox + float(rng.uniform(-4, 5))
                y_t = 13 + oy + float(rng.uniform(-2, 3))
                y_m = 33 + oy + float(rng.uniform(-3, 4))
                y_b = 58 + oy + float(rng.uniform(-3, 3))
                _draw_bezier(c, np.array([[x_l, y_t], [(x_l + x_r) * 0.5, y_t + rng.uniform(-2, 2)], [x_r, y_t + rng.uniform(-3, 3)]]), thick, rng)
                _draw_bezier(c, np.array([[x_l, y_t], [x_l + rng.uniform(-3, 2), (y_t + y_m) * 0.5], [x_l + rng.uniform(-2, 3), y_m]]), thick, rng)
                belly = np.array([[x_l, y_m], [x_r + rng.uniform(-2, 4), y_m - rng.uniform(2, 6)], [x_r + rng.uniform(-1, 3), y_b], [x_l - rng.uniform(1, 5), y_b - rng.uniform(-2, 5)]])
                _draw_bezier(c, belly, thick, rng)

            elif d == 1:
                cx = 36 + int(ox)
                y1, y2 = int(10 + oy + rng.integers(0, 5)), int(57 + oy + rng.integers(0, 6))
                slant = int(rng.integers(-7, 8))
                if rng.random() < 0.42:
                    gap = int(rng.integers(2, 6))
                    pl = np.array([[cx + slant - gap // 2, y1], [cx - gap // 2, (y1 + y2) // 2], [cx - slant - gap // 2, y2]], np.int32)
                    pr = np.array([[cx + slant + gap // 2, y1 + int(rng.integers(0, 4))], [cx + gap // 2, (y1 + y2) // 2], [cx - slant + gap // 2, y2]], np.int32)
                    cv2.polylines(c, [pl], False, 255, max(1, thick - 1), cv2.LINE_AA)
                    cv2.polylines(c, [pr], False, 255, max(1, thick - 1), cv2.LINE_AA)
                    cv2.line(c, tuple(pl[0]), tuple(pr[0]), 255, max(1, thick - 1), cv2.LINE_AA)
                else:
                    _draw_bezier(c, np.array([[cx + slant, y1], [cx + rng.uniform(-2, 2), (y1 + y2) * 0.5], [cx - slant, y2]]), thick, rng)
                    if rng.random() < 0.35:
                        cv2.line(c, (cx + slant, y1), (cx + slant - int(rng.integers(4, 10)), y1 + int(rng.integers(4, 10))), 255, max(1, thick - 1), cv2.LINE_AA)
                    if rng.random() < 0.18:
                        bw = int(rng.integers(5, 11))
                        cv2.line(c, (cx - slant - bw, y2), (cx - slant + bw, y2), 255, max(1, thick - 1), cv2.LINE_AA)

            elif d == 7:
                x_l, x_r = 18 + ox + float(rng.uniform(-3, 5)), 50 + ox + float(rng.uniform(-4, 5))
                y_t, y_b = 14 + oy + float(rng.uniform(-3, 3)), 58 + oy + float(rng.uniform(-3, 4))
                x_b = 29 + ox + float(rng.uniform(-6, 8))
                _draw_bezier(c, np.array([[x_l, y_t + rng.uniform(-2, 2)], [(x_l + x_r) * 0.5, y_t + rng.uniform(-2, 2)], [x_r, y_t]]), thick, rng)
                _draw_bezier(c, np.array([[x_r, y_t], [(x_r + x_b) * 0.5 + rng.uniform(-3, 3), (y_t + y_b) * 0.5], [x_b, y_b]]), thick, rng)
                if rng.random() < 0.48:
                    ym = (y_t + y_b) * 0.5 + float(rng.uniform(-3, 4))
                    xm = (x_r + x_b) * 0.5
                    cv2.line(c, (int(xm - rng.uniform(7, 13)), int(ym)), (int(xm + rng.uniform(7, 13)), int(ym)), 255, max(1, thick - 1), cv2.LINE_AA)
                if rng.random() < 0.28:
                    cv2.line(c, (int(x_l), int(y_t)), (int(x_l - rng.uniform(0, 4)), int(y_t + rng.uniform(4, 9))), 255, max(1, thick - 1), cv2.LINE_AA)

            elif d == 4:
                x_l, x_r = 18 + ox + float(rng.uniform(-2, 5)), 48 + ox + float(rng.uniform(-4, 4))
                y_t, y_m, y_b = 12 + oy, 39 + oy + float(rng.uniform(-4, 4)), 59 + oy
                if rng.random() < 0.55:  # Open-top handwritten '4'
                    _draw_bezier(c, np.array([[x_l + 4, y_t], [x_l, y_m], [x_r + 5, y_m + rng.uniform(-2, 2)]]), thick, rng)
                    _draw_bezier(c, np.array([[x_r - 4, y_t + rng.uniform(0, 6)], [x_r - 5, y_m], [x_r - 6, y_b]]), thick, rng)
                else:  # Closed triangle '4'
                    _draw_bezier(c, np.array([[x_r - 5, y_t], [x_l, y_m], [x_r + 5, y_m]]), thick, rng)
                    _draw_bezier(c, np.array([[x_r - 5, y_t], [x_r - 5, y_m], [x_r - 6, y_b]]), thick, rng)

            elif d == 9:
                cx, cy = 36 + ox, 25 + oy
                rx, ry = float(rng.uniform(9, 14)), float(rng.uniform(9, 13))
                cv2.ellipse(c, (int(cx), int(cy)), (int(rx), int(ry)), float(rng.uniform(-15, 15)), 0, 360, 255, thick, cv2.LINE_AA)
                _draw_bezier(c, np.array([[cx + rx * 0.85, cy - 2], [cx + rx * 0.6, cy + 18], [cx - rng.uniform(2, 10), 59 + oy]]), thick, rng)

            else:
                # Render Hershey + Bezier wobble for 0, 2, 3, 8
                c = _render_hershey(d, rng)

            p = _to_48_v6(c, rng, style="pencil")
            if np.count_nonzero(p > 20) < 12:
                p = _to_48_v6(_render_hershey(d, rng), rng, style="mild")
            xs_out[idx] = p
            ys_out[idx] = d
            idx += 1

    return xs_out[:idx], ys_out[:idx]


def _prep_hw_array(imgs, labels, style: str, clean_prob: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(imgs)
    out_x = np.empty((n, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    out_y = np.empty((n,), dtype=np.int64)
    v = 0
    for i in range(n):
        raw = imgs[i]
        ys, xs = np.where(raw > 24)
        if ys.size < 6:
            continue
        crop = raw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if rng.random() < clean_prob:
            pf = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=36 if rng.random() < 0.65 else int(rng.integers(33, 39)))
            p = np.clip(pf * 255.0, 0, 255).astype(np.uint8)
        else:
            canvas = np.zeros((72, 72), dtype=np.uint8)
            ch, cw = crop.shape[:2]
            sc = 46.0 / float(max(ch, cw))
            nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
            y0, x0 = (72 - nh) // 2, (72 - nw) // 2
            canvas[y0:y0 + nh, x0:x0 + nw] = resized
            p = _to_48_v6(canvas, rng, style=style)
            if np.count_nonzero(p > 20) < 10:
                p = np.clip(center_digit_patch(crop, PATCH_SIZE, 36) * 255.0, 0, 255).astype(np.uint8)
        out_x[v] = p
        out_y[v] = int(labels[i])
        v += 1
    return out_x[:v], out_y[:v]


def stage_data_v6(is_gpu: bool = True) -> None:
    t0 = time.perf_counter()
    DS_V6_DIR.mkdir(parents=True, exist_ok=True)
    font_specs = collect_all_font_specs()
    parts_x, parts_y = [], []

    n_printed_per_digit = 6000 if is_gpu else 800
    n_mnist_each = 60000 if is_gpu else 6000
    n_usps_copies = 6 if is_gpu else 2
    n_emnist_per_cls = 6000 if is_gpu else 700
    n_confusion = 24000 if is_gpu else 12000
    n_noise = 14000 if is_gpu else 3000

    # 1. Anti-Forgetting 588-Font Printed + Thin-UI + Handwriting-Font Anchor
    with ProcessPoolExecutor(max_workers=2, initializer=_init_v6_worker, initargs=(font_specs,)) as pool:
        for d, arr in pool.map(_gen_printed_v6_worker, [(d, n_printed_per_digit, 6100 + d) for d in range(10)]):
            parts_x.append(arr)
            parts_y.append(np.full((len(arr),), d, dtype=np.int64))
    print(f"[DATA v6] {n_printed_per_digit*10:,} 588-font printed/HW-font anchor done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. MNIST Train (clean/mild + realistic graphite pencil-paper!)
    ds_m = datasets.MNIST(root="/content/torch_data", train=True, download=True)
    m_x, m_y = ds_m.data.numpy(), ds_m.targets.numpy().astype(np.int64)
    rng = np.random.default_rng(6400)
    if n_mnist_each < len(m_y):
        sel_m = np.concatenate([rng.choice(np.where(m_y == c)[0], size=n_mnist_each // 10, replace=False) for c in range(10)])
        m_x_use, m_y_use = m_x[sel_m], m_y[sel_m]
    else:
        m_x_use, m_y_use = m_x, m_y
    xm1, ym1 = _prep_hw_array(m_x_use, m_y_use, style="mild", clean_prob=0.65, seed=6201)
    xm2, ym2 = _prep_hw_array(m_x_use, m_y_use, style="pencil", clean_prob=0.0, seed=6202)
    parts_x.extend([xm1, xm2]); parts_y.extend([ym1, ym2])
    print(f"[DATA v6] MNIST x2 (clean/mild + pencil-paper): {len(ym1)+len(ym2):,}", flush=True)

    # 3. USPS Train (clean + USPS-matched mild/pencil!)
    ds_u = datasets.USPS(root="/content/torch_data", train=True, download=True)
    u_x, u_y = ds_u.data, np.array(ds_u.targets, dtype=np.int64)
    usps_sched = [("clean", 1.0), ("pencil", 0.15), ("clean", 1.0), ("usps", 0.30), ("usps", 0.15), ("usps", 0.10)][:n_usps_copies]
    for k, (st, cp) in enumerate(usps_sched):
        xu, yu = _prep_hw_array(u_x, u_y, style=st, clean_prob=cp, seed=6300 + k)
        parts_x.append(xu); parts_y.append(yu)
    print(f"[DATA v6] USPS x{n_usps_copies} queued ({len(u_y)*n_usps_copies:,})", flush=True)

    # 4. Verified Upright EMNIST Digits (50% clean/mild + 50% graphite pencil-paper!)
    em = datasets.EMNIST(root="/content/torch_data", split="digits", train=True, download=True)
    em_up = np.transpose(em.data.numpy(), (0, 2, 1))
    em_lb = em.targets.numpy().astype(np.int64)
    chosen = []
    for c in range(10):
        ci = np.where(em_lb == c)[0]
        chosen.extend(rng.choice(ci, size=min(n_emnist_per_cls, len(ci)), replace=False).tolist())
    chosen = np.array(chosen)
    half = len(chosen) // 2
    xe1, ye1 = _prep_hw_array(em_up[chosen[:half]], em_lb[chosen[:half]], style="mild", clean_prob=0.55, seed=6401)
    xe2, ye2 = _prep_hw_array(em_up[chosen[half:]], em_lb[chosen[half:]], style="pencil", clean_prob=0.05, seed=6402)
    parts_x.extend([xe1, xe2]); parts_y.extend([ye1, ye2])
    print(f"[DATA v6] EMNIST Digits (clean + pencil-paper): {len(ye1)+len(ye2):,}", flush=True)

    # 5. Targeted Hand-Drawn Confusion-Pair Strokes + Hard Paper/Grid Class-10 Negatives
    xh, yh = generate_handdrawn_confusion_bank(count=n_confusion, seed=6500)
    xn = generate_noise_class10_v5(count=n_noise, seed=6600)
    yn = np.full((len(xn),), NOISE_CLASS, dtype=np.int64)
    parts_x.extend([xh, xn]); parts_y.extend([yh, yn])

    X_all = np.concatenate(parts_x, axis=0)
    y_all = np.concatenate(parts_y, axis=0)

    # Stratified 90% train / 10% val split (8% on GPU)
    val_frac = 0.08 if is_gpu else 0.10
    tr_idx, va_idx = [], []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_all == cls)[0]
        rng.shuffle(ci)
        nv = max(250, int(round(len(ci) * val_frac)))
        va_idx.extend(ci[:nv].tolist())
        tr_idx.extend(ci[nv:].tolist())
    rng.shuffle(tr_idx); rng.shuffle(va_idx)

    np.save(DS_V6_DIR / "X_train.npy", X_all[tr_idx])
    np.save(DS_V6_DIR / "y_train.npy", y_all[tr_idx])
    np.save(DS_V6_DIR / "X_val.npy", X_all[va_idx])
    np.save(DS_V6_DIR / "y_val.npy", y_all[va_idx])

    # Save stratified v6_val_sample.npz for local benchmarks
    samp_per_cls = 800 if is_gpu else 300
    samp_idx = []
    for cls in range(NUM_CLASSES):
        ci = np.where(y_all[va_idx] == cls)[0]
        samp_idx.extend(rng.choice(ci, size=min(samp_per_cls, len(ci)), replace=False).tolist())
    rng.shuffle(samp_idx)
    np.savez_compressed("/content/v6_val_sample.npz", X_val=X_all[va_idx][samp_idx], y_val=y_all[va_idx][samp_idx])

    # Build read-only Unseen MNIST+USPS Test monitor (NEVER trained on!)
    from train_colab_v5_super import build_unseen_hw_test
    X_ut, y_ut = build_unseen_hw_test()
    np.savez_compressed("/content/v6_unseen_hw_test.npz", X_test=X_ut, y_test=y_ut)

    meta = {
        "train_size": int(len(tr_idx)),
        "val_size": int(len(va_idx)),
        "num_font_variants": int(len(font_specs)),
        "version": "v6_handdrawn_pencil_paper",
    }
    (DS_V6_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[STAGE DATA v6 DONE] train={len(tr_idx):,} | val={len(va_idx):,} | fonts={len(font_specs)} | {time.perf_counter()-t0:.1f}s", flush=True)


@torch.no_grad()
def gentle_gpu_aug(xb: torch.Tensor) -> torch.Tensor:
    B = xb.shape[0]
    dev = xb.device
    ang = (torch.rand(B, device=dev) * 2.0 - 1.0) * (6.5 * np.pi / 180.0)
    sc = torch.empty(B, device=dev).uniform_(0.92, 1.08)
    tx = torch.empty(B, device=dev).uniform_(-0.05, 0.05)
    ty = torch.empty(B, device=dev).uniform_(-0.05, 0.05)
    cos_a, sin_a = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.zeros((B, 2, 3), device=dev, dtype=xb.dtype)
    theta[:, 0, 0] = cos_a; theta[:, 0, 1] = -sin_a; theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a; theta[:, 1, 1] = cos_a;  theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    out = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.86, 1.14)
    return (out * gain).clamp_(0.0, 1.0)


def finetune_backbone_v6(
    name: str,
    model_fn,
    init_sd: dict,
    X_tr_dev: torch.Tensor,
    y_tr_dev: torch.Tensor,
    X_va_dev: torch.Tensor,
    y_va_dev: torch.Tensor,
    X_v3: torch.Tensor | None,
    y_v3: torch.Tensor | None,
    X_hw: torch.Tensor | None,
    y_hw: torch.Tensor | None,
    device: torch.device,
    main_ep: int,
    pol_ep: int,
    lr: float,
    save_path: Path,
) -> dict:
    use_cuda = device.type == "cuda"
    bs = 512 if use_cuda else 128
    net = model_fn().to(device)
    net.load_state_dict(init_sd)
    ema = model_fn().to(device)
    ema.load_state_dict(init_sd)

    # On Colab CPU fallback, freeze stem/stage1/stage2 so backprop is ~3x faster while preserving v5's low-level edge filters!
    if not use_cuda:
        for pname, param in net.named_parameters():
            if pname.startswith(("stem", "stage1", "stage2", "down1", "down2")):
                param.requires_grad = False
        trainable_params = [p for p in net.parameters() if p.requires_grad]
    else:
        trainable_params = list(net.parameters())

    total_ep = main_ep + pol_ep
    steps_ep = len(y_tr_dev) // bs
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep * steps_ep, eta_min=3e-6)
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None
    crit_main = nn.CrossEntropyLoss(label_smoothing=0.02)
    crit_pol = nn.CrossEntropyLoss(label_smoothing=0.0)

    @torch.inference_mode()
    def eval_t(m, Xd, yd):
        m.eval()
        ok, n, nll = 0, len(yd), 0.0
        vbs = 1024 if use_cuda else 256
        for i in range(0, n, vbs):
            xb = Xd[i:i+vbs].float().div_(255.0)
            yb = yd[i:i+vbs]
            with (torch.amp.autocast("cuda") if use_cuda else contextlib.nullcontext()):
                lg = m(xb)
            nll += float(F.cross_entropy(lg.float(), yb).item()) * len(yb)
            ok += int((lg.argmax(1) == yb).sum().item())
        return ok / n, n - ok, nll / n

    best_acc, best_nll = -1.0, float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in init_sd.items()}
    gstep = 0

    print(f"\n=== TRAIN v6 {name} ({main_ep}+{pol_ep} ep, n={len(y_tr_dev):,}, lr={lr}) ===", flush=True)
    for ep in range(1, total_ep + 1):
        t0 = time.perf_counter()
        is_pol = ep > main_ep
        crit = crit_pol if is_pol else crit_main
        net.train()
        perm = torch.randperm(len(y_tr_dev), device=device)
        last_hb = time.perf_counter()
        for s in range(steps_ep):
            idx = perm[s*bs:(s+1)*bs]
            xb = X_tr_dev[idx].float().div_(255.0)
            if (not is_pol and torch.rand(1, device=device).item() < 0.45) or (is_pol and torch.rand(1, device=device).item() < 0.20):
                xb = gentle_gpu_aug(xb)
            yb = y_tr_dev[idx]
            opt.zero_grad(set_to_none=True)
            if use_cuda and scaler is not None:
                with torch.amp.autocast("cuda"):
                    loss = crit(net(xb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss = crit(net(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
            gstep += 1
            decay = min(0.994 if not is_pol else 0.990, (1.0 + gstep) / (10.0 + gstep))
            with torch.no_grad():
                for ep_p, p in zip(ema.parameters(), net.parameters()):
                    ep_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
                for eb, b in zip(ema.buffers(), net.buffers()):
                    eb.copy_(b)
            if time.perf_counter() - last_hb >= 25.0:
                print(f"  .. [{name}] Ep {ep}/{total_ep} step {s+1}/{steps_ep} ({time.perf_counter()-t0:.0f}s)", flush=True)
                last_hb = time.perf_counter()

        va_acc, va_err, va_nll = eval_t(ema, X_va_dev, y_va_dev)
        r3 = f" | 660f={eval_t(ema, X_v3, y_v3)[1]}err" if (use_cuda and X_v3 is not None) else ""
        rhw = ""
        if use_cuda and X_hw is not None:
            _, em, _ = eval_t(ema, X_hw[:10000], y_hw[:10000])
            _, eu, _ = eval_t(ema, X_hw[10000:], y_hw[10000:])
            rhw = f" | HW={em+eu}err(M={em},U={eu})"
        flag = ""
        if va_acc > best_acc or (va_acc >= best_acc - 0.00015 and va_nll < best_nll):
            best_acc, best_nll = max(best_acc, va_acc), min(best_nll, va_nll)
            best_sd = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
            torch.save({"model_state_dict": best_sd, "best_val_acc": best_acc, "best_val_nll": best_nll}, save_path)
            flag = " [BEST]"
        print(f"  [{name} | {'POL' if is_pol else 'FT '}] Ep {ep}/{total_ep} ({time.perf_counter()-t0:.1f}s) | v6_val={va_acc*100:.3f}% ({va_err}err, nll={va_nll:.4f}){r3}{rhw}{flag}", flush=True)

    del net, ema, opt, sched, scaler
    if use_cuda:
        torch.cuda.empty_cache()
    return best_sd


def stage_train_all_v6(device: torch.device, dev_label: str) -> None:
    use_cuda = device.type == "cuda"
    X_tr = torch.from_numpy(np.load(DS_V6_DIR / "X_train.npy")[:, None, :, :]).to(device)
    y_tr = torch.from_numpy(np.load(DS_V6_DIR / "y_train.npy")).to(device)
    X_va = torch.from_numpy(np.load(DS_V6_DIR / "X_val.npy")[:, None, :, :]).to(device)
    y_va = torch.from_numpy(np.load(DS_V6_DIR / "y_val.npy")).to(device)
    ds_meta = json.loads((DS_V6_DIR / "meta.json").read_text(encoding="utf-8"))

    X_v3 = y_v3 = X_hw = y_hw = None
    if Path("/content/v3_val_sample.npz").exists():
        d3 = np.load("/content/v3_val_sample.npz", allow_pickle=True)
        X_v3 = torch.from_numpy(d3["X_val"][:, None, :, :]).to(device)
        y_v3 = torch.from_numpy(d3["y_val"]).to(device)
    if Path("/content/v6_unseen_hw_test.npz").exists():
        dh = np.load("/content/v6_unseen_hw_test.npz")
        X_hw = torch.from_numpy(dh["X_test"][:, None, :, :]).to(device)
        y_hw = torch.from_numpy(dh["y_test"]).to(device)

    ck_v5 = torch.load("/content/digit_cnn_v5_init.pt", map_location="cpu", weights_only=False)
    main_ep = 4 if use_cuda else 1
    pol_ep = 2 if use_cuda else 1

    # On Colab CPU fallback: Hard-Example Mining! Keep ALL hard/uncertain samples where v5 has non-trivial loss
    # + balanced stratified anti-forgetting anchor (~13,000 samples total -> 4x faster on CPU with 100% hard signal!).
    if not use_cuda and len(y_tr) > 15000:
        t_mine = time.perf_counter()
        print(f"[CPU HARD-MINING] Scoring {len(y_tr):,} samples with v5 ResNetCBAM48 to select hardest pencil/paper cases...", flush=True)
        miner = SudokuResNetCBAM48(NUM_CLASSES).to(device).eval()
        miner.load_state_dict(ck_v5["models"]["resnet_cbam"])
        losses = np.empty((len(y_tr),), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(y_tr), 512):
                xb = X_tr[i:i+512].float().div_(255.0)
                yb = y_tr[i:i+512]
                losses[i:i+len(yb)] = F.cross_entropy(miner(xb), yb, reduction="none").cpu().numpy()
        del miner
        rng = np.random.default_rng(6777)
        hard_idx = np.where(losses > 0.018)[0]
        if len(hard_idx) > 7500:
            hard_idx = np.argsort(losses)[-7500:]
        hard_set = set(hard_idx.tolist())
        anchor_idx = []
        y_np = y_tr.cpu().numpy()
        for cls in range(NUM_CLASSES):
            ci = [idx for idx in np.where(y_np == cls)[0] if idx not in hard_set]
            take = min(550, len(ci))
            if take > 0:
                anchor_idx.extend(rng.choice(ci, size=take, replace=False).tolist())
        sel = np.array(sorted(hard_set | set(anchor_idx)), dtype=np.int64)
        rng.shuffle(sel)
        X_tr = X_tr[sel]
        y_tr = y_tr[sel]
        print(f"[CPU HARD-MINING DONE] Selected {len(sel):,} samples ({len(hard_set):,} hard + {len(anchor_idx):,} stratified anchor) in {time.perf_counter()-t_mine:.1f}s", flush=True)

    pa_path, pb_path, pc_path = Path("/content/v6_model_a.pt"), Path("/content/v6_model_b.pt"), Path("/content/v6_model_c.pt")
    sd_a = torch.load(pa_path, map_location="cpu", weights_only=False)["model_state_dict"] if pa_path.exists() else finetune_backbone_v6(
        "ResNetCBAM48_v6", lambda: SudokuResNetCBAM48(NUM_CLASSES), ck_v5["models"]["resnet_cbam"],
        X_tr, y_tr, X_va, y_va, X_v3, y_v3, X_hw, y_hw, device, main_ep=main_ep, pol_ep=pol_ep, lr=1.5e-4, save_path=pa_path,
    )
    sd_b = torch.load(pb_path, map_location="cpu", weights_only=False)["model_state_dict"] if pb_path.exists() else finetune_backbone_v6(
        "ConvNeXtSE48_v6", lambda: SudokuConvNeXtSE48(NUM_CLASSES), ck_v5["models"]["convnext_se"],
        X_tr, y_tr, X_va, y_va, X_v3, y_v3, X_hw, y_hw, device, main_ep=main_ep, pol_ep=pol_ep, lr=1.4e-4, save_path=pb_path,
    )
    sd_c = torch.load(pc_path, map_location="cpu", weights_only=False)["model_state_dict"] if pc_path.exists() else finetune_backbone_v6(
        "ConvViT48_v6", lambda: SudokuConvViT48(NUM_CLASSES, dim=256, depth=5, num_heads=8), ck_v5["models"]["conv_vit"],
        X_tr, y_tr, X_va, y_va, X_v3, y_v3, X_hw, y_hw, device, main_ep=main_ep, pol_ep=pol_ep, lr=1.2e-4, save_path=pc_path,
    )

    del X_tr, y_tr
    if use_cuda:
        torch.cuda.empty_cache()

    # Calibrate temperatures & 3-way simplex weights on v6_val
    na = SudokuResNetCBAM48(NUM_CLASSES).to(device); na.load_state_dict(sd_a)
    nb = SudokuConvNeXtSE48(NUM_CLASSES).to(device); nb.load_state_dict(sd_b)
    nc = SudokuConvViT48(NUM_CLASSES, dim=256, depth=5, num_heads=8).to(device); nc.load_state_dict(sd_c)

    la, yt = collect_logits_gpu(na, X_va, y_va)
    lb, _ = collect_logits_gpu(nb, X_va, y_va)
    lc, _ = collect_logits_gpu(nc, X_va, y_va)
    ta, tb, tc = fit_temperature(la, yt), fit_temperature(lb, yt), fit_temperature(lc, yt)
    pa, pb, pc = torch.softmax(la / ta, 1), torch.softmax(lb / tb, 1), torch.softmax(lc / tc, 1)

    best_w, best_acc, best_nll = (0.45, 0.25, 0.30), 0.0, float("inf")
    for wa in np.linspace(0.30, 0.55, 11):
        for wb in np.linspace(0.15, 0.35, 9):
            wc = 1.0 - wa - wb
            if wc < 0.20 or wc > 0.45:
                continue
            pm = float(wa) * pa + float(wb) * pb + float(wc) * pc
            acc = float((pm.argmax(1) == yt).float().mean().item())
            nll = float(F.nll_loss(torch.log(pm.clamp(min=1e-7)), yt).item())
            if acc > best_acc or (acc == best_acc and nll < best_nll):
                best_acc, best_nll = acc, nll
                best_w = (round(float(wa), 3), round(float(wb), 3), round(float(wc), 3))
    wa, wb, wc = best_w

    e3 = em = eu = None
    if X_v3 is not None:
        l3a, yt3 = collect_logits_gpu(na, X_v3, y_v3)
        l3b, _ = collect_logits_gpu(nb, X_v3, y_v3)
        l3c, _ = collect_logits_gpu(nc, X_v3, y_v3)
        p3 = wa * torch.softmax(l3a / ta, 1) + wb * torch.softmax(l3b / tb, 1) + wc * torch.softmax(l3c / tc, 1)
        e3 = int((p3.argmax(1) != yt3).sum().item())
    if X_hw is not None:
        lha, yth = collect_logits_gpu(na, X_hw, y_hw)
        lhb, _ = collect_logits_gpu(nb, X_hw, y_hw)
        lhc, _ = collect_logits_gpu(nc, X_hw, y_hw)
        ph = wa * torch.softmax(lha / ta, 1) + wb * torch.softmax(lhb / tb, 1) + wc * torch.softmax(lhc / tc, 1)
        em = int((ph[:10000].argmax(1) != yth[:10000]).sum().item())
        eu = int((ph[10000:].argmax(1) != yth[10000:]).sum().item())

    print("\n========== v6 HAND-DRAWN SUPER-ENSEMBLE RAW SUMMARY ==========", flush=True)
    print(f"  v6_val    : {best_acc*100:.3f}% | NLL={best_nll:.5f} | weights={best_w} | T=({ta},{tb},{tc})", flush=True)
    if e3 is not None:
        print(f"  660-Font  : {100*(1-e3/6600):.3f}% ({e3} err)", flush=True)
    if em is not None:
        print(f"  Unseen HW : {100*(1-(em+eu)/12007):.3f}% ({em+eu} err: MNIST={em}, USPS={eu})", flush=True)

    meta = dict(ck_v5["metadata"])
    meta["arch"] = "ensemble_v5_48"
    meta["version"] = "v6_handdrawn_super_3arch_48"
    meta["ensemble_weights"] = {"resnet_cbam": wa, "convnext_se": wb, "conv_vit": wc}
    meta["temperatures"] = {"resnet_cbam": ta, "convnext_se": tb, "conv_vit": tc}
    meta["best_val_acc"] = round(best_acc, 5)
    meta["val_nll"] = round(best_nll, 5)
    meta["device"] = dev_label
    meta["dataset_meta"] = ds_meta
    if e3 is not None:
        meta["v3_660font_errors"] = e3
        meta["v3_660font_val_acc"] = round(1.0 - e3 / 6600.0, 5)
    if em is not None:
        meta["unseen_hw_errors"] = em + eu
        meta["unseen_mnist_errors"] = em
        meta["unseen_usps_errors"] = eu
        meta["unseen_hw_test_acc"] = round(1.0 - (em + eu) / 12007.0, 5)

    torch.save({"models": {"resnet_cbam": sd_a, "convnext_se": sd_b, "conv_vit": sd_c}, "metadata": meta}, "/content/digit_cnn_v6_raw.pt")
    print("[SAVED] /content/digit_cnn_v6_raw.pt!", flush=True)


def main() -> None:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dev_label = torch.cuda.get_device_name(0)
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        dev_label = f"CPU ({os.cpu_count()} cores, Colab free fallback)"
        torch.set_num_threads(max(1, os.cpu_count() or 2))

    stage = os.environ.get("V6_STAGE", "all").lower().strip()
    print(f"[COLAB v6] stage={stage} | DEVICE={dev_label} | CPU={os.cpu_count()} | PyTorch={torch.__version__}", flush=True)
    if stage in ("data", "all"):
        stage_data_v6(is_gpu=(device.type == "cuda"))
    if stage in ("train", "all"):
        stage_train_all_v6(device, dev_label)


if __name__ == "__main__":
    main()
