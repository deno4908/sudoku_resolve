"""
Universal NxN Sudoku Board Detector & Perspective Transformer (3x3, 4x4, 6x6, 9x9, 12x12, 16x16, 25x25... up to 100x100):
- Multi-strategy segmentation (CLAHE + Adaptive Gaussian, HSV-V + Bilateral + Canny, Lab Chroma Edges, Dark-Mode, Otsu)
- Contour + Convex Hull (cv2.convexHull) + Douglas-Peucker (cv2.approxPolyDP) 4-corner extraction
- Size-Agnostic Grid Validation + Comb-Filter & Hough Automatic Grid Size Inference (3 <= N <= 100)
- Dynamic High-Resolution Perspective Transform + Inverse Matrix M_inv
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from core.preprocessing import (
    apply_clahe,
    auto_gamma,
    denoise_image,
    image_negative,
    is_dark_mode,
    to_grayscale,
)


def infer_box_dimensions(grid_size: int) -> tuple[int, int]:
    """Infer standard Sudoku subgrid dimensions (box_rows, box_cols) for any N x N grid.

    Examples: 3->(1,3), 4->(2,2), 6->(2,3), 9->(3,3), 12->(3,4), 16->(4,4), 25->(5,5), 100->(10,10).
    """
    n = max(2, int(grid_size))
    root = int(math.isqrt(n))
    for r in range(root, 0, -1):
        if n % r == 0:
            return r, n // r
    return 1, n


def recommended_warp_size(grid_size: int) -> int:
    """Choose optimal square warp resolution preserving crisp digit detail for any N x N board."""
    if grid_size <= 6:
        cell_px = 72
    elif grid_size <= 9:
        cell_px = 60
    elif grid_size <= 16:
        cell_px = 54
    elif grid_size <= 25:
        cell_px = 44
    elif grid_size <= 50:
        cell_px = 38
    else:
        cell_px = 38
    return int(grid_size * cell_px)


@dataclass
class BoardDetectionResult:
    found: bool
    grid_size: int = 9
    box_rows: int = 3
    box_cols: int = 3
    board_px: int = 540
    warped_bgr: Optional[np.ndarray] = None
    warped_gray: Optional[np.ndarray] = None
    quad_points: Optional[np.ndarray] = None
    quad_normalized: Optional[list[list[float]]] = None
    m_forward: Optional[np.ndarray] = None
    m_inv: Optional[np.ndarray] = None
    raw_contour: Optional[np.ndarray] = None
    convex_hull: Optional[np.ndarray] = None
    contour_area: float = 0.0
    contour_perimeter: float = 0.0
    hough_lines_count: int = 0
    grid_score: float = 0.0
    branch_used: str = ""
    dark_mode_detected: bool = False
    gamma_applied: float = 1.0
    gray_before: Optional[np.ndarray] = None
    gray_enhanced: Optional[np.ndarray] = None
    binary_debug: Optional[np.ndarray] = None


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def _quad_geometry_valid(quad: np.ndarray) -> tuple[bool, float]:
    tl, tr, br, bl = order_points(quad)
    top = float(np.linalg.norm(tr - tl))
    bottom = float(np.linalg.norm(br - bl))
    left = float(np.linalg.norm(bl - tl))
    right = float(np.linalg.norm(br - tr))

    min_side = min(top, bottom, left, right)
    max_side = max(top, bottom, left, right)
    if min_side < 55.0 or max_side <= 0.0:
        return False, 0.0

    avg_w = 0.5 * (top + bottom)
    avg_h = 0.5 * (left + right)
    aspect = avg_w / max(avg_h, 1e-5)
    if not (0.68 <= aspect <= 1.48):
        return False, 0.0
    if max(top, bottom) / max(min(top, bottom), 1e-5) > 1.75:
        return False, 0.0
    if max(left, right) / max(min(left, right), 1e-5) > 1.75:
        return False, 0.0

    pts = [tl, tr, br, bl]
    for i in range(4):
        v1 = pts[(i - 1) % 4] - pts[i]
        v2 = pts[(i + 1) % 4] - pts[i]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-5:
            return False, 0.0
        angle = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))
        if not (45.0 <= angle <= 135.0):
            return False, 0.0

    if not cv2.isContourConvex(np.array([tl, tr, br, bl], dtype=np.float32)):
        return False, 0.0

    return True, aspect


def extract_four_corners(contour: np.ndarray) -> tuple[Optional[np.ndarray], np.ndarray]:
    """Extract 4 corners via Convex Hull + Douglas-Peucker (cv2.approxPolyDP)."""
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 0:
        return None, hull

    for source in (hull, contour):
        peri = float(cv2.arcLength(source, True))
        if peri <= 0:
            continue
        for eps in (0.015, 0.02, 0.03, 0.04, 0.055):
            approx = cv2.approxPolyDP(source, eps * peri, True)
            if len(approx) == 4:
                quad = order_points(approx.reshape(4, 2))
                ok, _ = _quad_geometry_valid(quad)
                if ok and float(cv2.contourArea(quad)) >= 0.80 * hull_area:
                    return quad, hull

    pts = hull.reshape(-1, 2).astype(np.float32)
    if len(pts) >= 4:
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).flatten()
        extreme = np.array(
            [pts[np.argmin(s)], pts[np.argmin(diff)], pts[np.argmax(s)], pts[np.argmax(diff)]],
            dtype=np.float32,
        )
        quad = order_points(extreme)
        ok, _ = _quad_geometry_valid(quad)
        if ok:
            qa = float(cv2.contourArea(quad))
            if 0.85 * hull_area <= qa <= 1.15 * hull_area:
                return quad, hull

    return None, hull


def _compute_line_profiles(warped_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Compute digit-immune, color-aware (CIE-Lab) 1D vertical & horizontal grid-line energy profiles."""
    h, w = warped_bgr.shape[:2]
    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB) if warped_bgr.ndim == 3 else cv2.cvtColor(cv2.cvtColor(warped_bgr, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2LAB)

    # Max gradient across L, a, b channels captures BOTH grayscale and colored grid lines!
    gx_max = np.zeros((h, w), dtype=np.float32)
    gy_max = np.zeros((h, w), dtype=np.float32)
    for ch in range(3):
        plane = cv2.GaussianBlur(lab[:, :, ch], (3, 3), 0)
        weight = 1.0 if ch == 0 else 1.25
        gx = np.abs(cv2.Sobel(plane, cv2.CV_32F, 1, 0, ksize=3)) * weight
        gy = np.abs(cv2.Sobel(plane, cv2.CV_32F, 0, 1, ksize=3)) * weight
        gx_max = np.maximum(gx_max, gx)
        gy_max = np.maximum(gy_max, gy)

    # Edge continuity check: on a true Sudoku grid, internal grid lines reach the outer border strips;
    # on a blank paper sheet framing a board, the outer 4% strips have almost zero perpendicular line energy!
    b0 = max(2, int(round(h * 0.015)))
    b1 = max(b0 + 3, int(round(h * 0.06)))
    c_mid_v = float(np.percentile(gx_max[int(h * 0.2) : int(h * 0.8), int(w * 0.15) : int(w * 0.85)].mean(axis=0), 95)) + 1e-5
    top_v = float(np.percentile(gx_max[b0:b1, int(w * 0.15) : int(w * 0.85)].mean(axis=0), 95))
    bot_v = float(np.percentile(gx_max[h - b1 : h - b0, int(w * 0.15) : int(w * 0.85)].mean(axis=0), 95))

    c_mid_h = float(np.percentile(gy_max[int(h * 0.15) : int(h * 0.85), int(w * 0.2) : int(w * 0.8)].mean(axis=1), 95)) + 1e-5
    left_h = float(np.percentile(gy_max[int(h * 0.15) : int(h * 0.85), b0:b1].mean(axis=1), 95))
    right_h = float(np.percentile(gy_max[int(h * 0.15) : int(h * 0.85), w - b1 : w - b0].mean(axis=1), 95))
    edge_continuity = float(np.clip(min(top_v / c_mid_v, bot_v / c_mid_v, left_h / c_mid_h, right_h / c_mid_h), 0.0, 1.0))

    pad = max(2, int(round(min(h, w) * 0.02)))

    # Digit-immune Morphological Long-Line Isolation (Chapter 5):
    # On 81/81 stylus-filled or heavy-pencil boards, raw Sobel gradients of dark digits can be 10x stronger
    # than faint light-gray inner grid lines! Adaptive thresholding + long directional MORPH_OPEN erases
    # 100% of curved/short digit strokes while preserving EVERY continuous grid line (3x3 .. 100x100)!
    L_blur = cv2.GaussianBlur(lab[:, :, 0], (3, 3), 0)
    dark_board = is_dark_mode(L_blur)
    if dark_board:
        th_grid = cv2.adaptiveThreshold(L_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -3)
    else:
        th_grid = cv2.adaptiveThreshold(L_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3)

    len_v = max(24, int(round(h * 0.14)))
    len_h = max(24, int(round(w * 0.14)))
    # 3px perpendicular dilation tolerates mild waviness/tilt on hand-drawn grids without merging dense lines
    v_src = cv2.dilate(th_grid, np.ones((1, 3), np.uint8), iterations=1)
    h_src = cv2.dilate(th_grid, np.ones((3, 1), np.uint8), iterations=1)
    v_long = cv2.morphologyEx(v_src, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, len_v)))
    h_long = cv2.morphologyEx(h_src, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (len_h, 1)))
    morph_v = v_long[pad : h - pad, :].astype(np.float32).mean(axis=0) / 255.0
    morph_h = h_long[:, pad : w - pad].astype(np.float32).mean(axis=1) / 255.0

    # Also compute CIE-Lab strip-consistency gradient profiles (for pure color-step grids with no dark lines)
    n_bands = 6
    inner_v = gx_max[pad : h - pad, :]
    inner_h = gy_max[:, pad : w - pad]
    k_wavy = 3

    v_splits = np.array_split(inner_v, n_bands, axis=0)
    band_v = np.stack([
        cv2.dilate(seg.mean(axis=0).astype(np.float32).reshape(1, -1), np.ones((1, k_wavy), np.uint8)).ravel()
        for seg in v_splits if seg.size > 0
    ], axis=0)
    strip_v = np.percentile(band_v, 40, axis=0)

    h_splits = np.array_split(inner_h, n_bands, axis=1)
    band_h = np.stack([
        cv2.dilate(seg.mean(axis=1).astype(np.float32).reshape(1, -1), np.ones((1, k_wavy), np.uint8)).ravel()
        for seg in h_splits if seg.size > 0
    ], axis=0)
    strip_h = np.percentile(band_h, 40, axis=0)

    def _clean_grad(p: np.ndarray) -> np.ndarray:
        base = float(np.percentile(p, 30))
        cleaned = np.maximum(0.0, p - base)
        comp = np.sqrt(cleaned)
        scale = float(np.percentile(comp[pad : len(comp) - pad], 99.0))
        if scale < 1e-3:
            return np.zeros_like(comp)
        return np.clip(comp / scale, 0.0, 1.5)

    def _clean_morph(m: np.ndarray) -> tuple[np.ndarray, float]:
        # Mild sqrt compression boosts faint broken inner lines while keeping empty cell midpoints at 0.0!
        base = float(np.percentile(m, 35))
        cleaned = np.maximum(0.0, m - base)
        peak_raw = float(np.percentile(cleaned[pad : len(cleaned) - pad], 99.0))
        if peak_raw < 0.06:
            return np.zeros_like(cleaned), 0.0
        comp = np.sqrt(cleaned)
        scale = float(np.percentile(comp[pad : len(comp) - pad], 99.0))
        return np.clip(comp / max(scale, 1e-4), 0.0, 1.5), peak_raw

    mv, mv_str = _clean_morph(morph_v)
    mh, mh_str = _clean_morph(morph_h)
    gv = _clean_grad(strip_v)
    gh = _clean_grad(strip_h)

    # Prefer digit-immune morphological line profile when it detects the full grid (>=4 peaks per axis);
    # on ultra-blurry phone-camera photos where thin inner lines fade below binary threshold leaving only
    # 2 thick 3x3 dividers in morph, blend equally with CIE-Lab gradient so thin inner lines still shine!
    mv_peaks = len(_detect_profile_peaks(mv, min_height=0.16))
    mh_peaks = len(_detect_profile_peaks(mh, min_height=0.16))
    gv_peaks = len(_detect_profile_peaks(gv, min_height=0.16))
    gh_peaks = len(_detect_profile_peaks(gh, min_height=0.16))

    if mv_str >= 0.12 and (mv_peaks >= 4 or mv_peaks >= gv_peaks):
        pv = 0.85 * mv + 0.15 * gv
    elif mv_str >= 0.08:
        pv = 0.45 * mv + 0.55 * gv
    else:
        pv = gv

    if mh_str >= 0.12 and (mh_peaks >= 4 or mh_peaks >= gh_peaks):
        ph = 0.85 * mh + 0.15 * gh
    elif mh_str >= 0.08:
        ph = 0.45 * mh + 0.55 * gh
    else:
        ph = gh

    small_gray = cv2.resize(lab[:, :, 0], (300, 300), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(cv2.GaussianBlur(small_gray, (3, 3), 0), 35, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=40, minLineLength=85, maxLineGap=14)
    hough_cnt = 0 if lines is None else int(len(lines))

    return pv, ph, hough_cnt, edge_continuity


def _estimate_digit_scale_hint(warped_bgr: np.ndarray) -> tuple[Optional[float], int, int]:
    """Estimate (median_digit_height_fraction, num_digits_found, max_digits_in_one_third_box).

    Separates true 3x3 boards (huge digits ~20% of board height, <=1 per 1/3 box) from blurry/hand-drawn
    9x9 boards (small digits ~6-8% of board height, multiple digits inside each 3x3 box).
    """
    S = 270
    gray = to_grayscale(cv2.resize(warped_bgr, (S, S), interpolation=cv2.INTER_AREA), mode="luminosity")
    if is_dark_mode(gray):
        gray = image_negative(gray)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 6)

    # Strip long grid lines (>=20% of board span so giant 3x3 digits are NEVER sliced in half!)
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (54, 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 54))
    h_lines = cv2.morphologyEx(th, cv2.MORPH_OPEN, kh)
    v_lines = cv2.morphologyEx(th, cv2.MORPH_OPEN, kv)
    grid_mask = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), np.ones((3, 3), np.uint8), iterations=1)
    digits_only = cv2.bitwise_and(th, cv2.bitwise_not(grid_mask))

    # Zero outer border margin
    b = 5
    digits_only[:b, :] = 0
    digits_only[-b:, :] = 0
    digits_only[:, :b] = 0
    digits_only[:, -b:] = 0

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(digits_only, connectivity=8)
    heights: list[float] = []
    box3_counts = np.zeros((3, 3), dtype=np.int32)

    for lbl in range(1, num_labels):
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 12 or ch < 7 or ch > 92 or cw > 85:
            continue
        aspect = cw / float(max(ch, 1))
        if not (0.10 <= aspect <= 1.55):
            continue
        fill = area / float(max(cw * ch, 1))
        if fill < 0.12 or fill > 0.92:
            continue
        heights.append(ch / float(S))
        cx, cy = centroids[lbl]
        bx = min(2, max(0, int(cx // (S / 3.0))))
        by = min(2, max(0, int(cy // (S / 3.0))))
        box3_counts[by, bx] += 1

    if len(heights) < 4:
        return None, len(heights), int(box3_counts.max())
    return float(np.median(heights)), len(heights), int(box3_counts.max())


def _detect_profile_peaks(profile: np.ndarray, min_height: float = 0.17) -> list[int]:
    """Find local peak indices inside the interior of a 1D grid-line profile."""
    n = len(profile)
    margin = max(3, int(round(n * 0.025)))
    min_dist = max(4, n // 115)
    peaks: list[int] = []
    for i in range(margin, n - margin):
        v = profile[i]
        if v < min_height:
            continue
        if v >= profile[i - 1] and v >= profile[i + 1]:
            if peaks and (i - peaks[-1]) < min_dist:
                if v > profile[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    return peaks


_PREFERRED_SIZES = {3, 4, 6, 8, 9, 10, 12, 15, 16, 20, 25, 36, 49, 64, 81, 100}


def infer_grid_size_and_score(
    warped_bgr: np.ndarray,
    forced_grid_size: Optional[int] = None,
) -> tuple[int, float, int]:
    """Infer grid dimension N (3..100) and grid quality score (0..1) via Comb-Filter + Peak Recall + Edge Continuity."""
    pv, ph, hough_cnt, edge_cont = _compute_line_profiles(warped_bgr)
    S = len(pv)
    peaks_v = _detect_profile_peaks(pv, min_height=0.16)
    peaks_h = _detect_profile_peaks(ph, min_height=0.16)

    # Penalize loose paper margins where grid lines don't extend to the 4 outer edges
    edge_factor = 1.0 if edge_cont >= 0.32 else (0.38 + 1.90 * edge_cont)
    digit_h_frac, digit_cnt, max_in_box3 = (
        (None, 0, 0) if forced_grid_size is not None else _estimate_digit_scale_hint(warped_bgr)
    )

    def _eval_candidate(n: int) -> float:
        step = (S - 1) / float(n)
        if step < 6.0:
            return 0.0
        tol = max(2, min(int(round(step * 0.21)), 18))

        def _axis_metrics(prof: np.ndarray, det_peaks: list[int]) -> tuple[float, float, float]:
            hits = 0
            on_vals: list[float] = []
            mid_vals: list[float] = []
            expected_pos: list[float] = []

            for k in range(1, n):
                pos = k * step
                expected_pos.append(pos)
                lo, hi = max(0, int(round(pos)) - tol), min(S, int(round(pos)) + tol + 1)
                on_v = float(np.max(prof[lo:hi]))
                on_vals.append(on_v)

                mid = (k - 0.5) * step
                mlo, mhi = max(0, int(round(mid)) - tol), min(S, int(round(mid)) + tol + 1)
                mid_v = float(np.median(prof[mlo:mhi]))
                mid_vals.append(mid_v)

                if on_v > max(0.11, mid_v * 1.28 + 0.03):
                    hits += 1

            # Also include last cell midpoint
            mid_last = (n - 0.5) * step
            mlo, mhi = max(0, int(round(mid_last)) - tol), min(S, int(round(mid_last)) + tol + 1)
            mid_vals.append(float(np.median(prof[mlo:mhi])))

            hit_ratio = hits / float(n - 1)
            contrast = float(np.clip(np.mean(on_vals) - np.mean(mid_vals), 0.0, 1.0))

            # Peak recall: how many detected interior line peaks are accounted for by this N?
            if det_peaks:
                explained = sum(1 for pk in det_peaks if any(abs(pk - ep) <= tol * 1.35 for ep in expected_pos))
                recall = explained / float(len(det_peaks))
            else:
                recall = 0.0
            return hit_ratio, recall, contrast

        hv, rv, cv_ = _axis_metrics(pv, peaks_v)
        hh, rh, ch = _axis_metrics(ph, peaks_h)
        min_hit = min(hv, hh)

        # Phone-camera / motion-blur 9x9 rescue:
        # When photographing a printed/screen 9x9 Sudoku, thick 3x3 box dividers (at 1/3, 2/3) stay crisp
        # while thin inner lines can blur out. If all 4 box dividers exist AND interior digits prove 9x9 scale
        # (many small digits with height ~4..9.5% of board and >=2 digits inside a 3x3 box), don't collapse to 3x3!
        is_blurry_9x9 = False
        if (
            n == 9
            and forced_grid_size is None
            and digit_h_frac is not None
            and digit_cnt >= 10
            and max_in_box3 >= 2
            and 0.038 <= digit_h_frac <= 0.098
        ):
            step3 = (S - 1) / 3.0
            tol3 = max(3, int(round(step3 * 0.08)))
            box_hits = 0
            for prof in (pv, ph):
                for bk in (1, 2):
                    bp = int(round(bk * step3))
                    if float(np.max(prof[max(0, bp - tol3) : min(S, bp + tol3 + 1)])) > 0.25:
                        box_hits += 1
            # Also require non-trivial sub-line energy at the 6 inner lines {1,2,4,5,7,8}/9
            # (strictly 0 on a true 3x3 board, clearly >0.08 on a blurry phone-camera 9x9!)
            sub_peaks = []
            for prof in (pv, ph):
                for sk in (1, 2, 4, 5, 7, 8):
                    sp = int(round(sk * step))
                    sub_peaks.append(float(np.max(prof[max(0, sp - tol) : min(S, sp + tol + 1)])))
            if box_hits == 4 and min_hit >= 0.25 and float(np.mean(sub_peaks)) >= 0.08:
                is_blurry_9x9 = True

        if min_hit < 0.55 and not is_blurry_9x9:
            return 0.25 * min_hit

        eff_hv = max(hv, 0.78) if is_blurry_9x9 else hv
        eff_hh = max(hh, 0.78) if is_blurry_9x9 else hh
        mean_hit = 0.5 * (eff_hv + eff_hh)
        mean_rec = 0.5 * (rv + rh)
        mean_con = 0.5 * (cv_ + ch)
        bonus = 0.08 if n in _PREFERRED_SIZES else 0.0
        if n == 9:
            bonus += 0.03  # gentle prior for standard 9x9 when tied with exotic sizes
        est_peaks = 0.5 * (len(peaks_v) + len(peaks_h))
        peak_compat = max(0.0, 1.0 - abs(est_peaks - (n - 1)) / max(float(n), 3.0))

        raw_score = min(1.0, 0.36 * mean_hit + 0.28 * mean_rec + 0.16 * mean_con + 0.12 * peak_compat + bonus)
        if is_blurry_9x9:
            raw_score = max(raw_score, 0.76)
        elif min_hit < 0.65:
            raw_score *= 0.65 + 3.5 * (min_hit - 0.55)

        # Digit-scale compatibility guard (for n <= 12 only; dense 16x16..100x100 rely on crisp line periodicity)
        scale_factor = 1.0
        if forced_grid_size is None and n <= 12 and digit_h_frac is not None and digit_cnt >= 5:
            rel_h = digit_h_frac * float(n)  # expected ~0.35..0.90 of cell height for real digits
            if n == 3 and (max_in_box3 >= 2 or rel_h < 0.33):
                scale_factor = 0.32
            elif rel_h < 0.26:
                scale_factor = 0.42
            elif rel_h > 1.15:
                scale_factor = 0.45
            elif 0.36 <= rel_h <= 0.92:
                scale_factor = 1.05

        return float(min(1.0, raw_score * edge_factor * scale_factor))

    if forced_grid_size is not None and 2 <= forced_grid_size <= 100:
        return int(forced_grid_size), _eval_candidate(int(forced_grid_size)), hough_cnt

    max_n = min(100, max(9, int(S // 7)))
    candidates = [n for n in range(3, max_n + 1) if n in _PREFERRED_SIZES or n <= 20]
    best_n = 9
    best_score = -1.0
    for n in candidates:
        sc = _eval_candidate(n)
        if sc > best_score:
            best_score = sc
            best_n = n

    return best_n, float(max(0.0, best_score)), hough_cnt


def _build_candidate_masks(
    work_bgr: np.ndarray,
) -> tuple[list[tuple[str, np.ndarray]], np.ndarray, np.ndarray, bool, float]:
    """Generate multi-strategy binary/edge maps covering light, dark, colored, shadowed, and dense grids."""
    gray_raw = to_grayscale(work_bgr, mode="luminosity")
    dark_flag = is_dark_mode(gray_raw)

    gray_norm = image_negative(gray_raw) if dark_flag else gray_raw.copy()
    gray_gamma, gamma_val = auto_gamma(gray_norm)
    gray_clahe = apply_clahe(gray_gamma, clip_limit=2.2, tile_grid_size=(8, 8))

    masks: list[tuple[str, np.ndarray]] = []
    kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # Branch 1: Adaptive Gaussian Threshold
    blur5 = denoise_image(gray_clahe, method="gaussian", ksize=5)
    th_adapt = cv2.adaptiveThreshold(blur5, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    masks.append(("adaptive_gaussian", cv2.morphologyEx(th_adapt, cv2.MORPH_CLOSE, kernel3)))

    # Branch 2: Large-block Adaptive Threshold (uneven shadow / dense large boards)
    blur7 = denoise_image(gray_clahe, method="gaussian", ksize=7)
    th_adapt_lg = cv2.adaptiveThreshold(blur7, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 4)
    masks.append(("adaptive_large", cv2.dilate(th_adapt_lg, kernel3, iterations=1)))

    # Branch 3: CIE-Lab Multi-Channel Canny Edges (detects colored borders & dark-mode screenshots!)
    lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
    edges_lab = np.zeros(gray_raw.shape, dtype=np.uint8)
    for ch in range(3):
        plane = cv2.GaussianBlur(lab[:, :, ch], (3, 3), 0)
        edges_lab = cv2.bitwise_or(edges_lab, cv2.Canny(plane, 35, 120))
    masks.append(("canny_lab_color", cv2.dilate(edges_lab, kernel3, iterations=1)))

    # Branch 4: Inverted Adaptive for bright lines on dark background
    blur_raw = denoise_image(gray_raw, method="gaussian", ksize=5)
    th_pos = cv2.adaptiveThreshold(blur_raw, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -3)
    masks.append(("adaptive_dark_lines", cv2.morphologyEx(th_pos, cv2.MORPH_CLOSE, kernel3)))

    # Branch 5: Otsu's Thresholding (Chapter 4)
    _, th_otsu = cv2.threshold(blur5, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    masks.append(("otsu_threshold", cv2.morphologyEx(th_otsu, cv2.MORPH_CLOSE, kernel3)))

    return masks, gray_raw, gray_clahe, dark_flag, gamma_val


def _extract_grid_intersection_quad(binary_mask: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Extract an overshoot-proof 4-corner quad directly from H∩V grid-line intersections.

    Immune to hand-drawn pencil lines sticking past the outer corners and to outer white-paper borders!
    """
    h, w = binary_mask.shape[:2]
    kh_len = max(15, int(round(w * 0.065)))
    kv_len = max(15, int(round(h * 0.065)))
    closed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # Thicken by 3px perpendicular to line direction so 1px-thin lines tilted up to ~6 deg survive MORPH_OPEN
    for_h = cv2.dilate(closed, np.ones((3, 1), np.uint8), iterations=1)
    for_v = cv2.dilate(closed, np.ones((1, 3), np.uint8), iterations=1)
    h_lines = cv2.morphologyEx(for_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh_len, 1)))
    v_lines = cv2.morphologyEx(for_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv_len)))

    # Dilate slightly so slightly slanted/hand-drawn H and V segments reliably intersect
    k5 = np.ones((5, 5), np.uint8)
    inter = cv2.bitwise_and(cv2.dilate(h_lines, k5, iterations=1), cv2.dilate(v_lines, k5, iterations=1))

    num_l, _, stats, centroids = cv2.connectedComponentsWithStats(inter, connectivity=8)
    if num_l < 16:
        return None

    # Keep clean localized intersection blobs (exclude huge solid border rectangles)
    pts: list[tuple[float, float]] = []
    max_blob = max(160, int(0.005 * h * w))
    for lbl in range(1, num_l):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if 4 <= area <= max_blob:
            pts.append((float(centroids[lbl][0]), float(centroids[lbl][1])))
    if len(pts) < 16:
        return None

    # Lattice support filter: every genuine grid intersection shares a column and a row with >=3 others
    # (instantly strips stray crossings where an extended pencil line hits the paper edge or bottom scribbles!)
    pts_arr = np.array(pts, dtype=np.float32)
    tol_x = max(10.0, w * 0.032)
    tol_y = max(10.0, h * 0.032)
    dx = np.abs(pts_arr[:, 0:1] - pts_arr[:, 0:1].T)
    dy = np.abs(pts_arr[:, 1:2] - pts_arr[:, 1:2].T)
    col_sup = (dx <= tol_x).sum(axis=1)
    row_sup = (dy <= tol_y).sum(axis=1)
    strict = pts_arr[(col_sup >= 4) & (row_sup >= 4)]
    pts_arr = strict if len(strict) >= 16 else pts_arr[(col_sup >= 3) & (row_sup >= 3)]
    if len(pts_arr) < 16:
        return None

    # Cluster intersections so stray desk/paper crossings far from the main grid are excluded
    cluster_mask = np.zeros((h, w), dtype=np.uint8)
    for px, py in pts_arr:
        cv2.circle(cluster_mask, (int(round(px)), int(round(py))), 2, 255, -1)
    span = max(25, int(round(min(h, w) * 0.14)))
    if span % 2 == 0:
        span += 1
    grouped = cv2.dilate(cluster_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (span, span)), iterations=1)
    g_cnts, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not g_cnts:
        return None

    best_pts = None
    for gc in sorted(g_cnts, key=cv2.contourArea, reverse=True)[:3]:
        inside = [p for p in pts_arr if cv2.pointPolygonTest(gc, (float(p[0]), float(p[1])), False) >= 0]
        if len(inside) >= 16:
            best_pts = np.array(inside, dtype=np.float32)
            break
    if best_pts is None:
        return None

    hull = cv2.convexHull(best_pts.reshape(-1, 1, 2).astype(np.int32))
    quad, hull = extract_four_corners(hull)
    if quad is None:
        return None
    return quad, hull


def _tighten_overshoot_quad(work_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Snap any slightly overshooting corner (protruding hand-drawn pencil tick / blank margin)
    OR thick decorative outer frame (bamboo, wood, colored bezel) inward to the actual inner grid border."""
    S = 360
    dst = np.array([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], dtype=np.float32)
    m_fwd = cv2.getPerspectiveTransform(quad, dst)
    m_inv = cv2.getPerspectiveTransform(dst, quad)
    warped = cv2.warpPerspective(work_bgr, m_fwd, (S, S), flags=cv2.INTER_LINEAR)

    # 1. Thick Decorative Solid Frame Wall Trimmer (bamboo, wood, tablet bezel, colored frame):
    # Measure per-scanline MEDIAN CIE-Lab color distance from interior cell background (immune to digits!).
    max_wall = int(round(S * 0.095))  # up to ~9.5% per side (never trims an actual cell!)
    pad_a = int(round(S * 0.12))
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
    core_patch = lab[int(S * 0.14) : int(S * 0.86), int(S * 0.14) : int(S * 0.86)]
    bg_lab = np.median(core_patch.reshape(-1, 3), axis=0)
    de_map = np.linalg.norm(lab - bg_lab, axis=2)

    def _find_thick_wall(strip_de: np.ndarray, axis_med: int, from_end: bool) -> int:
        med_prof = np.median(strip_de, axis=axis_med)
        if from_end:
            med_prof = med_prof[::-1]
        if len(med_prof) < max_wall + 14:
            return 0
        # Must start with a genuine high-contrast thick solid wall (>=6px deep; thin borders/shadows stay 0!)
        if float(np.mean(med_prof[1:6])) < 30.0:
            return 0
        wall_end = 0
        for i in range(max_wall):
            if float(med_prof[i]) >= 18.0:
                wall_end = i + 1
            elif i >= 6:
                break
        if wall_end < 6:
            return 0
        # Confirm open interior cell background immediately inside the wall
        inside_med = float(np.median(med_prof[wall_end + 2 : min(len(med_prof), wall_end + 14)]))
        return wall_end if inside_med < 16.0 else 0

    mid = S // 2
    w_tl_y = _find_thick_wall(de_map[: max_wall + 16, pad_a:mid], axis_med=1, from_end=False)
    w_tr_y = _find_thick_wall(de_map[: max_wall + 16, mid : S - pad_a], axis_med=1, from_end=False)
    w_bl_y = _find_thick_wall(de_map[S - (max_wall + 16) :, pad_a:mid], axis_med=1, from_end=True)
    w_br_y = _find_thick_wall(de_map[S - (max_wall + 16) :, mid : S - pad_a], axis_med=1, from_end=True)

    w_tl_x = _find_thick_wall(de_map[pad_a:mid, : max_wall + 16], axis_med=0, from_end=False)
    w_bl_x = _find_thick_wall(de_map[mid : S - pad_a, : max_wall + 16], axis_med=0, from_end=False)
    w_tr_x = _find_thick_wall(de_map[pad_a:mid, S - (max_wall + 16) :], axis_med=0, from_end=True)
    w_br_x = _find_thick_wall(de_map[mid : S - pad_a, S - (max_wall + 16) :], axis_med=0, from_end=True)

    # A decorative outer frame (bamboo/wood/bezel) wraps at least 3 sides of the board; never trim 1-side paper shadows!
    sides_with_wall = sum(
        1 for a, b in ((w_tl_y, w_tr_y), (w_bl_y, w_br_y), (w_tl_x, w_bl_x), (w_tr_x, w_br_x)) if max(a, b) >= 6
    )
    if sides_with_wall < 3:
        w_tl_y = w_tr_y = w_bl_y = w_br_y = w_tl_x = w_bl_x = w_tr_x = w_br_x = 0

    # 2. Blank-margin overshoot trimmer (hand-drawn protruding lines / paper margin)
    gray = to_grayscale(warped, mode="luminosity")
    if is_dark_mode(gray):
        th = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -3)
    else:
        th = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3)

    h_long = cv2.morphologyEx(cv2.dilate(th, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (S // 6, 1)))
    v_long = cv2.morphologyEx(cv2.dilate(th, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, S // 6)))

    max_shift = int(round(S * 0.085))  # up to ~8.5% inward trim per corner (never trims a full cell!)
    pad_b = int(round(S * 0.08))

    def _find_edge_in(strip_2d: np.ndarray, axis_sum: int, from_end: bool) -> int:
        prof = strip_2d.mean(axis=axis_sum) / 255.0
        if from_end:
            prof = prof[::-1]
        best_i = 0
        for i in range(0, min(max_shift, len(prof))):
            if prof[i] >= 0.30:
                best_i = i
                break
        if best_i <= 2:
            return 0
        outside_cov = float(prof[: max(1, best_i - 2)].mean())
        return best_i if outside_cov < 0.14 else 0

    y_tl = w_tl_y if w_tl_y > 0 else _find_edge_in(h_long[:max_shift, pad_b:mid], axis_sum=1, from_end=False)
    y_tr = w_tr_y if w_tr_y > 0 else _find_edge_in(h_long[:max_shift, mid : S - pad_b], axis_sum=1, from_end=False)
    y_bl = w_bl_y if w_bl_y > 0 else _find_edge_in(h_long[S - max_shift :, pad_b:mid], axis_sum=1, from_end=True)
    y_br = w_br_y if w_br_y > 0 else _find_edge_in(h_long[S - max_shift :, mid : S - pad_b], axis_sum=1, from_end=True)

    x_tl = w_tl_x if w_tl_x > 0 else _find_edge_in(v_long[pad_b:mid, :max_shift], axis_sum=0, from_end=False)
    x_bl = w_bl_x if w_bl_x > 0 else _find_edge_in(v_long[mid : S - pad_b, :max_shift], axis_sum=0, from_end=False)
    x_tr = w_tr_x if w_tr_x > 0 else _find_edge_in(v_long[pad_b:mid, S - max_shift :], axis_sum=0, from_end=True)
    x_br = w_br_x if w_br_x > 0 else _find_edge_in(v_long[mid : S - pad_b, S - max_shift :], axis_sum=0, from_end=True)

    if max(y_tl, y_tr, y_bl, y_br, x_tl, x_tr, x_bl, x_br) <= 2:
        return quad

    new_dst = np.array(
        [
            [float(x_tl), float(y_tl)],
            [float(S - 1 - x_tr), float(y_tr)],
            [float(S - 1 - x_br), float(S - 1 - y_br)],
            [float(x_bl), float(S - 1 - y_bl)],
        ],
        dtype=np.float32,
    ).reshape(1, 4, 2)
    refined = cv2.perspectiveTransform(new_dst, m_inv).reshape(4, 2)
    refined = order_points(refined)
    ok, _ = _quad_geometry_valid(refined)
    if not ok:
        return quad
    h_img, w_img = work_bgr.shape[:2]
    refined[:, 0] = np.clip(refined[:, 0], 0, w_img - 1)
    refined[:, 1] = np.clip(refined[:, 1], 0, h_img - 1)
    return refined


def detect_and_warp_board(
    bgr_img: np.ndarray,
    board_size: Optional[int] = None,
    forced_grid_size: Optional[int] = None,
) -> BoardDetectionResult:
    """Detect any NxN Sudoku quadrilateral, infer N automatically (or use forced_grid_size), and warp."""
    if bgr_img is None or bgr_img.size == 0:
        return BoardDetectionResult(found=False)

    orig_h, orig_w = bgr_img.shape[:2]
    max_dim = max(orig_h, orig_w)
    scale = 1.0
    if max_dim > 1400:
        scale = 1400.0 / max_dim
        work_bgr = cv2.resize(
            bgr_img,
            (int(round(orig_w * scale)), int(round(orig_h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work_bgr = bgr_img.copy()

    work_h, work_w = work_bgr.shape[:2]
    work_area = float(work_h * work_w)

    masks, gray_raw, gray_clahe, dark_flag, gamma_val = _build_candidate_masks(work_bgr)

    best_candidate = None
    best_total_score = -1.0

    # Use 420px quick evaluation warp for contour screening
    eval_px = 420
    dst_eval = np.array([[0, 0], [eval_px - 1, 0], [eval_px - 1, eval_px - 1], [0, eval_px - 1]], dtype=np.float32)

    for branch_name, mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            area_ratio = area / work_area
            if not (0.032 <= area_ratio <= 0.985):
                continue

            quad, hull = extract_four_corners(cnt)
            if quad is None:
                continue

            m_eval = cv2.getPerspectiveTransform(quad, dst_eval)
            warped_eval = cv2.warpPerspective(work_bgr, m_eval, (eval_px, eval_px))
            # During quick 420px screening, let large grids (e.g. 100x100) match on major block lines first
            screen_n = forced_grid_size if (forced_grid_size is not None and forced_grid_size <= 40) else None
            cand_n, g_score, hough_cnt = infer_grid_size_and_score(warped_eval, forced_grid_size=screen_n)

            # Only apply overshoot-corner tightening on genuine grid candidates (0.48 <= g_score < 0.95)
            # so loose outer paper frames (g_score ~0.35) never get partially trimmed and beat exact grid contours!
            if 0.48 <= g_score < 0.95:
                q_tight = _tighten_overshoot_quad(work_bgr, quad)
                if not np.allclose(q_tight, quad, atol=1.5):
                    ar_t = float(cv2.contourArea(q_tight)) / work_area
                    if 0.032 <= ar_t <= 0.985:
                        m_t = cv2.getPerspectiveTransform(q_tight, dst_eval)
                        w_t = cv2.warpPerspective(work_bgr, m_t, (eval_px, eval_px))
                        tn, ts, thc = infer_grid_size_and_score(w_t, forced_grid_size=screen_n)
                        if ts > g_score + 0.02:
                            quad, area, area_ratio = q_tight, float(cv2.contourArea(q_tight)), ar_t
                            cand_n, g_score, hough_cnt = tn, ts, thc

            if g_score < 0.30:
                continue

            # Prefer high grid alignment quality strongly over raw outer paper area
            size_factor = min(area_ratio / 0.30, 1.0)
            total_score = (g_score ** 1.5) * (0.68 + 0.32 * size_factor)

            if total_score > best_total_score:
                best_total_score = total_score
                best_candidate = {
                    "quad": quad,
                    "contour": cnt,
                    "hull": hull,
                    "area": area,
                    "perimeter": float(cv2.arcLength(cnt, True)),
                    "grid_size": cand_n,
                    "grid_score": g_score,
                    "hough_lines": hough_cnt,
                    "branch": branch_name,
                    "binary": mask,
                }

        if best_candidate is not None and best_candidate["grid_score"] >= 0.92 and best_total_score >= 0.85:
            break

    # Extra overshoot-proof branch: H∩V Grid Intersections (fixes hand-drawn paper with protruding lines & paper frames!)
    if best_candidate is None or best_candidate["grid_score"] < 0.88:
        for bname, mask in masks[:2]:
            inter_res = _extract_grid_intersection_quad(mask)
            if inter_res is None:
                continue
            quad, hull = inter_res
            quad = _tighten_overshoot_quad(work_bgr, quad)
            area = float(cv2.contourArea(quad))
            area_ratio = area / work_area
            if not (0.032 <= area_ratio <= 0.985):
                continue
            m_eval = cv2.getPerspectiveTransform(quad, dst_eval)
            warped_eval = cv2.warpPerspective(work_bgr, m_eval, (eval_px, eval_px))
            screen_n = forced_grid_size if (forced_grid_size is not None and forced_grid_size <= 40) else None
            cand_n, g_score, hough_cnt = infer_grid_size_and_score(warped_eval, forced_grid_size=screen_n)
            if g_score < 0.30:
                continue
            size_factor = min(area_ratio / 0.30, 1.0)
            total_score = (g_score ** 1.5) * (0.68 + 0.32 * size_factor)
            if total_score > best_total_score:
                best_total_score = total_score
                best_candidate = {
                    "quad": quad,
                    "contour": hull,
                    "hull": hull,
                    "area": area,
                    "perimeter": float(cv2.arcLength(hull, True)),
                    "grid_size": cand_n,
                    "grid_score": g_score,
                    "hough_lines": hough_cnt,
                    "branch": f"grid_intersections_{bname}",
                    "binary": mask,
                }

    if best_candidate is None:
        return BoardDetectionResult(
            found=False,
            dark_mode_detected=dark_flag,
            gamma_applied=gamma_val,
            gray_before=gray_raw,
            gray_enhanced=gray_clahe,
            binary_debug=masks[0][1] if masks else None,
        )

    # Map coordinates back to original full-resolution image
    inv_scale = 1.0 / scale
    quad_orig = (best_candidate["quad"] * inv_scale).astype(np.float32)
    quad_orig[:, 0] = np.clip(quad_orig[:, 0], 0, orig_w - 1)
    quad_orig[:, 1] = np.clip(quad_orig[:, 1], 0, orig_h - 1)

    # Full-resolution corner lock: Shi-Tomasi (goodFeaturesToTrack) + Sub-Pixel refinement
    # Eliminates downscale/dilation corner drift on high-res camera photos & giant 100x100 grids!
    if scale < 0.99:
        full_gray = to_grayscale(bgr_img, mode="luminosity")
        rad = max(10, min(28, int(round(inv_scale * 8))))
        locked = quad_orig.copy()
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.02)
        for i in range(4):
            cx, cy = int(round(quad_orig[i, 0])), int(round(quad_orig[i, 1]))
            x1, x2 = max(0, cx - rad), min(orig_w, cx + rad + 1)
            y1, y2 = max(0, cy - rad), min(orig_h, cy + rad + 1)
            patch = full_gray[y1:y2, x1:x2]
            if patch.shape[0] >= 12 and patch.shape[1] >= 12:
                corners = cv2.goodFeaturesToTrack(patch, maxCorners=1, qualityLevel=0.05, minDistance=5, blockSize=5)
                if corners is not None and len(corners) > 0:
                    cv2.cornerSubPix(patch, corners, (5, 5), (-1, -1), criteria)
                    locked[i, 0] = x1 + float(corners[0, 0, 0])
                    locked[i, 1] = y1 + float(corners[0, 0, 1])
        ok_lock, _ = _quad_geometry_valid(locked)
        if ok_lock:
            quad_orig = order_points(locked)
            quad_orig[:, 0] = np.clip(quad_orig[:, 0], 0, orig_w - 1)
            quad_orig[:, 1] = np.clip(quad_orig[:, 1], 0, orig_h - 1)

    cnt_orig = np.round(best_candidate["contour"].astype(np.float32) * inv_scale).astype(np.int32)
    hull_orig = np.round(best_candidate["hull"].astype(np.float32) * inv_scale).astype(np.int32)

    # Refine N on a high-resolution warp (crucial for dense 16x16..100x100 grids!)
    orig_board_span = int(
        round(
            max(
                float(np.linalg.norm(quad_orig[1] - quad_orig[0])),
                float(np.linalg.norm(quad_orig[3] - quad_orig[0])),
            )
        )
    )
    if forced_grid_size is None:
        hi_px = int(np.clip(orig_board_span, 540, 1800))
        dst_hi = np.array([[0, 0], [hi_px - 1, 0], [hi_px - 1, hi_px - 1], [0, hi_px - 1]], dtype=np.float32)
        m_hi = cv2.getPerspectiveTransform(quad_orig, dst_hi)
        warped_hi = cv2.warpPerspective(bgr_img, m_hi, (hi_px, hi_px), flags=cv2.INTER_LINEAR)
        grid_size, g_score, hough_cnt = infer_grid_size_and_score(warped_hi, forced_grid_size=None)
    else:
        grid_size = int(forced_grid_size)
        g_score = best_candidate["grid_score"]
        hough_cnt = best_candidate["hough_lines"]

    box_rows, box_cols = infer_box_dimensions(grid_size)
    target_px = int(board_size) if board_size is not None else recommended_warp_size(grid_size)

    dst_pts = np.array(
        [[0, 0], [target_px - 1, 0], [target_px - 1, target_px - 1], [0, target_px - 1]],
        dtype=np.float32,
    )
    m_forward = cv2.getPerspectiveTransform(quad_orig, dst_pts)
    m_inv = cv2.getPerspectiveTransform(dst_pts, quad_orig)

    warped_bgr = cv2.warpPerspective(bgr_img, m_forward, (target_px, target_px), flags=cv2.INTER_CUBIC)
    warped_gray = to_grayscale(warped_bgr, mode="luminosity")
    warped_dark = is_dark_mode(warped_gray)

    quad_norm = [[round(float(x) / orig_w, 5), round(float(y) / orig_h, 5)] for x, y in quad_orig]

    return BoardDetectionResult(
        found=True,
        grid_size=grid_size,
        box_rows=box_rows,
        box_cols=box_cols,
        board_px=target_px,
        warped_bgr=warped_bgr,
        warped_gray=warped_gray,
        quad_points=quad_orig,
        quad_normalized=quad_norm,
        m_forward=m_forward,
        m_inv=m_inv,
        raw_contour=cnt_orig,
        convex_hull=hull_orig,
        contour_area=round(best_candidate["area"] * (inv_scale ** 2), 1),
        contour_perimeter=round(best_candidate["perimeter"] * inv_scale, 1),
        hough_lines_count=hough_cnt,
        grid_score=round(g_score, 3),
        branch_used=best_candidate["branch"],
        dark_mode_detected=warped_dark,
        gamma_applied=gamma_val,
        gray_before=gray_raw,
        gray_enhanced=gray_clahe,
        binary_debug=best_candidate["binary"],
    )
