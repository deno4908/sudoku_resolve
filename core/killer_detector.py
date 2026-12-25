"""Automatic Killer Sudoku Detector, Dashed-Cage Segmenter & Tiny Cage-Sum OCR.

Detects Killer Sudoku boards automatically from warped 9x9 grids with zero false positives on Classic Sudoku:
  1. Shift-invariant Dual-Peak Inset Wall Detector: distinguishes double parallel dashed cage walls
     (separated by ~10-18% of cell width with a clear trough between them) from single solid grid lines
     (thick 3x3 or thin 1x1) regardless of warp shift, cell selection highlights, or light/dark theme.
  2. Grid-Extrapolated Cell Coordinates: uses the median midpoints of detected dual-peak walls to lock
     interior grid lines to sub-pixel precision and extrapolate outer Row 0 / Col 0 boundaries (preventing
     tiny top-left sum digits on the outer edge from ever being clipped).
  3. Cage-Size-Feasible Tiny-Sum Extraction & Batch OCR: extracts 1- or 2-digit tiny corner sums (splitting
     touching 2-digit blobs at column valleys), runs one batched forward pass through the digit recognizer,
     and ranks mathematically valid sums in [min_sum(k), max_sum(k)] for Rule-of-405 MAP Killer Solving.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from core.cell_extractor import center_digit_patch
from core.solver import killer_cage_sum_bounds


@dataclass
class KillerDetectionResult:
    is_killer: bool = False
    wall_count: int = 0
    cages: list[dict] = field(default_factory=list)
    sum_total_raw: int = 0
    wall_scores_p85: float = 0.0


def _dual_wall_score_and_mid(strip_2d: np.ndarray, axis_along: int = 0, cell_px: int = 100) -> tuple[float, float]:
    """Detect two parallel inset dashed cage walls separated by ~8%..20% of cell_px with a trough between them."""
    if axis_along == 1:
        strip_2d = strip_2d.T
    if strip_2d.size == 0:
        return 0.0, 0.0
    # 75th percentile along the edge captures ~50% duty-cycle dashes while staying clean against sparse noise
    prof = np.percentile(strip_2d, 75, axis=0)
    n = len(prof)
    min_sep = max(5, int(round(cell_px * 0.075)))
    max_sep = max(min_sep + 4, int(round(cell_px * 0.21)))

    best_sc = 0.0
    best_mid = n * 0.5
    for i in range(n - min_sep):
        pi = float(prof[i])
        if pi < 13.0:
            continue
        hi_j = min(n, i + max_sep + 1)
        for j in range(i + min_sep, hi_j):
            pj = float(prof[j])
            if pj < 13.0:
                continue
            peak_min = pi if pi < pj else pj
            if peak_min <= best_sc:
                continue
            mid_min = float(prof[i + 1 : j].min())
            if mid_min < peak_min * 0.68:
                sc = peak_min - mid_min
                if sc > best_sc:
                    best_sc = sc
                    best_mid = 0.5 * (i + j)
    return best_sc, best_mid


def _warp_killer_padded(
    original_bgr: Optional[np.ndarray],
    quad_points: Optional[np.ndarray],
    warped_bgr: Optional[np.ndarray],
    cell_px: int = 100,
    pad: int = 16,
) -> tuple[np.ndarray, int]:
    """Return a high-resolution padded 9x9 board image so Row 0 & Col 0 outer tiny sums are never clipped."""
    board_px = 9 * cell_px
    if original_bgr is not None and quad_points is not None:
        quad = np.asarray(quad_points, dtype=np.float32).reshape(4, 2)
        dst = np.array(
            [
                [pad, pad],
                [pad + board_px - 1, pad],
                [pad + board_px - 1, pad + board_px - 1],
                [pad, pad + board_px - 1],
            ],
            dtype=np.float32,
        )
        m = cv2.getPerspectiveTransform(quad, dst)
        wb = cv2.warpPerspective(
            original_bgr,
            m,
            (board_px + 2 * pad, board_px + 2 * pad),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return wb, pad

    assert warped_bgr is not None
    resized = cv2.resize(warped_bgr, (board_px, board_px), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return padded, pad


def _split_touching_tiny_digits(norm: np.ndarray, bw_comp: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """If a wide component looks like two touching tiny digits, split cleanly at its central column valley."""
    h, w = bw_comp.shape
    if w <= max(18, int(h * 0.96)):
        return [(norm * bw_comp, 0)]
    # Search central 30%..70% columns for minimum ink density
    lo = max(2, int(w * 0.30))
    hi = min(w - 2, int(w * 0.70))
    if hi <= lo:
        return [(norm * bw_comp, 0)]
    col_sum = (norm.astype(np.float32) * bw_comp.astype(np.float32)).sum(axis=0)
    cut = lo + int(np.argmin(col_sum[lo:hi]))
    left = norm[:, :cut] * bw_comp[:, :cut]
    right = norm[:, cut:] * bw_comp[:, cut:]
    if int((left > 40).sum()) >= 14 and int((right > 40).sum()) >= 14:
        return [(left, 0), (right, cut)]
    return [(norm * bw_comp, 0)]


def _extract_tiny_sum_patches(
    dark_map: np.ndarray,
    gx: list[int],
    gy: list[int],
    r: int,
    c: int,
    cage_size: int,
    patch_size: int = 48,
) -> list[np.ndarray]:
    """Extract 1 or 2 centered tiny sum digit patches from the top-left corner of cage anchor cell (r, c)."""
    cw_cell = max(24, gx[c + 1] - gx[c])
    ch_cell = max(24, gy[r + 1] - gy[r])
    pad_l = max(2, int(round(cw_cell * (0.042 if c % 3 == 0 else 0.022))))
    pad_t = max(2, int(round(ch_cell * (0.042 if r % 3 == 0 else 0.022))))

    x1 = max(0, gx[c] + pad_l)
    x2 = min(dark_map.shape[1], gx[c] + int(round(0.45 * cw_cell)))
    y1 = max(0, gy[r] + pad_t)
    y2 = min(dark_map.shape[0], gy[r] + int(round(0.33 * ch_cell)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return []

    roi = dark_map[y1:y2, x1:x2]
    roi2 = cv2.resize(roi, (roi.shape[1] * 2, roi.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    mx = float(roi2.max())
    if mx < 16.0:
        return []

    norm = np.clip(roi2 * (255.0 / mx), 0, 255).astype(np.uint8)
    # Soft 37% peak threshold preserves open loops/hooks of tiny '6', '9', '5', '3' even under slight camera blur
    bw = (norm >= 94).astype(np.uint8) * 255
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    rh, rw = bw.shape
    min_h = max(10, int(round(rh * 0.22)))
    max_h = int(round(rh * 0.78))
    max_w = int(round(rw * 0.56))
    comps: list[tuple[int, int, int, int, int]] = []
    for k in range(1, n_lbl):
        cx, cy, cw, ch, area = stats[k]
        if ch < min_h or ch > max_h or cw > max_w or area < 24:
            continue
        # Reject horizontal dashed border segments (very flat/wide)
        if cw > ch * 1.65:
            continue
        # Reject stray main-digit top stroke or right-side dashed wall
        if cx > rw * 0.68 or cy > rh * 0.56:
            continue
        comps.append((int(cx), int(cy), int(cw), int(ch), int(k)))

    if not comps:
        return []

    comps.sort(key=lambda t: t[0])
    # Keep at most 2 horizontally aligned digits (leftmost first, aligned in y and close in x)
    kept = [comps[0]]
    for item in comps[1:]:
        prev = kept[-1]
        y_aligned = abs(item[1] - prev[1]) <= max(8, int(round(prev[3] * 0.40)))
        x_gap = item[0] - (prev[0] + prev[2])
        if y_aligned and -2 <= x_gap <= max(14, int(round(prev[3] * 0.62))) and len(kept) < 2:
            kept.append(item)

    lo_s, _ = killer_cage_sum_bounds(cage_size)
    must_be_two = lo_s >= 10
    must_be_one = cage_size == 1

    if must_be_one and len(kept) > 1:
        kept = [kept[0]]

    patches: list[np.ndarray] = []
    if len(kept) == 1 and (must_be_two or kept[0][2] > int(kept[0][3] * 0.96)):
        cx, cy, cw, ch, k = kept[0]
        cm = (lbls[cy : cy + ch, cx : cx + cw] == k).astype(np.uint8)
        sub_crops = _split_touching_tiny_digits(norm[cy : cy + ch, cx : cx + cw], cm)
        for sub_crop, _ in sub_crops[:2]:
            ys, xs = np.where(sub_crop > 35)
            if ys.size >= 10:
                tight = sub_crop[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                patches.append(center_digit_patch(tight, out_size=patch_size))
    else:
        for cx, cy, cw, ch, k in kept[:2]:
            cm = (lbls[cy : cy + ch, cx : cx + cw] == k).astype(np.uint8)
            crop = norm[cy : cy + ch, cx : cx + cw] * cm
            patches.append(center_digit_patch(crop, out_size=patch_size))

    return patches


def detect_killer_cages_and_sums(
    recognizer,
    original_bgr: Optional[np.ndarray] = None,
    quad_points: Optional[np.ndarray] = None,
    warped_bgr: Optional[np.ndarray] = None,
    dark_mode: bool = False,
    fast_mode: bool = False,
    detected_board: Optional[list[list[int]]] = None,
) -> KillerDetectionResult:
    """Detect whether a 9x9 board is Killer Sudoku, segment all dashed cages, and OCR all cage sums.

    Runs in ~3 ms on Classic Sudoku (early-exit as soon as dual-peak inset walls are absent),
    and ~30-55 ms on Killer Sudoku (one batched recognizer call for all ~30-55 tiny sum digits).
    """
    if original_bgr is None and warped_bgr is None:
        return KillerDetectionResult(is_killer=False)

    cell_px = 90 if fast_mode else 100
    pad = 14 if fast_mode else 16
    wb, pad = _warp_killer_padded(original_bgr, quad_points, warped_bgr, cell_px=cell_px, pad=pad)
    gray = cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k_bg = 19 if fast_mode else 21
    bg = cv2.GaussianBlur(gray, (k_bg, k_bg), 0)
    dark = np.clip((gray - bg) if dark_mode else (bg - gray), 0.0, 255.0)

    win = max(12, int(round(cell_px * 0.19)))
    v_scores = np.zeros((9, 8), dtype=np.float32)
    v_mids = np.zeros((9, 8), dtype=np.float32)
    h_scores = np.zeros((8, 9), dtype=np.float32)
    h_mids = np.zeros((8, 9), dtype=np.float32)

    y_off1, y_off2 = int(round(cell_px * 0.32)), int(round(cell_px * 0.86))
    x_off1, x_off2 = int(round(cell_px * 0.42)), int(round(cell_px * 0.88))

    for r in range(9):
        y1, y2 = pad + r * cell_px + y_off1, pad + r * cell_px + y_off2
        for c in range(8):
            x0 = pad + (c + 1) * cell_px
            sc, mid = _dual_wall_score_and_mid(
                dark[y1:y2, max(0, x0 - win) : min(dark.shape[1], x0 + win + 1)],
                axis_along=0,
                cell_px=cell_px,
            )
            v_scores[r, c] = sc
            v_mids[r, c] = max(0, x0 - win) + mid

    for r in range(8):
        y0 = pad + (r + 1) * cell_px
        for c in range(9):
            x1, x2 = pad + c * cell_px + x_off1, pad + c * cell_px + x_off2
            sc, mid = _dual_wall_score_and_mid(
                dark[max(0, y0 - win) : min(dark.shape[0], y0 + win + 1), x1:x2],
                axis_along=1,
                cell_px=cell_px,
            )
            h_scores[r, c] = sc
            h_mids[r, c] = max(0, y0 - win) + mid

    all_sc = np.concatenate([v_scores.ravel(), h_scores.ravel()])
    p85 = float(np.percentile(all_sc, 85))
    # Classic Sudoku early exit (< 3 ms): no parallel inset dashed walls!
    if p85 < 16.0:
        return KillerDetectionResult(is_killer=False, wall_count=0, wall_scores_p85=round(p85, 2))

    # Adaptive bimodal threshold between open edges and inset dashed walls
    wall_thresh = max(14.0, min(28.0, p85 * 0.26))
    v_wall = v_scores >= wall_thresh
    h_wall = h_scores >= wall_thresh
    wall_count = int(v_wall.sum() + h_wall.sum())

    if wall_count < 36:
        return KillerDetectionResult(is_killer=False, wall_count=wall_count, wall_scores_p85=round(p85, 2))

    # Connected components -> cages
    vis = np.zeros((9, 9), dtype=bool)
    cage_cells_list: list[list[tuple[int, int]]] = []
    for r in range(9):
        for c in range(9):
            if vis[r, c]:
                continue
            q = [(r, c)]
            vis[r, c] = True
            cells: list[tuple[int, int]] = []
            while q:
                cr, cc = q.pop(0)
                cells.append((cr, cc))
                if cc + 1 < 9 and not v_wall[cr, cc] and not vis[cr, cc + 1]:
                    vis[cr, cc + 1] = True
                    q.append((cr, cc + 1))
                if cc - 1 >= 0 and not v_wall[cr, cc - 1] and not vis[cr, cc - 1]:
                    vis[cr, cc - 1] = True
                    q.append((cr, cc - 1))
                if cr + 1 < 9 and not h_wall[cr, cc] and not vis[cr + 1, cc]:
                    vis[cr + 1, cc] = True
                    q.append((cr + 1, cc))
                if cr - 1 >= 0 and not h_wall[cr - 1, cc] and not vis[cr - 1, cc]:
                    vis[cr - 1, cc] = True
                    q.append((cr - 1, cc))
            cells.sort()
            cage_cells_list.append(cells)

    n_cages = len(cage_cells_list)
    max_cage_len = max((len(cg) for cg in cage_cells_list), default=0)
    if n_cages < 12 or n_cages > 68 or max_cage_len > 9:
        return KillerDetectionResult(is_killer=False, wall_count=wall_count, wall_scores_p85=round(p85, 2))

    # Lock exact interior grid lines from median midpoints of detected dual-peak walls & extrapolate outer edges
    gx_in = [
        float(np.median(v_mids[v_wall[:, c], c])) if np.any(v_wall[:, c]) else float(pad + (c + 1) * cell_px)
        for c in range(8)
    ]
    gy_in = [
        float(np.median(h_mids[r, h_wall[r, :]])) if np.any(h_wall[r, :]) else float(pad + (r + 1) * cell_px)
        for r in range(8)
    ]
    dx_med = float(np.median(np.diff(gx_in)))
    dy_med = float(np.median(np.diff(gy_in)))
    gx = (
        [max(0, int(round(gx_in[0] - dx_med)))]
        + [int(round(v)) for v in gx_in]
        + [min(wb.shape[1] - 1, int(round(gx_in[-1] + dx_med)))]
    )
    gy = (
        [max(0, int(round(gy_in[0] - dy_med)))]
        + [int(round(v)) for v in gy_in]
        + [min(wb.shape[0] - 1, int(round(gy_in[-1] + dy_med)))]
    )

    # Extract tiny top-left sum patches for every cage anchor cell
    patch_size = getattr(recognizer, "patch_size", 48)
    all_patches: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    non_empty_anchors = 0
    for cells in cage_cells_list:
        ar, ac = cells[0]
        s_idx = len(all_patches)
        ps = _extract_tiny_sum_patches(dark, gx, gy, ar, ac, cage_size=len(cells), patch_size=patch_size)
        if ps:
            non_empty_anchors += 1
            all_patches.extend(ps)
        spans.append((s_idx, len(all_patches)))

    # Final anti-false-positive check: Killer Sudoku MUST have tiny sum digits in most cage anchors
    if non_empty_anchors < max(8, int(n_cages * 0.55)):
        return KillerDetectionResult(is_killer=False, wall_count=wall_count, wall_scores_p85=round(p85, 2))

    # Batch OCR all tiny cage-sum digits in a single forward pass!
    probs = None
    if all_patches:
        arr = np.stack(all_patches, axis=0)
        if hasattr(recognizer, "predict_proba_batch"):
            probs = recognizer.predict_proba_batch(
                arr,
                use_tta=(not fast_mode),
                tta_threshold=0.80,
                allow_zero=True,
            )
        else:
            preds, confs = recognizer.predict_batch(arr, allow_zero=True)
            probs = np.full((len(preds), 11), 1e-4, dtype=np.float32)
            for idx_p, (pr, cf) in enumerate(zip(preds, confs)):
                if 0 <= pr < 11:
                    probs[idx_p, pr] = max(float(cf), 0.05)

    cages_out: list[dict] = []
    sum_total = 0
    for cells, (s_idx, e_idx) in zip(cage_cells_list, spans):
        k = len(cells)
        lo_s, hi_s = killer_cage_sum_bounds(k)
        cands: list[tuple[int, float]] = []

        if probs is not None and e_idx > s_idx:
            n_dig = e_idx - s_idx
            if n_dig == 1:
                p0 = probs[s_idx][:10].copy()
                p0_sum = float(p0.sum()) or 1.0
                p0 /= p0_sum
                for d in range(1, 10):
                    if lo_s <= d <= hi_s:
                        cands.append((d, float(p0[d])))
            else:
                p0 = probs[s_idx][:10].copy()
                p1 = probs[s_idx + 1][:10].copy()
                p0 /= float(p0.sum()) or 1.0
                p1 /= float(p1.sum()) or 1.0
                # 2-digit valid Killer sums range from 10..45 (so tens digit is 1..4)
                for d1 in range(1, 5):
                    for d2 in range(0, 10):
                        val = d1 * 10 + d2
                        if lo_s <= val <= hi_s:
                            cands.append((val, float(p0[d1] * p1[d2])))
                # Also keep top single-digit possibility if cage allows < 10 and first digit might be a stray dash
                if lo_s < 10:
                    for d in range(lo_s, min(hi_s, 9) + 1):
                        cands.append((d, float(p1[d]) * 0.08))

        # Soft clue-consistency boost: prefer sums consistent with already-recognized given digits inside this cage!
        clue_lo, clue_hi = lo_s, hi_s
        if detected_board is not None and len(detected_board) == 9:
            gvals = [int(detected_board[r][c]) for r, c in cells if 1 <= int(detected_board[r][c]) <= 9]
            if gvals and len(gvals) == len(set(gvals)):
                used_set = set(gvals)
                rem_k = k - len(gvals)
                avail_d = [d for d in range(1, 10) if d not in used_set]
                if rem_k == 0:
                    clue_lo = clue_hi = sum(gvals)
                elif rem_k <= len(avail_d):
                    clue_lo = sum(gvals) + sum(avail_d[:rem_k])
                    clue_hi = sum(gvals) + sum(avail_d[-rem_k:])

        if cands and (clue_lo > lo_s or clue_hi < hi_s):
            boosted: list[tuple[int, float]] = []
            for sv, sp in cands:
                w_mul = 3.0 if (clue_lo <= sv <= clue_hi) else 0.35
                boosted.append((sv, sp * w_mul))
            bsum = sum(x[1] for x in boosted) or 1.0
            cands = [(sv, sp / bsum) for sv, sp in boosted]

        cands.sort(key=lambda x: -x[1])
        # Deduplicate keeping highest probability per sum value
        dedup: list[tuple[int, float]] = []
        seen_s: set[int] = set()
        for sv, sp in cands:
            if sv not in seen_s:
                seen_s.add(sv)
                dedup.append((sv, round(sp, 6)))
        dedup = dedup[:8]

        best_sum = dedup[0][0] if dedup else 0
        best_conf = dedup[0][1] if dedup else 0.0
        sum_total += best_sum
        cages_out.append(
            {
                "anchor": [cells[0][0], cells[0][1]],
                "cells": [[r, c] for r, c in cells],
                "sum": int(best_sum),
                "sum_conf": round(float(best_conf), 4),
                "sum_candidates": dedup,
            }
        )

    return KillerDetectionResult(
        is_killer=True,
        wall_count=wall_count,
        cages=cages_out,
        sum_total_raw=sum_total,
        wall_scores_p85=round(p85, 2),
    )
