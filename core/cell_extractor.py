"""
Universal Color-Aware & Multi-Digit Cell Extractor (3x3 .. 100x100 Sudoku):
- Normalizes uneven cast shadows on the CIE-Lab L channel while preserving full chromatic (a, b) channels
- Computes per-cell CIE-Lab perceptual color distance (Delta-E) from cell background ->
  cleanly extracts ANY colored digit (red, yellow, green, blue, purple, white, black) on ANY colored background!
- N8 Connected Components (Chapter 2) border-stripping
- Automatic Multi-Digit Left-to-Right Segmentation + Touching-Digit Valley Splitting for numbers 10..100
- Standardizes every extracted digit to 32x32 float32 centered by Image Moments
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from core.digit_models import PATCH_SIZE
from core.preprocessing import (
    center_digit_patch,
    image_negative,
    is_dark_mode,
    lab_color_distance_map,
    normalize_illumination,
    to_grayscale,
)


@dataclass
class ExtractedCell:
    row: int
    col: int
    is_empty: bool
    digit_patches: list[np.ndarray] = field(default_factory=list)  # 1..3 patches of (32, 32) float32 in [0, 1]
    primary_h_frac: float = 0.0  # Tallest kept component height / inner cell height (for pencil-mark filtering)


def _normalize_board_bgr_illumination(warped_bgr: np.ndarray, grid_size: int) -> tuple[np.ndarray, bool]:
    """Remove uneven shadows on CIE-Lab L channel while keeping a,b color channels intact!"""
    gray = to_grayscale(warped_bgr, mode="luminosity")
    dark_flag = is_dark_mode(gray, threshold=115.0)

    lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    cell_px = max(16, int(round(warped_bgr.shape[0] / float(grid_size))))
    k = int(np.clip(round(cell_px * 0.55), 11, 31))
    if k % 2 == 0:
        k += 1

    if dark_flag:
        L_inv = image_negative(L)
        L_norm = image_negative(normalize_illumination(L_inv, kernel_size=k))
    else:
        L_norm = normalize_illumination(L, kernel_size=k)

    lab_norm = lab.copy()
    lab_norm[:, :, 0] = L_norm
    return cv2.cvtColor(lab_norm, cv2.COLOR_LAB2BGR), dark_flag


def _split_touching_box(
    mask: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    max_digits: int,
) -> list[tuple[int, int, int, int]]:
    """Split wide merged multi-digit boxes (e.g. '12' or '100' touching) using vertical projection valleys."""
    bw = x2 - x1
    bh = max(y2 - y1, 1)
    ratio = bw / float(bh)

    if max_digits <= 1 or ratio < 0.96 or bw < 11:
        return [(x1, y1, x2, y2)]

    # Decide number of expected sub-digits (2 or 3)
    n_splits = 3 if (max_digits >= 3 and ratio >= 1.80 and bw >= 20) else 2
    sub_mask = (mask[y1:y2, x1:x2] > 0).astype(np.float32)
    col_proj = sub_mask.sum(axis=0)

    # For moderate aspect ratios (0.96..1.28), split ONLY if a genuine deep vertical valley exists
    # (prevents splitting wide single digits like Georgia '4', '8', '0' while cleanly separating touching '40', '89')
    if n_splits == 2 and ratio < 1.28:
        lo_chk = max(3, int(round(bw * 0.30)))
        hi_chk = min(bw - 3, int(round(bw * 0.70)) + 1)
        if lo_chk >= hi_chk or float(np.min(col_proj[lo_chk:hi_chk])) > max(2.0, bh * 0.24):
            return [(x1, y1, x2, y2)]

    cut_xs: list[int] = [0]
    for s in range(1, n_splits):
        target = int(round(bw * s / float(n_splits)))
        win = max(2, int(round(bw * 0.16)))
        lo = max(cut_xs[-1] + 4, target - win)
        hi = min(bw - 4, target + win + 1)
        if lo < hi:
            best_c = lo + int(np.argmin(col_proj[lo:hi]))
            cut_xs.append(best_c)
    cut_xs.append(bw)

    boxes: list[tuple[int, int, int, int]] = []
    for a, b in zip(cut_xs[:-1], cut_xs[1:]):
        if b - a < 3:
            continue
        sub = mask[y1:y2, x1 + a : x1 + b]
        ys, xs = np.where(sub > 0)
        if ys.size < 8:
            continue
        boxes.append((x1 + a + int(xs.min()), y1 + int(ys.min()), x1 + a + int(xs.max()) + 1, y1 + int(ys.max()) + 1))
    return boxes if boxes else [(x1, y1, x2, y2)]


def _suppress_notebook_ruled_lines(binary: np.ndarray) -> np.ndarray:
    """Strip thin continuous horizontal notebook ruled lines spanning >=78% of cell width while bridging digit stems."""
    ih, iw = binary.shape[:2]
    if ih < 24 or iw < 24:
        return binary
    kern_w = max(16, int(round(iw * 0.72)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kern_w, 1))
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    if cv2.countNonZero(h_lines) == 0:
        return binary

    # Only strip genuinely thin full-width horizontal lines (<= 4px tall), NEVER thick digit strokes
    row_cov = (h_lines > 0).mean(axis=1)
    line_rows = np.where(row_cov >= 0.76)[0]
    if line_rows.size == 0 or line_rows.size > max(6, int(round(ih * 0.18))):
        return binary

    out = binary.copy()
    # Bridge vertical digit strokes directly above & below each erased ruled line
    for y in line_rows:
        y_up = max(0, int(y) - 2)
        y_dn = min(ih - 1, int(y) + 2)
        bridge = (binary[y_up, :] > 0) & (binary[y_dn, :] > 0)
        out[y, :] = np.where(bridge, 255, 0).astype(np.uint8)
    return out


def extract_digits_from_cell_bgr(
    cell_bgr: np.ndarray,
    max_value: int = 9,
    patch_size: int = PATCH_SIZE,
    outer_edges: tuple[bool, bool, bool, bool] = (False, False, False, False),
    return_meta: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], float]:
    """Extract 0, 1, 2, or 3 standardized (patch_size, patch_size) digit patches from a BGR cell.

    outer_edges = (top, bottom, left, right): adds tiny extra trim on thick outer board borders.
    """
    def _empty():
        return ([], 0.0) if return_meta else []

    h, w = cell_bgr.shape[:2]
    base_m = max(2, int(round(min(h, w) * 0.08)))
    thick_m = max(base_m + 2, int(round(min(h, w) * 0.13)))
    m_top = thick_m if outer_edges[0] else base_m
    m_bot = thick_m if outer_edges[1] else base_m
    m_left = thick_m if outer_edges[2] else base_m
    m_right = thick_m if outer_edges[3] else base_m
    inner = cell_bgr[m_top : h - m_bot, m_left : w - m_right]
    ih, iw = inner.shape[:2]
    if ih < 12 or iw < 12:
        return _empty()

    # 1. Perceptual CIE-Lab color distance from this cell's dominant background color
    delta_e, contrast = lab_color_distance_map(inner)
    if contrast < 16.0:
        return _empty()

    de_max = float(np.percentile(delta_e, 99.5))
    if de_max < 18.0:
        return _empty()

    de_u8 = np.clip((delta_e / max(de_max, 1.0)) * 255.0, 0, 255).astype(np.uint8)
    if ih >= 34:
        de_u8 = cv2.GaussianBlur(de_u8, (3, 3), 0)

    # 2. Local Otsu threshold on Delta-E map (foreground digits have high Delta-E = white 255)
    _, binary = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Guard against empty cells with mild background gradient/texture
    fg_de = delta_e[binary > 0]
    bg_de = delta_e[binary == 0]
    if fg_de.size == 0 or bg_de.size == 0:
        return _empty()
    if (float(np.median(fg_de)) - float(np.median(bg_de))) < 15.0:
        return _empty()

    fg_ratio = float(np.count_nonzero(binary)) / float(ih * iw)
    if fg_ratio > 0.65:
        binary = cv2.adaptiveThreshold(
            de_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -7
        )

    # 2b. Suppress continuous horizontal notebook ruled lines cutting through handwritten cells (v7 CV)
    if max_value <= 9 and ih >= 28:
        binary = _suppress_notebook_ruled_lines(binary)

    # 3. N8 Connected Components Analysis (Chapter 2) to strip leftover grid lines, L/Γ corners, bevels & dust
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return _empty()

    cell_area = float(ih * iw)
    min_comp_area = max(5, int(cell_area * (0.004 if max_value >= 10 else 0.010)))
    edge_band = max(3, int(round(min(ih, iw) * 0.14)))
    clean_mask = np.zeros_like(binary)
    kept_meta: list[tuple[int, int, int, int, int, int, float, float, bool]] = []

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

        if area < min_comp_area:
            continue

        touches_lr = x <= 1 or (x + cw) >= iw - 1
        touches_tb = y <= 1 or (y + ch) >= ih - 1
        touches_border = touches_lr or touches_tb
        # Any ultra-wide paper-thin horizontal bar spanning >85% of cell width is ALWAYS a grid line, never a digit!
        if cw > iw * 0.85 and ch < ih * 0.16:
            continue
        if touches_border:
            # Universal frame/corner/bevel detector: strips L, Γ, ┐, U, □ cell borders (hand-drawn or yellow tile bevels)
            # where >=85% of pixels hug the outer 14% rim, while preserving centered handwritten '1' ('|')!
            c_ys, c_xs = np.where(labels == lbl)
            if c_ys.size > 0:
                on_edge = (
                    (c_xs < edge_band) | (c_xs >= iw - edge_band)
                    | (c_ys < edge_band) | (c_ys >= ih - edge_band)
                )
                if float(on_edge.mean()) >= 0.85:
                    continue

            is_hline = touches_tb and cw > iw * 0.78 and ch < ih * 0.25 and (cy < ih * 0.20 or cy > ih * 0.80)
            is_vline = touches_lr and ch > ih * 0.78 and cw < iw * 0.24 and (cx < iw * 0.20 or cx > iw * 0.80)
            edge_pad = 0.06 if max_value >= 10 else 0.14
            is_edge_junk = (
                cx < iw * edge_pad or cx > iw * (1.0 - edge_pad)
                or cy < ih * 0.10 or cy > ih * 0.90
            )
            if is_hline or is_vline or is_edge_junk:
                continue

        min_h_frac = 0.16 if max_value >= 10 else 0.22
        if ch < ih * min_h_frac and cw < iw * min_h_frac:
            continue
        if not (ih * 0.08 <= cy <= ih * 0.92):
            continue

        kept_meta.append((lbl, x, y, x + cw, y + ch, area, cx, cy, touches_border))

    if not kept_meta:
        return _empty()

    # For single-digit cells (<=9), discard isolated stray border tails poking from neighboring cells
    # while keeping genuine multi-stroke digits (e.g., disconnected top bar of '5' or crossbar of '7'/'4').
    if max_value <= 9 and len(kept_meta) > 1:
        def _centrality_score(item: tuple) -> float:
            _, x1, y1, x2, y2, area, cx, cy, _ = item
            dx = abs(cx / max(iw, 1) - 0.5)
            dy = abs(cy / max(ih, 1) - 0.5)
            return float(area) * max(0.25, 1.15 - 0.95 * (dx + dy))

        primary = max(kept_meta, key=_centrality_score)
        _, px1, py1, px2, py2, p_area, _, _, _ = primary
        gap_x_lim = max(3, int(round(iw * 0.20)))
        gap_y_lim = max(3, int(round(ih * 0.20)))
        filtered_meta = []
        for item in kept_meta:
            lbl, x1, y1, x2, y2, area, cx, cy, tb = item
            if lbl == primary[0] or not tb:
                filtered_meta.append(item)
                continue
            gx = max(0, max(x1 - px2, px1 - x2))
            gy = max(0, max(y1 - py2, py1 - y2))
            if gx <= gap_x_lim and gy <= gap_y_lim and area >= 0.12 * p_area:
                filtered_meta.append(item)
        kept_meta = filtered_meta

    kept_boxes: list[tuple[int, int, int, int]] = []
    for lbl, x1, y1, x2, y2, *_ in kept_meta:
        clean_mask[labels == lbl] = 255
        kept_boxes.append((x1, y1, x2, y2))

    # Prepare anti-aliased soft foreground intensity map derived directly from Delta-E.
    # Normalize against kept foreground peak (not dark border-rim outliers!) so faint pencil strokes stay crisp!
    bg_floor = float(np.percentile(delta_e, 50))
    kept_fg_vals = delta_e[clean_mask > 0]
    fg_peak = float(np.percentile(kept_fg_vals, 98.5)) if kept_fg_vals.size > 0 else de_max
    fg_peak = max(fg_peak, bg_floor + 12.0)
    soft_de = np.clip((delta_e - bg_floor) / max(fg_peak - bg_floor, 1.0) * 255.0, 0, 255).astype(np.uint8)
    if ih >= 34:
        mask_for_soft = cv2.dilate(clean_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    else:
        mask_for_soft = clean_mask
    soft_fg = cv2.bitwise_and(soft_de, mask_for_soft)

    # 4. Single-digit vs Multi-digit grouping + Sudoku Pencil-Mark Candidate Note Filter
    max_comp_h_frac = max((y2 - y1) for _, _, y1, _, y2, *_ in kept_meta) / float(max(ih, 1))
    primary_h_frac = max_comp_h_frac

    if max_value <= 9:
        ys, xs = np.where(clean_mask > 0)
        if ys.size < 12:
            return _empty()
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        bh = y2 - y1
        bbox_h_frac = bh / float(max(ih, 1))
        if bh < ih * 0.25 or (x2 - x1) < 2:
            return _empty()
        # Reject Sudoku pencil-mark notes / Killer cage sums stuck in top or bottom corner strip
        if bbox_h_frac < 0.38 and (y2 < ih * 0.45 or y1 > ih * 0.55):
            return _empty()
        # Reject multi-note candidate rows/grids (e.g. "2 3" or 3x3 mini notes) where every single stroke is tiny
        if len(kept_meta) >= 2 and max_comp_h_frac < 0.30 and (bbox_h_frac < 0.38 or len(kept_meta) >= 3):
            return _empty()
        # Use union bbox height for board-wide scale check unless >=3 tiny disconnected notes exist
        primary_h_frac = max_comp_h_frac if (len(kept_meta) >= 3 and max_comp_h_frac < 0.30) else bbox_h_frac
        final_boxes = [(x1, y1, x2, y2)]
    else:
        # Sort components left-to-right and merge only horizontally overlapping parts of the same digit
        kept_boxes.sort(key=lambda b: b[0])
        merged: list[list[int]] = []
        for x1, y1, x2, y2 in kept_boxes:
            if not merged:
                merged.append([x1, y1, x2, y2])
                continue
            prev = merged[-1]
            overlap = min(prev[2], x2) - max(prev[0], x1)
            min_w = max(1, min(prev[2] - prev[0], x2 - x1))
            if overlap >= 0.35 * min_w:
                prev[0] = min(prev[0], x1)
                prev[1] = min(prev[1], y1)
                prev[2] = max(prev[2], x2)
                prev[3] = max(prev[3], y2)
            else:
                merged.append([x1, y1, x2, y2])

        max_digits = len(str(max_value))
        final_boxes = []
        for x1, y1, x2, y2 in merged:
            if (y2 - y1) < ih * 0.16:
                continue
            final_boxes.extend(_split_touching_box(clean_mask, x1, y1, x2, y2, max_digits=max_digits))

        final_boxes.sort(key=lambda b: b[0])
        if len(final_boxes) > max_digits:
            # Keep the largest max_digits boxes by area, then re-sort left-to-right
            final_boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
            final_boxes = sorted(final_boxes[:max_digits], key=lambda b: b[0])

    # 5. Extract & center each digit crop to (patch_size, patch_size)
    patches: list[np.ndarray] = []
    inner_max = int(round(patch_size * 0.75))  # 24 for 32x32, 21 for 28x28
    for x1, y1, x2, y2 in final_boxes:
        crop = soft_fg[y1:y2, x1:x2]
        mval = int(crop.max()) if crop.size else 0
        if mval < 38:
            continue
        if mval < 250:
            crop = np.clip(crop.astype(np.float32) * (255.0 / mval), 0, 255).astype(np.uint8)
        patches.append(center_digit_patch(crop, out_size=patch_size, inner_max=inner_max))

    if return_meta:
        return patches, (primary_h_frac if patches else 0.0)
    return patches


def _find_adaptive_grid_cuts(warped_bgr: np.ndarray, grid_size: int) -> tuple[list[int], list[int]]:
    """Snap interior grid dividers to actual drawn lines (crucial for hand-drawn uneven pencil grids!).

    Uses digit-immune morphological long-line isolation. On computer-printed/screenshot boards, dividers
    already match uniform spacing within +-1px; on hand-ruled paper grids, shifts up to +-26% of cell size
    so digits are NEVER sliced in half!
    """
    h, w = warped_bgr.shape[:2]
    uniform_y = [int(round(r * h / float(grid_size))) for r in range(grid_size + 1)]
    uniform_x = [int(round(c * w / float(grid_size))) for c in range(grid_size + 1)]
    if grid_size < 3 or grid_size > 12 or min(h, w) < 180:
        return uniform_y, uniform_x

    gray = to_grayscale(warped_bgr, mode="luminosity")
    dark = is_dark_mode(gray, threshold=115.0)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    if dark:
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, -3)
    else:
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3)

    len_h = max(24, int(round(w * 0.16)))
    len_v = max(24, int(round(h * 0.16)))
    h_long = cv2.morphologyEx(cv2.dilate(th, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (len_h, 1)))
    v_long = cv2.morphologyEx(cv2.dilate(th, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, len_v)))

    pad_y = max(3, int(round(h * 0.02)))
    pad_x = max(3, int(round(w * 0.02)))
    prof_h = h_long[:, pad_x : w - pad_x].astype(np.float32).mean(axis=1) / 255.0
    prof_v = v_long[pad_y : h - pad_y, :].astype(np.float32).mean(axis=0) / 255.0

    def _snap_axis(prof: np.ndarray, total_len: int, uniform: list[int]) -> list[int]:
        step = total_len / float(grid_size)
        win = max(4, int(round(step * 0.28)))
        cuts = list(uniform)

        # Snap outer 0 and N borders slightly inward if a protruding corner left a small blank strip
        out_win = max(3, int(round(step * 0.22)))
        top_seg = prof[:out_win]
        if top_seg.size > 0 and float(top_seg.max()) >= 0.30:
            idx0 = int(np.argmax(top_seg))
            if idx0 >= 3 and float(prof[: max(1, idx0 - 2)].mean()) < 0.12:
                cuts[0] = idx0
        bot_seg = prof[total_len - out_win :]
        if bot_seg.size > 0 and float(bot_seg.max()) >= 0.30:
            off_end = int(np.argmax(bot_seg))
            idx_end = total_len - out_win + off_end
            if (total_len - 1 - idx_end) >= 3 and float(prof[min(total_len - 1, idx_end + 2) :].mean()) < 0.12:
                cuts[-1] = idx_end

        # Snap each interior divider k = 1 .. N-1 to the strongest continuous drawn line within +-win
        eff_step = (cuts[-1] - cuts[0]) / float(grid_size)
        snapped = [cuts[0]]
        for k in range(1, grid_size):
            exp = cuts[0] + k * eff_step
            lo = max(snapped[-1] + int(round(eff_step * 0.65)), int(round(exp - win)))
            hi = min(cuts[-1] - int(round(eff_step * 0.65 * (grid_size - k))), int(round(exp + win)) + 1)
            if lo < hi:
                seg = prof[lo:hi]
                pk_val = float(seg.max())
                med_val = float(np.median(seg))
                if pk_val >= 0.14 and pk_val >= med_val * 1.60 + 0.04:
                    # Prefer peak closest to expected position among ties within 92% of max
                    near_max = np.where(seg >= pk_val * 0.92)[0]
                    best_off = int(near_max[np.argmin(np.abs((lo + near_max) - exp))])
                    snapped.append(lo + best_off)
                else:
                    snapped.append(int(round(exp)))
            else:
                snapped.append(int(round(exp)))
        snapped.append(cuts[-1])

        # Final monotonicity & cell-size sanity check (every cell within 0.68..1.35 * step)
        spans = [snapped[i + 1] - snapped[i] for i in range(grid_size)]
        if min(spans) < step * 0.66 or max(spans) > step * 1.38:
            return uniform
        return snapped

    return _snap_axis(prof_h, h, uniform_y), _snap_axis(prof_v, w, uniform_x)


def extract_nxn_cells(
    warped_bgr: np.ndarray,
    grid_size: int = 9,
    patch_size: int = PATCH_SIZE,
) -> tuple[list[ExtractedCell], bool]:
    """Slice any warped N x N Sudoku board into N*N color-normalized cells with 0..3 digit patches each."""
    norm_bgr, dark_flag = _normalize_board_bgr_illumination(warped_bgr, grid_size=grid_size)
    y_cuts, x_cuts = _find_adaptive_grid_cuts(warped_bgr, grid_size=grid_size)

    cells: list[ExtractedCell] = []
    for r in range(grid_size):
        y1, y2 = y_cuts[r], y_cuts[r + 1]
        for c in range(grid_size):
            x1, x2 = x_cuts[c], x_cuts[c + 1]
            cell_bgr = norm_bgr[y1:y2, x1:x2]
            patches, ph_frac = extract_digits_from_cell_bgr(
                cell_bgr,
                max_value=grid_size,
                patch_size=patch_size,
                outer_edges=(r == 0, r == grid_size - 1, c == 0, c == grid_size - 1),
                return_meta=True,
            )
            cells.append(
                ExtractedCell(
                    row=r,
                    col=c,
                    is_empty=(len(patches) == 0),
                    digit_patches=patches,
                    primary_h_frac=ph_frac,
                )
            )

    # Board-wide relative digit-height guard (<=9x9):
    # Wipes remaining tiny Sudoku pencil-mark notes (even full 3x3 candidate grids!) and faint erased specks
    # whose tallest component is <46% of the board's median main-digit height.
    if grid_size <= 9:
        h_fracs = [cell.primary_h_frac for cell in cells if not cell.is_empty and cell.primary_h_frac > 0.0]
        if len(h_fracs) >= 6:
            med_h = float(np.median(h_fracs))
            if med_h >= 0.42:
                min_rel_h = med_h * 0.46
                for cell in cells:
                    if not cell.is_empty and cell.primary_h_frac < min_rel_h:
                        cell.is_empty = True
                        cell.digit_patches = []
                        cell.primary_h_frac = 0.0

    return cells, dark_flag


def extract_81_cells(warped_bgr: np.ndarray) -> tuple[list[ExtractedCell], bool]:
    """Backward-compatible helper for standard 9x9 Sudoku boards."""
    return extract_nxn_cells(warped_bgr, grid_size=9, patch_size=PATCH_SIZE)
