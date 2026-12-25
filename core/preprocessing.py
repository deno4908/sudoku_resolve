"""
Chapter 1-3 Image Processing Utilities (NMXLA Syllabus):
- Color space conversions: BGR -> Grayscale (Luminosity), BGR -> HSV (Value channel)
- Point operations: Image Negative (Dark Mode normalization), Gamma Correction (Power-law)
- Spatial filtering: Gaussian Blur, Median Blur, Bilateral Filter
- Histogram analysis & contrast enhancement: Histogram Equalization, CLAHE, Histogram+CDF chart
"""

from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(bgr_img: np.ndarray, mode: str = "luminosity") -> np.ndarray:
    """Convert BGR image to single-channel uint8 grayscale image.

    Modes:
    - "luminosity": Standard ITU-R BT.601 weighted grayscale (cv2.COLOR_BGR2GRAY).
    - "hsv_v": Value (V) channel from HSV color space (robust to colored cell highlights).
    - "average": Simple arithmetic mean of B, G, R channels.
    """
    if bgr_img.ndim == 2:
        return bgr_img.copy()
    if mode == "hsv_v":
        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        return hsv[:, :, 2]
    if mode == "average":
        return np.mean(bgr_img.astype(np.float32), axis=2).astype(np.uint8)
    return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)


def image_negative(gray: np.ndarray) -> np.ndarray:
    """Image negative transformation: s = 255 - r (Chapter 2).
    Used to normalize Dark Mode Sudoku screenshots into dark-ink-on-light-background.
    """
    return (255 - gray).astype(np.uint8)


def is_dark_mode(gray: np.ndarray, threshold: float = 115.0) -> bool:
    """Detect whether an image or Sudoku board uses a dark theme (dark background)."""
    return float(np.median(gray)) < threshold


def gamma_correction(gray: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Power-law (Gamma) transformation: s = 255 * (r / 255)^gamma (Chapter 2).
    gamma < 1 brightens dark/shadowed regions; gamma > 1 darkens washed-out regions.
    """
    if abs(gamma - 1.0) < 1e-3:
        return gray.copy()
    table = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(gray, table)


def auto_gamma(gray: np.ndarray, target_mean: float = 135.0) -> tuple[np.ndarray, float]:
    """Automatically compute and apply a gentle gamma correction for dark images."""
    mean_val = float(np.mean(gray))
    if 95.0 <= mean_val <= 200.0 or mean_val < 15.0:
        return gray.copy(), 1.0
    # Solve (mean/255)^gamma = target_mean/255
    gamma = float(np.log(target_mean / 255.0) / np.log(max(mean_val, 1.0) / 255.0))
    gamma = float(np.clip(gamma, 0.45, 1.8))
    return gamma_correction(gray, gamma), round(gamma, 2)


def apply_equalize_hist(gray: np.ndarray) -> np.ndarray:
    """Global Histogram Equalization (Chapter 3)."""
    return cv2.equalizeHist(gray)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization (CLAHE) (Chapter 3).
    Enhances local contrast on unevenly illuminated or shadowed Sudoku photos.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def normalize_illumination(gray: np.ndarray, kernel_size: int = 27) -> np.ndarray:
    """Remove uneven shadows & illumination gradients via morphological background division.

    Estimates the smooth background surface using Morphological Closing (removes dark digits/lines)
    followed by Gaussian smoothing, then normalizes: I_norm = clip(255 * I / Bg, 0, 255).
    Eliminates cast shadows cutting across empty cells while preserving crisp dark ink.
    """
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (21, 21), 0)
    bg = np.maximum(bg, np.uint8(1))
    return cv2.divide(gray, bg, scale=255.0)


def lab_color_distance_map(cell_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute perceptual CIE-Lab color distance (Delta-E) from each cell's dominant background color.

    Handles ANY digit color (red, yellow, neon green, blue, white, black) on ANY cell background
    (white paper, Dark Mode, pastel/colored highlighted game cells) without losing low-luminance colors.
    Returns (delta_e_float32_map, p98_minus_p50_contrast).
    """
    if cell_bgr.ndim == 2:
        cell_bgr = cv2.cvtColor(cell_bgr, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    # Estimate cell background from median of interior (digits cover <30% of cell pixels)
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


def center_digit_patch(digit_crop: np.ndarray, out_size: int = 32, inner_max: int = 24) -> np.ndarray:
    """Resize a cropped white-on-black digit preserving aspect ratio and center by center-of-mass."""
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


def denoise_image(
    gray: np.ndarray,
    method: str = "gaussian",
    ksize: int = 5,
) -> np.ndarray:
    """Spatial domain smoothing filters (Chapter 2): Gaussian, Median, or Bilateral."""
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    if method == "median":
        return cv2.medianBlur(gray, ksize)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def compute_histogram_and_cdf(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 256-bin intensity histogram and normalized Cumulative Distribution Function."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    cdf = hist.cumsum()
    cdf_norm = cdf / max(float(cdf[-1]), 1.0)
    return hist, cdf_norm


def render_histogram_comparison(
    gray_before: np.ndarray,
    gray_after: np.ndarray,
    title_before: str = "Histogram Anh Goc (Gray)",
    title_after: str = "Histogram Sau CLAHE (Can Bang)",
) -> np.ndarray:
    """Render a side-by-side Histogram + CDF comparison image in BGR using OpenCV.
    Thread-safe and fast (~2 ms) for FastAPI real-time debug visualization.
    """
    panel_w, panel_h = 360, 240
    margin_l, margin_r, margin_t, margin_b = 34, 16, 36, 28
    plot_w = panel_w - margin_l - margin_r
    plot_h = panel_h - margin_t - margin_b

    def _draw_panel(gray: np.ndarray, title: str, bar_color: tuple[int, int, int]) -> np.ndarray:
        canvas = np.full((panel_h, panel_w, 3), 24, dtype=np.uint8)
        hist, cdf_norm = compute_histogram_and_cdf(gray)
        max_h = max(float(hist.max()), 1.0)

        # Plot background and grid lines
        cv2.rectangle(
            canvas,
            (margin_l, margin_t),
            (panel_w - margin_r, panel_h - margin_b),
            (36, 39, 48),
            -1,
        )
        for frac in (0.25, 0.5, 0.75):
            y_grid = int(margin_t + plot_h * (1.0 - frac))
            cv2.line(canvas, (margin_l, y_grid), (panel_w - margin_r, y_grid), (55, 60, 72), 1)

        # Draw histogram bars
        for i in range(256):
            x = margin_l + int(i * plot_w / 256.0)
            bar_h = int((hist[i] / max_h) * (plot_h - 4))
            y_top = panel_h - margin_b - bar_h
            cv2.line(canvas, (x, panel_h - margin_b), (x, y_top), bar_color, 1)

        # Draw CDF curve in warm amber
        cdf_pts = []
        for i in range(0, 256, 2):
            x = margin_l + int(i * plot_w / 256.0)
            y = panel_h - margin_b - int(cdf_norm[i] * (plot_h - 4))
            cdf_pts.append([x, y])
        if len(cdf_pts) > 1:
            cv2.polylines(
                canvas,
                [np.array(cdf_pts, dtype=np.int32)],
                False,
                (60, 200, 255),
                2,
                cv2.LINE_AA,
            )

        # Axes border
        cv2.rectangle(
            canvas,
            (margin_l, margin_t),
            (panel_w - margin_r, panel_h - margin_b),
            (110, 120, 140),
            1,
        )

        # Title & stats
        mean_v = float(np.mean(gray))
        std_v = float(np.std(gray))
        cv2.putText(
            canvas,
            title,
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 244, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Mean:{mean_v:.0f} Std:{std_v:.0f} | CDF",
            (margin_l, panel_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 195, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "0",
            (margin_l - 2, panel_h - margin_b + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (140, 150, 170),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "255",
            (panel_w - margin_r - 22, panel_h - margin_b + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (140, 150, 170),
            1,
            cv2.LINE_AA,
        )
        return canvas

    left = _draw_panel(gray_before, title_before, (255, 165, 90))
    right = _draw_panel(gray_after, title_after, (110, 230, 140))
    divider = np.full((panel_h, 6, 3), 15, dtype=np.uint8)
    return np.hstack([left, divider, right])
