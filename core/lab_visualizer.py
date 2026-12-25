"""
Syllabus Lab Algorithm Comparison Visualizer (NMXLA Chapters 1-5):
Generates side-by-side comparison panels on any uploaded Sudoku image:
1. Spatial Filters (Ch. 2): Grayscale vs GaussianBlur vs MedianBlur vs BilateralFilter
2. Contrast & Histogram (Ch. 2-3): Original vs Gamma(0.6) vs EqualizeHist vs CLAHE (+ Histogram chart)
3. Thresholding Segmentation (Ch. 2 & 4): Simple Threshold vs Otsu vs Adaptive Mean vs Adaptive Gaussian
4. Edge Detection Operators (Ch. 4): Gray vs Prewitt vs Sobel vs Canny vs Laplacian vs Scharr
"""

from __future__ import annotations

import cv2
import numpy as np

from core.preprocessing import (
    apply_clahe,
    apply_equalize_hist,
    denoise_image,
    gamma_correction,
    render_histogram_comparison,
    to_grayscale,
)


def _resize_fit(img: np.ndarray, target_w: int = 320, target_h: int = 240) -> np.ndarray:
    """Resize preserving aspect ratio and letterbox onto a clean dark canvas."""
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img.copy()

    h, w = bgr.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_h, target_w, 3), 22, dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _tile_with_label(img: np.ndarray, label: str, w: int = 320, h: int = 240) -> np.ndarray:
    body = _resize_fit(img, target_w=w, target_h=h)
    header_h = 28
    header = np.full((header_h, w, 3), 32, dtype=np.uint8)
    cv2.putText(
        header,
        label,
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (235, 242, 255),
        1,
        cv2.LINE_AA,
    )
    tile = np.vstack([header, body])
    cv2.rectangle(tile, (0, 0), (w - 1, h + header_h - 1), (65, 74, 92), 1)
    return tile


def _make_grid(tiles: list[np.ndarray], cols: int = 2, pad: int = 8) -> np.ndarray:
    rows = (len(tiles) + cols - 1) // cols
    th, tw = tiles[0].shape[:2]
    out_h = rows * th + (rows + 1) * pad
    out_w = cols * tw + (cols + 1) * pad
    canvas = np.full((out_h, out_w, 3), 16, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        y = pad + r * (th + pad)
        x = pad + c * (tw + pad)
        canvas[y : y + th, x : x + tw] = tile
    return canvas


def compute_prewitt(gray: np.ndarray) -> np.ndarray:
    """Prewitt first-order gradient operator (Chapter 4)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    kx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
    ky = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    gx = cv2.filter2D(blur, cv2.CV_32F, kx)
    gy = cv2.filter2D(blur, cv2.CV_32F, ky)
    mag = cv2.magnitude(gx, gy)
    return np.clip(mag, 0, 255).astype(np.uint8)


def compute_sobel(gray: np.ndarray) -> np.ndarray:
    """Sobel first-order gradient operator (Chapter 4)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return np.clip(mag, 0, 255).astype(np.uint8)


def compute_scharr(gray: np.ndarray) -> np.ndarray:
    """Scharr high-accuracy gradient operator (Chapter 4)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Scharr(blur, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(blur, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    max_v = float(mag.max())
    if max_v > 0:
        mag = mag * (255.0 / max_v)
    return np.clip(mag, 0, 255).astype(np.uint8)


def compute_laplacian(gray: np.ndarray) -> np.ndarray:
    """Laplacian second-order derivative operator (Chapter 4)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    lap = cv2.Laplacian(blur, cv2.CV_16S, ksize=3)
    return cv2.convertScaleAbs(lap)


def generate_syllabus_lab_panels(bgr_img: np.ndarray) -> dict[str, np.ndarray]:
    """Generate 4 comparison panels + Histogram chart mapped to Chapters 1-4 of NMXLA."""
    # Work at bounded size for fast rendering
    h, w = bgr_img.shape[:2]
    scale = min(1.0, 800.0 / max(h, w))
    work = cv2.resize(bgr_img, (int(round(w * scale)), int(round(h * scale)))) if scale < 1.0 else bgr_img.copy()

    gray = to_grayscale(work, mode="luminosity")
    hsv_v = to_grayscale(work, mode="hsv_v")

    # 1. Spatial Filters (Chapter 2)
    g_blur = denoise_image(gray, "gaussian", ksize=5)
    m_blur = denoise_image(gray, "median", ksize=5)
    b_blur = denoise_image(gray, "bilateral")
    panel_filters = _make_grid(
        [
            _tile_with_label(gray, "1. Anh Xam Goc (Luminosity)"),
            _tile_with_label(g_blur, "2. Loc Gaussian (5x5)"),
            _tile_with_label(m_blur, "3. Loc Trung Vi - Median (5)"),
            _tile_with_label(b_blur, "4. Loc 2 Chieu - Bilateral"),
        ],
        cols=2,
    )

    # 2. Contrast & Histogram Enhancement (Chapters 2-3)
    gam = gamma_correction(gray, gamma=0.6)
    eq = apply_equalize_hist(gray)
    clahe = apply_clahe(gray, clip_limit=2.2)
    panel_contrast = _make_grid(
        [
            _tile_with_label(hsv_v, "1. Kenh V trong HSV (Ch.1)"),
            _tile_with_label(gam, "2. Bien doi Gamma (g = 0.6)"),
            _tile_with_label(eq, "3. Can bang Histogram (EqualizeHist)"),
            _tile_with_label(clahe, "4. Can bang Cuc bo (CLAHE)"),
        ],
        cols=2,
    )
    panel_hist = render_histogram_comparison(
        gray,
        clahe,
        title_before="Histogram Goc (Gray)",
        title_after="Histogram Sau CLAHE (Ch.3)",
    )

    # 3. Thresholding Segmentation (Chapters 2 & 4)
    _, th_simple = cv2.threshold(g_blur, 127, 255, cv2.THRESH_BINARY_INV)
    otsu_t, th_otsu = cv2.threshold(g_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th_mean = cv2.adaptiveThreshold(
        g_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 4
    )
    th_gauss = cv2.adaptiveThreshold(
        g_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
    )
    panel_thresh = _make_grid(
        [
            _tile_with_label(th_simple, "1. Simple Threshold (T=127)"),
            _tile_with_label(th_otsu, f"2. Otsu Threshold (T={int(otsu_t)})"),
            _tile_with_label(th_mean, "3. Adaptive Mean Threshold"),
            _tile_with_label(th_gauss, "4. Adaptive Gaussian Threshold"),
        ],
        cols=2,
    )

    # 4. Edge Detection Operators (Chapter 4)
    prewitt = compute_prewitt(clahe)
    sobel = compute_sobel(clahe)
    canny = cv2.Canny(cv2.GaussianBlur(clahe, (5, 5), 0), 50, 150)
    laplace = compute_laplacian(clahe)
    scharr = compute_scharr(clahe)
    panel_edges = _make_grid(
        [
            _tile_with_label(clahe, "1. Anh Xam + CLAHE", w=260, h=200),
            _tile_with_label(prewitt, "2. Prewitt (Ch.4)", w=260, h=200),
            _tile_with_label(sobel, "3. Sobel (Ch.4)", w=260, h=200),
            _tile_with_label(canny, "4. Canny 5 buoc (Ch.4)", w=260, h=200),
            _tile_with_label(laplace, "5. Laplacian (Ch.4)", w=260, h=200),
            _tile_with_label(scharr, "6. Scharr (Ch.4)", w=260, h=200),
        ],
        cols=3,
    )

    return {
        "spatial_filters": panel_filters,
        "contrast_enhancement": panel_contrast,
        "histogram_comparison": panel_hist,
        "thresholding": panel_thresh,
        "edge_detectors": panel_edges,
    }
