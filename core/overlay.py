"""
Universal NxN Inverse Perspective Overlay & Debug Step Renderers (3x3 .. 100x100):
- Crisp anti-aliased rendering for 1-digit, 2-digit, and 3-digit numbers (1..100) with dynamic sizing
- Inverse Perspective Transform (cv2.warpPerspective with M_inv) + Alpha Blending onto original image
- Debug visualizations: Contour + Convex Hull + Douglas-Peucker 4 corners, NxN OCR grid
"""

from __future__ import annotations

import base64
import os
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.board_detector import infer_box_dimensions

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]


def _load_ttf(size: int) -> Optional[ImageFont.FreeTypeFont]:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return None


def _render_digits_rgba(
    detected_board: list[list[int]],
    solved_board: list[list[int]],
    board_size: int = 540,
    dark_mode: bool = False,
) -> np.ndarray:
    """Render ONLY newly solved digits onto a transparent RGBA canvas for ANY N x N board."""
    n = len(solved_board)
    cell_size = board_size / float(n)
    img = Image.new("RGBA", (board_size, board_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Pre-cache fonts for 1-digit, 2-digit, and 3-digit numbers so every number fits cleanly in its cell
    fonts = {
        1: _load_ttf(max(10, int(round(cell_size * 0.66)))),
        2: _load_ttf(max(9, int(round(cell_size * 0.50)))),
        3: _load_ttf(max(8, int(round(cell_size * 0.37)))),
    }
    stroke_w = 2 if cell_size >= 36 else 1

    if dark_mode:
        fill_rgba = (80, 255, 165, 255)
        stroke_rgba = (10, 35, 25, 220)
    else:
        fill_rgba = (0, 175, 85, 255)
        stroke_rgba = (255, 255, 255, 210)

    for r in range(n):
        for c in range(n):
            if detected_board[r][c] == 0 and solved_board[r][c] != 0:
                text = str(solved_board[r][c])
                font = fonts.get(min(len(text), 3))
                cx = (c + 0.5) * cell_size
                cy = (r + 0.5) * cell_size
                if font is not None:
                    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
                    tw = bbox[2] - bbox[0]
                    th = bbox[3] - bbox[1]
                    tx = cx - tw / 2.0 - bbox[0]
                    ty = cy - th / 2.0 - bbox[1]
                    draw.text(
                        (tx, ty),
                        text,
                        font=font,
                        fill=fill_rgba,
                        stroke_width=stroke_w,
                        stroke_fill=stroke_rgba,
                    )
                else:
                    draw.text((cx - 6, cy - 8), text, fill=fill_rgba)

    return np.array(img, dtype=np.uint8)


def render_warped_solved(
    warped_bgr: np.ndarray,
    detected_board: list[list[int]],
    solved_board: list[list[int]],
    dark_mode: bool = False,
) -> np.ndarray:
    """Alpha-blend solved digits directly onto the warped top-down N x N Sudoku board."""
    board_size = warped_bgr.shape[0]
    rgba = _render_digits_rgba(detected_board, solved_board, board_size=board_size, dark_mode=dark_mode)
    alpha_u8 = rgba[:, :, 3]
    mask = alpha_u8 > 0
    out = warped_bgr.copy()
    if np.any(mask):
        bgr_digits = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        a = (alpha_u8[mask].astype(np.float32) / 255.0)[:, None]
        out[mask] = np.clip(
            out[mask].astype(np.float32) * (1.0 - a) + bgr_digits[mask].astype(np.float32) * a,
            0,
            255,
        ).astype(np.uint8)
    return out


def render_inverse_overlay(
    original_bgr: np.ndarray,
    detected_board: list[list[int]],
    solved_board: list[list[int]],
    m_inv: np.ndarray,
    board_size: int = 540,
    dark_mode: bool = False,
    quad_points: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Warp solved digits back to the original image perspective via M_inv and alpha-blend seamlessly."""
    orig_h, orig_w = original_bgr.shape[:2]
    rgba = _render_digits_rgba(detected_board, solved_board, board_size=board_size, dark_mode=dark_mode)
    bgr_digits = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha_flat = rgba[:, :, 3]

    warped_digits = cv2.warpPerspective(
        bgr_digits, m_inv, (orig_w, orig_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    warped_alpha = cv2.warpPerspective(
        alpha_flat, m_inv, (orig_w, orig_h), flags=cv2.INTER_LINEAR, borderValue=0
    )

    mask = warped_alpha > 0
    out_u8 = original_bgr.copy()
    if np.any(mask):
        a = (warped_alpha[mask].astype(np.float32) / 255.0)[:, None]
        out_u8[mask] = np.clip(
            out_u8[mask].astype(np.float32) * (1.0 - a) + warped_digits[mask].astype(np.float32) * a,
            0,
            255,
        ).astype(np.uint8)

    if quad_points is not None:
        pts = np.round(quad_points).astype(np.int32).reshape((-1, 1, 2))
        thickness = max(2, int(round(min(orig_h, orig_w) / 300.0)))
        cv2.polylines(out_u8, [pts], True, (80, 220, 120), thickness, cv2.LINE_AA)

    return out_u8


def draw_contour_debug(
    original_bgr: np.ndarray,
    raw_contour: Optional[np.ndarray],
    convex_hull: Optional[np.ndarray],
    quad_points: Optional[np.ndarray],
    area: float = 0.0,
    perimeter: float = 0.0,
    hough_lines: int = 0,
    branch_used: str = "",
    grid_size: int = 9,
) -> np.ndarray:
    """Visualize Contour, Convex Hull, Douglas-Peucker 4 corners & detected N x N grid size."""
    vis = original_bgr.copy()
    h, w = vis.shape[:2]
    scale = min(1.0, 960.0 / max(h, w))
    if scale < 1.0:
        vis = cv2.resize(vis, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    if raw_contour is not None:
        c_scaled = np.round(raw_contour.astype(np.float32) * scale).astype(np.int32)
        cv2.drawContours(vis, [c_scaled], -1, (255, 140, 40), 2, cv2.LINE_AA)

    if convex_hull is not None:
        h_scaled = np.round(convex_hull.astype(np.float32) * scale).astype(np.int32)
        cv2.drawContours(vis, [h_scaled], -1, (0, 200, 255), 2, cv2.LINE_AA)

    if quad_points is not None:
        q_scaled = np.round(quad_points.astype(np.float32) * scale).astype(np.int32)
        cv2.polylines(vis, [q_scaled.reshape(-1, 1, 2)], True, (70, 240, 110), 3, cv2.LINE_AA)
        for (px, py), lbl in zip(q_scaled, ["TL", "TR", "BR", "BL"]):
            cv2.circle(vis, (int(px), int(py)), 7, (30, 50, 255), -1, cv2.LINE_AA)
            cv2.circle(vis, (int(px), int(py)), 9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, lbl, (int(px) + 10, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

    banner = f"Grid:{grid_size}x{grid_size} | {branch_used} | Area:{area:.0f} | Hough:{hough_lines}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (20, 24, 34), -1)
    cv2.putText(vis, banner, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 242, 255), 1, cv2.LINE_AA)
    return vis


def draw_ocr_grid_debug(
    warped_bgr: np.ndarray,
    detected_board: list[list[int]],
    confidences: list[list[float]],
    conflicts: Optional[list[list[int]]] = None,
) -> np.ndarray:
    """Visualize the N x N extracted cells with recognized numbers and confidence color-coding."""
    n = len(detected_board)
    box_r, box_c = infer_box_dimensions(n)
    vis = warped_bgr.copy()
    if vis.shape[0] > 1200:
        vis = cv2.resize(vis, (1200, 1200), interpolation=cv2.INTER_AREA)
    size = vis.shape[0]
    step = size / float(n)
    conflict_set = {(r, c) for r, c in (conflicts or [])}

    vis = cv2.addWeighted(vis, 0.55, np.full_like(vis, 20), 0.45, 0)

    for i in range(n + 1):
        pos = int(round(i * step))
        is_br = (i % box_r == 0)
        is_bc = (i % box_c == 0)
        cv2.line(vis, (pos, 0), (pos, size), (220, 225, 240) if is_bc else (105, 115, 135), 2 if is_bc else 1)
        cv2.line(vis, (0, pos), (size, pos), (220, 225, 240) if is_br else (105, 115, 135), 2 if is_br else 1)

    font_scale = max(0.28, min(0.95, step / 58.0))
    thick = 2 if step >= 34 else 1

    for r in range(n):
        for c in range(n):
            v = detected_board[r][c]
            conf = confidences[r][c]
            x1, y1 = int(round(c * step)), int(round(r * step))
            x2, y2 = int(round((c + 1) * step)), int(round((r + 1) * step))

            if (r, c) in conflict_set:
                cv2.rectangle(vis, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), (40, 40, 255), 2)
            elif v > 0 and conf < 0.85:
                cv2.rectangle(vis, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), (0, 200, 255), 2)

            if v > 0:
                txt = str(v)
                sc = font_scale * (0.78 if len(txt) == 2 else (0.62 if len(txt) >= 3 else 1.0))
                txt_color = (70, 255, 130) if conf >= 0.85 else (0, 220, 255)
                if (r, c) in conflict_set:
                    txt_color = (80, 80, 255)
                cv2.putText(
                    vis,
                    txt,
                    (x1 + max(2, int(step * 0.18)), y1 + int(step * 0.65)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    sc,
                    txt_color,
                    thick,
                    cv2.LINE_AA,
                )
                if step >= 38:
                    conf_pct = min(conf * 100.0, 99.9)
                    cv2.putText(
                        vis,
                        f"{conf_pct:.1f}%",
                        (x1 + 3, y2 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.28,
                        (215, 225, 240),
                        1,
                        cv2.LINE_AA,
                    )
    return vis


def encode_image_base64(bgr_img: np.ndarray, ext: str = ".jpg", quality: int = 88) -> str:
    """Encode an OpenCV BGR image as a Base64 string (without data-URI prefix)."""
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, bgr_img, params)
    if not ok:
        raise ValueError("Failed to encode image.")
    return base64.b64encode(buf.tobytes()).decode("ascii")
