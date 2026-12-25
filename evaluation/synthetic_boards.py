"""
Universal N x N & Colored-Digit Synthetic Sudoku Test Generator:
Supports ANY N x N Sudoku (3x3, 4x4, 6x6, 9x9, 12x12, 16x16, 25x25... up to 100x100),
diverse fonts, rainbow colored digits on colored backgrounds, Dark Mode, perspective tilt, shadows, and blur/noise.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.board_detector import infer_box_dimensions
from core.solver import solve_sudoku

# 10 verified, uniquely solvable 9x9 Sudoku puzzles
SAMPLE_PUZZLES: list[list[list[int]]] = [
    [
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],
        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],
        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9],
    ],
    [
        [0, 0, 0, 2, 6, 0, 7, 0, 1],
        [6, 8, 0, 0, 7, 0, 0, 9, 0],
        [1, 9, 0, 0, 0, 4, 5, 0, 0],
        [8, 2, 0, 1, 0, 0, 0, 4, 0],
        [0, 0, 4, 6, 0, 2, 9, 0, 0],
        [0, 5, 0, 0, 0, 3, 0, 2, 8],
        [0, 0, 9, 3, 0, 0, 0, 7, 4],
        [0, 4, 0, 0, 5, 0, 0, 3, 6],
        [7, 0, 3, 0, 1, 8, 0, 0, 0],
    ],
    [
        [0, 2, 0, 6, 0, 8, 0, 0, 0],
        [5, 8, 0, 0, 0, 9, 7, 0, 0],
        [0, 0, 0, 0, 4, 0, 0, 0, 0],
        [3, 7, 0, 0, 0, 0, 5, 0, 0],
        [6, 0, 0, 0, 0, 0, 0, 0, 4],
        [0, 0, 8, 0, 0, 0, 0, 1, 3],
        [0, 0, 0, 0, 2, 0, 0, 0, 0],
        [0, 0, 9, 8, 0, 0, 0, 3, 6],
        [0, 0, 0, 3, 0, 6, 0, 9, 0],
    ],
    [
        [2, 0, 0, 3, 0, 0, 0, 0, 0],
        [8, 0, 4, 0, 6, 2, 0, 0, 3],
        [0, 1, 3, 8, 0, 0, 2, 0, 0],
        [0, 0, 0, 0, 2, 0, 3, 9, 0],
        [5, 0, 7, 0, 0, 0, 6, 2, 1],
        [0, 3, 2, 0, 0, 6, 0, 0, 0],
        [0, 2, 0, 0, 0, 9, 1, 4, 0],
        [6, 0, 1, 2, 5, 0, 8, 0, 9],
        [0, 0, 0, 0, 0, 1, 0, 0, 2],
    ],
    [
        [0, 0, 5, 3, 0, 0, 0, 0, 0],
        [8, 0, 0, 0, 0, 0, 0, 2, 0],
        [0, 7, 0, 0, 1, 0, 5, 0, 0],
        [4, 0, 0, 0, 0, 5, 3, 0, 0],
        [0, 1, 0, 0, 7, 0, 0, 0, 6],
        [0, 0, 3, 2, 0, 0, 0, 8, 0],
        [0, 6, 0, 5, 0, 0, 0, 0, 9],
        [0, 0, 4, 0, 0, 0, 0, 3, 0],
        [0, 0, 0, 0, 0, 9, 7, 0, 0],
    ],
    [
        [1, 0, 0, 4, 8, 9, 0, 0, 6],
        [7, 3, 0, 0, 0, 0, 0, 4, 0],
        [0, 0, 0, 0, 0, 1, 2, 9, 5],
        [0, 0, 7, 1, 2, 0, 6, 0, 0],
        [5, 0, 0, 7, 0, 3, 0, 0, 8],
        [0, 0, 6, 0, 9, 5, 7, 0, 0],
        [9, 1, 4, 6, 0, 0, 0, 0, 0],
        [0, 2, 0, 0, 0, 0, 0, 3, 7],
        [8, 0, 0, 5, 1, 2, 0, 0, 4],
    ],
    [
        [0, 0, 0, 6, 0, 0, 4, 0, 0],
        [7, 0, 0, 0, 0, 3, 6, 0, 0],
        [0, 0, 0, 0, 9, 1, 0, 8, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 5, 0, 1, 8, 0, 0, 0, 3],
        [0, 0, 0, 3, 0, 6, 0, 4, 5],
        [0, 4, 0, 2, 0, 0, 0, 6, 0],
        [9, 0, 3, 0, 0, 0, 0, 0, 0],
        [0, 2, 0, 0, 0, 0, 1, 0, 0],
    ],
    [
        [4, 0, 0, 0, 0, 0, 8, 0, 5],
        [0, 3, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 7, 0, 0, 0, 0, 0],
        [0, 2, 0, 0, 0, 0, 0, 6, 0],
        [0, 0, 0, 0, 8, 0, 4, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 6, 0, 3, 0, 7, 0],
        [5, 0, 0, 2, 0, 0, 0, 0, 0],
        [1, 0, 4, 0, 0, 0, 0, 0, 0],
    ],
    [
        [0, 0, 3, 0, 2, 0, 6, 0, 0],
        [9, 0, 0, 3, 0, 5, 0, 0, 1],
        [0, 0, 1, 8, 0, 6, 4, 0, 0],
        [0, 0, 8, 1, 0, 2, 9, 0, 0],
        [7, 0, 0, 0, 0, 0, 0, 0, 8],
        [0, 0, 6, 7, 0, 8, 2, 0, 0],
        [0, 0, 2, 6, 0, 9, 5, 0, 0],
        [8, 0, 0, 2, 0, 3, 0, 0, 9],
        [0, 0, 5, 0, 1, 0, 3, 0, 0],
    ],
    [
        [0, 6, 0, 1, 0, 4, 0, 5, 0],
        [0, 0, 8, 3, 0, 5, 6, 0, 0],
        [2, 0, 0, 0, 0, 0, 0, 0, 1],
        [8, 0, 0, 4, 0, 7, 0, 0, 6],
        [0, 0, 6, 0, 0, 0, 3, 0, 0],
        [7, 0, 0, 9, 0, 1, 0, 0, 4],
        [5, 0, 0, 0, 0, 0, 0, 0, 2],
        [0, 0, 7, 2, 0, 6, 9, 0, 0],
        [0, 4, 0, 5, 0, 8, 0, 7, 0],
    ],
]

TEST_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\verdana.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\comic.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\BOOKOSB.TTF",
    r"C:\Windows\Fonts\BarlowCondensed-Bold.ttf",
]

# Vivid rainbow colors (RGB) to test colored digit recognition on white/colored/dark backgrounds
RAINBOW_DIGIT_COLORS = [
    (220, 38, 38),   # Red
    (234, 88, 12),   # Orange
    (217, 170, 0),   # Golden Yellow (hardest for naive grayscale!)
    (22, 163, 74),   # Green
    (14, 165, 233),  # Sky Blue
    (37, 99, 235),   # Royal Blue
    (147, 51, 234),  # Purple
    (219, 39, 119),  # Magenta / Pink
    (13, 148, 136),  # Teal
]


@dataclass
class SyntheticTestCase:
    name: str
    scenario: str
    grid_size: int
    image_bgr: np.ndarray
    puzzle: list[list[int]]
    solution: list[list[int]]


def _pick_font(size: int, idx: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    avail = [p for p in TEST_FONT_CANDIDATES if os.path.exists(p)]
    if avail:
        try:
            return ImageFont.truetype(avail[idx % len(avail)], size=max(9, size))
        except OSError:
            pass
    return ImageFont.load_default()


def generate_nxn_puzzle(
    grid_size: int,
    empty_ratio: float = 0.40,
    seed: int = 42,
) -> tuple[list[list[int]], list[list[int]]]:
    """Generate a guaranteed-valid N x N Sudoku solution & puzzle (works for 3x3 .. 100x100)."""
    rng = np.random.default_rng(seed)
    n = int(grid_size)
    box_r, box_c = infer_box_dimensions(n)

    # Canonical valid Sudoku latin-block construction
    base = [[((r % box_r) * box_c + (r // box_r) + c) % n + 1 for c in range(n)] for r in range(n)]

    # Permute digits 1..N
    perm = rng.permutation(n) + 1
    sol = [[int(perm[base[r][c] - 1]) for c in range(n)] for r in range(n)]

    # Permute rows within bands and columns within stacks
    row_order: list[int] = []
    for br in range(0, n, box_r):
        band = list(range(br, br + box_r))
        rng.shuffle(band)
        row_order.extend(band)
    col_order: list[int] = []
    for bc in range(0, n, box_c):
        stack = list(range(bc, bc + box_c))
        rng.shuffle(stack)
        col_order.extend(stack)

    sol = [[sol[r][c] for c in col_order] for r in row_order]

    # Mask cells cleanly to form a puzzle
    puzzle = [row[:] for row in sol]
    all_coords = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(all_coords)
    n_remove = int(round(len(all_coords) * empty_ratio))
    for r, c in all_coords[:n_remove]:
        puzzle[r][c] = 0

    return puzzle, sol


def render_clean_board(
    puzzle: list[list[int]],
    board_px: int | None = None,
    dark_mode: bool = False,
    font_idx: int = 0,
    highlight_cell: tuple[int, int] | None = None,
    colored_digits: bool = False,
    colored_cells: bool = False,
) -> np.ndarray:
    """Render any N x N Sudoku grid (light, dark, colored digits, or pastel colored cells)."""
    n = len(puzzle)
    box_r, box_c = infer_box_dimensions(n)
    if board_px is None:
        if n <= 6:
            board_px = n * 80
        elif n <= 9:
            board_px = 540
        elif n <= 16:
            board_px = n * 56
        elif n <= 25:
            board_px = n * 44
        else:
            board_px = n * 34

    bg = (28, 32, 42) if dark_mode else (248, 250, 252)
    fg = (235, 242, 255) if dark_mode else (24, 30, 42)
    thin_line = (88, 96, 118) if dark_mode else (155, 165, 182)
    thick_line = (210, 220, 238) if dark_mode else (25, 32, 45)
    hi_row_col = (44, 54, 74) if dark_mode else (224, 238, 252)
    hi_cell = (56, 82, 122) if dark_mode else (194, 222, 252)

    img = Image.new("RGB", (board_px, board_px), bg)
    draw = ImageDraw.Draw(img)
    cell = board_px / float(n)

    # Optional colorful pastel boxes (like colored kids/rainbow Sudoku!)
    if colored_cells:
        pastel_light = [(254, 243, 199), (219, 234, 254), (220, 252, 231), (252, 231, 243), (237, 233, 254)]
        pastel_dark = [(45, 36, 58), (28, 46, 62), (28, 52, 44), (56, 34, 46), (48, 44, 30)]
        pal = pastel_dark if dark_mode else pastel_light
        for r in range(n):
            for c in range(n):
                b_idx = ((r // box_r) * (n // box_c) + (c // box_c)) % len(pal)
                draw.rectangle([c * cell, r * cell, (c + 1) * cell, (r + 1) * cell], fill=pal[b_idx])

    if highlight_cell is not None:
        hr, hc = highlight_cell
        for r in range(n):
            for c in range(n):
                if r == hr or c == hc:
                    draw.rectangle([c * cell, r * cell, (c + 1) * cell, (r + 1) * cell], fill=hi_row_col)
        draw.rectangle([hc * cell, hr * cell, (hc + 1) * cell, (hr + 1) * cell], fill=hi_cell)

    # Grid lines
    thin_w = 1 if cell < 42 else 2
    thick_w = 3 if cell < 42 else 4
    for i in range(n + 1):
        pos = int(round(i * cell))
        if i == n:
            pos = board_px - max(1, thick_w // 2)
        is_br = (i % box_r == 0)
        is_bc = (i % box_c == 0)
        draw.line([(pos, 0), (pos, board_px)], fill=thick_line if is_bc else thin_line, width=thick_w if is_bc else thin_w)
        draw.line([(0, pos), (board_px, pos)], fill=thick_line if is_br else thin_line, width=thick_w if is_br else thin_w)

    # Digits (1-digit, 2-digit, or 3-digit dynamically scaled)
    fonts = {
        1: _pick_font(int(round(cell * 0.64)), font_idx),
        2: _pick_font(int(round(cell * 0.50)), font_idx),
        3: _pick_font(int(round(cell * 0.37)), font_idx),
    }

    for r in range(n):
        for c in range(n):
            val = puzzle[r][c]
            if val == 0:
                continue
            txt = str(val)
            font = fonts[min(len(txt), 3)]
            cx = (c + 0.5) * cell
            cy = (r + 0.5) * cell
            bbox = draw.textbbox((0, 0), txt, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            color = RAINBOW_DIGIT_COLORS[(val - 1) % len(RAINBOW_DIGIT_COLORS)] if colored_digits else fg
            draw.text((cx - tw / 2.0 - bbox[0], cy - th / 2.0 - bbox[1]), txt, fill=color, font=font)

    return cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def _compose_phone_screenshot(board_bgr: np.ndarray, dark_mode: bool) -> np.ndarray:
    W, H = 720, 1280
    bg_color = (18, 20, 28) if dark_mode else (240, 243, 248)
    text_color = (225, 232, 245) if dark_mode else (35, 42, 58)
    btn_color = (38, 43, 56) if dark_mode else (255, 255, 255)
    canvas = np.full((H, W, 3), bg_color, dtype=np.uint8)

    cv2.putText(canvas, "SUDOKU UNIVERSAL", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, text_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Mistakes: 0/3   04:21", (40, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (130, 145, 170), 2, cv2.LINE_AA)

    b_size = 648
    board_rs = cv2.resize(board_bgr, (b_size, b_size), interpolation=cv2.INTER_AREA)
    x0, y0 = (W - b_size) // 2, 230
    canvas[y0 : y0 + b_size, x0 : x0 + b_size] = board_rs

    ky, bw, gap = 960, 64, 10
    start_x = (W - (9 * bw + 8 * gap)) // 2
    for d in range(1, 10):
        bx = start_x + (d - 1) * (bw + gap)
        cv2.rectangle(canvas, (bx, ky), (bx + bw, ky + 90), btn_color, -1)
        cv2.rectangle(canvas, (bx, ky), (bx + bw, ky + 90), (110, 120, 140), 1)
        cv2.putText(canvas, str(d), (bx + 20, ky + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, text_color, 2, cv2.LINE_AA)
    return canvas


def _compose_perspective_photo(
    board_bgr: np.ndarray,
    rng: np.random.Generator,
    tilt_strength: float = 1.0,
    add_shadow: bool = False,
    add_blur_noise: bool = False,
) -> np.ndarray:
    W, H = 960, 800
    base_tone = rng.integers(95, 165, size=(3,), dtype=np.int32)
    bg = np.clip(np.full((H, W, 3), base_tone, dtype=np.float32) + rng.normal(0, 8.0, size=(H, W, 1)), 30, 230).astype(np.uint8)

    pad = 45
    paper = cv2.copyMakeBorder(board_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(246, 246, 244))
    ph, pw = paper.shape[:2]
    src_pts = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)

    margin_x, margin_y = 140, 80
    dx, dy = 55.0 * tilt_strength, 45.0 * tilt_strength
    dst_pts = np.array(
        [
            [margin_x + rng.uniform(0, dx), margin_y + rng.uniform(0, dy)],
            [W - margin_x - rng.uniform(0, dx), margin_y + rng.uniform(0, dy)],
            [W - margin_x - rng.uniform(0, dx * 0.7), H - margin_y - rng.uniform(0, dy)],
            [margin_x + rng.uniform(0, dx * 0.7), H - margin_y - rng.uniform(0, dy)],
        ],
        dtype=np.float32,
    )

    m = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_paper = cv2.warpPerspective(paper, m, (W, H), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, dtype=np.uint8), m, (W, H))

    out = bg.copy()
    out[mask > 128] = warped_paper[mask > 128]

    if add_shadow:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        grad = 0.55 + 0.50 * (xx / W) * 0.7 + 0.25 * (yy / H)
        grad[(xx * 0.75 + yy * 0.65) > (W * 0.58)] *= 0.62
        grad = cv2.GaussianBlur(grad, (61, 61), 0)
        out = np.clip(out.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)

    if add_blur_noise:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=0.9)
        out = np.clip(out.astype(np.float32) + rng.normal(0, 7.5, size=out.shape), 0, 255).astype(np.uint8)
    return out


def wrap_board_with_margin(board_bgr: np.ndarray, pad: int = 40, bg_bgr: tuple[int, int, int] = (232, 236, 242)) -> np.ndarray:
    """Wrap any N x N board cleanly on a contrasting page margin for detection testing."""
    return cv2.copyMakeBorder(board_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg_bgr)


def generate_benchmark_suite(seed: int = 123) -> list[SyntheticTestCase]:
    """Generate 60 9x9 test cases across 6 scenarios (including Rainbow Colored Digits on Pastel Cells)."""
    rng = np.random.default_rng(seed)
    cases: list[SyntheticTestCase] = []

    solutions = []
    for p in SAMPLE_PUZZLES:
        res = solve_sudoku(p)
        assert res.solved and res.board is not None
        solutions.append(res.board)

    scenarios = [
        "light_screenshot",
        "dark_screenshot",
        "colored_rainbow",
        "perspective_tilt",
        "shadow_lowlight",
        "blur_noise",
    ]

    for sc in scenarios:
        for idx, (puzzle, sol) in enumerate(zip(SAMPLE_PUZZLES, solutions)):
            if sc == "light_screenshot":
                board = render_clean_board(puzzle, dark_mode=False, font_idx=idx, highlight_cell=(idx % 9, (idx * 3) % 9))
                img = _compose_phone_screenshot(board, dark_mode=False)
            elif sc == "dark_screenshot":
                board = render_clean_board(puzzle, dark_mode=True, font_idx=idx, highlight_cell=((idx * 2) % 9, idx % 9))
                img = _compose_phone_screenshot(board, dark_mode=True)
            elif sc == "colored_rainbow":
                board = render_clean_board(puzzle, dark_mode=(idx % 3 == 0), font_idx=idx, colored_digits=True, colored_cells=True)
                img = _compose_perspective_photo(board, rng, tilt_strength=0.65)
            elif sc == "perspective_tilt":
                board = render_clean_board(puzzle, dark_mode=False, font_idx=idx)
                img = _compose_perspective_photo(board, rng, tilt_strength=1.15)
            elif sc == "shadow_lowlight":
                board = render_clean_board(puzzle, dark_mode=False, font_idx=idx)
                img = _compose_perspective_photo(board, rng, tilt_strength=0.75, add_shadow=True)
            else:
                board = render_clean_board(puzzle, dark_mode=False, font_idx=idx)
                img = _compose_perspective_photo(board, rng, tilt_strength=0.80, add_blur_noise=True)

            cases.append(
                SyntheticTestCase(
                    name=f"{sc}_{idx+1:02d}",
                    scenario=sc,
                    grid_size=9,
                    image_bgr=img,
                    puzzle=puzzle,
                    solution=sol,
                )
            )
    return cases


def generate_multi_size_cases(seed: int = 321) -> list[SyntheticTestCase]:
    """Generate realistic end-to-end test boards across diverse grid sizes: 3x3, 4x4, 6x6, 12x12, 16x16, 25x25."""
    specs = [
        (3, 0.35, False, True),
        (4, 0.45, False, True),
        (6, 0.45, True, False),
        (12, 0.30, False, True),
        (16, 0.25, False, False),
        (25, 0.18, False, False),
    ]
    out: list[SyntheticTestCase] = []
    for idx, (n, empty_ratio, dark, colored) in enumerate(specs):
        puzzle, sol = generate_nxn_puzzle(n, empty_ratio=empty_ratio, seed=seed + n)
        board = render_clean_board(puzzle, dark_mode=dark, font_idx=idx, colored_digits=colored, colored_cells=colored)
        bg = (16, 20, 28) if dark else (225, 230, 238)
        img = wrap_board_with_margin(board, pad=50, bg_bgr=bg)
        out.append(
            SyntheticTestCase(
                name=f"grid_{n}x{n}",
                scenario=f"{n}x{n}",
                grid_size=n,
                image_bgr=img,
                puzzle=puzzle,
                solution=sol,
            )
        )
    return out
