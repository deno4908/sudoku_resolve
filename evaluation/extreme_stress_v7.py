"""
Brutal Real-World Extreme Stress Benchmark Suite for Model v7 vs v6 (120 Challenging Boards):
Tests end-to-end Board Detection + Cell Extraction + OCR + MAP Solver across 6 extreme domains
where standard OCR pipelines struggle:
  1. Ruled Notebook Paper (20 boards): horizontal blue/gray notebook lines crossing through digits + handwritten/pencil style
  2. Heavy Specular Glare + Diagonal Shadow (20 boards): extreme uneven lighting + faint low-contrast pencil digits
  3. Steep 32-42 deg Perspective Tilt + Defocus Blur (20 boards): phone camera photographed at steep angle + slight blur
  4. Handwritten / Cursive / Thin-UI Mixed Confusion Fonts (20 boards): italic/thin/handwriting fonts + uneven stroke thickness
  5. Dark Mode + Rainbow Neon Colored Digits + Pencil Marks (20 boards): colored clues + mini candidate notes in empty cells
  6. Multi-Size Extreme Grids (20 boards: 4x4, 6x6, 9x9, 12x12, 16x16 with blur/tilt/shadow)

Zero leakage: generated procedurally with deterministic seed=99007 using realistic OpenCV/PIL physics.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.board_detector import detect_and_warp_board, infer_box_dimensions
from core.cell_extractor import extract_nxn_cells
from core.digit_recognizer import CNNDigitRecognizer
from core.solver import solve_sudoku, solve_sudoku_map_repair
from evaluation.synthetic_boards import generate_nxn_puzzle


def _discover_system_fonts() -> list[str]:
    win_fonts = Path("C:/Windows/Fonts")
    candidates = [
        "arial.ttf", "calibri.ttf", "cambria.ttc", "comic.ttf", "consola.ttf",
        "georgia.ttf", "segoepr.ttf", "segoesc.ttf", "segoeui.ttf", "segoeuil.ttf",
        "times.ttf", "verdana.ttf", "inkfree.ttf", "mvboli.ttf", "gabriola.ttf",
    ]
    found = [str(win_fonts / f) for f in candidates if (win_fonts / f).exists()]
    return found


def _render_base_board(
    puzzle: list[list[int]],
    rng: np.random.Generator,
    fonts: list[str],
    dark: bool = False,
    colored: bool = False,
    ruled_lines: bool = False,
    pencil_notes: bool = False,
    faint_pencil: bool = False,
    board_px: int = 648,
) -> np.ndarray:
    n = len(puzzle)
    br, bc = infer_box_dimensions(n)
    cell_px = board_px // n
    board_px = cell_px * n
    pad = int(round(board_px * 0.14))
    full_w, full_h = board_px + 2 * pad, board_px + 2 * pad

    bg_col = (24, 26, 32) if dark else (244, 241, 234)
    img = Image.new("RGB", (full_w, full_h), bg_col)
    draw = ImageDraw.Draw(img)

    # Subtle paper texture or ruled blue notebook lines
    arr = np.array(img, dtype=np.float32)
    arr += rng.normal(0, 3.5, arr.shape)
    if ruled_lines:
        line_step = max(14, int(round(cell_px * float(rng.uniform(0.42, 0.62)))))
        y0 = int(rng.integers(0, line_step))
        blue_rgb = np.array([150, 185, 225], dtype=np.float32) if not dark else np.array([65, 85, 115], dtype=np.float32)
        for yy in range(y0, full_h, line_step):
            arr[yy : min(full_h, yy + 2), :] = 0.55 * arr[yy : min(full_h, yy + 2), :] + 0.45 * blue_rgb
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    line_col = (195, 200, 212) if dark else ((72, 70, 66) if faint_pencil else (38, 38, 42))
    # Draw grid lines (slight hand-drawn jitter if faint_pencil or ruled_lines)
    jitter_max = 2 if (faint_pencil or ruled_lines) else 0
    for i in range(n + 1):
        thick = 4 if (i == 0 or i == n or i % br == 0) else 2
        y = pad + i * cell_px
        x = pad + i * cell_px
        jy1 = int(rng.integers(-jitter_max, jitter_max + 1)) if jitter_max else 0
        jy2 = int(rng.integers(-jitter_max, jitter_max + 1)) if jitter_max else 0
        draw.line([(pad, y + jy1), (pad + board_px, y + jy2)], fill=line_col, width=thick)
        thick_v = 4 if (i == 0 or i == n or i % bc == 0) else 2
        jx1 = int(rng.integers(-jitter_max, jitter_max + 1)) if jitter_max else 0
        jx2 = int(rng.integers(-jitter_max, jitter_max + 1)) if jitter_max else 0
        draw.line([(x + jx1, pad), (x + jx2, pad + board_px)], fill=line_col, width=thick_v)

    font_path = fonts[int(rng.integers(0, len(fonts)))] if fonts else None
    font_sz = max(14, int(round(cell_px * (0.64 if n <= 9 else 0.52))))
    try:
        font = ImageFont.truetype(font_path, font_sz) if font_path else ImageFont.load_default()
        note_font = ImageFont.truetype(font_path, max(9, int(round(cell_px * 0.21)))) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
        note_font = ImageFont.load_default()

    palette = [
        (225, 50, 50), (35, 130, 235), (25, 175, 85), (235, 155, 25), (165, 65, 225)
    ] if not dark else [
        (255, 95, 95), (90, 185, 255), (85, 235, 145), (255, 210, 75), (210, 135, 255)
    ]

    for r in range(n):
        for c in range(n):
            val = puzzle[r][c]
            cx = pad + c * cell_px + cell_px // 2
            cy = pad + r * cell_px + cell_px // 2
            if val > 0:
                txt = str(val)
                if colored:
                    col = palette[int(rng.integers(0, len(palette)))]
                elif dark:
                    col = (232, 236, 242)
                elif faint_pencil:
                    g = int(rng.integers(78, 128))
                    col = (g, g, g)
                else:
                    col = (28, 30, 36)
                bbox = draw.textbbox((0, 0), txt, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                ox = int(rng.integers(-2, 3)) if (faint_pencil or ruled_lines) else 0
                oy = int(rng.integers(-2, 3)) if (faint_pencil or ruled_lines) else 0
                draw.text((cx - tw // 2 - bbox[0] + ox, cy - th // 2 - bbox[1] + oy), txt, fill=col, font=font)
            elif pencil_notes and n <= 9 and rng.random() < 0.22:
                # Realistic top-strip pencil-mark candidate notes ("2 3") in empty cell
                n1, n2 = int(rng.integers(1, 5)), int(rng.integers(5, 10))
                ncol = (150, 160, 175) if dark else (110, 115, 125)
                draw.text((pad + c * cell_px + 6, pad + r * cell_px + 3), f"{n1} {n2}", fill=ncol, font=note_font)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _apply_perspective_and_lighting(
    bgr: np.ndarray,
    rng: np.random.Generator,
    tilt_strength: float = 0.08,
    glare_shadow: bool = False,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    out = bgr.copy()

    if glare_shadow:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Strong diagonal shadow gradient + localized specular glare spot
        ang = float(rng.uniform(0, 2 * np.pi))
        grad = (xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)
        illum = np.clip(1.0 + float(rng.uniform(0.35, 0.55)) * grad, 0.42, 1.30)
        gx, gy = float(rng.uniform(0.2, 0.8)) * w, float(rng.uniform(0.2, 0.8)) * h
        rad = float(rng.uniform(0.18, 0.34)) * min(h, w)
        glare = float(rng.uniform(45, 95)) * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * rad * rad))
        out = np.clip(out.astype(np.float32) * illum[:, :, None] + glare[:, :, None], 0, 255).astype(np.uint8)

    if tilt_strength > 0.005:
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dx = w * tilt_strength
        dy = h * tilt_strength
        dst = np.array(
            [
                [rng.uniform(0.02 * w, dx), rng.uniform(0.02 * h, dy)],
                [w - 1 - rng.uniform(0.02 * w, dx), rng.uniform(0.02 * h, dy)],
                [w - 1 - rng.uniform(0.02 * w, dx), h - 1 - rng.uniform(0.02 * h, dy)],
                [rng.uniform(0.02 * w, dx), h - 1 - rng.uniform(0.02 * h, dy)],
            ],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(src, dst)
        border_col = tuple(int(v) for v in np.median(bgr[0, :], axis=0))
        out = cv2.warpPerspective(out, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=border_col)

    if blur_sigma > 0.15:
        out = cv2.GaussianBlur(out, (5, 5), sigmaX=blur_sigma)

    # Mild JPEG phone camera compression artifact
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(68, 90))])
    if ok:
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def build_extreme_stress_suite(n_per_domain: int = 20, seed: int = 99007) -> list[dict]:
    """Build 120 (6 x 20) deterministic extreme stress Sudoku board images with ground truth."""
    rng = np.random.default_rng(seed)
    fonts = _discover_system_fonts()
    hw_fonts = [f for f in fonts if any(k in f.lower() for k in ("inkfree", "segoepr", "segoesc", "mvboli", "comic", "gabriola"))]
    thin_fonts = [f for f in fonts if any(k in f.lower() for k in ("segoeuil", "calibri", "segoeui", "arial", "times", "georgia"))]
    suite: list[dict] = []

    for idx in range(n_per_domain):
        # Domain 1: Ruled Notebook Paper + Faint Pencil
        puz, _ = generate_nxn_puzzle(9, empty_ratio=0.52, seed=1000 + idx)
        img = _render_base_board(puz, rng, hw_fonts or fonts, ruled_lines=True, faint_pencil=True)
        img = _apply_perspective_and_lighting(img, rng, tilt_strength=0.06, glare_shadow=False, blur_sigma=0.55)
        suite.append({"domain": "ruled_notebook_pencil", "grid_size": 9, "puzzle": puz, "bgr": img})

        # Domain 2: Heavy Specular Glare + Cast Shadow + Faint Ink
        puz, _ = generate_nxn_puzzle(9, empty_ratio=0.52, seed=2000 + idx)
        img = _render_base_board(puz, rng, fonts, faint_pencil=True)
        img = _apply_perspective_and_lighting(img, rng, tilt_strength=0.07, glare_shadow=True, blur_sigma=0.65)
        suite.append({"domain": "heavy_glare_shadow", "grid_size": 9, "puzzle": puz, "bgr": img})

        # Domain 3: Steep Perspective Tilt + Camera Defocus Blur
        puz, _ = generate_nxn_puzzle(9, empty_ratio=0.50, seed=3000 + idx)
        img = _render_base_board(puz, rng, thin_fonts or fonts)
        img = _apply_perspective_and_lighting(img, rng, tilt_strength=0.14, glare_shadow=True, blur_sigma=1.15)
        suite.append({"domain": "steep_tilt_blur", "grid_size": 9, "puzzle": puz, "bgr": img})

        # Domain 4: Cursive / Handwriting / Thin-UI Mixed Fonts
        puz, _ = generate_nxn_puzzle(9, empty_ratio=0.52, seed=4000 + idx)
        img = _render_base_board(puz, rng, hw_fonts or fonts, faint_pencil=(idx % 2 == 0))
        img = _apply_perspective_and_lighting(img, rng, tilt_strength=0.08, glare_shadow=(idx % 2 == 1), blur_sigma=0.70)
        suite.append({"domain": "handwriting_thin_fonts", "grid_size": 9, "puzzle": puz, "bgr": img})

        # Domain 5: Dark Mode + Rainbow Neon Colored Digits + Pencil-Mark Candidate Notes
        puz, _ = generate_nxn_puzzle(9, empty_ratio=0.52, seed=5000 + idx)
        img = _render_base_board(puz, rng, fonts, dark=True, colored=True, pencil_notes=True)
        img = _apply_perspective_and_lighting(img, rng, tilt_strength=0.06, glare_shadow=False, blur_sigma=0.45)
        suite.append({"domain": "dark_neon_pencil_notes", "grid_size": 9, "puzzle": puz, "bgr": img})

        # Domain 6: Multi-Size Extreme (4x4, 6x6, 9x9, 12x12, 16x16)
        sz = [4, 6, 9, 12, 16][idx % 5]
        puz, _ = generate_nxn_puzzle(sz, empty_ratio=0.42 if sz <= 9 else 0.30, seed=6000 + idx)
        bpx = 648 if sz <= 9 else (768 if sz == 12 else 960)
        img = _render_base_board(puz, rng, thin_fonts or fonts, dark=(idx % 3 == 0), colored=(idx % 2 == 0), board_px=bpx)
        img = _apply_perspective_and_lighting(img, rng, tilt_strength=0.07, glare_shadow=(idx % 2 == 1), blur_sigma=0.50)
        suite.append({"domain": "multi_size_extreme", "grid_size": sz, "puzzle": puz, "bgr": img})

    return suite


def evaluate_stress_suite(
    rec: CNNDigitRecognizer,
    suite: list[dict],
    use_map_repair: bool = True,
) -> dict:
    """Evaluate a recognizer end-to-end on the 120-board extreme stress suite."""
    total = len(suite)
    solved_exact = 0
    solved_any = 0
    clues_ok = 0
    clues_tot = 0
    map_saved = 0
    by_domain: dict[str, dict] = {}

    for item in suite:
        dom = item["domain"]
        dstat = by_domain.setdefault(dom, {"boards": 0, "solved": 0, "clues_ok": 0, "clues_tot": 0, "map_saved": 0})
        dstat["boards"] += 1
        gt = item["puzzle"]
        n = item["grid_size"]
        c_tot = sum(1 for r in range(n) for c in range(n) if gt[r][c] > 0)
        clues_tot += c_tot
        dstat["clues_tot"] += c_tot

        det = detect_and_warp_board(item["bgr"], forced_grid_size=n)
        if not det.found or det.warped_bgr is None:
            continue
        cells, _ = extract_nxn_cells(det.warped_bgr, grid_size=n, patch_size=rec.patch_size)
        board = [[0] * n for _ in range(n)]
        flat_patches: list[np.ndarray] = []
        spans: list[tuple[int, int, int, int]] = []
        for cell in cells:
            if not cell.is_empty and cell.digit_patches:
                s = len(flat_patches)
                flat_patches.extend(cell.digit_patches)
                spans.append((cell.row, cell.col, s, len(flat_patches)))

        cell_probs: dict[tuple[int, int], np.ndarray] = {}
        if flat_patches:
            arr = np.stack(flat_patches, axis=0)
            probs = rec.predict_proba_batch(arr, allow_zero=(n >= 10))
            preds = np.argmax(probs, axis=1).tolist()
            confs = [float(probs[i, p]) for i, p in enumerate(preds)]
            for r, c, s, e in spans:
                if n <= 9 and (e - s) == 1:
                    cell_probs[(r, c)] = probs[s]
                digs = [int(p) for p, cf in zip(preds[s:e], confs[s:e]) if p != rec.noise_class and cf >= 0.35 and 0 <= p <= 9]
                if not digs:
                    continue
                while len(digs) > 1 and digs[0] == 0:
                    digs.pop(0)
                val = 0
                for d in digs:
                    val = val * 10 + d
                if 1 <= val <= n:
                    board[r][c] = val

        if use_map_repair and n <= 9 and cell_probs:
            board, sres, reps = solve_sudoku_map_repair(board, cell_probs=cell_probs, noise_class=rec.noise_class, box_rows=det.box_rows, box_cols=det.box_cols)
            if reps:
                map_saved += 1
                dstat["map_saved"] += 1
        else:
            sres = solve_sudoku(board, box_rows=det.box_rows, box_cols=det.box_cols, timeout_sec=1.5)

        c_ok = sum(1 for r in range(n) for c in range(n) if gt[r][c] > 0 and board[r][c] == gt[r][c])
        clues_ok += c_ok
        dstat["clues_ok"] += c_ok
        if sres.solved:
            solved_any += 1
            dstat["solved"] += 1
            if c_ok == c_tot:
                solved_exact += 1

    for dom, ds in by_domain.items():
        ds["solve_pct"] = round(ds["solved"] / max(ds["boards"], 1) * 100.0, 2)
        ds["clue_pct"] = round(ds["clues_ok"] / max(ds["clues_tot"], 1) * 100.0, 2)

    return {
        "boards_total": total,
        "boards_solved": solved_any,
        "boards_exact_solved": solved_exact,
        "boards_failed": total - solved_any,
        "solve_rate_pct": round(solved_any / max(total, 1) * 100.0, 2),
        "clues_ok": clues_ok,
        "clues_total": clues_tot,
        "clue_errors": clues_tot - clues_ok,
        "clue_acc_pct": round(clues_ok / max(clues_tot, 1) * 100.0, 3),
        "map_saved_boards": map_saved,
        "by_domain": by_domain,
    }


if __name__ == "__main__":
    suite = build_extreme_stress_suite(n_per_domain=20)
    print(f"Built {len(suite)} extreme stress boards across 6 domains.")
    rec = CNNDigitRecognizer(ROOT / "saved_models/digit_cnn.pt")
    r_raw = evaluate_stress_suite(rec, suite, use_map_repair=False)
    r_map = evaluate_stress_suite(rec, suite, use_map_repair=True)
    print("Current model (no MAP):", {k: v for k, v in r_raw.items() if k != "by_domain"})
    print("Current model (+ MAP) :", {k: v for k, v in r_map.items() if k != "by_domain"})
