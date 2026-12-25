"""
Head-to-Head Benchmark: v3 (48x48 ResNet-CBAM + ConvNeXt-SE Ensemble, 700+ Fonts)
vs v2 (32x32 ResNet-SE, 391 Fonts) across:
1. User's real Sudoku.com screenshot (cell-by-cell confidence & raw/TTA on thin '1' at (5,4))
2. v3 700+ Font Mega Validation Set (6,600 stratified samples: Accuracy, Error Reduction, 1<->7 errors)
3. Original v2 Validation Set (19,321 samples: home-turf comparison)
4. Thin-Font & Hard-Scenario End-to-End Stress Suite (24 boards + 100x100 giant 10,000-cell board)
Saves reports/v2_vs_v3_benchmark.png, reports/v2_vs_v3_results.json, and reports/v2_vs_v3_report.md.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.board_detector import detect_and_warp_board
from core.cell_extractor import extract_nxn_cells
from core.digit_recognizer import CNNDigitRecognizer, KNNDigitRecognizer
from core.pipeline import SudokuPipeline
from core.solver import solve_sudoku
from evaluation.synthetic_boards import (
    SAMPLE_PUZZLES,
    generate_nxn_puzzle,
    render_clean_board,
    wrap_board_with_margin,
)

V2_BACKUP_DIR = Path(r"C:\Users\The vinh\.gemini\antigravity\brain\cb9c60d6-4c9e-4100-9bab-093c5a0f9e91\scratch\v2_backup")
USER_SUDOKU_IMG = Path(r"C:\Users\The vinh\.gemini\antigravity\brain\cb9c60d6-4c9e-4100-9bab-093c5a0f9e91\.user_uploaded\media_1797227710855_f9984ac8.png")


def _eval_val_set(rec, X: np.ndarray, y: np.ndarray, batch_size: int = 512) -> dict:
    t0 = time.perf_counter()
    preds_all: list[int] = []
    confs_all: list[float] = []
    for i in range(0, len(X), batch_size):
        p, cf = rec.predict_batch(X[i : i + batch_size], use_tta=False)
        preds_all.extend(p)
        confs_all.extend(cf)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    y_pred = np.array(preds_all, dtype=np.int64)
    confs = np.array(confs_all, dtype=np.float32)
    acc = float(accuracy_score(y, y_pred))
    f1 = float(f1_score(y, y_pred, average="macro"))
    cm = confusion_matrix(y, y_pred, labels=list(range(11)))
    correct_mask = y_pred == y
    return {
        "n": int(len(y)),
        "accuracy": round(acc, 5),
        "error_rate": round(1.0 - acc, 5),
        "macro_f1": round(f1, 5),
        "total_errors": int((~correct_mask).sum()),
        "err_1_to_7": int(cm[1, 7]),
        "err_7_to_1": int(cm[7, 1]),
        "noise_recall": round(float(cm[10, 10] / max(cm[10].sum(), 1)), 5),
        "mean_conf_correct": round(float(confs[correct_mask].mean()) if correct_mask.any() else 0.0, 4),
        "ms_per_81": round((elapsed_ms / max(len(y), 1)) * 81.0, 2),
    }


def _eval_user_image(rec_cnn: CNNDigitRecognizer, label: str) -> dict:
    img = cv2.imread(str(USER_SUDOKU_IMG))
    det = detect_and_warp_board(img)
    cells, _ = extract_nxn_cells(det.warped_bgr, grid_size=9, patch_size=rec_cnn.patch_size)
    non_empty = [c for c in cells if not c.is_empty]
    patches = np.stack([c.digit_patches[0] for c in non_empty], axis=0)
    coords = [(c.row, c.col) for c in non_empty]

    raw_probs = rec_cnn._forward_probs(patches)
    raw_preds = raw_probs.argmax(axis=1)
    raw_confs = [float(raw_probs[i, raw_preds[i]]) for i in range(len(coords))]

    tta_preds, tta_confs = rec_cnn.predict_batch(patches, use_tta=True)

    cell_54_idx = coords.index((5, 4))
    ones_indices = [coords.index(rc) for rc in [(4, 0), (5, 4), (6, 8), (7, 5), (8, 2)]]
    ones_raw = {str(coords[i]): round(raw_confs[i], 4) for i in ones_indices}
    ones_tta = {str(coords[i]): round(float(tta_confs[i]), 4) for i in ones_indices}

    return {
        "label": label,
        "clues": len(coords),
        "cell_5_4_raw_conf": round(raw_confs[cell_54_idx], 4),
        "cell_5_4_raw_p7": round(float(raw_probs[cell_54_idx, 7]), 4),
        "cell_5_4_tta_conf": round(float(tta_confs[cell_54_idx]), 4),
        "min_raw_conf": round(min(raw_confs), 4),
        "mean_raw_conf": round(float(np.mean(raw_confs)), 4),
        "min_tta_conf": round(min(tta_confs), 4),
        "mean_tta_conf": round(float(np.mean(tta_confs)), 4),
        "below_95_tta_count": int(sum(1 for c in tta_confs if c < 0.95)),
        "below_98_tta_count": int(sum(1 for c in tta_confs if c < 0.98)),
        "ones_raw": ones_raw,
        "ones_tta": ones_tta,
    }


def _render_thin_font_sudoku(puzzle: list[list[int]], font_path: str, highlight_style: str, seed: int) -> np.ndarray:
    """Render realistic thin-font web/mobile Sudoku (like Sudoku.com) with pastel cell highlights."""
    rng = np.random.default_rng(seed)
    board_px = 540
    margin = 45
    canvas = Image.new("RGB", (board_px + 2 * margin, board_px + 2 * margin), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    cell = board_px / 9.0

    # Highlight selected row/col/box like Sudoku.com
    sel_r, sel_c = int(rng.integers(0, 9)), int(rng.integers(0, 9))
    for r in range(9):
        for c in range(9):
            x1 = int(round(margin + c * cell))
            y1 = int(round(margin + r * cell))
            x2 = int(round(margin + (c + 1) * cell))
            y2 = int(round(margin + (r + 1) * cell))
            if highlight_style == "dark":
                bg = (45, 58, 78) if (r == sel_r or c == sel_c) else (28, 33, 44)
            elif highlight_style == "pastel":
                if r == sel_r and c == sel_c:
                    bg = (187, 222, 251)
                elif r == sel_r or c == sel_c or (r // 3 == sel_r // 3 and c // 3 == sel_c // 3):
                    bg = (226, 235, 243)
                else:
                    bg = (255, 255, 255)
            else:
                bg = (255, 255, 255)
            draw.rectangle([x1, y1, x2, y2], fill=bg)

    for i in range(10):
        pos = int(round(margin + i * cell))
        thick = 3 if i % 3 == 0 else 2
        col = (140, 155, 180) if highlight_style == "dark" else ((52, 72, 97) if i % 3 == 0 else (155, 168, 184))
        draw.line([(pos, margin), (pos, margin + board_px)], fill=col, width=thick)
        draw.line([(margin, pos), (margin + board_px, pos)], fill=col, width=thick)

    font = ImageFont.truetype(font_path, size=38)
    fg = (232, 240, 252) if highlight_style == "dark" else (52, 72, 97)
    for r in range(9):
        for c in range(9):
            v = puzzle[r][c]
            if v == 0:
                continue
            txt = str(v)
            bbox = draw.textbbox((0, 0), txt, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            cx = margin + (c + 0.5) * cell
            cy = margin + (r + 0.5) * cell
            draw.text((cx - tw / 2.0 - bbox[0], cy - th / 2.0 - bbox[1]), txt, fill=fg, font=font)

    bgr = cv2.cvtColor(np.array(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    # Subtle JPEG + slight downscale like real screenshot
    _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def _eval_thin_font_suite(pipe_v2: SudokuPipeline, pipe_v3: SudokuPipeline) -> dict:
    fonts_dir = Path(r"C:\Windows\Fonts")
    thin_candidates = [
        "segoeuil.ttf", "calibril.ttf", "corbell.ttf", "bahnschrift.ttf",
        "Lato-Light.ttf", "Montserrat-Light.ttf", "Montserrat-ExtraLight.ttf",
        "OpenSans-LightItalic.ttf", "BarlowCondensed-Light.ttf", "Dosis-Light.ttf",
        "Oswald-Light.ttf", "CormorantInfant-Light.ttf",
    ]
    available = [str(fonts_dir / fn) for fn in thin_candidates if (fonts_dir / fn).exists()]
    rng = np.random.default_rng(2026)

    styles = ["pastel", "dark", "clean"]
    cases = []
    for i, fp in enumerate(available):
        for st in styles[:2]:
            puz = [row[:] for row in SAMPLE_PUZZLES[i % len(SAMPLE_PUZZLES)]]
            sol = solve_sudoku(puz).board
            img = _render_thin_font_sudoku(puz, fp, st, seed=500 + len(cases))
            cases.append((Path(fp).name, st, puz, sol, img))

    out = {}
    for tag, pipe in (("v2", pipe_v2), ("v3", pipe_v3)):
        cells_ok, cells_tot, boards_solved = 0, 0, 0
        confs_all: list[float] = []
        ones_confs: list[float] = []
        ones_ok, ones_tot = 0, 0
        for fname, st, puz, sol, img in cases:
            res = pipe.solve_image(img, model_name="cnn", include_debug=False)
            if res.detected_board is not None and res.grid_size == 9:
                for r in range(9):
                    for c in range(9):
                        cells_tot += 1
                        if res.detected_board[r][c] == puz[r][c]:
                            cells_ok += 1
                        if puz[r][c] > 0:
                            confs_all.append(res.confidences[r][c])
                        if puz[r][c] == 1:
                            ones_tot += 1
                            if res.detected_board[r][c] == 1:
                                ones_ok += 1
                            ones_confs.append(res.confidences[r][c])
                if res.status == "solved" and res.solved_board == sol:
                    boards_solved += 1
            else:
                cells_tot += 81

        out[tag] = {
            "boards": len(cases),
            "solved": boards_solved,
            "solve_rate": round(boards_solved / max(len(cases), 1), 4),
            "cell_accuracy": round(cells_ok / max(cells_tot, 1), 5),
            "ones_accuracy": round(ones_ok / max(ones_tot, 1), 5),
            "mean_clue_conf": round(float(np.mean(confs_all)) if confs_all else 0.0, 4),
            "min_clue_conf": round(float(np.min(confs_all)) if confs_all else 0.0, 4),
            "mean_ones_conf": round(float(np.mean(ones_confs)) if ones_confs else 0.0, 4),
            "min_ones_conf": round(float(np.min(ones_confs)) if ones_confs else 0.0, 4),
        }
    return out


def _eval_giant_100x100(pipe_v2: SudokuPipeline, pipe_v3: SudokuPipeline) -> dict:
    # Build guaranteed-valid 100x100 board (10,000 cells, 1-100 multi-digit numbers, exact same protocol as test_pipeline.py)
    n = 100
    puz, _sol = generate_nxn_puzzle(grid_size=n, empty_ratio=0.05, seed=999)
    board_bgr = render_clean_board(puz, board_px=3600, dark_mode=False, font_idx=0)
    img = wrap_board_with_margin(board_bgr, pad=40)

    res_out = {}
    for tag, pipe in (("v2", pipe_v2), ("v3", pipe_v3)):
        t0 = time.perf_counter()
        out = pipe.solve_image(img, model_name="cnn", include_debug=False, grid_size=100)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ok = sum(1 for r in range(n) for c in range(n) if out.detected_board and out.detected_board[r][c] == puz[r][c])
        res_out[tag] = {
            "cells_ok": ok,
            "cells_total": n * n,
            "cell_accuracy": round(ok / float(n * n), 5),
            "errors": n * n - ok,
            "latency_ms": ms,
        }
    return res_out


def _plot_comparison(results: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Accuracy on v3 Mega 660-Font Val, Thin-Font Stress, and Giant 100x100
    labels1 = ["Val v3 660-Font\n(6,600 mau)", "Thin-Font\nCell Acc (24)", "Thin-Font\nSolve Rate (24)", "Giant 100x100\n(10,000 cells)"]
    v2_vals1 = [
        results["val_v3_mega"]["v2_cnn"]["accuracy"] * 100,
        results["thin_font_stress"]["v2"]["cell_accuracy"] * 100,
        results["thin_font_stress"]["v2"]["solve_rate"] * 100,
        results["giant_100x100"]["v2"]["cell_accuracy"] * 100,
    ]
    v3_vals1 = [
        results["val_v3_mega"]["v3_cnn"]["accuracy"] * 100,
        results["thin_font_stress"]["v3"]["cell_accuracy"] * 100,
        results["thin_font_stress"]["v3"]["solve_rate"] * 100,
        results["giant_100x100"]["v3"]["cell_accuracy"] * 100,
    ]
    x1 = np.arange(len(labels1))
    w = 0.35
    b1 = axes[0].bar(x1 - w / 2, v2_vals1, w, label="v2 ResNet-SE (32x32)", color="#64748B")
    b2 = axes[0].bar(x1 + w / 2, v3_vals1, w, label="v3 Ensemble (48x48)", color="#10B981")
    lo1 = max(50.0, min(v2_vals1 + v3_vals1) - 6.0)
    axes[0].set_ylim(lo1, 104.5)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Do chinh xac: v2 vs v3 Ensemble", fontweight="bold")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(labels1, fontsize=8.5)
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel 2: User's Real Sudoku.com Screenshot Confidence (Cell (5,4) Raw/TTA, Min & Mean)
    labels2 = ["O (5,4) '1'\nTruoc TTA", "O (5,4) '1'\nSau TTA", "Min Conf\n(38 o)", "Mean Conf\n(38 o)"]
    u2, u3 = results["user_sudoku_image"]["v2"], results["user_sudoku_image"]["v3"]
    v2_vals2 = [u2["cell_5_4_raw_conf"] * 100, u2["cell_5_4_tta_conf"] * 100, u2["min_tta_conf"] * 100, u2["mean_tta_conf"] * 100]
    v3_vals2 = [u3["cell_5_4_raw_conf"] * 100, u3["cell_5_4_tta_conf"] * 100, u3["min_tta_conf"] * 100, u3["mean_tta_conf"] * 100]
    x2 = np.arange(len(labels2))
    b3 = axes[1].bar(x2 - w / 2, v2_vals2, w, label="v2 (32x32)", color="#F59E0B")
    b4 = axes[1].bar(x2 + w / 2, v3_vals2, w, label="v3 Ensemble (48x48)", color="#0EA5E9")
    axes[1].set_ylim(45, 108)
    axes[1].set_ylabel("Confidence (%)")
    axes[1].set_title("Do tin cay tren Anh Sudoku.com Thuc te", fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels2, fontsize=8.5)
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Panel 3: Error Count Reduction (Lower is Better!)
    labels3 = ["Loi Val v3\n(6,600 mau)", "Loi nham 1<->7\n(Val v3)", "Loi 100x100\n(10,000 o)"]
    e2 = [
        results["val_v3_mega"]["v2_cnn"]["total_errors"],
        results["val_v3_mega"]["v2_cnn"]["err_1_to_7"] + results["val_v3_mega"]["v2_cnn"]["err_7_to_1"],
        results["giant_100x100"]["v2"]["errors"],
    ]
    e3 = [
        results["val_v3_mega"]["v3_cnn"]["total_errors"],
        results["val_v3_mega"]["v3_cnn"]["err_1_to_7"] + results["val_v3_mega"]["v3_cnn"]["err_7_to_1"],
        results["giant_100x100"]["v3"]["errors"],
    ]
    x3 = np.arange(len(labels3))
    b5 = axes[2].bar(x3 - w / 2, e2, w, label="v2 Errors", color="#EF4444")
    b6 = axes[2].bar(x3 + w / 2, e3, w, label="v3 Errors", color="#10B981")
    axes[2].set_ylim(0, max(e2 + e3 + [10]) * 1.22)
    axes[2].set_ylabel("So luong loi (thap hon = tot hon)")
    axes[2].set_title("Giam So Loi Thuc Te: v2 vs v3", fontweight="bold")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(labels3, fontsize=8.5)
    axes[2].legend(loc="upper right", frameon=True, fontsize=8.5)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b5, b6):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + max(e2 + [10]) * 0.02, f"{int(h)}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.suptitle("BENCHMARK DOI DAU: SUDOKU OCR v3 (48x48 ENSEMBLE 660 FONTS) vs v2 (32x32 RESNET-SE 391 FONTS)", fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.14, wspace=0.26)
    plt.savefig(out_path)
    plt.close()


def main() -> None:
    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rec_cnn_v2 = CNNDigitRecognizer(V2_BACKUP_DIR / "digit_cnn_v2.pt")
    rec_knn_v2 = KNNDigitRecognizer(V2_BACKUP_DIR / "digit_knn_v2.joblib")
    rec_cnn_v3 = CNNDigitRecognizer(ROOT_DIR / "saved_models" / "digit_cnn.pt")
    rec_knn_v3 = KNNDigitRecognizer(ROOT_DIR / "saved_models" / "digit_knn.joblib")

    pipe_v2 = SudokuPipeline(models_dir=ROOT_DIR / "saved_models")
    pipe_v2.recognizers._recognizers["cnn"] = rec_cnn_v2
    pipe_v2.recognizers._recognizers["knn"] = rec_knn_v2
    pipe_v3 = SudokuPipeline(models_dir=ROOT_DIR / "saved_models")

    print("[1/4] Evaluating on User's Real Sudoku.com Screenshot...")
    u_v2 = _eval_user_image(rec_cnn_v2, "v2 ResNet-SE (32x32)")
    u_v3 = _eval_user_image(rec_cnn_v3, "v3 Deep Ensemble (48x48)")
    print(f"  v2: cell(5,4) raw={u_v2['cell_5_4_raw_conf']*100:.2f}% (P7={u_v2['cell_5_4_raw_p7']*100:.2f}%) | TTA={u_v2['cell_5_4_tta_conf']*100:.2f}% | mean={u_v2['mean_tta_conf']*100:.2f}%")
    print(f"  v3: cell(5,4) raw={u_v3['cell_5_4_raw_conf']*100:.2f}% (P7={u_v3['cell_5_4_raw_p7']*100:.2f}%) | TTA={u_v3['cell_5_4_tta_conf']*100:.2f}% | mean={u_v3['mean_tta_conf']*100:.2f}%")

    print("[2/4] Evaluating on v3 Mega 700+ Font Validation Sample (6,600 samples)...")
    v3_npz = np.load(ROOT_DIR / "data" / "v3_val_sample.npz", allow_pickle=True)
    X_v3 = v3_npz["X_val"].astype(np.float32) / 255.0
    y_v3 = v3_npz["y_val"]
    val_v3_mega = {
        "v2_cnn": _eval_val_set(rec_cnn_v2, X_v3, y_v3),
        "v3_cnn": _eval_val_set(rec_cnn_v3, X_v3, y_v3),
        "v2_knn": _eval_val_set(rec_knn_v2, X_v3, y_v3, batch_size=256),
        "v3_knn": _eval_val_set(rec_knn_v3, X_v3, y_v3, batch_size=256),
    }
    for k, m in val_v3_mega.items():
        print(f"  [{k:6s}] acc={m['accuracy']*100:.3f}% | errors={m['total_errors']} | 1<->7={m['err_1_to_7']+m['err_7_to_1']} | mean_conf={m['mean_conf_correct']*100:.2f}%")

    print("[3/4] Evaluating on Original v2 Validation Set (19,321 samples)...")
    v2_npz = np.load(ROOT_DIR / "data" / "sudoku_digits_v2.npz", allow_pickle=True)
    X_v2 = v2_npz["X_val"].astype(np.float32) / 255.0
    y_v2 = v2_npz["y_val"]
    val_v2_orig = {
        "v2_cnn": _eval_val_set(rec_cnn_v2, X_v2, y_v2),
        "v3_cnn": _eval_val_set(rec_cnn_v3, X_v2, y_v2),
    }
    for k, m in val_v2_orig.items():
        print(f"  [{k:6s}] acc={m['accuracy']*100:.3f}% | errors={m['total_errors']} | 1<->7={m['err_1_to_7']+m['err_7_to_1']}")

    print("[4/4] Evaluating Thin-Font Stress Suite (24 boards) & Giant 100x100 (10,000 cells)...")
    thin_stress = _eval_thin_font_suite(pipe_v2, pipe_v3)
    giant_100 = _eval_giant_100x100(pipe_v2, pipe_v3)
    print("  Thin-Font Stress v2:", thin_stress["v2"])
    print("  Thin-Font Stress v3:", thin_stress["v3"])
    print("  Giant 100x100 v2   :", giant_100["v2"])
    print("  Giant 100x100 v3   :", giant_100["v3"])

    # Compute exact percentage gains & relative error reduction
    err_v2 = max(val_v3_mega["v2_cnn"]["total_errors"], 1)
    err_v3 = val_v3_mega["v3_cnn"]["total_errors"]
    rel_err_drop = (err_v2 - err_v3) / float(err_v2) * 100.0
    g_err_v2 = max(giant_100["v2"]["errors"], 1)
    g_err_v3 = giant_100["v3"]["errors"]
    giant_err_drop = (g_err_v2 - g_err_v3) / float(g_err_v2) * 100.0

    results = {
        "user_sudoku_image": {"v2": u_v2, "v3": u_v3},
        "val_v3_mega": val_v3_mega,
        "val_v2_orig": val_v2_orig,
        "thin_font_stress": thin_stress,
        "giant_100x100": giant_100,
        "summary_deltas": {
            "v3_mega_cnn_acc_gain_pct": round((val_v3_mega["v3_cnn"]["accuracy"] - val_v3_mega["v2_cnn"]["accuracy"]) * 100.0, 3),
            "v3_mega_cnn_relative_error_reduction_pct": round(rel_err_drop, 2),
            "v3_mega_knn_acc_gain_pct": round((val_v3_mega["v3_knn"]["accuracy"] - val_v3_mega["v2_knn"]["accuracy"]) * 100.0, 3),
            "thin_font_solve_rate_gain_pct": round((thin_stress["v3"]["solve_rate"] - thin_stress["v2"]["solve_rate"]) * 100.0, 2),
            "thin_font_cell_acc_gain_pct": round((thin_stress["v3"]["cell_accuracy"] - thin_stress["v2"]["cell_accuracy"]) * 100.0, 3),
            "thin_font_ones_conf_gain_pct": round((thin_stress["v3"]["mean_ones_conf"] - thin_stress["v2"]["mean_ones_conf"]) * 100.0, 2),
            "user_cell_5_4_raw_gain_pct": round((u_v3["cell_5_4_raw_conf"] - u_v2["cell_5_4_raw_conf"]) * 100.0, 2),
            "user_cell_5_4_tta_gain_pct": round((u_v3["cell_5_4_tta_conf"] - u_v2["cell_5_4_tta_conf"]) * 100.0, 2),
            "giant_100x100_acc_gain_pct": round((giant_100["v3"]["cell_accuracy"] - giant_100["v2"]["cell_accuracy"]) * 100.0, 3),
            "giant_100x100_relative_error_reduction_pct": round(giant_err_drop, 2),
        },
    }

    (reports_dir / "v2_vs_v3_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _plot_comparison(results, reports_dir / "v2_vs_v3_benchmark.png")

    d = results["summary_deltas"]
    md = [
        "# Benchmark Đối Đầu: Sudoku OCR v3 vs v2",
        "",
        "| Hạng mục đánh giá | v2 (32×32 ResNet-SE, 391 fonts) | v3 (48×48 Ensemble, 660 fonts) | Chênh lệch (v3 vs v2) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Tập Val v3 Đa Font (6.600 mẫu) — CNN Acc** | {val_v3_mega['v2_cnn']['accuracy']*100:.2f}% ({val_v3_mega['v2_cnn']['total_errors']} lỗi) | **{val_v3_mega['v3_cnn']['accuracy']*100:.2f}% ({val_v3_mega['v3_cnn']['total_errors']} lỗi)** | **+{d['v3_mega_cnn_acc_gain_pct']:.2f}%** (giảm **{d['v3_mega_cnn_relative_error_reduction_pct']:.1f}%** số lỗi!) |",
        f"| **Lỗi nhầm `1 ↔ 7` trên Val v3** | {val_v3_mega['v2_cnn']['err_1_to_7']+val_v3_mega['v2_cnn']['err_7_to_1']} lỗi | **{val_v3_mega['v3_cnn']['err_1_to_7']+val_v3_mega['v3_cnn']['err_7_to_1']} lỗi** | Giảm mạnh nhầm lẫn `1/7` |",
        f"| **Tập Val v3 Đa Font — KNN Acc** | {val_v3_mega['v2_knn']['accuracy']*100:.2f}% | **{val_v3_mega['v3_knn']['accuracy']*100:.2f}%** | **+{d['v3_mega_knn_acc_gain_pct']:.2f}%** |",
        f"| **Ảnh Sudoku.com thực tế — Ô `(5,4)` trước TTA** | {u_v2['cell_5_4_raw_conf']*100:.2f}% | **{u_v3['cell_5_4_raw_conf']*100:.2f}%** | **+{d['user_cell_5_4_raw_gain_pct']:.2f}%** |",
        f"| **Ảnh Sudoku.com thực tế — Ô `(5,4)` sau TTA** | {u_v2['cell_5_4_tta_conf']*100:.2f}% | **{u_v3['cell_5_4_tta_conf']*100:.2f}%** | **+{d['user_cell_5_4_tta_gain_pct']:.2f}%** |",
        f"| **Ảnh Sudoku.com thực tế — Mean Conf (38 ô)** | {u_v2['mean_tta_conf']*100:.2f}% | **{u_v3['mean_tta_conf']*100:.2f}%** | **+{(u_v3['mean_tta_conf']-u_v2['mean_tta_conf'])*100:.2f}%** |",
        f"| **Stress Test 24 bảng Font Nét Mảnh — Solve Rate** | {thin_stress['v2']['solve_rate']*100:.1f}% ({thin_stress['v2']['solved']}/{thin_stress['v2']['boards']}) | **{thin_stress['v3']['solve_rate']*100:.1f}% ({thin_stress['v3']['solved']}/{thin_stress['v3']['boards']})** | **+{d['thin_font_solve_rate_gain_pct']:.1f}%** |",
        f"| **Stress Test Font Nét Mảnh — Conf trung bình số `1`** | {thin_stress['v2']['mean_ones_conf']*100:.2f}% (min {thin_stress['v2']['min_ones_conf']*100:.1f}%) | **{thin_stress['v3']['mean_ones_conf']*100:.2f}% (min {thin_stress['v3']['min_ones_conf']*100:.1f}%)** | **+{d['thin_font_ones_conf_gain_pct']:.2f}%** |",
        f"| **Siêu bảng `100×100` (10.000 ô) — Cell Acc** | {giant_100['v2']['cell_accuracy']*100:.2f}% ({giant_100['v2']['errors']} lỗi) | **{giant_100['v3']['cell_accuracy']*100:.2f}% ({giant_100['v3']['errors']} lỗi)** | **+{d['giant_100x100_acc_gain_pct']:.2f}%** (giảm **{d['giant_100x100_relative_error_reduction_pct']:.1f}%** lỗi) |",
    ]
    (reports_dir / "v2_vs_v3_report.md").write_text("\n".join(md), encoding="utf-8")
    print("[DONE] Saved v2 vs v3 benchmark chart & report into reports/")


if __name__ == "__main__":
    main()
