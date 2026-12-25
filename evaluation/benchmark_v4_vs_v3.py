"""
Comprehensive Head-to-Head Benchmark: v4 (Handwriting+Camera+660-Font) vs v3 vs v2!
Verifies whether v4 beats v3 comprehensively across ALL dimensions:
  1. 660-Font Printed / Thin-UI Val (data/v3_val_sample.npz, 6,600 samples)
  2. 100% Untouched Real Handwritten Test (data/v4_unseen_hw_test.npz: 10,000 MNIST Test + 2,007 USPS Test)
  3. Mixed Handwriting + Stylus + Pencil + Printed Val (data/v4_val_sample.npz, 6,600 samples)
  4. User's Original Sudoku.com Thin-Font Screenshot (cell (5,4) '1' confidence & P7 error)
  5. All 3 Real User Handwritten/Pencil/Stylus Sudoku Boards (160 real handwritten clues / 243 cells)
Outputs: reports/v4_vs_v3_results.json and reports/v4_vs_v3_benchmark.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.board_detector import detect_and_warp_board
from core.cell_extractor import extract_nxn_cells
from core.digit_recognizer import CNNDigitRecognizer

BASE_BRAIN = Path(r"C:/Users/The vinh/.gemini/antigravity/brain/cb9c60d6-4c9e-4100-9bab-093c5a0f9e91")
USER_SUDOKU_COM = BASE_BRAIN / ".user_uploaded" / "media_1797227710855_f9984ac8.png"
USER_IMG1_PAPER = BASE_BRAIN / ".user_uploaded" / "media_1797521168216_6c988b95.jpg"
USER_IMG1_OLD = BASE_BRAIN / ".user_uploaded" / "media_1797520951722_383ffb12.png"
USER_IMG2_STYLUS = BASE_BRAIN / "scratch" / "diag_all4" / "img2_stylus_crop.png"

GT_IMG1_PAPER = [
    [5, 9, 4, 2, 7, 8, 1, 3, 6],
    [1, 6, 8, 3, 9, 4, 7, 2, 5],
    [3, 0, 0, 5, 1, 6, 0, 9, 0],
    [4, 0, 6, 7, 8, 0, 2, 1, 0],
    [2, 0, 1, 6, 3, 0, 0, 8, 0],
    [9, 8, 0, 1, 4, 2, 6, 5, 0],
    [8, 0, 5, 4, 6, 1, 0, 7, 0],
    [7, 4, 9, 8, 2, 3, 5, 6, 1],
    [6, 1, 0, 9, 5, 7, 0, 4, 0],
]
GT_IMG2_STYLUS = [
    [4, 8, 7, 6, 5, 3, 2, 9, 1],
    [3, 5, 2, 1, 4, 9, 8, 7, 6],
    [6, 1, 9, 8, 2, 7, 5, 3, 4],
    [7, 9, 5, 2, 3, 1, 4, 6, 8],
    [2, 6, 4, 5, 9, 8, 7, 1, 3],
    [8, 3, 1, 7, 6, 4, 9, 2, 5],
    [9, 4, 2, 3, 8, 6, 1, 5, 7],
    [5, 7, 6, 4, 1, 2, 3, 8, 9],
    [1, 3, 8, 9, 7, 5, 6, 4, 2],
]
GT_IMG1_OLD = [
    [8, 6, 0, 0, 2, 0, 0, 0, 0],
    [0, 0, 0, 7, 0, 0, 0, 5, 9],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 6, 0, 8, 0, 0],
    [0, 4, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 5, 3, 0, 0, 0, 0, 7],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 2, 0, 0, 0, 0, 6, 0, 0],
    [0, 0, 7, 5, 0, 9, 0, 0, 0],
]


def eval_npz(rec: CNNDigitRecognizer, X_u8: np.ndarray, y: np.ndarray, batch_size: int = 256) -> dict:
    ps = rec.patch_size
    preds_all = []
    for i in range(0, len(y), batch_size):
        xb = X_u8[i : i + batch_size]
        if xb.shape[1] != ps:
            xb = np.stack([cv2.resize(im, (ps, ps), interpolation=cv2.INTER_AREA) for im in xb], axis=0)
        arr = xb.astype(np.float32) / 255.0
        probs = rec._forward_probs(arr)
        preds_all.append(probs.argmax(axis=1))
    y_pred = np.concatenate(preds_all, axis=0)
    errs = int((y_pred != y).sum())
    acc = float((y_pred == y).mean())
    return {"acc_pct": round(acc * 100.0, 3), "errors": errs, "total": int(len(y))}


def eval_sudoku_com_cell54(rec: CNNDigitRecognizer) -> dict:
    img = cv2.imread(str(USER_SUDOKU_COM))
    det = detect_and_warp_board(img)
    cells, _ = extract_nxn_cells(det.warped_bgr, grid_size=9, patch_size=rec.patch_size)
    non_empty = [c for c in cells if not c.is_empty]
    patches = np.stack([c.digit_patches[0] for c in non_empty], axis=0)
    coords = [(c.row, c.col) for c in non_empty]
    probs = rec._forward_probs(patches)
    idx54 = coords.index((5, 4))
    return {
        "pred": int(probs[idx54].argmax()),
        "p1_pct": round(float(probs[idx54, 1]) * 100.0, 2),
        "p7_pct": round(float(probs[idx54, 7]) * 100.0, 3),
        "min_conf_pct": round(float(probs.max(axis=1).min()) * 100.0, 2),
    }


def eval_real_boards(rec: CNNDigitRecognizer) -> dict:
    board_specs = [
        ("img1_paper", USER_IMG1_PAPER, GT_IMG1_PAPER),
        ("img2_stylus", USER_IMG2_STYLUS, GT_IMG2_STYLUS),
        ("img1_old_pencil", USER_IMG1_OLD, GT_IMG1_OLD),
    ]
    out = {}
    tot_clues, tot_ok, tot_cells, tot_cell_ok = 0, 0, 0, 0
    for key, path, gt in board_specs:
        img = cv2.imread(str(path))
        det = detect_and_warp_board(img)
        cells, _ = extract_nxn_cells(det.warped_bgr, grid_size=9, patch_size=rec.patch_size)
        board = [[0] * 9 for _ in range(9)]
        confs = [[1.0] * 9 for _ in range(9)]
        non_empty = [c for c in cells if not c.is_empty]
        if non_empty:
            patches = np.stack([c.digit_patches[0] for c in non_empty], axis=0)
            preds, pconfs = rec.predict_batch(patches, allow_zero=False)
            for cell, d, cf in zip(non_empty, preds, pconfs):
                if int(d) != 10 and 1 <= int(d) <= 9 and float(cf) >= 0.45:
                    board[cell.row][cell.col] = int(d)
                    confs[cell.row][cell.col] = float(cf)
        c_n, c_ok, all_ok = 0, 0, 0
        errs = []
        for r in range(9):
            for c in range(9):
                if board[r][c] == gt[r][c]:
                    all_ok += 1
                else:
                    errs.append([r, c, gt[r][c], board[r][c], round(confs[r][c] * 100, 1)])
                if gt[r][c] > 0:
                    c_n += 1
                    if board[r][c] == gt[r][c]:
                        c_ok += 1
        tot_clues += c_n; tot_ok += c_ok; tot_cells += 81; tot_cell_ok += all_ok
        out[key] = {
            "clues_ok": c_ok, "clues_total": c_n, "clues_pct": round(c_ok / c_n * 100, 2),
            "all81_ok": all_ok, "errors": errs,
        }
    out["total_clues_pct"] = round(tot_ok / tot_clues * 100, 2)
    out["total_clues_ok"] = tot_ok
    out["total_clues"] = tot_clues
    out["total_cells_pct"] = round(tot_cell_ok / tot_cells * 100, 2)
    out["total_cells_ok"] = tot_cell_ok
    return out


def main() -> None:
    models = {
        "v2": ROOT / "saved_models" / "v3_checkpoint" / "digit_cnn_v2_backup.pt",
        "v3": ROOT / "saved_models" / "v3_checkpoint" / "digit_cnn_v3_backup.pt",
        "v4": ROOT / "saved_models" / "digit_cnn.pt",
    }

    v3_val = np.load(ROOT / "data" / "v3_val_sample.npz", allow_pickle=True)
    X_v3, y_v3 = v3_val["X_val"], v3_val["y_val"]

    v4_val_path = ROOT / "data" / "v4_val_sample.npz"
    X_v4, y_v4 = (np.load(v4_val_path)["X_val"], np.load(v4_val_path)["y_val"]) if v4_val_path.exists() else (None, None)

    hw_test_path = ROOT / "data" / "v4_unseen_hw_test.npz"
    X_hw, y_hw = (np.load(hw_test_path)["X_test"], np.load(hw_test_path)["y_test"]) if hw_test_path.exists() else (None, None)

    results = {}
    for name, ckpt_path in models.items():
        if not ckpt_path.exists():
            continue
        print(f"\n--- Benchmarking {name} ({ckpt_path.name}) ---")
        rec = CNNDigitRecognizer(ckpt_path)
        entry = {}
        entry["v3_660font_val"] = eval_npz(rec, X_v3, y_v3)
        print(f"  660-Font Val (6,600) : {entry['v3_660font_val']}")
        if X_hw is not None:
            entry["unseen_hw_test"] = eval_npz(rec, X_hw, y_hw)
            print(f"  Unseen HW (12,007)   : {entry['unseen_hw_test']}")
        if X_v4 is not None:
            entry["v4_mixed_val"] = eval_npz(rec, X_v4, y_v4)
            print(f"  v4 Mixed Val (6,600) : {entry['v4_mixed_val']}")
        entry["sudoku_com_cell54"] = eval_sudoku_com_cell54(rec)
        print(f"  Sudoku.com (5,4)     : {entry['sudoku_com_cell54']}")
        entry["real_handwritten_boards"] = eval_real_boards(rec)
        rb = entry["real_handwritten_boards"]
        print(f"  Real HW Boards (160) : {rb['total_clues_ok']}/{rb['total_clues']} ({rb['total_clues_pct']}%) | All243={rb['total_cells_ok']}/243 ({rb['total_cells_pct']}%)")
        for bk in ("img1_paper", "img2_stylus", "img1_old_pencil"):
            b = rb[bk]
            print(f"    - {bk:16s}: clues={b['clues_ok']}/{b['clues_total']} ({b['clues_pct']}%) | all81={b['all81_ok']}/81 | errs={b['errors']}")
        results[name] = entry
        del rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_json = ROOT / "reports" / "v4_vs_v3_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {out_json}")

    # Plot crisp editorial comparison chart
    if all(k in results for k in ("v2", "v3", "v4")):
        labels = ["660-Font Val\n(6,600)", "Unseen MNIST+USPS\nTest (12,007)", "v4 Mixed Val\n(HW+Printed)", "Real User HW\nBoards (160 clues)"]
        v2_vals = [
            results["v2"]["v3_660font_val"]["acc_pct"],
            results["v2"]["unseen_hw_test"]["acc_pct"],
            results["v2"]["v4_mixed_val"]["acc_pct"],
            results["v2"]["real_handwritten_boards"]["total_clues_pct"],
        ]
        v3_vals = [
            results["v3"]["v3_660font_val"]["acc_pct"],
            results["v3"]["unseen_hw_test"]["acc_pct"],
            results["v3"]["v4_mixed_val"]["acc_pct"],
            results["v3"]["real_handwritten_boards"]["total_clues_pct"],
        ]
        v4_vals = [
            results["v4"]["v3_660font_val"]["acc_pct"],
            results["v4"]["unseen_hw_test"]["acc_pct"],
            results["v4"]["v4_mixed_val"]["acc_pct"],
            results["v4"]["real_handwritten_boards"]["total_clues_pct"],
        ]

        x = np.arange(len(labels))
        w = 0.25
        fig, ax = plt.subplots(figsize=(11, 5.4), dpi=150)
        fig.patch.set_facecolor("#F7F6F2")
        ax.set_facecolor("#FFFFFF")
        b2 = ax.bar(x - w, v2_vals, w, label="v2 (32×32 ResNet-SE)", color="#9CA3AF")
        b3 = ax.bar(x, v3_vals, w, label="v3 (48×48 660-Font Ensemble)", color="#60A5FA")
        b4 = ax.bar(x + w, v4_vals, w, label="v4 (48×48 Handwritten + 660-Font Ensemble)", color="#1D4ED8")

        ax.set_ylim(max(65, min(v2_vals + v3_vals + v4_vals) - 5), 101.5)
        ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
        ax.set_title("Head-to-Head Benchmark: v4 vs v3 vs v2 (Printed, Unseen Handwritten & Real User Boards)", fontsize=12.5, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", loc="lower right")
        for bars in (b2, b3, b4):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, fontweight="bold", xytext=(0, 3), textcoords="offset points")
        plt.tight_layout()
        out_png = ROOT / "reports" / "v4_vs_v3_benchmark.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"Saved Chart -> {out_png}")


if __name__ == "__main__":
    main()
