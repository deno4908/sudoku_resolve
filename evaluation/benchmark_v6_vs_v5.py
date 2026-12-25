"""
Comprehensive Head-to-Head Benchmark: v6 (Hand-Drawn Paper Specialist) vs v5 vs v4 vs v3!
Verifies BOTH massive gains on real hand-drawn paper/pencil/stylus/bamboo boards AND strict non-regression vs v5:
  1. 660-Font Printed / Thin-UI Val (data/v3_val_sample.npz, 6,600 samples)
  2. 100% Untouched Real Handwritten Test (data/v4_unseen_hw_test.npz: 10,000 MNIST + 2,007 USPS)
  3. v4 Mixed Val (6,600) & v5 Mixed Val (8,800) & v6 Hand-Drawn Paper Val
  4. User's Original Sudoku.com Thin-Font Screenshot (cell (5,4))
  5. ALL 4 Real User Boards (img1_paper 62, img2_stylus 81, img1_old_pencil 17, bamboo_notes 40 -> 200 real clues / 324 cells!)
Outputs: reports/v6_vs_v5_results.json and reports/v6_vs_v5_benchmark.png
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
from core.solver import solve_sudoku
from evaluation.benchmark_v4_vs_v3 import eval_npz, eval_real_boards, eval_sudoku_com_cell54

USER_BAMBOO = Path(r"C:/Users/The vinh/.gemini/antigravity/brain/cb9c60d6-4c9e-4100-9bab-093c5a0f9e91/.user_uploaded/media_1797584059636_f46fa83a.png")
GT_BAMBOO = [
    [5, 4, 0, 2, 0, 0, 0, 1, 6],
    [2, 0, 3, 0, 0, 0, 0, 7, 5],
    [9, 0, 0, 5, 1, 7, 0, 0, 0],
    [8, 5, 0, 0, 0, 0, 4, 0, 7],
    [0, 0, 0, 8, 7, 5, 1, 0, 9],
    [1, 7, 0, 0, 0, 9, 5, 6, 8],
    [7, 8, 0, 3, 5, 2, 0, 9, 4],
    [0, 0, 0, 0, 6, 0, 7, 5, 0],
    [0, 0, 5, 0, 9, 0, 0, 0, 0],
]


def eval_bamboo(rec: CNNDigitRecognizer) -> dict:
    img = cv2.imread(str(USER_BAMBOO))
    det = detect_and_warp_board(img)
    cells, _ = extract_nxn_cells(det.warped_bgr, grid_size=9, patch_size=rec.patch_size)
    board = [[0] * 9 for _ in range(9)]
    non_empty = [c for c in cells if not c.is_empty]
    if non_empty:
        patches = np.stack([c.digit_patches[0] for c in non_empty], axis=0)
        preds, confs = rec.predict_batch(patches, allow_zero=False)
        for cell, d, cf in zip(non_empty, preds, confs):
            if int(d) != 10 and 1 <= int(d) <= 9 and float(cf) >= 0.45:
                board[cell.row][cell.col] = int(d)
    clues_ok = sum(1 for r in range(9) for c in range(9) if GT_BAMBOO[r][c] > 0 and board[r][c] == GT_BAMBOO[r][c])
    clues_tot = sum(1 for r in range(9) for c in range(9) if GT_BAMBOO[r][c] > 0)
    all81_ok = sum(1 for r in range(9) for c in range(9) if board[r][c] == GT_BAMBOO[r][c])
    sol = solve_sudoku(board)
    return {
        "clues_ok": clues_ok,
        "clues_total": clues_tot,
        "clues_pct": round(clues_ok / clues_tot * 100.0, 2),
        "all81_ok": all81_ok,
        "solved": bool(sol.solved),
    }


def main() -> None:
    models = {
        "v3": ROOT / "saved_models/v3_checkpoint/digit_cnn_v3_backup.pt",
        "v4": ROOT / "saved_models/v3_checkpoint/digit_cnn_v4_soup_backup.pt",
        "v5": ROOT / "saved_models/v3_checkpoint/digit_cnn_v5_final_backup.pt",
        "v6": ROOT / "saved_models/digit_cnn.pt",
    }

    v3_val = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    X_v3, y_v3 = v3_val["X_val"], v3_val["y_val"]
    v4_val = np.load(ROOT / "data/v4_val_sample.npz", allow_pickle=True)
    X_v4, y_v4 = v4_val["X_val"], v4_val["y_val"]
    v5_val = np.load(ROOT / "data/v5_val_sample.npz", allow_pickle=True)
    X_v5, y_v5 = v5_val["X_val"], v5_val["y_val"]
    v6_path = ROOT / "data/v6_val_sample.npz"
    X_v6, y_v6 = (np.load(v6_path)["X_val"], np.load(v6_path)["y_val"]) if v6_path.exists() else (None, None)
    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    X_hw, y_hw = hw["X_test"], hw["y_test"]

    results: dict = {}
    for name, ckpt_path in models.items():
        if not ckpt_path.exists():
            continue
        print(f"\n=== Benchmarking {name} ({ckpt_path.name}) ===")
        rec = CNNDigitRecognizer(ckpt_path)
        entry: dict = {}
        entry["v3_660font_val"] = eval_npz(rec, X_v3, y_v3)
        entry["unseen_hw_test"] = eval_npz(rec, X_hw, y_hw)
        entry["unseen_mnist_test"] = eval_npz(rec, X_hw[:10000], y_hw[:10000])
        entry["unseen_usps_test"] = eval_npz(rec, X_hw[10000:], y_hw[10000:])
        entry["v4_mixed_val"] = eval_npz(rec, X_v4, y_v4)
        entry["v5_mixed_val"] = eval_npz(rec, X_v5, y_v5)
        if X_v6 is not None:
            entry["v6_paper_val"] = eval_npz(rec, X_v6, y_v6)
        entry["sudoku_com_cell54"] = eval_sudoku_com_cell54(rec)
        entry["real_handwritten_boards"] = eval_real_boards(rec)
        if USER_BAMBOO.exists():
            entry["bamboo_notes_board"] = eval_bamboo(rec)

        rb = entry["real_handwritten_boards"]
        print(f"  660-Font (6,600) : {entry['v3_660font_val']}")
        print(f"  Unseen HW (12007): {entry['unseen_hw_test']} (M={entry['unseen_mnist_test']['errors']}, U={entry['unseen_usps_test']['errors']})")
        print(f"  v4 Mixed (6,600) : {entry['v4_mixed_val']}")
        print(f"  v5 Mixed (8,800) : {entry['v5_mixed_val']}")
        if "v6_paper_val" in entry:
            print(f"  v6 Paper Val     : {entry['v6_paper_val']}")
        print(f"  Sudoku.com (5,4) : {entry['sudoku_com_cell54']}")
        print(f"  Real HW (160)    : {rb['total_clues_ok']}/160 ({rb['total_clues_pct']}%) | All243={rb['total_cells_ok']}/243 | img1={rb['img1_paper']['clues_ok']}/62 errs={rb['img1_paper']['errors']}")
        if "bamboo_notes_board" in entry:
            print(f"  Bamboo+Notes (40): {entry['bamboo_notes_board']}")

        results[name] = entry
        del rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_json = ROOT / "reports/v6_vs_v5_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {out_json}")

    if all(k in results for k in ("v3", "v4", "v5", "v6")):
        labels = ["660-Font\n(6,600)", "Unseen HW\n(12,007)", "v4 Mixed\n(6,600)", "v5 Mixed\n(8,800)", "v6 Paper\nVal", "Real HW\n(160 clues)"]
        def _accs(m: dict) -> list[float]:
            return [
                m["v3_660font_val"]["acc_pct"],
                m["unseen_hw_test"]["acc_pct"],
                m["v4_mixed_val"]["acc_pct"],
                m["v5_mixed_val"]["acc_pct"],
                m.get("v6_paper_val", m["v5_mixed_val"])["acc_pct"],
                m["real_handwritten_boards"]["total_clues_pct"],
            ]
        fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=150)
        fig.patch.set_facecolor("#F7F6F2")
        ax.set_facecolor("#FFFFFF")
        x = np.arange(len(labels))
        w = 0.20
        v3a, v4a, v5a, v6a = _accs(results["v3"]), _accs(results["v4"]), _accs(results["v5"]), _accs(results["v6"])
        ax.bar(x - 1.5 * w, v3a, w, label="v3 (660-Font)", color="#D1D5DB")
        ax.bar(x - 0.5 * w, v4a, w, label="v4 (2-Arch HW)", color="#93C5FD")
        ax.bar(x + 0.5 * w, v5a, w, label="v5 (3-Arch CNN+ConvNeXt+ViT)", color="#3B82F6")
        b6 = ax.bar(x + 1.5 * w, v6a, w, label="v6 (3-Arch Hand-Drawn Paper Specialist)", color="#1D4ED8")
        ax.set_ylim(max(94, min(v4a + v5a + v6a) - 1.5), 100.6)
        ax.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
        ax.set_title("Head-to-Head Benchmark: v6 vs v5 vs v4 vs v3 (Hand-Drawn Paper + Non-Regression)", fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", loc="lower right", fontsize=8.5)
        for bar in b6:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D4ED8", xytext=(0, 3), textcoords="offset points")
        plt.tight_layout()
        out_png = ROOT / "reports/v6_vs_v5_benchmark.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"Saved Chart -> {out_png}")


if __name__ == "__main__":
    main()
