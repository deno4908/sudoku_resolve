"""
Comprehensive Head-to-Head Benchmark: v5 Super-Ensemble (CNN + ConvNeXt + ConvViT) vs v4 vs v3 vs v2!
Measures BOTH accuracy and exact Error Reduction Ratio (err_v4 / err_v5) across:
  1. 660-Font Printed / Thin-UI Val (data/v3_val_sample.npz, 6,600 samples)
  2. 100% Untouched Real Handwritten Test (data/v4_unseen_hw_test.npz: 10,000 MNIST Test + 2,007 USPS Test)
  3. Mixed Handwriting + Stylus + Pencil + Printed Val (data/v4_val_sample.npz, 6,600 samples)
  4. User's Original Sudoku.com Thin-Font Screenshot (cell (5,4) '1' confidence & P7 error)
  5. All 3 Real User Handwritten/Pencil/Stylus Sudoku Boards (160 real handwritten clues / 243 cells)
Outputs: reports/v5_vs_v4_results.json and reports/v5_vs_v4_benchmark.png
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

from core.digit_recognizer import CNNDigitRecognizer
from evaluation.benchmark_v4_vs_v3 import eval_npz, eval_real_boards, eval_sudoku_com_cell54


def _err_ratio(err_old: int, err_new: int) -> float:
    if err_new == 0:
        return float(err_old) if err_old > 0 else 1.0
    return round(err_old / err_new, 2)


def main() -> None:
    models = {
        "v2": ROOT / "saved_models" / "v3_checkpoint" / "digit_cnn_v2_backup.pt",
        "v3": ROOT / "saved_models" / "v3_checkpoint" / "digit_cnn_v3_backup.pt",
        "v4": ROOT / "saved_models" / "v3_checkpoint" / "digit_cnn_v4_soup_backup.pt",
        "v5": ROOT / "saved_models" / "digit_cnn.pt",
    }

    v3_val = np.load(ROOT / "data" / "v3_val_sample.npz", allow_pickle=True)
    X_v3, y_v3 = v3_val["X_val"], v3_val["y_val"]

    v4_val_path = ROOT / "data" / "v4_val_sample.npz"
    X_v4, y_v4 = (np.load(v4_val_path)["X_val"], np.load(v4_val_path)["y_val"]) if v4_val_path.exists() else (None, None)

    v5_val_path = ROOT / "data" / "v5_val_sample.npz"
    X_v5, y_v5 = (np.load(v5_val_path)["X_val"], np.load(v5_val_path)["y_val"]) if v5_val_path.exists() else (None, None)

    hw_test_path = ROOT / "data" / "v4_unseen_hw_test.npz"
    X_hw, y_hw = (np.load(hw_test_path)["X_test"], np.load(hw_test_path)["y_test"]) if hw_test_path.exists() else (None, None)

    results: dict = {}
    for name, ckpt_path in models.items():
        if not ckpt_path.exists():
            print(f"[SKIP] Missing {name}: {ckpt_path}")
            continue
        print(f"\n=== Benchmarking {name} ({ckpt_path.name}) ===")
        rec = CNNDigitRecognizer(ckpt_path)
        entry: dict = {}
        entry["v3_660font_val"] = eval_npz(rec, X_v3, y_v3)
        print(f"  660-Font Val (6,600) : {entry['v3_660font_val']}")
        if X_hw is not None:
            entry["unseen_hw_test"] = eval_npz(rec, X_hw, y_hw)
            entry["unseen_mnist_test"] = eval_npz(rec, X_hw[:10000], y_hw[:10000])
            entry["unseen_usps_test"] = eval_npz(rec, X_hw[10000:], y_hw[10000:])
            print(f"  Unseen HW (12,007)   : {entry['unseen_hw_test']} (MNIST={entry['unseen_mnist_test']['errors']} err, USPS={entry['unseen_usps_test']['errors']} err)")
        if X_v4 is not None:
            entry["v4_mixed_val"] = eval_npz(rec, X_v4, y_v4)
            print(f"  v4 Mixed Val (6,600) : {entry['v4_mixed_val']}")
        if X_v5 is not None:
            entry["v5_mixed_val"] = eval_npz(rec, X_v5, y_v5)
            print(f"  v5 Mixed Val ({len(y_v5):,}) : {entry['v5_mixed_val']}")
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

    if "v4" in results and "v5" in results:
        v4, v5 = results["v4"], results["v5"]
        e4_660 = v4["v3_660font_val"]["errors"]
        e5_660 = v5["v3_660font_val"]["errors"]
        e4_hw = v4["unseen_hw_test"]["errors"]
        e5_hw = v5["unseen_hw_test"]["errors"]
        e4_mix = v4["v4_mixed_val"]["errors"]
        e5_mix = v5["v4_mixed_val"]["errors"]
        e4_v5m = v4["v5_mixed_val"]["errors"] if "v5_mixed_val" in v4 else 0
        e5_v5m = v5["v5_mixed_val"]["errors"] if "v5_mixed_val" in v5 else 0
        e4_real = v4["real_handwritten_boards"]["total_clues"] - v4["real_handwritten_boards"]["total_clues_ok"]
        e5_real = v5["real_handwritten_boards"]["total_clues"] - v5["real_handwritten_boards"]["total_clues_ok"]
        tot_e4_all = e4_660 + e4_hw + e4_mix + e4_v5m + e4_real
        tot_e5_all = e5_660 + e5_hw + e5_mix + e5_v5m + e5_real
        tot_e4_legacy = e4_660 + e4_hw + e4_mix + e4_real
        tot_e5_legacy = e5_660 + e5_hw + e5_mix + e5_real

        summary = {
            "v3_660font_err_reduction_x": _err_ratio(e4_660, e5_660),
            "unseen_hw_err_reduction_x": _err_ratio(e4_hw, e5_hw),
            "unseen_mnist_err_reduction_x": _err_ratio(v4["unseen_mnist_test"]["errors"], v5["unseen_mnist_test"]["errors"]),
            "unseen_usps_err_reduction_x": _err_ratio(v4["unseen_usps_test"]["errors"], v5["unseen_usps_test"]["errors"]),
            "v4_mixed_err_reduction_x": _err_ratio(e4_mix, e5_mix),
            "v5_mixed_err_reduction_x": _err_ratio(e4_v5m, e5_v5m) if e4_v5m > 0 else 1.0,
            "sudoku_com_p7_reduction_x": round(v4["sudoku_com_cell54"]["p7_pct"] / max(1e-4, v5["sudoku_com_cell54"]["p7_pct"]), 2),
            "real_boards_err_reduction_x": _err_ratio(e4_real, e5_real),
            "total_errors_v4_legacy": tot_e4_legacy,
            "total_errors_v5_legacy": tot_e5_legacy,
            "legacy_err_reduction_x": _err_ratio(tot_e4_legacy, tot_e5_legacy),
            "total_errors_v4": tot_e4_all,
            "total_errors_v5": tot_e5_all,
            "overall_err_reduction_x": _err_ratio(tot_e4_all, tot_e5_all),
            "overall_err_reduction_pct": round((1.0 - tot_e5_all / max(1, tot_e4_all)) * 100.0, 2),
        }
        results["v5_vs_v4_summary"] = summary
        print("\n=== v5 vs v4 ERROR REDUCTION SUMMARY ===")
        print(json.dumps(summary, indent=2))

    out_json = ROOT / "reports" / "v5_vs_v4_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {out_json}")

    # Plot dual-panel editorial comparison chart
    if all(k in results for k in ("v2", "v3", "v4", "v5")):
        labels = ["660-Font Val\n(6,600)", "Unseen HW\n(12,007)", "v4 Mixed Val\n(6,600)", "v5 Mixed Val\n(8,800)", "Real User HW\n(160 clues)"]
        def _accs(m: dict) -> list[float]:
            return [
                m["v3_660font_val"]["acc_pct"],
                m["unseen_hw_test"]["acc_pct"],
                m["v4_mixed_val"]["acc_pct"],
                m["v5_mixed_val"]["acc_pct"],
                m["real_handwritten_boards"]["total_clues_pct"],
            ]
        def _errs(m: dict) -> list[int]:
            return [
                m["v3_660font_val"]["errors"],
                m["unseen_hw_test"]["errors"],
                m["v4_mixed_val"]["errors"],
                m["v5_mixed_val"]["errors"],
                m["real_handwritten_boards"]["total_clues"] - m["real_handwritten_boards"]["total_clues_ok"],
            ]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]})
        fig.patch.set_facecolor("#F7F6F2")

        # Panel 1: Accuracy across v2 -> v3 -> v4 -> v5
        ax1.set_facecolor("#FFFFFF")
        x = np.arange(len(labels))
        w = 0.20
        v2a, v3a, v4a, v5a = _accs(results["v2"]), _accs(results["v3"]), _accs(results["v4"]), _accs(results["v5"])
        b2 = ax1.bar(x - 1.5 * w, v2a, w, label="v2 (32×32)", color="#D1D5DB")
        b3 = ax1.bar(x - 0.5 * w, v3a, w, label="v3 (660-Font)", color="#93C5FD")
        b4 = ax1.bar(x + 0.5 * w, v4a, w, label="v4 (2-Arch)", color="#3B82F6")
        b5 = ax1.bar(x + 1.5 * w, v5a, w, label="v5 (3-Arch CNN+ConvNeXt+ViT)", color="#1D4ED8")
        ax1.set_ylim(max(75, min(v3a + v4a + v5a) - 4), 101.2)
        ax1.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
        ax1.set_title("Accuracy: v5 vs v4 vs v3 vs v2", fontsize=12, fontweight="bold", pad=10)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=9)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", loc="lower right", fontsize=8.5)
        for bar in b5:
            h = bar.get_height()
            ax1.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1D4ED8", xytext=(0, 3), textcoords="offset points")

        # Panel 2: Error Count Drop (v4 vs v5)
        ax2.set_facecolor("#FFFFFF")
        e4, e5 = _errs(results["v4"]), _errs(results["v5"])
        w2 = 0.34
        be4 = ax2.bar(x - w2 / 2, e4, w2, label="v4 Errors", color="#9CA3AF")
        be5 = ax2.bar(x + w2 / 2, e5, w2, label="v5 Errors", color="#1D4ED8")
        ax2.set_ylabel("Total Misclassifications (lower is better)", fontsize=10, fontweight="bold")
        ovr = results["v5_vs_v4_summary"]["overall_err_reduction_x"]
        ax2.set_title(f"Error Count Drop: v4 → v5 ({ovr:.2f}× fewer errors overall)", fontsize=11.5, fontweight="bold", pad=10)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=9)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", loc="upper right", fontsize=8.5)
        for i in range(len(labels)):
            ax2.annotate(f"{e4[i]}", (x[i] - w2 / 2, e4[i]), ha="center", va="bottom", fontsize=8.5, color="#4B5563", xytext=(0, 2), textcoords="offset points")
            ratio = _err_ratio(e4[i], e5[i])
            ax2.annotate(f"{e5[i]}\n({ratio:.1f}×)", (x[i] + w2 / 2, e5[i]), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D4ED8", xytext=(0, 2), textcoords="offset points")
        ax2.set_ylim(0, max(e4) * 1.25 + 2)

        plt.tight_layout()
        out_png = ROOT / "reports" / "v5_vs_v4_benchmark.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"Saved Chart -> {out_png}")


if __name__ == "__main__":
    main()
