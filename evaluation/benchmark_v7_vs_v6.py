"""
Comprehensive Multi-Dimensional Head-to-Head Benchmark:
  Model v7 Apex (64x64 4-Arch Super-Ensemble + MAP Decoder + CV v7)
  vs v6 (48x48 3-Arch Paper Specialist) vs v5 vs v4 vs v3!

Evaluates across ALL 7 dimensions:
  1. 660-Font Printed / Thin-UI Val (6,600 samples)
  2. 100% Untouched Real Handwritten Test (12,007: 10,000 MNIST + 2,007 USPS)
  3. v4 Mixed Val (6,600), v5 Mixed Val (8,800), v6 Paper Val (8,800) -> 30,800 total legacy val
  4. v7 High-Res 64x64 Val (11,000 samples)
  5. User's Sudoku.com Thin-Font Screenshot (cell (5,4) raw P1 & P7)
  6. ALL 4 Real User Boards (img1_paper 62, img2_stylus 81, img1_old_pencil 17, bamboo_notes 40 = 200 clues / 324 cells)
  7. 120-Board Extreme Real-World Stress Suite (Ruled Notebook, Glare/Shadow, Steep Tilt+Blur, HW Fonts, Dark+Notes, Multi-Size)

Outputs: reports/v7_vs_v6_results.json and reports/v7_vs_v6_benchmark.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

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
from evaluation.benchmark_v6_vs_v5 import eval_bamboo, USER_BAMBOO
from evaluation.extreme_stress_v7 import build_extreme_stress_suite, evaluate_stress_suite


def main() -> None:
    models = {
        "v3": ROOT / "saved_models/v3_checkpoint/digit_cnn_v3_backup.pt",
        "v4": ROOT / "saved_models/v3_checkpoint/digit_cnn_v4_soup_backup.pt",
        "v5": ROOT / "saved_models/v3_checkpoint/digit_cnn_v5_final_backup.pt",
        "v6": ROOT / "saved_models/v3_checkpoint/digit_cnn_v6_final_backup.pt",
        "v7": ROOT / "saved_models/digit_cnn.pt",
    }

    v3_val = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    X_v3, y_v3 = v3_val["X_val"], v3_val["y_val"]
    v4_val = np.load(ROOT / "data/v4_val_sample.npz", allow_pickle=True)
    X_v4, y_v4 = v4_val["X_val"], v4_val["y_val"]
    v5_val = np.load(ROOT / "data/v5_val_sample.npz", allow_pickle=True)
    X_v5, y_v5 = v5_val["X_val"], v5_val["y_val"]
    v6_val = np.load(ROOT / "data/v6_val_sample.npz", allow_pickle=True)
    X_v6, y_v6 = v6_val["X_val"], v6_val["y_val"]
    v7_path = ROOT / "data/v7_val_sample.npz"
    X_v7, y_v7 = (np.load(v7_path)["X_val"], np.load(v7_path)["y_val"]) if v7_path.exists() else (None, None)
    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    X_hw, y_hw = hw["X_test"], hw["y_test"]

    prior_path = ROOT / "reports/v6_vs_v5_results.json"
    prior_v6 = json.loads(prior_path.read_text(encoding="utf-8")) if prior_path.exists() else {}

    print("Building 120-board Extreme Real-World Stress Suite...", flush=True)
    stress_suite = build_extreme_stress_suite(n_per_domain=20, seed=99007)

    results: dict = {}
    for name, ckpt_path in models.items():
        if not ckpt_path.exists():
            continue
        print(f"\n=== Benchmarking {name} ({ckpt_path.name}) ===", flush=True)
        rec = CNNDigitRecognizer(ckpt_path)
        entry: dict = {"patch_size": rec.patch_size, "arch": rec.arch}
        if name in ("v3", "v4", "v5") and name in prior_v6:
            # Reuse verified immutable legacy metrics from v6_vs_v5_results.json; freshly evaluate v7_apex_val!
            for k in ("v3_660font_val", "unseen_hw_test", "unseen_mnist_test", "unseen_usps_test",
                      "v4_mixed_val", "v5_mixed_val", "v6_paper_val", "sudoku_com_cell54",
                      "real_handwritten_boards", "bamboo_notes_board"):
                if k in prior_v6[name]:
                    entry[k] = prior_v6[name][k]
            if X_v7 is not None:
                entry["v7_apex_val"] = eval_npz(rec, X_v7, y_v7)
        else:
            entry["v3_660font_val"] = eval_npz(rec, X_v3, y_v3)
            entry["unseen_hw_test"] = eval_npz(rec, X_hw, y_hw)
            entry["unseen_mnist_test"] = eval_npz(rec, X_hw[:10000], y_hw[:10000])
            entry["unseen_usps_test"] = eval_npz(rec, X_hw[10000:], y_hw[10000:])
            entry["v4_mixed_val"] = eval_npz(rec, X_v4, y_v4)
            entry["v5_mixed_val"] = eval_npz(rec, X_v5, y_v5)
            entry["v6_paper_val"] = eval_npz(rec, X_v6, y_v6)
            if X_v7 is not None:
                entry["v7_apex_val"] = eval_npz(rec, X_v7, y_v7)
            entry["sudoku_com_cell54"] = eval_sudoku_com_cell54(rec)
            entry["real_handwritten_boards"] = eval_real_boards(rec)
            if USER_BAMBOO.exists():
                entry["bamboo_notes_board"] = eval_bamboo(rec)
            # On v6, benchmark raw pipeline (no v7 MAP repair); on v7, log both raw & full (+MAP)!
            entry["extreme_stress_raw"] = evaluate_stress_suite(rec, stress_suite, use_map_repair=False)
            if name == "v7":
                entry["extreme_stress_v7_full"] = evaluate_stress_suite(rec, stress_suite, use_map_repair=True)

        tot_4val = (
            entry["v3_660font_val"]["errors"]
            + entry["v4_mixed_val"]["errors"]
            + entry["v5_mixed_val"]["errors"]
            + entry["v6_paper_val"]["errors"]
        )
        entry["legacy_4val_total_errors"] = tot_4val
        entry["legacy_4val_acc_pct"] = round((1.0 - tot_4val / 30800.0) * 100.0, 3)

        rb = entry["real_handwritten_boards"]
        print(f"  660-Font (6,600) : {entry['v3_660font_val']}", flush=True)
        print(f"  Unseen HW (12007): {entry['unseen_hw_test']} (M={entry['unseen_mnist_test']['errors']}, U={entry['unseen_usps_test']['errors']})", flush=True)
        print(f"  4-Val Combined   : {entry['legacy_4val_acc_pct']}% ({tot_4val}/30,800 err: 660f={entry['v3_660font_val']['errors']}, v4={entry['v4_mixed_val']['errors']}, v5={entry['v5_mixed_val']['errors']}, v6={entry['v6_paper_val']['errors']})", flush=True)
        if "v7_apex_val" in entry:
            print(f"  v7 Apex Val (11k): {entry['v7_apex_val']}", flush=True)
        print(f"  Sudoku.com (5,4) : {entry['sudoku_com_cell54']}", flush=True)
        print(f"  Real HW (160)    : {rb['total_clues_ok']}/160 ({rb['total_clues_pct']}%) | All243={rb['total_cells_ok']}/243", flush=True)
        if "extreme_stress_raw" in entry:
            sr = entry["extreme_stress_raw"]
            print(f"  Stress120 (raw)  : solved={sr['boards_solved']}/120 ({sr['solve_rate_pct']}%) | clue_err={sr['clue_errors']}/{sr['clues_total']} ({sr['clue_acc_pct']}%)", flush=True)
        if "extreme_stress_v7_full" in entry:
            sf = entry["extreme_stress_v7_full"]
            print(f"  Stress120 (+MAP) : solved={sf['boards_solved']}/120 ({sf['solve_rate_pct']}%) | clue_err={sf['clue_errors']}/{sf['clues_total']} ({sf['clue_acc_pct']}%) | MAP_saved={sf['map_saved_boards']}", flush=True)

        results[name] = entry
        del rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "v6" in results and "v7" in results:
        r6, r7 = results["v6"], results["v7"]
        e6_all = r6["legacy_4val_total_errors"]
        e7_all = r7["legacy_4val_total_errors"]
        v7_sum = {
            "legacy_4val_err_v6": e6_all,
            "legacy_4val_err_v7": e7_all,
            "legacy_4val_err_reduction_x": round(e6_all / max(e7_all, 1), 2),
            "font660_err_reduction_x": round(r6["v3_660font_val"]["errors"] / max(r7["v3_660font_val"]["errors"], 1), 2),
            "unseen_hw_err_v6": r6["unseen_hw_test"]["errors"],
            "unseen_hw_err_v7": r7["unseen_hw_test"]["errors"],
            "unseen_hw_err_reduction_x": round(r6["unseen_hw_test"]["errors"] / max(r7["unseen_hw_test"]["errors"], 1), 2),
            "v7_val_err_reduction_x": round(r6["v7_apex_val"]["errors"] / max(r7["v7_apex_val"]["errors"], 1), 2) if "v7_apex_val" in r6 else None,
            "stress120_fail_v6": r6["extreme_stress_raw"]["boards_failed"],
            "stress120_fail_v7": r7["extreme_stress_v7_full"]["boards_failed"],
            "stress120_fail_reduction_x": round(
                r6["extreme_stress_raw"]["boards_failed"] / max(r7["extreme_stress_v7_full"]["boards_failed"], 1), 2
            ),
            "stress120_clue_err_reduction_x": round(
                r6["extreme_stress_raw"]["clue_errors"] / max(r7["extreme_stress_v7_full"]["clue_errors"], 1), 2
            ),
        }
        results["v7_vs_v6_summary"] = v7_sum
        print("\n=== v7 vs v6 HEAD-TO-HEAD SUMMARY ===", flush=True)
        print(json.dumps(v7_sum, indent=2), flush=True)

    out_json = ROOT / "reports/v7_vs_v6_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {out_json}", flush=True)

    if all(k in results for k in ("v4", "v5", "v6", "v7")):
        labels = [
            "660-Font\n(6,600)",
            "Unseen HW\n(12,007)",
            "4-Val Combined\n(30,800)",
            "v7 Apex Val\n(11,000)",
            "Real HW\n(160 clues)",
            "Extreme Stress\n(120 boards)",
        ]

        def _vals(m: dict, is_v7: bool = False) -> list[float]:
            st = m.get("extreme_stress_v7_full" if is_v7 else "extreme_stress_raw")
            st_pct = st["solve_rate_pct"] if st else 95.0
            return [
                m["v3_660font_val"]["acc_pct"],
                m["unseen_hw_test"]["acc_pct"],
                m["legacy_4val_acc_pct"],
                m.get("v7_apex_val", m["v6_paper_val"])["acc_pct"],
                m["real_handwritten_boards"]["total_clues_pct"],
                st_pct,
            ]

        fig, ax = plt.subplots(figsize=(12.2, 5.4), dpi=150)
        fig.patch.set_facecolor("#F7F6F2")
        ax.set_facecolor("#FFFFFF")
        x = np.arange(len(labels))
        w = 0.20
        v4a = _vals(results["v4"])
        v5a = _vals(results["v5"])
        v6a = _vals(results["v6"])
        v7a = _vals(results["v7"], is_v7=True)

        # Plot v4/v5 only on non-stress columns (or hide stress bar for v4/v5 where not run)
        ax.bar(x[:5] - 1.5 * w, v4a[:5], w, label="v4 (2-Arch 48×48)", color="#D1D5DB")
        ax.bar(x[:5] - 0.5 * w, v5a[:5], w, label="v5 (3-Arch 48×48)", color="#93C5FD")
        ax.bar(x + 0.5 * w, v6a, w, label="v6 (3-Arch Paper 48×48)", color="#3B82F6")
        b7 = ax.bar(x + 1.5 * w, v7a, w, label="v7 Apex (4-Arch 64→48 + MAP)", color="#1D4ED8")

        low_y = min(97.0, min(v4a[:5] + v5a[:5] + v6a + v7a) - 0.6)
        ax.set_ylim(max(95.0, low_y), 100.6)
        ax.set_ylabel("Accuracy / Solve Rate (%)", fontsize=10.5, fontweight="bold")
        ax.set_title("Head-to-Head Benchmark: Model v7 Apex (4-Arch 64→48 + MAP) vs v6 vs v5 vs v4", fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", loc="lower left", fontsize=8.5)
        for bar in b7:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D4ED8", xytext=(0, 3), textcoords="offset points")
        plt.tight_layout()
        out_png = ROOT / "reports/v7_vs_v6_benchmark.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"Saved Chart -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
