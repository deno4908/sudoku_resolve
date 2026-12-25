"""
Comprehensive Head-to-Head Benchmark:
  Model v8 Ultra (6-Arch 18.8M + GPU Infinite >1B Stream + Bayesian Multi-Frame AR + MAP)
  vs Model v7 Apex (4-Arch) vs Model v6 (3-Arch)!

Includes TWO brand-new brutal out-of-distribution stress benchmarks targeting the user's exact request:
  1. EXTREME UGLY-HANDWRITING & CAMERA-AR PATCH HARD TEST (12,007 untouched MNIST+USPS Test digits
     corrupted with severe elastic warps, +-24 deg slant, motion blur, screen Moire, off-center AR shift,
     faded pencil pressure, & broken strokes — NEVER seen during training!)
  2. SHAKY HANDHELD CAMERA-AR VIDEO BENCHMARK (40 hard Sudoku boards x 4 shaky consecutive AR frames = 160 frames
     with directional motion blur, Moire screen glare, steep 35 deg tilt, ugly handwriting fonts, & quad jitter):
     compares v7 Single-Frame AR vs v8 (6-Arch + Multi-Frame Bayesian AR Fusion + MAP)!
  3. ALL standard suites (v8_val 11k, 660-Font 6.6k, Clean Unseen HW 12k, v7_val 11k, v6_paper 8.8k, 4 Real User Boards)

Outputs: reports/v8_vs_v7_results.json and reports/v8_vs_v7_benchmark.png
"""
from __future__ import annotations

import json
import math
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
from core.pipeline import ARMultiFrameFuser
from core.solver import solve_sudoku
from evaluation.benchmark_v4_vs_v3 import eval_npz, eval_real_boards, eval_sudoku_com_cell54
from evaluation.benchmark_v6_vs_v5 import USER_BAMBOO, eval_bamboo
from evaluation.extreme_stress_v7 import _apply_perspective_and_lighting, _discover_system_fonts, _render_base_board
from evaluation.synthetic_boards import generate_nxn_puzzle


def build_extreme_ugly_ar_hard_test(X_hw_clean: np.ndarray, seed: int = 88088) -> np.ndarray:
    """Create 12,007 severely degraded Ugly-Handwriting + Shaky Camera-AR test patches from untouched MNIST+USPS Test."""
    rng = np.random.default_rng(seed)
    out = np.empty_like(X_hw_clean)
    h, w = X_hw_clean.shape[1], X_hw_clean.shape[2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    for i in range(len(X_hw_clean)):
        im = X_hw_clean[i].astype(np.float32) / 255.0
        # 1. Strong elastic warp (wobbly ugly handwriting)
        dx = cv2.GaussianBlur(rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32), (11, 11), 3.6) * float(rng.uniform(3.2, 7.2))
        dy = cv2.GaussianBlur(rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32), (11, 11), 3.6) * float(rng.uniform(3.2, 7.2))
        im = cv2.remap(im, xx + dx, yy + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        # 2. Extreme slant, rotation, aspect squash & off-center AR crop shift
        ang = float(rng.uniform(-22.0, 22.0))
        shx = float(rng.uniform(-0.28, 0.28))
        sx = float(rng.uniform(0.70, 1.32))
        sy = float(rng.uniform(0.78, 1.22))
        tx = float(rng.uniform(-4.5, 4.5))
        ty = float(rng.uniform(-4.5, 4.5))
        m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        m[0, 0] *= sx; m[0, 1] += shx; m[0, 2] += tx
        m[1, 1] *= sy; m[1, 2] += ty
        im = cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)

        # 3. Camera AR directional motion blur (40%) or defocus blur (25%)
        rb = rng.random()
        if rb < 0.40:
            k = np.zeros((5, 5), dtype=np.float32)
            bm = int(rng.integers(0, 4))
            if bm == 0: k[2, :] = 0.2
            elif bm == 1: k[:, 2] = 0.2
            elif bm == 2: np.fill_diagonal(k, 0.2)
            else: np.fill_diagonal(np.fliplr(k), 0.2)
            im = cv2.filter2D(im, -1, k)
        elif rb < 0.65:
            im = cv2.GaussianBlur(im, (3, 3), sigmaX=float(rng.uniform(0.7, 1.3)))

        # 4. Uneven pencil pressure + Moire screen glare + ISO noise + stray AR edge line
        pgrid = cv2.resize(rng.uniform(0.32, 1.22, (4, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        im = np.clip(im * pgrid, 0.0, 1.0)
        if rng.random() < 0.30:
            freq = float(rng.uniform(0.35, 0.90))
            ang_m = float(rng.uniform(0, math.pi))
            moire = (0.5 + 0.5 * np.sin((xx * math.cos(ang_m) + yy * math.sin(ang_m)) * freq)) * 0.20
            im = np.clip(im + moire, 0.0, 1.0)
        if rng.random() < 0.35:
            im = np.clip(im + rng.normal(0.0, 0.04, (h, w)).astype(np.float32), 0.0, 1.0)
        if rng.random() < 0.25:
            side = int(rng.integers(0, 4))
            val = float(rng.uniform(0.35, 0.75))
            if side == 0: im[:2, :] = np.maximum(im[:2, :], val)
            elif side == 1: im[-2:, :] = np.maximum(im[-2:, :], val)
            elif side == 2: im[:, :2] = np.maximum(im[:, :2], val)
            else: im[:, -2:] = np.maximum(im[:, -2:], val)
        out[i] = np.clip(im * 255.0, 0, 255).astype(np.uint8)
    return out


def build_shaky_ar_video_suite(n_boards: int = 40, frames_per_board: int = 4, seed: int = 88440) -> list[dict]:
    """Generate 40 brutal handheld Camera AR multi-frame sequences (160 frames):
    Combines ugly/handwriting fonts, ruled notebook paper, heavy glare/Moire, steep 35 deg tilt, and per-frame motion blur!
    """
    rng = np.random.default_rng(seed)
    fonts = _discover_system_fonts()
    hw_fonts = [f for f in fonts if any(k in f.lower() for k in ("inkfree", "segoepr", "segoesc", "mvboli", "comic", "gabriola"))]
    suite = []
    for idx in range(n_boards):
        puz, _ = generate_nxn_puzzle(9, empty_ratio=0.54, seed=8800 + idx)
        base = _render_base_board(
            puz, rng, hw_fonts or fonts,
            dark=(idx % 4 == 3),
            colored=(idx % 4 == 3),
            ruled_lines=(idx % 3 == 0),
            pencil_notes=(idx % 4 == 2),
            faint_pencil=(idx % 2 == 0),
            board_px=576,
        )
        frames = []
        for f_i in range(frames_per_board):
            fr = _apply_perspective_and_lighting(
                base, rng,
                tilt_strength=float(rng.uniform(0.11, 0.17)),
                glare_shadow=True,
                blur_sigma=float(rng.uniform(0.85, 1.55)),
            )
            # Add handheld directional motion blur on shaky AR frames!
            if rng.random() < 0.65:
                klen = int(rng.choice([5, 7]))
                km = np.zeros((klen, klen), dtype=np.float32)
                if f_i % 2 == 0:
                    km[klen // 2, :] = 1.0 / klen
                else:
                    np.fill_diagonal(km, 1.0 / klen)
                fr = cv2.filter2D(fr, -1, km)
            # Occasional laptop screen Moire wave
            if idx % 3 == 1:
                fh, fw = fr.shape[:2]
                yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
                wave = (np.sin((xx * 0.25 + yy * 0.18) + f_i * 1.1) * 14.0)[:, :, None]
                fr = np.clip(fr.astype(np.float32) + wave, 0, 255).astype(np.uint8)
            frames.append(fr)
        suite.append({"puzzle": puz, "frames": frames})
    return suite


def eval_shaky_ar_suite(rec: CNNDigitRecognizer, suite: list[dict], use_v8_fusion: bool = False) -> dict:
    """Evaluate single-frame AR (v7 baseline) vs Multi-Frame Bayesian Fusion + MAP (v8)."""
    total_seqs = len(suite)
    solved_seqs = 0
    exact_seqs = 0
    total_frames = 0
    solved_frames = 0
    clues_ok_sum = 0
    clues_tot_sum = 0

    for item in suite:
        gt = item["puzzle"]
        c_tot = sum(1 for r in range(9) for c in range(9) if gt[r][c] > 0)
        fuser = ARMultiFrameFuser(ema_alpha=0.46)
        seq_solved = False
        seq_exact = False
        best_c_ok = 0

        for fr in item["frames"]:
            total_frames += 1
            det = detect_and_warp_board(fr, forced_grid_size=9)
            if not det.found or det.warped_bgr is None:
                continue
            cells, _ = extract_nxn_cells(det.warped_bgr, grid_size=9, patch_size=rec.patch_size)
            flat, spans = [], []
            for cell in cells:
                if not cell.is_empty and cell.digit_patches:
                    s = len(flat)
                    flat.extend(cell.digit_patches)
                    spans.append((cell.row, cell.col, s, len(flat)))

            board = [[0] * 9 for _ in range(9)]
            cell_probs: dict[tuple[int, int], np.ndarray] = {}
            if flat:
                probs = rec.predict_proba_batch(np.stack(flat, 0), use_tta=use_v8_fusion, tta_threshold=0.68, allow_zero=False)
                preds = np.argmax(probs, axis=1).tolist()
                confs = [float(probs[i, p]) for i, p in enumerate(preds)]
                for r, c, s, e in spans:
                    if (e - s) == 1:
                        cell_probs[(r, c)] = probs[s]
                        if preds[s] != rec.noise_class and confs[s] >= 0.40 and 1 <= preds[s] <= 9:
                            board[r][c] = int(preds[s])

            if use_v8_fusion:
                board, sres, _ = fuser.fuse_and_solve(9, det.box_rows, det.box_cols, det.quad_normalized, cell_probs, noise_class=rec.noise_class)
            else:
                sres = solve_sudoku(board, box_rows=det.box_rows, box_cols=det.box_cols, max_nodes=30_000, timeout_sec=0.35)

            c_ok = sum(1 for r in range(9) for c in range(9) if gt[r][c] > 0 and board[r][c] == gt[r][c])
            if c_ok > best_c_ok:
                best_c_ok = c_ok
            if sres.solved:
                solved_frames += 1
                seq_solved = True
                if c_ok == c_tot:
                    seq_exact = True

        clues_tot_sum += c_tot
        clues_ok_sum += best_c_ok
        if seq_solved:
            solved_seqs += 1
        if seq_exact:
            exact_seqs += 1

    return {
        "sequences_total": total_seqs,
        "sequences_solved": solved_seqs,
        "sequences_exact": exact_seqs,
        "sequences_failed": total_seqs - solved_seqs,
        "seq_solve_rate_pct": round(solved_seqs / max(total_seqs, 1) * 100.0, 2),
        "frames_total": total_frames,
        "frames_solved": solved_frames,
        "frame_solve_rate_pct": round(solved_frames / max(total_frames, 1) * 100.0, 2),
        "best_clue_acc_pct": round(clues_ok_sum / max(clues_tot_sum, 1) * 100.0, 2),
        "best_clue_errors": clues_tot_sum - clues_ok_sum,
    }


def main() -> None:
    models = {
        "v6": ROOT / "saved_models/v3_checkpoint/digit_cnn_v6_final_backup.pt",
        "v7": ROOT / "saved_models/v7_checkpoint/digit_cnn_v7_final_backup.pt",
        "v8": ROOT / "saved_models/digit_cnn.pt",
    }

    v3 = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    X_v3, y_v3 = v3["X_val"], v3["y_val"]
    v6 = np.load(ROOT / "data/v6_val_sample.npz", allow_pickle=True)
    X_v6, y_v6 = v6["X_val"], v6["y_val"]
    v7 = np.load(ROOT / "data/v7_val_sample.npz", allow_pickle=True)
    X_v7, y_v7 = v7["X_val"], v7["y_val"]
    v8 = np.load(ROOT / "data/v8_val_sample.npz", allow_pickle=True)
    X_v8, y_v8 = v8["X_val"], v8["y_val"]
    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    X_hw, y_hw = hw["X_test"], hw["y_test"]

    print("Building 12,007 Extreme Ugly-Handwriting + Shaky-AR Hard Test patches...", flush=True)
    X_ugly_hard = build_extreme_ugly_ar_hard_test(X_hw, seed=88088)
    print("Building 40-board (160-frame) Shaky Handheld Camera AR Video Suite...", flush=True)
    ar_suite = build_shaky_ar_video_suite(n_boards=40, frames_per_board=4, seed=88440)

    results: dict = {}
    for name, ckpt_path in models.items():
        if not ckpt_path.exists():
            continue
        print(f"\n=== Benchmarking {name} ({ckpt_path.name}) ===", flush=True)
        rec = CNNDigitRecognizer(ckpt_path)
        entry: dict = {"arch": rec.arch}
        entry["v3_660font_val"] = eval_npz(rec, X_v3, y_v3)
        entry["unseen_hw_test"] = eval_npz(rec, X_hw, y_hw)
        entry["unseen_mnist_test"] = eval_npz(rec, X_hw[:10000], y_hw[:10000])
        entry["unseen_usps_test"] = eval_npz(rec, X_hw[10000:], y_hw[10000:])
        entry["ugly_hw_ar_hard_test"] = eval_npz(rec, X_ugly_hard, y_hw)
        entry["v6_paper_val"] = eval_npz(rec, X_v6, y_v6)
        entry["v7_apex_val"] = eval_npz(rec, X_v7, y_v7)
        entry["v8_ugly_ar_val"] = eval_npz(rec, X_v8, y_v8)
        entry["sudoku_com_cell54"] = eval_sudoku_com_cell54(rec)
        entry["real_handwritten_boards"] = eval_real_boards(rec)
        if USER_BAMBOO.exists():
            entry["bamboo_notes_board"] = eval_bamboo(rec)
        entry["shaky_ar_video_single"] = eval_shaky_ar_suite(rec, ar_suite, use_v8_fusion=False)
        if name == "v8":
            entry["shaky_ar_video_v8_fused"] = eval_shaky_ar_suite(rec, ar_suite, use_v8_fusion=True)

        print(f"  660-Font (6,600)    : {entry['v3_660font_val']}", flush=True)
        print(f"  Unseen HW (12,007)  : {entry['unseen_hw_test']} (M={entry['unseen_mnist_test']['errors']}, U={entry['unseen_usps_test']['errors']})", flush=True)
        print(f"  UGLY+AR HARD (12k)  : {entry['ugly_hw_ar_hard_test']}", flush=True)
        print(f"  v8 Ugly/AR Val (11k): {entry['v8_ugly_ar_val']}", flush=True)
        print(f"  Real HW (160)       : {entry['real_handwritten_boards']['total_clues_ok']}/160 ({entry['real_handwritten_boards']['total_clues_pct']}%)", flush=True)
        print(f"  AR Video (single)   : {entry['shaky_ar_video_single']}", flush=True)
        if "shaky_ar_video_v8_fused" in entry:
            print(f"  AR Video (v8 FUSED) : {entry['shaky_ar_video_v8_fused']}", flush=True)

        results[name] = entry
        del rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "v7" in results and "v8" in results:
        r7, r8 = results["v7"], results["v8"]
        u7, u8 = r7["ugly_hw_ar_hard_test"]["errors"], r8["ugly_hw_ar_hard_test"]["errors"]
        v8v7, v8v8 = r7["v8_ugly_ar_val"]["errors"], r8["v8_ugly_ar_val"]["errors"]
        ar7_fail = r7["shaky_ar_video_single"]["sequences_failed"]
        ar8_fail = r8["shaky_ar_video_v8_fused"]["sequences_failed"]
        ar7_cerr = r7["shaky_ar_video_single"]["best_clue_errors"]
        ar8_cerr = r8["shaky_ar_video_v8_fused"]["best_clue_errors"]
        results["v8_vs_v7_summary"] = {
            "ugly_hard_err_v7": u7,
            "ugly_hard_err_v8": u8,
            "ugly_hard_err_reduction_x": round(u7 / max(u8, 1), 2),
            "v8_val_err_v7": v8v7,
            "v8_val_err_v8": v8v8,
            "v8_val_err_reduction_x": round(v8v7 / max(v8v8, 1), 2),
            "ar_video_seq_fail_v7": ar7_fail,
            "ar_video_seq_fail_v8": ar8_fail,
            "ar_video_fail_reduction_x": round(ar7_fail / max(ar8_fail, 1), 2) if ar7_fail > 0 else 1.0,
            "ar_video_clue_err_v7": ar7_cerr,
            "ar_video_clue_err_v8": ar8_cerr,
            "ar_video_clue_err_reduction_x": round(ar7_cerr / max(ar8_cerr, 1), 2) if ar7_cerr > 0 else 1.0,
            "unseen_hw_err_v7": r7["unseen_hw_test"]["errors"],
            "unseen_hw_err_v8": r8["unseen_hw_test"]["errors"],
            "font660_err_v7": r7["v3_660font_val"]["errors"],
            "font660_err_v8": r8["v3_660font_val"]["errors"],
        }
        print("\n=== v8 ULTRA vs v7 HEAD-TO-HEAD SUMMARY ===", flush=True)
        print(json.dumps(results["v8_vs_v7_summary"], indent=2), flush=True)

    out_json = ROOT / "reports/v8_vs_v7_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {out_json}", flush=True)

    if all(k in results for k in ("v6", "v7", "v8")):
        labels = [
            "660-Font\n(6,600)",
            "Unseen HW\n(12,007)",
            "Ugly+AR Hard\n(12,007)",
            "v8 Ugly/AR\nVal (11,000)",
            "AR Shaky Frames\n(160 frames)",
            "Real User HW\n(160 clues)",
        ]
        def _vals(m: dict, is_v8: bool = False) -> list[float]:
            ar_m = m["shaky_ar_video_v8_fused"] if is_v8 else m["shaky_ar_video_single"]
            return [
                m["v3_660font_val"]["acc_pct"],
                m["unseen_hw_test"]["acc_pct"],
                m["ugly_hw_ar_hard_test"]["acc_pct"],
                m["v8_ugly_ar_val"]["acc_pct"],
                ar_m["frame_solve_rate_pct"],
                m["real_handwritten_boards"]["total_clues_pct"],
            ]

        fig, ax = plt.subplots(figsize=(12.4, 5.4), dpi=150)
        fig.patch.set_facecolor("#F7F6F2")
        ax.set_facecolor("#FFFFFF")
        x = np.arange(len(labels))
        w = 0.25
        v6a = _vals(results["v6"])
        v7a = _vals(results["v7"])
        v8a = _vals(results["v8"], is_v8=True)

        ax.bar(x - w, v6a, w, label="v6 (3-Arch Paper)", color="#93C5FD")
        b7 = ax.bar(x, v7a, w, label="v7 Apex (4-Arch)", color="#3B82F6")
        b8 = ax.bar(x + w, v8a, w, label="v8 Ultra (6-Arch MoE + >1B GPU Stream + Bayesian AR)", color="#1D4ED8")

        low_y = min(78.0, min(v6a + v7a + v8a) - 7.0)
        ax.set_ylim(max(0.0, low_y), 104.0)
        ax.set_ylabel("Accuracy / AR Sequence Solve Rate (%)", fontsize=10.5, fontweight="bold")
        ax.set_title("Head-to-Head Benchmark: Model v8 Ultra (6-Arch MoE + Bayesian AR) vs v7 vs v6", fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", loc="lower left", fontsize=8.5)
        for bar in b7:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=7.5, color="#1E40AF", xytext=(0, 2), textcoords="offset points")
        for bar in b8:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D4ED8", xytext=(0, 3), textcoords="offset points")
        plt.tight_layout()
        out_png = ROOT / "reports/v8_vs_v7_benchmark.png"
        fig.savefig(out_png)
        plt.close(fig)
        print(f"Saved Chart -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
