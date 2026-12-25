"""
Universal Evaluation & Report Generator (ResNet-SE CNN vs HOG-KNN):
- Validation accuracy & Confusion Matrix across 11 classes (0..9 + class 10 noise) on 19,321 val samples (391 fonts + colored + MNIST)
- 60-Board 9x9 End-to-End Benchmark across 6 scenarios (Light, Dark, Rainbow Colored, Perspective Tilt, Shadow, Blur/Noise)
- Multi-Size N x N Benchmark (3x3, 4x4, 6x6, 12x12, 16x16, 25x25)
Saves all figures & summary reports into reports/.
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
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.digit_models import NUM_CLASSES
from core.lab_visualizer import generate_syllabus_lab_panels
from core.pipeline import SudokuPipeline
from evaluation.synthetic_boards import generate_benchmark_suite, generate_multi_size_cases


def _plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    labels = [str(i) for i in range(10)] + ["Noise"]
    plt.figure(figsize=(8.8, 7.2), dpi=160)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=True)
    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("True Class", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _save_pipeline_showcase(pipeline: SudokuPipeline, sample_bgr: np.ndarray, out_path: Path) -> None:
    res = pipeline.solve_image(sample_bgr, model_name="cnn", include_debug=True)
    panels = [
        ("1. Anh Goc (Chu Mau + Nghieng)", sample_bgr),
        ("2. Tien Xu Ly + CLAHE (Ch.1-3)", res.debug_images_bgr.get("step1_clahe", sample_bgr)),
        ("3. Histogram Truoc & Sau CLAHE (Ch.3)", res.debug_images_bgr.get("step2_histogram", sample_bgr)),
        ("4. Contour + Convex Hull + 4 Goc (Ch.4-5)", res.debug_images_bgr.get("step4_contour_hull", sample_bgr)),
        ("5. Tach Mau CIE-Lab & Nhan Dang ResNet-SE", res.debug_images_bgr.get("step6_ocr_grid", sample_bgr)),
        ("6. Ve Nguoc Dap An Len Anh Goc", res.overlay_bgr if res.overlay_bgr is not None else sample_bgr),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=160)
    fig.patch.set_facecolor("#111622")
    for ax, (title, bgr) in zip(axes.flat, panels):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")
    plt.suptitle("QUY TRINH XU LY ANH & GIAI SUDOKU DA KICH THUOC / CHU MAU (NMXLA)", color="#6EE7B7", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close()


def _save_syllabus_lab_figure(sample_bgr: np.ndarray, out_path: Path) -> None:
    lab = generate_syllabus_lab_panels(sample_bgr)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)
    fig.patch.set_facecolor("#111622")
    items = [
        ("Chuong 2: Loc Khong Gian (Gaussian / Median / Bilateral)", lab["spatial_filters"]),
        ("Chuong 1-3: Kenh HSV-V, Gamma, EqualizeHist & CLAHE", lab["contrast_enhancement"]),
        ("Chuong 2 & 4: Phan Nguong (Simple / Otsu / Adaptive)", lab["thresholding"]),
        ("Chuong 4: 5 Toan Tu Phat Hien Bien (Prewitt / Sobel / Canny / Laplace / Scharr)", lab["edge_detectors"]),
    ]
    for ax, (title, bgr) in zip(axes.flat, items):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, color="white", fontsize=10.5, fontweight="bold", pad=6)
        ax.axis("off")
    plt.suptitle("SO SANH TRUC QUAN CAC THUAT TOAN TRONG DE CUONG NHAP MON XU LY ANH", color="#60A5FA", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close()


def _plot_model_comparison(results: dict, out_path: Path) -> None:
    scenarios = list(results["scenarios"].keys())
    pretty = {
        "light_screenshot": "Light\nScreen",
        "dark_screenshot": "Dark\nMode",
        "colored_rainbow": "Colored\nRainbow",
        "perspective_tilt": "Persp.\nTilt",
        "shadow_lowlight": "Shadow /\nLow-Light",
        "blur_noise": "Blur &\nNoise",
    }
    x = np.arange(len(scenarios))
    width = 0.35

    cnn_rates = [results["scenarios"][s]["cnn"]["solve_rate"] * 100 for s in scenarios]
    knn_rates = [results["scenarios"][s]["knn"]["solve_rate"] * 100 for s in scenarios]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    b1 = ax1.bar(x - width / 2, cnn_rates, width, label="ResNet-SE CNN (PyTorch)", color="#10B981")
    b2 = ax1.bar(x + width / 2, knn_rates, width, label="KNN (HOG + Pixels)", color="#3B82F6")
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("End-to-End Board Solve Rate (%)")
    ax1.set_title("Ty le Giai Dung Bang Sudoku Theo 6 Kich Ban", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([pretty.get(s, s) for s in scenarios], fontsize=9)
    ax1.legend(loc="upper center", ncol=2, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)

    metrics = ["Val Digit\nAccuracy (%)", "End-to-End\nCell Acc (%)", "End-to-End\nSolve Rate (%)"]
    cnn_vals = [
        results["val_digit"]["cnn"]["accuracy"] * 100,
        results["overall"]["cnn"]["cell_accuracy"] * 100,
        results["overall"]["cnn"]["solve_rate"] * 100,
    ]
    knn_vals = [
        results["val_digit"]["knn"]["accuracy"] * 100,
        results["overall"]["knn"]["cell_accuracy"] * 100,
        results["overall"]["knn"]["solve_rate"] * 100,
    ]
    xm = np.arange(len(metrics))
    b3 = ax2.bar(xm - width / 2, cnn_vals, width, label="ResNet-SE CNN", color="#10B981")
    b4 = ax2.bar(xm + width / 2, knn_vals, width, label="KNN (HOG + Pixels)", color="#3B82F6")
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Tong Hop Hieu Nang: ResNet-SE CNN vs KNN", fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics)
    ax2.legend(loc="upper center", ncol=2, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def run_benchmark() -> dict:
    reports_dir = ROOT_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = reports_dir / "sample_inputs"
    sample_dir.mkdir(parents=True, exist_ok=True)

    pipeline = SudokuPipeline(models_dir=ROOT_DIR / "saved_models")
    ds_path = ROOT_DIR / "data" / "sudoku_digits_v2.npz"
    data = np.load(ds_path, allow_pickle=True)
    X_val = data["X_val"].astype(np.float32) / 255.0
    y_val = data["y_val"]

    # Sample 6,600 for KNN val speed, full 19,321 for CNN!
    rng = np.random.default_rng(42)
    knn_idx = rng.choice(len(X_val), size=min(6600, len(X_val)), replace=False)

    val_digit_metrics: dict[str, dict] = {}
    for model_name in ("cnn", "knn"):
        rec = pipeline.recognizers.get(model_name)
        Xv = X_val if model_name == "cnn" else X_val[knn_idx]
        yv = y_val if model_name == "cnn" else y_val[knn_idx]
        t0 = time.perf_counter()
        preds_all: list[int] = []
        bs = 512 if model_name == "cnn" else 256
        for i in range(0, len(Xv), bs):
            p, _ = rec.predict_batch(Xv[i : i + bs], use_tta=False)
            preds_all.extend(p)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        y_pred = np.array(preds_all, dtype=np.int64)
        acc = float(accuracy_score(yv, y_pred))
        f1 = float(f1_score(yv, y_pred, average="macro"))
        ms_per_81 = (elapsed_ms / max(len(Xv), 1)) * 81.0

        val_digit_metrics[model_name] = {
            "val_samples": int(len(Xv)),
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "ms_per_81_cells": round(ms_per_81, 2),
        }
        _plot_confusion_matrix(
            yv,
            y_pred,
            f"Confusion Matrix - {model_name.upper()} 11 Classes (Val Acc = {acc*100:.2f}%)",
            reports_dir / f"confusion_matrix_{model_name}.png",
        )
        print(f"[VAL {model_name.upper()}] n={len(Xv)} | acc={acc*100:.2f}% | macro_f1={f1*100:.2f}% | ~{ms_per_81:.1f}ms / 81 cells")

    # 2. End-to-End 60-board benchmark across 6 scenarios
    cases = generate_benchmark_suite(seed=123)
    scenario_names = ("light_screenshot", "dark_screenshot", "colored_rainbow", "perspective_tilt", "shadow_lowlight", "blur_noise")
    scenario_stats: dict[str, dict] = {}
    overall_acc = {
        m: {"boards": 0, "detected": 0, "solved_exact": 0, "cells_ok": 0, "cells_total": 0, "latencies": []}
        for m in ("cnn", "knn")
    }

    saved_sample = set()
    for case in cases:
        if case.scenario not in saved_sample:
            cv2.imwrite(str(sample_dir / f"{case.scenario}.jpg"), case.image_bgr)
            saved_sample.add(case.scenario)

    for sc in scenario_names:
        sc_cases = [c for c in cases if c.scenario == sc]
        scenario_stats[sc] = {}
        for m in ("cnn", "knn"):
            detected_cnt, solved_exact, cells_ok, cells_total = 0, 0, 0, 0
            latencies = []
            for case in sc_cases:
                out = pipeline.solve_image(case.image_bgr, model_name=m, include_debug=False)
                latencies.append(out.timing_ms.get("total", 0.0))
                if out.status != "board_not_found" and out.detected_board is not None and out.grid_size == case.grid_size:
                    detected_cnt += 1
                    for r in range(case.grid_size):
                        for c in range(case.grid_size):
                            cells_total += 1
                            if out.detected_board[r][c] == case.puzzle[r][c]:
                                cells_ok += 1
                    if out.status == "solved" and out.solved_board == case.solution:
                        solved_exact += 1
                else:
                    cells_total += case.grid_size * case.grid_size

            scenario_stats[sc][m] = {
                "total_boards": len(sc_cases),
                "detect_rate": round(detected_cnt / len(sc_cases), 4),
                "cell_accuracy": round(cells_ok / max(cells_total, 1), 4),
                "solve_rate": round(solved_exact / len(sc_cases), 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
            }
            ov = overall_acc[m]
            ov["boards"] += len(sc_cases)
            ov["detected"] += detected_cnt
            ov["solved_exact"] += solved_exact
            ov["cells_ok"] += cells_ok
            ov["cells_total"] += cells_total
            ov["latencies"].extend(latencies)
            print(
                f"  [{sc:17s} | {m.upper()}] detect={detected_cnt}/{len(sc_cases)} | "
                f"cell_acc={cells_ok/cells_total*100:.2f}% | solve={solved_exact}/{len(sc_cases)} | "
                f"avg={np.mean(latencies):.1f}ms"
            )

    # 3. Multi-Size Auto-Detect Benchmark (3x3, 4x4, 6x6, 12x12, 16x16, 25x25)
    multi_cases = generate_multi_size_cases(seed=321)
    multi_stats: dict[str, dict] = {}
    for mc in multi_cases:
        cv2.imwrite(str(sample_dir / f"sudoku_{mc.grid_size}x{mc.grid_size}.jpg"), mc.image_bgr)
        out = pipeline.solve_image(mc.image_bgr, model_name="cnn", include_debug=False)
        n = mc.grid_size
        ok_cells = 0
        if out.detected_board is not None and out.grid_size == n:
            ok_cells = sum(1 for r in range(n) for c in range(n) if out.detected_board[r][c] == mc.puzzle[r][c])
        multi_stats[f"{n}x{n}"] = {
            "detected_grid_size": out.grid_size,
            "status": out.status,
            "cell_accuracy": round(ok_cells / float(n * n), 4),
            "latency_ms": out.timing_ms.get("total", 0.0),
        }
        print(
            f"  [MULTI-SIZE {n:2d}x{n:<2d}] auto_N={out.grid_size} | status={out.status} | "
            f"cell_acc={ok_cells/(n*n)*100:.2f}% | {out.timing_ms.get('total', 0.0):.1f}ms"
        )

    overall_summary = {}
    for m in ("cnn", "knn"):
        ov = overall_acc[m]
        overall_summary[m] = {
            "total_boards": ov["boards"],
            "detect_rate": round(ov["detected"] / ov["boards"], 4),
            "cell_accuracy": round(ov["cells_ok"] / max(ov["cells_total"], 1), 4),
            "solve_rate": round(ov["solved_exact"] / ov["boards"], 4),
            "avg_latency_ms": round(float(np.mean(ov["latencies"])), 2),
        }

    results = {
        "device": pipeline.recognizers.device_info(),
        "val_digit": val_digit_metrics,
        "scenarios": scenario_stats,
        "multi_size": multi_stats,
        "overall": overall_summary,
    }
    (reports_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    _plot_model_comparison(results, reports_dir / "model_comparison.png")
    rainbow_case = next(c for c in cases if c.scenario == "colored_rainbow")
    shadow_case = next(c for c in cases if c.scenario == "shadow_lowlight")
    _save_pipeline_showcase(pipeline, rainbow_case.image_bgr, reports_dir / "pipeline_showcase.png")
    _save_syllabus_lab_figure(shadow_case.image_bgr, reports_dir / "syllabus_lab_comparison.png")

    md_lines = [
        "# Kết quả Thực nghiệm Toàn diện: ResNet-SE CNN (391 Fonts + Màu + MNIST) vs KNN",
        "",
        f"- **Thiết bị:** `{results['device']}`",
        "- **Tập dữ liệu:** 161.000 mẫu (`32×32`, 11 lớp `0–9` + nhiễu), 391 font hệ thống + mô phỏng màu CIE-Lab ΔE + 60.000 MNIST",
        "",
        "## 1. Đánh giá Tập Validation Chữ số (11 lớp: 0–9 + Noise)",
        "",
        "| Mô hình | Validation Accuracy | Macro F1-Score | Thời gian 81 ô |",
        "| :--- | :---: | :---: | :---: |",
        f"| **ResNet-SE CNN (PyTorch CUDA)** | **{val_digit_metrics['cnn']['accuracy']*100:.2f}%** | {val_digit_metrics['cnn']['macro_f1']*100:.2f}% | {val_digit_metrics['cnn']['ms_per_81_cells']:.1f} ms |",
        f"| **KNN (580-dim HOG + Pixels)** | **{val_digit_metrics['knn']['accuracy']*100:.2f}%** | {val_digit_metrics['knn']['macro_f1']*100:.2f}% | {val_digit_metrics['knn']['ms_per_81_cells']:.1f} ms |",
        "",
        "## 2. Đánh giá End-to-End 60 Ảnh (6 Kịch bản gồm Chữ số Có màu)",
        "",
        "| Kịch bản | CNN Cell Acc | CNN Solve Rate | CNN Latency | KNN Cell Acc | KNN Solve Rate | KNN Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sc in scenario_names:
        c_s, k_s = scenario_stats[sc]["cnn"], scenario_stats[sc]["knn"]
        md_lines.append(
            f"| `{sc}` | {c_s['cell_accuracy']*100:.2f}% | **{c_s['solve_rate']*100:.0f}%** | {c_s['avg_latency_ms']:.1f} ms "
            f"| {k_s['cell_accuracy']*100:.2f}% | **{k_s['solve_rate']*100:.0f}%** | {k_s['avg_latency_ms']:.1f} ms |"
        )
    c_ov, k_ov = overall_summary["cnn"], overall_summary["knn"]
    md_lines.extend([
        f"| **TỔNG HỢP (60 ảnh)** | **{c_ov['cell_accuracy']*100:.2f}%** | **{c_ov['solve_rate']*100:.1f}%** | **{c_ov['avg_latency_ms']:.1f} ms** "
        f"| **{k_ov['cell_accuracy']*100:.2f}%** | **{k_ov['solve_rate']*100:.1f}%** | **{k_ov['avg_latency_ms']:.1f} ms** |",
        "",
        "## 3. Tự động Nhận diện Đa Kích thước N×N (Auto-Detect)",
        "",
        "| Kích thước thật | Tự động nhận diện | Trạng thái giải | Độ chính xác từng ô | Thời gian |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for sz, st in multi_stats.items():
        md_lines.append(
            f"| **{sz}** | `{st['detected_grid_size']}×{st['detected_grid_size']}` | `{st['status']}` | {st['cell_accuracy']*100:.2f}% | {st['latency_ms']:.1f} ms |"
        )

    (reports_dir / "benchmark_summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[DONE] Saved universal benchmark reports into {reports_dir}")
    return results


if __name__ == "__main__":
    run_benchmark()
