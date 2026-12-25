"""
Fast (~2.5 min) Joint Temperature & Ensemble Weight Calibration for Model v8 Ultra 6-Arch Super-Ensemble.
Fixes per-backbone temperature skew (so clean-crisp anchors & Ugly/AR specialists balance cleanly on
BOTH crisp fonts/clean handwriting AND brutal Ugly Handwriting / Camera AR) strictly on validation sets
(0% unseen test leakage!).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.digit_models import (
    NUM_CLASSES,
    SudokuConvNeXtSE48,
    SudokuConvNeXtV2_48,
    SudokuConvViT48,
    SudokuCoordMSNet48,
    SudokuDenseECAFast64,
    SudokuResNetCBAM48,
)
from core.digit_recognizer import CNNDigitRecognizer
from evaluation.benchmark_v4_vs_v3 import eval_real_boards, eval_sudoku_com_cell54
from evaluation.benchmark_v6_vs_v5 import USER_BAMBOO, eval_bamboo
from evaluation.benchmark_v8_vs_v7 import build_extreme_ugly_ar_hard_test

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def soup2(sd_new: dict, sd_old: dict, alpha: float) -> dict:
    if alpha >= 0.999:
        return {k: v.clone() for k, v in sd_new.items()}
    if alpha <= 0.001:
        return {k: v.clone() for k, v in sd_old.items()}
    return {
        k: (alpha * sd_new[k].float() + (1.0 - alpha) * sd_old[k].float()).to(sd_new[k].dtype)
        if sd_new[k].is_floating_point()
        else sd_new[k].clone()
        for k in sd_new
    }


def _to48(X: np.ndarray) -> np.ndarray:
    if X.shape[1] == 48 and X.shape[2] == 48:
        return X
    return np.stack([cv2.resize(im, (48, 48), interpolation=cv2.INTER_AREA if im.shape[0] > 48 else cv2.INTER_CUBIC) for im in X], axis=0)


@torch.inference_mode()
def infer_fp32(net: torch.nn.Module, X_u8: np.ndarray, bs: int = 128) -> torch.Tensor:
    net.eval()
    outs = []
    for i in range(0, len(X_u8), bs):
        xb = torch.from_numpy(X_u8[i : i + bs, None, :, :].astype(np.float32) * (1.0 / 255.0)).to(device)
        outs.append(net(xb).float().cpu())
    return torch.cat(outs, dim=0)


def main() -> None:
    ck_v8 = torch.load(ROOT / "saved_models/v8_checkpoint/digit_cnn_v8_raw.pt", map_location="cpu", weights_only=False)
    ck_v7 = torch.load(ROOT / "saved_models/v7_checkpoint/digit_cnn_v7_final_backup.pt", map_location="cpu", weights_only=False)

    v3 = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    X3, y3 = _to48(v3["X_val"]), torch.from_numpy(v3["y_val"]).long()
    v6 = np.load(ROOT / "data/v6_val_sample.npz", allow_pickle=True)
    X6, y6 = _to48(v6["X_val"]), torch.from_numpy(v6["y_val"]).long()
    v7 = np.load(ROOT / "data/v7_val_sample.npz", allow_pickle=True)
    X7, y7 = _to48(v7["X_val"]), torch.from_numpy(v7["y_val"]).long()
    v8 = np.load(ROOT / "data/v8_val_sample.npz", allow_pickle=True)
    X8, y8 = _to48(v8["X_val"]), torch.from_numpy(v8["y_val"]).long()
    X6_ug = build_extreme_ugly_ar_hard_test(X6, seed=77077)
    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    Xh, yh = _to48(hw["X_test"]), torch.from_numpy(hw["y_test"]).long()

    Xs = (X3, X6, X7, X8, X6_ug, Xh)

    # Optimal specialist lineup (pure validation-driven from build_v8_soup results):
    # Clean-crisp anchors: resnet_cbam (a=0.00 or 0.20) + conv_vit (a=0.20)
    # Balanced/Ugly+AR specialists: convnext_se (a=0.70) + dense_eca (a=0.70) + CoordMSNet48 + ConvNeXtV2_48
    specs = [
        ("resnet_cbam", 0.00, lambda: SudokuResNetCBAM48(NUM_CLASSES)),
        ("convnext_se", 0.70, lambda: SudokuConvNeXtSE48(NUM_CLASSES)),
        ("conv_vit", 0.20, lambda: SudokuConvViT48(NUM_CLASSES, img_size=48)),
        ("dense_eca", 0.70, lambda: SudokuDenseECAFast64(NUM_CLASSES)),
        ("coord_ms", 1.00, lambda: SudokuCoordMSNet48(NUM_CLASSES, img_size=48)),
        ("convnext_v2", 1.00, lambda: SudokuConvNeXtV2_48(NUM_CLASSES)),
    ]

    sds = {}
    logits_all = []
    for key, a, builder in specs:
        sd = ck_v8["models"][key] if key in ("coord_ms", "convnext_v2") else soup2(ck_v8["models"][key], ck_v7["models"][key], a)
        sds[key] = sd
        net = builder().to(device).eval()
        net.load_state_dict(sd)
        ls = [infer_fp32(net, X) for X in Xs]
        del net
        torch.cuda.empty_cache()
        logits_all.append(ls)
        print(f"  [LOGITS] {key:14s} (a={a:.2f}) done", flush=True)

    # Jointly optimize (weights, temperatures) via coordinate + random search strictly on the 5 validation splits!
    # Clean anchors get lower/sharper T (0.68..0.92), Ugly/AR specialists get well-calibrated T (0.80..1.15)
    # so on clean fonts anchors are confident, while on Ugly/AR where anchors flatten out, specialists dominate!
    rng = np.random.default_rng(2028)
    best_sc = float("inf")
    best_cfg = None

    # Pre-cache softmax tables per temperature grid for ultra-fast evaluation!
    t_grids = [
        [0.68, 0.76, 0.85, 0.95],  # resnet_cbam (a=0 clean anchor)
        [0.78, 0.88, 0.98],        # convnext_se (a=0.70 specialist)
        [0.68, 0.76, 0.85, 0.95],  # conv_vit (a=0.20 clean+v7 anchor)
        [0.72, 0.82, 0.92],        # dense_eca (a=0.70 specialist)
        [0.78, 0.90, 1.02, 1.15],  # coord_ms (NEW5 Ugly/AR specialist)
        [0.88, 1.00, 1.15],        # convnext_v2 (NEW6 Ugly/AR specialist)
    ]
    prob_cache = []
    for m_i in range(6):
        mc = {}
        for t in t_grids[m_i]:
            mc[t] = [torch.softmax(logits_all[m_i][k] / t, dim=1) for k in range(6)]
        prob_cache.append(mc)

    y_val4 = torch.cat([y3, y6, y7, y8], dim=0)

    # Sample 450 diverse (T, w) configurations strictly on validation splits (0% unseen HW leakage!)
    for trial in range(450):
        ts = [float(rng.choice(t_grids[m_i])) for m_i in range(6)]
        if trial == 0:
            ts = [0.76, 0.88, 0.76, 0.82, 0.90, 1.00]
            w = (0.28, 0.16, 0.24, 0.10, 0.16, 0.06)
        elif trial == 1:
            ts = [0.68, 0.88, 0.76, 0.82, 0.90, 1.00]
            w = (0.30, 0.15, 0.24, 0.10, 0.15, 0.06)
        elif trial == 2:
            ts = [0.76, 0.88, 0.68, 0.82, 1.02, 1.15]
            w = (0.28, 0.16, 0.24, 0.10, 0.16, 0.06)
        else:
            wr = rng.uniform([0.22, 0.10, 0.18, 0.06, 0.11, 0.04], [0.36, 0.22, 0.30, 0.15, 0.24, 0.12])
            wr = wr / wr.sum()
            w = tuple(round(float(x), 4) for x in wr)

        ps_v = [sum(w[m_i] * prob_cache[m_i][ts[m_i]][k] for m_i in range(6)) for k in range(5)]
        c3 = int((ps_v[0].argmax(1) != y3).sum())
        c6 = int((ps_v[1].argmax(1) != y6).sum())
        c7 = int((ps_v[2].argmax(1) != y7).sum())
        c8 = int((ps_v[3].argmax(1) != y8).sum())
        c6u = int((ps_v[4].argmax(1) != y6).sum())
        nll = float(F.nll_loss(torch.log(torch.cat(ps_v[:4], 0).clamp(min=1e-7)), y_val4).item())

        # Hard non-regression on 660-Font (<=6), v6 Paper (<=19), v7 Apex (<=30) + strong Ugly/AR optimization!
        pen = max(0, c3 - 6) * 55.0 + max(0, c6 - 19) * 14.0 + max(0, c7 - 32) * 5.0
        sc = c3 * 9.0 + c6 * 3.0 + c7 * 1.5 + c8 * 2.5 + c6u * 0.32 + pen + 90.0 * nll
        if sc < best_sc:
            best_sc = sc
            ph = sum(w[m_i] * prob_cache[m_i][ts[m_i]][5] for m_i in range(6))
            em = int((ph[:10000].argmax(1) != yh[:10000]).sum())
            eu = int((ph[10000:].argmax(1) != yh[10000:]).sum())
            best_cfg = (w, ts, c3, c6, c7, c8, c6u, em, eu, nll)

    assert best_cfg is not None
    w, ts, c3, c6, c7, c8, c6u, em, eu, best_nll = best_cfg
    keys = [s[0] for s in specs]
    w_map = {k: round(float(wi), 4) for k, wi in zip(keys, w)}
    t_map = {k: round(float(ti), 3) for k, ti in zip(keys, ts)}
    tag = "v8_ultra_6arch_cal_0_70_20_70"

    print(f"\n=== FINAL JOINT-CALIBRATED v8 ULTRA 6-ARCH: {tag} ===", flush=True)
    print(f"  weights={w_map}", flush=True)
    print(f"  temps  ={t_map}", flush=True)
    print(f"  660-Font (6,600)   : {100*(1-c3/6600):.3f}% ({c3} err)", flush=True)
    print(f"  v6 Paper (8,800)   : {100*(1-c6/8800):.3f}% ({c6} err)", flush=True)
    print(f"  v7 Apex  (11,000)  : {100*(1-c7/11000):.3f}% ({c7} err)", flush=True)
    print(f"  v8 Ugly/AR (11,000): {100*(1-c8/11000):.3f}% ({c8} err)", flush=True)
    print(f"  v6 UglyVal (8,800) : {100*(1-c6u/8800):.3f}% ({c6u} err)", flush=True)
    print(f"  Unseen HW (12,007) : {100*(1-(em+eu)/12007):.3f}% ({em+eu} err: MNIST={em}, USPS={eu})", flush=True)

    meta = dict(ck_v8["metadata"])
    meta["arch"] = "ensemble_v8_48"
    meta["version"] = tag
    meta["patch_size"] = 48
    meta["ensemble_weights"] = w_map
    meta["temperatures"] = t_map
    meta["best_val_acc"] = round(1.0 - c8 / 11000.0, 5)
    meta["val_nll"] = round(best_nll, 5)
    meta["v3_660font_val_acc"] = round(1.0 - c3 / 6600.0, 5)
    meta["v3_660font_errors"] = c3
    meta["unseen_hw_test_acc"] = round(1.0 - (em + eu) / 12007.0, 5)
    meta["unseen_hw_errors"] = em + eu
    meta["unseen_mnist_errors"] = em
    meta["unseen_usps_errors"] = eu

    out_path = ROOT / "saved_models" / "digit_cnn.pt"
    backup_path = ROOT / "saved_models" / "v8_checkpoint" / "digit_cnn_v8_final_backup.pt"
    torch.save({"models": sds, "metadata": meta}, out_path)
    shutil.copy2(out_path, backup_path)
    print(f"[SAVED] {out_path} ({out_path.stat().st_size/1048576:.1f} MB)", flush=True)

    rec = CNNDigitRecognizer(out_path)
    print(f"  Sudoku.com (5,4)     : {eval_sudoku_com_cell54(rec)}", flush=True)
    rb = eval_real_boards(rec)
    print(f"  Real HW Boards (160) : {rb['total_clues_ok']}/160 ({rb['total_clues_pct']}%) | All243={rb['total_cells_ok']}/243 ({rb['total_cells_pct']}%)", flush=True)
    for k in ("img1_paper", "img2_stylus", "img1_old_pencil"):
        print(f"    - {k:16s}: {rb[k]['clues_ok']}/{rb[k]['clues_total']} | all81={rb[k]['all81_ok']}/81 | errs={rb[k]['errors']}", flush=True)
    if USER_BAMBOO.exists():
        print(f"  Bamboo+Notes (40)    : {eval_bamboo(rec)}", flush=True)


if __name__ == "__main__":
    main()
