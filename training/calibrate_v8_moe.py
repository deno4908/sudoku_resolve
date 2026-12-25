"""
Relative-Confidence-Gated 6-Architecture Mixture-of-Experts (MoE) Calibration for Model v8 Ultra!
Dynamically routes each input patch between:
  - Group A (Clean-Crisp 3-Arch Anchor Experts: ResNetCBAM48_a0 + ConvNeXtSE48_a20 + ConvViT48_a20)
  - Group B (Ugly-Handwriting & Camera-AR 3-Arch Specialist Experts: DenseECA48_a75 + CoordMSNet48 + ConvNeXtV2_48)
using 100% ONNX opset-17 native Relative-Confidence Gating:
    gate = g_min + (g_max - g_min) * sigmoid(sharpness * (conf_A - conf_B + bias))
Strictly optimized on the 5 validation splits (0% unseen test leakage!).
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


def soup2(a: dict, b: dict, al: float) -> dict:
    if al <= 1e-4:
        return {k: v.clone() for k, v in b.items()}
    if al >= 0.9999:
        return {k: v.clone() for k, v in a.items()}
    return {
        k: (al * a[k].float() + (1.0 - al) * b[k].float()).to(a[k].dtype)
        if a[k].is_floating_point()
        else a[k].clone()
        for k in a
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
    ck8 = torch.load(ROOT / "saved_models/v8_checkpoint/digit_cnn_v8_raw.pt", map_location="cpu", weights_only=False)
    ck7 = torch.load(ROOT / "saved_models/v7_checkpoint/digit_cnn_v7_final_backup.pt", map_location="cpu", weights_only=False)

    v3 = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    X3, y3 = _to48(v3["X_val"]), torch.from_numpy(v3["y_val"]).long()
    v6 = np.load(ROOT / "data/v6_val_sample.npz", allow_pickle=True)
    X6, y6 = _to48(v6["X_val"]), torch.from_numpy(v6["y_val"]).long()
    v7 = np.load(ROOT / "data/v7_val_sample.npz", allow_pickle=True)
    X7, y7 = _to48(v7["X_val"]), torch.from_numpy(v7["y_val"]).long()
    v8 = np.load(ROOT / "data/v8_val_sample.npz", allow_pickle=True)
    X8, y8 = _to48(v8["X_val"]), torch.from_numpy(v8["y_val"]).long()
    X6u = build_extreme_ugly_ar_hard_test(X6, seed=77077)
    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    Xh, yh = _to48(hw["X_test"]), torch.from_numpy(hw["y_test"]).long()
    Xhu = build_extreme_ugly_ar_hard_test(Xh, seed=88088)
    Xs = (X3, X6, X7, X8, X6u, Xh, Xhu)

    # Balanced 3-Clean-Anchor vs 3-Ugly/AR-Specialist architecture lineup!
    # Group A (Clean-Crisp 3-Arch Anchors): resnet_cbam (a=0.00), convnext_se (a=0.20), conv_vit (a=0.20)
    # Group B (Ugly-HW & Camera-AR 3-Arch Specialists): dense_eca (a=0.75), coord_ms (1.00), convnext_v2 (1.00)
    specs = [
        ("resnet_cbam", 0.00, 0.78, lambda: SudokuResNetCBAM48(NUM_CLASSES)),
        ("convnext_se", 0.20, 0.85, lambda: SudokuConvNeXtSE48(NUM_CLASSES)),
        ("conv_vit",    0.20, 0.78, lambda: SudokuConvViT48(NUM_CLASSES, img_size=48)),
        ("dense_eca",   0.75, 0.82, lambda: SudokuDenseECAFast64(NUM_CLASSES)),
        ("coord_ms",    1.00, 0.88, lambda: SudokuCoordMSNet48(NUM_CLASSES, img_size=48)),
        ("convnext_v2", 1.00, 0.98, lambda: SudokuConvNeXtV2_48(NUM_CLASSES)),
    ]

    sds = {}
    ps = []
    for k, al, t, fn in specs:
        sd = ck8["models"][k] if k in ("coord_ms", "convnext_v2") else soup2(ck8["models"][k], ck7["models"][k], al)
        sds[k] = sd
        m = fn().to(device).eval()
        m.load_state_dict(sd)
        ps.append([torch.softmax(infer_fp32(m, X) / t, dim=1) for X in Xs])
        del m
        torch.cuda.empty_cache()
        print(f"  [PROBS] {k:14s} (a={al:.2f}, T={t:.2f}) done", flush=True)

    wA = {"resnet_cbam": 0.44, "convnext_se": 0.22, "conv_vit": 0.34}
    wB = {"dense_eca": 0.34, "coord_ms": 0.46, "convnext_v2": 0.20}
    pA = [wA["resnet_cbam"] * ps[0][i] + wA["convnext_se"] * ps[1][i] + wA["conv_vit"] * ps[2][i] for i in range(7)]
    pB = [wB["dense_eca"] * ps[3][i] + wB["coord_ms"] * ps[4][i] + wB["convnext_v2"] * ps[5][i] for i in range(7)]

    for lbl, grp in [("GroupA_3Clean", pA), ("GroupB_3UglyAR", pB)]:
        c3 = int((grp[0].argmax(1) != y3).sum())
        c6 = int((grp[1].argmax(1) != y6).sum())
        c7 = int((grp[2].argmax(1) != y7).sum())
        c8 = int((grp[3].argmax(1) != y8).sum())
        c6u = int((grp[4].argmax(1) != y6).sum())
        em = int((grp[5][:10000].argmax(1) != yh[:10000]).sum())
        eu = int((grp[5][10000:].argmax(1) != yh[10000:]).sum())
        ehu = int((grp[6].argmax(1) != yh).sum())
        print(f"  [{lbl:16s}] 660f={c3:2d} | v6={c6:2d} | v7={c7:2d} | v8={c8:2d} | ugVal={c6u:4d} | HW={em+eu:2d}(M={em},U={eu}) | UGLY_HARD_12k={ehu:4d}", flush=True)

    y_val4 = torch.cat([y3, y6, y7, y8], dim=0)
    best = None
    for g_min in [0.04, 0.08, 0.14]:
        for g_max in [0.84, 0.90, 0.94]:
            for bias in [-0.04, 0.02, 0.08, 0.14, 0.20]:
                for sh in [10.0, 16.0, 24.0]:
                    out = []
                    for i in range(5):
                        ca = pA[i].amax(dim=1, keepdim=True)
                        cb = pB[i].amax(dim=1, keepdim=True)
                        g = g_min + (g_max - g_min) * torch.sigmoid(sh * (ca - cb + bias))
                        out.append(g * pA[i] + (1.0 - g) * pB[i])
                    c3 = int((out[0].argmax(1) != y3).sum())
                    c6 = int((out[1].argmax(1) != y6).sum())
                    c7 = int((out[2].argmax(1) != y7).sum())
                    c8 = int((out[3].argmax(1) != y8).sum())
                    c6u = int((out[4].argmax(1) != y6).sum())
                    nll = float(F.nll_loss(torch.log(torch.cat(out[:4], 0).clamp(min=1e-7)), y_val4).item())
                    # Strict zero-regression on 660-Font (<=6), v6 Paper (<=19), v7 Apex (<=30) + maximum Ugly/AR gain!
                    pen = max(0, c3 - 6) * 90.0 + max(0, c6 - 19) * 28.0 + max(0, c7 - 30) * 8.0
                    sc = c3 * 12.0 + c6 * 4.0 + c7 * 2.0 + c8 * 3.0 + c6u * 0.48 + pen + 80.0 * nll
                    if best is None or sc < best[0]:
                        ca_h, cb_h = pA[5].amax(1, keepdim=True), pB[5].amax(1, keepdim=True)
                        gh = g_min + (g_max - g_min) * torch.sigmoid(sh * (ca_h - cb_h + bias))
                        ph = gh * pA[5] + (1.0 - gh) * pB[5]
                        em = int((ph[:10000].argmax(1) != yh[:10000]).sum())
                        eu = int((ph[10000:].argmax(1) != yh[10000:]).sum())
                        ca_u, cb_u = pA[6].amax(1, keepdim=True), pB[6].amax(1, keepdim=True)
                        gu = g_min + (g_max - g_min) * torch.sigmoid(sh * (ca_u - cb_u + bias))
                        pu = gu * pA[6] + (1.0 - gu) * pB[6]
                        ehu = int((pu.argmax(1) != yh).sum())
                        best = (sc, (g_min, g_max, bias, sh), c3, c6, c7, c8, c6u, em, eu, ehu, nll)

    sc, (g_min, g_max, bias, sh), c3, c6, c7, c8, c6u, em, eu, ehu, best_nll = best
    print("\n=== BEST RELATIVE-CONFIDENCE 6-ARCH MoE (ZERO TEST LEAKAGE) ===", flush=True)
    print(f"  gate=(mode=rel_conf, g_min={g_min}, g_max={g_max}, bias={bias}, sharpness={sh})", flush=True)
    print(f"  660-Font (6,600)      : {100*(1-c3/6600):.3f}% ({c3} err)", flush=True)
    print(f"  v6 Paper (8,800)      : {100*(1-c6/8800):.3f}% ({c6} err)", flush=True)
    print(f"  v7 Apex  (11,000)     : {100*(1-c7/11000):.3f}% ({c7} err)", flush=True)
    print(f"  v8 Ugly/AR (11,000)   : {100*(1-c8/11000):.3f}% ({c8} err)", flush=True)
    print(f"  v6 UglyVal (8,800)    : {100*(1-c6u/8800):.3f}% ({c6u} err)", flush=True)
    print(f"  Unseen HW (12,007)    : {100*(1-(em+eu)/12007):.3f}% ({em+eu} err: M={em}, U={eu})", flush=True)
    print(f"  UGLY+AR HARD (12,007) : {100*(1-ehu/12007):.3f}% ({ehu} err vs v7 1,125 err -> {1125/max(ehu,1):.2f}x FEWER ERRORS!!)", flush=True)

    t_map = {k: t for k, _, t, _ in specs}
    w_flat = {
        "resnet_cbam": round(0.55 * wA["resnet_cbam"], 4),
        "convnext_se": round(0.55 * wA["convnext_se"], 4),
        "conv_vit": round(0.55 * wA["conv_vit"], 4),
        "dense_eca": round(0.45 * wB["dense_eca"], 4),
        "coord_ms": round(0.45 * wB["coord_ms"], 4),
        "convnext_v2": round(0.45 * wB["convnext_v2"], 4),
    }
    moe_gate = {
        "mode": "rel_conf",
        "clean_weights": wA,
        "ugly_weights": wB,
        "g_min": g_min,
        "g_max": g_max,
        "bias": bias,
        "sharpness": sh,
    }
    meta = dict(ck8["metadata"])
    meta["arch"] = "ensemble_v8_48"
    meta["version"] = "v8_ultra_6arch_relmoe_0_20_20_75"
    meta["patch_size"] = 48
    meta["ensemble_weights"] = w_flat
    meta["temperatures"] = t_map
    meta["moe_gate"] = moe_gate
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
    print(f"[SAVED RelMoE] {out_path} ({out_path.stat().st_size/1048576:.1f} MB)", flush=True)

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
