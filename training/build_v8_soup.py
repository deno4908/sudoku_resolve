"""
Build Final Calibrated Model v8 Ultra 6-Architecture Super-Ensemble:
  ResNetCBAM48 + ConvNeXtSE48 + ConvViT48 + DenseECA48 + CoordMSNet48 + ConvNeXtV2_48 (18.80M params)
Per-backbone v8+v7 weight-space soup on families 1..4 + fresh families 5 & 6,
strictly optimized on validation sets (ZERO unseen test leakage!) to beat v7 on Ugly Handwriting,
Camera AR, AND clean Printed/Handwritten benchmarks!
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
    out = {}
    for k in sd_new:
        if sd_new[k].is_floating_point():
            out[k] = (alpha * sd_new[k].float() + (1.0 - alpha) * sd_old[k].float()).to(sd_new[k].dtype)
        else:
            out[k] = sd_new[k].clone()
    return out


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


def fit_temp(logits: torch.Tensor, targets: torch.Tensor) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.55, 1.50, 39):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 3)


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
    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    Xh, yh = _to48(hw["X_test"]), torch.from_numpy(hw["y_test"]).long()

    # Pure validation-only Ugly/AR stress slice (generated strictly from v6_val_sample, 0% test leakage!)
    X6_ug = build_extreme_ugly_ar_hard_test(X6, seed=77077)
    Xs = (X3, X6, X7, X8, X6_ug, Xh)
    y_val_all = torch.cat([y3, y6, y7, y8], dim=0)

    def _eval_model(net_cls, sd: dict, label: str) -> dict:
        net = net_cls().to(device).eval()
        net.load_state_dict(sd)
        ls = [infer_fp32(net, X) for X in Xs]
        del net
        torch.cuda.empty_cache()
        t = fit_temp(torch.cat(ls[:4], 0), y_val_all)
        ps = [torch.softmax(z / t, 1) for z in ls]
        e3, e6, e7, e8, e6u = [int((ps[k].argmax(1) != yk).sum()) for k, yk in enumerate((y3, y6, y7, y8, y6))]
        eh = int((ps[5].argmax(1) != yh).sum())
        print(f"  [{label:22s}] T={t:.3f} | 660f={e3:2d} | v6={e6:2d} | v7={e7:2d} | v8={e8:3d} | ugVal={e6u:3d} | HW={eh:2d}", flush=True)
        return {"sd": sd, "t": t, "p": ps}

    # Evaluate NEW families 5 & 6 once!
    e5 = _eval_model(lambda: SudokuCoordMSNet48(NUM_CLASSES, img_size=48), ck_v8["models"]["coord_ms"], "NEW5 CoordMSNet48")
    e6 = _eval_model(lambda: SudokuConvNeXtV2_48(NUM_CLASSES), ck_v8["models"]["convnext_v2"], "NEW6 ConvNeXtV2_48")

    # Smart per-backbone alpha grid (14 evals total -> ~8 min on GTX 1650!):
    # Clean-anchor candidates (0.00, 0.20, 0.40) + Ugly/AR specialist candidates (0.40, 0.70, 1.00)!
    fam_specs = [
        ("resnet_cbam", lambda: SudokuResNetCBAM48(NUM_CLASSES), [0.00, 0.20, 0.40, 0.70]),
        ("convnext_se", lambda: SudokuConvNeXtSE48(NUM_CLASSES), [0.20, 0.40, 0.70, 1.00]),
        ("conv_vit", lambda: SudokuConvViT48(NUM_CLASSES, img_size=48), [0.00, 0.20, 0.40]),
        ("dense_eca", lambda: SudokuDenseECAFast64(NUM_CLASSES), [0.20, 0.40, 0.70]),
    ]
    bank: dict[str, list[dict]] = {k: [] for k, _, _ in fam_specs}
    for key, builder, a_list in fam_specs:
        for a in a_list:
            sd = soup2(ck_v8["models"][key], ck_v7["models"][key], a)
            entry = _eval_model(builder, sd, f"{key}_a{int(a*100)}")
            entry["alpha"] = a
            bank[key].append(entry)

    # Search ALL combinations of our 4 smart alpha lists (4x4x3x3 = 144 combos) across candidate 6-Arch weights!
    top1 = bank["resnet_cbam"]
    top2 = bank["convnext_se"]
    top3 = bank["conv_vit"]
    top4 = bank["dense_eca"]

    rng = np.random.default_rng(808)
    cand_ws = [
        (0.24, 0.14, 0.22, 0.10, 0.20, 0.10),
        (0.26, 0.14, 0.24, 0.10, 0.18, 0.08),
        (0.28, 0.14, 0.24, 0.10, 0.16, 0.08),
        (0.22, 0.14, 0.22, 0.12, 0.20, 0.10),
        (0.25, 0.15, 0.25, 0.10, 0.17, 0.08),
        (0.20, 0.16, 0.20, 0.10, 0.24, 0.10),
        (0.22, 0.16, 0.22, 0.08, 0.22, 0.10),
    ]
    for _ in range(140):
        w = rng.uniform([0.16, 0.08, 0.16, 0.05, 0.12, 0.04], [0.34, 0.24, 0.30, 0.16, 0.30, 0.15])
        w = w / w.sum()
        cand_ws.append(tuple(round(float(x), 4) for x in w))

    best_score = float("inf")
    best_bundle = None
    for b1 in top1:
        for b2 in top2:
            for b3 in top3:
                for b4 in top4:
                    items = (b1, b2, b3, b4, e5, e6)
                    for w in cand_ws:
                        p3 = sum(wi * it["p"][0] for wi, it in zip(w, items))
                        p6 = sum(wi * it["p"][1] for wi, it in zip(w, items))
                        p7 = sum(wi * it["p"][2] for wi, it in zip(w, items))
                        p8 = sum(wi * it["p"][3] for wi, it in zip(w, items))
                        p6u = sum(wi * it["p"][4] for wi, it in zip(w, items))
                        c3 = int((p3.argmax(1) != y3).sum())
                        c6 = int((p6.argmax(1) != y6).sum())
                        c7 = int((p7.argmax(1) != y7).sum())
                        c8 = int((p8.argmax(1) != y8).sum())
                        c6u = int((p6u.argmax(1) != y6).sum())
                        nll = float(F.nll_loss(torch.log(torch.cat([p3, p6, p7, p8], 0).clamp(min=1e-7)), y_val_all).item())
                        # Strict non-regression on 660-Font (<=6), v6 Paper (<=20), v7 Apex (<=35) + massive Ugly/AR reward!
                        reg_pen = max(0, c3 - 6) * 45.0 + max(0, c6 - 20) * 10.0 + max(0, c7 - 36) * 4.0
                        score = c3 * 7.0 + c6 * 2.5 + c7 * 1.5 + c8 * 2.5 + c6u * 0.40 + reg_pen + 110.0 * nll
                        if score < best_score:
                            best_score = score
                            ph = sum(wi * it["p"][5] for wi, it in zip(w, items))
                            em = int((ph[:10000].argmax(1) != yh[:10000]).sum())
                            eu = int((ph[10000:].argmax(1) != yh[10000:]).sum())
                            best_bundle = (items, w, c3, c6, c7, c8, c6u, em, eu, nll)

    assert best_bundle is not None
    items, w, c3, c6, c7, c8, c6u, em, eu, best_nll = best_bundle
    keys = ["resnet_cbam", "convnext_se", "conv_vit", "dense_eca", "coord_ms", "convnext_v2"]
    a_str = "_".join(str(int(round(items[i]["alpha"] * 100))) for i in range(4))
    tag = f"v8_ultra_6arch_soup_{a_str}"

    w_map = {k: round(float(wi), 4) for k, wi in zip(keys, w)}
    t_map = {k: round(float(it["t"]), 3) for k, it in zip(keys, items)}

    print(f"\n=== SELECTED FINAL v8 ULTRA 6-ARCH SUPER-ENSEMBLE: {tag} ===", flush=True)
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
    torch.save(
        {"models": {k: it["sd"] for k, it in zip(keys, items)}, "metadata": meta},
        out_path,
    )
    shutil.copy2(out_path, backup_path)
    print(f"[SAVED] {out_path} & {backup_path} ({out_path.stat().st_size/1048576:.1f} MB)", flush=True)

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
