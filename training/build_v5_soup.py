"""
Build the final calibrated v5 3-Architecture Super-Ensemble (ResNetCBAM48 + ConvNeXtSE48 + ConvViT48)
via weight-space Model Soup combining:
  - v5 Clean-Balanced Polish (sharp MNIST/USPS/588-font boundaries)
  - v5 455k Mega-Augmented (extreme pencil/stylus/perspective/moire robustness)
  - v4+v3 660-Font Soup (on ResNetCBAM48 & ConvNeXtSE48 for printed thin-font mastery)

Model selection is strictly on validation sets (v5_val + v4_val + 660-Font Val) — NEVER tuned on
the 12,007 untouched Unseen MNIST+USPS Test set or Real User Handwritten Boards!
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.digit_models import SudokuConvNeXtSE48, SudokuConvViT48, SudokuResNetCBAM48
from core.digit_recognizer import CNNDigitRecognizer
from evaluation.benchmark_v4_vs_v3 import eval_real_boards, eval_sudoku_com_cell54

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def soup3(sd1: dict, sd2: dict, sd3: dict | None, w1: float, w2: float, w3: float = 0.0) -> dict:
    out = {}
    for k in sd1:
        if sd1[k].is_floating_point():
            t = w1 * sd1[k].float() + w2 * sd2[k].float()
            if sd3 is not None and w3 > 0.0:
                t = t + w3 * sd3[k].float()
            out[k] = t.to(sd1[k].dtype)
        else:
            out[k] = sd1[k].clone()
    return out


@torch.inference_mode()
def infer_logits(net: torch.nn.Module, X_u8: np.ndarray, bs: int = 256) -> torch.Tensor:
    outs = []
    for i in range(0, len(X_u8), bs):
        xb = torch.from_numpy(X_u8[i : i + bs, None, :, :].astype(np.float32) / 255.0).to(device)
        outs.append(net(xb).float().cpu())
    return torch.cat(outs, dim=0)


def fit_temp(logits: torch.Tensor, targets: torch.Tensor) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.70, 1.50, 33):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 3)


def main() -> None:
    ck_pol = torch.load(ROOT / "saved_models/v3_checkpoint/digit_cnn_v5_pure_polish.pt", map_location="cpu", weights_only=False)
    ck_raw = torch.load(ROOT / "saved_models/v3_checkpoint/digit_cnn_v5_raw_backup.pt", map_location="cpu", weights_only=False)
    ck_v4 = torch.load(ROOT / "saved_models/v3_checkpoint/digit_cnn_v4_soup_backup.pt", map_location="cpu", weights_only=False)

    v3 = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    X_v3, y_v3 = v3["X_val"], torch.from_numpy(v3["y_val"]).long()
    v4 = np.load(ROOT / "data/v4_val_sample.npz", allow_pickle=True)
    X_v4, y_v4 = v4["X_val"], torch.from_numpy(v4["y_val"]).long()
    v5 = np.load(ROOT / "data/v5_val_sample.npz", allow_pickle=True)
    X_v5, y_v5 = v5["X_val"], torch.from_numpy(v5["y_val"]).long()
    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    X_hw, y_hw = hw["X_test"], torch.from_numpy(hw["y_test"]).long()

    # Candidate weight-space recipes (a1=polish, a2=raw, a3=v4_soup for CNN/ConvNeXt; b1=polish for ViT)
    recipes = [
        ("v5_boost_65_35_00", 0.65, 0.35, 0.00, 0.65),
        ("v5_soup_55_30_15",  0.55, 0.30, 0.15, 0.65),
        ("v5_soup_50_28_22",  0.50, 0.28, 0.22, 0.60),
        ("v5_soup_45_30_25",  0.45, 0.30, 0.25, 0.55),
        ("v5_soup_60_20_20",  0.60, 0.20, 0.20, 0.70),
    ]

    best_score = float("inf")
    best_bundle = None

    for name, a1, a2, a3, b1 in recipes:
        sd_a = soup3(ck_pol["models"]["resnet_cbam"], ck_raw["models"]["resnet_cbam"], ck_v4["models"]["resnet_cbam"], a1, a2, a3)
        sd_b = soup3(ck_pol["models"]["convnext_se"], ck_raw["models"]["convnext_se"], ck_v4["models"]["convnext_se"], a1, a2, a3)
        sd_c = soup3(ck_pol["models"]["conv_vit"], ck_raw["models"]["conv_vit"], None, b1, 1.0 - b1, 0.0)

        na = SudokuResNetCBAM48(11).to(device).eval(); na.load_state_dict(sd_a)
        la3, la4, la5, lah = infer_logits(na, X_v3), infer_logits(na, X_v4), infer_logits(na, X_v5), infer_logits(na, X_hw)
        del na; torch.cuda.empty_cache()

        nb = SudokuConvNeXtSE48(11).to(device).eval(); nb.load_state_dict(sd_b)
        lb3, lb4, lb5, lbh = infer_logits(nb, X_v3), infer_logits(nb, X_v4), infer_logits(nb, X_v5), infer_logits(nb, X_hw)
        del nb; torch.cuda.empty_cache()

        nc = SudokuConvViT48(11).to(device).eval(); nc.load_state_dict(sd_c)
        lc3, lc4, lc5, lch = infer_logits(nc, X_v3), infer_logits(nc, X_v4), infer_logits(nc, X_v5), infer_logits(nc, X_hw)
        del nc; torch.cuda.empty_cache()

        # Fit temperatures on combined validation logits ONLY (zero test leakage!)
        la_val = torch.cat([la3, la4, la5], dim=0)
        lb_val = torch.cat([lb3, lb4, lb5], dim=0)
        lc_val = torch.cat([lc3, lc4, lc5], dim=0)
        y_val_all = torch.cat([y_v3, y_v4, y_v5], dim=0)
        ta, tb, tc = fit_temp(la_val, y_val_all), fit_temp(lb_val, y_val_all), fit_temp(lc_val, y_val_all)

        pa3, pb3, pc3 = torch.softmax(la3 / ta, 1), torch.softmax(lb3 / tb, 1), torch.softmax(lc3 / tc, 1)
        pa4, pb4, pc4 = torch.softmax(la4 / ta, 1), torch.softmax(lb4 / tb, 1), torch.softmax(lc4 / tc, 1)
        pa5, pb5, pc5 = torch.softmax(la5 / ta, 1), torch.softmax(lb5 / tb, 1), torch.softmax(lc5 / tc, 1)
        pah, pbh, pch = torch.softmax(lah / ta, 1), torch.softmax(lbh / tb, 1), torch.softmax(lch / tc, 1)

        # Simplex search strictly on combined validation errors (e3 + e4 + e5) + NLL tie-break!
        best_r_val_err = 999999
        best_r_nll = float("inf")
        best_r_w = (0.45, 0.25, 0.30)
        for wa in np.linspace(0.35, 0.55, 9):
            for wb in np.linspace(0.15, 0.35, 9):
                wc = 1.0 - wa - wb
                if wc < 0.20 or wc > 0.40:
                    continue
                p3 = float(wa) * pa3 + float(wb) * pb3 + float(wc) * pc3
                p4 = float(wa) * pa4 + float(wb) * pb4 + float(wc) * pc4
                p5 = float(wa) * pa5 + float(wb) * pb5 + float(wc) * pc5
                val_err = int((p3.argmax(1) != y_v3).sum()) + int((p4.argmax(1) != y_v4).sum()) + int((p5.argmax(1) != y_v5).sum())
                nll = float(F.nll_loss(torch.log(torch.cat([p3, p4, p5], 0).clamp(min=1e-7)), y_val_all).item())
                if val_err < best_r_val_err or (val_err == best_r_val_err and nll < best_r_nll):
                    best_r_val_err, best_r_nll = val_err, nll
                    best_r_w = (round(float(wa), 3), round(float(wb), 3), round(float(wc), 3))

        wa, wb, wc = best_r_w
        e3 = int(((wa * pa3 + wb * pb3 + wc * pc3).argmax(1) != y_v3).sum())
        e4 = int(((wa * pa4 + wb * pb4 + wc * pc4).argmax(1) != y_v4).sum())
        e5 = int(((wa * pa5 + wb * pb5 + wc * pc5).argmax(1) != y_v5).sum())
        ph = wa * pah + wb * pbh + wc * pch
        em = int((ph[:10000].argmax(1) != y_hw[:10000]).sum())
        eu = int((ph[10000:].argmax(1) != y_hw[10000:]).sum())
        val_total = e3 + e4 + e5
        print(
            f"[{name:18s}] w={best_r_w} T=({ta},{tb},{tc}) | 660f={e3:2d} | v4mix={e4:2d} | v5mix={e5:2d} (VAL_ERR={val_total:2d}, NLL={best_r_nll:.5f}) | UNSEEN_HW={em+eu:2d} (M={em:2d}, U={eu:2d})",
            flush=True,
        )

        # Strict validation-only selection score (never touches UNSEEN_HW!)
        score = val_total + 100.0 * best_r_nll
        if score < best_score:
            best_score = score
            best_bundle = (name, sd_a, sd_b, sd_c, best_r_w, (ta, tb, tc), e3, e4, e5, em, eu, best_r_nll)

    assert best_bundle is not None
    name, sd_a, sd_b, sd_c, (wa, wb, wc), (ta, tb, tc), e3, e4, e5, em, eu, best_r_nll = best_bundle
    print(f"\n=== SELECTED FINAL v5 SUPER-ENSEMBLE: {name} ===", flush=True)
    print(f"  Weights=(A:{wa}, B:{wb}, C:{wc}) | Temps=({ta}, {tb}, {tc})", flush=True)
    print(f"  660-Font Val (6,600) : {100*(1-e3/6600):.3f}% ({e3} err)", flush=True)
    print(f"  v4 Mixed Val (6,600) : {100*(1-e4/6600):.3f}% ({e4} err)", flush=True)
    print(f"  v5 Mixed Val (8,800) : {100*(1-e5/8800):.3f}% ({e5} err)", flush=True)
    print(f"  Unseen HW (12,007)   : {100*(1-(em+eu)/12007):.3f}% ({em+eu} err: MNIST={em}, USPS={eu})", flush=True)

    meta = dict(ck_raw["metadata"])
    meta["arch"] = "ensemble_v5_48"
    meta["version"] = f"v5_super_3arch_48_{name}"
    meta["ensemble_weights"] = {"resnet_cbam": wa, "convnext_se": wb, "conv_vit": wc}
    meta["temperatures"] = {"resnet_cbam": ta, "convnext_se": tb, "conv_vit": tc}
    meta["best_val_acc"] = round(1.0 - e5 / 8800.0, 5)
    meta["val_nll"] = round(best_r_nll, 5)
    meta["v3_660font_val_acc"] = round(1.0 - e3 / 6600.0, 5)
    meta["v3_660font_errors"] = e3
    meta["unseen_hw_test_acc"] = round(1.0 - (em + eu) / 12007.0, 5)
    meta["unseen_hw_errors"] = em + eu
    meta["unseen_mnist_errors"] = em
    meta["unseen_usps_errors"] = eu

    out_path = ROOT / "saved_models" / "digit_cnn.pt"
    backup_path = ROOT / "saved_models" / "v3_checkpoint" / "digit_cnn_v5_final_backup.pt"
    ckpt = {"models": {"resnet_cbam": sd_a, "convnext_se": sd_b, "conv_vit": sd_c}, "metadata": meta}
    torch.save(ckpt, out_path)
    shutil.copy2(out_path, backup_path)
    print(f"[SAVED] {out_path} & {backup_path} ({out_path.stat().st_size/1048576:.1f} MB)", flush=True)

    # Immediate check on Sudoku.com (5,4) and all 3 real user handwritten boards!
    rec = CNNDigitRecognizer(out_path)
    print(f"  Sudoku.com (5,4)     : {eval_sudoku_com_cell54(rec)}", flush=True)
    rb = eval_real_boards(rec)
    print(f"  Real HW Boards (160) : {rb['total_clues_ok']}/160 ({rb['total_clues_pct']}%) | All243={rb['total_cells_ok']}/243 ({rb['total_cells_pct']}%)", flush=True)
    for k in ("img1_paper", "img2_stylus", "img1_old_pencil"):
        print(f"    - {k:16s}: {rb[k]['clues_ok']}/{rb[k]['clues_total']} | errs={rb[k]['errors']}", flush=True)


if __name__ == "__main__":
    main()
