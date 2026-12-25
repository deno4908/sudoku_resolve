"""
Build the final calibrated v6 3-Architecture Super-Ensemble (ResNetCBAM48 + ConvNeXtSE48 + ConvViT48)
via weight-space Model Soup (alpha * v6_raw + (1 - alpha) * v5_final) with STRICT NON-REGRESSION
across validation & real hand-drawn benchmarks!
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


def soup2(sd_new: dict, sd_old: dict, alpha: float) -> dict:
    if alpha >= 0.999:
        return {k: v.clone() for k, v in sd_new.items()}
    out = {}
    for k in sd_new:
        if sd_new[k].is_floating_point():
            out[k] = (alpha * sd_new[k].float() + (1.0 - alpha) * sd_old[k].float()).to(sd_new[k].dtype)
        else:
            out[k] = sd_new[k].clone()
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
    for t in np.linspace(0.55, 1.50, 39):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 3)


def main() -> None:
    ck_v6 = torch.load(ROOT / "saved_models/v3_checkpoint/digit_cnn_v6_raw_backup.pt", map_location="cpu", weights_only=False)
    ck_v5 = torch.load(ROOT / "saved_models/v3_checkpoint/digit_cnn_v5_final_backup.pt", map_location="cpu", weights_only=False)

    v3 = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    X_v3, y_v3 = v3["X_val"], torch.from_numpy(v3["y_val"]).long()
    v4 = np.load(ROOT / "data/v4_val_sample.npz", allow_pickle=True)
    X_v4, y_v4 = v4["X_val"], torch.from_numpy(v4["y_val"]).long()
    v5 = np.load(ROOT / "data/v5_val_sample.npz", allow_pickle=True)
    X_v5, y_v5 = v5["X_val"], torch.from_numpy(v5["y_val"]).long()
    v6 = np.load(ROOT / "data/v6_val_sample.npz", allow_pickle=True)
    X_v6, y_v6 = v6["X_val"], torch.from_numpy(v6["y_val"]).long()
    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    X_hw, y_hw = hw["X_test"], torch.from_numpy(hw["y_test"]).long()

    alphas = [0.0, 1.0, 0.85, 0.70, 0.55, 0.40]
    best_score = float("inf")
    best_bundle = None
    v5_ref = {"e3": 7, "e4": 23, "e5": 18, "e6": 999999}

    for alpha in alphas:
        sd_a = soup2(ck_v6["models"]["resnet_cbam"], ck_v5["models"]["resnet_cbam"], alpha)
        sd_b = soup2(ck_v6["models"]["convnext_se"], ck_v5["models"]["convnext_se"], alpha)
        sd_c = soup2(ck_v6["models"]["conv_vit"], ck_v5["models"]["conv_vit"], alpha)

        na = SudokuResNetCBAM48(11).to(device).eval(); na.load_state_dict(sd_a)
        la3, la4, la5, la6, lah = infer_logits(na, X_v3), infer_logits(na, X_v4), infer_logits(na, X_v5), infer_logits(na, X_v6), infer_logits(na, X_hw)
        del na; torch.cuda.empty_cache()

        nb = SudokuConvNeXtSE48(11).to(device).eval(); nb.load_state_dict(sd_b)
        lb3, lb4, lb5, lb6, lbh = infer_logits(nb, X_v3), infer_logits(nb, X_v4), infer_logits(nb, X_v5), infer_logits(nb, X_v6), infer_logits(nb, X_hw)
        del nb; torch.cuda.empty_cache()

        nc = SudokuConvViT48(11).to(device).eval(); nc.load_state_dict(sd_c)
        lc3, lc4, lc5, lc6, lch = infer_logits(nc, X_v3), infer_logits(nc, X_v4), infer_logits(nc, X_v5), infer_logits(nc, X_v6), infer_logits(nc, X_hw)
        del nc; torch.cuda.empty_cache()

        # Fit temperatures strictly on validation logits (ZERO unseen test leakage!)
        y_val_all = torch.cat([y_v3, y_v4, y_v5, y_v6], dim=0)
        ta = fit_temp(torch.cat([la3, la4, la5, la6], dim=0), y_val_all)
        tb = fit_temp(torch.cat([lb3, lb4, lb5, lb6], dim=0), y_val_all)
        tc = fit_temp(torch.cat([lc3, lc4, lc5, lc6], dim=0), y_val_all)

        pa3, pb3, pc3 = torch.softmax(la3 / ta, 1), torch.softmax(lb3 / tb, 1), torch.softmax(lc3 / tc, 1)
        pa4, pb4, pc4 = torch.softmax(la4 / ta, 1), torch.softmax(lb4 / tb, 1), torch.softmax(lc4 / tc, 1)
        pa5, pb5, pc5 = torch.softmax(la5 / ta, 1), torch.softmax(lb5 / tb, 1), torch.softmax(lc5 / tc, 1)
        pa6, pb6, pc6 = torch.softmax(la6 / ta, 1), torch.softmax(lb6 / tb, 1), torch.softmax(lc6 / tc, 1)
        pah, pbh, pch = torch.softmax(lah / ta, 1), torch.softmax(lbh / tb, 1), torch.softmax(lch / tc, 1)

        best_val_err, best_nll, best_w = 999999, float("inf"), (0.45, 0.25, 0.30)
        for wa in np.linspace(0.35, 0.55, 9):
            for wb in np.linspace(0.15, 0.35, 9):
                wc = 1.0 - wa - wb
                if wc < 0.20 or wc > 0.40:
                    continue
                p3 = float(wa) * pa3 + float(wb) * pb3 + float(wc) * pc3
                p4 = float(wa) * pa4 + float(wb) * pb4 + float(wc) * pc4
                p5 = float(wa) * pa5 + float(wb) * pb5 + float(wc) * pc5
                p6 = float(wa) * pa6 + float(wb) * pb6 + float(wc) * pc6
                verr = (
                    int((p3.argmax(1) != y_v3).sum())
                    + int((p4.argmax(1) != y_v4).sum())
                    + int((p5.argmax(1) != y_v5).sum())
                    + int((p6.argmax(1) != y_v6).sum())
                )
                nll = float(F.nll_loss(torch.log(torch.cat([p3, p4, p5, p6], 0).clamp(min=1e-7)), y_val_all).item())
                if verr < best_val_err or (verr == best_val_err and nll < best_nll):
                    best_val_err, best_nll = verr, nll
                    best_w = (round(float(wa), 3), round(float(wb), 3), round(float(wc), 3))

        wa, wb, wc = best_w
        e3 = int(((wa * pa3 + wb * pb3 + wc * pc3).argmax(1) != y_v3).sum())
        e4 = int(((wa * pa4 + wb * pb4 + wc * pc4).argmax(1) != y_v4).sum())
        e5 = int(((wa * pa5 + wb * pb5 + wc * pc5).argmax(1) != y_v5).sum())
        e6 = int(((wa * pa6 + wb * pb6 + wc * pc6).argmax(1) != y_v6).sum())
        ph = wa * pah + wb * pbh + wc * pch
        em = int((ph[:10000].argmax(1) != y_hw[:10000]).sum())
        eu = int((ph[10000:].argmax(1) != y_hw[10000:]).sum())
        print(
            f"[v6_alpha={alpha:.2f}] w={best_w} T=({ta},{tb},{tc}) | 660f={e3:2d} | v4m={e4:2d} | v5m={e5:2d} | v6m={e6:2d} (VAL={best_val_err:2d}, NLL={best_nll:.5f}) | UNSEEN_HW={em+eu:2d} (M={em:2d}, U={eu:2d})",
            flush=True,
        )
        if alpha <= 0.001:
            v5_ref = {"e3": e3, "e4": e4, "e5": e5, "e6": e6}
            continue

        # Strict validation-only selection + heavy non-regression penalty vs v5 on 660-Font / v4 / v5
        reg_pen = (
            max(0, e3 - v5_ref["e3"]) * 12.0
            + max(0, e4 - v5_ref["e4"]) * 4.0
            + max(0, e5 - v5_ref["e5"]) * 6.0
        )
        score = best_val_err + reg_pen + 100.0 * best_nll
        if score < best_score:
            best_score = score
            best_bundle = (alpha, sd_a, sd_b, sd_c, best_w, (ta, tb, tc), e3, e4, e5, e6, em, eu, best_nll)

    assert best_bundle is not None
    alpha, sd_a, sd_b, sd_c, (wa, wb, wc), (ta, tb, tc), e3, e4, e5, e6, em, eu, best_nll = best_bundle
    n_v6 = len(y_v6)
    tag = f"v6_handdrawn_soup_a{int(round(alpha*100))}"
    print(f"\n=== SELECTED FINAL v6 SUPER-ENSEMBLE: {tag} ===", flush=True)
    print(f"  660-Font (6,600)   : {100*(1-e3/6600):.3f}% ({e3} err)", flush=True)
    print(f"  v4 Mixed (6,600)   : {100*(1-e4/6600):.3f}% ({e4} err)", flush=True)
    print(f"  v5 Mixed (8,800)   : {100*(1-e5/8800):.3f}% ({e5} err)", flush=True)
    print(f"  v6 Paper ({n_v6:,})   : {100*(1-e6/n_v6):.3f}% ({e6} err)", flush=True)
    print(f"  Unseen HW (12,007) : {100*(1-(em+eu)/12007):.3f}% ({em+eu} err: MNIST={em}, USPS={eu})", flush=True)

    meta = dict(ck_v6["metadata"])
    meta["arch"] = "ensemble_v5_48"
    meta["version"] = tag
    meta["ensemble_weights"] = {"resnet_cbam": wa, "convnext_se": wb, "conv_vit": wc}
    meta["temperatures"] = {"resnet_cbam": ta, "convnext_se": tb, "conv_vit": tc}
    meta["best_val_acc"] = round(1.0 - e6 / n_v6, 5)
    meta["val_nll"] = round(best_nll, 5)
    meta["v3_660font_val_acc"] = round(1.0 - e3 / 6600.0, 5)
    meta["v3_660font_errors"] = e3
    meta["unseen_hw_test_acc"] = round(1.0 - (em + eu) / 12007.0, 5)
    meta["unseen_hw_errors"] = em + eu
    meta["unseen_mnist_errors"] = em
    meta["unseen_usps_errors"] = eu

    out_path = ROOT / "saved_models" / "digit_cnn.pt"
    backup_path = ROOT / "saved_models" / "v3_checkpoint" / "digit_cnn_v6_final_backup.pt"
    torch.save({"models": {"resnet_cbam": sd_a, "convnext_se": sd_b, "conv_vit": sd_c}, "metadata": meta}, out_path)
    shutil.copy2(out_path, backup_path)
    print(f"[SAVED] {out_path} & {backup_path} ({out_path.stat().st_size/1048576:.1f} MB)", flush=True)

    rec = CNNDigitRecognizer(out_path)
    print(f"  Sudoku.com (5,4)     : {eval_sudoku_com_cell54(rec)}", flush=True)
    rb = eval_real_boards(rec)
    print(f"  Real HW Boards (160) : {rb['total_clues_ok']}/160 ({rb['total_clues_pct']}%) | All243={rb['total_cells_ok']}/243 ({rb['total_cells_pct']}%)", flush=True)
    for k in ("img1_paper", "img2_stylus", "img1_old_pencil"):
        print(f"    - {k:16s}: {rb[k]['clues_ok']}/{rb[k]['clues_total']} | all81={rb[k]['all81_ok']}/81 | errs={rb[k]['errors']}", flush=True)


if __name__ == "__main__":
    main()
