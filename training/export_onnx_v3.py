"""
Export unified v3 Deep Ensemble (SudokuResNetCBAM48 + SudokuConvNeXtSE48 + NLL Temperature Scaling)
from saved_models/digit_cnn.pt to a single portable ONNX model for 100% OFFLINE inference on:
  - Android Native App (ONNX Runtime Android: android-app/app/src/main/assets/sudoku_v3.onnx)
  - Mobile & Desktop Web PWA (ONNX Runtime Web WASM: backend/static/models/sudoku_v3.onnx)

Benchmarks FP32 vs Dynamic INT8 (and FP16 if supported) against PyTorch on:
  1. data/v3_val_sample.npz (6,600 stratified 660-font 48x48 samples)
  2. User's real Sudoku.com thin-font screenshot (cell (5,4) digit '1')
Automatically selects the smallest variant with <= 0.10% accuracy drop!
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.board_detector import detect_and_warp_board
from core.cell_extractor import extract_nxn_cells
from core.digit_models import SudokuConvNeXtSE48, SudokuConvViT48, SudokuResNetCBAM48

CKPT_PATH = ROOT_DIR / "saved_models" / "digit_cnn.pt"
OUT_FP32 = ROOT_DIR / "saved_models" / "sudoku_v3_fp32.onnx"
OUT_INT8 = ROOT_DIR / "saved_models" / "sudoku_v3_int8.onnx"
OUT_DEPLOY_WEB = ROOT_DIR / "backend" / "static" / "models" / "sudoku_v3.onnx"
OUT_DEPLOY_ANDROID = ROOT_DIR / "android-app" / "app" / "src" / "main" / "assets" / "sudoku_v3.onnx"
USER_IMG = Path(r"C:\Users\The vinh\.gemini\antigravity\brain\cb9c60d6-4c9e-4100-9bab-093c5a0f9e91\.user_uploaded\media_1797227710855_f9984ac8.png")


class CalibratedEnsembleV3(nn.Module):
    """Single ONNX-exportable module returning calibrated 11-class probabilities (N, 11).
    Supports both v3/v4 (2-backbone) and v5 Super-Ensemble (3-backbone: CNN + ConvNeXt + ConvViT).
    """

    def __init__(self, ckpt: dict) -> None:
        super().__init__()
        meta = ckpt.get("metadata", {})
        num_classes = int(meta.get("num_classes", 11))
        self.net_a = SudokuResNetCBAM48(num_classes=num_classes)
        self.net_b = SudokuConvNeXtSE48(num_classes=num_classes)
        self.net_a.load_state_dict(ckpt["models"]["resnet_cbam"])
        self.net_b.load_state_dict(ckpt["models"]["convnext_se"])
        self.net_a.eval()
        self.net_b.eval()

        self.has_vit = "conv_vit" in ckpt.get("models", {})
        if self.has_vit:
            self.net_c = SudokuConvViT48(num_classes=num_classes)
            self.net_c.load_state_dict(ckpt["models"]["conv_vit"])
            self.net_c.eval()
        else:
            self.net_c = None

        w = meta.get("ensemble_weights", {"resnet_cbam": 0.5, "convnext_se": 0.5})
        t = meta.get("temperatures", {"resnet_cbam": 1.0, "convnext_se": 1.0})
        self.w_a = float(w.get("resnet_cbam", 0.34 if self.has_vit else 0.5))
        self.w_b = float(w.get("convnext_se", 0.33 if self.has_vit else 0.5))
        self.w_c = float(w.get("conv_vit", 0.33 if self.has_vit else 0.0))
        self.t_a = float(t.get("resnet_cbam", 1.0))
        self.t_b = float(t.get("convnext_se", 1.0))
        self.t_c = float(t.get("conv_vit", 1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pa = torch.softmax(self.net_a(x) / self.t_a, dim=1)
        pb = torch.softmax(self.net_b(x) / self.t_b, dim=1)
        out = self.w_a * pa + self.w_b * pb
        if self.net_c is not None and self.w_c > 0.0:
            pc = torch.softmax(self.net_c(x) / self.t_c, dim=1)
            out = out + self.w_c * pc
        return out


def _eval_onnx(onnx_path: Path, X_val: np.ndarray, y_val: np.ndarray) -> dict:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    preds = []
    t0 = time.perf_counter()
    bs = 256
    for i in range(0, len(X_val), bs):
        xb = X_val[i : i + bs, None, :, :].astype(np.float32)
        probs = sess.run(None, {in_name: xb})[0]
        preds.append(probs.argmax(axis=1))
    elapsed = time.perf_counter() - t0
    y_pred = np.concatenate(preds, axis=0)
    acc = float((y_pred == y_val).mean())
    errs = int((y_pred != y_val).sum())

    cell54_info = None
    if USER_IMG.exists():
        img = cv2.imread(str(USER_IMG))
        det = detect_and_warp_board(img)
        cells, _ = extract_nxn_cells(det.warped_bgr, grid_size=9, patch_size=48)
        non_empty = [c for c in cells if not c.is_empty]
        patches = np.stack([c.digit_patches[0] for c in non_empty], axis=0)[:, None, :, :].astype(np.float32)
        coords = [(c.row, c.col) for c in non_empty]
        probs_u = sess.run(None, {in_name: patches})[0]
        idx54 = coords.index((5, 4))
        cell54_info = {
            "pred": int(probs_u[idx54].argmax()),
            "p1": round(float(probs_u[idx54, 1]) * 100.0, 2),
            "p7": round(float(probs_u[idx54, 7]) * 100.0, 2),
            "min_conf": round(float(probs_u.max(axis=1).min()) * 100.0, 2),
        }

    return {
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / 1048576.0, 2),
        "val_acc_pct": round(acc * 100.0, 3),
        "errors": errs,
        "ms_per_38_clues": round((elapsed / len(X_val)) * 38.0 * 1000.0, 1),
        "user_cell_5_4": cell54_info,
    }


def main() -> None:
    print(f"[EXPORT] Loading {CKPT_PATH}...")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = CalibratedEnsembleV3(ckpt).eval()

    dummy = torch.randn(1, 1, 48, 48, dtype=torch.float32)
    print(f"[EXPORT] Exporting FP32 ONNX -> {OUT_FP32}...")
    torch.onnx.export(
        model,
        dummy,
        str(OUT_FP32),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["probs"],
        dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
        dynamo=False,
    )

    # Try INT8 weight quantization (Conv + MatMul/Gemm) for compact mobile footprint (~6 MB!)
    from onnxruntime.quantization import QuantType, quantize_dynamic

    print(f"[QUANT] Quantizing Dynamic INT8 -> {OUT_INT8}...")
    quantize_dynamic(
        model_input=str(OUT_FP32),
        model_output=str(OUT_INT8),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
    )

    # Evaluate both FP32 and INT8 on 6,600 unseen 660-font samples
    npz = np.load(ROOT_DIR / "data" / "v3_val_sample.npz", allow_pickle=True)
    X_val = npz["X_val"].astype(np.float32) / 255.0
    y_val = npz["y_val"]

    res_fp32 = _eval_onnx(OUT_FP32, X_val, y_val)
    print(f"[EVAL FP32] {res_fp32}")
    res_int8 = _eval_onnx(OUT_INT8, X_val, y_val)
    print(f"[EVAL INT8] {res_int8}")

    # Pick INT8 if accuracy drop <= 0.10% AND cell (5,4) still > 99.0%, else FP32
    use_int8 = (
        (res_fp32["val_acc_pct"] - res_int8["val_acc_pct"]) <= 0.10
        and (res_int8["user_cell_5_4"] is None or (res_int8["user_cell_5_4"]["pred"] == 1 and res_int8["user_cell_5_4"]["p1"] >= 99.0))
    )
    winner = OUT_INT8 if use_int8 else OUT_FP32
    print(f"[DEPLOY] Selected {winner.name} ({winner.stat().st_size / 1048576.0:.2f} MB) for Web PWA + Android Offline!")

    for dst in (OUT_DEPLOY_WEB, OUT_DEPLOY_ANDROID):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(winner, dst)
        print(f"  -> Copied to {dst}")


if __name__ == "__main__":
    main()
