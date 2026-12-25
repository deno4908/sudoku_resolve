"""
Export Model v8 Ultra 6-Architecture Super-Ensemble (18.80M params) to Dynamic INT8 ONNX
for Web PWA Offline & Android Native Offline!
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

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


class UnifiedV8EnsembleExport(nn.Module):
    def __init__(
        self,
        keys: list[str],
        models: list[nn.Module],
        weights: list[float],
        temps: list[float],
        moe_gate: dict | None = None,
    ) -> None:
        super().__init__()
        self.keys = list(keys)
        self.models = nn.ModuleList(models)
        ws = sum(weights) or 1.0
        self.weights = [w / ws for w in weights]
        self.temps = [max(0.25, float(t)) for t in temps]
        self.moe_gate = moe_gate if isinstance(moe_gate, dict) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.moe_gate is not None:
            w_clean = self.moe_gate.get("clean_weights", {})
            w_ugly = self.moe_gate.get("ugly_weights", {})
            p_clean = None
            p_ugly = None
            for k, net, t in zip(self.keys, self.models, self.temps):
                p = torch.softmax(net(x) / t, dim=1)
                if k in w_clean:
                    wc = float(w_clean[k])
                    p_clean = p * wc if p_clean is None else (p_clean + p * wc)
                if k in w_ugly:
                    wu = float(w_ugly[k])
                    p_ugly = p * wu if p_ugly is None else (p_ugly + p * wu)
            conf_a = p_clean.amax(dim=1, keepdim=True)
            g_min = float(self.moe_gate.get("g_min", 0.12))
            g_max = float(self.moe_gate.get("g_max", 0.82))
            sh = float(self.moe_gate.get("sharpness", 12.0))
            if self.moe_gate.get("mode") == "rel_conf":
                conf_b = p_ugly.amax(dim=1, keepdim=True)
                bias = float(self.moe_gate.get("bias", 0.05))
                gate = g_min + (g_max - g_min) * torch.sigmoid(sh * (conf_a - conf_b + bias))
            else:
                tau = float(self.moe_gate.get("tau", 0.92))
                gate = g_min + (g_max - g_min) * torch.sigmoid(sh * (conf_a - tau))
            return gate * p_clean + (1.0 - gate) * p_ugly
        out = None
        for net, w, t in zip(self.models, self.weights, self.temps):
            p = torch.softmax(net(x) / t, dim=1) * w
            out = p if out is None else (out + p)
        return out


def main() -> None:
    ckpt_path = ROOT / "saved_models/digit_cnn.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck.get("metadata", {})
    assert meta.get("arch") == "ensemble_v8_48", f"Expected ensemble_v8_48, got {meta.get('arch')}"

    md = ck["models"]
    ws = meta.get("ensemble_weights", {})
    ts = meta.get("temperatures", {})
    factory = (
        ("resnet_cbam", lambda: SudokuResNetCBAM48(NUM_CLASSES)),
        ("convnext_se", lambda: SudokuConvNeXtSE48(NUM_CLASSES)),
        ("conv_vit", lambda: SudokuConvViT48(NUM_CLASSES, img_size=48)),
        ("dense_eca", lambda: SudokuDenseECAFast64(NUM_CLASSES)),
        ("coord_ms", lambda: SudokuCoordMSNet48(NUM_CLASSES, img_size=48)),
        ("convnext_v2", lambda: SudokuConvNeXtV2_48(NUM_CLASSES)),
    )
    ks, ms, wl, tl = [], [], [], []
    for k, builder in factory:
        if k in md:
            m = builder().eval()
            m.load_state_dict(md[k])
            ks.append(k)
            ms.append(m)
            wl.append(float(ws.get(k, 1.0 / 6.0)))
            tl.append(float(ts.get(k, 1.0)))

    wrapper = UnifiedV8EnsembleExport(ks, ms, wl, tl, moe_gate=meta.get("moe_gate")).eval().cpu()
    fp32_path = ROOT / "saved_models/sudoku_v8_ultra6_fp32.onnx"
    int8_path = ROOT / "saved_models/sudoku_v8_ultra6_int8.onnx"
    dummy = torch.randn(1, 1, 48, 48, dtype=torch.float32)

    print(f"[EXPORT v8] Exporting 6-Arch FP32 ONNX -> {fp32_path.name}...", flush=True)
    torch.onnx.export(
        wrapper, dummy, str(fp32_path),
        input_names=["input"], output_names=["probs"],
        dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17, do_constant_folding=True,
    )
    print(f"[QUANT v8] Quantizing Dynamic INT8 -> {int8_path.name}...", flush=True)
    quantize_dynamic(model_input=str(fp32_path), model_output=str(int8_path), weight_type=QuantType.QUInt8)
    if fp32_path.exists():
        fp32_path.unlink()

    # Verify ONNX INT8 accuracy cleanly on 660-Font (6,600) + 3,000-sample HW slice + 38-clue speed
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    def _run(X: np.ndarray, bs: int = 128) -> np.ndarray:
        outs = []
        for i in range(0, len(X), bs):
            xb = X[i : i + bs, None, :, :].astype(np.float32) * (1.0 / 255.0)
            outs.append(sess.run(None, {inp: xb})[0])
        return np.concatenate(outs, axis=0)

    v3 = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    p660 = _run(v3["X_val"])
    e660 = int((p660.argmax(1) != v3["y_val"]).sum())

    hw = np.load(ROOT / "data/v4_unseen_hw_test.npz", allow_pickle=True)
    phw = _run(hw["X_test"])
    em = int((phw[:10000].argmax(1) != hw["y_test"][:10000]).sum())
    eu = int((phw[10000:].argmax(1) != hw["y_test"][10000:]).sum())

    bx = v3["X_val"][:38, None, :, :].astype(np.float32) * (1.0 / 255.0)
    sess.run(None, {inp: bx})
    t0 = time.perf_counter()
    for _ in range(3):
        sess.run(None, {inp: bx})
    ms38 = (time.perf_counter() - t0) / 3.0 * 1000.0

    size_mb = round(int8_path.stat().st_size / 1048576.0, 2)
    print(
        f"[ONNX INT8 v8 6-ARCH] size={size_mb} MB | 660f={100*(1-e660/6600):.3f}% ({e660}err) | UnseenHW={100*(1-(em+eu)/12007):.3f}% ({em+eu}err: M={em}, U={eu}) | {ms38:.1f}ms/38",
        flush=True,
    )

    for dst in (
        ROOT / "backend/static/models/sudoku_v3.onnx",
        ROOT / "android-app/app/src/main/assets/sudoku_v3.onnx",
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(int8_path, dst)
        print(f"  -> Deployed to {dst}", flush=True)


if __name__ == "__main__":
    main()
