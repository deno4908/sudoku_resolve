"""
Export Model v8 Mobile Stage-1 Fast Backbone (ResNetCBAM48 FP32 — pure XNNPACK-native Conv/Gemm,
0 ConvInteger / 0 DynamicQuantizeLinear, ~90 nodes) for blazing-fast Android on-device inference,
paired with full 6-Arch v8 Ultra MoE (sudoku_v3.onnx) as Stage-2 Escalation on uncertain cells (<0.93).
"""
from __future__ import annotations

import collections
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.digit_models import NUM_CLASSES, SudokuResNetCBAM48


class V8FastExport(nn.Module):
    def __init__(self, net: nn.Module, temp: float = 0.78) -> None:
        super().__init__()
        self.net = net
        self.temp = max(0.25, float(temp))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x) / self.temp, dim=1)


def main() -> None:
    ck = torch.load(ROOT / "saved_models/digit_cnn.pt", map_location="cpu", weights_only=False)
    meta = ck.get("metadata", {})
    assert meta.get("arch") == "ensemble_v8_48", f"Expected ensemble_v8_48, got {meta.get('arch')}"

    net = SudokuResNetCBAM48(NUM_CLASSES).eval()
    net.load_state_dict(ck["models"]["resnet_cbam"])
    temp = float(meta.get("temperatures", {}).get("resnet_cbam", 0.78))

    wrapper = V8FastExport(net, temp=temp).eval().cpu()
    out_path = ROOT / "saved_models/sudoku_v8_fast.onnx"
    dummy = torch.randn(1, 1, 48, 48, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["probs"],
        dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    m = onnx.load(str(out_path))
    ops = collections.Counter(n.op_type for n in m.graph.node)
    print(f"[EXPORT v8 FAST] size={out_path.stat().st_size / 1048576:.2f} MB | nodes={len(m.graph.node)} | ops={ops.most_common(10)}")

    # Benchmark load + 38-cell speed + 2-Stage Cascade accuracy
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    t0 = time.perf_counter()
    s_fast = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
    t_load = (time.perf_counter() - t0) * 1000
    inp_f = s_fast.get_inputs()[0].name

    v3 = np.load(ROOT / "data/v3_val_sample.npz", allow_pickle=True)
    bx38 = v3["X_val"][:38, None, :, :].astype(np.float32) / 255.0
    s_fast.run(None, {inp_f: bx38})
    t0 = time.perf_counter()
    for _ in range(5):
        s_fast.run(None, {inp_f: bx38})
    ms38 = (time.perf_counter() - t0) / 5.0 * 1000.0
    print(f"[BENCH v8 FAST] load={t_load:.0f} ms | 38-cell={ms38:.1f} ms")

    # Verify full 660-Font accuracy + 2-Stage Cascade accuracy (escalate conf < 0.93 to sudoku_v3.onnx)
    X660 = v3["X_val"][:, None, :, :].astype(np.float32) / 255.0
    y660 = v3["y_val"]
    p_fast = np.concatenate([s_fast.run(None, {inp_f: X660[i : i + 256]})[0] for i in range(0, len(X660), 256)])
    e_fast = int((p_fast.argmax(1) != y660).sum())
    esc_mask = p_fast.max(1) < 0.93
    esc_idx = np.where(esc_mask)[0]

    s_deep = ort.InferenceSession(str(ROOT / "android-app/app/src/main/assets/sudoku_v3.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    inp_d = s_deep.get_inputs()[0].name
    p_casc = p_fast.copy()
    if len(esc_idx) > 0:
        p_d = s_deep.run(None, {inp_d: X660[esc_idx]})[0]
        p_casc[esc_idx] = 0.25 * p_fast[esc_idx] + 0.75 * p_d
    e_casc = int((p_casc.argmax(1) != y660).sum())
    print(
        f"[660-FONT 6600] Fast-only={100*(1-e_fast/6600):.3f}% ({e_fast} err) | "
        f"Cascade (<0.93 escalated={len(esc_idx)}/{len(y660)}={100*len(esc_idx)/len(y660):.2f}%) = "
        f"{100*(1-e_casc/6600):.3f}% ({e_casc} err)!"
    )

    dst = ROOT / "android-app/app/src/main/assets/sudoku_v8_fast.onnx"
    shutil.copy2(out_path, dst)
    print(f"Deployed -> {dst}")


if __name__ == "__main__":
    main()
