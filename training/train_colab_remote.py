"""
Self-contained remote training script executed directly on a Colab GPU VM via `colab exec`.
Reads /content/sudoku_digits_v2.npz and saves best 30-epoch FP16+EMA ResNet-SE checkpoint to /content/digit_cnn.pt.
Matches core/digit_models.py (arch='resnet_se_32', patch_size=32, num_classes=11, noise_class=10) 100%.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PATCH_SIZE = 32
NUM_CLASSES = 11
NOISE_CLASS = 10


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class ResidualSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.shortcut(x))


class SudokuResNetCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            ResidualSEBlock(48, 64),
            ResidualSEBlock(64, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
        )
        self.stage2 = nn.Sequential(
            ResidualSEBlock(64, 128),
            ResidualSEBlock(128, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )
        self.stage3 = nn.Sequential(
            ResidualSEBlock(128, 256),
            ResidualSEBlock(256, 256),
            nn.Dropout2d(0.20),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(512, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.SiLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.head(torch.cat([self.avg_pool(x).flatten(1), self.max_pool(x).flatten(1)], dim=1))


def gpu_augment_batch(xb: torch.Tensor) -> torch.Tensor:
    bsz, _, h, w = xb.shape
    device = xb.device
    angles = torch.empty(bsz, device=device).uniform_(-0.18, 0.18)
    scales = torch.empty(bsz, device=device).uniform_(0.88, 1.12)
    tx = torch.empty(bsz, device=device).uniform_(-0.10, 0.10)
    ty = torch.empty(bsz, device=device).uniform_(-0.10, 0.10)
    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros((bsz, 2, 3), device=device, dtype=xb.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    out = F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    gain = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.82, 1.18)
    out = (out * gain).clamp_(0.0, 1.0)

    if torch.rand(1, device=device).item() < 0.30:
        cw = int(torch.randint(3, 7, (1,)).item())
        ch = int(torch.randint(3, 7, (1,)).item())
        x0 = int(torch.randint(0, w - cw, (1,)).item())
        y0 = int(torch.randint(0, h - ch, (1,)).item())
        mask = (torch.rand((bsz, 1, 1, 1), device=device) > 0.5).to(out.dtype)
        out[:, :, y0 : y0 + ch, x0 : x0 + cw] *= mask
    return out


def run() -> None:
    dataset_path = Path("/content/sudoku_digits_v2.npz")
    out_path = Path("/content/digit_cnn.pt")
    assert dataset_path.exists(), f"Missing {dataset_path} on Colab VM!"
    assert torch.cuda.is_available(), "No CUDA GPU allocated on Colab VM!"

    gpu_name = torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    EPOCHS = 30
    BATCH_SIZE = 256
    MAX_LR = 3e-3

    data = np.load(dataset_path, allow_pickle=True)
    X_train_u8 = torch.from_numpy(data["X_train"][:, None, :, :])
    y_train = torch.from_numpy(data["y_train"].astype(np.int64))
    X_val_u8 = torch.from_numpy(data["X_val"][:, None, :, :])
    y_val = torch.from_numpy(data["y_val"].astype(np.int64))
    ds_meta = json.loads(str(data["meta_json"])) if "meta_json" in data else {}

    print(
        f"[COLAB GPU] {gpu_name} | train={len(y_train)} | val={len(y_val)} | epochs={EPOCHS} | FP16 AMP",
        flush=True,
    )

    train_loader = DataLoader(
        TensorDataset(X_train_u8, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_u8, y_val),
        batch_size=512,
        shuffle=False,
        pin_memory=True,
    )

    model = SudokuResNetCNN(num_classes=NUM_CLASSES).to(device)
    ema_model = copy.deepcopy(model).eval()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR / 10.0, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=len(train_loader), pct_start=0.15
    )
    scaler = torch.amp.GradScaler("cuda")

    @torch.no_grad()
    def update_ema(decay: float = 0.996) -> None:
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)

    @torch.inference_mode()
    def eval_net(net: nn.Module) -> tuple[float, float]:
        net.eval()
        tot_l, ok, n = 0.0, 0, 0
        for xb_u8, yb in val_loader:
            xb = xb_u8.to(device, non_blocking=True).float().div_(255.0)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits = net(xb)
                loss = criterion(logits, yb)
            tot_l += float(loss.item()) * len(yb)
            ok += int((logits.argmax(1) == yb).sum().item())
            n += len(yb)
        return tot_l / n, ok / n

    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "ema_val_acc": []}
    t0 = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        te = time.perf_counter()
        model.train()
        tr_l, tr_ok, tr_n = 0.0, 0, 0
        for xb_u8, yb in train_loader:
            xb = gpu_augment_batch(xb_u8.to(device, non_blocking=True).float().div_(255.0))
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            update_ema(0.996)
            tr_l += float(loss.item()) * len(yb)
            tr_ok += int((logits.argmax(1) == yb).sum().item())
            tr_n += len(yb)

        val_loss, val_acc = eval_net(model)
        _, ema_acc = eval_net(ema_model)
        tr_acc = tr_ok / tr_n
        history["train_loss"].append(round(tr_l / tr_n, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["ema_val_acc"].append(round(ema_acc, 4))

        cand = max(val_acc, ema_acc)
        flag = ""
        if cand > best_acc:
            best_acc = cand
            winner = ema_model if ema_acc >= val_acc else model
            ckpt = {
                "model_state_dict": {k: v.cpu().clone() for k, v in winner.state_dict().items()},
                "metadata": {
                    "arch": "resnet_se_32",
                    "patch_size": PATCH_SIZE,
                    "num_classes": NUM_CLASSES,
                    "noise_class": NOISE_CLASS,
                    "precision": "fp16_colab_cli",
                    "best_val_acc": round(best_acc, 4),
                    "train_time_sec": round(time.perf_counter() - t0, 2),
                    "epochs": EPOCHS,
                    "device": gpu_name,
                    "dataset_meta": ds_meta,
                    "history": history,
                },
            }
            torch.save(ckpt, out_path)
            flag = " [SAVED BEST]"

        print(
            f"Epoch {epoch:02d}/{EPOCHS} ({time.perf_counter()-te:.1f}s) | "
            f"tr_acc={tr_acc*100:.2f}% | val_acc={val_acc*100:.2f}% | ema_acc={ema_acc*100:.2f}%{flag}",
            flush=True,
        )

    print(
        f"[DONE] Best Val Acc = {best_acc*100:.3f}% | Total = {time.perf_counter()-t0:.1f}s | Saved {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    run()
