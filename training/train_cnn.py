"""
Train High-Power SudokuResNetCNN (32x32, 11 Classes: 0..9 + Noise) on CUDA GPU in Native FP32:
- Native FP32 + cuDNN benchmark (optimal throughput on GTX 1650 / Turing GPUs without Tensor Cores)
- Fast vectorized online augmentation (shift, brightness, cutout) on top of 141k pre-augmented multi-font/colored/MNIST data
- AdamW + OneCycleLR + Label Smoothing + Exponential Moving Average (EMA) weights
- Unbuffered live logging every epoch + incremental best checkpoint saving to saved_models/digit_cnn.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.digit_models import NOISE_CLASS, NUM_CLASSES, PATCH_SIZE, SudokuResNetCNN


def gpu_augment_batch(xb: torch.Tensor) -> torch.Tensor:
    """Ultra-fast GPU batch augmentation (random 1-2px shift, brightness jitter, random cutout)."""
    bsz, _, h, w = xb.shape
    out = xb

    # Random small translation (+/- 1..2 px) on half the batch
    if torch.rand(1, device=xb.device).item() < 0.7:
        dx = int(torch.randint(-2, 3, (1,)).item())
        dy = int(torch.randint(-2, 3, (1,)).item())
        if dx != 0 or dy != 0:
            out = torch.roll(out, shifts=(dy, dx), dims=(2, 3))

    # Per-sample brightness jitter
    scale = torch.empty((bsz, 1, 1, 1), device=xb.device).uniform_(0.84, 1.16)
    out = (out * scale).clamp_(0.0, 1.0)

    # Small random cutout on ~25% of batches (simulates smudges/scratches)
    if torch.rand(1, device=xb.device).item() < 0.25:
        cw = int(torch.randint(3, 7, (1,)).item())
        ch = int(torch.randint(3, 7, (1,)).item())
        x0 = int(torch.randint(0, w - cw, (1,)).item())
        y0 = int(torch.randint(0, h - ch, (1,)).item())
        mask = (torch.rand((bsz, 1, 1, 1), device=xb.device) > 0.5).float()
        out = out.clone()
        out[:, :, y0 : y0 + ch, x0 : x0 + cw] *= mask

    return out


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.996) -> None:
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for ema_b, b in zip(ema_model.buffers(), model.buffers()):
        ema_b.copy_(b)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.inference_mode():
        for xb_u8, yb in loader:
            xb = xb_u8.to(device, non_blocking=True).float().div_(255.0)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += len(yb)
    return total_loss / max(total, 1), correct / max(total, 1)


def train_cnn(
    dataset_path: Path = ROOT_DIR / "data" / "sudoku_digits_v2.npz",
    out_path: Path = ROOT_DIR / "saved_models" / "digit_cnn.pt",
    epochs: int = 16,
    batch_size: int = 256,
    max_lr: float = 2.5e-3,
) -> dict:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Run training/generate_dataset.py first.")

    data = np.load(dataset_path, allow_pickle=True)
    X_train_u8 = torch.from_numpy(data["X_train"][:, None, :, :])  # uint8 -> compact RAM & fast PCIe transfer
    y_train = torch.from_numpy(data["y_train"].astype(np.int64))
    X_val_u8 = torch.from_numpy(data["X_val"][:, None, :, :])
    y_val = torch.from_numpy(data["y_val"].astype(np.int64))
    ds_meta = json.loads(str(data["meta_json"])) if "meta_json" in data else {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(
        f"[RESNET-SE CNN | FP32] Device={device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | "
        f"train={len(y_train)} | val={len(y_val)} | epochs={epochs} | batch={batch_size}",
        flush=True,
    )

    train_loader = DataLoader(
        TensorDataset(X_train_u8, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_u8, y_val),
        batch_size=512,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = SudokuResNetCNN(num_classes=NUM_CLASSES).to(device)
    ema_model = copy.deepcopy(model).eval()

    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr / 10.0, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "ema_val_acc": []}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0

        for step, (xb_u8, yb) in enumerate(train_loader, start=1):
            xb = xb_u8.to(device, non_blocking=True).float().div_(255.0)
            xb = gpu_augment_batch(xb)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            if step % 2 == 0:
                update_ema(ema_model, model, decay=0.994)

            tr_loss += float(loss.item()) * len(yb)
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_total += len(yb)

        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)
        _, ema_acc = evaluate_model(ema_model, val_loader, criterion, device)
        train_acc = tr_correct / max(tr_total, 1)
        ep_sec = time.perf_counter() - t_ep

        history["train_loss"].append(round(tr_loss / max(tr_total, 1), 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["ema_val_acc"].append(round(ema_acc, 4))

        cand_acc = max(val_acc, ema_acc)
        saved_flag = ""
        if cand_acc > best_val_acc:
            best_val_acc = cand_acc
            winner = ema_model if ema_acc >= val_acc else model
            best_state = {k: v.cpu().clone() for k, v in winner.state_dict().items()}
            metadata = {
                "arch": "resnet_se_32",
                "patch_size": PATCH_SIZE,
                "num_classes": NUM_CLASSES,
                "noise_class": NOISE_CLASS,
                "precision": "fp32",
                "best_val_acc": round(best_val_acc, 4),
                "train_time_sec": round(time.perf_counter() - t_start, 2),
                "epochs": epochs,
                "device": str(device),
                "dataset_meta": ds_meta,
                "history": history,
            }
            torch.save({"model_state_dict": best_state, "metadata": metadata}, out_path)
            saved_flag = " [SAVED BEST]"

        print(
            f"  Epoch {epoch:02d}/{epochs} ({ep_sec:.1f}s) | "
            f"tr_loss={history['train_loss'][-1]:.4f} tr_acc={train_acc*100:.2f}% | "
            f"val_acc={val_acc*100:.2f}% | ema_acc={ema_acc*100:.2f}%{saved_flag}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t_start, 2)
    print(
        f"[DONE] Saved universal FP32 ResNet-SE CNN to {out_path} "
        f"(best_val_acc={best_val_acc*100:.2f}%, total_time={elapsed}s)",
        flush=True,
    )
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Universal SudokuResNetCNN (FP32, live epoch logs).")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-lr", type=float, default=2.5e-3)
    args = parser.parse_args()
    train_cnn(epochs=args.epochs, batch_size=args.batch_size, max_lr=args.max_lr)


if __name__ == "__main__":
    main()
