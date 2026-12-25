"""
Auto-Fallback Google Colab CLI Launcher for Sudoku OCR v3:
1. Tries to provision a free Google Colab GPU VM (`colab new -s <name> --gpu T4`).
2. If Colab free-tier GPU quota is exhausted / unavailable, automatically falls back
   to a free Google Colab CPU VM (`colab new -s <name>`).
3. Uploads win_fonts.zip and runs all 3 stages (data -> ResNetCBAM48 -> ConvNeXtSE48 + Ensemble + KNN),
   backing up checkpoints locally after every stage and cleaning up the remote VM when finished.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def create_session_with_fallback(session: str, prefer_gpu: str = "T4") -> str:
    """Try GPU session first; if free GPU quota is exhausted, automatically fall back to Colab CPU."""
    _run(["colab", "stop", "-s", session], check=False)
    gpu_proc = subprocess.run(
        ["colab", "new", "-s", session, "--gpu", prefer_gpu],
        capture_output=True,
        text=True,
    )
    if gpu_proc.returncode == 0:
        print(f"[COLAB] Allocated GPU ({prefer_gpu}) runtime for session '{session}'.", flush=True)
        return f"GPU:{prefer_gpu}"

    print(
        f"[WARN] Colab free GPU ({prefer_gpu}) unavailable / quota exhausted:\n"
        f"{gpu_proc.stderr or gpu_proc.stdout}\n"
        f"[FALLBACK] Switching automatically to Google Colab CPU runtime...",
        flush=True,
    )
    _run(["colab", "new", "-s", session], check=True)
    print(f"[COLAB] Allocated CPU fallback runtime for session '{session}'.", flush=True)
    return "CPU"


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto GPU->CPU fallback Colab trainer for Sudoku OCR v3.")
    parser.add_argument("--session", default="sudoku_v3")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--fonts-zip", required=True, help="Path to win_fonts.zip")
    args = parser.parse_args()

    trainer_script = ROOT_DIR / "training" / "train_colab_v3.py"
    backup_dir = ROOT_DIR / "saved_models" / "colab_staging"
    backup_dir.mkdir(parents=True, exist_ok=True)

    runtime = create_session_with_fallback(args.session, prefer_gpu=args.gpu)
    try:
        _run(["colab", "upload", "-s", args.session, args.fonts_zip, "/content/win_fonts.zip"])

        # Stage 1: Data generation
        _run(["colab", "exec", "-s", args.session, "-f", str(trainer_script), "--env", "V3_STAGE=data", "--timeout", "1200"])
        _run(["colab", "download", "-s", args.session, "/content/v3_val_sample.npz", str(ROOT_DIR / "data" / "v3_val_sample.npz")])

        # Stage 2: Model A (ResNetCBAM48) in 2 resumable 9-epoch chunks (18 epochs total)
        timeout_sec = "1800" if runtime.startswith("GPU") else "5400"
        for _ in range(2):
            _run(["colab", "exec", "-s", args.session, "-f", str(trainer_script), "--env", "V3_STAGE=model_a", "--env", "V3_CHUNK_EPOCHS=9", "--timeout", timeout_sec])
        _run(["colab", "download", "-s", args.session, "/content/model_a_resnet_cbam48.pt", str(backup_dir / "model_a_resnet_cbam48.pt")])

        # Stage 3: Model B (ConvNeXtSE48) in 2 resumable 9-epoch chunks + Ensemble Calibration + KNN v3
        for _ in range(2):
            _run(["colab", "exec", "-s", args.session, "-f", str(trainer_script), "--env", "V3_STAGE=model_b", "--env", "V3_CHUNK_EPOCHS=9", "--timeout", timeout_sec])
        _run(["colab", "download", "-s", args.session, "/content/digit_cnn.pt", str(ROOT_DIR / "saved_models" / "digit_cnn.pt")])
        _run(["colab", "download", "-s", args.session, "/content/digit_knn.joblib", str(ROOT_DIR / "saved_models" / "digit_knn.joblib")])
        print("[DONE] Downloaded v3 Ensemble CNN & KNN models successfully!", flush=True)
    finally:
        _run(["colab", "stop", "-s", args.session], check=False)


if __name__ == "__main__":
    main()
