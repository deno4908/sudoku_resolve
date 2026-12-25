"""
Unified Inference Wrappers for ResNet-SE CNN (PyTorch + Selective TTA) and HOG-KNN Recognizers.
Supports both v2 universal 11-class (0..9 + class 10 noise) 32x32 models and legacy 10-class 28x28 models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import joblib
import numpy as np
import torch

from core.digit_models import (
    NOISE_CLASS,
    NUM_CLASSES,
    PATCH_SIZE,
    SudokuApexStudent64,
    SudokuConvNeXtSE48,
    SudokuConvNeXtV2_48,
    SudokuConvNeXtV2_64,
    SudokuConvViT48,
    SudokuConvViT64,
    SudokuCoordMSNet48,
    SudokuDenseECA64,
    SudokuDenseECAFast64,
    SudokuDigitCNN,
    SudokuResNetCBAM48,
    SudokuResNetCBAM64,
    SudokuResNetCNN,
    extract_hog_and_pixel_features,
)


def _resize_patches(arr: np.ndarray, target_size: int) -> np.ndarray:
    if arr.shape[1] == target_size and arr.shape[2] == target_size:
        return arr
    out = np.empty((len(arr), target_size, target_size), dtype=np.float32)
    for i in range(len(arr)):
        interp = cv2.INTER_AREA if arr.shape[1] > target_size else cv2.INTER_CUBIC
        out[i] = cv2.resize(arr[i], (target_size, target_size), interpolation=interp)
    return out


def _make_tta_views(patch: np.ndarray, rich: bool = False, ultra: bool = False) -> np.ndarray:
    """Create gentle geometric + stroke TTA views (5-view v3..v6, 7-view v7, or 9-view v8 Ugly/AR TTA)."""
    h, w = patch.shape
    c = (w / 2.0, h / 2.0)
    views = [patch]
    if ultra:
        specs = (
            (-5.0, 1.0, 0.0, 0.0),
            (5.0, 1.0, 0.0, 0.0),
            (0.0, 0.93, 0.0, 0.0),
            (0.0, 1.07, 0.0, 0.0),
            (0.0, 1.0, -1.6, 0.0),
            (0.0, 1.0, 1.6, 0.0),
        )
    elif rich:
        specs = (
            (-3.5, 1.0, 0.0, 0.0),
            (3.5, 1.0, 0.0, 0.0),
            (0.0, 0.94, 0.0, 0.0),
            (0.0, 1.06, 0.0, 0.0),
            (0.0, 1.0, -1.5, 0.0),
            (0.0, 1.0, 1.5, 0.0),
        )
    else:
        specs = ((-3.5, 1.0, 0.0, 0.0), (3.5, 1.0, 0.0, 0.0), (0.0, 0.95, 0.0, 0.0), (0.0, 1.05, 0.0, 0.0))
    for angle, scale, dx, dy in specs:
        m = cv2.getRotationMatrix2D(c, angle, scale)
        m[0, 2] += dx
        m[1, 2] += dy
        views.append(cv2.warpAffine(patch, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0))
    if ultra:
        # Stroke-thickness contrast TTA: rescues faint broken pencil (gamma 0.72) & heavy smeared marker (gamma 1.35)
        views.append(np.power(np.clip(patch, 0.0, 1.0), 0.72).astype(np.float32))
        views.append(np.power(np.clip(patch, 0.0, 1.0), 1.35).astype(np.float32))
    return np.stack(views, axis=0).astype(np.float32)


class CNNDigitRecognizer:
    """PyTorch CNN / Multi-Architecture Ensemble recognizer with temperature calibration & selective TTA."""

    def __init__(self, model_path: str | Path, device: Optional[str] = None) -> None:
        self.model_path = Path(model_path)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
        self.arch = str(self.metadata.get("arch", "legacy_cnn_28"))
        v7_64_archs = ("ensemble_v7_apex64", "ensemble_v7_64", "resnet_cbam_64", "convnextv2_64", "conv_vit_64", "dense_eca_64", "dense_eca_fast_64", "apex_student_64")
        v3_archs = ("ensemble_v8_48", "ensemble_v7_48", "ensemble_v5_48", "ensemble_v3_48", "resnet_cbam_48", "convnext_se_48", "conv_vit_48", "dense_eca_48", "coord_ms_48", "convnextv2_48")
        default_ps = 64 if self.arch in v7_64_archs else (48 if self.arch in v3_archs else (32 if self.arch == "resnet_se_32" else 28))
        self.patch_size = int(self.metadata.get("patch_size", default_ps))
        self.num_classes = int(self.metadata.get("num_classes", NUM_CLASSES if default_ps >= 32 else 10))
        self.noise_class = int(self.metadata.get("noise_class", NOISE_CLASS if self.num_classes == 11 else 0))

        self.models: list[torch.nn.Module] = []
        self.model_keys: list[str] = []
        self.ensemble_weights: list[float] = []
        self.temperatures: list[float] = []
        self.moe_gate: dict | None = self.metadata.get("moe_gate") if isinstance(self.metadata.get("moe_gate"), dict) else None

        if self.arch == "ensemble_v8_48" and isinstance(checkpoint, dict) and "models" in checkpoint:
            models_dict = checkpoint["models"]
            weights = self.metadata.get("ensemble_weights", {})
            temps = self.metadata.get("temperatures", {})
            v8_factory = (
                ("resnet_cbam", lambda: SudokuResNetCBAM48(num_classes=self.num_classes), 0.24),
                ("convnext_se", lambda: SudokuConvNeXtSE48(num_classes=self.num_classes), 0.14),
                ("conv_vit", lambda: SudokuConvViT48(num_classes=self.num_classes, img_size=self.patch_size), 0.20),
                ("dense_eca", lambda: SudokuDenseECAFast64(num_classes=self.num_classes), 0.12),
                ("coord_ms", lambda: SudokuCoordMSNet48(num_classes=self.num_classes, img_size=self.patch_size), 0.16),
                ("convnext_v2", lambda: SudokuConvNeXtV2_48(num_classes=self.num_classes), 0.14),
            )
            for key, builder, def_w in v8_factory:
                if key in models_dict:
                    net_i = builder().to(self.device)
                    net_i.load_state_dict(models_dict[key])
                    net_i.eval()
                    self.models.append(net_i)
                    self.model_keys.append(key)
                    self.ensemble_weights.append(float(weights.get(key, def_w)))
                    self.temperatures.append(max(0.25, float(temps.get(key, 1.0))))
            w_sum = sum(self.ensemble_weights) or 1.0
            self.ensemble_weights = [w / w_sum for w in self.ensemble_weights]
            self.model: torch.nn.Module = self.models[0]
        elif self.arch == "ensemble_v7_48" and isinstance(checkpoint, dict) and "models" in checkpoint:
            models_dict = checkpoint["models"]
            weights = self.metadata.get("ensemble_weights", {})
            temps = self.metadata.get("temperatures", {})
            v7_48_factory = (
                ("resnet_cbam", lambda: SudokuResNetCBAM48(num_classes=self.num_classes), 0.32),
                ("convnext_se", lambda: SudokuConvNeXtSE48(num_classes=self.num_classes), 0.22),
                ("conv_vit", lambda: SudokuConvViT48(num_classes=self.num_classes, img_size=self.patch_size), 0.24),
                ("dense_eca", lambda: SudokuDenseECAFast64(num_classes=self.num_classes), 0.22),
            )
            for key, builder, def_w in v7_48_factory:
                if key in models_dict:
                    net_i = builder().to(self.device)
                    net_i.load_state_dict(models_dict[key])
                    net_i.eval()
                    self.models.append(net_i)
                    self.ensemble_weights.append(float(weights.get(key, def_w)))
                    self.temperatures.append(max(0.25, float(temps.get(key, 1.0))))
            w_sum = sum(self.ensemble_weights) or 1.0
            self.ensemble_weights = [w / w_sum for w in self.ensemble_weights]
            self.model: torch.nn.Module = self.models[0]
        elif self.arch == "ensemble_v7_apex64" and isinstance(checkpoint, dict) and "models" in checkpoint:
            models_dict = checkpoint["models"]
            weights = self.metadata.get("ensemble_weights", {})
            temps = self.metadata.get("temperatures", {})
            apex_factory = (
                ("resnet_cbam", lambda: SudokuResNetCBAM48(num_classes=self.num_classes), 0.30),
                ("convnext_se", lambda: SudokuConvNeXtSE48(num_classes=self.num_classes), 0.24),
                ("conv_vit_64", lambda: SudokuConvViT48(num_classes=self.num_classes, img_size=self.patch_size), 0.24),
                ("dense_eca_fast_64", lambda: SudokuDenseECAFast64(num_classes=self.num_classes), 0.22),
            )
            for key, builder, def_w in apex_factory:
                if key in models_dict:
                    net_i = builder().to(self.device)
                    net_i.load_state_dict(models_dict[key])
                    net_i.eval()
                    self.models.append(net_i)
                    self.ensemble_weights.append(float(weights.get(key, def_w)))
                    self.temperatures.append(max(0.25, float(temps.get(key, 1.0))))
            w_sum = sum(self.ensemble_weights) or 1.0
            self.ensemble_weights = [w / w_sum for w in self.ensemble_weights]
            self.model: torch.nn.Module = self.models[0]
        elif self.arch == "ensemble_v7_64" and isinstance(checkpoint, dict) and "models" in checkpoint:
            models_dict = checkpoint["models"]
            weights = self.metadata.get("ensemble_weights", {})
            temps = self.metadata.get("temperatures", {})
            v7_factory = (
                ("resnet_cbam_64", SudokuResNetCBAM64, 0.30),
                ("convnextv2_64", SudokuConvNeXtV2_64, 0.24),
                ("conv_vit_64", SudokuConvViT64, 0.24),
                ("dense_eca_64", SudokuDenseECA64, 0.22),
                ("apex_student_64", SudokuApexStudent64, 0.20),
            )
            for key, cls, def_w in v7_factory:
                if key in models_dict:
                    net_i = cls(num_classes=self.num_classes).to(self.device)
                    net_i.load_state_dict(models_dict[key])
                    net_i.eval()
                    self.models.append(net_i)
                    self.ensemble_weights.append(float(weights.get(key, def_w)))
                    self.temperatures.append(max(0.25, float(temps.get(key, 1.0))))
            w_sum = sum(self.ensemble_weights) or 1.0
            self.ensemble_weights = [w / w_sum for w in self.ensemble_weights]
            self.model: torch.nn.Module = self.models[0]
        elif self.arch in ("ensemble_v5_48", "ensemble_v3_48") and isinstance(checkpoint, dict) and "models" in checkpoint:
            models_dict = checkpoint["models"]
            weights = self.metadata.get("ensemble_weights", {})
            temps = self.metadata.get("temperatures", {})
            if "resnet_cbam" in models_dict:
                m_a = SudokuResNetCBAM48(num_classes=self.num_classes).to(self.device)
                m_a.load_state_dict(models_dict["resnet_cbam"])
                m_a.eval()
                self.models.append(m_a)
                self.ensemble_weights.append(float(weights.get("resnet_cbam", 0.35)))
                self.temperatures.append(max(0.25, float(temps.get("resnet_cbam", 1.0))))
            if "convnext_se" in models_dict:
                m_b = SudokuConvNeXtSE48(num_classes=self.num_classes).to(self.device)
                m_b.load_state_dict(models_dict["convnext_se"])
                m_b.eval()
                self.models.append(m_b)
                self.ensemble_weights.append(float(weights.get("convnext_se", 0.30)))
                self.temperatures.append(max(0.25, float(temps.get("convnext_se", 1.0))))
            if "conv_vit" in models_dict:
                m_c = SudokuConvViT48(num_classes=self.num_classes).to(self.device)
                m_c.load_state_dict(models_dict["conv_vit"])
                m_c.eval()
                self.models.append(m_c)
                self.ensemble_weights.append(float(weights.get("conv_vit", 0.35)))
                self.temperatures.append(max(0.25, float(temps.get("conv_vit", 1.0))))
            w_sum = sum(self.ensemble_weights) or 1.0
            self.ensemble_weights = [w / w_sum for w in self.ensemble_weights]
            self.model: torch.nn.Module = self.models[0]
        else:
            if self.arch == "resnet_cbam_64":
                net: torch.nn.Module = SudokuResNetCBAM64(num_classes=self.num_classes).to(self.device)
            elif self.arch == "convnextv2_64":
                net = SudokuConvNeXtV2_64(num_classes=self.num_classes).to(self.device)
            elif self.arch == "conv_vit_64":
                net = SudokuConvViT64(num_classes=self.num_classes).to(self.device)
            elif self.arch == "dense_eca_64":
                net = SudokuDenseECA64(num_classes=self.num_classes).to(self.device)
            elif self.arch == "apex_student_64":
                net = SudokuApexStudent64(num_classes=self.num_classes).to(self.device)
            elif self.arch == "resnet_cbam_48":
                net = SudokuResNetCBAM48(num_classes=self.num_classes).to(self.device)
            elif self.arch == "convnext_se_48":
                net = SudokuConvNeXtSE48(num_classes=self.num_classes).to(self.device)
            elif self.arch == "conv_vit_48":
                net = SudokuConvViT48(num_classes=self.num_classes).to(self.device)
            elif self.arch == "resnet_se_32":
                net = SudokuResNetCNN(num_classes=self.num_classes).to(self.device)
            else:
                net = SudokuDigitCNN(num_classes=self.num_classes).to(self.device)

            state_dict = (
                checkpoint["model_state_dict"]
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
                else checkpoint
            )
            net.load_state_dict(state_dict)
            net.eval()
            self.model = net
            self.models = [net]
            self.ensemble_weights = [1.0]
            self.temperatures = [max(0.25, float(self.metadata.get("temperature", 1.0)))]

    @torch.inference_mode()
    def _forward_probs(self, arr: np.ndarray, chunk_size: int = 256) -> np.ndarray:
        probs_list: list[np.ndarray] = []
        mg = self.moe_gate if (self.moe_gate and len(self.model_keys) == len(self.models)) else None
        for i in range(0, len(arr), chunk_size):
            batch = torch.from_numpy(arr[i : i + chunk_size, None, :, :]).to(self.device)
            if mg is not None:
                w_clean = mg.get("clean_weights", {})
                w_ugly = mg.get("ugly_weights", {})
                p_clean = None
                p_ugly = None
                for key, net, temp in zip(self.model_keys, self.models, self.temperatures):
                    p = torch.softmax(net(batch) / temp, dim=1)
                    if key in w_clean:
                        wc = float(w_clean[key])
                        p_clean = p * wc if p_clean is None else (p_clean + p * wc)
                    if key in w_ugly:
                        wu = float(w_ugly[key])
                        p_ugly = p * wu if p_ugly is None else (p_ugly + p * wu)
                conf_a = p_clean.amax(dim=1, keepdim=True)
                g_min = float(mg.get("g_min", 0.12))
                g_max = float(mg.get("g_max", 0.82))
                sh = float(mg.get("sharpness", 12.0))
                if mg.get("mode") == "rel_conf":
                    conf_b = p_ugly.amax(dim=1, keepdim=True)
                    bias = float(mg.get("bias", 0.05))
                    gate = g_min + (g_max - g_min) * torch.sigmoid(sh * (conf_a - conf_b + bias))
                else:
                    tau = float(mg.get("tau", 0.92))
                    gate = g_min + (g_max - g_min) * torch.sigmoid(sh * (conf_a - tau))
                blended = gate * p_clean + (1.0 - gate) * p_ugly
            else:
                blended = None
                for net, weight, temp in zip(self.models, self.ensemble_weights, self.temperatures):
                    logits = net(batch)
                    p = torch.softmax(logits / temp, dim=1) * weight
                    blended = p if blended is None else (blended + p)
            probs_list.append(blended.cpu().numpy())
        return np.concatenate(probs_list, axis=0)

    def predict_proba_batch(
        self,
        patches: np.ndarray,
        use_tta: bool = True,
        tta_threshold: float = 0.72,
        allow_zero: bool = True,
    ) -> np.ndarray:
        """Return full calibrated (N, C) probability matrix (with optional selective TTA) for MAP decoding."""
        if len(patches) == 0:
            return np.empty((0, self.num_classes), dtype=np.float32)
        arr = np.asarray(patches, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        arr = _resize_patches(arr, self.patch_size)

        chunk = 128 if (self.patch_size >= 64 or len(self.models) >= 4) else 256
        probs = self._forward_probs(arr, chunk_size=chunk)

        # Selective Test-Time Augmentation only on truly uncertain digits
        if use_tta:
            max_p = probs.max(axis=1)
            ver_s = str(self.metadata.get("version", ""))
            is_v8 = "v8" in self.arch or "v8" in ver_s
            is_v7 = is_v8 or "v7" in self.arch or "v7" in ver_s or self.patch_size >= 64
            base_th = max(tta_threshold, 0.85) if is_v8 else (max(tta_threshold, 0.78) if is_v7 else tta_threshold)
            eff_thresh = base_th if len(arr) <= 500 else 0.68
            uncertain_idx = np.where(max_p < eff_thresh)[0]
            if 0 < len(uncertain_idx) <= 800:
                n_views = 9 if is_v8 else (7 if is_v7 else 5)
                tta_stack = np.concatenate(
                    [_make_tta_views(arr[idx], rich=is_v7, ultra=is_v8) for idx in uncertain_idx],
                    axis=0,
                )
                tta_probs = self._forward_probs(tta_stack, chunk_size=chunk).reshape(len(uncertain_idx), n_views, -1).mean(axis=1)
                for k, orig_idx in enumerate(uncertain_idx):
                    probs[orig_idx] = tta_probs[k]

        # On standard <=9x9 boards, digit '0' is mathematically impossible (only 1..9 or Class-10 NOISE exist!)
        if not allow_zero and self.noise_class != 0 and probs.shape[1] > 1:
            probs = probs.copy()
            probs[:, 0] = 0.0
            row_sums = probs.sum(axis=1, keepdims=True)
            probs = np.divide(probs, np.maximum(row_sums, 1e-8))

        return probs.astype(np.float32)

    def predict_batch(
        self,
        patches: np.ndarray,
        use_tta: bool = True,
        tta_threshold: float = 0.72,
        allow_zero: bool = True,
    ) -> tuple[list[int], list[float]]:
        """Predict class indices (0..9 or noise_class) and confidences for (N, H, W) patches."""
        if len(patches) == 0:
            return [], []
        probs = self.predict_proba_batch(
            patches,
            use_tta=use_tta,
            tta_threshold=tta_threshold,
            allow_zero=allow_zero,
        )
        preds = np.argmax(probs, axis=1).tolist()
        confs = [round(float(probs[i, p]), 4) for i, p in enumerate(preds)]
        return preds, confs


class KNNDigitRecognizer:
    """HOG + Pixel KNN recognizer trained with scikit-learn KNeighborsClassifier."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        payload = joblib.load(self.model_path)
        if isinstance(payload, dict) and "model" in payload:
            self.model = payload["model"]
            self.metadata = payload.get("metadata", {})
        else:
            self.model = payload
            self.metadata = {}
        self.patch_size = int(self.metadata.get("patch_size", PATCH_SIZE if self.metadata.get("num_classes") == 11 else 28))
        self.num_classes = int(self.metadata.get("num_classes", len(self.model.classes_)))
        self.noise_class = int(self.metadata.get("noise_class", NOISE_CLASS if self.num_classes == 11 else 0))

    def predict_batch(self, patches: np.ndarray, allow_zero: bool = True, **_kwargs) -> tuple[list[int], list[float]]:
        if len(patches) == 0:
            return [], []
        arr = np.asarray(patches, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        arr = _resize_patches(arr, self.patch_size)
        feats = extract_hog_and_pixel_features(arr, patch_size=self.patch_size)
        probs = self.model.predict_proba(feats)
        classes = self.model.classes_
        if not allow_zero and self.noise_class != 0:
            zero_cols = np.where(classes == 0)[0]
            if len(zero_cols) > 0:
                probs = probs.copy()
                probs[:, zero_cols[0]] = 0.0
                probs = np.divide(probs, np.maximum(probs.sum(axis=1, keepdims=True), 1e-8))
        idx = np.argmax(probs, axis=1)
        preds = [int(classes[i]) for i in idx]
        confs = [round(float(probs[row, i]), 4) for row, i in enumerate(idx)]
        return preds, confs


class RecognizerManager:
    """Manages loading and switching between CNN and KNN recognizers."""

    def __init__(self, models_dir: str | Path = "saved_models") -> None:
        self.models_dir = Path(models_dir)
        self._recognizers: dict[str, CNNDigitRecognizer | KNNDigitRecognizer] = {}
        self.reload()

    def reload(self) -> None:
        self._recognizers.clear()
        cnn_path = self.models_dir / "digit_cnn.pt"
        knn_path = self.models_dir / "digit_knn.joblib"

        if cnn_path.exists():
            self._recognizers["cnn"] = CNNDigitRecognizer(cnn_path)
        if knn_path.exists():
            self._recognizers["knn"] = KNNDigitRecognizer(knn_path)

    def available_models(self) -> list[str]:
        return list(self._recognizers.keys())

    def get(self, model_name: str = "cnn") -> CNNDigitRecognizer | KNNDigitRecognizer:
        key = model_name.lower().strip()
        if key not in self._recognizers:
            avail = self.available_models()
            if not avail:
                raise FileNotFoundError(
                    f"No trained models found in '{self.models_dir}'. "
                    "Please run training/train_cnn.py and training/train_knn.py first."
                )
            raise ValueError(f"Model '{model_name}' is not available. Loaded models: {avail}")
        return self._recognizers[key]

    def device_info(self) -> str:
        if "cnn" in self._recognizers:
            dev = self._recognizers["cnn"].device
            if dev.type == "cuda":
                return f"CUDA ({torch.cuda.get_device_name(0)})"
            return "CPU"
        return "CUDA" if torch.cuda.is_available() else "CPU"
