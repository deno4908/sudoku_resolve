"""Fit HOG + Pixel KNN v5 locally using scikit-learn 1.8.0 & cv2.HOGDescriptor from Colab v5 66k subset."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.digit_recognizer import extract_hog_and_pixel_features


def main() -> None:
    t0 = time.perf_counter()
    subset_path = Path(r"C:\Users\The vinh\.gemini\antigravity\brain\cb9c60d6-4c9e-4100-9bab-093c5a0f9e91\scratch\v5_knn_subset_32.npz")
    d = np.load(subset_path, allow_pickle=True)
    X_tr = d["X_train"].astype(np.float32) / 255.0
    y_tr = d["y_train"].astype(np.int64)
    X_va = d["X_val"].astype(np.float32) / 255.0
    y_va = d["y_val"].astype(np.int64)
    ds_meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}

    print(f"[KNN v5] Extracting 580-D HOG+Pixel features for train={len(X_tr):,}, val={len(X_va):,}...", flush=True)
    F_tr = extract_hog_and_pixel_features(X_tr, patch_size=32)
    F_va = extract_hog_and_pixel_features(X_va, patch_size=32)

    best_k, best_acc, best_clf = 3, 0.0, None
    for k in (3, 5, 7):
        clf = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean", n_jobs=-1)
        clf.fit(F_tr, y_tr)
        acc = float(accuracy_score(y_va, clf.predict(F_va)))
        print(f"  [KNN v5] k={k} | v5_val_acc={acc*100:.2f}%", flush=True)
        if acc > best_acc:
            best_acc, best_k, best_clf = acc, k, clf

    # Check 660-Font Val too
    v3_npz = np.load(ROOT / "data" / "v3_val_sample.npz", allow_pickle=True)
    X3_32 = np.stack([cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA) for im in v3_npz["X_val"]], axis=0).astype(np.float32) / 255.0
    F3 = extract_hog_and_pixel_features(X3_32, patch_size=32)
    v3_acc = float(accuracy_score(v3_npz["y_val"], best_clf.predict(F3)))
    print(f"  [KNN v5] 660-Font Val (6,600) = {v3_acc*100:.2f}%", flush=True)

    out_path = ROOT / "saved_models" / "digit_knn.joblib"
    joblib.dump(
        {
            "model": best_clf,
            "metadata": {
                "version": "v5_super_knn",
                "patch_size": 32,
                "num_classes": 11,
                "noise_class": 10,
                "best_k": best_k,
                "best_val_acc": round(best_acc, 4),
                "v3_660font_val_acc": round(v3_acc, 4),
                "train_samples": int(len(F_tr)),
                "dataset_meta": ds_meta,
            },
        },
        out_path,
        compress=3,
    )
    print(f"[KNN v5 SAVED] {out_path} ({out_path.stat().st_size/1048576:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
