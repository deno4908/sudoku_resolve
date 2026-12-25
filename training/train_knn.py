"""
Train Universal 11-Class HOG + Pixel KNN Classifier (32x32, 580-dim features) -> saved_models/digit_knn.joblib.
Evaluates k in {3, 5, 7} and cross-checks OpenCV cv2.ml.KNearest.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.digit_models import NOISE_CLASS, NUM_CLASSES, PATCH_SIZE, extract_hog_and_pixel_features


def train_knn(
    dataset_path: Path = ROOT_DIR / "data" / "sudoku_digits_v2.npz",
    out_path: Path = ROOT_DIR / "saved_models" / "digit_knn.joblib",
    max_train_samples: int = 27500,
) -> dict:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Run training/generate_dataset.py first.")

    data = np.load(dataset_path, allow_pickle=True)
    X_train = data["X_train"].astype(np.float32) / 255.0
    y_train = data["y_train"]
    X_val = data["X_val"].astype(np.float32) / 255.0
    y_val = data["y_val"]
    ds_meta = json.loads(str(data["meta_json"])) if "meta_json" in data else {}

    rng = np.random.default_rng(42)
    if len(X_train) > max_train_samples:
        keep_idx: list[int] = []
        per_cls = max_train_samples // NUM_CLASSES
        for cls in range(NUM_CLASSES):
            idxs = np.where(y_train == cls)[0]
            chosen = rng.choice(idxs, size=min(per_cls, len(idxs)), replace=False)
            keep_idx.extend(chosen.tolist())
        rng.shuffle(keep_idx)
        X_train = X_train[keep_idx]
        y_train = y_train[keep_idx]

    # Sample up to 6600 validation examples for quick k-search
    if len(X_val) > 6600:
        v_idx = rng.choice(len(X_val), size=6600, replace=False)
        X_val_sub, y_val_sub = X_val[v_idx], y_val[v_idx]
    else:
        X_val_sub, y_val_sub = X_val, y_val

    print(f"[KNN-v2] Extracting 580-dim HOG+Pixel features for train={len(X_train)}, val={len(X_val_sub)}...")
    t0 = time.perf_counter()
    F_train = extract_hog_and_pixel_features(X_train, patch_size=PATCH_SIZE)
    F_val = extract_hog_and_pixel_features(X_val_sub, patch_size=PATCH_SIZE)
    feat_time = round(time.perf_counter() - t0, 2)
    print(f"  Feature extraction done in {feat_time}s (shape={F_train.shape})")

    k_results: dict[int, float] = {}
    best_k = 5
    best_acc = 0.0
    best_clf = None

    for k in (3, 5, 7):
        t_k = time.perf_counter()
        clf = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean", n_jobs=-1)
        clf.fit(F_train, y_train)
        preds = clf.predict(F_val)
        acc = float(accuracy_score(y_val_sub, preds))
        k_results[k] = round(acc, 4)
        print(f"  scikit-learn KNN (k={k}) | val_acc={acc*100:.2f}% ({time.perf_counter()-t_k:.2f}s)")
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_clf = clf

    cv_knn = cv2.ml.KNearest_create()
    cv_knn.train(F_train.astype(np.float32), cv2.ml.ROW_SAMPLE, y_train.astype(np.int32))
    _, cv_res, _, _ = cv_knn.findNearest(F_val.astype(np.float32), k=best_k)
    cv_acc = float(accuracy_score(y_val_sub, cv_res.flatten().astype(np.int64)))
    print(f"  OpenCV cv2.ml.KNearest (k={best_k}) | val_acc={cv_acc*100:.2f}%")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "patch_size": PATCH_SIZE,
        "num_classes": NUM_CLASSES,
        "noise_class": NOISE_CLASS,
        "best_k": best_k,
        "best_val_acc": round(best_acc, 4),
        "opencv_knn_val_acc": round(cv_acc, 4),
        "k_search": k_results,
        "train_samples": int(len(F_train)),
        "feature_dim": int(F_train.shape[1]),
        "feature_extraction_sec": feat_time,
        "dataset_meta": ds_meta,
    }
    joblib.dump({"model": best_clf, "metadata": metadata}, out_path, compress=3)
    print(f"[DONE] Saved universal KNN model to {out_path} (k={best_k}, best_val_acc={best_acc*100:.2f}%)")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train universal 11-class HOG+Pixel KNN classifier.")
    parser.add_argument("--max-train-samples", type=int, default=27500)
    args = parser.parse_args()
    train_knn(max_train_samples=args.max_train_samples)


if __name__ == "__main__":
    main()
