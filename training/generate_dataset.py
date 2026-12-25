"""
Maximum-Diversity Universal Digit Dataset Generator (11 Classes, 32x32):
- Classes 0..9 : Digits 0..9 across ALL validated system TTF/OTF fonts (~300+ fonts) + Hershey + ALL 60,000 MNIST
- Class 10     : Empty / noise / grid borders / smudges / shadows (rejection class)
- Includes real RGB Colored-Digit-on-Colored-Background CIE-Lab Delta-E simulation (35% of synthetic data)
  plus heavy perspective, aspect-ratio, blur, JPEG, thickness, occlusion, and noise augmentations.
Saves uint8 compressed dataset to data/sudoku_digits_v2.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.digit_models import NOISE_CLASS, PATCH_SIZE
from core.preprocessing import center_digit_patch, lab_color_distance_map

FONT_BLACKLIST_SUBSTRINGS = (
    "wingdng", "webding", "symbol", "marlett", "holomdl", "segmdl", "fluent",
    "bssym", "mtextra", "esstix", "casio", "emoji", "bookshelf", "outl", "refspcl",
    "vga", "holo", "mstmc", "nirmala", "msyi", "himalaya", "phagspa", "taile",
    "monbaiti", "ebrima", "gadugi", "javatext", "leelaw", "mmrtext", "mvboli",
    "sylfaen", "nyala", "estrangelo", "latha", "mangal", "raavi", "shruti",
    "tunga", "vrinda", "kalinga", "kartika", "gautami", "kokila", "aparaj",
    "utsaah", "vani", "vijaya", "iskpota", "dokchamp", "daunpenh", "khmer",
    "lao", "malgun", "meiryo", "mingliu", "msjh", "msyh", "simhei", "simsun",
    "yugoth", "bangers", "chiller", "jokerman", "juice", "magneto", "matura",
    "oldengl", "parchm", "playbill", "ravie", "showg", "snap", "stencil",
    "vineritc", "vivaldi", "vladimir", "curlz", "blackadd", "edward", "french",
    "freestyl", "gigi", "harngton", "kunstler", "mistral", "niag", "onyx",
    "palace", "pristina", "rage", "scriptbl", "temp", "alger", "castelar",
    "colonna", "harrington", "imprisha", "informal", "kristen", "wide",
)

HERSHEY_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
]


def discover_all_valid_digit_fonts() -> list[str]:
    """Scan C:\\Windows\\Fonts and validate that every font renders 10 distinct, legible digits 0..9."""
    fonts_dir = Path(r"C:\Windows\Fonts")
    if not fonts_dir.exists():
        return []

    candidates = sorted(list(fonts_dir.glob("*.ttf")) + list(fonts_dir.glob("*.otf")), key=lambda p: p.name.lower())
    valid: list[str] = []

    for fp in candidates:
        lname = fp.name.lower()
        if any(bad in lname for bad in FONT_BLACKLIST_SUBSTRINGS):
            continue
        try:
            font = ImageFont.truetype(str(fp), size=42)
        except Exception:
            continue

        renders: list[np.ndarray] = []
        ok = True
        for d in range(10):
            canvas = Image.new("L", (64, 64), 0)
            draw = ImageDraw.Draw(canvas)
            txt = str(d)
            bbox = draw.textbbox((0, 0), txt, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if th < 14 or tw < 4 or tw > 58 or th > 60:
                ok = False
                break
            aspect = tw / max(float(th), 1.0)
            if not (0.14 <= aspect <= 1.35):
                ok = False
                break
            draw.text(((64 - tw) / 2.0 - bbox[0], (64 - th) / 2.0 - bbox[1]), txt, fill=255, font=font)
            arr = np.array(canvas, dtype=np.uint8)
            fill_ratio = float(np.count_nonzero(arr > 40)) / float(max(tw * th, 1))
            if not (0.12 <= fill_ratio <= 0.85):
                ok = False
                break
            renders.append(arr)

        if not ok:
            continue

        # Verify digits are distinct (reject broken fonts rendering identical fallback glyph boxes)
        distinct = True
        for i in range(10):
            for j in range(i + 1, 10):
                diff = float(np.mean(np.abs(renders[i].astype(np.float32) - renders[j].astype(np.float32))))
                if diff < 3.0:
                    distinct = False
                    break
            if not distinct:
                break

        if distinct:
            valid.append(str(fp))

    return valid


def _render_ttf_rgba_or_gray(digit: int, font: ImageFont.FreeTypeFont, colored: bool, rng: np.random.Generator) -> np.ndarray:
    """Render digit either as clean grayscale or as RGB colored digit on colored/gradient background -> Delta-E."""
    text = str(digit)
    if not colored:
        canvas = Image.new("L", (64, 64), 0)
        draw = ImageDraw.Draw(canvas)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((64 - tw) / 2.0 - bbox[0], (64 - th) / 2.0 - bbox[1]), text, fill=255, font=font)
        return np.array(canvas, dtype=np.uint8)

    # Colored digit on colored/pastel/dark background -> exact CIE-Lab Delta-E extraction!
    for _ in range(12):
        bg_rgb = rng.integers(0, 256, size=3)
        fg_rgb = rng.integers(0, 256, size=3)
        # Ensure perceptual separation in Lab (>= 26)
        b_lab = cv2.cvtColor(bg_rgb.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).flatten()
        f_lab = cv2.cvtColor(fg_rgb.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).flatten()
        if float(np.linalg.norm(f_lab - b_lab)) >= 28.0:
            break

    img = Image.new("RGB", (64, 64), tuple(int(c) for c in bg_rgb))
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(
        ((64 - tw) / 2.0 - bbox[0], (64 - th) / 2.0 - bbox[1]),
        text,
        fill=tuple(int(c) for c in fg_rgb),
        font=font,
    )
    bgr = cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    # Optional subtle illumination gradient or JPEG compression artifact on colored cell
    if rng.random() < 0.45:
        yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
        grad = 1.0 + rng.uniform(-0.18, 0.18) * ((xx - 32) / 32.0) + rng.uniform(-0.18, 0.18) * ((yy - 32) / 32.0)
        bgr = np.clip(bgr.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        q = int(rng.integers(40, 88))
        _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    de, _ = lab_color_distance_map(bgr)
    de_max = float(de.max())
    if de_max < 10.0:
        return np.zeros((64, 64), dtype=np.uint8)
    # Soft threshold to clean background gradient residual
    floor = float(np.percentile(de, 60))
    soft = np.clip((de - floor) / max(de_max - floor, 1.0) * 255.0, 0, 255).astype(np.uint8)
    soft[soft < 35] = 0
    return soft


def _render_hershey(digit: int, rng: np.random.Generator) -> np.ndarray:
    canvas = np.zeros((64, 64), dtype=np.uint8)
    face = HERSHEY_FONTS[int(rng.integers(0, len(HERSHEY_FONTS)))]
    thick = int(rng.choice([2, 3, 4]))
    scale = float(rng.uniform(1.25, 1.65))
    txt = str(digit)
    (tw, th), _ = cv2.getTextSize(txt, face, scale, thick)
    x = max(2, (64 - tw) // 2)
    y = min(60, (64 + th) // 2)
    cv2.putText(canvas, txt, (x, y), face, scale, 255, thick, cv2.LINE_AA)
    return canvas


def _augment_to_patch32(canvas64: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Heavy realistic camera/screen/font geometric + photometric augmentation -> uint8 (32, 32)."""
    h, w = canvas64.shape[:2]
    img = canvas64

    # 1. Rotation + affine shear + aspect-ratio stretch (handles condensed 25x25/100x100 & wide fonts)
    angle = float(rng.uniform(-15.0, 15.0))
    shear_x = float(rng.uniform(-0.16, 0.16))
    shear_y = float(rng.uniform(-0.08, 0.08))
    sx = float(rng.uniform(0.75, 1.28))
    sy = float(rng.uniform(0.85, 1.15))

    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    m[0, 0] *= sx
    m[0, 1] += shear_x
    m[1, 0] += shear_y
    m[1, 1] *= sy
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # 2. Optional 3D perspective skew on the digit itself
    if rng.random() < 0.35:
        j = 5.5
        src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst = src + rng.uniform(-j, j, size=(4, 2)).astype(np.float32)
        mp = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, mp, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # 3. Stroke weight jitter (erode/dilate)
    r_m = rng.random()
    if r_m < 0.25:
        k = int(rng.choice([2, 3]))
        img = cv2.dilate(img, np.ones((k, k), np.uint8), iterations=1)
    elif r_m < 0.42:
        img = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)

    # 4. Optical or motion blur (simulates camera defocus & tiny 100x100 low-res upscaling)
    r_b = rng.random()
    if r_b < 0.38:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.4, 1.35)))
    elif r_b < 0.50:
        # Downsample then upsample to mimic low-res tiny grid cells (16x16..100x100)
        lo = int(rng.integers(14, 24))
        img = cv2.resize(cv2.resize(img, (lo, lo), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)

    # 5. Tight crop and standardize to 32x32
    ys, xs = np.where(img > 24)
    if ys.size < 10:
        return np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    crop = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    inner_max = int(rng.integers(20, 27))
    patch_f = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=inner_max)

    # 6. Photometric jitter + sensor noise + occasional tiny edge border sliver
    if rng.random() < 0.30:
        patch_f = np.power(np.clip(patch_f, 0.0, 1.0), float(rng.uniform(0.7, 1.4))).astype(np.float32)
    if rng.random() < 0.35:
        noise = rng.normal(0.0, float(rng.uniform(0.01, 0.055)), size=patch_f.shape).astype(np.float32)
        patch_f = np.clip(patch_f + noise, 0.0, 1.0)
    if rng.random() < 0.16:
        side = int(rng.integers(0, 4))
        t = int(rng.integers(1, 3))
        val = float(rng.uniform(0.25, 0.85))
        if side == 0:
            patch_f[:t, :] = np.maximum(patch_f[:t, :], val)
        elif side == 1:
            patch_f[-t:, :] = np.maximum(patch_f[-t:, :], val)
        elif side == 2:
            patch_f[:, :t] = np.maximum(patch_f[:, :t], val)
        else:
            patch_f[:, -t:] = np.maximum(patch_f[:, -t:], val)

    return np.clip(patch_f * 255.0, 0, 255).astype(np.uint8)


def generate_noise_class10(count: int, rng: np.random.Generator) -> np.ndarray:
    """Generate Class 10 samples (blank, border strips, grid corners, speckles, shadow gradients)."""
    samples = np.zeros((count, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    for i in range(count):
        kind = rng.random()
        p = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        if kind < 0.22:
            p = np.clip(rng.normal(0.03, 0.04, (PATCH_SIZE, PATCH_SIZE)), 0.0, 0.30)
        elif kind < 0.52:
            for _ in range(int(rng.integers(1, 3))):
                edge = int(rng.integers(0, 4))
                t = int(rng.integers(1, 5))
                val = float(rng.uniform(0.35, 1.0))
                if edge == 0:
                    p[:t, :] = val
                elif edge == 1:
                    p[-t:, :] = val
                elif edge == 2:
                    p[:, :t] = val
                else:
                    p[:, -t:] = val
        elif kind < 0.76:
            for _ in range(int(rng.integers(1, 6))):
                cx, cy = int(rng.integers(2, PATCH_SIZE - 2)), int(rng.integers(2, PATCH_SIZE - 2))
                cv2.circle(p, (cx, cy), int(rng.integers(1, 3)), float(rng.uniform(0.25, 0.95)), -1)
        elif kind < 0.90:
            # Cross/T/L-junction fragments from thick subgrid intersections
            cv2.line(
                p,
                (int(rng.integers(0, 6)), int(rng.integers(0, PATCH_SIZE))),
                (int(rng.integers(PATCH_SIZE - 6, PATCH_SIZE)), int(rng.integers(0, 6))),
                float(rng.uniform(0.4, 1.0)),
                int(rng.integers(1, 4)),
            )
        else:
            # Smooth shadow ramp across cell
            yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float32) / PATCH_SIZE
            ang = float(rng.uniform(0, 2 * np.pi))
            p = np.clip(0.35 * (np.cos(ang) * xx + np.sin(ang) * yy) + 0.2, 0.0, 0.6)
        samples[i] = np.clip(p * 255.0, 0, 255).astype(np.uint8)
    return samples


def load_all_mnist_digits(data_dir: Path, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Load ALL 60,000 MNIST handwritten samples (0..9) and standardize to uint8 (32, 32)."""
    try:
        from torchvision import datasets

        ds = datasets.MNIST(root=str(data_dir / "mnist_raw"), train=True, download=False)
        imgs = ds.data.numpy()
        labels = ds.targets.numpy()

        out_x = np.empty((len(imgs), PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        out_y = labels.astype(np.int64)
        valid_mask = np.ones(len(imgs), dtype=bool)

        for i in range(len(imgs)):
            raw = imgs[i]
            ys, xs = np.where(raw > 25)
            if ys.size < 8:
                valid_mask[i] = False
                continue
            crop = raw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            inner_max = int(rng.integers(21, 26))
            p = center_digit_patch(crop, out_size=PATCH_SIZE, inner_max=inner_max)
            out_x[i] = np.clip(p * 255.0, 0, 255).astype(np.uint8)

        return out_x[valid_mask], out_y[valid_mask]
    except Exception as exc:
        print(f"[WARN] Could not load MNIST ({exc}).")
        return np.empty((0, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8), np.empty((0,), dtype=np.int64)


def build_mega_dataset(
    printed_per_digit: int = 9000,
    noise_samples: int = 11000,
    val_ratio: float = 0.12,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    data_dir = ROOT_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    font_paths = discover_all_valid_digit_fonts()
    print(f"[MEGA-DATA] Validated {len(font_paths)} distinct readable system fonts!")

    loaded_fonts: list[ImageFont.FreeTypeFont] = []
    for fp in font_paths:
        for sz in (36, 44):
            try:
                loaded_fonts.append(ImageFont.truetype(fp, size=sz))
            except Exception:
                continue

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    # 1. Printed + Colored CIE-Lab Delta-E synthetic digits 0..9
    for digit in range(10):
        arr = np.empty((printed_per_digit, PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        for i in range(printed_per_digit):
            if loaded_fonts and rng.random() < 0.92:
                font = loaded_fonts[int(rng.integers(0, len(loaded_fonts)))]
                colored = bool(rng.random() < 0.35)
                base = _render_ttf_rgba_or_gray(digit, font, colored=colored, rng=rng)
            else:
                base = _render_hershey(digit, rng)
            arr[i] = _augment_to_patch32(base, rng)
        all_x.append(arr)
        all_y.append(np.full((printed_per_digit,), digit, dtype=np.int64))
        print(f"  Generated {printed_per_digit} multi-font & colored samples for digit {digit}")

    # 2. Class 10: Empty / Noise / Grid-line artifacts
    noise_x = generate_noise_class10(noise_samples, rng)
    all_x.append(noise_x)
    all_y.append(np.full((noise_samples,), NOISE_CLASS, dtype=np.int64))
    print(f"  Generated {noise_samples} Class-10 (empty/noise) samples")

    # 3. ALL 60,000 MNIST handwritten samples (0..9)
    mx, my = load_all_mnist_digits(data_dir, rng)
    if len(mx) > 0:
        all_x.append(mx)
        all_y.append(my)
        print(f"  Added {len(mx)} standardized MNIST handwritten samples (digits 0..9)")

    x_full = np.concatenate(all_x, axis=0)
    y_full = np.concatenate(all_y, axis=0)

    # Stratified split across all 11 classes
    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in range(11):
        c_idx = np.where(y_full == cls)[0]
        rng.shuffle(c_idx)
        n_val = max(1, int(round(len(c_idx) * val_ratio)))
        val_idx.extend(c_idx[:n_val].tolist())
        train_idx.extend(c_idx[n_val:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    X_train, y_train = x_full[train_idx], y_full[train_idx]
    X_val, y_val = x_full[val_idx], y_full[val_idx]

    meta = {
        "version": "v2_universal_32x32_11cls",
        "patch_size": PATCH_SIZE,
        "num_classes": 11,
        "noise_class": NOISE_CLASS,
        "num_fonts": len(font_paths),
        "printed_per_digit": printed_per_digit,
        "mnist_count": int(len(mx)),
        "noise_samples": noise_samples,
        "train_size": int(len(X_train)),
        "val_size": int(len(X_val)),
        "seed": seed,
    }

    out_path = data_dir / "sudoku_digits_v2.npz"
    np.savez_compressed(
        out_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        meta_json=np.array(json.dumps(meta)),
    )
    print(f"[DONE] Saved universal dataset to {out_path} (train={len(X_train)}, val={len(X_val)}, fonts={len(font_paths)})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate universal multi-font, colored & MNIST digit dataset.")
    parser.add_argument("--printed-per-digit", type=int, default=9000)
    parser.add_argument("--noise-samples", type=int, default=11000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_mega_dataset(
        printed_per_digit=args.printed_per_digit,
        noise_samples=args.noise_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
