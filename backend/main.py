"""
FastAPI Backend Server + Mobile Web App (PWA) for Sudoku Solver (NMXLA).
Run with: uvicorn backend.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import json
import mimetypes
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

mimetypes.add_type("image/svg+xml", ".svg")

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from backend.schemas import (
    HealthResponse,
    LabCompareResponse,
    ReSolveRequest,
    ReSolveResponse,
    SolveFrameResponse,
    SolveImageResponse,
)
from backend.session_store import SessionStore
from core.lab_visualizer import generate_syllabus_lab_panels
from core.overlay import encode_image_base64
from core.pipeline import SudokuPipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
MODELS_DIR = ROOT_DIR / "saved_models"
REPORTS_DIR = ROOT_DIR / "reports"
SAMPLES_DIR = STATIC_DIR / "samples"

DEMO_SAMPLES_META: list[dict[str, str]] = [
    {
        "id": "web_thin_9x9",
        "title": "Sudoku Web (Nét mảnh)",
        "badge": "9×9 • Pastel",
        "description": "Font nét mảnh + ô highlight pastel kiểu Sudoku.com",
    },
    {
        "id": "rainbow_9x9",
        "title": "Chữ Màu Cầu Vồng",
        "badge": "9×9 • CIE-Lab",
        "description": "Chữ số đa sắc đỏ/vàng/xanh/tím kiểm tra tách màu ΔE",
    },
    {
        "id": "dark_mode_9x9",
        "title": "Dark Mode Điện thoại",
        "badge": "9×9 • Dark UI",
        "description": "Ảnh chụp màn hình game Sudoku giao diện tối Dark Mode",
    },
    {
        "id": "dense_16x16",
        "title": "Siêu Lưới 16×16",
        "badge": "16×16 • 256 ô",
        "description": "Tự động nhận diện bảng lớn đa chữ số 1..16",
    },
]

pipeline: Optional[SudokuPipeline] = None
sessions = SessionStore(max_items=30, ttl_seconds=3600.0)


def get_pipeline() -> SudokuPipeline:
    global pipeline
    if pipeline is None:
        pipeline = SudokuPipeline(models_dir=MODELS_DIR, board_size=None)
    return pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_pipeline()
    yield


app = FastAPI(
    title="Sudoku Solver API — Nhập môn Xử lý Ảnh (NMXLA)",
    version="1.0.0",
    description="OpenCV Board Detection + Perspective Transform + CNN/KNN Digit OCR + Backtracking + Inverse Overlay",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_upload_image(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes safely and auto-apply EXIF phone camera orientation."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        rgb = np.array(pil_img, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode image file. Use JPG/PNG/WEBP.")

    # Allow up to 4096px so dense 16x16..100x100 Sudoku images keep razor-sharp tiny digits
    h, w = bgr.shape[:2]
    if max(h, w) > 4096:
        scale = 4096.0 / max(h, w)
        bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return bgr


def _collect_model_details(pipe: SudokuPipeline) -> dict:
    details: dict = {}
    recs = getattr(pipe.recognizers, "_recognizers", {})
    if "cnn" in recs:
        m = getattr(recs["cnn"], "metadata", {}) or {}
        ds = m.get("dataset_meta", {}) or {}
        arch = m.get("arch", "resnet_se_32")
        ver = str(m.get("version", ""))
        if "v8" in ver or "v8" in arch:
            cnn_label = "v8 Ultra 6-Arch Super-Ensemble (CNN + ConvNeXt + ViT + DenseECA + CoordMS + ConvNeXtV2)"
        elif "v7" in ver or "v7" in arch:
            cnn_label = "v7 Apex 4-Arch Super-Ensemble (CNN + ConvNeXt + ViT + DenseECA)"
        elif "v6" in ver:
            cnn_label = "v6 Super-Ensemble (CNN + ConvNeXt + ViT)"
        elif "v5" in ver or arch == "ensemble_v5_48":
            cnn_label = "v5 Super-Ensemble (CNN + ConvNeXt + ViT)"
        elif "v4" in ver:
            cnn_label = "v4 Deep Ensemble (48×48)"
        elif arch == "ensemble_v3_48":
            cnn_label = "v3 Deep Ensemble (48×48)"
        else:
            cnn_label = arch
        details["cnn"] = {
            "arch": arch,
            "version": ver or arch,
            "label": cnn_label,
            "patch_size": int(m.get("patch_size", getattr(recs["cnn"], "patch_size", 48))),
            "val_acc": m.get("best_val_acc"),
            "unseen_hw_test_acc": m.get("unseen_hw_test_acc"),
            "v3_660font_val_acc": m.get("v3_660font_val_acc"),
            "macro_f1": m.get("macro_f1"),
            "fonts": ds.get("num_font_variants"),
            "train_samples": ds.get("train_size"),
        }
    if "knn" in recs:
        m = getattr(recs["knn"], "metadata", {}) or {}
        kver = str(m.get("version", ""))
        details["knn"] = {
            "version": kver or "knn",
            "label": "KNN v5 (HOG + Pixel)" if "v5" in kver else ("KNN v4 (HOG + Pixel)" if "v4" in kver else ("KNN v3 (HOG + Pixel)" if "v3" in kver else "KNN (HOG)")),
            "patch_size": int(m.get("patch_size", getattr(recs["knn"], "patch_size", 32))),
            "val_acc": m.get("best_val_acc"),
            "k": m.get("best_k"),
        }
    return details


def _ensure_sample_image(sample_id: str) -> Path:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SAMPLES_DIR / f"{sample_id}.jpg"
    if out_path.exists() and out_path.stat().st_size > 4000:
        return out_path

    from evaluation.synthetic_boards import (
        SAMPLE_PUZZLES,
        _compose_phone_screenshot,
        generate_nxn_puzzle,
        render_clean_board,
        wrap_board_with_margin,
    )

    if sample_id == "web_thin_9x9":
        board_bgr = render_clean_board(
            SAMPLE_PUZZLES[0],
            board_px=540,
            dark_mode=False,
            font_idx=0,
            highlight_cell=(4, 4),
            colored_cells=True,
        )
        img = wrap_board_with_margin(board_bgr, pad=36)
    elif sample_id == "rainbow_9x9":
        board_bgr = render_clean_board(
            SAMPLE_PUZZLES[1],
            board_px=540,
            dark_mode=False,
            font_idx=2,
            colored_digits=True,
        )
        img = wrap_board_with_margin(board_bgr, pad=36)
    elif sample_id == "dark_mode_9x9":
        board_bgr = render_clean_board(
            SAMPLE_PUZZLES[2],
            board_px=540,
            dark_mode=True,
            font_idx=1,
            highlight_cell=(2, 6),
        )
        img = _compose_phone_screenshot(board_bgr, dark_mode=True)
    elif sample_id == "dense_16x16":
        puz16, _ = generate_nxn_puzzle(16, empty_ratio=0.32, seed=321)
        board_bgr = render_clean_board(puz16, board_px=896, dark_mode=False, font_idx=0)
        img = wrap_board_with_margin(board_bgr, pad=34)
    else:
        raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'.")

    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    pipe = get_pipeline()
    if not pipe.recognizers.available_models():
        pipe.recognizers.reload()
    return HealthResponse(
        status="ok",
        available_models=pipe.recognizers.available_models(),
        device=pipe.recognizers.device_info(),
        active_sessions=sessions.count(),
        model_details=_collect_model_details(pipe),
    )


@app.post("/api/solve-image", response_model=SolveImageResponse)
async def solve_image_endpoint(
    file: UploadFile = File(...),
    model: Optional[str] = Form(default=None),
    include_debug: Optional[bool] = Form(default=None),
    grid_size: Optional[int] = Form(default=None),
    model_q: Optional[str] = Query(default=None, alias="model"),
    debug_q: Optional[bool] = Query(default=None, alias="include_debug"),
    grid_size_q: Optional[int] = Query(default=None, alias="grid_size"),
) -> SolveImageResponse:
    pipe = get_pipeline()
    selected_model = (model or model_q or "cnn").lower().strip()
    want_debug = include_debug if include_debug is not None else (debug_q if debug_q is not None else True)
    req_grid_size = grid_size if grid_size is not None else grid_size_q
    if req_grid_size is not None and not (2 <= req_grid_size <= 100):
        raise HTTPException(status_code=400, detail="grid_size must be between 2 and 100 (or omitted for Auto).")

    if selected_model not in pipe.recognizers.available_models():
        pipe.recognizers.reload()
    if selected_model not in pipe.recognizers.available_models():
        raise HTTPException(
            status_code=400,
            detail=f"Model '{selected_model}' unavailable. Loaded: {pipe.recognizers.available_models()}",
        )

    raw_bytes = await file.read()
    bgr_img = _decode_upload_image(raw_bytes)

    result = pipe.solve_image(
        bgr_img,
        model_name=selected_model,
        include_debug=want_debug,
        grid_size=req_grid_size,
    )

    quad_arr = np.array(result.quad_points, dtype=np.float32) if result.quad_points is not None else None
    session_id = sessions.put(
        original_bgr=bgr_img,
        warped_bgr=result.warped_bgr,
        m_inv=result.m_inv,
        quad_points=quad_arr,
        dark_mode=result.dark_mode_detected,
        board_px=result.board_px,
        killer_cages=result.killer_cages,
    )

    data = result.to_api_dict(include_debug=want_debug)
    data["session_id"] = session_id
    orig_preview = (
        cv2.resize(bgr_img, (int(round(bgr_img.shape[1] * 1600 / max(bgr_img.shape[:2]))), int(round(bgr_img.shape[0] * 1600 / max(bgr_img.shape[:2])))), interpolation=cv2.INTER_AREA)
        if max(bgr_img.shape[:2]) > 1600
        else bgr_img
    )
    data["original_image_base64"] = encode_image_base64(orig_preview, ".jpg", quality=85)
    return SolveImageResponse(**data)


@app.post("/api/solve-frame", response_model=SolveFrameResponse)
async def solve_frame_endpoint(
    file: UploadFile = File(...),
    model: Optional[str] = Form(default=None),
    grid_size: Optional[int] = Form(default=None),
    track_only: Optional[bool] = Form(default=False),
) -> SolveFrameResponse:
    """Lightweight realtime AR camera frame endpoint (JSON-only, zero base64 overhead, ~15-55 ms/frame)."""
    pipe = get_pipeline()
    selected_model = (model or "cnn").lower().strip()
    if selected_model not in pipe.recognizers.available_models():
        pipe.recognizers.reload()
    raw_bytes = await file.read()
    bgr_img = _decode_upload_image(raw_bytes)
    res = pipe.solve_frame_realtime(
        bgr_img,
        model_name=selected_model,
        grid_size=grid_size,
        track_only=bool(track_only),
    )
    return SolveFrameResponse(**res)


@app.post("/api/re-solve", response_model=ReSolveResponse)
def re_solve_endpoint(req: ReSolveRequest) -> ReSolveResponse:
    pipe = get_pipeline()
    rec = sessions.get(req.session_id) if req.session_id else None

    out = pipe.re_solve_corrected_board(
        corrected_board=req.board,
        original_bgr=rec.original_bgr if rec else None,
        warped_bgr=rec.warped_bgr if rec else None,
        m_inv=rec.m_inv if rec else None,
        quad_points=rec.quad_points if rec else None,
        dark_mode=rec.dark_mode if rec else False,
        board_px=rec.board_px if rec else 540,
        killer_cages=rec.killer_cages if rec else None,
    )
    return ReSolveResponse(**out)


@app.post("/api/lab-compare", response_model=LabCompareResponse)
async def lab_compare_endpoint(
    session_id: Optional[str] = Form(default=None),
    session_id_q: Optional[str] = Query(default=None, alias="session_id"),
    file: Optional[UploadFile] = File(default=None),
) -> LabCompareResponse:
    sid = session_id or session_id_q
    bgr_img: Optional[np.ndarray] = None

    if sid:
        rec = sessions.get(sid)
        if rec is not None:
            bgr_img = rec.original_bgr

    if bgr_img is None and file is not None:
        raw_bytes = await file.read()
        bgr_img = _decode_upload_image(raw_bytes)

    if bgr_img is None:
        raise HTTPException(status_code=400, detail="Provide a valid session_id or upload an image file.")

    t0 = time.perf_counter()
    panels_bgr = generate_syllabus_lab_panels(bgr_img)
    panels_b64 = {k: encode_image_base64(img, ".jpg", quality=86) for k, img in panels_bgr.items()}
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return LabCompareResponse(session_id=sid, panels=panels_b64, elapsed_ms=elapsed_ms)


@app.get("/api/benchmark")
def benchmark_endpoint():
    bench_path = REPORTS_DIR / "benchmark_results.json"
    if not bench_path.exists():
        return JSONResponse(status_code=404, content={"detail": "Benchmark not generated yet."})
    return json.loads(bench_path.read_text(encoding="utf-8"))


@app.get("/api/benchmark-v3")
def benchmark_v3_endpoint():
    v3_path = REPORTS_DIR / "v2_vs_v3_results.json"
    if not v3_path.exists():
        return JSONResponse(status_code=404, content={"detail": "v3 benchmark not generated yet."})
    payload = json.loads(v3_path.read_text(encoding="utf-8"))
    manifest_path = REPORTS_DIR / "dataset_v3_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    v4_path = REPORTS_DIR / "v4_vs_v3_results.json"
    v4_results = json.loads(v4_path.read_text(encoding="utf-8")) if v4_path.exists() else None
    v5_path = REPORTS_DIR / "v5_vs_v4_results.json"
    v5_results = json.loads(v5_path.read_text(encoding="utf-8")) if v5_path.exists() else None
    v6_path = REPORTS_DIR / "v6_vs_v5_results.json"
    v6_results = json.loads(v6_path.read_text(encoding="utf-8")) if v6_path.exists() else None
    v7_path = REPORTS_DIR / "v7_vs_v6_results.json"
    v7_results = json.loads(v7_path.read_text(encoding="utf-8")) if v7_path.exists() else None
    v8_path = REPORTS_DIR / "v8_vs_v7_results.json"
    v8_results = json.loads(v8_path.read_text(encoding="utf-8")) if v8_path.exists() else None
    assets = {}
    for key, fname in (
        ("v8_vs_v7_chart", "v8_vs_v7_benchmark.png"),
        ("v7_vs_v6_chart", "v7_vs_v6_benchmark.png"),
        ("v6_vs_v5_chart", "v6_vs_v5_benchmark.png"),
        ("v5_vs_v4_chart", "v5_vs_v4_benchmark.png"),
        ("v4_vs_v3_chart", "v4_vs_v3_benchmark.png"),
        ("v2_vs_v3_chart", "v2_vs_v3_benchmark.png"),
        ("dataset_v3_proof", "dataset_v3_proof.png"),
        ("confusion_matrix_cnn", "confusion_matrix_cnn.png"),
    ):
        if (REPORTS_DIR / fname).exists():
            assets[key] = f"/reports-assets/{fname}"
    return {
        "results": payload,
        "v4_results": v4_results,
        "v5_results": v5_results,
        "v6_results": v6_results,
        "v7_results": v7_results,
        "v8_results": v8_results,
        "dataset_manifest": manifest,
        "assets": assets,
    }


@app.get("/api/samples")
def list_samples_endpoint():
    return {
        "samples": [
            {**meta, "image_url": f"/api/samples/{meta['id']}"}
            for meta in DEMO_SAMPLES_META
        ]
    }


@app.get("/api/samples/{sample_id}")
def get_sample_image_endpoint(sample_id: str):
    valid_ids = {m["id"] for m in DEMO_SAMPLES_META}
    if sample_id not in valid_ids:
        raise HTTPException(status_code=404, detail="Sample not found.")
    path = _ensure_sample_image(sample_id)
    return FileResponse(str(path), media_type="image/jpeg")


if REPORTS_DIR.exists():
    app.mount("/reports-assets", StaticFiles(directory=str(REPORTS_DIR)), name="reports_assets")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_web_app():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({"message": "Sudoku Solver API running. Static UI not found."})
    return FileResponse(str(index_file))
