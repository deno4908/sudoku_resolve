"""API tests for Universal N x N FastAPI backend endpoints."""

from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from evaluation.synthetic_boards import SAMPLE_PUZZLES, generate_benchmark_suite, generate_multi_size_cases

client = TestClient(app)


def _encode_jpg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr)
    assert ok
    return buf.tobytes()


def test_health_and_web_root() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "cnn" in body["available_models"]
    assert "knn" in body["available_models"]

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Sudoku Solver" in r_home.text


def test_solve_9x9_and_resolve_and_lab() -> None:
    case = generate_benchmark_suite(seed=99)[0]
    jpg_bytes = _encode_jpg(case.image_bgr)

    r = client.post(
        "/api/solve-image",
        files={"file": ("sudoku.jpg", jpg_bytes, "image/jpeg")},
        data={"model": "cnn", "include_debug": "true"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "solved"
    assert data["grid_size"] == 9
    assert data["solved_board"] == case.solution
    sid = data["session_id"]

    r2 = client.post("/api/re-solve", json={"session_id": sid, "board": SAMPLE_PUZZLES[0]})
    assert r2.status_code == 200
    assert r2.json()["status"] == "solved"
    assert r2.json()["overlay_image_base64"] is not None

    r3 = client.post("/api/lab-compare", data={"session_id": sid})
    assert r3.status_code == 200
    assert "edge_detectors" in r3.json()["panels"]


def test_solve_6x6_and_16x16_auto_detect_via_api() -> None:
    cases = {c.grid_size: c for c in generate_multi_size_cases(seed=321)}
    for n in (6, 16):
        case = cases[n]
        r = client.post(
            "/api/solve-image",
            files={"file": (f"sudoku_{n}.jpg", _encode_jpg(case.image_bgr), "image/jpeg")},
            data={"model": "cnn", "include_debug": "false"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["grid_size"] == n
        assert body["status"] == "solved"
        assert body["detected_board"] == case.puzzle


def test_solve_non_sudoku_returns_board_not_found() -> None:
    blank = np.full((400, 400, 3), 240, dtype=np.uint8)
    r = client.post(
        "/api/solve-image",
        files={"file": ("blank.jpg", _encode_jpg(blank), "image/jpeg")},
        data={"model": "cnn", "include_debug": "false"},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "board_not_found"


def test_v3_studio_endpoints_samples_and_benchmark() -> None:
    rh = client.get("/health")
    assert rh.status_code == 200
    md = rh.json().get("model_details", {})
    assert "cnn" in md and md["cnn"]["patch_size"] in (32, 48)

    rs = client.get("/api/samples")
    assert rs.status_code == 200
    samples = rs.json()["samples"]
    assert len(samples) >= 4

    r_img = client.get(f"/api/samples/{samples[0]['id']}")
    assert r_img.status_code == 200
    assert len(r_img.content) > 4000

    rb = client.get("/api/benchmark-v3")
    assert rb.status_code == 200
    assert "results" in rb.json() and "assets" in rb.json()


def test_realtime_ar_solve_frame_endpoint() -> None:
    case = generate_benchmark_suite(seed=77)[0]
    jpg_bytes = _encode_jpg(case.image_bgr)

    # Full realtime solve
    r = client.post(
        "/api/solve-frame",
        files={"file": ("frame.jpg", jpg_bytes, "image/jpeg")},
        data={"model": "cnn"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True
    assert body["status"] == "solved"
    assert body["grid_size"] == 9
    assert body["quad_normalized"] is not None and len(body["quad_normalized"]) == 4
    assert body["solved_board"] == case.solution

    # Fast track_only corner tracking
    r_track = client.post(
        "/api/solve-frame",
        files={"file": ("frame.jpg", jpg_bytes, "image/jpeg")},
        data={"model": "cnn", "track_only": "true"},
    )
    assert r_track.status_code == 200
    tbody = r_track.json()
    assert tbody["found"] is True
    assert tbody["status"] == "tracked"
    assert tbody["quad_normalized"] is not None and len(tbody["quad_normalized"]) == 4

    # Blank frame -> found=False
    blank = np.full((320, 320, 3), 235, dtype=np.uint8)
    r_blank = client.post(
        "/api/solve-frame",
        files={"file": ("blank.jpg", _encode_jpg(blank), "image/jpeg")},
        data={"model": "cnn"},
    )
    assert r_blank.status_code == 200
    assert r_blank.json()["found"] is False
