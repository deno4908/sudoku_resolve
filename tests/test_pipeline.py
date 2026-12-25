"""Integration tests for Universal NxN (3x3 .. 25x25 + 100x100) & Colored-Digit Vision Pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.lab_visualizer import generate_syllabus_lab_panels
from core.pipeline import SudokuPipeline
from evaluation.synthetic_boards import (
    generate_benchmark_suite,
    generate_multi_size_cases,
    generate_nxn_puzzle,
    render_clean_board,
    wrap_board_with_margin,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def pipeline() -> SudokuPipeline:
    return SudokuPipeline(models_dir=ROOT_DIR / "saved_models")


@pytest.fixture(scope="module")
def sample_cases():
    picked = {}
    for c in generate_benchmark_suite(seed=77):
        if c.scenario not in picked:
            picked[c.scenario] = c
    return picked


@pytest.fixture(scope="module")
def multi_size_cases():
    return {c.grid_size: c for c in generate_multi_size_cases(seed=321)}


@pytest.mark.parametrize(
    "scenario",
    ["light_screenshot", "dark_screenshot", "colored_rainbow", "perspective_tilt", "shadow_lowlight", "blur_noise"],
)
def test_pipeline_cnn_9x9_and_colored(pipeline: SudokuPipeline, sample_cases, scenario: str) -> None:
    case = sample_cases[scenario]
    out = pipeline.solve_image(case.image_bgr, model_name="cnn", include_debug=True)
    assert out.grid_size == 9
    assert out.status == "solved", f"Failed on {scenario}: status={out.status}, conflicts={out.conflicts}"
    assert out.solved_board == case.solution
    assert out.overlay_bgr is not None and out.overlay_bgr.shape == case.image_bgr.shape
    assert "step2_histogram" in out.debug_images_bgr
    assert "step4_contour_hull" in out.debug_images_bgr


@pytest.mark.parametrize("n", [3, 4, 6, 12, 16, 25])
def test_pipeline_auto_detect_multi_size(pipeline: SudokuPipeline, multi_size_cases, n: int) -> None:
    case = multi_size_cases[n]
    out = pipeline.solve_image(case.image_bgr, model_name="cnn", include_debug=False)
    assert out.grid_size == n, f"Expected auto grid_size={n}, got {out.grid_size}"
    assert out.status == "solved", f"Failed solving {n}x{n}: status={out.status}, conflicts={out.conflicts}"
    assert out.detected_board == case.puzzle
    assert out.overlay_bgr is not None and out.overlay_bgr.shape == case.image_bgr.shape


def test_pipeline_100x100_giant_sudoku(pipeline: SudokuPipeline) -> None:
    """End-to-end vision + multi-digit OCR (1..100) + Iterative Solver + Inverse Overlay on a 100x100 board."""
    puzzle, _ = generate_nxn_puzzle(100, empty_ratio=0.05, seed=999)
    board_bgr = render_clean_board(puzzle, board_px=3600, dark_mode=False, font_idx=0)
    img = wrap_board_with_margin(board_bgr, pad=40)

    out = pipeline.solve_image(img, model_name="cnn", include_debug=False, grid_size=100)
    assert out.grid_size == 100
    assert out.detected_board is not None
    exact_cells = sum(1 for r in range(100) for c in range(100) if out.detected_board[r][c] == puzzle[r][c])
    cell_acc = exact_cells / 10000.0
    assert cell_acc >= 0.99, f"100x100 cell accuracy too low: {cell_acc*100:.2f}%"
    # Verify full 100x100 Iterative Solve + Inverse Perspective Overlay
    if out.status != "solved":
        re = pipeline.re_solve_corrected_board(
            puzzle,
            original_bgr=img,
            warped_bgr=out.warped_bgr,
            m_inv=out.m_inv,
            quad_points=np.array(out.quad_points, dtype=np.float32),
            dark_mode=out.dark_mode_detected,
            board_px=out.board_px,
        )
        assert re["status"] == "solved"
        assert re["overlay_image_base64"] is not None
    else:
        assert out.overlay_bgr is not None and out.overlay_bgr.shape == img.shape


def test_pipeline_knn_end_to_end(pipeline: SudokuPipeline, sample_cases) -> None:
    case = sample_cases["colored_rainbow"]
    out = pipeline.solve_image(case.image_bgr, model_name="knn", include_debug=False)
    assert out.status == "solved"
    assert out.solved_board == case.solution


def test_pipeline_non_sudoku_image(pipeline: SudokuPipeline) -> None:
    blank = np.full((480, 640, 3), 180, dtype=np.uint8)
    out = pipeline.solve_image(blank, model_name="cnn", include_debug=False)
    assert out.status == "board_not_found"


def test_syllabus_lab_visualizer(sample_cases) -> None:
    panels = generate_syllabus_lab_panels(sample_cases["shadow_lowlight"].image_bgr)
    assert {"spatial_filters", "contrast_enhancement", "histogram_comparison", "thresholding", "edge_detectors"}.issubset(
        panels.keys()
    )
