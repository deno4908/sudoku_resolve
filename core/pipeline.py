"""
Universal End-to-End Sudoku Solver Pipeline (3x3 .. 100x100, Colored Digits, Any Font):
Coordinates NxN Auto-Detection -> Dynamic Perspective Warp -> Color-Aware Multi-Digit Extraction ->
Batched ResNet-SE CNN / HOG-KNN OCR -> Iterative Backtracking Solver -> Inverse Perspective Overlay.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from core.board_detector import BoardDetectionResult, detect_and_warp_board, infer_box_dimensions
from core.cell_extractor import extract_nxn_cells
from core.digit_recognizer import RecognizerManager
from core.killer_detector import detect_killer_cages_and_sums
from core.overlay import (
    draw_contour_debug,
    draw_ocr_grid_debug,
    encode_image_base64,
    render_inverse_overlay,
    render_warped_solved,
)
from core.preprocessing import render_histogram_comparison
from core.solver import solve_killer_sudoku, solve_killer_with_map_repair, solve_sudoku, solve_sudoku_map_repair


@dataclass
class PipelineOutput:
    status: str  # "solved" | "invalid_board" | "unsolvable" | "board_not_found"
    model_used: str
    grid_size: int = 9
    box_rows: int = 3
    box_cols: int = 3
    board_px: int = 540
    detected_board: Optional[list[list[int]]] = None
    solved_board: Optional[list[list[int]]] = None
    confidences: Optional[list[list[float]]] = None
    conflicts: list[list[int]] = field(default_factory=list)
    quad_points: Optional[list[list[float]]] = None
    quad_normalized: Optional[list[list[float]]] = None
    dark_mode_detected: bool = False
    is_killer: bool = False
    killer_cages: Optional[list[dict]] = None
    board_meta: dict = field(default_factory=dict)
    timing_ms: dict[str, float] = field(default_factory=dict)
    nodes_explored: int = 0
    overlay_bgr: Optional[np.ndarray] = None
    warped_solved_bgr: Optional[np.ndarray] = None
    warped_bgr: Optional[np.ndarray] = None
    m_inv: Optional[np.ndarray] = None
    debug_images_bgr: dict[str, np.ndarray] = field(default_factory=dict)

    def to_api_dict(self, include_debug: bool = False) -> dict:
        payload = {
            "status": self.status,
            "model_used": self.model_used,
            "grid_size": self.grid_size,
            "box_rows": self.box_rows,
            "box_cols": self.box_cols,
            "detected_board": self.detected_board,
            "solved_board": self.solved_board,
            "confidences": self.confidences,
            "conflicts": self.conflicts,
            "quad_points": self.quad_points,
            "quad_normalized": self.quad_normalized,
            "dark_mode_detected": self.dark_mode_detected,
            "is_killer": self.is_killer,
            "killer_cages_count": len(self.killer_cages) if self.killer_cages else 0,
            "board_meta": self.board_meta,
            "timing_ms": self.timing_ms,
            "nodes_explored": self.nodes_explored,
            "overlay_image_base64": (
                encode_image_base64(self.overlay_bgr, ".jpg", quality=90)
                if self.overlay_bgr is not None
                else None
            ),
            "warped_solved_base64": (
                encode_image_base64(
                    cv2.resize(self.warped_solved_bgr, (1200, 1200), interpolation=cv2.INTER_AREA)
                    if self.warped_solved_bgr.shape[0] > 1200
                    else self.warped_solved_bgr,
                    ".jpg",
                    quality=90,
                )
                if self.warped_solved_bgr is not None
                else None
            ),
            "debug_steps": None,
        }
        if include_debug and self.debug_images_bgr:
            payload["debug_steps"] = {
                k: encode_image_base64(
                    cv2.resize(img, (1200, 1200), interpolation=cv2.INTER_AREA)
                    if max(img.shape[:2]) > 1200 and img.shape[0] == img.shape[1]
                    else img,
                    ".jpg",
                    quality=85,
                )
                for k, img in self.debug_images_bgr.items()
            }
        return payload


class ARMultiFrameFuser:
    """v8 Camera AR Multi-Frame Bayesian Probability Accumulator + Board-Level MAP Decoder.

    Fuses calibrated per-cell probability distributions across 2..6 consecutive handheld AR frames
    via exponentially-weighted log-probability accumulation (auto-resetting on large quad motion or grid change),
    slashing shaky motion-blur / ugly-handwriting AR misreads dramatically!
    """

    def __init__(self, ema_alpha: float = 0.45, max_quad_jump: float = 0.16) -> None:
        self.ema_alpha = ema_alpha
        self.max_quad_jump = max_quad_jump
        self.grid_size: int = 9
        self.last_quad: Optional[list[list[float]]] = None
        self.prob_bank: dict[tuple[int, int], np.ndarray] = {}
        self.empty_hits: dict[tuple[int, int], int] = {}
        self.frames_fused: int = 0

    def reset(self) -> None:
        self.last_quad = None
        self.prob_bank.clear()
        self.empty_hits.clear()
        self.frames_fused = 0

    @staticmethod
    def _quad_jump(q1: Optional[list[list[float]]], q2: Optional[list[list[float]]]) -> float:
        if not q1 or not q2 or len(q1) != 4 or len(q2) != 4:
            return 1.0
        return max(float(np.hypot(q1[i][0] - q2[i][0], q1[i][1] - q2[i][1])) for i in range(4))

    def fuse_and_solve(
        self,
        grid_size: int,
        box_rows: int,
        box_cols: int,
        quad_normalized: Optional[list[list[float]]],
        cell_probs: dict[tuple[int, int], np.ndarray],
        noise_class: int = 10,
    ) -> tuple[list[list[int]], object, int]:
        if grid_size != self.grid_size or (self.last_quad is not None and self._quad_jump(self.last_quad, quad_normalized) > self.max_quad_jump):
            self.reset()
        self.grid_size = grid_size
        self.last_quad = quad_normalized
        self.frames_fused += 1

        # Update Bayesian geometric-mean (log-domain EMA) probability accumulator per cell
        seen_now = set(cell_probs.keys())
        for rc, p_new in cell_probs.items():
            p_clip = np.clip(np.asarray(p_new, dtype=np.float32), 1e-5, 1.0)
            p_clip = p_clip / float(p_clip.sum())
            self.empty_hits[rc] = 0
            if rc not in self.prob_bank:
                self.prob_bank[rc] = p_clip
            else:
                # Geometric / log-linear Bayesian update (much sharper than linear average!)
                log_fused = (1.0 - self.ema_alpha) * np.log(self.prob_bank[rc]) + self.ema_alpha * np.log(p_clip)
                log_fused -= float(np.max(log_fused))
                fused = np.exp(log_fused).astype(np.float32)
                self.prob_bank[rc] = fused / float(fused.sum())

        # Gently decay phantom specks that disappear across >=2 consecutive frames
        for rc in list(self.prob_bank.keys()):
            if rc not in seen_now:
                self.empty_hits[rc] = self.empty_hits.get(rc, 0) + 1
                if self.empty_hits[rc] >= 2:
                    del self.prob_bank[rc]
                    self.empty_hits.pop(rc, None)

        detected = [[0] * grid_size for _ in range(grid_size)]
        for (r, c), pv in self.prob_bank.items():
            if 0 <= r < grid_size and 0 <= c < grid_size:
                best = int(np.argmax(pv))
                if best != noise_class and 1 <= best <= grid_size and float(pv[best]) >= 0.42:
                    detected[r][c] = best

        board_out, solve_res, _ = solve_sudoku_map_repair(
            detected,
            cell_probs=self.prob_bank,
            noise_class=noise_class,
            box_rows=box_rows,
            box_cols=box_cols,
            max_edits=2,
            max_cost=6.5,
            timeout_sec=0.035,
            solver_max_nodes=25_000,
        )
        return board_out, solve_res, self.frames_fused


class SudokuPipeline:
    """Universal NxN Sudoku vision + AI + solver facade."""

    def __init__(self, models_dir: str | Path = "saved_models", board_size: Optional[int] = None) -> None:
        self.default_board_size = board_size
        self.recognizers = RecognizerManager(models_dir=models_dir)

    def solve_image(
        self,
        bgr_img: np.ndarray,
        model_name: str = "cnn",
        include_debug: bool = False,
        grid_size: Optional[int] = None,
    ) -> PipelineOutput:
        t_start = time.perf_counter()
        timing: dict[str, float] = {}

        # Step 1 & 2: Board Detection + Auto N x N Inference + Dynamic Perspective Transform
        t0 = time.perf_counter()
        det: BoardDetectionResult = detect_and_warp_board(
            bgr_img,
            board_size=self.default_board_size,
            forced_grid_size=grid_size,
        )
        timing["detect_and_warp"] = round((time.perf_counter() - t0) * 1000.0, 2)

        debug_imgs: dict[str, np.ndarray] = {}
        if include_debug and det.gray_before is not None and det.gray_enhanced is not None:
            debug_imgs["step1_clahe"] = cv2.cvtColor(det.gray_enhanced, cv2.COLOR_GRAY2BGR)
            debug_imgs["step2_histogram"] = render_histogram_comparison(det.gray_before, det.gray_enhanced)
            if det.binary_debug is not None:
                debug_imgs["step3_binary"] = cv2.cvtColor(det.binary_debug, cv2.COLOR_GRAY2BGR)

        if not det.found or det.warped_bgr is None or det.m_inv is None or det.quad_points is None:
            timing["total"] = round((time.perf_counter() - t_start) * 1000.0, 2)
            return PipelineOutput(
                status="board_not_found",
                model_used=model_name,
                dark_mode_detected=det.dark_mode_detected,
                timing_ms=timing,
                debug_images_bgr=debug_imgs,
            )

        n = det.grid_size
        recognizer = self.recognizers.get(model_name)

        # Step 3: Slice N*N Cells with CIE-Lab Color-Distance & Multi-Digit Segmentation
        t0 = time.perf_counter()
        cells, dark_board = extract_nxn_cells(det.warped_bgr, grid_size=n, patch_size=recognizer.patch_size)
        timing["extract_cells"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # Step 4: Single Batched Multi-Digit Recognition (ResNet-SE CNN or HOG-KNN)
        t0 = time.perf_counter()
        detected_board = [[0] * n for _ in range(n)]
        confidences = [[1.0] * n for _ in range(n)]

        flat_patches: list[np.ndarray] = []
        cell_spans: list[tuple[int, int, int, int]] = []  # (row, col, start_idx, end_idx)
        for cell in cells:
            if not cell.is_empty and cell.digit_patches:
                s_idx = len(flat_patches)
                flat_patches.extend(cell.digit_patches)
                cell_spans.append((cell.row, cell.col, s_idx, len(flat_patches)))

        cell_probs: dict[tuple[int, int], np.ndarray] = {}
        if flat_patches:
            patches_arr = np.stack(flat_patches, axis=0)
            if hasattr(recognizer, "predict_proba_batch"):
                probs_mat = recognizer.predict_proba_batch(patches_arr, allow_zero=(n >= 10))
                preds = np.argmax(probs_mat, axis=1).tolist()
                confs = [round(float(probs_mat[i, p]), 4) for i, p in enumerate(preds)]
            else:
                probs_mat = None
                preds, confs = recognizer.predict_batch(patches_arr, allow_zero=(n >= 10))
            noise_cls = recognizer.noise_class
            for r, c, s_idx, e_idx in cell_spans:
                if probs_mat is not None and n <= 9 and (e_idx - s_idx) == 1:
                    cell_probs[(r, c)] = probs_mat[s_idx]
                valid_digits: list[int] = []
                valid_confs: list[float] = []
                for p, cf in zip(preds[s_idx:e_idx], confs[s_idx:e_idx]):
                    if p == noise_cls or cf < 0.35:
                        continue
                    if 0 <= p <= 9:
                        valid_digits.append(int(p))
                        valid_confs.append(float(cf))

                if not valid_digits:
                    continue

                # Assemble 1..3 digits into integer (Sudoku values are 1..N, no leading 0)
                if len(valid_digits) == 1:
                    val = valid_digits[0]
                else:
                    # Strip accidental leading zero only if another valid digit follows
                    while len(valid_digits) > 1 and valid_digits[0] == 0:
                        valid_digits.pop(0)
                        valid_confs.pop(0)
                    val = 0
                    for d in valid_digits:
                        val = val * 10 + d

                if 1 <= val <= n:
                    detected_board[r][c] = val
                    confidences[r][c] = round(min(valid_confs), 4)
                else:
                    # Out-of-range OCR number: keep lowest confidence hint as 0 to avoid crashing solver
                    detected_board[r][c] = 0
                    confidences[r][c] = 0.0

        timing["digit_ocr"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # Step 4.5: Auto-detect Killer Sudoku (9x9 dashed cages + tiny corner sums)
        is_killer = False
        killer_cages_final: Optional[list[dict]] = None
        if n == 9:
            t_k = time.perf_counter()
            kdet = detect_killer_cages_and_sums(
                recognizer,
                original_bgr=bgr_img,
                quad_points=det.quad_points,
                warped_bgr=det.warped_bgr,
                dark_mode=dark_board,
                fast_mode=False,
                detected_board=detected_board,
            )
            timing["killer_detect"] = round((time.perf_counter() - t_k) * 1000.0, 2)
            if kdet.is_killer and kdet.cages:
                is_killer = True
                killer_cages_final = kdet.cages

        # Step 5: Universal Iterative Backtracking Solver (+ Exact Killer Sudoku / MAP Repair)
        t0 = time.perf_counter()
        map_repairs: list[dict] = []
        if is_killer and killer_cages_final:
            detected_board, killer_cages_final, solve_res, map_repairs = solve_killer_with_map_repair(
                detected_board,
                cages=killer_cages_final,
                cell_probs=cell_probs,
                noise_class=recognizer.noise_class,
                timeout_sec=0.35,
            )
        elif n <= 9 and cell_probs:
            detected_board, solve_res, map_repairs = solve_sudoku_map_repair(
                detected_board,
                cell_probs=cell_probs,
                noise_class=recognizer.noise_class,
                box_rows=det.box_rows,
                box_cols=det.box_cols,
            )
            for rep in map_repairs:
                confidences[rep["row"]][rep["col"]] = round(float(rep["alt_conf"]), 4)
        else:
            solve_res = solve_sudoku(detected_board, box_rows=det.box_rows, box_cols=det.box_cols)
        timing["backtracking_solve"] = round((time.perf_counter() - t0) * 1000.0, 2)

        # Step 6: Inverse Perspective Overlay
        t0 = time.perf_counter()
        if solve_res.solved and solve_res.board is not None:
            warped_solved_bgr = render_warped_solved(
                det.warped_bgr, detected_board, solve_res.board, dark_mode=dark_board
            )
            overlay_bgr = render_inverse_overlay(
                bgr_img,
                detected_board,
                solve_res.board,
                det.m_inv,
                board_size=det.board_px,
                dark_mode=dark_board,
                quad_points=det.quad_points,
            )
        else:
            overlay_bgr = bgr_img.copy()
            pts = np.round(det.quad_points).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay_bgr, [pts], True, (0, 180, 255), 3, cv2.LINE_AA)
            warped_solved_bgr = det.warped_bgr.copy()

        timing["inverse_overlay"] = round((time.perf_counter() - t0) * 1000.0, 2)
        timing["total"] = round((time.perf_counter() - t_start) * 1000.0, 2)

        if include_debug:
            debug_imgs["step4_contour_hull"] = draw_contour_debug(
                bgr_img,
                det.raw_contour,
                det.convex_hull,
                det.quad_points,
                area=det.contour_area,
                perimeter=det.contour_perimeter,
                hough_lines=det.hough_lines_count,
                branch_used=det.branch_used,
                grid_size=n,
            )
            debug_imgs["step5_warped"] = det.warped_bgr.copy()
            debug_imgs["step6_ocr_grid"] = draw_ocr_grid_debug(
                det.warped_bgr, detected_board, confidences, conflicts=solve_res.conflicts
            )

        quad_px = [[round(float(x), 1), round(float(y), 1)] for x, y in det.quad_points]
        board_meta = {
            "grid_size": n,
            "box_rows": det.box_rows,
            "box_cols": det.box_cols,
            "total_cells": n * n,
            "branch_used": det.branch_used,
            "grid_score": det.grid_score,
            "hough_lines": det.hough_lines_count,
            "contour_area": det.contour_area,
            "contour_perimeter": det.contour_perimeter,
            "gamma_applied": det.gamma_applied,
            "clues_detected": sum(1 for r in range(n) for c in range(n) if detected_board[r][c] > 0),
            "is_killer": is_killer,
            "killer_cages_count": len(killer_cages_final) if killer_cages_final else 0,
            "map_repairs": map_repairs,
        }

        return PipelineOutput(
            status=solve_res.status,
            model_used=model_name,
            grid_size=n,
            box_rows=det.box_rows,
            box_cols=det.box_cols,
            board_px=det.board_px,
            detected_board=detected_board,
            solved_board=solve_res.board,
            confidences=confidences,
            conflicts=solve_res.conflicts,
            quad_points=quad_px,
            quad_normalized=det.quad_normalized,
            dark_mode_detected=dark_board,
            is_killer=is_killer,
            killer_cages=killer_cages_final,
            board_meta=board_meta,
            timing_ms=timing,
            nodes_explored=solve_res.nodes_explored,
            overlay_bgr=overlay_bgr,
            warped_solved_bgr=warped_solved_bgr,
            warped_bgr=det.warped_bgr,
            m_inv=det.m_inv,
            debug_images_bgr=debug_imgs,
        )

    def solve_frame_realtime(
        self,
        bgr_img: np.ndarray,
        model_name: str = "cnn",
        grid_size: Optional[int] = None,
        track_only: bool = False,
    ) -> dict:
        """Ultra-fast JSON-only realtime camera AR solver (no base64 encoding, low-latency bounds)."""
        t_start = time.perf_counter()
        h, w = bgr_img.shape[:2]
        if max(h, w) > 960:
            scale = 960.0 / float(max(h, w))
            work_bgr = cv2.resize(
                bgr_img,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work_bgr = bgr_img

        det: BoardDetectionResult = detect_and_warp_board(
            work_bgr,
            board_size=self.default_board_size,
            forced_grid_size=grid_size,
        )
        if not det.found or det.warped_bgr is None or det.quad_normalized is None:
            return {
                "found": False,
                "status": "board_not_found",
                "grid_size": 9,
                "box_rows": 3,
                "box_cols": 3,
                "quad_normalized": None,
                "detected_board": None,
                "solved_board": None,
                "dark_mode_detected": det.dark_mode_detected,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        n = det.grid_size
        if track_only:
            return {
                "found": True,
                "status": "tracked",
                "grid_size": n,
                "box_rows": det.box_rows,
                "box_cols": det.box_cols,
                "quad_normalized": det.quad_normalized,
                "detected_board": None,
                "solved_board": None,
                "dark_mode_detected": det.dark_mode_detected,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        recognizer = self.recognizers.get(model_name)
        cells, dark_board = extract_nxn_cells(det.warped_bgr, grid_size=n, patch_size=recognizer.patch_size)
        detected_board = [[0] * n for _ in range(n)]

        flat_patches: list[np.ndarray] = []
        cell_spans: list[tuple[int, int, int, int]] = []
        for cell in cells:
            if not cell.is_empty and cell.digit_patches:
                s_idx = len(flat_patches)
                flat_patches.extend(cell.digit_patches)
                cell_spans.append((cell.row, cell.col, s_idx, len(flat_patches)))

        clues = 0
        cell_probs: dict[tuple[int, int], np.ndarray] = {}
        cell_topk: dict[str, list[list[float]]] = {}
        if flat_patches:
            patches_arr = np.stack(flat_patches, axis=0)
            if hasattr(recognizer, "predict_proba_batch"):
                # Selective TTA on truly uncertain AR cells (<0.66) — only touches 1..3 cells (~15ms), huge AR boost!
                probs_mat = recognizer.predict_proba_batch(
                    patches_arr,
                    use_tta=True,
                    tta_threshold=0.66,
                    allow_zero=(n >= 10),
                )
                preds = np.argmax(probs_mat, axis=1).tolist()
                confs = [round(float(probs_mat[i, p]), 4) for i, p in enumerate(preds)]
            else:
                probs_mat = None
                preds, confs = recognizer.predict_batch(patches_arr, use_tta=False, allow_zero=(n >= 10))
            noise_cls = recognizer.noise_class
            for r, c, s_idx, e_idx in cell_spans:
                if probs_mat is not None and n <= 9 and (e_idx - s_idx) == 1:
                    pv = probs_mat[s_idx]
                    cell_probs[(r, c)] = pv
                    top_idx = np.argsort(pv)[::-1][:3]
                    cell_topk[f"{r},{c}"] = [[int(k), round(float(pv[k]), 4)] for k in top_idx if float(pv[k]) >= 0.01]
                valid_digits: list[int] = []
                for p, cf in zip(preds[s_idx:e_idx], confs[s_idx:e_idx]):
                    if p == noise_cls or cf < 0.40:
                        continue
                    if 0 <= p <= 9:
                        valid_digits.append(int(p))
                if not valid_digits:
                    continue
                if len(valid_digits) == 1:
                    val = valid_digits[0]
                else:
                    while len(valid_digits) > 1 and valid_digits[0] == 0:
                        valid_digits.pop(0)
                    val = 0
                    for d in valid_digits:
                        val = val * 10 + d
                if 1 <= val <= n:
                    detected_board[r][c] = val
                    clues += 1

        # Auto-detect Killer Sudoku BEFORE min_clues check (blank 0-clue Killer boards are valid!)
        if n == 9:
            kdet = detect_killer_cages_and_sums(
                recognizer,
                original_bgr=work_bgr,
                quad_points=det.quad_points,
                warped_bgr=det.warped_bgr,
                dark_mode=dark_board,
                fast_mode=True,
                detected_board=detected_board,
            )
            if kdet.is_killer and kdet.cages:
                detected_board, _, k_res, _ = solve_killer_with_map_repair(
                    detected_board,
                    cages=kdet.cages,
                    cell_probs=cell_probs,
                    noise_class=recognizer.noise_class,
                    timeout_sec=0.14,
                )
                # NEVER fall back to Classic Sudoku on a detected Killer Sudoku board (avoids wrong blue digits!)
                return {
                    "found": True,
                    "status": k_res.status if k_res.solved else "killer_scanning",
                    "grid_size": 9,
                    "box_rows": 3,
                    "box_cols": 3,
                    "quad_normalized": det.quad_normalized,
                    "detected_board": detected_board,
                    "solved_board": k_res.board if k_res.solved else None,
                    "cell_topk": None,
                    "is_killer": True,
                    "killer_cages_count": len(kdet.cages),
                    "dark_mode_detected": dark_board,
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                }

        min_clues = max(2, n // 2 + 1)
        if clues < min_clues:
            return {
                "found": True,
                "status": "scanning",
                "grid_size": n,
                "box_rows": det.box_rows,
                "box_cols": det.box_cols,
                "quad_normalized": det.quad_normalized,
                "detected_board": detected_board,
                "solved_board": None,
                "cell_topk": cell_topk or None,
                "is_killer": False,
                "killer_cages_count": 0,
                "dark_mode_detected": dark_board,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        if n <= 9 and cell_probs:
            detected_board, solve_res, _ = solve_sudoku_map_repair(
                detected_board,
                cell_probs=cell_probs,
                noise_class=recognizer.noise_class,
                box_rows=det.box_rows,
                box_cols=det.box_cols,
                max_edits=2,
                max_cost=5.8,
                timeout_sec=0.028,
                solver_max_nodes=25_000,
            )
        else:
            solve_res = solve_sudoku(
                detected_board,
                box_rows=det.box_rows,
                box_cols=det.box_cols,
                max_nodes=50_000,
                timeout_sec=0.35,
            )
        return {
            "found": True,
            "status": solve_res.status,
            "grid_size": n,
            "box_rows": det.box_rows,
            "box_cols": det.box_cols,
            "quad_normalized": det.quad_normalized,
            "detected_board": detected_board,
            "solved_board": solve_res.board if solve_res.solved else None,
            "cell_topk": cell_topk or None,
            "is_killer": False,
            "killer_cages_count": 0,
            "dark_mode_detected": dark_board,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    def re_solve_corrected_board(
        self,
        corrected_board: list[list[int]],
        original_bgr: Optional[np.ndarray] = None,
        warped_bgr: Optional[np.ndarray] = None,
        m_inv: Optional[np.ndarray] = None,
        quad_points: Optional[np.ndarray] = None,
        dark_mode: bool = False,
        board_px: int = 540,
        killer_cages: Optional[list[dict]] = None,
    ) -> dict:
        """Re-solve any user-edited N x N board (preserving Killer cages if detected) and re-render overlay."""
        t0 = time.perf_counter()
        n = len(corrected_board)
        box_r, box_c = infer_box_dimensions(n)
        if n == 9 and killer_cages:
            solve_res = solve_killer_sudoku(corrected_board, killer_cages)
        else:
            solve_res = solve_sudoku(corrected_board, box_rows=box_r, box_cols=box_c)
        overlay_b64 = None
        warped_b64 = None

        if solve_res.solved and solve_res.board is not None:
            if warped_bgr is not None:
                ws = render_warped_solved(warped_bgr, corrected_board, solve_res.board, dark_mode=dark_mode)
                if ws.shape[0] > 1200:
                    ws = cv2.resize(ws, (1200, 1200), interpolation=cv2.INTER_AREA)
                warped_b64 = encode_image_base64(ws, ".jpg", quality=90)
            if original_bgr is not None and m_inv is not None:
                ov = render_inverse_overlay(
                    original_bgr,
                    corrected_board,
                    solve_res.board,
                    m_inv,
                    board_size=board_px,
                    dark_mode=dark_mode,
                    quad_points=quad_points,
                )
                overlay_b64 = encode_image_base64(ov, ".jpg", quality=90)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": solve_res.status,
            "grid_size": n,
            "box_rows": box_r,
            "box_cols": box_c,
            "detected_board": corrected_board,
            "solved_board": solve_res.board,
            "conflicts": solve_res.conflicts,
            "nodes_explored": solve_res.nodes_explored,
            "solve_time_ms": solve_res.solve_time_ms,
            "total_time_ms": total_ms,
            "overlay_image_base64": overlay_b64,
            "warped_solved_base64": warped_b64,
        }
