"""Pydantic v2 request/response schemas for Universal N x N Sudoku Solver FastAPI server."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    available_models: list[str]
    device: str
    active_sessions: int
    model_details: dict = Field(default_factory=dict)


class SolveImageResponse(BaseModel):
    session_id: Optional[str] = None
    status: str
    model_used: str
    grid_size: int = 9
    box_rows: int = 3
    box_cols: int = 3
    detected_board: Optional[list[list[int]]] = None
    solved_board: Optional[list[list[int]]] = None
    confidences: Optional[list[list[float]]] = None
    conflicts: list[list[int]] = Field(default_factory=list)
    quad_points: Optional[list[list[float]]] = None
    quad_normalized: Optional[list[list[float]]] = None
    dark_mode_detected: bool = False
    is_killer: bool = False
    killer_cages_count: int = 0
    board_meta: dict = Field(default_factory=dict)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    nodes_explored: int = 0
    original_image_base64: Optional[str] = None
    overlay_image_base64: Optional[str] = None
    warped_solved_base64: Optional[str] = None
    debug_steps: Optional[dict[str, str]] = None


class ReSolveRequest(BaseModel):
    session_id: Optional[str] = None
    board: list[list[int]]

    @field_validator("board")
    @classmethod
    def validate_grid_shape(cls, v: list[list[int]]) -> list[list[int]]:
        n = len(v)
        if n < 2 or n > 100 or any(len(row) != n for row in v):
            raise ValueError("Board must be a square N x N matrix (2 <= N <= 100).")
        for row in v:
            for cell in row:
                if not isinstance(cell, int) or cell < 0 or cell > n:
                    raise ValueError(f"Every cell value must be an integer between 0 and {n}.")
        return v


class ReSolveResponse(BaseModel):
    status: str
    grid_size: int = 9
    box_rows: int = 3
    box_cols: int = 3
    detected_board: list[list[int]]
    solved_board: Optional[list[list[int]]] = None
    conflicts: list[list[int]] = Field(default_factory=list)
    nodes_explored: int = 0
    solve_time_ms: float = 0.0
    total_time_ms: float = 0.0
    overlay_image_base64: Optional[str] = None
    warped_solved_base64: Optional[str] = None


class LabCompareResponse(BaseModel):
    session_id: Optional[str] = None
    panels: dict[str, str]
    elapsed_ms: float


class SolveFrameResponse(BaseModel):
    found: bool = False
    status: str = "board_not_found"
    grid_size: int = 9
    box_rows: int = 3
    box_cols: int = 3
    quad_normalized: Optional[list[list[float]]] = None
    detected_board: Optional[list[list[int]]] = None
    solved_board: Optional[list[list[int]]] = None
    cell_topk: Optional[dict[str, list[list[float]]]] = None
    is_killer: bool = False
    killer_cages_count: int = 0
    dark_mode_detected: bool = False
    elapsed_ms: float = 0.0
