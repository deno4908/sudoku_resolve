"""Unit tests for Universal N x N Iterative Backtracking Solver (3x3 .. 100x100)."""

from __future__ import annotations

import numpy as np
import pytest

from core.board_detector import infer_box_dimensions
from core.solver import solve_sudoku, solve_sudoku_map_repair, validate_board
from evaluation.synthetic_boards import generate_nxn_puzzle

VALID_9X9 = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]

HARD_17_CLUE = [
    [0, 0, 0, 8, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 4, 3],
    [5, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 7, 0, 8, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 2, 0, 0, 3, 0, 0, 0, 0],
    [6, 0, 0, 0, 0, 0, 0, 7, 5],
    [0, 0, 3, 4, 0, 0, 0, 0, 0],
    [0, 0, 0, 2, 0, 0, 6, 0, 0],
]


def _assert_complete_valid(board: list[list[int]]) -> None:
    n = len(board)
    box_r, box_c = infer_box_dimensions(n)
    expected = set(range(1, n + 1))
    for r in range(n):
        assert set(board[r]) == expected
    for c in range(n):
        assert {board[r][c] for r in range(n)} == expected
    if box_r > 1 and box_c > 1:
        for br in range(0, n, box_r):
            for bc in range(0, n, box_c):
                assert {board[r][c] for r in range(br, br + box_r) for c in range(bc, bc + box_c)} == expected


def test_solve_standard_9x9() -> None:
    res = solve_sudoku(VALID_9X9)
    assert res.solved is True
    assert res.board is not None
    _assert_complete_valid(res.board)


def test_solve_hard_17_clue_fast() -> None:
    res = solve_sudoku(HARD_17_CLUE)
    assert res.solved is True
    assert res.board is not None
    _assert_complete_valid(res.board)
    assert res.solve_time_ms < 2000.0


@pytest.mark.parametrize("n,empty_ratio", [(3, 0.45), (4, 0.50), (6, 0.45), (12, 0.35), (16, 0.30), (25, 0.25), (100, 0.08)])
def test_solve_arbitrary_nxn_including_100x100(n: int, empty_ratio: float) -> None:
    puzzle, _ = generate_nxn_puzzle(n, empty_ratio=empty_ratio, seed=100 + n)
    res = solve_sudoku(puzzle, timeout_sec=8.0)
    assert res.solved is True, f"Failed solving {n}x{n} puzzle!"
    assert res.board is not None
    _assert_complete_valid(res.board)


def test_validate_detects_exact_conflicts() -> None:
    bad = [row[:] for row in VALID_9X9]
    bad[0][2] = 5
    ok, conflicts = validate_board(bad)
    assert ok is False
    assert [0, 0] in conflicts
    assert [0, 2] in conflicts


def test_unsolvable_board_terminates_cleanly() -> None:
    unsolvable = [
        [1, 2, 0, 4, 5, 6, 7, 8, 9],
        [0, 0, 3, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
    res = solve_sudoku(unsolvable, max_nodes=10_000)
    assert res.solved is False
    assert res.status == "unsolvable"


def test_map_probabilistic_repair_fixes_ambiguous_ocr() -> None:
    # Corrupt VALID_9X9 at (0, 1): true clue is 3, OCR flips it to 5 (conflict with (0, 0)=5) with P(5)=0.68, P(3)=0.31
    corrupted = [row[:] for row in VALID_9X9]
    corrupted[0][1] = 5
    cell_probs: dict[tuple[int, int], np.ndarray] = {}
    for r in range(9):
        for c in range(9):
            v = corrupted[r][c]
            if v > 0:
                p = np.full(11, 1e-4, dtype=np.float32)
                p[v] = 0.999
                cell_probs[(r, c)] = p
    p_amb = np.full(11, 1e-4, dtype=np.float32)
    p_amb[5] = 0.68
    p_amb[3] = 0.31
    cell_probs[(0, 1)] = p_amb

    fixed_board, res, repairs = solve_sudoku_map_repair(corrupted, cell_probs=cell_probs)
    assert res.solved is True
    assert fixed_board[0][1] == 3
    assert len(repairs) == 1
    assert repairs[0]["row"] == 0 and repairs[0]["col"] == 1 and repairs[0]["to"] == 3
    assert res.board is not None
    _assert_complete_valid(res.board)


def test_ar_multiframe_bayesian_fuser_rescues_shaky_frame() -> None:
    from core.pipeline import ARMultiFrameFuser

    fuser = ARMultiFrameFuser(ema_alpha=0.50)
    quad = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]

    # Frame 1: shaky frame corrupts TWO clues ((0,1)=3->5 and (1,0)=6->8) — too hard for single frame!
    probs_f1: dict[tuple[int, int], np.ndarray] = {}
    for r in range(9):
        for c in range(9):
            v = VALID_9X9[r][c]
            if v > 0:
                p = np.full(11, 1e-4, dtype=np.float32)
                p[v] = 0.99
                probs_f1[(r, c)] = p
    p_bad1 = np.full(11, 1e-4, dtype=np.float32); p_bad1[5] = 0.56; p_bad1[3] = 0.43
    p_bad2 = np.full(11, 1e-4, dtype=np.float32); p_bad2[8] = 0.55; p_bad2[6] = 0.44
    probs_f1[(0, 1)] = p_bad1
    probs_f1[(1, 0)] = p_bad2
    fuser.fuse_and_solve(9, 3, 3, quad, probs_f1, noise_class=10)
    assert fuser.frames_fused == 1

    # Frame 2: sharp frame has strong evidence for true digits 3 and 6 -> Bayesian log-fusion solves 100%!
    probs_f2 = dict(probs_f1)
    p_good1 = np.full(11, 1e-4, dtype=np.float32); p_good1[3] = 0.96; p_good1[5] = 0.03
    p_good2 = np.full(11, 1e-4, dtype=np.float32); p_good2[6] = 0.95; p_good2[8] = 0.04
    probs_f2[(0, 1)] = p_good1
    probs_f2[(1, 0)] = p_good2
    board2, res2, _ = fuser.fuse_and_solve(9, 3, 3, quad, probs_f2, noise_class=10)
    assert fuser.frames_fused == 2
    assert res2.solved is True
    assert board2[0][1] == 3 and board2[1][0] == 6

    # Quad jump > 0.16 resets accumulated belief cleanly
    quad_far = [[0.5, 0.5], [0.95, 0.5], [0.95, 0.95], [0.5, 0.95]]
    fuser.fuse_and_solve(9, 3, 3, quad_far, probs_f2, noise_class=10)
    assert fuser.frames_fused == 1


KILLER_32_CAGES = [
    {"cells": [[0, 0], [1, 0], [1, 1]], "sum": 19},
    {"cells": [[0, 1], [0, 2], [0, 3]], "sum": 9},
    {"cells": [[0, 4], [1, 4]], "sum": 11},
    {"cells": [[0, 5], [0, 6], [1, 5], [1, 6]], "sum": 16},
    {"cells": [[0, 7], [0, 8], [1, 8]], "sum": 16},
    {"cells": [[1, 2], [1, 3], [2, 3]], "sum": 16},
    {"cells": [[1, 7], [2, 7], [2, 8], [3, 7]], "sum": 16},
    {"cells": [[2, 0], [2, 1]], "sum": 11},
    {"cells": [[2, 2], [3, 2]], "sum": 7},
    {"cells": [[2, 4], [3, 4]], "sum": 14},
    {"cells": [[2, 5], [3, 5]], "sum": 14},
    {"cells": [[2, 6], [3, 6]], "sum": 15},
    {"cells": [[3, 0], [3, 1], [4, 1]], "sum": 11},
    {"cells": [[3, 3], [4, 3]], "sum": 12},
    {"cells": [[3, 8], [4, 5], [4, 6], [4, 7], [4, 8]], "sum": 21},
    {"cells": [[4, 0], [5, 0]], "sum": 8},
    {"cells": [[4, 2], [5, 2]], "sum": 14},
    {"cells": [[4, 4], [5, 4], [5, 5]], "sum": 11},
    {"cells": [[5, 1], [6, 1]], "sum": 14},
    {"cells": [[5, 3], [6, 3]], "sum": 5},
    {"cells": [[5, 6], [5, 7]], "sum": 16},
    {"cells": [[5, 8], [6, 8], [7, 8], [8, 8]], "sum": 21},
    {"cells": [[6, 0]], "sum": 5},
    {"cells": [[6, 2], [7, 2], [7, 3]], "sum": 19},
    {"cells": [[6, 4], [7, 4], [7, 5], [7, 6]], "sum": 16},
    {"cells": [[6, 5], [6, 6]], "sum": 8},
    {"cells": [[6, 7], [7, 7]], "sum": 10},
    {"cells": [[7, 0]], "sum": 3},
    {"cells": [[7, 1], [8, 1], [8, 2]], "sum": 20},
    {"cells": [[8, 0]], "sum": 1},
    {"cells": [[8, 3], [8, 4], [8, 5]], "sum": 17},
    {"cells": [[8, 6], [8, 7]], "sum": 9},
]


def test_exact_killer_sudoku_0_clue_and_unique_cage_rules() -> None:
    from core.solver import solve_killer_sudoku

    assert sum(c["sum"] for c in KILLER_32_CAGES) == 405
    blank = [[0] * 9 for _ in range(9)]
    res = solve_killer_sudoku(blank, KILLER_32_CAGES)
    assert res.solved is True
    assert res.board is not None
    _assert_complete_valid(res.board)
    for cg in KILLER_32_CAGES:
        vals = [res.board[r][c] for r, c in cg["cells"]]
        assert len(vals) == len(set(vals))
        assert sum(vals) == cg["sum"]
    # Exact Killer cell that Classic Sudoku previously got wrong (1 instead of 9)!
    assert res.board[2][4] == 5 and res.board[3][4] == 9
    assert res.board[6][0] == 5 and res.board[7][0] == 3 and res.board[8][0] == 1


def test_killer_rule_of_405_map_repair() -> None:
    from core.solver import solve_killer_with_map_repair

    # Case 1: 1 unreadable cage sum (0) -> deterministically deduced via Rule of 405!
    cages_missing = [dict(c) for c in KILLER_32_CAGES]
    cages_missing[9]["sum"] = 0  # missing sum=14
    blank = [[0] * 9 for _ in range(9)]
    _, fixed_cages, res1, reps1 = solve_killer_with_map_repair(blank, cages_missing)
    assert res1.solved is True and fixed_cages[9]["sum"] == 14 and len(reps1) == 1

    # Case 2: 2 corrupted cage sums with OCR candidates -> fixed via 2-cage Rule-of-405 MAP!
    cages_corrupt = [dict(c, sum_candidates=[(c["sum"], 0.98)]) for c in KILLER_32_CAGES]
    cages_corrupt[11]["sum"] = 10
    cages_corrupt[11]["sum_candidates"] = [(10, 0.72), (15, 0.24)]
    cages_corrupt[27]["sum"] = 2
    cages_corrupt[27]["sum_candidates"] = [(2, 0.65), (3, 0.30)]
    _, fixed2, res2, reps2 = solve_killer_with_map_repair(blank, cages_corrupt)
    assert res2.solved is True and res2.board is not None
    assert fixed2[11]["sum"] == 15 and fixed2[27]["sum"] == 3 and len(reps2) == 2
    assert res2.board[3][4] == 9
