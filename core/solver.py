"""
Universal Iterative Backtracking Solver for ANY N x N Sudoku (3x3, 4x4, 6x6, 9x9, 12x12, 16x16, 25x25... 100x100):
- Arbitrary-precision Python Bitmasks (O(1) constraint checks up to 100+ values!)
- Constraint Propagation (Naked Singles + Hidden Singles) at every search node
- MRV (Minimum Remaining Values) heuristic branching
- Iterative explicit stack (zero Python recursion limit risk even on 100x100 = 10,000 cells!)
- Exact conflict coordinate reporting + node & wall-clock timeout guards
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.board_detector import infer_box_dimensions


@dataclass
class SolveResult:
    solved: bool
    status: str  # "solved" | "invalid_board" | "unsolvable"
    board: Optional[list[list[int]]] = None
    grid_size: int = 9
    box_rows: int = 3
    box_cols: int = 3
    conflicts: list[list[int]] = field(default_factory=list)
    nodes_explored: int = 0
    solve_time_ms: float = 0.0


def validate_board(
    board: list[list[int]],
    box_rows: Optional[int] = None,
    box_cols: Optional[int] = None,
) -> tuple[bool, list[list[int]]]:
    """Validate row, column, and (box_rows x box_cols) subgrid constraints for any N x N board."""
    n = len(board)
    if n < 2 or n > 100 or any(len(row) != n for row in board):
        return False, []

    if box_rows is None or box_cols is None:
        box_rows, box_cols = infer_box_dimensions(n)

    conflict_set: set[tuple[int, int]] = set()

    for r in range(n):
        for c in range(n):
            v = board[r][c]
            if not isinstance(v, int) or v < 0 or v > n:
                conflict_set.add((r, c))

    # Row duplicates
    for r in range(n):
        seen: dict[int, list[tuple[int, int]]] = {}
        for c in range(n):
            v = board[r][c]
            if 1 <= v <= n:
                seen.setdefault(v, []).append((r, c))
        for coords in seen.values():
            if len(coords) > 1:
                conflict_set.update(coords)

    # Column duplicates
    for c in range(n):
        seen = {}
        for r in range(n):
            v = board[r][c]
            if 1 <= v <= n:
                seen.setdefault(v, []).append((r, c))
        for coords in seen.values():
            if len(coords) > 1:
                conflict_set.update(coords)

    # Box duplicates (skip if box_rows == 1 and box_cols == n, which equals row constraint)
    if not (box_rows == 1 or box_cols == 1):
        for br in range(0, n, box_rows):
            for bc in range(0, n, box_cols):
                seen = {}
                for r in range(br, br + box_rows):
                    for c in range(bc, bc + box_cols):
                        v = board[r][c]
                        if 1 <= v <= n:
                            seen.setdefault(v, []).append((r, c))
                for coords in seen.values():
                    if len(coords) > 1:
                        conflict_set.update(coords)

    conflicts = [[r, c] for r, c in sorted(conflict_set)]
    return len(conflicts) == 0, conflicts


def solve_sudoku(
    board: list[list[int]],
    box_rows: Optional[int] = None,
    box_cols: Optional[int] = None,
    max_nodes: int = 300_000,
    timeout_sec: float = 5.0,
) -> SolveResult:
    """Solve any N x N Sudoku (2 <= N <= 100) using Iterative Backtracking + Bitmask + Constraint Propagation."""
    t0 = time.perf_counter()
    n = len(board)
    if n < 2 or n > 100 or any(len(row) != n for row in board):
        return SolveResult(solved=False, status="invalid_board", grid_size=n)

    if box_rows is None or box_cols is None:
        box_rows, box_cols = infer_box_dimensions(n)
    use_boxes = not (box_rows == 1 or box_cols == 1)

    is_valid, conflicts = validate_board(board, box_rows=box_rows, box_cols=box_cols)
    if not is_valid:
        return SolveResult(
            solved=False,
            status="invalid_board",
            board=None,
            grid_size=n,
            box_rows=box_rows,
            box_cols=box_cols,
            conflicts=conflicts,
            nodes_explored=0,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    grid = [row[:] for row in board]
    full_mask = (1 << n) - 1
    row_mask = [0] * n
    col_mask = [0] * n
    box_mask = [0] * n
    boxes_per_row = n // box_cols

    # Precompute box index for every (r, c)
    box_of = [[(r // box_rows) * boxes_per_row + (c // box_cols) for c in range(n)] for r in range(n)]

    empty_cells: list[tuple[int, int, int]] = []
    for r in range(n):
        for c in range(n):
            v = grid[r][c]
            b = box_of[r][c]
            if v == 0:
                empty_cells.append((r, c, b))
            else:
                bit = 1 << (v - 1)
                row_mask[r] |= bit
                col_mask[c] |= bit
                if use_boxes:
                    box_mask[b] |= bit

    if not empty_cells:
        return SolveResult(
            solved=True,
            status="solved",
            board=grid,
            grid_size=n,
            box_rows=box_rows,
            box_cols=box_cols,
            nodes_explored=0,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Precompute unit cell lists for Hidden Singles propagation (super effective on 9x9..100x100!)
    use_hidden_singles = n >= 9
    units: list[list[tuple[int, int, int]]] = []
    if use_hidden_singles:
        for r in range(n):
            units.append([(r, c, box_of[r][c]) for c in range(n)])
        for c in range(n):
            units.append([(r, c, box_of[r][c]) for r in range(n)])
        if use_boxes:
            for br in range(0, n, box_rows):
                for bc in range(0, n, box_cols):
                    units.append(
                        [(r, c, box_of[r][c]) for r in range(br, br + box_rows) for c in range(bc, bc + box_cols)]
                    )

    deadline = t0 + timeout_sec
    nodes = 0
    trail: list[tuple[int, int, int, int]] = []  # (r, c, b, bit) assignments for instant O(1) undo

    def assign(r: int, c: int, b: int, bit: int) -> bool:
        if (row_mask[r] & bit) or (col_mask[c] & bit) or (use_boxes and (box_mask[b] & bit)):
            return False
        grid[r][c] = bit.bit_length()
        row_mask[r] |= bit
        col_mask[c] |= bit
        if use_boxes:
            box_mask[b] |= bit
        trail.append((r, c, b, bit))
        return True

    def undo_to(mark: int) -> None:
        while len(trail) > mark:
            r, c, b, bit = trail.pop()
            grid[r][c] = 0
            row_mask[r] ^= bit
            col_mask[c] ^= bit
            if use_boxes:
                box_mask[b] ^= bit

    def propagate_and_pick_mrv() -> tuple[int, Optional[tuple[int, int, int, int]]]:
        """Propagate forced singles until fixpoint.
        Returns:
          (1, None)       -> SOLVED!
          (-1, None)      -> CONTRADICTION!
          (0, (r,c,b,av)) -> Needs branching on MRV cell (r, c, b) with bitmask av.
        """
        nonlocal nodes
        while True:
            progress = False
            best_cnt = n + 1
            best_cell = None
            has_empty = False

            for r, c, b in empty_cells:
                if grid[r][c] != 0:
                    continue
                has_empty = True
                used = row_mask[r] | col_mask[c] | (box_mask[b] if use_boxes else 0)
                avail = full_mask & ~used
                if avail == 0:
                    return -1, None
                cnt = avail.bit_count()
                if cnt == 1:
                    if not assign(r, c, b, avail):
                        return -1, None
                    progress = True
                elif cnt < best_cnt:
                    best_cnt = cnt
                    best_cell = (r, c, b, avail)

            if not has_empty:
                return 1, None
            if progress:
                continue

            # Hidden singles pass for larger boards (10x10..100x100)
            if use_hidden_singles:
                hs_found = False
                for unit in units:
                    once = 0
                    twice = 0
                    present = 0
                    for r, c, b in unit:
                        v = grid[r][c]
                        if v != 0:
                            present |= 1 << (v - 1)
                        else:
                            av = full_mask & ~(row_mask[r] | col_mask[c] | (box_mask[b] if use_boxes else 0))
                            if av == 0:
                                return -1, None
                            twice |= once & av
                            once |= av
                    if (present | once) != full_mask:
                        return -1, None
                    unique_bits = once & ~twice
                    if unique_bits:
                        for r, c, b in unit:
                            if grid[r][c] != 0:
                                continue
                            av = full_mask & ~(row_mask[r] | col_mask[c] | (box_mask[b] if use_boxes else 0))
                            forced = av & unique_bits
                            if forced:
                                bit = forced & -forced
                                if not assign(r, c, b, bit):
                                    return -1, None
                                hs_found = True
                                unique_bits ^= bit
                                if not unique_bits:
                                    break
                if hs_found:
                    continue

            return 0, best_cell

    # Iterative Backtracking Stack: each frame is [r, c, b, remaining_avail_mask, trail_mark_before_branch]
    status_init, mrv_init = propagate_and_pick_mrv()
    if status_init == 1:
        return SolveResult(
            solved=True,
            status="solved",
            board=grid,
            grid_size=n,
            box_rows=box_rows,
            box_cols=box_cols,
            nodes_explored=nodes,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    if status_init == -1 or mrv_init is None:
        return SolveResult(
            solved=False,
            status="unsolvable",
            grid_size=n,
            box_rows=box_rows,
            box_cols=box_cols,
            nodes_explored=nodes,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    stack: list[list[int]] = [[mrv_init[0], mrv_init[1], mrv_init[2], mrv_init[3], len(trail)]]
    solved = False
    check_counter = 0

    while stack:
        check_counter += 1
        if nodes >= max_nodes or (check_counter & 1023 == 0 and time.perf_counter() > deadline):
            break

        frame = stack[-1]
        r, c, b, avail, mark = frame

        # Undo previous failed attempt at this decision level
        undo_to(mark)

        if avail == 0:
            stack.pop()
            continue

        # Pop lowest candidate bit to try next
        bit = avail & -avail
        frame[3] = avail ^ bit
        nodes += 1

        if not assign(r, c, b, bit):
            continue

        st, next_mrv = propagate_and_pick_mrv()
        if st == 1:
            solved = True
            break
        if st == 0 and next_mrv is not None:
            stack.append([next_mrv[0], next_mrv[1], next_mrv[2], next_mrv[3], len(trail)])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return SolveResult(
        solved=solved,
        status="solved" if solved else "unsolvable",
        board=grid if solved else None,
        grid_size=n,
        box_rows=box_rows,
        box_cols=box_cols,
        conflicts=[],
        nodes_explored=nodes,
        solve_time_ms=elapsed_ms,
    )


def solve_sudoku_map_repair(
    detected_board: list[list[int]],
    cell_probs: dict[tuple[int, int], np.ndarray],
    noise_class: int = 10,
    box_rows: Optional[int] = None,
    box_cols: Optional[int] = None,
    max_edits: int = 2,
    max_cost: float = 7.5,
    timeout_sec: float = 0.055,
    solver_max_nodes: int = 40_000,
) -> tuple[list[list[int]], SolveResult, list[dict]]:
    """Board-Level Probabilistic MAP Sudoku Decoder (Model v7).

    Uses calibrated per-cell probability distributions P(d | patch) to resolve 1..2 (or up to 3 conflict)
    ambiguous OCR cells via Best-First Minimum-Cost search when independent top-1 argmax yields a conflict
    or unsolvable board. Returns (final_detected_board, solve_res, repaired_cells_info).
    Strict probability/cost guards prevent hallucinating solutions on genuinely invalid/non-Sudoku inputs.
    """
    n = len(detected_board)
    base_res = solve_sudoku(
        detected_board,
        box_rows=box_rows,
        box_cols=box_cols,
        max_nodes=solver_max_nodes,
        timeout_sec=min(1.5, max(0.20, timeout_sec * 6.0)),
    )
    if base_res.solved or n > 9 or not cell_probs:
        return detected_board, base_res, []

    t0 = time.perf_counter()
    deadline = t0 + timeout_sec
    conflict_set = {(rc[0], rc[1]) for rc in base_res.conflicts}

    # Gather plausible single-cell alternatives sorted by negative log-likelihood ratio cost
    # Each entry: (cost, r, c, alt_val, alt_prob, orig_val, orig_prob)
    single_moves: list[tuple[float, int, int, int, float, int, float]] = []
    for (r, c), p_vec in cell_probs.items():
        if not (0 <= r < n and 0 <= c < n):
            continue
        orig_val = int(detected_board[r][c])
        if len(p_vec) <= noise_class:
            continue
        orig_idx = noise_class if orig_val == 0 else orig_val
        p_orig = float(np.clip(p_vec[orig_idx], 1e-6, 1.0))
        in_conflict = (r, c) in conflict_set

        # Never alter ultra-confident non-conflict cells
        if not in_conflict and p_orig >= 0.992:
            continue

        min_alt_p = 0.004 if in_conflict else 0.015
        # Candidate values: 1..n plus 0 (mapped to noise_class = empty cell)
        cands: list[tuple[float, int, float]] = []
        for d in range(1, n + 1):
            if d == orig_val:
                continue
            pd = float(p_vec[d])
            if pd >= min_alt_p:
                cost = max(0.0, math.log(p_orig) - math.log(max(pd, 1e-6)))
                if cost <= max_cost:
                    cands.append((cost, d, pd))
        if orig_val != 0:
            pn = float(p_vec[noise_class])
            if pn >= (0.008 if in_conflict else 0.03):
                cost = max(0.0, math.log(p_orig) - math.log(max(pn, 1e-6))) + 0.35
                if cost <= max_cost:
                    cands.append((cost, 0, pn))

        cands.sort(key=lambda x: x[0])
        for cost, alt_d, alt_p in cands[:3]:
            single_moves.append((cost, r, c, alt_d, alt_p, orig_val, p_orig))

    if not single_moves:
        return detected_board, base_res, []

    single_moves.sort(key=lambda x: x[0])
    # Cap pool to top 28 lowest-cost atomic moves so 2-cell search stays tiny & instantaneous
    single_moves = single_moves[:28]

    # Priority queue of candidate edit combinations: (total_cost, n_edits, tuple_of_move_indices)
    pq: list[tuple[float, int, tuple[int, ...]]] = []
    for idx, mv in enumerate(single_moves):
        heapq.heappush(pq, (mv[0], 1, (idx,)))

    tried_boards: set[tuple[tuple[int, int, int], ...]] = set()
    eff_max_edits = max(max_edits, 3 if len(conflict_set) >= 4 else max_edits)
    checks = 0
    max_checks = 90

    while pq and checks < max_checks and time.perf_counter() < deadline:
        tot_cost, k_edits, idxs = heapq.heappop(pq)
        if tot_cost > max_cost:
            break

        # Expand 2-cell (and conflict-only 3-cell) combinations lazily in best-first order
        if k_edits < eff_max_edits:
            used_cells = {(single_moves[i][1], single_moves[i][2]) for i in idxs}
            last_i = idxs[-1]
            for nxt in range(last_i + 1, len(single_moves)):
                mv_n = single_moves[nxt]
                if (mv_n[1], mv_n[2]) in used_cells:
                    continue
                new_cost = tot_cost + mv_n[0]
                if new_cost > max_cost:
                    break
                # For 3rd edit, only consider explicit conflict cells
                if k_edits + 1 >= 3 and (mv_n[1], mv_n[2]) not in conflict_set:
                    continue
                heapq.heappush(pq, (new_cost, k_edits + 1, idxs + (nxt,)))

        # If the original board had conflicts, skip edits that don't touch ANY conflict cell
        if conflict_set:
            if not any((single_moves[i][1], single_moves[i][2]) in conflict_set for i in idxs):
                continue

        sig = tuple(sorted((single_moves[i][1], single_moves[i][2], single_moves[i][3]) for i in idxs))
        if sig in tried_boards:
            continue
        tried_boards.add(sig)

        cand = [row[:] for row in detected_board]
        for i in idxs:
            _, r, c, alt_d, *_ = single_moves[i]
            cand[r][c] = alt_d

        # Ensure at least minimum plausible clues remain (avoid trivially emptying a board)
        clues_left = sum(1 for row in cand for v in row if v > 0)
        if clues_left < max(4, n):
            continue

        ok_valid, _ = validate_board(cand, box_rows=box_rows, box_cols=box_cols)
        if not ok_valid:
            continue

        checks += 1
        rem_time = max(0.008, deadline - time.perf_counter())
        res = solve_sudoku(
            cand,
            box_rows=box_rows,
            box_cols=box_cols,
            max_nodes=min(solver_max_nodes, 25_000),
            timeout_sec=min(0.035, rem_time),
        )
        if res.solved and res.board is not None:
            repaired_info = [
                {
                    "row": single_moves[i][1],
                    "col": single_moves[i][2],
                    "from": single_moves[i][5],
                    "to": single_moves[i][3],
                    "orig_conf": round(single_moves[i][6], 4),
                    "alt_conf": round(single_moves[i][4], 4),
                    "cost": round(single_moves[i][0], 3),
                }
                for i in idxs
            ]
            return cand, res, repaired_info

    return detected_board, base_res, []


# =============================================================================
# Exact Killer Sudoku Solver (9x9 Bitmask + Precomputed Exact Distinct-Sum Table)
# + Rule-of-405 Probabilistic MAP Cage-Sum Repair
# =============================================================================

def _build_killer_subset_table() -> dict[tuple[int, int], tuple[int, ...]]:
    """Precompute all 9-bit digit subsets grouped by (count_k, digit_sum) in < 0.3 ms."""
    table: dict[tuple[int, int], list[int]] = {}
    for mask in range(1, 1 << 9):
        k = mask.bit_count()
        s = 0
        m = mask
        while m:
            lsb = m & -m
            s += lsb.bit_length()
            m ^= lsb
        table.setdefault((k, s), []).append(mask)
    return {key: tuple(vals) for key, vals in table.items()}


_KILLER_SUBSETS_BY_K_SUM: dict[tuple[int, int], tuple[int, ...]] = _build_killer_subset_table()


def killer_cage_sum_bounds(k: int) -> tuple[int, int]:
    """Return exact (min_sum, max_sum) for k distinct digits in 1..9."""
    if k <= 0 or k > 9:
        return (0, 0)
    return (k * (k + 1) // 2, k * (19 - k) // 2)


def _killer_allowed_mask(rem_k: int, used_mask: int, rem_sum: int) -> int:
    """Return exact 9-bit mask of legal digits for a cell in a cage with (rem_k, used_mask, rem_sum)."""
    if rem_k <= 0 or rem_sum <= 0:
        return 0
    if rem_k == 1:
        if 1 <= rem_sum <= 9:
            bit = 1 << (rem_sum - 1)
            return 0 if (used_mask & bit) else bit
        return 0
    cands = _KILLER_SUBSETS_BY_K_SUM.get((rem_k, rem_sum))
    if not cands:
        return 0
    out = 0
    for m in cands:
        if (m & used_mask) == 0:
            out |= m
    return out


def solve_killer_sudoku(
    board: list[list[int]],
    cages: list[dict],
    max_nodes: int = 120_000,
    timeout_sec: float = 0.60,
) -> SolveResult:
    """Solve a 9x9 Killer Sudoku with exact bitmask row/col/box + cage sum & uniqueness pruning.

    `cages` is a list of dicts `{"cells": [(r, c), ...], "sum": target_sum}`.
    Cells in cages with `sum <= 0` are treated as unconstrained by cage sum (still satisfy 9x9 Sudoku).
    """
    t0 = time.perf_counter()
    if len(board) != 9 or any(len(r) != 9 for r in board):
        return SolveResult(solved=False, status="invalid_board", grid_size=len(board), box_rows=3, box_cols=3)

    ok_classic, conflicts = validate_board(board, box_rows=3, box_cols=3)
    if not ok_classic:
        return SolveResult(
            solved=False,
            status="invalid_board",
            grid_size=9,
            box_rows=3,
            box_cols=3,
            conflicts=conflicts,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    all_mask = (1 << 9) - 1
    grid = [row[:] for row in board]
    row_m = [0] * 9
    col_m = [0] * 9
    box_m = [0] * 9

    # Map each cell -> cage_id
    cell_cage = [[-1] * 9 for _ in range(9)]
    n_cages = len(cages)
    cage_target = [0] * n_cages
    cage_used = [0] * n_cages
    cage_rem_k = [0] * n_cages
    cage_rem_s = [0] * n_cages
    cage_cells: list[list[tuple[int, int]]] = []

    for cid, cg in enumerate(cages):
        cells = [(int(r), int(c)) for r, c in cg.get("cells", [])]
        target = int(cg.get("sum", 0))
        cage_cells.append(cells)
        cage_target[cid] = target
        cage_rem_k[cid] = len(cells)
        cage_rem_s[cid] = target
        for r, c in cells:
            if 0 <= r < 9 and 0 <= c < 9:
                cell_cage[r][c] = cid

    # Place initial given digits and verify cage consistency immediately
    empties: list[tuple[int, int, int, int]] = []  # (r, c, b, cid)
    for r in range(9):
        for c in range(9):
            b = (r // 3) * 3 + (c // 3)
            cid = cell_cage[r][c]
            v = grid[r][c]
            if v > 0:
                bit = 1 << (v - 1)
                row_m[r] |= bit
                col_m[c] |= bit
                box_m[b] |= bit
                if cid >= 0 and cage_target[cid] > 0:
                    if cage_used[cid] & bit:
                        return SolveResult(
                            solved=False, status="invalid_board", grid_size=9, box_rows=3, box_cols=3,
                            conflicts=[[r, c]], solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    cage_used[cid] |= bit
                    cage_rem_k[cid] -= 1
                    cage_rem_s[cid] -= v
            else:
                empties.append((r, c, b, cid))

    # Validate initial cage states
    for cid in range(n_cages):
        if cage_target[cid] <= 0:
            continue
        rk, rs = cage_rem_k[cid], cage_rem_s[cid]
        if rk == 0:
            if rs != 0:
                return SolveResult(
                    solved=False, status="unsolvable", grid_size=9, box_rows=3, box_cols=3,
                    solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        else:
            if _killer_allowed_mask(rk, cage_used[cid], rs) == 0:
                return SolveResult(
                    solved=False, status="unsolvable", grid_size=9, box_rows=3, box_cols=3,
                    solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

    if not empties:
        return SolveResult(
            solved=True, status="solved", board=grid, grid_size=9, box_rows=3, box_cols=3,
            nodes_explored=0, solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    deadline = t0 + timeout_sec
    nodes = 0
    trail: list[tuple[int, int, int, int, int, int]] = []  # (r, c, b, cid, bit, val)

    def assign(r: int, c: int, b: int, cid: int, bit: int) -> bool:
        val = bit.bit_length()
        if (row_m[r] | col_m[c] | box_m[b]) & bit:
            return False
        if cid >= 0 and cage_target[cid] > 0:
            if (cage_used[cid] & bit) or cage_rem_k[cid] <= 0:
                return False
            new_rk = cage_rem_k[cid] - 1
            new_rs = cage_rem_s[cid] - val
            new_used = cage_used[cid] | bit
            if new_rk == 0:
                if new_rs != 0:
                    return False
            else:
                if _killer_allowed_mask(new_rk, new_used, new_rs) == 0:
                    return False
            cage_used[cid] = new_used
            cage_rem_k[cid] = new_rk
            cage_rem_s[cid] = new_rs
        grid[r][c] = val
        row_m[r] |= bit
        col_m[c] |= bit
        box_m[b] |= bit
        trail.append((r, c, b, cid, bit, val))
        return True

    def undo_to(mark: int) -> None:
        while len(trail) > mark:
            r, c, b, cid, bit, val = trail.pop()
            grid[r][c] = 0
            row_m[r] ^= bit
            col_m[c] ^= bit
            box_m[b] ^= bit
            if cid >= 0 and cage_target[cid] > 0:
                cage_used[cid] ^= bit
                cage_rem_k[cid] += 1
                cage_rem_s[cid] += val

    def propagate_and_pick_mrv() -> tuple[int, Optional[tuple[int, int, int, int, int]]]:
        while True:
            best_cnt = 10
            best_cell: Optional[tuple[int, int, int, int, int]] = None
            forced: list[tuple[int, int, int, int, int]] = []
            any_empty = False

            # Cache cage allowed masks for current pass
            cage_mask_cache: dict[int, int] = {}

            for r, c, b, cid in empties:
                if grid[r][c] != 0:
                    continue
                any_empty = True
                avail = all_mask ^ (row_m[r] | col_m[c] | box_m[b])
                if cid >= 0 and cage_target[cid] > 0:
                    cm = cage_mask_cache.get(cid)
                    if cm is None:
                        cm = _killer_allowed_mask(cage_rem_k[cid], cage_used[cid], cage_rem_s[cid])
                        cage_mask_cache[cid] = cm
                    avail &= cm
                if avail == 0:
                    return -1, None
                if (avail & (avail - 1)) == 0:
                    forced.append((r, c, b, cid, avail))
                else:
                    cnt = avail.bit_count()
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_cell = (r, c, b, cid, avail)

            if not any_empty:
                return 1, None
            if forced:
                for r, c, b, cid, bit in forced:
                    if grid[r][c] != 0:
                        continue
                    if not assign(r, c, b, cid, bit):
                        return -1, None
                continue
            return 0, best_cell

    st0, mrv0 = propagate_and_pick_mrv()
    if st0 == 1:
        return SolveResult(
            solved=True, status="solved", board=grid, grid_size=9, box_rows=3, box_cols=3,
            nodes_explored=nodes, solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    if st0 == -1 or mrv0 is None:
        return SolveResult(
            solved=False, status="unsolvable", grid_size=9, box_rows=3, box_cols=3,
            nodes_explored=nodes, solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    stack: list[list[int]] = [[mrv0[0], mrv0[1], mrv0[2], mrv0[3], mrv0[4], len(trail)]]
    solved = False
    check_counter = 0

    while stack:
        check_counter += 1
        if nodes >= max_nodes or (check_counter & 511 == 0 and time.perf_counter() > deadline):
            break

        frame = stack[-1]
        r, c, b, cid, avail, mark = frame
        undo_to(mark)

        if avail == 0:
            stack.pop()
            continue

        bit = avail & -avail
        frame[4] = avail ^ bit
        nodes += 1

        if not assign(r, c, b, cid, bit):
            continue

        st, nxt = propagate_and_pick_mrv()
        if st == 1:
            solved = True
            break
        if st == 0 and nxt is not None:
            stack.append([nxt[0], nxt[1], nxt[2], nxt[3], nxt[4], len(trail)])

    return SolveResult(
        solved=solved,
        status="solved" if solved else "unsolvable",
        board=grid if solved else None,
        grid_size=9,
        box_rows=3,
        box_cols=3,
        nodes_explored=nodes,
        solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def solve_killer_with_map_repair(
    detected_board: list[list[int]],
    cages: list[dict],
    cell_probs: Optional[dict[tuple[int, int], np.ndarray]] = None,
    noise_class: int = 10,
    timeout_sec: float = 0.25,
) -> tuple[list[list[int]], list[dict], SolveResult, list[dict]]:
    """Solve 9x9 Killer Sudoku using Rule of 405 (Sum of all cages == 405) + MAP probabilistic repair.

    Each cage dict may include:
      - "cells": list[(r, c)]
      - "sum": int (top-1 feasible predicted sum, or 0 if unreadable)
      - "sum_candidates": optional list[(sum_val, prob)] sorted highest-prob first
    Returns (final_board, final_cages, solve_res, repairs).
    """
    t0 = time.perf_counter()
    deadline = t0 + timeout_sec
    work_cages = [dict(cg) for cg in cages]
    total_cells = sum(len(cg.get("cells", [])) for cg in work_cages)
    is_full_partition = (total_cells == 81 and len(work_cages) >= 12)

    # 0. If exactly ONE cage had an unreadable sum (0), Rule of 405 deduces it deterministically!
    repairs: list[dict] = []
    if is_full_partition:
        zeros = [i for i, cg in enumerate(work_cages) if int(cg.get("sum", 0)) <= 0]
        if len(zeros) == 1:
            zi = zeros[0]
            missing = 405 - sum(int(cg.get("sum", 0)) for i, cg in enumerate(work_cages) if i != zi)
            lo, hi = killer_cage_sum_bounds(len(work_cages[zi]["cells"]))
            if lo <= missing <= hi:
                work_cages[zi]["sum"] = missing
                repairs.append({"type": "killer_sum_deduced_405", "cage_idx": zi, "to": missing})

    cur_total = sum(int(cg.get("sum", 0)) for cg in work_cages)
    delta = (cur_total - 405) if is_full_partition else 0

    # 1. Direct solve if Rule of 405 already holds!
    if delta == 0:
        res0 = solve_killer_sudoku(detected_board, work_cages, timeout_sec=min(0.12, timeout_sec * 0.5))
        if res0.solved:
            return detected_board, work_cages, res0, repairs

    # 2. Build ranked per-cage alternative sum moves (cost, cage_idx, alt_sum, alt_prob, orig_sum, orig_prob)
    cage_moves: list[tuple[float, int, int, float, int, float]] = []
    for ci, cg in enumerate(work_cages):
        orig_s = int(cg.get("sum", 0))
        cands = cg.get("sum_candidates") or []
        if not cands:
            continue
        p_orig = 1e-4
        for sv, sp in cands:
            if int(sv) == orig_s:
                p_orig = max(float(sp), 1e-5)
                break
        lo, hi = killer_cage_sum_bounds(len(cg.get("cells", [])))
        for sv, sp in cands:
            sv_i = int(sv)
            if sv_i == orig_s or not (lo <= sv_i <= hi):
                continue
            p_alt = max(float(sp), 1e-6)
            cost = max(0.0, math.log(p_orig) - math.log(p_alt))
            if cost <= 8.5:
                cage_moves.append((cost, ci, sv_i, p_alt, orig_s, p_orig))
    cage_moves.sort(key=lambda x: x[0])

    # 3. If delta != 0, search exact 1-cage and 2-cage fixes that restore Sum == 405!
    if is_full_partition and delta != 0:
        cand_fixes: list[tuple[float, list[tuple[int, int, int, float]]]] = []
        # 3A. Exact 1-cage fixes (alt - orig == -delta)
        for cost, ci, sv, pa, orig_s, _ in cage_moves:
            if (sv - orig_s) == -delta:
                cand_fixes.append((cost, [(ci, orig_s, sv, pa)]))
        # Also allow replacing any single low-confidence cage directly with (orig_s - delta) if mathematically valid!
        low_conf_cages = sorted(
            range(len(work_cages)),
            key=lambda i: float(work_cages[i].get("sum_conf", 1.0)),
        )[:6]
        seen_1 = {f[1][0][0] for f in cand_fixes}
        for ci in low_conf_cages:
            if ci in seen_1:
                continue
            orig_s = int(work_cages[ci].get("sum", 0))
            forced_s = orig_s - delta
            lo, hi = killer_cage_sum_bounds(len(work_cages[ci].get("cells", [])))
            if lo <= forced_s <= hi and float(work_cages[ci].get("sum_conf", 1.0)) < 0.96:
                cand_fixes.append((6.5 + float(work_cages[ci].get("sum_conf", 1.0)), [(ci, orig_s, forced_s, 0.01)]))

        # 3B. Exact 2-cage fixes ((alt1 - orig1) + (alt2 - orig2) == -delta)
        top_m = cage_moves[:28]
        for i in range(len(top_m)):
            c1, ci1, s1, pa1, o1, _ = top_m[i]
            d1 = s1 - o1
            for j in range(i + 1, len(top_m)):
                c2, ci2, s2, pa2, o2, _ = top_m[j]
                if ci1 == ci2:
                    continue
                if d1 + (s2 - o2) == -delta and (c1 + c2) <= 10.5:
                    cand_fixes.append((c1 + c2, [(ci1, o1, s1, pa1), (ci2, o2, s2, pa2)]))

        # 3C. Exact 3-cage fixes for blurry Camera AR frames (top 14 low-cost moves, fast O(14^3) filter)
        top_m3 = cage_moves[:14]
        for i in range(len(top_m3)):
            c1, ci1, s1, pa1, o1, _ = top_m3[i]
            d1 = s1 - o1
            for j in range(i + 1, len(top_m3)):
                c2, ci2, s2, pa2, o2, _ = top_m3[j]
                if ci1 == ci2:
                    continue
                d12 = d1 + (s2 - o2)
                c12 = c1 + c2
                if c12 > 11.5:
                    continue
                for k_idx in range(j + 1, len(top_m3)):
                    c3, ci3, s3, pa3, o3, _ = top_m3[k_idx]
                    if ci3 == ci1 or ci3 == ci2:
                        continue
                    if d12 + (s3 - o3) == -delta and (c12 + c3) <= 12.5:
                        cand_fixes.append((c12 + c3, [(ci1, o1, s1, pa1), (ci2, o2, s2, pa2), (ci3, o3, s3, pa3)]))

        cand_fixes.sort(key=lambda x: x[0])
        for _, edits in cand_fixes[:30]:
            if time.perf_counter() > deadline:
                break
            trial_cages = [dict(cg) for cg in work_cages]
            for ci, _, sv, _ in edits:
                trial_cages[ci]["sum"] = sv
            res = solve_killer_sudoku(detected_board, trial_cages, timeout_sec=0.045)
            if res.solved:
                rep = list(repairs) + [
                    {"type": "killer_sum_map_405", "cage_idx": ci, "from": o, "to": sv, "alt_conf": round(pa, 4)}
                    for ci, o, sv, pa in edits
                ]
                return detected_board, trial_cages, res, rep

    # 4. If delta == 0 (or after fixing 405) still unsolvable, try 1-cell main-clue MAP repair under Killer constraints!
    if delta == 0 and cell_probs and time.perf_counter() < deadline:
        clue_moves: list[tuple[float, int, int, int, int]] = []
        for (r, c), pv in cell_probs.items():
            if len(pv) <= noise_class:
                continue
            ov = int(detected_board[r][c])
            po = float(np.clip(pv[noise_class if ov == 0 else ov], 1e-6, 1.0))
            if po >= 0.992:
                continue
            for d in range(0, 10):
                if d == ov:
                    continue
                pd = float(pv[noise_class if d == 0 else d])
                if pd >= 0.01:
                    cost = max(0.0, math.log(po) - math.log(max(pd, 1e-6)))
                    if cost <= 6.5:
                        clue_moves.append((cost, r, c, ov, d))
        clue_moves.sort(key=lambda x: x[0])
        for _, r, c, ov, d in clue_moves[:14]:
            if time.perf_counter() > deadline:
                break
            cand_b = [row[:] for row in detected_board]
            cand_b[r][c] = d
            res = solve_killer_sudoku(cand_b, work_cages, timeout_sec=0.04)
            if res.solved:
                rep = list(repairs) + [{"type": "killer_clue_map", "row": r, "col": c, "from": ov, "to": d}]
                return cand_b, work_cages, res, rep

    # 5. Also try 2-cage zero-sum swap repairs (when delta == 0 because two cage sum errors cancelled!)
    if is_full_partition and delta == 0 and time.perf_counter() < deadline:
        top_m = cage_moves[:20]
        zero_swaps: list[tuple[float, int, int, int, int, int, int]] = []
        for i in range(len(top_m)):
            c1, ci1, s1, _, o1, _ = top_m[i]
            for j in range(i + 1, len(top_m)):
                c2, ci2, s2, _, o2, _ = top_m[j]
                if ci1 != ci2 and (s1 - o1) + (s2 - o2) == 0 and (c1 + c2) <= 7.5:
                    zero_swaps.append((c1 + c2, ci1, o1, s1, ci2, o2, s2))
        zero_swaps.sort(key=lambda x: x[0])
        for _, ci1, o1, s1, ci2, o2, s2 in zero_swaps[:12]:
            if time.perf_counter() > deadline:
                break
            trial_cages = [dict(cg) for cg in work_cages]
            trial_cages[ci1]["sum"] = s1
            trial_cages[ci2]["sum"] = s2
            res = solve_killer_sudoku(detected_board, trial_cages, timeout_sec=0.04)
            if res.solved:
                rep = list(repairs) + [
                    {"type": "killer_sum_swap_405", "cage_idx": ci1, "from": o1, "to": s1},
                    {"type": "killer_sum_swap_405", "cage_idx": ci2, "from": o2, "to": s2},
                ]
                return detected_board, trial_cages, res, rep

    return (
        detected_board,
        work_cages,
        SolveResult(
            solved=False,
            status="killer_unsolvable",
            grid_size=9,
            box_rows=3,
            box_cols=3,
            solve_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        ),
        repairs,
    )
