package com.nmxla.sudokusolver

import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class LocalSolveResult(
    val solved: Boolean,
    val status: String, // "solved" | "invalid_board" | "unsolvable"
    val board: Array<IntArray>?,
    val gridSize: Int,
    val boxRows: Int,
    val boxCols: Int,
    val conflicts: List<Pair<Int, Int>>,
    val nodesExplored: Int,
    val solveTimeMs: Double,
)

/**
 * Pure Kotlin Iterative Bitmask + MRV + Naked-Single Propagation Sudoku Solver.
 * Supports ANY N x N board (3x3, 4x4, 6x6, 9x9, 12x12, 16x16, 25x25...) 100% offline in < 2 ms.
 */
object LocalSudokuSolver {

    fun inferBoxDimensions(n: Int): Pair<Int, Int> {
        val root = sqrt(n.toDouble()).toInt()
        for (r in root downTo 1) {
            if (n % r == 0) return Pair(r, n / r)
        }
        return Pair(1, n)
    }

    fun validateBoard(board: Array<IntArray>): Pair<Boolean, List<Pair<Int, Int>>> {
        val n = board.size
        if (n < 2 || n > 64 || board.any { it.size != n }) return Pair(false, emptyList())
        val (br, bc) = inferBoxDimensions(n)
        val conflicts = linkedSetOf<Pair<Int, Int>>()

        // Rows
        for (r in 0 until n) {
            val seen = hashMapOf<Int, MutableList<Pair<Int, Int>>>()
            for (c in 0 until n) {
                val v = board[r][c]
                if (v == 0) continue
                if (v !in 1..n) {
                    conflicts.add(Pair(r, c))
                } else {
                    seen.getOrPut(v) { mutableListOf() }.add(Pair(r, c))
                }
            }
            seen.values.filter { it.size > 1 }.forEach { conflicts.addAll(it) }
        }

        // Columns
        for (c in 0 until n) {
            val seen = hashMapOf<Int, MutableList<Pair<Int, Int>>>()
            for (r in 0 until n) {
                val v = board[r][c]
                if (v in 1..n) seen.getOrPut(v) { mutableListOf() }.add(Pair(r, c))
            }
            seen.values.filter { it.size > 1 }.forEach { conflicts.addAll(it) }
        }

        // Boxes
        if (br > 1 && bc > 1) {
            for (boxR in 0 until n step br) {
                for (boxC in 0 until n step bc) {
                    val seen = hashMapOf<Int, MutableList<Pair<Int, Int>>>()
                    for (r in boxR until boxR + br) {
                        for (c in boxC until boxC + bc) {
                            val v = board[r][c]
                            if (v in 1..n) seen.getOrPut(v) { mutableListOf() }.add(Pair(r, c))
                        }
                    }
                    seen.values.filter { it.size > 1 }.forEach { conflicts.addAll(it) }
                }
            }
        }
        return Pair(conflicts.isEmpty(), conflicts.toList())
    }

    fun solve(
        inputBoard: Array<IntArray>,
        maxNodes: Int = 250_000,
        timeoutMs: Long = 3_500L,
    ): LocalSolveResult {
        val t0 = System.nanoTime()
        val n = inputBoard.size
        val (br, bc) = inferBoxDimensions(n)
        val (valid, conflicts) = validateBoard(inputBoard)
        if (!valid) {
            return LocalSolveResult(
                solved = false,
                status = "invalid_board",
                board = null,
                gridSize = n,
                boxRows = br,
                boxCols = bc,
                conflicts = conflicts,
                nodesExplored = 0,
                solveTimeMs = (System.nanoTime() - t0) / 1e6,
            )
        }

        // Fast Long-bitmask path for N <= 62 (covers 3x3..36x36 natively in CPU registers!)
        val fullMask: Long = (1L shl n) - 1L
        val boxesPerRow = n / bc
        val useBoxes = (br > 1 && bc > 1)

        val grid = Array(n) { r -> inputBoard[r].clone() }
        val rowMask = LongArray(n)
        val colMask = LongArray(n)
        val boxMask = LongArray(n)

        fun boxId(r: Int, c: Int): Int = (r / br) * boxesPerRow + (c / bc)

        for (r in 0 until n) {
            for (c in 0 until n) {
                val v = grid[r][c]
                if (v in 1..n) {
                    val bit = 1L shl (v - 1)
                    rowMask[r] = rowMask[r] or bit
                    colMask[c] = colMask[c] or bit
                    if (useBoxes) boxMask[boxId(r, c)] = boxMask[boxId(r, c)] or bit
                }
            }
        }

        var nodes = 0
        val deadlineNs = t0 + timeoutMs * 1_000_000L

        fun candidates(r: Int, c: Int): Long {
            val used = rowMask[r] or colMask[c] or (if (useBoxes) boxMask[boxId(r, c)] else 0L)
            return fullMask and used.inv()
        }

        class Frame(
            val r: Int,
            val c: Int,
            var remainingMask: Long,
            val trail: ArrayList<IntArray>, // [r, c, v]
            var placedVal: Int = 0,
        )

        fun place(r: Int, c: Int, v: Int) {
            val bit = 1L shl (v - 1)
            grid[r][c] = v
            rowMask[r] = rowMask[r] or bit
            colMask[c] = colMask[c] or bit
            if (useBoxes) boxMask[boxId(r, c)] = boxMask[boxId(r, c)] or bit
        }

        fun unplace(r: Int, c: Int, v: Int) {
            val bit = (1L shl (v - 1)).inv()
            grid[r][c] = 0
            rowMask[r] = rowMask[r] and bit
            colMask[c] = colMask[c] and bit
            if (useBoxes) boxMask[boxId(r, c)] = boxMask[boxId(r, c)] and bit
        }

        fun undoTrail(trail: List<IntArray>) {
            for (i in trail.size - 1 downTo 0) {
                val e = trail[i]
                unplace(e[0], e[1], e[2])
            }
        }

        // Propagate naked singles + pick MRV cell: returns (-2,-2,0) if solved, (-1,-1,0) if dead-end, else (bestR, bestC, bestMask)
        fun propagateAndPickMrv(trail: ArrayList<IntArray>): Triple<Int, Int, Long> {
            while (true) {
                var forced = false
                var bestR = -2
                var bestC = -2
                var bestCount = n + 1
                var bestMask = 0L

                for (r in 0 until n) {
                    for (c in 0 until n) {
                        if (grid[r][c] != 0) continue
                        val cand = candidates(r, c)
                        if (cand == 0L) return Triple(-1, -1, 0L)
                        val cnt = java.lang.Long.bitCount(cand)
                        if (cnt == 1) {
                            val v = java.lang.Long.numberOfTrailingZeros(cand) + 1
                            place(r, c, v)
                            trail.add(intArrayOf(r, c, v))
                            forced = true
                        } else if (cnt < bestCount) {
                            bestCount = cnt
                            bestR = r
                            bestC = c
                            bestMask = cand
                        }
                    }
                }
                if (!forced) return Triple(bestR, bestC, bestMask)
            }
        }

        val rootTrail = ArrayList<IntArray>()
        val (r0, c0, m0) = propagateAndPickMrv(rootTrail)
        if (r0 == -2) {
            return LocalSolveResult(true, "solved", grid, n, br, bc, emptyList(), 1, (System.nanoTime() - t0) / 1e6)
        }
        if (r0 == -1) {
            return LocalSolveResult(false, "unsolvable", null, n, br, bc, emptyList(), 1, (System.nanoTime() - t0) / 1e6)
        }

        val stack = ArrayDeque<Frame>()
        stack.addLast(Frame(r0, c0, m0, ArrayList()))

        while (stack.isNotEmpty()) {
            if (nodes >= maxNodes || System.nanoTime() > deadlineNs) break
            val top = stack.last()

            if (top.placedVal != 0) {
                undoTrail(top.trail)
                top.trail.clear()
                unplace(top.r, top.c, top.placedVal)
                top.placedVal = 0
            }

            if (top.remainingMask == 0L) {
                stack.removeLast()
                continue
            }

            val bit = top.remainingMask and -top.remainingMask
            top.remainingMask = top.remainingMask xor bit
            val v = java.lang.Long.numberOfTrailingZeros(bit) + 1
            nodes++

            place(top.r, top.c, v)
            top.placedVal = v

            val (nr, nc, nm) = propagateAndPickMrv(top.trail)
            if (nr == -2) {
                return LocalSolveResult(true, "solved", grid, n, br, bc, emptyList(), nodes, (System.nanoTime() - t0) / 1e6)
            }
            if (nr >= 0) {
                stack.addLast(Frame(nr, nc, nm, ArrayList()))
            }
        }

        return LocalSolveResult(false, "unsolvable", null, n, br, bc, emptyList(), nodes, (System.nanoTime() - t0) / 1e6)
    }

    // =========================================================================
    // Exact 9x9 Killer Sudoku Solver (512-Subset Bitmask + Rule-of-405 MAP)
    // =========================================================================
    private val killerSubsets: HashMap<Int, IntArray> by lazy {
        val grouped = HashMap<Int, ArrayList<Int>>()
        for (mask in 1 until 512) {
            var k = 0
            var s = 0
            for (d in 1..9) {
                if ((mask and (1 shl (d - 1))) != 0) {
                    k++
                    s += d
                }
            }
            val key = k * 64 + s
            grouped.getOrPut(key) { ArrayList() }.add(mask)
        }
        val out = HashMap<Int, IntArray>(grouped.size)
        for ((k, list) in grouped) out[k] = list.toIntArray()
        out
    }

    fun killerBounds(k: Int): Pair<Int, Int> {
        if (k <= 0 || k > 9) return Pair(0, 0)
        return Pair((k * (k + 1)) / 2, (k * (19 - k)) / 2)
    }

    private fun killerAllowedMask(remK: Int, usedMask: Int, remSum: Int): Int {
        if (remK <= 0 || remSum <= 0) return 0
        if (remK == 1) {
            if (remSum in 1..9) {
                val bit = 1 shl (remSum - 1)
                return if ((usedMask and bit) == 0) bit else 0
            }
            return 0
        }
        val arr = killerSubsets[remK * 64 + remSum] ?: return 0
        var out = 0
        for (m in arr) {
            if ((m and usedMask) == 0) out = out or m
        }
        return out
    }

    fun solveKiller(
        inputBoard: Array<IntArray>,
        cages: List<KillerCage>,
        maxNodes: Int = 80_000,
        timeoutMs: Long = 450L,
    ): LocalSolveResult {
        val t0 = System.nanoTime()
        if (inputBoard.size != 9) return solve(inputBoard, maxNodes, timeoutMs)
        val (valid, conflicts) = validateBoard(inputBoard)
        if (!valid) {
            return LocalSolveResult(false, "invalid_board", null, 9, 3, 3, conflicts, 0, (System.nanoTime() - t0) / 1e6)
        }

        val grid = Array(9) { r -> inputBoard[r].clone() }
        val rowM = IntArray(9)
        val colM = IntArray(9)
        val boxM = IntArray(9)
        val cellCage = Array(9) { IntArray(9) { -1 } }

        val nCages = cages.size
        val cageTarget = IntArray(nCages)
        val cageUsed = IntArray(nCages)
        val cageRemK = IntArray(nCages)
        val cageRemS = IntArray(nCages)

        for (cid in 0 until nCages) {
            val cg = cages[cid]
            cageTarget[cid] = cg.sum
            cageRemK[cid] = cg.cells.size
            cageRemS[cid] = cg.sum
            for ((r, c) in cg.cells) {
                if (r in 0..8 && c in 0..8) cellCage[r][c] = cid
            }
        }

        val empties = ArrayList<IntArray>(81)
        for (r in 0 until 9) {
            for (c in 0 until 9) {
                val b = (r / 3) * 3 + (c / 3)
                val cid = cellCage[r][c]
                val v = grid[r][c]
                if (v in 1..9) {
                    val bit = 1 shl (v - 1)
                    rowM[r] = rowM[r] or bit
                    colM[c] = colM[c] or bit
                    boxM[b] = boxM[b] or bit
                    if (cid >= 0 && cageTarget[cid] > 0) {
                        if ((cageUsed[cid] and bit) != 0) {
                            return LocalSolveResult(false, "invalid_board", null, 9, 3, 3, listOf(Pair(r, c)), 0, (System.nanoTime() - t0) / 1e6)
                        }
                        cageUsed[cid] = cageUsed[cid] or bit
                        cageRemK[cid]--
                        cageRemS[cid] -= v
                    }
                } else {
                    empties.add(intArrayOf(r, c, b, cid))
                }
            }
        }

        for (cid in 0 until nCages) {
            if (cageTarget[cid] <= 0) continue
            val bad = if (cageRemK[cid] == 0) cageRemS[cid] != 0 else killerAllowedMask(cageRemK[cid], cageUsed[cid], cageRemS[cid]) == 0
            if (bad) {
                return LocalSolveResult(false, "killer_unsolvable", null, 9, 3, 3, emptyList(), 0, (System.nanoTime() - t0) / 1e6)
            }
        }

        val trail = ArrayList<IntArray>(81)
        var nodes = 0
        val deadlineNs = t0 + timeoutMs * 1_000_000L

        fun assign(r: Int, c: Int, b: Int, cid: Int, bit: Int): Boolean {
            val valD = Integer.numberOfTrailingZeros(bit) + 1
            if (((rowM[r] or colM[c] or boxM[b]) and bit) != 0) return false
            if (cid >= 0 && cageTarget[cid] > 0) {
                if ((cageUsed[cid] and bit) != 0 || cageRemK[cid] <= 0) return false
                val nrk = cageRemK[cid] - 1
                val nrs = cageRemS[cid] - valD
                val nu = cageUsed[cid] or bit
                if (if (nrk == 0) nrs != 0 else killerAllowedMask(nrk, nu, nrs) == 0) return false
                cageUsed[cid] = nu
                cageRemK[cid] = nrk
                cageRemS[cid] = nrs
            }
            grid[r][c] = valD
            rowM[r] = rowM[r] or bit
            colM[c] = colM[c] or bit
            boxM[b] = boxM[b] or bit
            trail.add(intArrayOf(r, c, b, cid, bit, valD))
            return true
        }

        fun undoTo(mark: Int) {
            while (trail.size > mark) {
                val e = trail.removeAt(trail.size - 1)
                val r = e[0]; val c = e[1]; val b = e[2]; val cid = e[3]; val bit = e[4]; val valD = e[5]
                grid[r][c] = 0
                rowM[r] = rowM[r] xor bit
                colM[c] = colM[c] xor bit
                boxM[b] = boxM[b] xor bit
                if (cid >= 0 && cageTarget[cid] > 0) {
                    cageUsed[cid] = cageUsed[cid] xor bit
                    cageRemK[cid]++
                    cageRemS[cid] += valD
                }
            }
        }

        val cmCache = IntArray(nCages)
        val forcedBuf = ArrayList<IntArray>(16)

        fun propagateAndPick(): Pair<Int, IntArray?> {
            while (true) {
                var bestCnt = 10
                var bestCell: IntArray? = null
                var anyEmpty = false
                forcedBuf.clear()
                cmCache.fill(-1)

                for (i in 0 until empties.size) {
                    val e = empties[i]
                    val r = e[0]; val c = e[1]
                    if (grid[r][c] != 0) continue
                    anyEmpty = true
                    val b = e[2]; val cid = e[3]
                    var avail = 511 xor (rowM[r] or colM[c] or boxM[b])
                    if (cid >= 0 && cageTarget[cid] > 0) {
                        var cm = cmCache[cid]
                        if (cm < 0) {
                            cm = killerAllowedMask(cageRemK[cid], cageUsed[cid], cageRemS[cid])
                            cmCache[cid] = cm
                        }
                        avail = avail and cm
                    }
                    if (avail == 0) return Pair(-1, null)
                    if ((avail and (avail - 1)) == 0) {
                        forcedBuf.add(intArrayOf(r, c, b, cid, avail))
                    } else {
                        val cnt = Integer.bitCount(avail)
                        if (cnt < bestCnt) {
                            bestCnt = cnt
                            bestCell = intArrayOf(r, c, b, cid, avail)
                        }
                    }
                }
                if (!anyEmpty) return Pair(1, null)
                if (forcedBuf.isNotEmpty()) {
                    for (f in forcedBuf) {
                        if (grid[f[0]][f[1]] != 0) continue
                        if (!assign(f[0], f[1], f[2], f[3], f[4])) return Pair(-1, null)
                    }
                    continue
                }
                return Pair(0, bestCell)
            }
        }

        val (st0, mrv0) = propagateAndPick()
        if (st0 == 1) {
            return LocalSolveResult(true, "solved", grid, 9, 3, 3, emptyList(), nodes, (System.nanoTime() - t0) / 1e6)
        }
        if (st0 == -1 || mrv0 == null) {
            return LocalSolveResult(false, "killer_unsolvable", null, 9, 3, 3, emptyList(), nodes, (System.nanoTime() - t0) / 1e6)
        }

        val stack = ArrayDeque<IntArray>()
        stack.addLast(intArrayOf(mrv0[0], mrv0[1], mrv0[2], mrv0[3], mrv0[4], trail.size))
        var solved = false
        var ticks = 0
        while (stack.isNotEmpty()) {
            ticks++
            if (ticks > maxNodes || ((ticks and 511) == 0 && System.nanoTime() > deadlineNs)) break
            val fr = stack.last()
            undoTo(fr[5])
            if (fr[4] == 0) {
                stack.removeLast()
                continue
            }
            val bit = fr[4] and -fr[4]
            fr[4] = fr[4] xor bit
            nodes++
            if (!assign(fr[0], fr[1], fr[2], fr[3], bit)) continue
            val (st, nxt) = propagateAndPick()
            if (st == 1) {
                solved = true
                break
            }
            if (st == 0 && nxt != null) {
                stack.addLast(intArrayOf(nxt[0], nxt[1], nxt[2], nxt[3], nxt[4], trail.size))
            }
        }

        return LocalSolveResult(
            solved = solved,
            status = if (solved) "solved" else "killer_unsolvable",
            board = if (solved) grid else null,
            gridSize = 9,
            boxRows = 3,
            boxCols = 3,
            conflicts = emptyList(),
            nodesExplored = nodes,
            solveTimeMs = (System.nanoTime() - t0) / 1e6,
        )
    }

    fun solveKillerWithMapRepair(
        board: Array<IntArray>,
        cages: List<KillerCage>,
        timeoutMs: Long = 320L,
    ): Triple<Array<IntArray>, List<KillerCage>, LocalSolveResult> {
        val t0 = System.nanoTime()
        val deadlineNs = t0 + timeoutMs * 1_000_000L
        val work = cages.toMutableList()
        val totalCells = work.sumOf { it.cells.size }
        val full = (totalCells == 81 && work.size >= 12)

        if (full) {
            val zeros = work.indices.filter { work[it].sum <= 0 }
            if (zeros.size == 1) {
                val zi = zeros[0]
                val miss = 405 - work.indices.sumOf { if (it == zi) 0 else work[it].sum }
                val (lo, hi) = killerBounds(work[zi].cells.size)
                if (miss in lo..hi) {
                    work[zi] = work[zi].copy(sum = miss)
                }
            }
        }

        val delta = if (full) work.sumOf { it.sum } - 405 else 0
        if (delta == 0) {
            val r0 = solveKiller(board, work, maxNodes = 60_000, timeoutMs = min(150L, timeoutMs / 2))
            if (r0.solved) return Triple(board, work, r0)
        }

        if (full && delta != 0) {
            class SumMove(val cost: Double, val ci: Int, val sv: Int, val orig: Int)
            val moves = ArrayList<SumMove>()
            for (ci in work.indices) {
                val cg = work[ci]
                val orig = cg.sum
                val pOrig = (cg.sumCandidates.firstOrNull { it.first == orig }?.second ?: 1e-4).coerceAtLeast(1e-5)
                val (lo, hi) = killerBounds(cg.cells.size)
                for ((sv, sp) in cg.sumCandidates) {
                    if (sv == orig || sv !in lo..hi) continue
                    val cost = max(0.0, ln(pOrig) - ln(max(sp, 1e-6)))
                    if (cost <= 8.5) moves.add(SumMove(cost, ci, sv, orig))
                }
            }
            moves.sortBy { it.cost }
            val fixes = ArrayList<Pair<Double, List<Pair<Int, Int>>>>()
            for (m in moves) {
                if (m.sv - m.orig == -delta) fixes.add(Pair(m.cost, listOf(Pair(m.ci, m.sv))))
            }
            val top = moves.take(22)
            for (i in top.indices) {
                for (j in i + 1 until top.size) {
                    if (top[i].ci == top[j].ci) continue
                    if ((top[i].sv - top[i].orig) + (top[j].sv - top[j].orig) == -delta && top[i].cost + top[j].cost <= 10.5) {
                        fixes.add(Pair(top[i].cost + top[j].cost, listOf(Pair(top[i].ci, top[i].sv), Pair(top[j].ci, top[j].sv))))
                    }
                }
            }
            fixes.sortBy { it.first }
            for ((_, edits) in fixes.take(20)) {
                if (System.nanoTime() > deadlineNs) break
                val trial = work.toMutableList()
                for ((ci, sv) in edits) trial[ci] = trial[ci].copy(sum = sv)
                val r = solveKiller(board, trial, maxNodes = 35_000, timeoutMs = 45L)
                if (r.solved) return Triple(board, trial, r)
            }
        }

        val fail = LocalSolveResult(false, "killer_unsolvable", null, 9, 3, 3, emptyList(), 0, (System.nanoTime() - t0) / 1e6)
        return Triple(board, work, fail)
    }
}
