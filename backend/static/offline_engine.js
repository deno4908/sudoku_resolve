/**
 * 100% Client-Side Offline Sudoku Vision + v3 Deep Ensemble (ONNX Runtime Web) + Solver Engine.
 * Works completely offline on mobile (Android Chrome / iOS Safari) & desktop once cached by sw.js:
 *  - Pure JS Iterative Bitmask + MRV Backtracking Solver (3x3 .. 25x25, < 2 ms)
 *  - Integral-Image Adaptive Board Detection + 4-Corner Homography Warp
 *  - Exact CIE-Lab Delta-E + Otsu + Connected Components + Image Moments 48x48 Extraction
 *  - ONNX Runtime Web WASM Inference running unified v3 Deep Ensemble (/static/models/sudoku_v3.onnx)
 */
(() => {
  const MODEL_URL = "/static/models/sudoku_v3.onnx?v=14";
  const PATCH_SIZE = 48;
  const NOISE_CLASS = 10;

  let ortSessionPromise = null;

  function inferBoxDims(n) {
    const r0 = Math.floor(Math.sqrt(n));
    for (let r = r0; r >= 1; r--) {
      if (n % r === 0) return [r, n / r];
    }
    return [1, n];
  }

  // =========================================================================
  // 1. Pure JS Iterative Bitmask + Naked Singles + MRV Backtracking Solver
  // =========================================================================
  function validateBoard(board) {
    const n = board.length;
    if (n < 2 || n > 30 || board.some((r) => r.length !== n)) return [false, []];
    const [br, bc] = inferBoxDims(n);
    const conflictMap = new Map();
    const mark = (r, c) => conflictMap.set(`${r},${c}`, [r, c]);

    for (let r = 0; r < n; r++) {
      const seen = new Map();
      for (let c = 0; c < n; c++) {
        const v = board[r][c];
        if (v === 0) continue;
        if (v < 1 || v > n) { mark(r, c); continue; }
        if (!seen.has(v)) seen.set(v, []);
        seen.get(v).push([r, c]);
      }
      seen.forEach((arr) => { if (arr.length > 1) arr.forEach(([rr, cc]) => mark(rr, cc)); });
    }
    for (let c = 0; c < n; c++) {
      const seen = new Map();
      for (let r = 0; r < n; r++) {
        const v = board[r][c];
        if (v >= 1 && v <= n) {
          if (!seen.has(v)) seen.set(v, []);
          seen.get(v).push([r, c]);
        }
      }
      seen.forEach((arr) => { if (arr.length > 1) arr.forEach(([rr, cc]) => mark(rr, cc)); });
    }
    if (br > 1 && bc > 1) {
      for (let r0 = 0; r0 < n; r0 += br) {
        for (let c0 = 0; c0 < n; c0 += bc) {
          const seen = new Map();
          for (let r = r0; r < r0 + br; r++) {
            for (let c = c0; c < c0 + bc; c++) {
              const v = board[r][c];
              if (v >= 1 && v <= n) {
                if (!seen.has(v)) seen.set(v, []);
                seen.get(v).push([r, c]);
              }
            }
          }
          seen.forEach((arr) => { if (arr.length > 1) arr.forEach(([rr, cc]) => mark(rr, cc)); });
        }
      }
    }
    return [conflictMap.size === 0, Array.from(conflictMap.values())];
  }

  function bitCount(x) {
    let c = 0;
    while (x) { x &= x - 1; c++; }
    return c;
  }

  function lowestBitIndex(x) {
    return Math.clz32(x & -x) ^ 31;
  }

  // =========================================================================
  // 1B. Pure JS Exact Killer Sudoku Solver (512-Subset Table + Rule-of-405 MAP)
  // =========================================================================
  const KILLER_SUBSETS = (() => {
    const tbl = new Map();
    for (let mask = 1; mask < 512; mask++) {
      let k = 0, s = 0;
      for (let d = 1; d <= 9; d++) {
        if (mask & (1 << (d - 1))) { k++; s += d; }
      }
      const key = k * 64 + s;
      if (!tbl.has(key)) tbl.set(key, []);
      tbl.get(key).push(mask);
    }
    return tbl;
  })();

  function killerBounds(k) {
    if (k <= 0 || k > 9) return [0, 0];
    return [(k * (k + 1)) >> 1, (k * (19 - k)) >> 1];
  }

  function killerAllowedMask(remK, usedMask, remSum) {
    if (remK <= 0 || remSum <= 0) return 0;
    if (remK === 1) {
      if (remSum >= 1 && remSum <= 9) {
        const bit = 1 << (remSum - 1);
        return (usedMask & bit) ? 0 : bit;
      }
      return 0;
    }
    const list = KILLER_SUBSETS.get(remK * 64 + remSum);
    if (!list) return 0;
    let out = 0;
    for (let i = 0; i < list.length; i++) {
      if ((list[i] & usedMask) === 0) out |= list[i];
    }
    return out;
  }

  function solveKillerBoardLocal(inputBoard, cages, maxNodes = 80000, timeoutMs = 450) {
    const t0 = performance.now();
    const [ok, conflicts] = validateBoard(inputBoard);
    if (!ok) {
      return { status: "invalid_board", grid_size: 9, box_rows: 3, box_cols: 3, detected_board: inputBoard.map((r) => r.slice()), solved_board: null, conflicts, nodes_explored: 0, solve_time_ms: performance.now() - t0 };
    }
    const grid = inputBoard.map((r) => r.slice());
    const rowM = new Int32Array(9), colM = new Int32Array(9), boxM = new Int32Array(9);
    const cellCage = Array.from({ length: 9 }, () => new Int32Array(9).fill(-1));
    const nCages = cages.length;
    const cageTarget = new Int32Array(nCages);
    const cageUsed = new Int32Array(nCages);
    const cageRemK = new Int32Array(nCages);
    const cageRemS = new Int32Array(nCages);

    for (let cid = 0; cid < nCages; cid++) {
      const cells = cages[cid].cells || [];
      const sum = cages[cid].sum | 0;
      cageTarget[cid] = sum;
      cageRemK[cid] = cells.length;
      cageRemS[cid] = sum;
      for (const [r, c] of cells) cellCage[r][c] = cid;
    }

    const empties = [];
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        const b = Math.floor(r / 3) * 3 + Math.floor(c / 3);
        const cid = cellCage[r][c];
        const v = grid[r][c];
        if (v > 0) {
          const bit = 1 << (v - 1);
          rowM[r] |= bit; colM[c] |= bit; boxM[b] |= bit;
          if (cid >= 0 && cageTarget[cid] > 0) {
            if (cageUsed[cid] & bit) {
              return { status: "invalid_board", grid_size: 9, box_rows: 3, box_cols: 3, detected_board: inputBoard.map((x) => x.slice()), solved_board: null, conflicts: [[r, c]], nodes_explored: 0, solve_time_ms: performance.now() - t0 };
            }
            cageUsed[cid] |= bit; cageRemK[cid]--; cageRemS[cid] -= v;
          }
        } else {
          empties.push([r, c, b, cid]);
        }
      }
    }
    for (let cid = 0; cid < nCages; cid++) {
      if (cageTarget[cid] <= 0) continue;
      if (cageRemK[cid] === 0 ? cageRemS[cid] !== 0 : killerAllowedMask(cageRemK[cid], cageUsed[cid], cageRemS[cid]) === 0) {
        return { status: "killer_unsolvable", grid_size: 9, box_rows: 3, box_cols: 3, detected_board: inputBoard.map((x) => x.slice()), solved_board: null, conflicts: [], nodes_explored: 0, solve_time_ms: performance.now() - t0 };
      }
    }

    const trail = [];
    let nodes = 0;
    const deadline = t0 + timeoutMs;

    function assign(r, c, b, cid, bit) {
      const val = lowestBitIndex(bit) + 1;
      if ((rowM[r] | colM[c] | boxM[b]) & bit) return false;
      if (cid >= 0 && cageTarget[cid] > 0) {
        if ((cageUsed[cid] & bit) || cageRemK[cid] <= 0) return false;
        const nrk = cageRemK[cid] - 1, nrs = cageRemS[cid] - val, nu = cageUsed[cid] | bit;
        if (nrk === 0 ? nrs !== 0 : killerAllowedMask(nrk, nu, nrs) === 0) return false;
        cageUsed[cid] = nu; cageRemK[cid] = nrk; cageRemS[cid] = nrs;
      }
      grid[r][c] = val; rowM[r] |= bit; colM[c] |= bit; boxM[b] |= bit;
      trail.push([r, c, b, cid, bit, val]);
      return true;
    }

    function undoTo(mark) {
      while (trail.length > mark) {
        const [r, c, b, cid, bit, val] = trail.pop();
        grid[r][c] = 0; rowM[r] ^= bit; colM[c] ^= bit; boxM[b] ^= bit;
        if (cid >= 0 && cageTarget[cid] > 0) {
          cageUsed[cid] ^= bit; cageRemK[cid]++; cageRemS[cid] += val;
        }
      }
    }

    function propagateAndPick() {
      while (true) {
        let bestCnt = 10, bestCell = null, anyEmpty = false;
        const forced = [];
        const cmCache = new Int32Array(nCages).fill(-1);
        for (let i = 0; i < empties.length; i++) {
          const [r, c, b, cid] = empties[i];
          if (grid[r][c] !== 0) continue;
          anyEmpty = true;
          let avail = 511 ^ (rowM[r] | colM[c] | boxM[b]);
          if (cid >= 0 && cageTarget[cid] > 0) {
            let cm = cmCache[cid];
            if (cm < 0) { cm = killerAllowedMask(cageRemK[cid], cageUsed[cid], cageRemS[cid]); cmCache[cid] = cm; }
            avail &= cm;
          }
          if (avail === 0) return [-1, null];
          if ((avail & (avail - 1)) === 0) forced.push([r, c, b, cid, avail]);
          else {
            const cnt = bitCount(avail);
            if (cnt < bestCnt) { bestCnt = cnt; bestCell = [r, c, b, cid, avail]; }
          }
        }
        if (!anyEmpty) return [1, null];
        if (forced.length > 0) {
          for (const [r, c, b, cid, bit] of forced) {
            if (grid[r][c] !== 0) continue;
            if (!assign(r, c, b, cid, bit)) return [-1, null];
          }
          continue;
        }
        return [0, bestCell];
      }
    }

    const [st0, mrv0] = propagateAndPick();
    if (st0 === 1) return { status: "solved", grid_size: 9, box_rows: 3, box_cols: 3, detected_board: inputBoard.map((x) => x.slice()), solved_board: grid, conflicts: [], nodes_explored: nodes, solve_time_ms: performance.now() - t0 };
    if (st0 === -1 || !mrv0) return { status: "killer_unsolvable", grid_size: 9, box_rows: 3, box_cols: 3, detected_board: inputBoard.map((x) => x.slice()), solved_board: null, conflicts: [], nodes_explored: nodes, solve_time_ms: performance.now() - t0 };

    const stack = [[mrv0[0], mrv0[1], mrv0[2], mrv0[3], mrv0[4], trail.length]];
    let solved = false, ticks = 0;
    while (stack.length > 0) {
      if (++ticks > maxNodes || ((ticks & 511) === 0 && performance.now() > deadline)) break;
      const fr = stack[stack.length - 1];
      undoTo(fr[5]);
      if (fr[4] === 0) { stack.pop(); continue; }
      const bit = fr[4] & -fr[4];
      fr[4] ^= bit;
      nodes++;
      if (!assign(fr[0], fr[1], fr[2], fr[3], bit)) continue;
      const [st, nxt] = propagateAndPick();
      if (st === 1) { solved = true; break; }
      if (st === 0 && nxt) stack.push([nxt[0], nxt[1], nxt[2], nxt[3], nxt[4], trail.length]);
    }
    return { status: solved ? "solved" : "killer_unsolvable", grid_size: 9, box_rows: 3, box_cols: 3, detected_board: inputBoard.map((x) => x.slice()), solved_board: solved ? grid : null, conflicts: [], nodes_explored: nodes, solve_time_ms: performance.now() - t0 };
  }

  function solveKillerWithMapLocal(board, cages, timeoutMs = 260) {
    const t0 = performance.now();
    const work = cages.map((c) => ({ ...c }));
    const totalCells = work.reduce((a, c) => a + (c.cells ? c.cells.length : 0), 0);
    const full = totalCells === 81 && work.length >= 12;
    if (full) {
      const zeros = work.map((c, i) => (c.sum <= 0 ? i : -1)).filter((i) => i >= 0);
      if (zeros.length === 1) {
        const zi = zeros[0];
        const miss = 405 - work.reduce((a, c, i) => a + (i === zi ? 0 : c.sum), 0);
        const [lo, hi] = killerBounds(work[zi].cells.length);
        if (miss >= lo && miss <= hi) work[zi].sum = miss;
      }
    }
    const delta = full ? work.reduce((a, c) => a + c.sum, 0) - 405 : 0;
    if (delta === 0) {
      const r0 = solveKillerBoardLocal(board, work, 60000, Math.min(130, timeoutMs * 0.5));
      if (r0.status === "solved") return { board, cages: work, result: r0 };
    }
    if (full && delta !== 0) {
      const moves = [];
      for (let ci = 0; ci < work.length; ci++) {
        const orig = work[ci].sum;
        const cands = work[ci].sum_candidates || [];
        const pOrig = Math.max(1e-5, (cands.find((x) => x[0] === orig) || [0, 1e-4])[1]);
        const [lo, hi] = killerBounds(work[ci].cells.length);
        for (const [sv, sp] of cands) {
          if (sv === orig || sv < lo || sv > hi) continue;
          const cost = Math.max(0, Math.log(pOrig) - Math.log(Math.max(sp, 1e-6)));
          if (cost <= 8.5) moves.push([cost, ci, sv, orig]);
        }
      }
      moves.sort((a, b) => a[0] - b[0]);
      const fixes = [];
      for (const [cost, ci, sv, orig] of moves) {
        if (sv - orig === -delta) fixes.push([cost, [[ci, sv]]]);
      }
      const top = moves.slice(0, 22);
      for (let i = 0; i < top.length; i++) {
        for (let j = i + 1; j < top.length; j++) {
          if (top[i][1] === top[j][1]) continue;
          if ((top[i][2] - top[i][3]) + (top[j][2] - top[j][3]) === -delta && top[i][0] + top[j][0] <= 10.5) {
            fixes.push([top[i][0] + top[j][0], [[top[i][1], top[i][2]], [top[j][1], top[j][2]]]]);
          }
        }
      }
      fixes.sort((a, b) => a[0] - b[0]);
      for (const [, edits] of fixes.slice(0, 20)) {
        if (performance.now() - t0 > timeoutMs) break;
        const trial = work.map((c) => ({ ...c }));
        for (const [ci, sv] of edits) trial[ci].sum = sv;
        const r = solveKillerBoardLocal(board, trial, 35000, 45);
        if (r.status === "solved") return { board, cages: trial, result: r };
      }
    }
    return { board, cages: work, result: { status: "killer_unsolvable", grid_size: 9, box_rows: 3, box_cols: 3, detected_board: board.map((x) => x.slice()), solved_board: null, conflicts: [], nodes_explored: 0, solve_time_ms: performance.now() - t0 } };
  }

  async function detectKillerCagesOffline(warpedImgData, darkMode, detectedBoard) {
    const W = warpedImgData.width, H = warpedImgData.height;
    const S = W / 9;
    const gray = new Float32Array(W * H);
    const d = warpedImgData.data;
    for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
      gray[i] = 0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2];
    }
    // Fast 1D box blur integral for local ink darkness
    const dark = new Float32Array(W * H);
    const rad = Math.max(5, Math.round(S * 0.12));
    const integ = new Float64Array((W + 1) * (H + 1));
    for (let y = 0; y < H; y++) {
      let rs = 0;
      const rOff = (y + 1) * (W + 1), pOff = y * (W + 1);
      for (let x = 0; x < W; x++) {
        rs += gray[y * W + x];
        integ[rOff + x + 1] = integ[pOff + x + 1] + rs;
      }
    }
    for (let y = 0; y < H; y++) {
      const y1 = Math.max(0, y - rad), y2 = Math.min(H - 1, y + rad);
      for (let x = 0; x < W; x++) {
        const x1 = Math.max(0, x - rad), x2 = Math.min(W - 1, x + rad);
        const area = (y2 - y1 + 1) * (x2 - x1 + 1);
        const mean = (integ[(y2 + 1) * (W + 1) + (x2 + 1)] - integ[y1 * (W + 1) + (x2 + 1)] - integ[(y2 + 1) * (W + 1) + x1] + integ[y1 * (W + 1) + x1]) / area;
        const val = darkMode ? (gray[y * W + x] - mean) : (mean - gray[y * W + x]);
        dark[y * W + x] = val > 0 ? val : 0;
      }
    }

    function dualWall(vertical, r, c) {
      const win = Math.max(8, Math.round(S * 0.19));
      const minSep = Math.max(4, Math.round(S * 0.075));
      const maxSep = Math.max(minSep + 3, Math.round(S * 0.21));
      const prof = [];
      if (vertical) {
        const x0 = Math.round((c + 1) * S);
        const y1 = Math.round(r * S + S * 0.32), y2 = Math.round(r * S + S * 0.86);
        const xs = Math.max(0, x0 - win), xe = Math.min(W - 1, x0 + win);
        for (let x = xs; x <= xe; x++) {
          const vals = [];
          for (let y = y1; y < y2; y++) vals.push(dark[y * W + x]);
          vals.sort((a, b) => a - b);
          prof.push(vals[Math.floor(vals.length * 0.75)] || 0);
        }
      } else {
        const y0 = Math.round((r + 1) * S);
        const x1 = Math.round(c * S + S * 0.42), x2 = Math.round(c * S + S * 0.88);
        const ys = Math.max(0, y0 - win), ye = Math.min(H - 1, y0 + win);
        for (let y = ys; y <= ye; y++) {
          const vals = [];
          for (let x = x1; x < x2; x++) vals.push(dark[y * W + x]);
          vals.sort((a, b) => a - b);
          prof.push(vals[Math.floor(vals.length * 0.75)] || 0);
        }
      }
      let best = 0;
      for (let i = 0; i < prof.length - minSep; i++) {
        if (prof[i] < 13) continue;
        const hi = Math.min(prof.length, i + maxSep + 1);
        for (let j = i + minSep; j < hi; j++) {
          if (prof[j] < 13) continue;
          const pMin = Math.min(prof[i], prof[j]);
          if (pMin <= best) continue;
          let midMin = 1e9;
          for (let k = i + 1; k < j; k++) if (prof[k] < midMin) midMin = prof[k];
          if (midMin < pMin * 0.68 && pMin - midMin > best) best = pMin - midMin;
        }
      }
      return best;
    }

    const vSc = Array.from({ length: 9 }, () => new Float32Array(8));
    const hSc = Array.from({ length: 8 }, () => new Float32Array(9));
    const allSc = [];
    for (let r = 0; r < 9; r++) for (let c = 0; c < 8; c++) { const s = dualWall(true, r, c); vSc[r][c] = s; allSc.push(s); }
    for (let r = 0; r < 8; r++) for (let c = 0; c < 9; c++) { const s = dualWall(false, r, c); hSc[r][c] = s; allSc.push(s); }
    allSc.sort((a, b) => a - b);
    const p85 = allSc[Math.floor(allSc.length * 0.85)] || 0;
    if (p85 < 16) return { isKiller: false, cages: [] };

    const th = Math.max(14, Math.min(28, p85 * 0.26));
    let wallCnt = 0;
    const vW = vSc.map((row) => Array.from(row, (v) => { if (v >= th) wallCnt++; return v >= th; }));
    const hW = hSc.map((row) => Array.from(row, (v) => { if (v >= th) wallCnt++; return v >= th; }));
    if (wallCnt < 36) return { isKiller: false, cages: [] };

    const vis = Array.from({ length: 9 }, () => Array(9).fill(false));
    const groups = [];
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        if (vis[r][c]) continue;
        const q = [[r, c]]; vis[r][c] = true; const cells = [];
        while (q.length) {
          const [cr, cc] = q.shift(); cells.push([cr, cc]);
          if (cc + 1 < 9 && !vW[cr][cc] && !vis[cr][cc + 1]) { vis[cr][cc + 1] = true; q.push([cr, cc + 1]); }
          if (cc - 1 >= 0 && !vW[cr][cc - 1] && !vis[cr][cc - 1]) { vis[cr][cc - 1] = true; q.push([cr, cc - 1]); }
          if (cr + 1 < 9 && !hW[cr][cc] && !vis[cr + 1][cc]) { vis[cr + 1][cc] = true; q.push([cr + 1, cc]); }
          if (cr - 1 >= 0 && !hW[cr - 1][cc] && !vis[cr - 1][cc]) { vis[cr - 1][cc] = true; q.push([cr - 1, cc]); }
        }
        cells.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
        groups.push(cells);
      }
    }
    if (groups.length < 12 || groups.length > 68 || groups.some((g) => g.length > 9)) return { isKiller: false, cages: [] };

    // Extract tiny top-left corner digits for each cage anchor cell
    const patches = [];
    const spans = [];
    let nonEmpty = 0;
    for (const cells of groups) {
      const [ar, ac] = cells[0];
      const x1 = Math.max(0, Math.round(ac * S + (ac === 0 ? 1 : S * 0.025)));
      const x2 = Math.min(W, Math.round(ac * S + S * 0.45));
      const y1 = Math.max(0, Math.round(ar * S + (ar === 0 ? 1 : S * 0.025)));
      const y2 = Math.min(H, Math.round(ar * S + S * 0.33));
      const rw = x2 - x1, rh = y2 - y1;
      const sIdx = patches.length;
      if (rw >= 6 && rh >= 6) {
        let mx = 0;
        for (let y = y1; y < y2; y++) for (let x = x1; x < x2; x++) if (dark[y * W + x] > mx) mx = dark[y * W + x];
        if (mx >= 16) {
          const bw = new Uint8Array(rw * rh);
          for (let y = 0; y < rh; y++) for (let x = 0; x < rw; x++) bw[y * rw + x] = (dark[(y1 + y) * W + (x1 + x)] / mx) >= 0.37 ? 1 : 0;
          const lbl = new Int32Array(rw * rh);
          const comps = [];
          let curL = 0;
          for (let y = 0; y < rh; y++) {
            for (let x = 0; x < rw; x++) {
              if (!bw[y * rw + x] || lbl[y * rw + x]) continue;
              curL++;
              const qq = [[x, y]]; lbl[y * rw + x] = curL;
              let minX = x, maxX = x, minY = y, maxY = y, area = 0;
              while (qq.length) {
                const [cx, cy] = qq.pop(); area++;
                if (cx < minX) minX = cx; if (cx > maxX) maxX = cx;
                if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
                for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
                  const nx = cx + dx, ny = cy + dy;
                  if (nx >= 0 && nx < rw && ny >= 0 && ny < rh && bw[ny * rw + nx] && !lbl[ny * rw + nx]) {
                    lbl[ny * rw + nx] = curL; qq.push([nx, ny]);
                  }
                }
              }
              const cw = maxX - minX + 1, ch = maxY - minY + 1;
              if (ch >= Math.max(5, rh * 0.22) && ch <= rh * 0.80 && cw <= rw * 0.62 && area >= 7 && cw <= ch * 1.65 && minX <= rw * 0.68 && minY <= rh * 0.58) {
                comps.push([minX, minY, cw, ch, curL]);
              }
            }
          }
          comps.sort((a, b) => a[0] - b[0]);
          const kept = comps.length ? [comps[0]] : [];
          if (comps.length >= 2 && cells.length > 1) {
            for (let i = 1; i < comps.length && kept.length < 2; i++) {
              const pr = kept[kept.length - 1];
              if (Math.abs(comps[i][1] - pr[1]) <= Math.max(4, pr[3] * 0.45) && comps[i][0] - (pr[0] + pr[2]) <= Math.max(7, pr[3] * 0.65)) kept.push(comps[i]);
            }
          }
          if (kept.length) nonEmpty++;
          for (const [cx, cy, cw, ch, lid] of kept) {
            const crop = new Float32Array(cw * ch);
            for (let yy = 0; yy < ch; yy++) for (let xx = 0; xx < cw; xx++) {
              if (lbl[(cy + yy) * rw + (cx + xx)] === lid) crop[yy * cw + xx] = Math.min(1, dark[(y1 + cy + yy) * W + (x1 + cx + xx)] / mx);
            }
            patches.push(centerPatch48(crop, cw, ch));
          }
        }
      }
      spans.push([sIdx, patches.length]);
    }
    if (nonEmpty < Math.max(8, Math.floor(groups.length * 0.55))) return { isKiller: false, cages: [] };

    const { probsList } = await runOnnxBatch(patches, true);
    const cages = [];
    for (let i = 0; i < groups.length; i++) {
      const cells = groups[i];
      const [sIdx, eIdx] = spans[i];
      const [lo, hi] = killerBounds(cells.length);
      const cands = [];
      if (eIdx - sIdx === 1) {
        const p0 = probsList[sIdx];
        for (let dig = 1; dig <= 9; dig++) if (dig >= lo && dig <= hi) cands.push([dig, p0[dig]]);
      } else if (eIdx - sIdx >= 2) {
        const p0 = probsList[sIdx], p1 = probsList[sIdx + 1];
        for (let d1 = 1; d1 <= 4; d1++) for (let d2 = 0; d2 <= 9; d2++) {
          const v = d1 * 10 + d2;
          if (v >= lo && v <= hi) cands.push([v, p0[d1] * p1[d2]]);
        }
      }
      cands.sort((a, b) => b[1] - a[1]);
      cages.push({
        cells,
        sum: cands.length ? cands[0][0] : 0,
        sum_candidates: cands.slice(0, 8),
      });
    }
    return { isKiller: true, cages };
  }

  function centerPatch48(crop, cw, ch) {
    const out = new Float32Array(PATCH_SIZE * PATCH_SIZE);
    const inner = 36;
    const scale = inner / Math.max(cw, ch, 1);
    const nw = Math.max(1, Math.round(cw * scale)), nh = Math.max(1, Math.round(ch * scale));
    const ox = Math.floor((PATCH_SIZE - nw) / 2), oy = Math.floor((PATCH_SIZE - nh) / 2);
    for (let y = 0; y < nh; y++) {
      const sy = Math.min(ch - 1, Math.floor(y / scale));
      for (let x = 0; x < nw; x++) {
        const sx = Math.min(cw - 1, Math.floor(x / scale));
        out[(oy + y) * PATCH_SIZE + (ox + x)] = crop[sy * cw + sx];
      }
    }
    return out;
  }

  function solveBoardLocal(inputBoard, maxNodes = 250000, timeoutMs = 3000) {
    const t0 = performance.now();
    const n = inputBoard.length;
    const [br, bc] = inferBoxDims(n);
    const [ok, conflicts] = validateBoard(inputBoard);
    if (!ok) {
      return {
        status: "invalid_board",
        grid_size: n,
        box_rows: br,
        box_cols: bc,
        detected_board: inputBoard.map((r) => r.slice()),
        solved_board: null,
        conflicts,
        nodes_explored: 0,
        solve_time_ms: performance.now() - t0,
      };
    }

    const fullMask = (1 << n) - 1;
    const boxesPerRow = n / bc;
    const useBoxes = br > 1 && bc > 1;
    const grid = inputBoard.map((r) => r.slice());
    const rowM = new Int32Array(n);
    const colM = new Int32Array(n);
    const boxM = new Int32Array(n);
    const boxId = (r, c) => Math.floor(r / br) * boxesPerRow + Math.floor(c / bc);

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const v = grid[r][c];
        if (v >= 1 && v <= n) {
          const bit = 1 << (v - 1);
          rowM[r] |= bit;
          colM[c] |= bit;
          if (useBoxes) boxM[boxId(r, c)] |= bit;
        }
      }
    }

    const place = (r, c, v) => {
      const bit = 1 << (v - 1);
      grid[r][c] = v;
      rowM[r] |= bit;
      colM[c] |= bit;
      if (useBoxes) boxM[boxId(r, c)] |= bit;
    };
    const unplace = (r, c, v) => {
      const inv = ~(1 << (v - 1));
      grid[r][c] = 0;
      rowM[r] &= inv;
      colM[c] &= inv;
      if (useBoxes) boxM[boxId(r, c)] &= inv;
    };
    const undoTrail = (trail) => {
      for (let i = trail.length - 1; i >= 0; i--) {
        const [r, c, v] = trail[i];
        unplace(r, c, v);
      }
    };

    const propagateAndPick = (trail) => {
      while (true) {
        let forced = false;
        let bestR = -2, bestC = -2, bestCnt = n + 1, bestMask = 0;
        for (let r = 0; r < n; r++) {
          for (let c = 0; c < n; c++) {
            if (grid[r][c] !== 0) continue;
            const used = rowM[r] | colM[c] | (useBoxes ? boxM[boxId(r, c)] : 0);
            const cand = fullMask & ~used;
            if (cand === 0) return [-1, -1, 0];
            const cnt = bitCount(cand);
            if (cnt === 1) {
              const v = lowestBitIndex(cand) + 1;
              place(r, c, v);
              trail.push([r, c, v]);
              forced = true;
            } else if (cnt < bestCnt) {
              bestCnt = cnt; bestR = r; bestC = c; bestMask = cand;
            }
          }
        }
        if (!forced) return [bestR, bestC, bestMask];
      }
    };

    const rootTrail = [];
    const [r0, c0, m0] = propagateAndPick(rootTrail);
    if (r0 === -2) {
      return {
        status: "solved", grid_size: n, box_rows: br, box_cols: bc,
        detected_board: inputBoard.map((r) => r.slice()), solved_board: grid,
        conflicts: [], nodes_explored: 1, solve_time_ms: performance.now() - t0,
      };
    }
    if (r0 === -1) {
      return {
        status: "unsolvable", grid_size: n, box_rows: br, box_cols: bc,
        detected_board: inputBoard.map((r) => r.slice()), solved_board: null,
        conflicts: [], nodes_explored: 1, solve_time_ms: performance.now() - t0,
      };
    }

    const stack = [{ r: r0, c: c0, mask: m0, trail: [], placed: 0 }];
    let nodes = 0;
    const deadline = t0 + timeoutMs;

    while (stack.length > 0 && nodes < maxNodes && performance.now() < deadline) {
      const top = stack[stack.length - 1];
      if (top.placed !== 0) {
        undoTrail(top.trail);
        top.trail.length = 0;
        unplace(top.r, top.c, top.placed);
        top.placed = 0;
      }
      if (top.mask === 0) {
        stack.pop();
        continue;
      }
      const bit = top.mask & -top.mask;
      top.mask ^= bit;
      const v = lowestBitIndex(bit) + 1;
      nodes++;
      place(top.r, top.c, v);
      top.placed = v;

      const [nr, nc, nm] = propagateAndPick(top.trail);
      if (nr === -2) {
        return {
          status: "solved", grid_size: n, box_rows: br, box_cols: bc,
          detected_board: inputBoard.map((r) => r.slice()), solved_board: grid,
          conflicts: [], nodes_explored: nodes, solve_time_ms: performance.now() - t0,
        };
      }
      if (nr >= 0) {
        stack.push({ r: nr, c: nc, mask: nm, trail: [], placed: 0 });
      }
    }

    return {
      status: "unsolvable", grid_size: n, box_rows: br, box_cols: bc,
      detected_board: inputBoard.map((r) => r.slice()), solved_board: null,
      conflicts: [], nodes_explored: nodes, solve_time_ms: performance.now() - t0,
    };
  }

  // =========================================================================
  // 2. Pure JS Computer Vision: Board Quad Detection + Homography + CIE-Lab
  // =========================================================================
  function solveLinear8(A, b) {
    const n = 8;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < n; col++) {
      let piv = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      }
      [M[col], M[piv]] = [M[piv], M[col]];
      const div = M[col][col] || 1e-12;
      for (let j = col; j <= n; j++) M[col][j] /= div;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = M[r][col];
        for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
      }
    }
    return M.map((row) => row[n]);
  }

  function computeHomography(dstPts, srcPts) {
    // Maps dst(u, v) -> src(x, y) for clean backward bilinear warp
    const A = [];
    const b = [];
    for (let i = 0; i < 4; i++) {
      const [u, v] = dstPts[i];
      const [x, y] = srcPts[i];
      A.push([u, v, 1, 0, 0, 0, -u * x, -v * x]); b.push(x);
      A.push([0, 0, 0, u, v, 1, -u * y, -v * y]); b.push(y);
    }
    const h = solveLinear8(A, b);
    return [...h, 1];
  }

  function detectBoardQuadOffline(imageData) {
    const { width: w, height: h, data } = imageData;
    const total = w * h;
    const gray = new Uint8Array(total);
    let meanLum = 0;
    for (let i = 0; i < total; i++) {
      const lum = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) | 0;
      gray[i] = lum;
      meanLum += lum;
    }
    meanLum /= total;
    const darkMode = meanLum < 115;

    // Integral image for fast adaptive threshold (faint pencil + standard + dark-mode branches)
    const integ = new Int32Array((w + 1) * (h + 1));
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      const rOff = (y + 1) * (w + 1);
      const pOff = y * (w + 1);
      for (let x = 0; x < w; x++) {
        rowSum += gray[y * w + x];
        integ[rOff + x + 1] = integ[pOff + x + 1] + rowSum;
      }
    }

    const dilate3x3 = (src) => {
      const dst = new Uint8Array(total);
      for (let y = 0; y < h; y++) {
        const y0 = Math.max(0, y - 1), y1 = Math.min(h - 1, y + 1);
        for (let x = 0; x < w; x++) {
          const x0 = Math.max(0, x - 1), x1 = Math.min(w - 1, x + 1);
          let hit = 0;
          for (let yy = y0; yy <= y1 && !hit; yy++) {
            const row = yy * w;
            for (let xx = x0; xx <= x1; xx++) {
              if (src[row + xx]) { hit = 1; break; }
            }
          }
          dst[y * w + x] = hit;
        }
      }
      return dst;
    };

    // Fast grid-line verification score on candidate quad (rejects outer blank paper frames!)
    const scoreQuadGrid = (quad, binMap) => {
      const [tl, tr, br, bl] = quad;
      const S = 180;
      const H = computeHomography([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], quad);
      const pv = new Float32Array(S);
      const ph = new Float32Array(S);
      let topEdge = 0, botEdge = 0, leftEdge = 0, rightEdge = 0;
      const stride = 2;
      for (let y = 4; y < S - 4; y += stride) {
        for (let x = 4; x < S - 4; x += stride) {
          const denom = H[6] * x + H[7] * y + H[8];
          const sx = Math.round((H[0] * x + H[1] * y + H[2]) / denom);
          const sy = Math.round((H[3] * x + H[4] * y + H[5]) / denom);
          if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
          const v = binMap[sy * w + sx];
          if (!v) continue;
          pv[x] += 1;
          ph[y] += 1;
          if (y < 14) topEdge += 1;
          if (y > S - 14) botEdge += 1;
          if (x < 14) leftEdge += 1;
          if (x > S - 14) rightEdge += 1;
        }
      }
      const step = (S - 1) / 9;
      let hitsV = 0, hitsH = 0;
      for (let k = 1; k < 9; k++) {
        const p = Math.round(k * step);
        const m = Math.round((k - 0.5) * step);
        let maxV = 0, maxH = 0, midV = 0, midH = 0;
        for (let d = -4; d <= 4; d++) {
          if (p + d >= 0 && p + d < S) {
            if (pv[p + d] > maxV) maxV = pv[p + d];
            if (ph[p + d] > maxH) maxH = ph[p + d];
          }
          if (m + d >= 0 && m + d < S) {
            midV += pv[m + d];
            midH += ph[m + d];
          }
        }
        if (maxV > Math.max(6, (midV / 9) * 1.15)) hitsV++;
        if (maxH > Math.max(6, (midH / 9) * 1.15)) hitsH++;
      }
      const gridHit = (hitsV + hitsH) / 16.0;
      const borderOk = (topEdge > 12 && botEdge > 12 && leftEdge > 12 && rightEdge > 12) ? 1.0 : 0.45;
      return gridHit * borderOk;
    };

    const rad = Math.max(7, Math.min(18, Math.round(Math.min(w, h) * 0.018)));
    const runBranch = (invert, threshDelta, doDilate) => {
      const binRaw = new Uint8Array(total);
      for (let y = 0; y < h; y++) {
        const y1 = Math.max(0, y - rad);
        const y2 = Math.min(h - 1, y + rad);
        for (let x = 0; x < w; x++) {
          const x1 = Math.max(0, x - rad);
          const x2 = Math.min(w - 1, x + rad);
          const cnt = (x2 - x1 + 1) * (y2 - y1 + 1);
          const sum = integ[(y2 + 1) * (w + 1) + (x2 + 1)]
            - integ[y1 * (w + 1) + (x2 + 1)]
            - integ[(y2 + 1) * (w + 1) + x1]
            + integ[y1 * (w + 1) + x1];
          const avg = sum / cnt;
          const v = gray[y * w + x];
          binRaw[y * w + x] = invert ? (v > avg + threshDelta ? 1 : 0) : (v < avg - threshDelta ? 1 : 0);
        }
      }
      const bin = doDilate ? dilate3x3(binRaw) : binRaw;

      // BFS connected components to find candidate nearly-square grid frames
      const visited = new Uint8Array(total);
      const queue = new Int32Array(total);
      const cands = [];

      for (let start = 0; start < total; start++) {
        if (!bin[start] || visited[start]) continue;
        let qh = 0, qt = 0;
        queue[qt++] = start;
        visited[start] = 1;

        let minX = w, minY = h, maxX = 0, maxY = 0;
        let tl = [w, h], tlS = 1e9;
        let br = [0, 0], brS = -1e9;
        let tr = [0, h], trS = 1e9;
        let bl = [w, 0], blS = -1e9;

        while (qh < qt) {
          const idx = queue[qh++];
          const y = (idx / w) | 0;
          const x = idx - y * w;
          if (x < minX) minX = x; if (x > maxX) maxX = x;
          if (y < minY) minY = y; if (y > maxY) maxY = y;
          const s1 = x + y;
          const s2 = y - x;
          if (s1 < tlS) { tlS = s1; tl = [x, y]; }
          if (s1 > brS) { brS = s1; br = [x, y]; }
          if (s2 < trS) { trS = s2; tr = [x, y]; }
          if (s2 > blS) { blS = s2; bl = [x, y]; }

          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= h) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx;
              if (nx < 0 || nx >= w) continue;
              const nidx = ny * w + nx;
              if (bin[nidx] && !visited[nidx]) {
                visited[nidx] = 1;
                queue[qt++] = nidx;
              }
            }
          }
        }

        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        const boxArea = bw * bh;
        const areaRatio = boxArea / total;
        if (areaRatio < 0.04 || areaRatio > 0.99) continue;
        const aspect = bw / Math.max(bh, 1);
        if (aspect < 0.65 || aspect > 1.55) continue;
        cands.push({ quad: [tl, tr, br, bl], boxArea, areaRatio, aspect });
      }

      cands.sort((a, b) => b.boxArea - a.boxArea);
      let bestQuad = null;
      let bestScore = 0;
      for (const c of cands.slice(0, 6)) {
        const gScore = scoreQuadGrid(c.quad, bin);
        const aspectBonus = 1.0 - Math.min(0.35, Math.abs(1.0 - c.aspect));
        const sizeBonus = 0.65 + 0.35 * Math.min(1.0, c.areaRatio / 0.30);
        const totalScore = (0.15 + gScore) * aspectBonus * sizeBonus;
        if (totalScore > bestScore) {
          bestScore = totalScore;
          bestQuad = c.quad;
        }
      }
      return { quad: bestQuad, score: bestScore, bin };
    };

    const branches = [
      runBranch(false, 8, false),
      runBranch(false, 6, true),
      runBranch(true, 8, true),
    ];
    branches.sort((a, b) => b.score - a.score);
    const win = branches[0];
    return { quad: win.quad, darkMode, bin: win.bin, gray };
  }

  function warpPerspectiveToCanvas(srcImgData, quad, boardPx) {
    const dstCanvas = document.createElement("canvas");
    dstCanvas.width = boardPx;
    dstCanvas.height = boardPx;
    const ctx = dstCanvas.getContext("2d");
    const dstImg = ctx.createImageData(boardPx, boardPx);
    const H = computeHomography(
      [[0, 0], [boardPx - 1, 0], [boardPx - 1, boardPx - 1], [0, boardPx - 1]],
      quad
    );
    const sw = srcImgData.width, sh = srcImgData.height, sd = srcImgData.data;
    const dd = dstImg.data;

    for (let y = 0; y < boardPx; y++) {
      for (let x = 0; x < boardPx; x++) {
        const denom = H[6] * x + H[7] * y + H[8];
        const sx = (H[0] * x + H[1] * y + H[2]) / denom;
        const sy = (H[3] * x + H[4] * y + H[5]) / denom;
        const x0 = Math.floor(sx), y0 = Math.floor(sy);
        const outIdx = (y * boardPx + x) * 4;
        if (x0 < 0 || y0 < 0 || x0 >= sw - 1 || y0 >= sh - 1) {
          dd[outIdx] = dd[outIdx + 1] = dd[outIdx + 2] = 0; dd[outIdx + 3] = 255;
          continue;
        }
        const fx = sx - x0, fy = sy - y0;
        const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        const i00 = (y0 * sw + x0) * 4;
        const i10 = i00 + 4;
        const i01 = i00 + sw * 4;
        const i11 = i01 + 4;
        for (let c = 0; c < 3; c++) {
          dd[outIdx + c] = (sd[i00 + c] * w00 + sd[i10 + c] * w10 + sd[i01 + c] * w01 + sd[i11 + c] * w11) | 0;
        }
        dd[outIdx + 3] = 255;
      }
    }
    ctx.putImageData(dstImg, 0, 0);
    return { canvas: dstCanvas, imageData: dstImg };
  }

  // Exact sRGB -> CIE-Lab conversion (matching OpenCV 8-bit Lab scale!)
  function rgbToLab8(r, g, b) {
    let R = r / 255, G = g / 255, B = b / 255;
    R = R > 0.04045 ? Math.pow((R + 0.055) / 1.055, 2.4) : R / 12.92;
    G = G > 0.04045 ? Math.pow((G + 0.055) / 1.055, 2.4) : G / 12.92;
    B = B > 0.04045 ? Math.pow((B + 0.055) / 1.055, 2.4) : B / 12.92;

    const X = (R * 0.4124564 + G * 0.3575761 + B * 0.1804375) / 0.95047;
    const Y = (R * 0.2126729 + G * 0.7151522 + B * 0.0721750);
    const Z = (R * 0.0193339 + G * 0.1191920 + B * 0.9503041) / 1.08883;

    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const fx = f(X), fy = f(Y), fz = f(Z);
    const L = (116 * fy - 16) * 2.55;
    const a = 500 * (fx - fy) + 128;
    const bb = 200 * (fy - fz) + 128;
    return [L, a, bb];
  }

  function otsuThreshold(u8) {
    const hist = new Int32Array(256);
    for (let i = 0; i < u8.length; i++) hist[u8[i]]++;
    const total = u8.length;
    let sum = 0;
    for (let t = 0; t < 256; t++) sum += t * hist[t];
    let sumB = 0, wB = 0, maxVar = -1, bestT = 128;
    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t];
      const mB = sumB / wB;
      const mF = (sum - sumB) / wF;
      const v = wB * wF * (mB - mF) * (mB - mF);
      if (v > maxVar) { maxVar = v; bestT = t; }
    }
    return bestT;
  }

  function extractCellPatchesLab(warpedImgData, r, c, n) {
    const bw = warpedImgData.width;
    const step = bw / n;
    const margin = Math.max(2, Math.round(step * 0.09));
    const x0 = Math.max(0, Math.round(c * step) + margin);
    const y0 = Math.max(0, Math.round(r * step) + margin);
    const x1 = Math.min(bw, Math.round((c + 1) * step) - margin);
    const y1 = Math.min(bw, Math.round((r + 1) * step) - margin);
    const cw = x1 - x0, ch = y1 - y0;
    if (cw < 8 || ch < 8) return [];

    const total = cw * ch;
    const L = new Float32Array(total);
    const A = new Float32Array(total);
    const B = new Float32Array(total);
    const d = warpedImgData.data;

    for (let yy = 0; yy < ch; yy++) {
      for (let xx = 0; xx < cw; xx++) {
        const si = ((y0 + yy) * bw + (x0 + xx)) * 4;
        const [lv, av, bv] = rgbToLab8(d[si], d[si + 1], d[si + 2]);
        const oi = yy * cw + xx;
        L[oi] = lv; A[oi] = av; B[oi] = bv;
      }
    }

    const med = (arr) => { const cp = Float32Array.from(arr).sort(); return cp[cp.length >> 1]; };
    const bgL = med(L), bgA = med(A), bgB = med(B);
    const de = new Float32Array(total);
    let maxDe = 0;
    for (let i = 0; i < total; i++) {
      const dl = L[i] - bgL, da = (A[i] - bgA) * 1.3, db = (B[i] - bgB) * 1.3;
      const v = Math.sqrt(dl * dl + da * da + db * db);
      de[i] = v;
      if (v > maxDe) maxDe = v;
    }
    if (maxDe < 14) return [];

    const deU8 = new Uint8Array(total);
    for (let i = 0; i < total; i++) deU8[i] = Math.min(255, Math.round((de[i] / maxDe) * 255));
    const thr = otsuThreshold(deU8);
    const bin = new Uint8Array(total);
    for (let i = 0; i < total; i++) bin[i] = deU8[i] > thr ? 1 : 0;

    // Connected components to filter border slivers
    const vis = new Uint8Array(total);
    const q = new Int32Array(total);
    const comps = [];
    const minArea = Math.max(12, Math.floor(total * 0.012));

    const edgeBand = Math.max(3, Math.round(Math.min(ch, cw) * 0.14));

    for (let i = 0; i < total; i++) {
      if (!bin[i] || vis[i]) continue;
      let qh = 0, qt = 0;
      q[qt++] = i; vis[i] = 1;
      let mx = cw, my = ch, Mx = 0, My = 0, onEdgeCnt = 0;
      while (qh < qt) {
        const cur = q[qh++];
        const cy = (cur / cw) | 0, cx = cur - cy * cw;
        if (cx < mx) mx = cx; if (cx > Mx) Mx = cx;
        if (cy < my) my = cy; if (cy > My) My = cy;
        if (cx < edgeBand || cx >= cw - edgeBand || cy < edgeBand || cy >= ch - edgeBand) onEdgeCnt++;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy; if (ny < 0 || ny >= ch) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx; if (nx < 0 || nx >= cw) continue;
            const ni = ny * cw + nx;
            if (bin[ni] && !vis[ni]) { vis[ni] = 1; q[qt++] = ni; }
          }
        }
      }
      const wBox = Mx - mx + 1, hBox = My - my + 1;
      if (qt < minArea || hBox < ch * 0.22) continue;
      const touchesLR = mx <= 1 || Mx >= cw - 2;
      const touchesTB = my <= 1 || My >= ch - 2;
      const touchesBorder = touchesLR || touchesTB;
      // Strip L/Γ/U/□ cell-border corners & yellow bevel frames hugging the 14% outer rim
      if (touchesBorder && onEdgeCnt / qt >= 0.85) continue;
      const cxNorm = (mx + Mx) / (2 * Math.max(cw, 1));
      const cyNorm = (my + My) / (2 * Math.max(ch, 1));
      // Never delete a centered straight handwritten '1' touching top/bottom border!
      const isHLine = touchesTB && wBox > cw * 0.78 && hBox < ch * 0.25 && (cyNorm < 0.20 || cyNorm > 0.80);
      const isVLine = touchesLR && hBox > ch * 0.78 && wBox < cw * 0.24 && (cxNorm < 0.20 || cxNorm > 0.80);
      const isEdgeJunk = touchesBorder && (cxNorm < 0.14 || cxNorm > 0.86 || cyNorm < 0.10 || cyNorm > 0.90);
      if (isHLine || isVLine || isEdgeJunk) continue;
      comps.push({ x1: mx, y1: my, x2: Mx + 1, y2: My + 1, area: qt, cxNorm, cyNorm, edge: touchesBorder });
    }
    if (comps.length === 0) return [];

    // For single-digit cells (<=9), discard isolated stray border tails from neighboring cells
    let keptComps = comps;
    if (n <= 9 && comps.length > 1) {
      let primary = comps[0];
      let bestP = -1;
      for (const o of comps) {
        const sc = o.area * Math.max(0.25, 1.15 - 0.95 * (Math.abs(o.cxNorm - 0.5) + Math.abs(o.cyNorm - 0.5)));
        if (sc > bestP) { bestP = sc; primary = o; }
      }
      const gxLim = Math.max(3, Math.round(cw * 0.20));
      const gyLim = Math.max(3, Math.round(ch * 0.20));
      keptComps = comps.filter((o) => {
        if (o === primary || !o.edge) return true;
        const gx = Math.max(0, Math.max(o.x1 - primary.x2, primary.x1 - o.x2));
        const gy = Math.max(0, Math.max(o.y1 - primary.y2, primary.y1 - o.y2));
        return gx <= gxLim && gy <= gyLim && o.area >= 0.12 * primary.area;
      });
    }

    // Reject Sudoku pencil-mark candidate notes (e.g. tiny "2 3" in top/bottom corner or 3x3 mini-grid)
    if (n <= 9) {
      const ux1 = Math.min(...keptComps.map((o) => o.x1));
      const uy1 = Math.min(...keptComps.map((o) => o.y1));
      const ux2 = Math.max(...keptComps.map((o) => o.x2));
      const uy2 = Math.max(...keptComps.map((o) => o.y2));
      const bh = uy2 - uy1;
      const maxCompH = Math.max(...keptComps.map((o) => o.y2 - o.y1));
      if (bh < ch * 0.25 || ux2 - ux1 < 2) return [];
      if (bh < ch * 0.38 && (uy2 < ch * 0.45 || uy1 > ch * 0.55)) return [];
      if (keptComps.length >= 2 && maxCompH < ch * 0.30 && (bh < ch * 0.38 || keptComps.length >= 3)) return [];
    }

    // 3x3 dilated soft foreground mask
    const soft = new Float32Array(total);
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        let hit = 0;
        for (let dy = -1; dy <= 1 && !hit; dy++) {
          const ny = y + dy; if (ny < 0 || ny >= ch) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx; if (nx < 0 || nx >= cw) continue;
            if (bin[ny * cw + nx]) { hit = 1; break; }
          }
        }
        soft[y * cw + x] = hit ? deU8[y * cw + x] / 255.0 : 0.0;
      }
    }

    const boxes = n <= 9
      ? [{
          x1: Math.min(...keptComps.map((o) => o.x1)),
          y1: Math.min(...keptComps.map((o) => o.y1)),
          x2: Math.max(...keptComps.map((o) => o.x2)),
          y2: Math.max(...keptComps.map((o) => o.y2)),
        }]
      : keptComps.sort((a, b) => a.x1 - b.x1);

    return boxes.map((box) => centerCropTo48(soft, cw, box));
  }

  function centerCropTo48(soft, cw, box) {
    const bw = box.x2 - box.x1, bh = box.y2 - box.y1;
    const scale = 36 / Math.max(bw, bh);
    const nw = Math.max(1, Math.round(bw * scale));
    const nh = Math.max(1, Math.round(bh * scale));
    const xOff = (PATCH_SIZE - nw) >> 1;
    const yOff = (PATCH_SIZE - nh) >> 1;

    const raw = new Float32Array(PATCH_SIZE * PATCH_SIZE);
    let maxVal = 0;
    for (let dy = 0; dy < nh; dy++) {
      const sy = box.y1 + (dy + 0.5) / scale - 0.5;
      const y0 = Math.max(box.y1, Math.min(box.y2 - 1, Math.floor(sy)));
      const y1 = Math.min(box.y2 - 1, y0 + 1);
      const fy = Math.max(0, Math.min(1, sy - y0));
      for (let dx = 0; dx < nw; dx++) {
        const sx = box.x1 + (dx + 0.5) / scale - 0.5;
        const x0 = Math.max(box.x1, Math.min(box.x2 - 1, Math.floor(sx)));
        const x1 = Math.min(box.x2 - 1, x0 + 1);
        const fx = Math.max(0, Math.min(1, sx - x0));
        const v = soft[y0 * cw + x0] * (1 - fx) * (1 - fy)
          + soft[y0 * cw + x1] * fx * (1 - fy)
          + soft[y1 * cw + x0] * (1 - fx) * fy
          + soft[y1 * cw + x1] * fx * fy;
        raw[(yOff + dy) * PATCH_SIZE + (xOff + dx)] = v;
        if (v > maxVal) maxVal = v;
      }
    }
    if (maxVal > 0.05 && maxVal < 0.98) {
      for (let i = 0; i < raw.length; i++) raw[i] = Math.min(1, raw[i] / maxVal);
    }

    // Center by Image Moments
    let m00 = 0, m10 = 0, m01 = 0;
    for (let y = 0; y < PATCH_SIZE; y++) {
      for (let x = 0; x < PATCH_SIZE; x++) {
        const v = raw[y * PATCH_SIZE + x];
        m00 += v; m10 += x * v; m01 += y * v;
      }
    }
    if (m00 <= 1e-3) return raw;
    const dx = Math.max(-4, Math.min(4, Math.round(PATCH_SIZE / 2 - m10 / m00)));
    const dy = Math.max(-4, Math.min(4, Math.round(PATCH_SIZE / 2 - m01 / m00)));
    if (dx === 0 && dy === 0) return raw;

    const out = new Float32Array(PATCH_SIZE * PATCH_SIZE);
    for (let y = 0; y < PATCH_SIZE; y++) {
      const sy = y - dy;
      if (sy < 0 || sy >= PATCH_SIZE) continue;
      for (let x = 0; x < PATCH_SIZE; x++) {
        const sx = x - dx;
        if (sx < 0 || sx >= PATCH_SIZE) continue;
        out[y * PATCH_SIZE + x] = raw[sy * PATCH_SIZE + sx];
      }
    }
    return out;
  }

  // =========================================================================
  // 3. ONNX Runtime Web Session (v3 Deep Ensemble 48x48)
  // =========================================================================
  async function getOrtSession() {
    if (!window.ort) {
      throw new Error("Chưa nạp được ONNX Runtime Web (cần mở trang 1 lần khi có mạng để lưu bộ nhớ đệm offline).");
    }
    if (!ortSessionPromise) {
      window.ort.env.wasm.numThreads = 1;
      window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
      ortSessionPromise = window.ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
    }
    return ortSessionPromise;
  }

  async function runOnnxBatch(patches, allowZero = true) {
    const sess = await getOrtSession();
    const batch = patches.length;
    const flat = new Float32Array(batch * PATCH_SIZE * PATCH_SIZE);
    for (let i = 0; i < batch; i++) flat.set(patches[i], i * PATCH_SIZE * PATCH_SIZE);
    const tensor = new window.ort.Tensor("float32", flat, [batch, 1, PATCH_SIZE, PATCH_SIZE]);
    const inputName = sess.inputNames[0];
    const results = await sess.run({ [inputName]: tensor });
    const outData = results[sess.outputNames[0]].data;
    const numCls = 11;
    const preds = [];
    const confs = [];
    const probsList = [];
    for (let i = 0; i < batch; i++) {
      let best = allowZero ? 0 : 1, bestP = -1, sumP = 0;
      const pv = new Float32Array(numCls);
      for (let j = 0; j < numCls; j++) {
        if (!allowZero && j === 0) continue;
        const p = Math.max(0, outData[i * numCls + j]);
        pv[j] = p;
        sumP += p;
        if (p > bestP) { bestP = p; best = j; }
      }
      if (sumP > 1e-6) {
        for (let j = 0; j < numCls; j++) pv[j] /= sumP;
      }
      preds.push(best);
      confs.push(sumP > 1e-6 ? bestP / sumP : bestP);
      probsList.push(pv);
    }
    return { preds, confs, probsList };
  }

  // Native JS v8 Board-Level Probabilistic MAP Repair (1..2 ambiguous cell rescue in < 15 ms!)
  function solveBoardMapRepairLocal(detected, cellProbMap, maxEdits = 2, maxCost = 6.5, timeoutMs = 40) {
    const baseRes = solveBoardLocal(detected, 60000, 350);
    const n = detected.length;
    if (baseRes.status === "solved" || n > 9 || !cellProbMap || cellProbMap.size === 0) {
      return { board: detected, result: baseRes, repaired: 0 };
    }
    const t0 = performance.now();
    const conflictSet = new Set((baseRes.conflicts || []).map(([r, c]) => `${r},${c}`));
    const moves = [];

    cellProbMap.forEach((pv, key) => {
      const [r, c] = key.split(",").map(Number);
      if (r < 0 || r >= n || c < 0 || c >= n) return;
      const orig = detected[r][c];
      const origIdx = orig === 0 ? NOISE_CLASS : orig;
      const pOrig = Math.max(1e-5, Math.min(1.0, pv[origIdx] || 1e-5));
      const inConf = conflictSet.has(key);
      if (!inConf && pOrig >= 0.99) return;
      const minAlt = inConf ? 0.005 : 0.018;
      const local = [];
      for (let d = 1; d <= n; d++) {
        if (d === orig) continue;
        const pd = pv[d] || 0;
        if (pd >= minAlt) {
          const cost = Math.max(0, Math.log(pOrig) - Math.log(Math.max(pd, 1e-5)));
          if (cost <= maxCost) local.push({ cost, r, c, alt: d, pAlt: pd });
        }
      }
      if (orig !== 0) {
        const pn = pv[NOISE_CLASS] || 0;
        if (pn >= (inConf ? 0.01 : 0.035)) {
          const cost = Math.max(0, Math.log(pOrig) - Math.log(Math.max(pn, 1e-5))) + 0.35;
          if (cost <= maxCost) local.push({ cost, r, c, alt: 0, pAlt: pn });
        }
      }
      local.sort((a, b) => a.cost - b.cost);
      for (let k = 0; k < Math.min(3, local.length); k++) moves.push(local[k]);
    });

    if (moves.length === 0) return { board: detected, result: baseRes, repaired: 0 };
    moves.sort((a, b) => a.cost - b.cost);
    const pool = moves.slice(0, 22);

    const tryCombo = (list) => {
      if (conflictSet.size > 0 && !list.some((m) => conflictSet.has(`${m.r},${m.c}`))) return null;
      const cand = detected.map((row) => row.slice());
      for (const m of list) cand[m.r][m.c] = m.alt;
      let cluesLeft = 0;
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) if (cand[r][c] > 0) cluesLeft++;
      if (cluesLeft < Math.max(4, n)) return null;
      const [ok] = validateBoard(cand);
      if (!ok) return null;
      const res = solveBoardLocal(cand, 20000, 20);
      return res.status === "solved" ? { board: cand, result: res, repaired: list.length } : null;
    };

    // 1-cell repairs first
    for (let i = 0; i < pool.length && performance.now() - t0 < timeoutMs; i++) {
      const hit = tryCombo([pool[i]]);
      if (hit) return hit;
    }
    // 2-cell repairs sorted by total cost
    if (maxEdits >= 2 && performance.now() - t0 < timeoutMs) {
      const pairs = [];
      for (let i = 0; i < pool.length; i++) {
        for (let j = i + 1; j < pool.length; j++) {
          if (pool[i].r === pool[j].r && pool[i].c === pool[j].c) continue;
          const cost = pool[i].cost + pool[j].cost;
          if (cost <= maxCost) pairs.push({ cost, a: pool[i], b: pool[j] });
        }
      }
      pairs.sort((x, y) => x.cost - y.cost);
      for (let k = 0; k < Math.min(45, pairs.length) && performance.now() - t0 < timeoutMs; k++) {
        const hit = tryCombo([pairs[k].a, pairs[k].b]);
        if (hit) return hit;
      }
    }
    return { board: detected, result: baseRes, repaired: 0 };
  }

  // =========================================================================
  // 4. Canvas Rendering & End-to-End Offline solveImageFile()
  // =========================================================================
  function canvasToJpegBase64(canvas, quality = 0.88) {
    return canvas.toDataURL("image/jpeg", quality).split(",")[1];
  }

  function renderWarpedSolved(warpedCanvas, detected, solved, darkMode) {
    const c = document.createElement("canvas");
    c.width = warpedCanvas.width; c.height = warpedCanvas.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(warpedCanvas, 0, 0);
    const n = solved.length;
    const step = c.width / n;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = darkMode ? "#93c5fd" : "#1d4ed8";
    for (let r = 0; r < n; r++) {
      for (let col = 0; col < n; col++) {
        if (detected[r][col] !== 0) continue;
        const txt = String(solved[r][col]);
        const fs = Math.round(step * (txt.length === 1 ? 0.62 : 0.45));
        ctx.font = `600 ${fs}px "IBM Plex Mono", ui-monospace, monospace`;
        ctx.fillText(txt, (col + 0.5) * step, (r + 0.52) * step);
      }
    }
    return c;
  }

  function renderInverseOverlay(origCanvas, detected, solved, quad, darkMode) {
    const c = document.createElement("canvas");
    c.width = origCanvas.width; c.height = origCanvas.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(origCanvas, 0, 0);
    const [tl, tr, br, bl] = quad;
    const n = solved.length;
    const avgW = 0.5 * (Math.hypot(tr[0] - tl[0], tr[1] - tl[1]) + Math.hypot(br[0] - bl[0], br[1] - bl[1]));
    const cellPx = avgW / n;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.strokeStyle = darkMode ? "rgba(15,23,42,0.88)" : "rgba(255,255,255,0.92)";
    ctx.fillStyle = darkMode ? "#93c5fd" : "#1d4ed8";

    for (let r = 0; r < n; r++) {
      const v = (r + 0.5) / n;
      for (let col = 0; col < n; col++) {
        if (detected[r][col] !== 0) continue;
        const txt = String(solved[r][col]);
        const fs = Math.max(10, Math.round(cellPx * (txt.length === 1 ? 0.62 : 0.45)));
        ctx.font = `700 ${fs}px "IBM Plex Mono", ui-monospace, monospace`;
        ctx.lineWidth = Math.max(2, fs * 0.14);
        const u = (col + 0.5) / n;
        const x = (1 - u) * (1 - v) * tl[0] + u * (1 - v) * tr[0] + u * v * br[0] + (1 - u) * v * bl[0];
        const y = (1 - u) * (1 - v) * tl[1] + u * (1 - v) * tr[1] + u * v * br[1] + (1 - u) * v * bl[1];
        ctx.strokeText(txt, x, y);
        ctx.fillText(txt, x, y);
      }
    }
    return c;
  }

  function renderOcrDebug(warpedCanvas, detected, confs, conflicts) {
    const c = document.createElement("canvas");
    c.width = warpedCanvas.width; c.height = warpedCanvas.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(warpedCanvas, 0, 0);
    ctx.fillStyle = "rgba(24,24,27,0.45)";
    ctx.fillRect(0, 0, c.width, c.height);
    const n = detected.length;
    const step = c.width / n;
    const conflictSet = new Set(conflicts.map(([r, cc]) => `${r},${cc}`));
    for (let r = 0; r < n; r++) {
      for (let col = 0; col < n; col++) {
        const v = detected[r][col];
        if (!v) continue;
        const cf = confs[r][col];
        ctx.fillStyle = conflictSet.has(`${r},${col}`) ? "#fb7185" : cf < 0.85 ? "#fbbf24" : "#4ade80";
        ctx.font = `700 ${Math.round(step * 0.5)}px "IBM Plex Mono", monospace`;
        ctx.fillText(String(v), col * step + step * 0.18, r * step + step * 0.62);
        if (step >= 36) {
          ctx.fillStyle = "#e4e4e7";
          ctx.font = `600 ${Math.max(9, Math.round(step * 0.2))}px "IBM Plex Mono", monospace`;
          ctx.fillText(`${Math.min(cf * 100, 99.9).toFixed(1)}%`, col * step + 4, (r + 1) * step - 4);
        }
      }
    }
    return c;
  }

  let lastOfflineContext = null;

  async function solveImageFile(file, forcedGridSize = null, includeDebug = true) {
    const t0 = performance.now();
    const imgUrl = URL.createObjectURL(file);
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = reject;
      el.src = imgUrl;
    });
    URL.revokeObjectURL(imgUrl);

    const maxDim = 1100;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const origCanvas = document.createElement("canvas");
    origCanvas.width = Math.round(img.width * scale);
    origCanvas.height = Math.round(img.height * scale);
    const octx = origCanvas.getContext("2d");
    octx.drawImage(img, 0, 0, origCanvas.width, origCanvas.height);
    const origImgData = octx.getImageData(0, 0, origCanvas.width, origCanvas.height);

    const t1 = performance.now();
    const det = detectBoardQuadOffline(origImgData);
    const n = forcedGridSize || 9;
    const [br, bc] = inferBoxDims(n);

    if (!det.quad) {
      return {
        session_id: "offline_local",
        status: "board_not_found",
        model_used: "cnn",
        grid_size: n, box_rows: br, box_cols: bc,
        detected_board: null, solved_board: null, confidences: null, conflicts: [],
        dark_mode_detected: det.darkMode,
        board_meta: { clues_detected: 0 },
        timing_ms: { total: performance.now() - t0 },
        nodes_explored: 0,
        original_image_base64: canvasToJpegBase64(origCanvas),
        overlay_image_base64: canvasToJpegBase64(origCanvas),
        warped_solved_base64: null,
        debug_steps: {},
      };
    }

    const boardPx = n <= 9 ? 540 : Math.min(864, n * 54);
    const warped = warpPerspectiveToCanvas(origImgData, det.quad, boardPx);
    const t2 = performance.now();

    const patches = [];
    const meta = [];
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const list = extractCellPatchesLab(warped.imageData, r, c, n);
        list.forEach((p, idx) => { patches.push(p); meta.push([r, c, idx]); });
      }
    }
    const t3 = performance.now();

    const detected = Array.from({ length: n }, () => Array(n).fill(0));
    const confs = Array.from({ length: n }, () => Array(n).fill(1.0));
    const cellProbMap = new Map();
    if (patches.length > 0) {
      const { preds, confs: pConfs, probsList } = await runOnnxBatch(patches, n >= 10);
      const grouped = new Map();
      const singleCounts = new Map();
      for (let i = 0; i < preds.length; i++) {
        const [r, c] = meta[i];
        const key = `${r},${c}`;
        singleCounts.set(key, (singleCounts.get(key) || 0) + 1);
        if (n <= 9) cellProbMap.set(key, probsList[i]);
        if (preds[i] !== NOISE_CLASS && pConfs[i] >= 0.45) {
          if (!grouped.has(key)) grouped.set(key, []);
          grouped.get(key).push([preds[i], pConfs[i]]);
        }
      }
      singleCounts.forEach((cnt, key) => { if (cnt > 1) cellProbMap.delete(key); });
      grouped.forEach((arr, key) => {
        const [r, c] = key.split(",").map(Number);
        let val = 0, minC = 1;
        arr.forEach(([d, cf]) => { val = val * 10 + d; if (cf < minC) minC = cf; });
        if (val >= 1 && val <= n) { detected[r][c] = val; confs[r][c] = minC; }
      });
    }
    const t4 = performance.now();

    let isKiller = false;
    let killerCages = null;
    let finalDetected = detected;
    let solved = null;
    if (n === 9) {
      const kdet = await detectKillerCagesOffline(warped.imageData, det.darkMode, detected);
      if (kdet.isKiller && kdet.cages.length) {
        isKiller = true;
        const kOut = solveKillerWithMapLocal(detected, kdet.cages, 320);
        finalDetected = kOut.board;
        killerCages = kOut.cages;
        solved = kOut.result;
      }
    }
    if (!solved) {
      const mapOut = solveBoardMapRepairLocal(detected, cellProbMap, 2, 6.8, 50);
      finalDetected = mapOut.board;
      solved = mapOut.result;
    }
    const t5 = performance.now();

    lastOfflineContext = { origCanvas, warpedCanvas: warped.canvas, quad: det.quad, darkMode: det.darkMode, killerCages };

    const warpedSolved = solved.solved_board
      ? renderWarpedSolved(warped.canvas, finalDetected, solved.solved_board, det.darkMode)
      : warped.canvas;
    const overlayCanvas = solved.solved_board
      ? renderInverseOverlay(origCanvas, finalDetected, solved.solved_board, det.quad, det.darkMode)
      : origCanvas;
    const t6 = performance.now();

    const debugSteps = {};
    if (includeDebug) {
      debugSteps.step5_warped = canvasToJpegBase64(warped.canvas);
      debugSteps.step6_ocr_grid = canvasToJpegBase64(renderOcrDebug(warped.canvas, finalDetected, confs, solved.conflicts));
    }

    let clues = 0;
    finalDetected.forEach((row) => row.forEach((v) => { if (v > 0) clues++; }));

    return {
      session_id: "offline_local",
      status: solved.status,
      model_used: "cnn",
      grid_size: n, box_rows: br, box_cols: bc,
      detected_board: finalDetected,
      solved_board: solved.solved_board,
      confidences: confs,
      conflicts: solved.conflicts,
      dark_mode_detected: det.darkMode,
      is_killer: isKiller,
      killer_cages_count: killerCages ? killerCages.length : 0,
      board_meta: { clues_detected: clues, engine: "offline_onnx_wasm", is_killer: isKiller, killer_cages_count: killerCages ? killerCages.length : 0 },
      timing_ms: {
        detect_and_warp: t2 - t1,
        extract_cells: t3 - t2,
        digit_ocr: t4 - t3,
        backtracking_solve: t5 - t4,
        inverse_overlay: t6 - t5,
        total: t6 - t0,
      },
      nodes_explored: solved.nodes_explored,
      original_image_base64: canvasToJpegBase64(origCanvas),
      overlay_image_base64: canvasToJpegBase64(overlayCanvas),
      warped_solved_base64: canvasToJpegBase64(warpedSolved),
      debug_steps: debugSteps,
    };
  }

  function reSolveOffline(board) {
    const res = (board.length === 9 && lastOfflineContext && lastOfflineContext.killerCages)
      ? solveKillerBoardLocal(board, lastOfflineContext.killerCages)
      : solveBoardLocal(board);
    let overlay_image_base64 = null;
    let warped_solved_base64 = null;
    if (res.solved_board && lastOfflineContext) {
      overlay_image_base64 = canvasToJpegBase64(
        renderInverseOverlay(lastOfflineContext.origCanvas, board, res.solved_board, lastOfflineContext.quad, lastOfflineContext.darkMode)
      );
      warped_solved_base64 = canvasToJpegBase64(
        renderWarpedSolved(lastOfflineContext.warpedCanvas, board, res.solved_board, lastOfflineContext.darkMode)
      );
    }
    return { ...res, overlay_image_base64, warped_solved_base64 };
  }

  async function solveCanvasFrameRealtime(canvas, forcedGridSize = null, trackOnly = false) {
    const t0 = performance.now();
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const origImgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const det = detectBoardQuadOffline(origImgData);
    const n = forcedGridSize || 9;
    const [br, bc] = inferBoxDims(n);

    if (!det.quad) {
      return {
        found: false,
        status: "board_not_found",
        grid_size: n,
        box_rows: br,
        box_cols: bc,
        quad_normalized: null,
        detected_board: null,
        solved_board: null,
        dark_mode_detected: det.darkMode,
        elapsed_ms: performance.now() - t0,
      };
    }

    const quadNormalized = det.quad.map(([x, y]) => [x / canvas.width, y / canvas.height]);
    if (trackOnly) {
      return {
        found: true,
        status: "tracked",
        grid_size: n,
        box_rows: br,
        box_cols: bc,
        quad_normalized: quadNormalized,
        detected_board: null,
        solved_board: null,
        dark_mode_detected: det.darkMode,
        elapsed_ms: performance.now() - t0,
      };
    }

    const boardPx = n <= 9 ? 450 : Math.min(720, n * 48);
    const warped = warpPerspectiveToCanvas(origImgData, det.quad, boardPx);
    const patches = [];
    const meta = [];
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const list = extractCellPatchesLab(warped.imageData, r, c, n);
        list.forEach((p, idx) => { patches.push(p); meta.push([r, c, idx]); });
      }
    }

    const detected = Array.from({ length: n }, () => Array(n).fill(0));
    const cellProbMap = new Map();
    const cellTopk = {};
    let clues = 0;
    if (patches.length > 0) {
      const { preds, confs: pConfs, probsList } = await runOnnxBatch(patches, n >= 10);
      const grouped = new Map();
      const singleCounts = new Map();
      for (let i = 0; i < preds.length; i++) {
        const [r, c] = meta[i];
        const key = `${r},${c}`;
        singleCounts.set(key, (singleCounts.get(key) || 0) + 1);
        if (n <= 9) {
          const pv = probsList[i];
          cellProbMap.set(key, pv);
          const idxs = Array.from({ length: 11 }, (_, k) => k).sort((a, b) => pv[b] - pv[a]).slice(0, 3);
          cellTopk[key] = idxs.filter((k) => pv[k] >= 0.01).map((k) => [k, Number(pv[k].toFixed(4))]);
        }
        if (preds[i] !== NOISE_CLASS && pConfs[i] >= 0.45) {
          if (!grouped.has(key)) grouped.set(key, []);
          grouped.get(key).push([preds[i], pConfs[i]]);
        }
      }
      singleCounts.forEach((cnt, key) => { if (cnt > 1) { cellProbMap.delete(key); delete cellTopk[key]; } });
      grouped.forEach((arr, key) => {
        const [r, c] = key.split(",").map(Number);
        let val = 0;
        arr.forEach(([d]) => { val = val * 10 + d; });
        if (val >= 1 && val <= n) {
          detected[r][c] = val;
          clues++;
        }
      });
    }

    if (n === 9) {
      const kdet = await detectKillerCagesOffline(warped.imageData, det.darkMode, detected);
      if (kdet.isKiller && kdet.cages.length) {
        const kOut = solveKillerWithMapLocal(detected, kdet.cages, 140);
        return {
          found: true,
          status: kOut.result.status === "solved" ? "solved" : "killer_scanning",
          grid_size: 9,
          box_rows: 3,
          box_cols: 3,
          quad_normalized: quadNormalized,
          detected_board: kOut.board,
          solved_board: kOut.result.solved_board,
          cell_topk: null,
          is_killer: true,
          killer_cages_count: kdet.cages.length,
          dark_mode_detected: det.darkMode,
          elapsed_ms: performance.now() - t0,
        };
      }
    }

    const minClues = Math.max(2, Math.floor(n / 2) + 1);
    if (clues < minClues) {
      return {
        found: true,
        status: "scanning",
        grid_size: n,
        box_rows: br,
        box_cols: bc,
        quad_normalized: quadNormalized,
        detected_board: detected,
        solved_board: null,
        cell_topk: Object.keys(cellTopk).length ? cellTopk : null,
        is_killer: false,
        killer_cages_count: 0,
        dark_mode_detected: det.darkMode,
        elapsed_ms: performance.now() - t0,
      };
    }

    const mapOut = solveBoardMapRepairLocal(detected, cellProbMap, 2, 5.8, 28);
    return {
      found: true,
      status: mapOut.result.status,
      grid_size: n,
      box_rows: br,
      box_cols: bc,
      quad_normalized: quadNormalized,
      detected_board: mapOut.board,
      solved_board: mapOut.result.solved_board,
      cell_topk: Object.keys(cellTopk).length ? cellTopk : null,
      is_killer: false,
      killer_cages_count: 0,
      dark_mode_detected: det.darkMode,
      elapsed_ms: performance.now() - t0,
    };
  }

  window.OfflineSudokuEngine = {
    solveBoardLocal,
    solveBoardMapRepairLocal,
    solveKillerBoardLocal,
    solveImageFile,
    solveCanvasFrameRealtime,
    reSolveOffline,
    preloadModel: () => getOrtSession().catch(() => null),
  };
})();
