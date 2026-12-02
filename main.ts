// Nonogram solver — deterministic line-DP propagation + probing DFS.
// One program answers a whole set (10 puzzles) in one run, work-budgeted (never the clock).
// Node 22, standard library only. main.ts at the repository root.
//
// Design (per Opus design review, 2 Des 2026):
//  - grid: flat Int8Array, -1 unknown / 0 empty / 1 filled; trail-based undo, never copy the grid.
//  - line solver: forward/backward feasibility DP, O(n*k) per line, no placement enumeration.
//  - propagation: dirty-line queue; a line is re-solved only when one of its cells changes.
//  - search: DFS with explicit stack + probing (try cells both ways, fix what is forced);
//    probe candidates come from lines that forced cells since the last probe, capped at
//    16 per node; a trial that completes the grid is kept as the solution.
//  - belief propagation: weighted forward/backward DP per line gives factor-to-variable
//    messages (incoming q divided out); marginals guide branching by decimation — the
//    most confident unknown cell first, likely value first; probe score is the fallback.
//  - budget: counted in line-DP work units, split across puzzles smallest-first, then
//    round-robin with doubling slices capped at the remaining total; unsolved puzzles
//    still get a well-formed grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

const MAXN = 71; // max line length
const MAXK = 40; // max clues per line (70 cells -> at most 35 blocks)

// ---- scratch buffers, allocated once, reused by every line solve ----
const fwd = new Uint8Array((MAXK + 1) * (MAXN + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXN + 1));
const canFill = new Uint8Array(MAXN);
const canEmpty = new Uint8Array(MAXN);
const lineCells = new Int8Array(MAXN);
const emptyPref = new Int32Array(MAXN + 1);
const filledPref = new Int32Array(MAXN + 1);
const forcedPos = new Int32Array(MAXN);
const forcedVal = new Int8Array(MAXN);
const fillDiff = new Int32Array(MAXN + 1);

// Solve one line. cells[0..n), clues[0..k).
// Returns the number of forced cells written into forcedPos/forcedVal, or -1 on contradiction.
function solveLine(cells: Int8Array, n: number, clues: number[], k: number): number {
  const W = MAXN + 1;
  for (let p = 0; p <= n; p++) {
    emptyPref[p] = 0;
    filledPref[p] = 0;
  }
  for (let p = 0; p < n; p++) {
    emptyPref[p + 1] = emptyPref[p] + (cells[p] === EMPTY ? 1 : 0);
    filledPref[p + 1] = filledPref[p] + (cells[p] === FILLED ? 1 : 0);
  }
  const blockFit = (s: number, e: number): boolean => emptyPref[e] - emptyPref[s] === 0;

  // fwd[i][p]: first i blocks fit in cells [0, p).
  for (let p = 0; p <= n; p++) fwd[p] = filledPref[p] === 0 ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const L = clues[i - 1];
    fwd[i * W] = 0;
    for (let p = 1; p <= n; p++) {
      let v = 0;
      if (fwd[i * W + p - 1] && cells[p - 1] !== FILLED) v = 1;
      else if (p >= L) {
        const s = p - L;
        if (blockFit(s, p)) {
          if (s === 0) v = fwd[(i - 1) * W];
          else if (cells[s - 1] !== FILLED && fwd[(i - 1) * W + s - 1]) v = 1;
        }
      }
      fwd[i * W + p] = v;
    }
  }
  if (!fwd[k * W + n]) return -1;

  // bwd[i][p]: blocks i..k-1 fit in cells [p, n).
  for (let p = n; p >= 0; p--) bwd[k * W + p] = filledPref[n] - filledPref[p] === 0 ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const L = clues[i];
    bwd[i * W + n] = 0;
    for (let p = n - 1; p >= 0; p--) {
      let v = 0;
      if (bwd[i * W + p + 1] && cells[p] !== FILLED) v = 1;
      else if (p + L <= n) {
        const e = p + L;
        if (blockFit(p, e)) {
          if (e === n) v = bwd[(i + 1) * W + n];
          else if (cells[e] !== FILLED && bwd[(i + 1) * W + e + 1]) v = 1;
        }
      }
      bwd[i * W + p] = v;
    }
  }

  // canEmpty[j]: some split puts first i blocks before j and the rest after j.
  for (let j = 0; j < n; j++) {
    canEmpty[j] = 0;
    for (let i = 0; i <= k; i++) {
      if (fwd[i * W + j] && bwd[i * W + j + 1]) { canEmpty[j] = 1; break; }
    }
  }
  // canFill[j]: some block i placed at s covers j. Difference array keeps
  // this O(k*n) instead of O(k*n*L) — the per-placement cell loop was the
  // dominant cost on hard puzzles.
  for (let j = 0; j <= n; j++) fillDiff[j] = 0;
  for (let i = 0; i < k; i++) {
    const L = clues[i];
    let minS = 0;
    for (let t = 0; t < i; t++) minS += clues[t] + 1;
    let maxS = n;
    for (let t = i; t < k; t++) maxS -= clues[t] + 1;
    maxS += 1;
    for (let s = minS; s <= maxS; s++) {
      const e = s + L;
      if (!blockFit(s, e)) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (s > 0 && !fwd[i * W + s - 1]) continue;
      if (s === 0 && !fwd[i * W]) continue;
      if (e < n && cells[e] === FILLED) continue;
      if (e < n && !bwd[(i + 1) * W + e + 1]) continue;
      if (e === n && !bwd[(i + 1) * W + n]) continue;
      fillDiff[s]++;
      fillDiff[e]--;
    }
  }
  let cov = 0;
  for (let j = 0; j < n; j++) {
    cov += fillDiff[j];
    canFill[j] = cov > 0 ? 1 : 0;
  }

  let count = 0;
  for (let j = 0; j < n; j++) {
    if (cells[j] !== UNKNOWN) continue;
    if (canFill[j] && !canEmpty[j]) { forcedPos[count] = j; forcedVal[count] = FILLED; count++; }
    else if (!canFill[j] && canEmpty[j]) { forcedPos[count] = j; forcedVal[count] = EMPTY; count++; }
    else if (!canFill[j] && !canEmpty[j]) return -1;
  }
  return count;
}

// ---- belief propagation (BP) ----
// Factor-to-variable messages for the row/column clue factors. The weighted
// forward/backward DP mirrors solveLine but sums placement weights instead of
// booleans. The outgoing message divides out the incoming q (Opus review,
// 2 Des 2026): S1/Z is the line posterior, not the factor message; feeding it
// back makes messages lock to 0/1. out = 1 / (1 + (S0/S1)*(q/(1-q))).
// Known cells use exact 0/1 weights; unknown cells clamp q to [1e-4, 1-1e-4].
const BP_W = MAXN + 1;
const bpF = new Float64Array((MAXK + 1) * BP_W);
const bpB = new Float64Array((MAXK + 1) * BP_W);
const bpW1 = new Float64Array(MAXN);
const bpW0 = new Float64Array(MAXN);
const bpDiff = new Float64Array(MAXN + 1);
const bpQIn = new Float64Array(MAXN);
const bpQOut = new Float64Array(MAXN);
const BP_COST = 6; // a BP line counts as ~6 line solves in work units

// Weighted line DP + factor-to-variable messages.
// cells: line values (-1 unknown, 0 empty, 1 filled), length n.
// qIn: incoming P(filled) per cell from the other line (unknown cells only).
// qOut: filled with outgoing P(filled) per cell.
// Returns Z (total placement weight), or 0 if infeasible / numerically dead.
function bpLine(cells: Int8Array, n: number, clues: number[], k: number, qIn: Float64Array, qOut: Float64Array): number {
  for (let j = 0; j < n; j++) {
    const c = cells[j];
    if (c === FILLED) { bpW1[j] = 1; bpW0[j] = 0; }
    else if (c === EMPTY) { bpW1[j] = 0; bpW0[j] = 1; }
    else {
      let q = qIn[j];
      if (q < 1e-4) q = 1e-4;
      else if (q > 1 - 1e-4) q = 1 - 1e-4;
      bpW1[j] = q;
      bpW0[j] = 1 - q;
    }
  }
  const F = bpF;
  const B = bpB;
  // Forward: F[i][p] = weight of first i blocks in first p cells.
  F[0] = 1;
  for (let p = 1; p <= n; p++) F[p] = F[p - 1] * bpW0[p - 1];
  for (let i = 1; i <= k; i++) {
    const L = clues[i - 1];
    F[i * BP_W + 0] = 0;
    for (let p = 1; p <= n; p++) {
      let v = F[i * BP_W + p - 1] * bpW0[p - 1];
      const s = p - L;
      if (s >= 0) {
        let prod = 1;
        for (let j = s; j < p; j++) prod *= bpW1[j];
        if (prod > 0) {
          const pre = s === 0 ? F[(i - 1) * BP_W + 0] : F[(i - 1) * BP_W + s - 1] * bpW0[s - 1];
          v += pre * prod;
        }
      }
      F[i * BP_W + p] = v;
    }
  }
  const Z = F[k * BP_W + n];
  if (!(Z > 0)) return 0;
  // Backward: B[i][p] = weight of blocks i..k-1 in cells p..n-1.
  B[k * BP_W + n] = 1;
  for (let p = n - 1; p >= 0; p--) B[k * BP_W + p] = B[k * BP_W + p + 1] * bpW0[p];
  for (let i = k - 1; i >= 0; i--) {
    const L = clues[i];
    B[i * BP_W + n] = 0;
    for (let p = n - 1; p >= 0; p--) {
      let v = B[i * BP_W + p + 1] * bpW0[p];
      const e = p + L;
      if (e <= n) {
        let prod = 1;
        for (let j = p; j < e; j++) prod *= bpW1[j];
        if (prod > 0) {
          const suf = e === n ? B[(i + 1) * BP_W + n] : B[(i + 1) * BP_W + e + 1] * bpW0[e];
          v += suf * prod;
        }
      }
      B[i * BP_W + p] = v;
    }
  }
  // Messages: S1[j] = weight of placements covering cell j (difference array).
  for (let j = 0; j <= n; j++) bpDiff[j] = 0;
  for (let i = 0; i < k; i++) {
    const L = clues[i];
    let minS = 0;
    for (let t = 0; t < i; t++) minS += clues[t] + 1;
    let maxS = n;
    for (let t = i; t < k; t++) maxS -= clues[t] + 1;
    maxS += 1;
    for (let s = minS; s <= maxS; s++) {
      const e = s + L;
      let prod = 1;
      for (let j = s; j < e; j++) prod *= bpW1[j];
      if (prod <= 0) continue;
      const pre = s === 0 ? F[i * BP_W + 0] : F[i * BP_W + s - 1] * bpW0[s - 1];
      if (pre <= 0) continue;
      const suf = e === n ? B[(i + 1) * BP_W + n] : B[(i + 1) * BP_W + e + 1] * bpW0[e];
      if (suf <= 0) continue;
      const C = pre * prod * suf;
      bpDiff[s] += C;
      bpDiff[e] -= C;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += bpDiff[j];
    const S1 = run;
    const S0 = Z - S1;
    if (cells[j] !== UNKNOWN) { qOut[j] = cells[j] === FILLED ? 1 : 0; continue; }
    let q = qIn[j];
    if (q < 1e-4) q = 1e-4;
    else if (q > 1 - 1e-4) q = 1 - 1e-4;
    let out: number;
    if (S1 <= 0) out = 1e-4; // cannot be filled (a line-solver deduction)
    else if (S0 <= 0) out = 1 - 1e-4; // must be filled
    else {
      const odds = (S0 / S1) * (q / (1 - q));
      out = 1 / (1 + odds);
    }
    if (out < 1e-4) out = 1e-4;
    else if (out > 1 - 1e-4) out = 1 - 1e-4;
    qOut[j] = out;
  }
  return Z;
}

type Puzzle = {
  id: string;
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
};

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { id, w, h, rows, cols };
}

// One puzzle's solver state. Single-threaded: one puzzle is worked on at a time.
class Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  trail: Int32Array;
  trailLen = 0;
  dirty: Uint8Array;
  queue: number[] = [];
  qHead = 0;
  work = 0; // line-DP work units spent (this puzzle, all passes)
  unknown = 0;
  stack: Frame[] = [];
  status: 'active' | 'solved' | 'dead' = 'active';
  probeSeen: Int32Array;
  probeVal: Int8Array;
  probeStamp = 0;
  lineUnknown: Int32Array;
  candBuf: Int32Array;
  commonBuf: Int32Array;
  // Belief propagation messages: factor-to-variable P(filled) from the row
  // (msgR) and column (msgC) factors. Warm-started across nodes.
  msgR: Float64Array;
  msgC: Float64Array;
  bpInit = false;
  // Changed-lines tracking for candidate selection: lines that forced cells
  // since the last probe. Trial propagations are not noted (noting=false).
  chg: Int32Array;
  chgLen = 0;
  chgStamp: Int32Array;
  chgEpoch = 1;
  srcStamp: Int32Array;
  srcEpoch = 1;
  noting = true;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.w * p.h).fill(UNKNOWN);
    this.trail = new Int32Array(p.w * p.h);
    this.dirty = new Uint8Array(p.h + p.w);
    this.unknown = p.w * p.h;
    this.probeSeen = new Int32Array(p.w * p.h);
    this.probeVal = new Int8Array(p.w * p.h);
    this.lineUnknown = new Int32Array(p.h + p.w);
    this.candBuf = new Int32Array(PROBE_CAP);
    this.commonBuf = new Int32Array(p.w * p.h);
    this.chg = new Int32Array(p.h + p.w);
    this.chgStamp = new Int32Array(p.h + p.w);
    this.srcStamp = new Int32Array(p.h + p.w);
    this.msgR = new Float64Array(p.w * p.h).fill(0.5);
    this.msgC = new Float64Array(p.w * p.h).fill(0.5);
    for (let i = 0; i < p.h + p.w; i++) this.markDirty(i);
  }

  noteLine(id: number): void {
    if (!this.noting) return;
    if (this.chgStamp[id] !== this.chgEpoch) {
      this.chgStamp[id] = this.chgEpoch;
      this.chg[this.chgLen++] = id;
    }
  }

  markDirty(id: number): void {
    if (!this.dirty[id]) {
      this.dirty[id] = 1;
      this.queue.push(id);
    }
  }

  setCell(idx: number, v: number, skipLine = -1): void {
    this.grid[idx] = v;
    this.trail[this.trailLen++] = idx;
    this.unknown--;
    const x = idx % this.w;
    const y = (idx / this.w) | 0;
    if (y !== skipLine) this.markDirty(y);
    const c = this.h + x;
    if (c !== skipLine) this.markDirty(c);
  }

  // Undo the trail back to `mark` (exclusive). The grid returns exactly to the
  // parent state, which was already propagated to a fixed point, so no lines
  // need re-marking: the next setCell marks what changes.
  undoTo(mark: number): void {
    while (this.trailLen > mark) {
      const idx = this.trail[--this.trailLen];
      this.grid[idx] = UNKNOWN;
      this.unknown++;
    }
  }

  // Solve one line by id: 0..h-1 rows, h..h+w-1 columns.
  // Returns -1 on contradiction, else the number of cells forced.
  solveLineId(id: number): number {
    let n: number;
    let clues: number[];
    let base: number;
    let step: number;
    if (id < this.h) {
      n = this.w;
      clues = this.rows[id];
      base = id * this.w;
      step = 1;
    } else {
      const x = id - this.h;
      n = this.h;
      clues = this.cols[x];
      base = x;
      step = this.w;
    }
    for (let j = 0; j < n; j++) lineCells[j] = this.grid[base + j * step];
    this.work += n * (clues.length + 1);
    const count = solveLine(lineCells, n, clues, clues.length);
    if (count < 0) return -1;
    for (let t = 0; t < count; t++) {
      this.setCell(base + forcedPos[t] * step, forcedVal[t], id);
    }
    if (count > 0) this.noteLine(id);
    return count;
  }

  // Propagate the dirty queue to a fixed point. False = contradiction.
  propagate(): boolean {
    while (this.qHead < this.queue.length) {
      const id = this.queue[this.qHead++];
      this.dirty[id] = 0;
      if (this.solveLineId(id) < 0) return false;
    }
    if (this.qHead > 4096) {
      this.queue.splice(0, this.qHead);
      this.qHead = 0;
    }
    return true;
  }

  isSolved(): boolean {
    return this.unknown === 0;
  }

  // Grid text in the checker's format: '#' filled, '.' anything else.
  gridText(): string {
    const out: string[] = [];
    for (let y = 0; y < this.h; y++) {
      let row = '';
      for (let x = 0; x < this.w; x++) row += this.grid[y * this.w + x] === FILLED ? '#' : '.';
      out.push(row);
    }
    return out.join('\n') + '\n';
  }

  // ---- belief propagation ----
  // Run BP sweeps over all lines, warm-started from the current messages.
  // Rows read incoming messages from msgC and write msgR; columns the reverse.
  // Damping 0.5. Work is counted at BP_COST per line per sweep.
  runBP(sweeps: number): void {
    const w = this.w;
    const h = this.h;
    const cells = lineCells;
    const qIn = bpQIn;
    const qOut = bpQOut;
    for (let sw = 0; sw < sweeps; sw++) {
      for (let y = 0; y < h; y++) {
        const base = y * w;
        const clues = this.rows[y];
        for (let x = 0; x < w; x++) {
          cells[x] = this.grid[base + x];
          qIn[x] = this.msgC[base + x];
        }
        this.work += w * (clues.length + 1) * BP_COST;
        if (bpLine(cells, w, clues, clues.length, qIn, qOut) > 0) {
          for (let x = 0; x < w; x++) {
            const idx = base + x;
            this.msgR[idx] = 0.5 * this.msgR[idx] + 0.5 * qOut[x];
          }
        }
      }
      for (let x = 0; x < w; x++) {
        const clues = this.cols[x];
        for (let y = 0; y < h; y++) {
          cells[y] = this.grid[y * w + x];
          qIn[y] = this.msgR[y * w + x];
        }
        this.work += h * (clues.length + 1) * BP_COST;
        if (bpLine(cells, h, clues, clues.length, qIn, qOut) > 0) {
          for (let y = 0; y < h; y++) {
            const idx = y * w + x;
            this.msgC[idx] = 0.5 * this.msgC[idx] + 0.5 * qOut[y];
          }
        }
      }
    }
    this.bpInit = true;
  }

  // BP marginal P(filled) for a cell: product of the row and column messages,
  // normalized. For a known cell, the known value.
  marginal(idx: number): number {
    const v = this.grid[idx];
    if (v === FILLED) return 1;
    if (v === EMPTY) return 0;
    const r = this.msgR[idx];
    const c = this.msgC[idx];
    const num = r * c;
    const den = num + (1 - r) * (1 - c);
    return den > 0 ? num / den : 0.5;
  }

  // ---- probing ----
  // Candidate cells: unknown cells of the most-constrained lines (fewest
  // unknowns), ascending line id within a threshold, deduplicated, capped.
  // When useSrc is true, only lines in the changed-lines source set are
  // considered (probe near what just changed).
  pickCandidates(out: Int32Array, useSrc: boolean): number {
    const lu = this.lineUnknown;
    for (let id = 0; id < this.h + this.w; id++) {
      let u = 0;
      if (id < this.h) {
        const base = id * this.w;
        for (let x = 0; x < this.w; x++) if (this.grid[base + x] === UNKNOWN) u++;
      } else {
        const x = id - this.h;
        for (let y = 0; y < this.h; y++) if (this.grid[y * this.w + x] === UNKNOWN) u++;
      }
      lu[id] = u;
    }
    let count = 0;
    const addCell = (idx: number): void => {
      for (let t = 0; t < count; t++) if (out[t] === idx) return;
      out[count++] = idx;
    };
    for (let t = 1; t <= Math.max(this.w, this.h) && count < PROBE_CAP; t++) {
      for (let id = 0; id < this.h + this.w && count < PROBE_CAP; id++) {
        if (lu[id] !== t) continue;
        if (useSrc && this.srcStamp[id] !== this.srcEpoch) continue;
        if (id < this.h) {
          const base = id * this.w;
          for (let x = 0; x < this.w && count < PROBE_CAP; x++) {
            if (this.grid[base + x] === UNKNOWN) addCell(base + x);
          }
        } else {
          const x = id - this.h;
          for (let y = 0; y < this.h && count < PROBE_CAP; y++) {
            if (this.grid[y * this.w + x] === UNKNOWN) addCell(y * this.w + x);
          }
        }
      }
    }
    return count;
  }

  // Probe the candidates at this node. Fixes what is forced (a value whose
  // opposite contradicts, or cells fixed the same way under both values),
  // restarting the probe after each fix. Returns a branch, 'dead', or 'solved'.
  probeAndBranch(): Branch | 'dead' | 'solved' {
    // Refresh BP marginals (warm-started; 8 sweeps on the first call, 3 after).
    this.runBP(this.bpInit ? 3 : 8);
    while (true) {
      if (this.unknown === 0) return 'solved';
      // Snapshot the lines that forced cells since the last probe as the
      // candidate source ("near what just changed"); trial work is not noted.
      this.srcEpoch++;
      for (let t = 0; t < this.chgLen; t++) this.srcStamp[this.chg[t]] = this.srcEpoch;
      const nchg = this.chgLen;
      this.chgLen = 0;
      this.chgEpoch++;
      let ncand = this.pickCandidates(this.candBuf, nchg > 0);
      if (ncand < 8) ncand = this.pickCandidates(this.candBuf, false);
      if (ncand === 0) return 'dead';
      let bestCell = -1;
      let bestMin = -1;
      let bestFirst = FILLED;
      let restarted = false;
      for (let ci = 0; ci < ncand; ci++) {
        const cell = this.candBuf[ci];
        if (this.grid[cell] !== UNKNOWN) continue;
        const mark = this.trailLen;
        // Trial 1: FILLED. Record the cells propagation fixes (excluding the
        // probe cell) with a stamp, for the common-cells check.
        this.probeStamp++;
        let contra1 = false;
        let fixes1 = 0;
        this.noting = false; // trial line-solves must not pollute changed-lines
        this.setCell(cell, FILLED);
        if (this.propagate()) {
          // A trial that completes the grid IS the solution: keep it, do not undo.
          if (this.unknown === 0) return 'solved';
          fixes1 = this.trailLen - mark - 1;
          for (let t = mark + 1; t < this.trailLen; t++) {
            const idx = this.trail[t];
            this.probeSeen[idx] = this.probeStamp;
            this.probeVal[idx] = this.grid[idx];
          }
        } else {
          contra1 = true;
        }
        this.undoTo(mark);
        // Trial 2: EMPTY. Cells fixed the same way in both trials are forced.
        let contra0 = false;
        let fixes0 = 0;
        let ncommon = 0;
        this.setCell(cell, EMPTY);
        if (this.propagate()) {
          if (this.unknown === 0) return 'solved';
          fixes0 = this.trailLen - mark - 1;
          for (let t = mark + 1; t < this.trailLen; t++) {
            const idx = this.trail[t];
            if (this.probeSeen[idx] === this.probeStamp && this.probeVal[idx] === this.grid[idx]) {
              this.commonBuf[ncommon++] = idx;
            }
          }
        } else {
          contra0 = true;
        }
        this.undoTo(mark);
        this.noting = true;
        if (contra1 && contra0) return 'dead';
        if (contra1 || contra0 || ncommon > 0) {
          if (contra1) this.setCell(cell, EMPTY);
          else if (contra0) this.setCell(cell, FILLED);
          else for (let t = 0; t < ncommon; t++) this.setCell(this.commonBuf[t], this.probeVal[this.commonBuf[t]]);
          if (!this.propagate()) return 'dead';
          restarted = true;
          break;
        }
        const m = Math.min(fixes1, fixes0);
        if (m > bestMin || (m === bestMin && cell < bestCell)) {
          bestMin = m;
          bestCell = cell;
          bestFirst = fixes1 >= fixes0 ? FILLED : EMPTY;
        }
      }
      if (restarted) continue;
      if (bestCell < 0) return 'dead';
      // BP decimation: branch on the most confident unknown cell (largest
      // |P-0.5|), trying the likely value first. Those guesses are usually
      // right, so DFS rarely backtracks. Fall back to the probe-score branch
      // when BP is uncertain everywhere.
      let bpCell = -1;
      let bpConf = 0;
      let bpVal = FILLED;
      for (let idx = 0; idx < this.w * this.h; idx++) {
        if (this.grid[idx] !== UNKNOWN) continue;
        const p = this.marginal(idx);
        const conf = Math.abs(p - 0.5);
        if (conf > bpConf || (conf === bpConf && idx < bpCell)) {
          bpConf = conf;
          bpCell = idx;
          bpVal = p > 0.5 ? FILLED : EMPTY;
        }
      }
      if (bpCell >= 0 && bpConf >= 0.1) return { cell: bpCell, val: bpVal };
      return { cell: bestCell, val: bestFirst };
    }
  }

  // Backtrack the explicit stack. True = a live branch was found and set.
  backtrack(): boolean {
    while (this.stack.length > 0) {
      const f = this.stack[this.stack.length - 1];
      this.undoTo(f.trailMark);
      if (f.tried === 0) {
        f.tried = 1;
        this.setCell(f.cell, 1 - f.firstVal);
        if (this.propagate()) return true;
      } else {
        this.stack.pop();
      }
    }
    return false;
  }

  // Run the DFS until solved, exhausted, or the cumulative work limit.
  // The stack, trail and grid live on the instance, so a 'paused' run
  // resumes exactly where it stopped.
  run(workLimit: number): 'solved' | 'dead' | 'paused' {
    if (this.status === 'solved') return 'solved';
    if (this.status === 'dead') return 'dead';
    if (!this.propagate()) {
      this.status = 'dead';
      return 'dead';
    }
    while (true) {
      if (this.work >= workLimit) return 'paused';
      if (this.unknown === 0) {
        this.status = 'solved';
        return 'solved';
      }
      const mark = this.trailLen;
      const br = this.probeAndBranch();
      if (br === 'dead') {
        this.undoTo(mark);
        if (!this.backtrack()) {
          this.status = 'dead';
          return 'dead';
        }
        continue;
      }
      if (br === 'solved') {
        this.status = 'solved';
        return 'solved';
      }
      this.stack.push({ cell: br.cell, firstVal: br.val, tried: 0, trailMark: mark });
      this.setCell(br.cell, br.val);
      if (!this.propagate()) {
        if (!this.backtrack()) {
          this.status = 'dead';
          return 'dead';
        }
      }
    }
  }
}

// ---- driver ----

type Frame = {
  cell: number;
  firstVal: number;
  tried: number; // 0 = first value in progress, 1 = second value in progress
  trailMark: number;
};

type Branch = { cell: number; val: number };

const PROBE_CAP = 16; // max candidate cells probed per node

// Total work budget across the set (line-DP units), calibrated so the slowest
// execution stays well inside the 60 s wall on a machine slower than this one.
// ~137M units/s of CPU here; 5,000M is ~36 s of CPU.
const TOTAL_WORK = 5_000_000_000;

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => parsePuzzle(id, readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
  // Smallest first, deterministic tie-break by id.
  const order = [...puzzles].sort((a, b) => a.w + a.h - (b.w + b.h) || (a.id < b.id ? -1 : 1));
  const solvers = new Map<string, Solver>();
  for (const p of order) solvers.set(p.id, new Solver(p));

  const slice0 = Math.floor(TOTAL_WORK / 20);
  // Pass 1: each puzzle gets one slice.
  for (const p of order) {
    const s = solvers.get(p.id)!;
    s.run(s.work + slice0);
  }
  // Pass 2: round-robin over the still-active solvers, slices doubling each round.
  // Each slice is capped at the remaining total budget, so a round can no
  // longer overshoot the total (the old code checked only at round start).
  let spent = 0;
  for (const s of solvers.values()) spent += s.work;
  let slice = slice0;
  for (;;) {
    const active = order.filter((p) => solvers.get(p.id)!.status === 'active');
    if (active.length === 0) break;
    if (spent >= TOTAL_WORK) break;
    slice *= 2;
    for (const p of active) {
      if (spent >= TOTAL_WORK) break;
      const s = solvers.get(p.id)!;
      const before = s.work;
      s.run(s.work + Math.min(slice, TOTAL_WORK - spent));
      spent += s.work - before;
    }
  }
  // Write every answer (solved or not) as a well-formed grid.
  for (const id of ids) {
    const s = solvers.get(id)!;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), s.gridText());
  }
}

main();
