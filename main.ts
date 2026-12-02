// Nonogram solver: exact line propagation + line-pattern branching search.
// Deterministic: no clock, no randomness; branch order is fixed and the
// search budget is counted in line solves, so two runs produce same bytes.
// Grid: Int8Array row-major, 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

function parsePuzzle(text: string) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (s: string) =>
    s.trim() === '0' || s.trim() === '' ? [] : s.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}
type Puzzle = ReturnType<typeof parsePuzzle>;

// ---- exact line solving (DP over block placements) ----
// Reusable scratch, sized for lines up to 256 cells and 128 blocks.
const MAXL = 256;
const MAXK = 128;
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const prefF = new Int32Array(MAXL + 1);
const prefE = new Int32Array(MAXL + 1);
const fillMark = new Int32Array(MAXL + 1);
const canEmpty = new Uint8Array(MAXL);
const lineBuf = new Int8Array(MAXL);
const lineOut = new Int8Array(MAXL);

// Fill prefF/prefE for lineBuf[0..L). Returns false if clue cannot fit at all
// is decided by caller via solveLineDP.
function prepLine(L: number) {
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + (lineBuf[i] === FILLED ? 1 : 0);
    prefE[i + 1] = prefE[i] + (lineBuf[i] === EMPTY ? 1 : 0);
  }
}
const noFilled = (a: number, b: number) => prefF[b] - prefF[a] === 0;
const noEmpty = (a: number, b: number) => prefE[b] - prefE[a] === 0;

// Compute fwd/bwd feasibility tables for lineBuf/clue. False = contradiction.
function lineTables(L: number, clue: number[]): boolean {
  const k = clue.length;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    fwd[j * W1] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && lineBuf[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok =
          j === 1
            ? fwd[s] === 1
            : s >= 1 && lineBuf[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    bwd[j * W2 + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = lineBuf[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && lineBuf[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  return true;
}

// Solve one line exactly: lineBuf[0..L) in, lineOut[0..L) out.
// False = no placement fits.
function solveLine(L: number, clue: number[]): boolean {
  prepLine(L);
  if (!lineTables(L, clue)) return false;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (lineBuf[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && lineBuf[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && lineBuf[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    lineOut[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---- propagation to a fixed point, queue driven ----
let workCount = 0;
let workLimit = 4000000;

// Propagate grid in place. seedAll=true marks every line dirty.
// Returns 0 contradiction, 1 solved, 2 stuck.
function propagate(
  puz: Puzzle,
  grid: Int8Array,
  seedAll: boolean,
  seedCell: number,
): number {
  const W = puz.width;
  const H = puz.height;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedAll) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else if (seedCell >= 0) {
    rowDirty[(seedCell / W) | 0] = 1;
    colDirty[seedCell % W] = 1;
  }
  // Simple repeated sweep over dirty lines; line count <= 140, cheap.
  for (;;) {
    let anyDirty = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      anyDirty = true;
      for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x]!;
      if (++workCount > workLimit) return 2;
      if (!solveLine(W, puz.rows[y]!)) return 0;
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) {
          grid[y * W + x] = lineOut[x]!;
          colDirty[x] = 1;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      anyDirty = true;
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x]!;
      if (++workCount > workLimit) return 2;
      if (!solveLine(H, puz.cols[x]!)) return 0;
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) {
          grid[y * W + x] = lineOut[y]!;
          rowDirty[y] = 1;
        }
      }
    }
    if (!anyDirty) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 2;
  return 1;
}

// ---- count placements of one line (DP, capped), without generating ----
// Counting mirrors the boolean tables of solveLine, with sums capped at
// `cap`. lineBuf must hold the line. Returns the capped total number of
// placements (0 = contradiction) and leaves the count tables in fwdC/bwdC
// for filledCountAt.
// Float64 counts: for lines up to length 70 the placement count stays
// below 2^53, so counts and marginals are exact (no saturation).
const fwdC = new Float64Array((MAXK + 1) * (MAXL + 1));
const bwdC = new Float64Array((MAXK + 1) * (MAXL + 2));
function countTables(
  L: number,
  clue: number[],
  cap: number,
  withBwd = true,
): number {
  prepLine(L);
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) fwdC[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    fwdC[j * W1] = 0;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (lineBuf[i - 1] !== FILLED) v += fwdC[j * W1 + i - 1]!;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwdC[s]!;
        else if (s >= 1 && lineBuf[s - 1] !== FILLED) v += fwdC[(j - 1) * W1 + s - 1]!;
      }
      fwdC[j * W1 + i] = v > cap ? cap : v;
    }
  }
  const total = fwdC[k * W1 + L]!;
  if (total === 0 || !withBwd) return total;
  for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    bwdC[j * W2 + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (lineBuf[i] !== FILLED) v += bwdC[j * W2 + i + 1]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwdC[k * W2 + e]!;
        else if (e < L && lineBuf[e] !== FILLED) v += bwdC[(j + 1) * W2 + e + 1]!;
      }
      bwdC[j * W2 + i] = v > cap ? cap : v;
    }
  }
  return total;
}

// Placements (capped) that cover cell c, from the tables countTables left.
function filledCountAt(c: number, L: number, clue: number[], cap: number): number {
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  let sum = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0
          ? fwdC[s]!
          : s >= 1 && lineBuf[s - 1] !== FILLED
            ? fwdC[j * W1 + s - 1]!
            : 0;
      if (left === 0) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwdC[k * W2 + e]!
          : e < L && lineBuf[e] !== FILLED
            ? bwdC[(j + 1) * W2 + e + 1]!
            : 0;
      if (right === 0) continue;
      sum += left * right;
      if (sum >= cap) return cap;
    }
  }
  return sum;
}

// ---- enumerate placements of one line, capped ----
// current: Int8Array of length L (the line's present cells).
// Collects up to `limit` patterns (each an Int8Array of FILLED/EMPTY).
// Returns patterns found; if return length == limit the true count may be
// larger (enumeration stopped early).
const patBuf = new Int8Array(MAXL);
function enumPatterns(
  current: Int8Array,
  L: number,
  clue: number[],
  limit: number,
  out: Int8Array[],
): void {
  const k = clue.length;
  // suffix minimum lengths: suf[j] = cells needed for blocks j..k-1 incl gaps
  const suf = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1]! + clue[j]! + (j < k - 1 ? 1 : 0);
  const rec = (j: number, pos: number): void => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < L; i++) {
        if (current[i] === FILLED) return;
        patBuf[i] = EMPTY;
      }
      out.push(patBuf.slice(0, L));
      return;
    }
    const len = clue[j]!;
    const maxStart = L - suf[j]!;
    for (let s = pos; s <= maxStart; s++) {
      // cells [pos, s) become empty: a FILLED there forbids larger s too
      if (s > pos && current[s - 1] === FILLED) break;
      if (current[s] === EMPTY && false) continue;
      // block [s, s+len): no EMPTY inside
      let ok = true;
      for (let i = s; i < s + len; i++) {
        if (current[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) {
        if (current[s] === EMPTY) {
          // this start impossible; a FILLED before s may still bound loop
          continue;
        }
        continue;
      }
      const after = s + len;
      // separator cell after block must not be FILLED
      if (after < L && current[after] === FILLED && j < k - 1) {
        // separator forced empty but is filled: this start invalid, and
        // shifting right keeps the same filled separator only if it moves
        // past it; simply continue.
      }
      if (after < L && j < k - 1 && current[after] === FILLED) continue;
      for (let i = pos; i < s; i++) patBuf[i] = EMPTY;
      for (let i = s; i < after; i++) patBuf[i] = FILLED;
      if (j < k - 1) {
        // consume the separator cell after the block
        if (after < L) patBuf[after] = EMPTY;
        rec(j + 1, after + 1);
      } else {
        // last block: the tail scan starts right after it, so a known
        // filled cell there is checked, never overwritten with empty
        rec(j + 1, after);
      }
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
}

// ---- propagation with explicit dirty sets ----
function propagate2(
  puz: Puzzle,
  grid: Int8Array,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): number {
  const W = puz.width;
  const H = puz.height;
  for (;;) {
    let anyDirty = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      anyDirty = true;
      for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x]!;
      if (++workCount > workLimit) return 2;
      if (!solveLine(W, puz.rows[y]!)) return 0;
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) {
          grid[y * W + x] = lineOut[x]!;
          colDirty[x] = 1;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      anyDirty = true;
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x]!;
      if (++workCount > workLimit) return 2;
      if (!solveLine(H, puz.cols[x]!)) return 0;
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) {
          grid[y * W + x] = lineOut[y]!;
          rowDirty[y] = 1;
        }
      }
    }
    if (!anyDirty) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 2;
  return 1;
}

// ---- probing: try each unknown cell both ways with propagation ----
// Grid must already be propagated. A value whose trial contradicts is
// ruled out; cells both trials agree on are kept. Passes repeat until a
// full pass moves nothing. Returns 0 contradiction, 1 solved, 2 stuck.
function probe(puz: Puzzle, grid: Int8Array): number {
  const W = puz.width;
  const H = puz.height;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (workCount > workLimit) return 2;
      const cy = (cell / W) | 0;
      const cx = cell % W;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const rdA = new Uint8Array(H);
      const cdA = new Uint8Array(W);
      rdA[cy] = 1;
      cdA[cx] = 1;
      const stA = propagate2(puz, gA, rdA, cdA);
      if (stA === 1) {
        grid.set(gA);
        return 1;
      }
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const rdB = new Uint8Array(H);
      const cdB = new Uint8Array(W);
      rdB[cy] = 1;
      cdB[cx] = 1;
      const stB = propagate2(puz, gB, rdB, cdB);
      if (stB === 1) {
        // a completed grid from the empty trial is a valid solution
        // regardless of how the filled trial ended
        grid.set(gB);
        return 1;
      }
      if (stA === 0 && stB === 0) return 0;
      if (stA === 0) {
        grid.set(gB);
        moved = true;
        continue;
      }
      if (stB === 0) {
        grid.set(gA);
        moved = true;
        continue;
      }
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      let merged = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
          grid[i] = gA[i]!;
          rd[(i / W) | 0] = 1;
          cd[i % W] = 1;
          merged = true;
        }
      }
      if (merged) {
        moved = true;
        const st = propagate2(puz, grid, rd, cd);
        if (st !== 2) return st;
      }
    }
    if (!moved) return 2;
  }
}

// ---- search: branch on the line with the fewest placements ----
const PAT_LIMIT = 24;
let curStrat = 0;
// Fixed-seed PRNG (mulberry32): deterministic across runs, used only to
// vary branch order between attempts.
let rngState = 1;
function rnd(): number {
  rngState = (rngState + 0x6d2b79f5) | 0;
  let t = rngState;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function search(puz: Puzzle, grid: Int8Array, depth: number): Int8Array | null {
  if (workCount > workLimit) return null;
  if (curStrat >= 2) {
    // cell mode: first unknown cell of the line with fewest unknowns
    const Wc = puz.width;
    const Hc = puz.height;
    let bestU = Infinity;
    let bRow = true;
    let bIdx = -1;
    let bPos = -1;
    for (let y = 0; y < Hc; y++) {
      let u = 0;
      let first = -1;
      for (let x = 0; x < Wc; x++) {
        if (grid[y * Wc + x] === UNKNOWN) {
          u++;
          if (first < 0) first = x;
        }
      }
      if (u > 0 && u < bestU) {
        bestU = u;
        bRow = true;
        bIdx = y;
        bPos = first;
      }
    }
    for (let x = 0; x < Wc; x++) {
      let u = 0;
      let first = -1;
      for (let y = 0; y < Hc; y++) {
        if (grid[y * Wc + x] === UNKNOWN) {
          u++;
          if (first < 0) first = y;
        }
      }
      if (u > 0 && u < bestU) {
        bestU = u;
        bRow = false;
        bIdx = x;
        bPos = first;
      }
    }
    if (bIdx < 0) return grid;
    if (curStrat === 3) {
      // random unknown cell of that line, random value order
      const positions: number[] = [];
      const L = bRow ? Wc : Hc;
      for (let p = 0; p < L; p++) {
        const c = bRow ? bIdx * Wc + p : p * Wc + bIdx;
        if (grid[c] === UNKNOWN) positions.push(p);
      }
      bPos = positions[(rnd() * positions.length) | 0]!;
    }
    const cell = bRow ? bIdx * Wc + bPos : bPos * Wc + bIdx;
    let order = curStrat === 2 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    if (curStrat === 3) order = rnd() < 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const g = grid.slice();
      g[cell] = v;
      const rd = new Uint8Array(Hc);
      const cd = new Uint8Array(Wc);
      rd[(cell / Wc) | 0] = 1;
      cd[cell % Wc] = 1;
      const st = propagate2(puz, g, rd, cd);
      if (st === 0) continue;
      if (st === 1) return g;
      const r = search(puz, g, depth + 1);
      if (r) return r;
      if (workCount > workLimit) return null;
    }
    return null;
  }
  const W = puz.width;
  const H = puz.height;
  // pick best row or column by placement count only (counting DP, capped);
  // placements are generated afterwards, for the chosen line alone
  let bestIsRow = true;
  let bestIdx = -1;
  let bestCount = Infinity;
  let bestUnk = Infinity;
  // among lines whose count saturates the cap, prefer fewer unknowns
  // (the more constrained line) over plain scan order
  const better = (cnt: number, unk: number): boolean =>
    cnt < bestCount ||
    (cnt === bestCount && cnt > PAT_LIMIT && unk < bestUnk);
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      lineBuf[x] = grid[y * W + x]!;
      if (lineBuf[x] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    const cnt = countTables(W, puz.rows[y]!, PAT_LIMIT + 1, false);
    if (cnt === 0) return null;
    if (better(cnt, unk)) {
      bestCount = cnt;
      bestUnk = unk;
      bestIsRow = true;
      bestIdx = y;
      if (bestCount === 2) break;
    }
  }
  if (bestCount !== 2) {
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x]!;
        if (lineBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      const cnt = countTables(H, puz.cols[x]!, PAT_LIMIT + 1, false);
      if (cnt === 0) return null;
      if (better(cnt, unk)) {
        bestCount = cnt;
        bestUnk = unk;
        bestIsRow = false;
        bestIdx = x;
        if (bestCount === 2) break;
      }
    }
  }
  if (bestIdx < 0) return grid; // no unknowns
  if (bestCount <= PAT_LIMIT) {
    // generate the chosen line's placements and branch over them
    // (shuffled order in strategy 1)
    const L0 = bestIsRow ? W : H;
    const curLine = new Int8Array(L0);
    if (bestIsRow) {
      for (let x = 0; x < W; x++) curLine[x] = grid[bestIdx * W + x]!;
    } else {
      for (let y = 0; y < H; y++) curLine[y] = grid[y * W + bestIdx]!;
    }
    const pats: Int8Array[] = [];
    enumPatterns(
      curLine,
      L0,
      bestIsRow ? puz.rows[bestIdx]! : puz.cols[bestIdx]!,
      PAT_LIMIT + 1,
      pats,
    );
    if (pats.length === 0) return null;
    if (curStrat === 1) {
      for (let i = pats.length - 1; i > 0; i--) {
        const j = (rnd() * (i + 1)) | 0;
        const tmp = pats[i]!;
        pats[i] = pats[j]!;
        pats[j] = tmp;
      }
    }
    for (const pat of pats) {
      const g = grid.slice();
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      if (bestIsRow) {
        for (let x = 0; x < W; x++) {
          if (g[bestIdx * W + x] !== pat[x]) {
            g[bestIdx * W + x] = pat[x]!;
            cd[x] = 1;
          }
        }
        rd[bestIdx] = 1;
      } else {
        for (let y = 0; y < H; y++) {
          if (g[y * W + bestIdx] !== pat[y]) {
            g[y * W + bestIdx] = pat[y]!;
            rd[y] = 1;
          }
        }
        cd[bestIdx] = 1;
      }
      const st = propagate2(puz, g, rd, cd);
      if (st === 0) continue;
      if (st === 1) return g;
      const r = search(puz, g, depth + 1);
      if (r) return r;
      if (workCount > workLimit) return null;
    }
    return null;
  }
  // too many placements on every line: branch on one cell of the best
  // line, chosen by the exact placement counts (counting DP marginals)
  // for the most even filled/empty split
  const L = bestIsRow ? W : H;
  const clueB = bestIsRow ? puz.rows[bestIdx]! : puz.cols[bestIdx]!;
  if (bestIsRow) {
    for (let x = 0; x < W; x++) lineBuf[x] = grid[bestIdx * W + x]!;
  } else {
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + bestIdx]!;
  }
  const BIGCAP = Number.MAX_SAFE_INTEGER;
  const totalP = countTables(L, clueB, BIGCAP);
  if (totalP === 0) return null;
  let cellPos = -1;
  let cellFilled = 0;
  let bestSplit = -1;
  for (let p = 0; p < L; p++) {
    if (lineBuf[p] !== UNKNOWN) continue;
    const f = filledCountAt(p, L, clueB, BIGCAP);
    const split = Math.min(f, totalP - f);
    if (split > bestSplit) {
      bestSplit = split;
      cellPos = p;
      cellFilled = f;
    }
  }
  if (cellPos < 0) return null;
  const cell = bestIsRow ? bestIdx * W + cellPos : cellPos * W + bestIdx;
  let order =
    cellFilled * 2 >= totalP ? [FILLED, EMPTY] : [EMPTY, FILLED];
  if (curStrat === 1 && rnd() < 0.5) order = [order[1]!, order[0]!];
  for (const v of order) {
    const g = grid.slice();
    g[cell] = v;
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    rd[(cell / W) | 0] = 1;
    cd[cell % W] = 1;
    const st = propagate2(puz, g, rd, cd);
    if (st === 0) continue;
    if (st === 1) return g;
    const r = search(puz, g, depth + 1);
    if (r) return r;
    if (workCount > workLimit) return null;
  }
  return null;
}

function solvePuzzle(puz: Puzzle): Int8Array {
  workCount = 0;
  const area = puz.width * puz.height;
  const grid = new Int8Array(area);
  workLimit = workCount + 100000 + area * 50;
  const st = propagate(puz, grid, true, -1);
  if (st === 1) return grid;
  if (st !== 2) return grid;
  // Large boards that propagation leaves wide open: give plain cell
  // branching a short head start before probing, which buys few cells
  // there. If it does not finish, fall through to the usual order on the
  // original propagated grid.
  if (area > 2200) {
    curStrat = 2;
    rngState = (0x9e3779b9 ^ (7 * 0x85ebca6b) ^ area) | 0;
    workLimit = workCount + 12000;
    const early = search(puz, grid.slice(), 0);
    if (early) return early;
  }
  // One probing phase at the root: cheap on medium puzzles and often
  // decisive there; capped harder on the largest ones, where a pass
  // buys few cells.
  workLimit = workCount + (area <= 2200 ? 500000 : 50000);
  const pst = probe(puz, grid);
  if (pst === 1) return grid;
  if (pst === 0) return grid;
  // Several deterministic strategies, each with its own work slice: the
  // puzzles that yield at all tend to yield early, so breadth of approach
  // beats depth on any single one. Slices are counted in line solves.
  const root = grid.slice();
  const slice = area <= 900 ? 25000 : area <= 2200 ? 30000 : 16000;
  for (let attempt = 0; attempt < 4; attempt++) {
    curStrat = attempt % 4;
    rngState = (0x9e3779b9 ^ ((attempt + 1) * 0x85ebca6b) ^ area) | 0;
    workLimit = workCount + slice;
    const r = search(puz, root.slice(), 0);
    if (r) return r;
  }
  curStrat = 0;
  return grid; // best effort: caller renders unknowns as empty
}

// ---- main ----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puz = parsePuzzle(text);
  const grid = solvePuzzle(puz);
  const rows: string[] = [];
  for (let y = 0; y < puz.height; y++) {
    let s = '';
    for (let x = 0; x < puz.width; x++) {
      s += grid[y * puz.width + x] === FILLED ? '#' : '.';
    }
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
