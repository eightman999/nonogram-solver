// Nonogram solver: line-automaton propagation + DFS branching on unknown cells.
// Deterministic: fixed branching order, node budgets only (wall clock used
// solely as a safety stop to stay inside the set's 60 s budget).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEADLINE = Date.now() + 52_000;

// For one line (cells: -1 unknown, 0 empty, 1 filled) and its clue blocks,
// compute per-cell possibility masks via forward/backward automaton DP.
// Automaton state = (block index b, run length r): r=0 means "between blocks"
// (last cell empty or start), r>0 means inside block b with r cells filled.
// Returns null on contradiction, else array of masks (bit0: empty possible,
// bit1: filled possible).
function lineMasks(cells: Int8Array, clue: number[]): Int8Array[] | null {
  const n = cells.length, B = clue.length;
  // states indexed [pos][b][r] flattened; r ranges 0..clue[b] (for b<B), plus terminal b=B,r=0
  // We use maps keyed by b*(64)+r since clue values <= 70.
  const key = (b: number, r: number) => b * 128 + r;
  let fwd: Set<number>[] = Array.from({ length: n + 1 }, () => new Set());
  fwd[0]!.add(key(0, 0));
  const step = (set: Set<number>, pos: number, filled: boolean, out: Set<number>) => {
    for (const s of set) {
      const b = Math.floor(s / 128), r = s % 128;
      if (filled) {
        if (b < B && r < clue[b]!) out.add(key(b, r + 1));
      } else {
        if (r === 0) out.add(key(b, 0));
        else if (b < B && r === clue[b]) out.add(key(b + 1, 0));
      }
    }
  };
  for (let p = 0; p < n; p++) {
    const c = cells[p]!;
    if (c !== 0) step(fwd[p]!, p, true, fwd[p + 1]!);
    if (c !== 1) step(fwd[p]!, p, false, fwd[p + 1]!);
    if (fwd[p + 1]!.size === 0) return null;
  }
  // accept: state (B,0) or (B-1, clue[B-1]) at end (last block exactly closed by edge)
  const accept = new Set<number>();
  if (B === 0) accept.add(key(0, 0));
  else { accept.add(key(B, 0)); accept.add(key(B - 1, clue[B - 1]!)); }
  let bwd: Set<number>[] = Array.from({ length: n + 1 }, () => new Set());
  for (const s of fwd[n]!) if (accept.has(s)) bwd[n]!.add(s);
  if (bwd[n]!.size === 0) return null;
  for (let p = n - 1; p >= 0; p--) {
    const c = cells[p]!;
    const tmp = new Set<number>();
    if (c !== 0) step(new Set([0]), p, true, tmp); // placeholder, replaced below
    // recompute predecessors: for each state in fwd[p], test transitions into bwd[p+1]
    for (const s of fwd[p]!) {
      const b = Math.floor(s / 128), r = s % 128;
      let ok = false;
      if (c !== 1) { // empty transition
        let t = -1;
        if (r === 0) t = key(b, 0);
        else if (b < B && r === clue[b]) t = key(b + 1, 0);
        if (t >= 0 && bwd[p + 1]!.has(t)) ok = true;
      }
      if (!ok && c !== 0) { // filled transition
        if (b < B && r < clue[b]! && bwd[p + 1]!.has(key(b, r + 1))) ok = true;
      }
      if (ok) bwd[p]!.add(s);
    }
    if (bwd[p]!.size === 0) return null;
  }
  const masks: Int8Array[] = [];
  for (let p = 0; p < n; p++) {
    let canE = false, canF = false;
    for (const s of bwd[p]!) {
      const b = Math.floor(s / 128), r = s % 128;
      if (cells[p] !== 1) {
        let t = -1;
        if (r === 0) t = key(b, 0);
        else if (b < B && r === clue[b]) t = key(b + 1, 0);
        if (t >= 0 && bwd[p + 1]!.has(t)) canE = true;
      }
      if (cells[p] !== 0 && b < B && r < clue[b]! && bwd[p + 1]!.has(key(b, r + 1))) canF = true;
    }
    if (!canE && !canF) return null;
    masks.push(new Int8Array([canE ? 1 : 0, canF ? 1 : 0]));
  }
  return masks;
}

type Grid = Int8Array; // H*W, -1/0/1

function propagate(g: Grid, W: number, H: number, rows: number[][], cols: number[][]): Grid | null {
  const grid = new Int8Array(g);
  const rowCells = new Int8Array(W), colCells = new Int8Array(H);
  const dirtyR = new Set<number>(), dirtyC = new Set<number>();
  for (let y = 0; y < H; y++) dirtyR.add(y);
  for (let x = 0; x < W; x++) dirtyC.add(x);
  while (dirtyR.size || dirtyC.size) {
    while (dirtyR.size) {
      const y = dirtyR.values().next().value as number; dirtyR.delete(y);
      for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x]!;
      const m = lineMasks(rowCells, rows[y]!);
      if (!m) return null;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === -1) {
          if (m[x]![0] && !m[x]![1]) { grid[y * W + x] = 0; dirtyC.add(x); }
          else if (m[x]![1] && !m[x]![0]) { grid[y * W + x] = 1; dirtyC.add(x); }
        }
      }
    }
    while (dirtyC.size) {
      const x = dirtyC.values().next().value as number; dirtyC.delete(x);
      for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x]!;
      const m = lineMasks(colCells, cols[x]!);
      if (!m) return null;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === -1) {
          if (m[y]![0] && !m[y]![1]) { grid[y * W + x] = 0; dirtyR.add(y); }
          else if (m[y]![1] && !m[y]![0]) { grid[y * W + x] = 1; dirtyR.add(y); }
        }
      }
    }
  }
  return grid;
}

function solve(W: number, H: number, rows: number[][], cols: number[][], budget: { nodes: number }): Grid | null {
  const start = new Int8Array(W * H).fill(-1);
  const stack: Grid[] = [start];
  while (stack.length) {
    if (--budget.nodes < 0 || Date.now() > DEADLINE) return null;
    const cur = stack.pop()!;
    const g = propagate(cur, W, H, rows, cols);
    if (!g) continue;
    // pick the unknown cell in the most constrained line (fewest unknowns)
    let bestIdx = -1, bestScore = Infinity;
    for (let y = 0; y < H; y++) {
      let unk = 0, first = -1;
      for (let x = 0; x < W; x++) if (g[y * W + x] === -1) { unk++; if (first < 0) first = y * W + x; }
      if (unk && unk < bestScore) { bestScore = unk; bestIdx = first; }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0, first = -1;
      for (let y = 0; y < H; y++) if (g[y * W + x] === -1) { unk++; if (first < 0) first = y * W + x; }
      if (unk && unk < bestScore) { bestScore = unk; bestIdx = first; }
    }
    if (bestIdx === -1) return g;
    const gE = new Int8Array(g); gE[bestIdx] = 0;
    const gF = new Int8Array(g); gF[bestIdx] = 1;
    stack.push(gE, gF);
  }
  return null;
}

const ids = readdirSync(I).sort();
// smaller puzzles first to bank points early
const parsed = ids.map((id) => {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').split('\n').filter((s) => s.trim().length);
  const [W, H] = lines[0]!.split(' ').map(Number) as [number, number];
  const rows = lines.slice(1, 1 + H).map((s) => s.split(' ').map(Number));
  const cols = lines.slice(1 + H, 1 + H + W).map((s) => s.split(' ').map(Number));
  return { id, W, H, rows, cols };
}).sort((a, b) => a.W * a.H - b.W * b.H);

for (const p of parsed) {
  let out: string[];
  const sol = Date.now() < DEADLINE ? solve(p.W, p.H, p.rows, p.cols, { nodes: 2_000_000 }) : null;
  if (sol) out = Array.from({ length: p.H }, (_, y) => Array.from({ length: p.W }, (_, x) => (sol[y * p.W + x] === 1 ? '#' : '.')).join(''));
  else out = Array.from({ length: p.H }, () => '.'.repeat(p.W)); // valid format, no points
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), out.join('\n') + '\n');
}
