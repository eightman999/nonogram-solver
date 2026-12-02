// Nonogram solver: line-automaton propagation + DFS branching on unknown cells.
//
// Why search is needed:
//   Solving each row/column in isolation and iterating to a fixpoint only
//   resolves cells that are forced by a single line's clue. Once propagation
//   stalls, every remaining unknown cell admits both values in its own line;
//   the constraint that breaks the tie lives in the crossing line, and
//   deciding which combination of line placements is globally consistent is
//   NP-complete. So when propagation leaves any cell unknown we must guess:
//   fix one cell, re-propagate, and backtrack on contradiction.
//
// Per-line propagation (forward/backward automaton DP):
//   A line's clues define a finite automaton whose state is (block index b,
//   current run length r): r = 0 means "between blocks", r > 0 means we are
//   inside block b having placed r filled cells. The forward pass computes,
//   for each position p, the set of states reachable after p cells; the
//   backward pass keeps exactly those forward states that can still reach an
//   accepting end state. A cell can then be empty iff some live state at p
//   has an "empty" transition into the backward set at p+1, and likewise for
//   filled — yielding a 2-bit possibility mask per cell. If a cell's mask is
//   a single bit the value is forced; if it is empty the line contradicts and
//   the whole branch is dead.
//
// Branching heuristic:
//   We branch on a cell taken from the line (row or column) with the fewest
//   remaining unknowns. That line has the fewest alternative placements left,
//   so fixing one of its cells propagates the hardest: it prunes the most
//   placements there and, through the crossing lines, exposes contradictions
//   earliest. Fewest-unknowns is a cheap surrogate for smallest effective
//   branching factor and keeps the DFS shallow.
//
// Determinism vs. wall clock:
//   The search itself is deterministic in structure: a fixed DFS order
//   (empty child pushed first, so filled is explored first) and a fixed node
//   budget decide exactly which subtree is explored, independent of machine
//   speed. The wall clock (DEADLINE) is used only as a safety stop so the run
//   stays inside the set's 60 s budget — it can truncate the tail of the
//   search on a slow machine, but never changes the order in which nodes are
//   visited.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEADLINE = Date.now() + 52_000;

// Automaton state = (block index b, run length r): r=0 means "between blocks"
// (last cell empty or start), r>0 means inside block b with r cells filled.
// Keyed by b*128+r since clue values <= 70.
const stateKey = (b: number, r: number) => b * 128 + r;

// For one line (cells: -1 unknown, 0 empty, 1 filled) and its clue blocks,
// compute per-cell possibility masks via forward/backward automaton DP.
// Returns null on contradiction, else array of masks (bit0: empty possible,
// bit1: filled possible).
function lineMasks(cells: Int8Array, clue: number[]): Int8Array[] | null {
  const n = cells.length, B = clue.length;
  // states indexed [pos][b][r] flattened; r ranges 0..clue[b] (for b<B), plus terminal b=B,r=0
  let fwd: Set<number>[] = Array.from({ length: n + 1 }, () => new Set());
  fwd[0]!.add(stateKey(0, 0));
  const step = (set: Set<number>, pos: number, filled: boolean, out: Set<number>) => {
    for (const s of set) {
      const b = Math.floor(s / 128), r = s % 128;
      if (filled) {
        if (b < B && r < clue[b]!) out.add(stateKey(b, r + 1));
      } else {
        if (r === 0) out.add(stateKey(b, 0));
        else if (b < B && r === clue[b]) out.add(stateKey(b + 1, 0));
      }
    }
  };
  for (let p = 0; p < n; p++) {
    const c = cells[p]!;
    if (c !== 0) step(fwd[p]!, p, true, fwd[p + 1]!);
    if (c !== 1) step(fwd[p]!, p, false, fwd[p + 1]!);
    if (fwd[p + 1]!.size === 0) return null;
  }
  const bwd = backwardStates(cells, clue, fwd);
  if (!bwd) return null;
  const masks: Int8Array[] = [];
  for (let p = 0; p < n; p++) {
    let canE = false, canF = false;
    for (const s of bwd[p]!) {
      const b = Math.floor(s / 128), r = s % 128;
      if (cells[p] !== 1) {
        let t = -1;
        if (r === 0) t = stateKey(b, 0);
        else if (b < B && r === clue[b]) t = stateKey(b + 1, 0);
        if (t >= 0 && bwd[p + 1]!.has(t)) canE = true;
      }
      if (cells[p] !== 0 && b < B && r < clue[b]! && bwd[p + 1]!.has(stateKey(b, r + 1))) canF = true;
    }
    if (!canE && !canF) return null;
    masks.push(new Int8Array([canE ? 1 : 0, canF ? 1 : 0]));
  }
  return masks;
}

// Backward pass of the line DP: seed bwd[n] with the accepting end states,
// then at each position keep only the forward-reachable states that can still
// reach an accepting state. Returns null on contradiction.
function backwardStates(cells: Int8Array, clue: number[], fwd: Set<number>[]): Set<number>[] | null {
  const n = cells.length, B = clue.length;
  // accept: state (B,0) or (B-1, clue[B-1]) at end (last block exactly closed by edge)
  const accept = new Set<number>();
  if (B === 0) accept.add(stateKey(0, 0));
  else { accept.add(stateKey(B, 0)); accept.add(stateKey(B - 1, clue[B - 1]!)); }
  const bwd: Set<number>[] = Array.from({ length: n + 1 }, () => new Set());
  for (const s of fwd[n]!) if (accept.has(s)) bwd[n]!.add(s);
  if (bwd[n]!.size === 0) return null;
  for (let p = n - 1; p >= 0; p--) {
    const c = cells[p]!;
    // for each state in fwd[p], test transitions into bwd[p+1]
    for (const s of fwd[p]!) {
      const b = Math.floor(s / 128), r = s % 128;
      let ok = false;
      if (c !== 1) { // empty transition
        let t = -1;
        if (r === 0) t = stateKey(b, 0);
        else if (b < B && r === clue[b]) t = stateKey(b + 1, 0);
        if (t >= 0 && bwd[p + 1]!.has(t)) ok = true;
      }
      if (!ok && c !== 0) { // filled transition
        if (b < B && r < clue[b]! && bwd[p + 1]!.has(stateKey(b, r + 1))) ok = true;
      }
      if (ok) bwd[p]!.add(s);
    }
    if (bwd[p]!.size === 0) return null;
  }
  return bwd;
}

type Grid = Int8Array; // H*W, -1/0/1

function propagate(g: Grid, W: number, H: number, rows: number[][], cols: number[][]): Grid | null {
  const grid = new Int8Array(g);
  const rowCells = new Int8Array(W), colCells = new Int8Array(H);
  const dirtyRows = new Set<number>(), dirtyCols = new Set<number>();
  for (let y = 0; y < H; y++) dirtyRows.add(y);
  for (let x = 0; x < W; x++) dirtyCols.add(x);
  while (dirtyRows.size || dirtyCols.size) {
    while (dirtyRows.size) {
      const y = dirtyRows.values().next().value as number; dirtyRows.delete(y);
      for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x]!;
      const rowMasks = lineMasks(rowCells, rows[y]!);
      if (!rowMasks) return null;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === -1) {
          if (rowMasks[x]![0] && !rowMasks[x]![1]) { grid[y * W + x] = 0; dirtyCols.add(x); }
          else if (rowMasks[x]![1] && !rowMasks[x]![0]) { grid[y * W + x] = 1; dirtyCols.add(x); }
        }
      }
    }
    while (dirtyCols.size) {
      const x = dirtyCols.values().next().value as number; dirtyCols.delete(x);
      for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x]!;
      const colMasks = lineMasks(colCells, cols[x]!);
      if (!colMasks) return null;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === -1) {
          if (colMasks[y]![0] && !colMasks[y]![1]) { grid[y * W + x] = 0; dirtyRows.add(y); }
          else if (colMasks[y]![1] && !colMasks[y]![0]) { grid[y * W + x] = 1; dirtyRows.add(y); }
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
