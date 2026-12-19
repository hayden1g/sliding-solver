// Beam-search solver for n x n sliding puzzles, guided by a learned network. A port of train/beam_gpu.py (one board,
// network scoring, no ensembles): layered beam keeping the best W positions per depth by network score, exact
// dedup within a layer and against the last 32 layers, a K-move "endings" table (backward BFS from solved), solution
// replay. Runs in the browser and in Node: the network is passed in as `score(features, count, n) -> Promise<Float32Array>`
// returning the network's summed excess for each position (the solver adds Manhattan distance).
// Prefilter (beam_gpu.py --prefilter A --proxy head, EXPERIMENTS.md items 33, 38): with a network that has a move head,
// `scoreQ(features, w1, w2, count, n) -> Promise<{excess, q}>` (q: 4 per position, the head's predicted change of the
// excess for moves U D L R; w1 / w2: windowIndices), each child gets the proxy parent score + its change in Manhattan
// distance + the parent's q for the move, and only the best ceil(A x W) children by proxy are scored by the network.
//
// Conventions as in the repo: goal = 1..n*n-1 row-major, blank (0) bottom-right; move letters are the direction
// the TILE moves (U D L R).

export const LET = "UDLR";
const DR = [1, -1, 0, 0]; // blank moves the opposite way to the tile: U = tile below the blank moves up
const DC = [0, 0, 1, -1];
export const OFFSET_SCALE = 4.0, WALL_CLIP = 4, N_FEATURES = 12;

// ---------- board helpers ----------
export function parseBoard(text) {
  const rows = text.trim().split("/").map(r => r.trim().split(/[\s,]+/).filter(Boolean));
  for (const r of rows) for (const tok of r) if (!/^\d+$/.test(tok)) throw new Error(`"${tok}" is not a tile number`);
  for (let i = 0; i < rows.length; i++) rows[i] = rows[i].map(Number);
  const n = rows.length;
  if (n < 2 || rows.some(r => r.length !== n)) throw new Error(`expected ${n} rows of ${n} numbers separated by "/"`);
  const b = rows.flat();
  const seen = new Uint8Array(n * n);
  for (const v of b) {
    if (!Number.isInteger(v) || v < 0 || v >= n * n || seen[v]) throw new Error(`tiles must be 0..${n * n - 1}, each once`);
    seen[v] = 1;
  }
  return { n, board: b };
}

export function isSolvable(b, n) {
  const t = b.filter(v => v > 0);
  let inv = 0;
  for (let i = 0; i < t.length; i++) for (let j = i + 1; j < t.length; j++) if (t[i] > t[j]) inv++;
  if (n % 2 === 1) return inv % 2 === 0;
  const rowFromBottom = n - Math.floor(b.indexOf(0) / n);
  return (inv + rowFromBottom) % 2 === 1;
}

export function manhattan(b, n) {
  let s = 0;
  for (let i = 0; i < b.length; i++) {
    const t = b[i];
    if (t) s += Math.abs(Math.floor(i / n) - Math.floor((t - 1) / n)) + Math.abs((i % n) - ((t - 1) % n));
  }
  return s;
}

// Apply moves; returns the final board or null if a move is illegal.
export function replay(board, n, moves) {
  const b = board.slice();
  let z = b.indexOf(0);
  for (const ch of moves) {
    const k = LET.indexOf(ch);
    if (k < 0) return null;
    const rr = Math.floor(z / n) + DR[k], cc = (z % n) + DC[k];
    if (rr < 0 || rr >= n || cc < 0 || cc >= n) return null;
    const to = rr * n + cc;
    b[z] = b[to]; b[to] = 0; z = to;
  }
  return b;
}

export function isGoal(b) {
  for (let i = 0; i < b.length - 1; i++) if (b[i] !== i + 1) return false;
  return b[b.length - 1] === 0;
}

// ---------- network features (same as model.features) ----------
// Writes positions [from, to) of `cells` (Uint8/16 array, count*N) into a (count, 12, n, n) float buffer.
export function features(cells, count, n, out) {
  const N = n * n, F = N_FEATURES;
  const x = out && out.length >= count * F * N ? out : new Float32Array(count * F * N);
  const md = new Float32Array(count);
  const wall = new Float32Array(4 * N);
  for (let i = 0; i < N; i++) {
    const r = Math.floor(i / n), c = i % n;
    wall[i] = Math.min(r, WALL_CLIP) / WALL_CLIP;
    wall[N + i] = Math.min(n - 1 - r, WALL_CLIP) / WALL_CLIP;
    wall[2 * N + i] = Math.min(c, WALL_CLIP) / WALL_CLIP;
    wall[3 * N + i] = Math.min(n - 1 - c, WALL_CLIP) / WALL_CLIP;
  }
  for (let p = 0; p < count; p++) {
    const base = p * F * N, cb = p * N;
    let m = 0;
    for (let i = 0; i < N; i++) {
      const t = cells[cb + i], r = Math.floor(i / n), c = i % n;
      const tile = t > 0;
      const gr = tile ? Math.floor((t - 1) / n) : r, gc = tile ? (t - 1) % n : c;
      const dy = gr - r, dx = gc - c, d = Math.abs(dx) + Math.abs(dy);
      m += d;
      x[base + i] = dx / OFFSET_SCALE;
      x[base + N + i] = dy / OFFSET_SCALE;
      x[base + 2 * N + i] = d / OFFSET_SCALE;
      x[base + 3 * N + i] = tile ? 0 : 1;
      x[base + 4 * N + i] = tile && d === 0 ? 1 : 0;
      x[base + 5 * N + i] = tile && gr === r && gc !== c ? 1 : 0;
      x[base + 6 * N + i] = tile && gc === c && gr !== r ? 1 : 0;
      x[base + 7 * N + i] = wall[i];
      x[base + 8 * N + i] = wall[N + i];
      x[base + 9 * N + i] = wall[2 * N + i];
      x[base + 10 * N + i] = wall[3 * N + i];
      x[base + 11 * N + i] = tile
        ? Math.min(Math.min(gr, n - 1 - gr), Math.min(gc, n - 1 - gc), WALL_CLIP) / WALL_CLIP : 0;
    }
    md[p] = m;
  }
  return { x, md };
}

// The move head's window indices (web/export_onnx_q.py): for each position's blank z, the flat indices of the cells within
// 1 (w1, 9 per position) and 2 (w2, 25 per position) of it in the map padded by 2 cells, row by row.
export const QPAD = 2;
export function windowIndices(zs, count, n, w1, w2) {
  const m = n + 2 * QPAD;
  for (let p = 0; p < count; p++) {
    const zr = Math.floor(zs[p] / n) + QPAD, zc = (zs[p] % n) + QPAD;
    let j1 = p * 9, j2 = p * 25;
    for (let dr = -2; dr <= 2; dr++) for (let dc = -2; dc <= 2; dc++) {
      const v = (zr + dr) * m + zc + dc;
      w2[j2++] = v;
      if (Math.abs(dr) <= 1 && Math.abs(dc) <= 1) w1[j1++] = v;
    }
  }
}

// ---------- hashing: two 32-bit Zobrist halves, each a sum mod 2^32 (additive, as in beam_gpu.py; an XOR hash's
// collisions can be built by linear algebra), combined into a 53-bit key. Keys only prune: every ending hit is
// checked by replaying it, and every returned solution is replayed. ----------
function makeZobrist(N, seed) {
  // splitmix32-style mixer: nonlinear outputs (a linear generator such as xorshift makes XOR-Zobrist keys
  // linearly dependent, and then distinct positions collide)
  let s = seed >>> 0;
  const rnd = () => {
    s = (s + 0x9E3779B9) >>> 0;
    let x = s;
    x = Math.imul(x ^ (x >>> 16), 0x85EBCA6B);
    x = Math.imul(x ^ (x >>> 13), 0xC2B2AE35);
    return (x ^ (x >>> 16)) >>> 0;
  };
  const a = new Uint32Array(N * N), b = new Uint32Array(N * N); // [cell * N + tile]
  for (let i = 0; i < N * N; i++) { a[i] = rnd(); b[i] = rnd(); }
  return { a, b };
}
const key = (h1, h2) => h1 * 2097152 + (h2 >>> 11); // 32 + 21 bits, exact in a double
// hash half after the blank at z swaps with tile t at `to`: cell z goes 0 -> t, cell `to` goes t -> 0
const hmove = (h, A, z, to, t, N) => (h - A[z * N] - A[to * N + t] + A[z * N + t] + A[to * N]) >>> 0;

// ---------- solver ----------
export class Solver {
  constructor(n, score, { K = 12, seenLayers = 32, chunk = 4096, scoreQ = null } = {}) {
    if (!(Number.isInteger(n) && n >= 2)) throw new Error("board size must be at least 2");
    if (!(Number.isInteger(chunk) && chunk >= 1)) throw new Error("chunk must be a positive integer");
    this.n = n; this.N = n * n; this.score = score; this.seenLayers = seenLayers; this.chunk = chunk;
    this.scoreQ = scoreQ;
    this.Cells = this.N <= 256 ? Uint8Array : Uint16Array;
    this.Z = makeZobrist(this.N, 12345 + n);
    this.buildEndings(K);
  }

  hashOf(b) {
    const { a, b: bb } = this.Z, N = this.N;
    let h1 = 0, h2 = 0;
    for (let i = 0; i < N; i++) { h1 = (h1 + a[i * N + b[i]]) >>> 0; h2 = (h2 + bb[i * N + b[i]]) >>> 0; }
    return [h1, h2];
  }

  // Children of one position (cells at offset o in `src`), except undoing the previous move.
  // Calls fn(childOffsetWriter...) via a small fixed loop; hashes are updated incrementally.
  buildEndings(K) {
    const n = this.n, N = this.N, { a, b: zb } = this.Z;
    const goal = new this.Cells(N);
    for (let i = 0; i < N - 1; i++) goal[i] = i + 1;
    const [g1, g2] = this.hashOf(goal);
    const dist = new Map([[key(g1, g2), 0]]);
    let front = [{ c: goal, z: N - 1, prev: -1, h1: g1, h2: g2 }];
    for (let d = 1; d <= K; d++) {
      const next = [];
      for (const s of front) {
        const zr = Math.floor(s.z / n), zc = s.z % n;
        for (let k = 0; k < 4; k++) {
          const rr = zr + DR[k], cc = zc + DC[k];
          if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
          const to = rr * n + cc;
          if (to === s.prev) continue;
          const t = s.c[to];
          const h1 = hmove(s.h1, a, s.z, to, t, N), h2 = hmove(s.h2, zb, s.z, to, t, N);
          const kk = key(h1, h2);
          if (dist.has(kk)) continue;
          dist.set(kk, d);
          if (d < K) {
            const c = s.c.slice(); c[s.z] = t; c[to] = 0;
            next.push({ c, z: to, prev: s.z, h1, h2 });
          }
        }
      }
      front = next;
    }
    this.endings = dist;
    this.K = K;
  }

  // The endings table's moves from a position to solved, replayed: null if the table hit was a hash collision.
  verifiedTail(c, z, h1, h2) {
    const tail = this.finish(c, z, h1, h2);
    if (tail === null) return null;
    const end = replay(Array.from(c), this.n, tail);
    return end && isGoal(end) ? tail : null;
  }

  // Walk down the endings table from a position; returns move letters (or null if the table is inconsistent).
  finish(c0, z0, h10, h20) {
    const n = this.n, N = this.N, { a, b: zb } = this.Z;
    let c = c0.slice(), z = z0, h1 = h10, h2 = h20, d = this.endings.get(key(h1, h2)), out = "";
    while (d > 0) {
      let moved = false;
      const zr = Math.floor(z / n), zc = z % n;
      for (let k = 0; k < 4 && !moved; k++) {
        const rr = zr + DR[k], cc = zc + DC[k];
        if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
        const to = rr * n + cc, t = c[to];
        const n1 = hmove(h1, a, z, to, t, N), n2 = hmove(h2, zb, z, to, t, N);
        if (this.endings.get(key(n1, n2)) === d - 1) {
          c[z] = t; c[to] = 0; z = to; h1 = n1; h2 = n2; d--; out += LET[k]; moved = true;
        }
      }
      if (!moved) return null;
    }
    return out;
  }

  // Network calls for `cnt` positions in `cells` (blanks in zs): {s: score = MD + excess, q (4 per position) or null}.
  async scoreMany(cells, zs, cnt, withQ, fbuf, wbuf, signal, timing) {
    const n = this.n, N = this.N, s = new Float32Array(cnt), q = withQ ? new Float32Array(4 * cnt) : null;
    const calls = Math.ceil(cnt / this.chunk), per = Math.ceil(cnt / calls);
    for (let i = 0; i < cnt; i += per) {
      const c = Math.min(per, cnt - i);
      const { x, md } = features(cells.subarray(i * N, (i + c) * N), c, n, fbuf);
      const xs = x.subarray(0, c * N_FEATURES * N);
      const tn = performance.now();
      let ex;
      if (withQ) {
        windowIndices(zs.subarray(i, i + c), c, n, wbuf.w1, wbuf.w2);
        const r = await this.scoreQ(xs, wbuf.w1.subarray(0, 9 * c), wbuf.w2.subarray(0, 25 * c), c, n);
        ex = r.excess;
        q.set(r.q.subarray(0, 4 * c), 4 * i);
      } else ex = await this.score(xs, c, n);
      timing.ms += performance.now() - tn;
      if (signal?.aborted) throw new DOMException("aborted", "AbortError");
      for (let j = 0; j < c; j++) s[i + j] = md[j] + ex[j];
    }
    return { s, q };
  }

  // Solve one board. opts: W (beam width), cap (max depth; default 3*MD+50), prefilter (A; 0 = off, else needs scoreQ),
  // onProgress({depth, best, elapsed}), signal (AbortSignal). Returns {moves, depth} or null if no solution within the cap.
  async solve(board, { W = 1000, cap, prefilter = 0, onProgress, signal } = {}) {
    const n = this.n, N = this.N, { a, b: zb } = this.Z, Cells = this.Cells;
    if (!(Number.isInteger(W) && W >= 1)) throw new Error("beam width must be a positive integer");
    if (!(prefilter >= 0)) throw new Error("prefilter must be 0 (off) or positive");
    if (prefilter && !this.scoreQ) throw new Error("the prefilter needs a network with a move head (scoreQ)");
    const A = prefilter ? Math.max(1, Math.ceil(prefilter * W - 1e-9)) : Infinity;
    const md0 = manhattan(board, n);
    cap = cap ?? 3 * md0 + 50;
    const t0 = Date.now();
    let cells = Cells.from(board);
    let zs = new Int32Array([board.indexOf(0)]);
    let prevs = new Int32Array([-1]);
    const [r1, r2] = this.hashOf(board);
    let h1s = new Uint32Array([r1]), h2s = new Uint32Array([r2]);
    let bestLen = Infinity, best = null;
    if (this.endings.get(key(r1, r2)) !== undefined) {
      // within K moves of solved: the table's (shortest) solution, no search and no network call
      const tail = this.verifiedTail(cells, zs[0], r1, r2);
      if (tail !== null) {
        this.lastStats = { layers: 0, scored: 0, fullLayers: 0, fullScored: 0, netSeconds: 0, seconds: (Date.now() - t0) / 1000 };
        return { moves: tail, length: tail.length, md: md0, seconds: (Date.now() - t0) / 1000, ...this.lastStats };
      }
    }
    const layers = [];        // per depth: { par: Int32Array, mv: Uint8Array }
    const recent = [new Set([key(r1, r2)])];
    const maxKids = 3 * W + 4;
    let kc = new Cells(maxKids * N), kz = new Int32Array(maxKids), kp = new Int32Array(maxKids),
      k1 = new Uint32Array(maxKids), k2 = new Uint32Array(maxKids), kpar = new Int32Array(maxKids),
      kmv = new Uint8Array(maxKids), kkey = new Float64Array(maxKids), kpx = new Float32Array(maxKids);
    const fbuf = new Float32Array(this.chunk * N_FEATURES * N);
    const wbuf = prefilter ? { w1: new Int32Array(9 * this.chunk), w2: new Int32Array(25 * this.chunk) } : null;
    const timing = { ms: 0 };
    let scored = 0, fullLayers = 0, fullScored = 0;   // for the page's time estimate: time waiting for the
    // network, positions scored, and layers expanded from a full beam (W positions) with their positions scored
    let pv = null, qv = null;   // prefilter: the kept positions' scores and move-head outputs
    if (prefilter) {
      const r = await this.scoreMany(cells, zs, 1, true, fbuf, wbuf, signal, timing);
      pv = r.s; qv = r.q; scored += 1;
    }
    for (let g = 0; ; g++) {
      if (g >= Math.min(bestLen - 1, cap)) break;
      if (signal?.aborted) throw new DOMException("aborted", "AbortError");
      const P = zs.length;
      // expand + dedup within the layer (first-generated copy wins) and against recent layers
      const layerSeen = new Map();   // key -> child index (the prefilter keeps the lowest proxy of a state's copies)
      let m = 0;
      for (let p = 0; p < P; p++) {
        const z = zs[p], zr = Math.floor(z / n), zc = z % n, po = p * N;
        for (let k = 0; k < 4; k++) {
          const rr = zr + DR[k], cc = zc + DC[k];
          if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
          const to = rr * n + cc;
          if (to === prevs[p]) continue;
          const t = cells[po + to];
          const n1 = hmove(h1s[p], a, z, to, t, N), n2 = hmove(h2s[p], zb, z, to, t, N);
          const kk = key(n1, n2);
          let px = 0;
          if (prefilter) {   // tile t moves from `to` into the blank at z
            const gr = Math.floor((t - 1) / n), gc = (t - 1) % n;
            const dmd = Math.abs(gr - zr) + Math.abs(gc - zc) - Math.abs(gr - rr) - Math.abs(gc - cc);
            px = pv[p] + dmd + qv[4 * p + k];
          }
          const dup = layerSeen.get(kk);
          if (dup !== undefined) { if (prefilter && px < kpx[dup]) kpx[dup] = px; continue; }
          let old = false;
          for (const s of recent) if (s.has(kk)) { old = true; break; }
          if (old) continue;
          layerSeen.set(kk, m);
          const o = m * N;
          kc.set(cells.subarray(po, po + N), o);
          kc[o + z] = t; kc[o + to] = 0;
          kz[m] = to; kp[m] = z; k1[m] = n1; k2[m] = n2; kpar[m] = p; kmv[m] = k; kkey[m] = kk; kpx[m] = px;
          m++;
        }
      }
      if (m === 0) break;
      // endings: a child within K moves of solved gives a complete solution
      for (let i = 0; i < m; i++) {
        const d = this.endings.get(kkey[i]);
        if (d === undefined || g + 1 + d >= bestLen) continue;
        const c = kc.slice(i * N, (i + 1) * N);
        const tail = this.verifiedTail(c, kz[i], k1[i], k2[i]);   // a hash collision gives no valid tail
        if (tail === null) continue;
        bestLen = g + 1 + tail.length;
        best = { depth: g + 1, par: kpar[i], mv: kmv[i], tail };
      }
      // prefilter: only the best A children by proxy (ties by key) are scored
      let sel = null, ms = m;
      if (prefilter && m > A) {
        const po = new Int32Array(m);
        for (let i = 0; i < m; i++) po[i] = i;
        po.sort((u, v) => (kpx[u] - kpx[v]) || (kkey[u] - kkey[v]));
        sel = po.subarray(0, A);
        ms = A;
      }
      // the positions to score, contiguous (all children, or the prefilter's choice)
      let scells = kc, sz = kz;
      if (sel) {
        scells = new Cells(ms * N); sz = new Int32Array(ms);
        for (let j = 0; j < ms; j++) { const i = sel[j]; scells.set(kc.subarray(i * N, (i + 1) * N), j * N); sz[j] = kz[i]; }
      }
      // score (network excess + Manhattan) and keep the best W, ties by key; network calls of at most `chunk`
      // positions, split evenly (3000 positions with chunk 1536 -> 2 calls of 1500, not 1536 + 1464)
      const { s: ss, q: qs } = await this.scoreMany(scells, sz, ms, !!prefilter, fbuf, wbuf, signal, timing);
      const idx = j => (sel ? sel[j] : j);    // scored position j -> child index
      scored += ms;
      if (P === W) { fullLayers++; fullScored += ms; }
      const ord = new Int32Array(ms);
      for (let j = 0; j < ms; j++) ord[j] = j;
      ord.sort((u, v) => (ss[u] - ss[v]) || (kkey[idx(u)] - kkey[idx(v)]));
      const keep = Math.min(W, ms);
      const nc = new Cells(keep * N), nz = new Int32Array(keep), np = new Int32Array(keep),
        n1 = new Uint32Array(keep), n2 = new Uint32Array(keep), par = new Int32Array(keep), mv = new Uint8Array(keep);
      const rs = new Set();
      const npv = prefilter ? new Float32Array(keep) : null, nqv = prefilter ? new Float32Array(4 * keep) : null;
      for (let j = 0; j < keep; j++) {
        const i = idx(ord[j]);
        nc.set(kc.subarray(i * N, (i + 1) * N), j * N);
        nz[j] = kz[i]; np[j] = kp[i]; n1[j] = k1[i]; n2[j] = k2[i]; par[j] = kpar[i]; mv[j] = kmv[i];
        rs.add(kkey[i]);
        if (prefilter) { npv[j] = ss[ord[j]]; nqv.set(qs.subarray(4 * ord[j], 4 * ord[j] + 4), 4 * j); }
      }
      if (prefilter) { pv = npv; qv = nqv; }
      layers.push({ par, mv });
      cells = nc; zs = nz; prevs = np; h1s = n1; h2s = n2;
      recent.push(rs);
      if (recent.length > this.seenLayers) recent.shift();
      if (onProgress) onProgress({ depth: g + 1, best: bestLen, elapsed: (Date.now() - t0) / 1000, md: md0 });
    }
    this.lastStats = { layers: layers.length, scored, fullLayers, fullScored, netSeconds: timing.ms / 1000, seconds: (Date.now() - t0) / 1000 };
    if (!best) return null;
    const tail = best.tail;
    let prefix = "";
    {
      const rev = [LET[best.mv]];
      let i = best.par;
      for (let L = best.depth - 2; L >= 0; L--) { rev.push(LET[layers[L].mv[i]]); i = layers[L].par[i]; }
      prefix = rev.reverse().join("");
    }
    const moves = prefix + tail;
    const end = replay(board, n, moves);
    if (!end || !isGoal(end)) throw new Error("internal error: solution does not replay");
    return { moves, length: moves.length, md: md0, seconds: (Date.now() - t0) / 1000,
      layers: layers.length, scored, fullLayers, fullScored, netSeconds: timing.ms / 1000 };
  }
}
