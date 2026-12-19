// Run with node --test web/test_prefilter.mjs. No model, network or GPU required.
// The prefilter (solve({prefilter: A}) with a scoreQ network) against the plain search, with a toy network whose move
// head is exact: q = the true change of its excess. Then the proxy is the child's exact score, so the prefilter at any
// A >= 1 keeps the plain search's beam whenever the beam is no wider than the scored set (and at A >= 3 always).
import assert from "node:assert/strict";
import { test } from "node:test";
import { Solver, N_FEATURES, QPAD, features, replay, isGoal, windowIndices, manhattan } from "./solver.mjs";

const OFF = 4;   // OFFSET_SCALE

// The board back from the features (channels 0, 1: dx / 4, dy / 4 to the tile's goal; channel 3: blank).
function cellsOf(x, p, n) {
  const N = n * n, base = p * N_FEATURES * N, out = new Array(N);
  for (let i = 0; i < N; i++) {
    if (x[base + 3 * N + i] === 1) { out[i] = 0; continue; }
    const r = Math.floor(i / n) + Math.round(x[base + N + i] * OFF), c = (i % n) + Math.round(x[base + i] * OFF);
    out[i] = r * n + c + 1;
  }
  return out;
}
const WEIGHTS = Array.from({ length: 400 }, (_, i) => (i * 2654435761) % 1000 + 1);
// excess: a board-dependent multiple of 1/8 below 2 (exact in float32, and so are its differences)
const excess = (b) => { let s = 0; for (let i = 0; i < b.length; i++) s += b[i] * WEIGHTS[i]; return (s % 16) / 8; };
const DR = [1, -1, 0, 0], DC = [0, 0, 1, -1];

function toy(n, { exact = true } = {}) {
  const calls = { plain: 0, q: 0, positions: 0 };
  const score = async (x, count) => {
    calls.plain++; calls.positions += count;
    const out = new Float32Array(count);
    for (let p = 0; p < count; p++) out[p] = excess(cellsOf(x, p, n));
    return out;
  };
  const scoreQ = async (x, w1, w2, count) => {
    calls.q++; calls.positions += count;
    assert.equal(w1.length, 9 * count); assert.equal(w2.length, 25 * count);
    const ex = new Float32Array(count), q = new Float32Array(4 * count);
    for (let p = 0; p < count; p++) {
      const b = cellsOf(x, p, n), z = b.indexOf(0), m = n + 2 * QPAD;
      assert.equal(w2[25 * p + 12], (Math.floor(z / n) + QPAD) * m + (z % n) + QPAD);   // the window's centre is the blank
      ex[p] = excess(b);
      if (!exact) continue;
      for (let k = 0; k < 4; k++) {
        const rr = Math.floor(z / n) + DR[k], cc = (z % n) + DC[k];
        if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
        const c = b.slice(), to = rr * n + cc;
        c[z] = c[to]; c[to] = 0;
        q[4 * p + k] = excess(c) - ex[p];
      }
    }
    return { excess: ex, q };
  };
  return { score, scoreQ, calls };
}

let seed = 7;
const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
function walk(n, steps) {
  const b = Array.from({ length: n * n }, (_, i) => (i + 1) % (n * n));
  let z = n * n - 1;
  for (let s = 0; s < steps; s++) {
    const k = Math.floor(rnd() * 4), rr = Math.floor(z / n) + DR[k], cc = (z % n) + DC[k];
    if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
    const to = rr * n + cc; b[z] = b[to]; b[to] = 0; z = to;
  }
  return b;
}
const ok = (b, n, r) => { assert.ok(r); const e = replay(b, n, r.moves); assert.ok(e && isGoal(e)); assert.equal(r.length, r.moves.length); };

test("windowIndices: 3x3 and 5x5 windows around the blank in the map padded by 2, row by row", () => {
  const n = 4, m = n + 4, w1 = new Int32Array(18), w2 = new Int32Array(50);
  windowIndices(new Int32Array([0, 15]), 2, n, w1, w2);
  assert.deepEqual([...w1.subarray(0, 9)], [1 * m + 1, 1 * m + 2, 1 * m + 3, 2 * m + 1, 2 * m + 2, 2 * m + 3, 3 * m + 1, 3 * m + 2, 3 * m + 3]);
  assert.equal(w2[0], 0); assert.equal(w2[12], 2 * m + 2); assert.equal(w2[24], 4 * m + 4);
  assert.equal(w2[25 + 12], 5 * m + 5); assert.equal(w2[25 + 24], 7 * m + 7);
});

test("features of a board decode back to it (the toy network's assumption)", () => {
  for (const n of [3, 5, 8]) {
    const b = walk(n, 200), { x } = features(Uint8Array.from(b), 1, n);
    assert.deepEqual(cellsOf(x, 0, n), b);
  }
});

test("exact head: the prefilter keeps the plain beam (A = 3) and solves validly at A = 1 and 1.2 with fewer positions scored", async () => {
  for (const [n, W, steps] of [[4, 30, 80], [5, 80, 120], [6, 120, 150]]) {
    for (let t = 0; t < 3; t++) {
      const b = walk(n, steps);
      const T = toy(n), S = new Solver(n, T.score, { scoreQ: T.scoreQ, K: 8 });
      const plain = await S.solve(b, { W });
      ok(b, n, plain);
      const p0 = T.calls.positions;
      const a3 = await S.solve(b, { W, prefilter: 3 });
      assert.equal(a3.moves, plain.moves);
      for (const A of [1, 1.2]) {
        T.calls.positions = 0;
        const r = await S.solve(b, { W, prefilter: A });
        ok(b, n, r);
        assert.ok(T.calls.positions <= 1 + Math.ceil(A * W) * r.layers + 1, `${T.calls.positions} > ceil(A W) per layer`);
        assert.ok(T.calls.positions < p0, "the prefilter must score fewer positions than the plain search");
        assert.equal(r.scored, T.calls.positions);
      }
      assert.ok(T.calls.q > 0);
    }
  }
});

test("a useless head (q = 0): every solution found replays", async () => {
  const n = 5, T = toy(n, { exact: false }), S = new Solver(n, T.score, { scoreQ: T.scoreQ, K: 4 });
  let solved = 0;
  for (let t = 0; t < 3; t++) {
    const b = walk(n, 120), r = await S.solve(b, { W: 100, prefilter: 1.2 });
    if (r) { ok(b, n, r); solved++; }   // a poor proxy may miss a solution within the cap; a found one must replay
  }
  assert.ok(solved > 0);
});

test("prefilter 0 is the plain search, and the prefilter needs scoreQ", async () => {
  const n = 4, T = toy(n), b = walk(n, 80);
  const S = new Solver(n, T.score, { scoreQ: T.scoreQ, K: 4 });
  const a = await S.solve(b, { W: 20 }), q0 = T.calls.q;
  const c = await S.solve(b, { W: 20, prefilter: 0 });
  assert.equal(a.moves, c.moves); assert.equal(T.calls.q, q0);
  await assert.rejects(new Solver(n, T.score, { K: 4 }).solve(b, { W: 20, prefilter: 1.2 }), /move head/);
  await assert.rejects(S.solve(b, { W: 20, prefilter: -1 }), /prefilter/);
});

test("a board inside the endings table needs no network call, with or without the prefilter", async () => {
  const n = 4, T = toy(n), b = walk(n, 6), S = new Solver(n, T.score, { scoreQ: T.scoreQ, K: 12 });
  ok(b, n, await S.solve(b, { W: 20, prefilter: 1.2 }));
  assert.equal(T.calls.positions, 0);
  assert.ok(manhattan(b, n) >= 0);
});

// ---------- the worker with a fake ORT that has both networks ----------
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import * as solver from "./solver.mjs";

function worker(gpu = true) {
  const messages = [], feeds = [];
  const self = { navigator: gpu ? { gpu: {} } : {}, postMessage: m => messages.push(m) };
  const plain = { run: ({ x }) => ({ excess: { data: new Float32Array(x.dims[0]) } }) };
  const withQ = { run: f => { feeds.push(f); const B = f.x.dims[0]; return { excess: { data: new Float32Array(B) }, q: { data: new Float32Array(4 * B) } }; } };
  const ort = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } },
    InferenceSession: { create: async name => (name === "model_q.onnx" ? withQ : plain) },
  };
  const source = readFileSync(new URL("./worker.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
  const api = runInNewContext(source + "\n({ idle: () => queue, scoreQ })", {
    ...solver, self, ort, Math, performance, AbortController, console, Float32Array, BigInt64Array, BigInt,
  });
  return { ...api, send: data => self.onmessage({ data }), messages, feeds };
}

test("worker: fast search offered, padded on WebGPU, benched and solved with the prefilter", async () => {
  const w = worker(true);
  w.send({ type: "init" });
  await w.idle();
  assert.equal(w.messages[0].type, "ready");
  assert.equal(w.messages[0].fast, true);
  const f = w.feeds.at(-1);
  assert.equal(f.x.dims[0], 128); assert.equal(f.w1.dims.join(), "128,9"); assert.equal(f.w2.dims.join(), "128,25");
  assert.equal(f.w1.data[9], 0n);   // padded rows point at cell 0
  w.send({ type: "bench", n: 4, Ws: [100], prefilter: 1.2 });
  await w.idle();
  const b = w.messages.at(-1);
  assert.equal(b.type, "bench"); assert.equal(b.prefilter, 1.2);
  assert.ok(b.perLayer > 0.5 && b.perLayer <= 1.2 + 1e-9 && Number.isFinite(b.layerMs[100]), JSON.stringify(b));
  const p = { n: 4, board: walk(4, 400) };   // far enough from solved that the search calls the network
  const nq = w.feeds.length;
  w.send({ type: "solve", ...p, W: 50, prefilter: 1.2 });
  await w.idle();
  const m = w.messages.at(-1);
  assert.equal(m.type, "done"); assert.equal(m.prefilter, 1.2);
  const end = solver.replay(p.board, p.n, m.result.moves);
  assert.ok(end && solver.isGoal(end));
  assert.ok(w.feeds.length > nq);
});

test("worker: no move-head network -> no fast search, and a fast request is an error", async () => {
  const w2 = (() => {   // model_q.onnx missing (404)
    const messages = [];
    const self = { navigator: {}, postMessage: m => messages.push(m) };
    const plain = { run: ({ x }) => ({ excess: { data: new Float32Array(x.dims[0]) } }) };
    const ort = { env: { wasm: {} }, Tensor: class { constructor(t, d, s) { Object.assign(this, { type: t, data: d, dims: s }); } },
      InferenceSession: { create: async name => { if (name === "model_q.onnx") throw new Error("404"); return plain; } } };
    const source = readFileSync(new URL("./worker.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
    const api = runInNewContext(source + "\n({ idle: () => queue })", { ...solver, self, ort, Math, performance, AbortController,
      console: { ...console, warn() {} }, Float32Array, BigInt64Array, BigInt });
    return { ...api, send: data => self.onmessage({ data }), messages };
  })();
  w2.send({ type: "init", prefer: "cpu" });
  w2.send({ type: "solve", ...solver.parseBoard("5 1 3 4/2 6 7 8/9 10 11 12/13 14 15 0"), W: 50, prefilter: 1.2 });
  await w2.idle();
  assert.equal(w2.messages[0].fast, false);
  assert.equal(w2.messages.at(-1).type, "error");
  assert.match(w2.messages.at(-1).message, /fast search unavailable/);
});
