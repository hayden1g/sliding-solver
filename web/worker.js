// Web worker: loads the network with ONNX Runtime Web (WebGPU if the browser has it, else WebAssembly on the CPU)
// and runs the beam search, so the page stays responsive. Messages in: {type:"init"} | {type:"bench", n, Ws} |
// {type:"solve", n, board, W, prefilter} | {type:"cancel"}. Messages out: {type:"ready", backend, adapter, fast} |
// {type:"bench", n, layerMs: {W: ms}, ...} | {type:"progress", ...} | {type:"done", result} |
// {type:"cancelled", for} | {type:"error", for, message} (for = the request type that failed).
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.mjs";
import { Solver, features, windowIndices, N_FEATURES } from "./solver.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
// threads need a cross-origin-isolated page (COOP/COEP headers); GitHub Pages is not, so it runs single-threaded there
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(8, (self.navigator.hardwareConcurrency || 2) - 1)) : 1;

const MODEL = "model.onnx";
// The same network with its move head (v28h: v28_joint's scores + the head of EXPERIMENTS.md item 38), for the fast
// search (prefilter): web/export_onnx_q.py. Optional: without it the page offers the plain search only.
const MODEL_Q = "model_q.onnx";
// web/bench.html, RX 9070 XT (Dec 12 2026): NHWC + full graph optimisation is as fast as or slightly faster than the
// defaults; IO binding (GPU input/output buffers) gained nothing, so tensors stay on the CPU side.
const EP_OPTIONS = {
  webgpu: { executionProviders: [{ name: "webgpu", preferredLayout: "NHWC" }], graphOptimizationLevel: "all" },
  wasm: { executionProviders: ["wasm"], graphOptimizationLevel: "all" },
};
let session = null, qsession = null, ep = "", backend = "", abort = null;
const solvers = {};

async function adapterName() {
  try {
    const a = ort.env.webgpu?.adapter || await self.navigator.gpu.requestAdapter();
    const i = a?.info || {};
    return [i.vendor, i.architecture, i.description].filter(Boolean).join(" ");
  } catch { return ""; }
}

async function init(prefer) {
  const order = prefer === "cpu" ? ["wasm"] : ["webgpu", "wasm"];
  for (const e of order) {
    if (e === "webgpu" && !("gpu" in self.navigator)) continue;
    try {
      session = await ort.InferenceSession.create(MODEL, EP_OPTIONS[e]);
      ep = e;
      backend = e === "webgpu" ? "GPU (WebGPU)" : "CPU (WebAssembly)";
      await score(new Float32Array(N_FEATURES * 16), 1, 4);   // warm-up: compiles the kernels
      try {
        qsession = await ort.InferenceSession.create(MODEL_Q, EP_OPTIONS[e]);
        const w1 = new Int32Array(9), w2 = new Int32Array(25);
        windowIndices(new Int32Array([15]), 1, 4, w1, w2);
        const r = await scoreQ(new Float32Array(N_FEATURES * 16), w1, w2, 1, 4);
        if (!(r.q && r.q.length === 4)) throw new Error("no move-head output");
      } catch (err) {
        qsession = null;
        console.warn("fast search unavailable:", err);
      }
      return;
    } catch (err) {
      session = null;
      console.warn(`backend ${e} failed`, err);
    }
  }
  throw new Error("could not start ONNX Runtime on this device");
}

// Most positions per network call. The RX 9070 XT runs about 2.5x slower per position once a call has more than
// 2^17 cells (one 64-channel fp32 activation tensor over 32 MiB): at 9x9, 1536 positions take 34 ms and 1664 take
// 84 ms; the same cliff at 6x6 (3584 -> 3840) and 10x10 (1280 -> 1408). Smaller calls cost little: 1024 positions
// at 9x9 take 29 ms.
const maxBatch = n => Math.max(128, Math.floor((1 << 17) / (n * n) / 128) * 128);

// The GPU backend compiles kernels per input shape and beam layers have a different number of positions every
// time, so pad GPU calls to a multiple of 128 (at most maxBatch/128 shapes per board size).
let callLog = {};   // padded batch -> [calls, ms] since the last solve started (sent with the result)
async function score(x, count, n) {
  const per = N_FEATURES * n * n;
  const B = ep === "webgpu" ? Math.ceil(count / 128) * 128 : count;
  let input = x.subarray(0, count * per);
  if (B !== count) { input = new Float32Array(B * per); input.set(x.subarray(0, count * per)); }
  const t = performance.now();
  const out = await session.run({ x: new ort.Tensor("float32", input, [B, N_FEATURES, n, n]) });
  const c = callLog[B] ??= [0, 0];
  c[0]++; c[1] += performance.now() - t;
  return out.excess.data.subarray(0, count);
}

// The network with its move head: {excess, q (4 per position)}. Padded like score(); padded windows point at cell 0.
async function scoreQ(x, w1, w2, count, n) {
  const per = N_FEATURES * n * n;
  const B = ep === "webgpu" ? Math.ceil(count / 128) * 128 : count;
  let input = x.subarray(0, count * per);
  if (B !== count) { input = new Float32Array(B * per); input.set(x.subarray(0, count * per)); }
  const i1 = new BigInt64Array(9 * B), i2 = new BigInt64Array(25 * B);
  for (let i = 0; i < 9 * count; i++) i1[i] = BigInt(w1[i]);
  for (let i = 0; i < 25 * count; i++) i2[i] = BigInt(w2[i]);
  const t = performance.now();
  const out = await qsession.run({ x: new ort.Tensor("float32", input, [B, N_FEATURES, n, n]),
    w1: new ort.Tensor("int64", i1, [B, 9]), w2: new ort.Tensor("int64", i2, [B, 25]) });
  const c = callLog[`q${B}`] ??= [0, 0];
  c[0]++; c[1] += performance.now() - t;
  return { excess: out.excess.data.subarray(0, count), q: out.q.data.subarray(0, 4 * count) };
}

function randomCells(cnt, n) {
  const N = n * n, cells = new (N <= 256 ? Uint8Array : Uint16Array)(cnt * N);
  for (let p = 0; p < cnt; p++) {
    const perm = [...Array(N).keys()];
    for (let i = N - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
    cells.set(perm, p * N);
  }
  return cells;
}

function solvable(cells, n) {
  const t = [...cells].filter(v => v > 0);
  let inv = 0;
  for (let i = 0; i < t.length; i++) for (let j = i + 1; j < t.length; j++) if (t[i] > t[j]) inv++;
  if (n % 2 === 1) return inv % 2 === 0;
  return (inv + n - Math.floor(cells.indexOf(0) / n)) % 2 === 1;
}

// Time estimate: per beam layer, the network calls for perLayer*W positions (split as solve() splits them, each call
// timed at its padded size, since call time is far from linear in the batch: on the RX 9070 XT at 9x9 a call of 256
// positions takes ~18 ms, 1536 ~34 ms), plus the JavaScript search per scored position. perLayer (positions scored per
// layer / W) and the JavaScript cost come once per board size from 40 layers of a search at width 1000 with random
// network outputs. On the CPU (WebAssembly) call time is linear in the batch, so it is fitted from calls of 16 and 64.
// With the prefilter (fast search) the same is done with the move-head network and the prefilter on.
const base = {}, callMs = {};
const solverFor = n => (solvers[n] ??= new Solver(n, score, { chunk: maxBatch(n), scoreQ: qsession ? scoreQ : null }));
async function bench(n, Ws, prefilter = 0) {
  if (prefilter && !qsession) throw new Error("fast search unavailable");
  const maxB = maxBatch(n), pad = ep === "webgpu" ? 128 : 1, mode = prefilter ? `q${prefilter}` : "plain";
  const cells = randomCells(maxB, n), { x } = features(cells, maxB, n);
  const zs = new Int32Array(maxB);
  for (let p = 0; p < maxB; p++) zs[p] = cells.subarray(p * n * n, (p + 1) * n * n).indexOf(0);
  const w1 = new Int32Array(9 * maxB), w2 = new Int32Array(25 * maxB);
  windowIndices(zs, maxB, n, w1, w2);
  const call = b => (prefilter ? scoreQ(x, w1, w2, b, n) : score(x, b, n));
  const times = callMs[`${n}:${mode}`] ??= {};
  const time = async b => {
    if (times[b] !== undefined) return times[b];
    await call(b); await call(b);   // compile this shape, warm up
    const ts = [];
    for (let r = 0; r < (ep === "webgpu" ? 5 : 3); r++) { const t = performance.now(); await call(b); ts.push(performance.now() - t); }
    return (times[b] = ts.sort((p, q) => p - q)[ts.length >> 1]);
  };
  const bk = `${n}:${mode}`;
  if (!base[bk]) {
    const s = solverFor(n);
    let board;
    do board = [...randomCells(1, n)]; while (!solvable(board, n));
    const real = s.score, realQ = s.scoreQ;
    s.score = async (_x, cnt) => { const r = new Float32Array(cnt); for (let i = 0; i < cnt; i++) r[i] = 40 * Math.random(); return r; };
    s.scoreQ = async (_x, _w1, _w2, cnt) => {
      const r = new Float32Array(cnt), q = new Float32Array(4 * cnt);
      for (let i = 0; i < cnt; i++) r[i] = 40 * Math.random();
      for (let i = 0; i < 4 * cnt; i++) q[i] = 2 * Math.random() - 1;
      return { excess: r, q };
    };
    try { await s.solve(board, { W: 1000, cap: 40, prefilter }); } finally { s.score = real; s.scoreQ = realQ; }
    const st = s.lastStats;
    // small boards can be solved before the beam ever fills: fall back to typical values (8x8-10x10: 2.5-2.7, ~3-4 us;
    // with the prefilter, 1.2 per W)
    base[bk] = { jsPerPosMs: st.scored ? 1000 * (st.seconds - st.netSeconds) / st.scored : 0.004,
                 perLayer: st.fullLayers ? st.fullScored / (st.fullLayers * 1000) : prefilter ? Math.min(2.7, prefilter) : 2.7 };
    if (ep !== "webgpu") {
      const t1 = await time(16), t2 = await time(64), c = (t2 - t1) / 48;
      base[bk].cpu = { overheadMs: Math.max(0, t1 - 16 * c), perPosMs: c };
    }
  }
  const { jsPerPosMs, perLayer, cpu } = base[bk];
  const layerMs = {};
  for (const W of Ws) {
    const m = Math.max(1, Math.round(perLayer * W)), calls = Math.ceil(m / maxB);
    const b = Math.ceil(Math.ceil(m / calls) / pad) * pad;
    const t = cpu ? cpu.overheadMs + cpu.perPosMs * b : await time(b);
    layerMs[W] = calls * t + jsPerPosMs * m;
  }
  return { n, prefilter, layerMs, perLayer, jsPerPosMs, maxB, callMs: { ...times } };
}

// Messages are handled one at a time (a bench must not run network calls in the middle of a solve), except cancel.
// cancel stops the running solve and every solve already queued: each solve remembers the cancel count when it
// arrived, and one whose count is out of date reports "cancelled" instead of starting or reporting a result.
let queue = Promise.resolve(), cancels = 0;
self.onmessage = ({ data }) => {
  if (data.type === "cancel") { cancels++; abort?.abort(); return; }
  if (data.type === "solve") data.cancels = cancels;
  queue = queue.then(() => handle(data));
};
async function handle(data) {
  try {
    if (data.type === "init") {
      await init(data.prefer);
      self.postMessage({ type: "ready", backend, adapter: ep === "webgpu" ? await adapterName() : "", fast: !!qsession });
    } else if (data.type === "bench") {
      self.postMessage({ type: "bench", ...(await bench(data.n, data.Ws, data.prefilter || 0)) });
    } else if (data.type === "solve") {
      const { n, board, W } = data, prefilter = data.prefilter || 0;
      if (data.cancels !== cancels) { self.postMessage({ type: "cancelled", for: "solve" }); return; }
      if (prefilter && !qsession) throw new Error("fast search unavailable");
      solverFor(n);
      abort = new AbortController();
      let lastPost = 0;
      const onProgress = p => {
        const now = performance.now();
        if (now - lastPost > 100) { lastPost = now; self.postMessage({ type: "progress", ...p }); }
      };
      callLog = {};
      let result = await solvers[n].solve(board, { W, prefilter, onProgress, signal: abort.signal });
      let usedW = W;
      if (!result && !abort.signal.aborted) {
        usedW = 4 * W; result = await solvers[n].solve(board, { W: usedW, prefilter, onProgress, signal: abort.signal });
      }
      if (abort.signal.aborted || data.cancels !== cancels) { self.postMessage({ type: "cancelled", for: "solve" }); return; }
      self.postMessage({ type: "done", result, W: usedW, requestedW: W, prefilter, calls: callLog });
    }
  } catch (e) {
    // "for" tells the page which request failed: a failed bench must not end a solve that is still queued
    self.postMessage({ type: e.name === "AbortError" ? "cancelled" : "error", for: data.type, n: data.n, message: String(e.message || e) });
  }
}
