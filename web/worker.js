// Web worker: loads the network with ONNX Runtime Web (WebGPU if the browser has it, else WebAssembly on the CPU)
// and runs the beam search, so the page stays responsive. Messages in: {type:"init"} | {type:"bench"} |
// {type:"solve", n, board, W}. Messages out: {type:"ready", backend} | {type:"bench", posPerSec} |
// {type:"progress", ...} | {type:"done", result} | {type:"error", message}.
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.mjs";
import { Solver, features, N_FEATURES } from "./solver.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
// threads need a cross-origin-isolated page (COOP/COEP headers); GitHub Pages is not, so it runs single-threaded there
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(8, (self.navigator.hardwareConcurrency || 2) - 1)) : 1;

const MODEL = "model.onnx";
let session = null, backend = "", abort = null;
const solvers = {};

async function init(prefer) {
  const order = prefer === "cpu" ? ["wasm"] : ["webgpu", "wasm"];
  for (const ep of order) {
    if (ep === "webgpu" && !("gpu" in self.navigator)) continue;
    try {
      session = await ort.InferenceSession.create(MODEL, { executionProviders: [ep] });
      backend = ep === "webgpu" ? "GPU (WebGPU)" : "CPU (WebAssembly)";
      await score(new Float32Array(N_FEATURES * 16), 1, 4);   // warm-up: compiles the kernels
      return;
    } catch (e) {
      session = null;
      console.warn(`backend ${ep} failed`, e);
    }
  }
  throw new Error("could not start ONNX Runtime on this device");
}

// Pad every call to a fixed batch size (a power of two, at least 256): the GPU backend compiles kernels per input
// shape, and beam layers have a different number of positions every time.
async function score(x, count, n) {
  const per = N_FEATURES * n * n;
  let B = 256;
  while (B < count) B *= 2;
  let input = x;
  if (B !== count) { input = new Float32Array(B * per); input.set(x.subarray(0, count * per)); }
  const out = await session.run({ x: new ort.Tensor("float32", input, [B, N_FEATURES, n, n]) });
  return out.excess.data.subarray(0, count);
}

async function bench(n = 8) {
  // positions per second on random 8x8 positions at the solver's usual batch size
  const cnt = 2048, N = n * n, cells = new Uint8Array(cnt * N);
  for (let p = 0; p < cnt; p++) {
    const perm = [...Array(N).keys()];
    for (let i = N - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
    cells.set(perm, p * N);
  }
  const { x } = features(cells, cnt, n);
  await score(x, cnt, n);
  const t = performance.now();
  for (let r = 0; r < 2; r++) await score(x, cnt, n);
  return (2 * cnt) / ((performance.now() - t) / 1000);
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      await init(data.prefer);
      self.postMessage({ type: "ready", backend });
    } else if (data.type === "bench") {
      self.postMessage({ type: "bench", posPerSec: await bench() });
    } else if (data.type === "cancel") {
      abort?.abort();
    } else if (data.type === "solve") {
      const { n, board, W } = data;
      solvers[n] ??= new Solver(n, score, { chunk: 4096 });
      abort = new AbortController();
      let last = 0;
      const onProgress = p => {
        const now = performance.now();
        if (now - last > 100) { last = now; self.postMessage({ type: "progress", ...p }); }
      };
      let result = await solvers[n].solve(board, { W, onProgress, signal: abort.signal });
      let usedW = W;
      if (!result) { usedW = 4 * W; result = await solvers[n].solve(board, { W: usedW, onProgress, signal: abort.signal }); }
      self.postMessage({ type: "done", result, W: usedW });
    }
  } catch (e) {
    self.postMessage({ type: e.name === "AbortError" ? "cancelled" : "error", message: String(e.message || e) });
  }
};
