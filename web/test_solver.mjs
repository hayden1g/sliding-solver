// Run with node --test web/test_solver.mjs. TODOs assert the intended behavior
// and currently reproduce review findings. No model, network or GPU required.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import * as solver from "./solver.mjs";

const { Solver, isGoal, isSolvable, parseBoard, replay } = solver;
const zero = (_, count) => new Float32Array(count);
const near = "1 2 3/4 5 6/0 7 8";
const tied = "8 3 4/0 1 5/6 7 2";
const goal = n => Array.from({ length: n * n }, (_, i) => (i + 1) % (n * n));

function verify({ board, n }, result) {
  assert.ok(result);
  assert.deepEqual(replay(board, n, result.moves), goal(n));
  assert.equal(result.length, result.moves.length);
}

test("parsing, parity, illegal moves and tile directions", () => {
  for (const text of ["1 2/3 3", "0 1/2 4", "1 2/0", "1 2/3.5 0"]) assert.throws(() => parseBoard(text));
  for (const text of ["1 0/3 2", near, "1 2 3 4/5 6 7 8/9 10 11 0/13 14 15 12"]) {
    const { board, n } = parseBoard(text);
    assert.ok(isSolvable(board, n));
    [board[0], board[n]] = [board[n], board[0]];
    assert.ok(!isSolvable(board, n));
  }
  assert.equal(replay(goal(3), 3, "L"), null);
  assert.equal(replay(goal(3), 3, "X"), null);
  assert.deepEqual(replay(parseBoard(near).board, 3, "LL"), goal(3));
});

test("root endings, depth limit, and tiles above 255", async () => {
  for (const n of [2, 3, 17]) {
    const s = new Solver(n, zero);
    for (const moves of ["", "R", "RD"]) {
      const board = replay(goal(n), n, moves);
      const r = await s.solve(board, { W: 100, cap: 0 });
      verify({ board, n }, r);
      assert.equal(r.length, moves.length);
    }
  }
  const p = parseBoard(near);
  const s = new Solver(3, zero, { K: 1 });
  assert.equal(await s.solve(p.board, { W: 100, cap: 0 }), null);
  verify(p, await s.solve(p.board, { W: 100, cap: 1 }));
});

test.todo("a non-integral tile must not round to the blank", () => {
  assert.throws(() => parseBoard("1 2 3/4 5 6/7 8 1e-400"));
});

test.todo("an exact root ending should survive a scoring outage", async () => {
  const p = parseBoard(near);
  const s = new Solver(3, () => { throw Error("inference unavailable"); });
  verify(p, await s.solve(p.board, { W: 100 }));
});

test.todo("a solvable root sharing the goal key must not throw", async () => {
  // Disjoint adjacent swaps whose XOR hash deltas cancel in the top 53 bits.
  const { board } = parseBoard([
    "1 2 3 4 5 6 7 8 9 10 12",
    "11 13 14 15 16 17 18 20 19 22 21",
    "23 24 25 26 27 28 30 29 31 32 33",
    "34 35 36 38 37 40 39 42 41 44 43",
    "46 45 48 47 49 50 51 52 53 54 55",
    "56 58 57 59 60 61 62 63 64 65 66",
    "68 67 69 70 71 72 74 73 76 75 77",
    "78 79 80 81 82 83 84 85 86 88 87",
    "89 90 91 92 94 93 96 95 98 97 99",
    "100 102 101 103 104 106 105 107 108 109 110",
    "111 112 113 114 115 116 117 118 119 120 0",
  ].join("/"));
  assert.ok(isSolvable(board, 11) && !isGoal(board));
  const s = new Solver(11, zero);
  const r = await s.solve(board, { W: 100 });
  if (r) verify({ board, n: 11 }, r);
});

test.todo("tie order can lose to the Python Manhattan beam at the same width", async () => {
  // Searcher(3, "cpu"), score = manhattan_t, default K, cap and seed.
  const p = parseBoard(tied);
  const reference = "ULLDDRUURDDLUURDLLURRDLLU";
  assert.deepEqual(replay(p.board, 3, reference), goal(3));
  const r = await new Solver(3, zero).solve(p.board, { W: 100 });
  verify(p, r);
  assert.ok(r.length <= reference.length, `JS ${r.length}, Python ${reference.length}`);
});

test.todo("chunk zero must be rejected before scoring an empty batch repeatedly", async () => {
  let calls = 0;
  const score = (_, count) => {
    if (++calls === 3) throw Error("loop guard");
    return new Float32Array(count);
  };
  await assert.rejects(async () => {
    await new Solver(3, score, { chunk: 0 }).solve(parseBoard(near).board, { W: 100 });
  }, /chunk/i);
  assert.equal(calls, 0);
});

// Inject a fake ORT session into the worker so tests can pause session.run.
// Use the worker's actual message handler, search, batching and promise queue.
function worker() {
  // After sampling the timing batch, this yields 1 7 2/8 4 3/0 5 6 for the 3x3 calibration.
  let seed = 54;
  const math = Object.create(Math);
  math.random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const messages = [];
  const self = { navigator: { gpu: {} }, postMessage: m => messages.push(m) };
  const session = { run: ({ x }) => ({ excess: { data: new Float32Array(x.dims[0]) } }) };
  const ort = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } },
    InferenceSession: { create: async () => session },
  };
  const source = readFileSync(new URL("./worker.js", import.meta.url), "utf8").replace(/^import .*$/gm, "");
  const api = runInNewContext(source + "\n({ idle: () => queue, score, randomCells })", {
    ...solver, self, ort, Math: math, performance, AbortController, console, Float32Array,
  });
  function send(data) { self.onmessage({ data }); }
  return { ...api, send, messages, session };
}

test("WebGPU padding is zeroed and padded outputs are discarded", async () => {
  const w = worker();
  w.send({ type: "init" });
  await w.idle();
  assert.equal(w.messages[0].type, "ready");
  const per = 12 * 9;
  for (const count of [1, 127, 128, 129]) {
    const B = Math.ceil(count / 128) * 128;
    w.session.run = ({ x }) => {
      assert.equal(x.dims[0], B);
      assert.equal(x.data.length, B * per);
      assert.ok(x.data.subarray(0, count * per).every(v => v === 1));
      assert.ok(x.data.subarray(count * per).every(v => v === 0));
      return { excess: { data: new Float32Array(B).fill(-Infinity, count) } };
    };
    const out = await w.score(new Float32Array(B * per).fill(1), count, 3);
    assert.deepEqual(out, new Float32Array(count));
  }
});

test("worker retries a failed Manhattan beam at 4x width", async () => {
  const w = worker();
  const p = parseBoard("0 3 2/4 5 7/8 6 1");
  w.send({ type: "init" });
  w.send({ type: "solve", ...p, W: 1 });
  await w.idle();
  const m = w.messages.at(-1);
  assert.equal(m.type, "done");
  assert.equal(m.W, 4);
  verify(p, m.result);
});

test("a solve error does not stall subsequent requests", async () => {
  const w = worker();
  w.send({ type: "init" });
  await w.idle();
  const run = w.session.run;
  w.session.run = () => { w.session.run = run; throw Error("inference failed"); };
  const request = { type: "solve", ...parseBoard(tied), W: 100 };
  w.send(request);
  w.send(request);
  await w.idle();
  assert.deepEqual(w.messages.map(m => m.type).filter(t => t !== "progress"), ["ready", "error", "done"]);
  verify(request, w.messages.at(-1).result);
});

for (const phase of ["queued", "middle", "last"]) {
  const check = phase === "middle" ? test : test.todo;
  check(`cancel during ${phase} work prevents done`, async () => {
    const w = worker();
    w.send({ type: "init", prefer: "cpu" });
    await w.idle();
    const entered = Promise.withResolvers(), release = Promise.withResolvers();
    const run = w.session.run;
    w.session.run = async feeds => {
      entered.resolve();
      await release.promise;
      return run(feeds);
    };
    const solve = { type: "solve", ...parseBoard(phase === "middle" ? tied : near), W: 100 };
    if (phase === "queued") w.send({ type: "bench", n: 3, Ws: [100] });
    else w.send(solve);
    await entered.promise;
    if (phase === "queued") w.send(solve);
    w.send({ type: "cancel" });
    release.resolve();
    await w.idle();
    assert.equal(w.messages.at(-1).type, "cancelled");
  });
}

test.todo("3x3 calibration should return a finite time even without a full beam", async () => {
  const w = worker();
  w.send({ type: "init", prefer: "cpu" });
  w.send({ type: "bench", n: 3, Ws: [100] });
  await w.idle();
  const m = w.messages.at(-1);
  assert.equal(m.type, "bench");
  assert.ok(Number.isFinite(m.layerMs[100]), `perLayer=${m.perLayer}, layerMs=${m.layerMs[100]}`);
});

test.todo("17x17 benchmark samples should still be permutations", () => {
  assert.equal(new Set(worker().randomCells(1, 17)).size, 289);
});

// Exercise the actual page handlers with a controllable worker reply order.
function page() {
  const elements = new Map(), sent = [];
  function element() {
    return {
      value: "", children: [], firstElementChild: { style: {} }, style: {},
      classList: { add() {}, remove() {} }, setAttribute() {},
      appendChild(child) { this.children.push(child); },
    };
  }
  function get(id) {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  }
  const html = readFileSync(new URL("./index.html", import.meta.url), "utf8");
  const source = html.split('<script type="module">')[1].split("</script>")[0].replace(/^import .*$/gm, "");
  const mock = { postMessage: m => sent.push(m) };
  runInNewContext(source, {
    ...solver, window: {}, document: { getElementById: get, createElement: element },
    Worker: function () { return mock; }, clearInterval,
  });
  const reply = data => mock.onmessage({ data });
  reply({ type: "ready", backend: "mock" });
  function input(text) { get("scr").value = text; get("scr").oninput(); }
  input(near);
  get("solve").onclick();
  return { get, input, reply, sent };
}

test.todo("an earlier solve must not be offered for a changed scramble", async () => {
  const { get, input, reply, sent } = page();
  const request = sent.at(-1);
  const result = await new Solver(3, zero).solve(request.board, { W: request.W });
  verify(request, result);
  const other = "1 2 3/4 5 0/7 8 6";
  input(other);
  reply({ type: "done", W: request.W, result });
  assert.ok(!get("sol").textContent || isGoal(replay(parseBoard(other).board, 3, get("sol").textContent) ?? []));
});

test.todo("an error from a preceding benchmark must not unlock a queued solve", () => {
  const { get, reply, sent } = page();
  assert.deepEqual(sent.map(m => m.type), ["init", "bench", "solve"]);
  reply({ type: "error", message: "benchmark inference failed" });
  assert.ok(get("solve").disabled);
});

test.todo("changing the width during a solve must not fabricate a retry", async () => {
  const { get, reply, sent } = page();
  const request = sent.at(-1);
  const result = await new Solver(3, zero).solve(request.board, { W: request.W });
  verify(request, result);
  get("widths").children[0].onclick(); // 300 -> 100
  reply({ type: "done", W: request.W, result });
  assert.doesNotMatch(get("runmsg").textContent, /retry/);
});
