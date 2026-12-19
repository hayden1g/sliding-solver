# Browser solver

A static page that solves sliding puzzles in the visitor's browser: `index.html` (page), `worker.js` (runs the search
off the main thread), `solver.mjs` (beam search, a port of `train/beam_gpu.py`), `model.onnx` (the network: v28_joint,
the 32-channel net of EXPERIMENTS.md item 34, same shape and speed as v16s; v23d until Dec 16 2026, v22f2 until Dec 14 (night),
v16s until Dec 14, v12b until Dec 12).
ONNX Runtime Web is loaded from jsDelivr; it uses WebGPU when the browser has it and WebAssembly on the CPU otherwise.

Fast search (default when `model_q.onnx` loads): `model_q.onnx` is the same network with its move head (v28h, EXPERIMENTS.md
items 33 and 38; its scores are v28_joint's). The head predicts, from one evaluation of a position, how each of its four
moves changes the score, so the search scores only each layer's best 1.2 x W children by that prediction (the prefilter of
`beam_gpu.py --prefilter 1.2 --proxy head`) instead of all ~2.7 x W. The page's fast presets are 150 / 450 / 1500 / 6000 in
place of 100 / 300 / 1000 / 4000 (1.5x: about equal time in the browser, item 45; 200 / 500 / 1750 / 7000 until Dec 18). Unchecking "Fast search" gives the plain search with `model.onnx`. If `model_q.onnx`
cannot be loaded, the page offers the plain search only. Checked in Node with onnxruntime-node (CPU), 8 boards of 6x6 at
W=300: plain 1,449 moves in total and prefiltered 1,451, the same totals as `beam_gpu.py` with v28_joint and with v28h
`--prefilter 1.2 --proxy head`, with 0.48x the positions scored. Export: `python web/export_onnx_q.py
train/models/v28h.pt web/model_q.onnx` (checks it against PyTorch at 3x3-13x13). Tests: `node --test web/test_prefilter.mjs`.

Try it locally (any static server; opening the file directly does not work, browsers block workers from file://):

    cd web
    python -m http.server 8000      # then open http://localhost:8000

Publish: GitHub Pages from the `web/` folder (or copy it to any static host). No server or build step.

Speed (EXPERIMENTS.md item 16). The page shows which GPU it got, e.g. "GPU (WebGPU): amd rdna-4". On a desktop whose
monitor is plugged into the motherboard (integrated GPU, e.g. Ryzen 7000 "AMD Radeon Graphics", rdna-2), Chrome and Edge
run WebGPU on the integrated GPU and the network is about 20x slower. `powerPreference` is ignored on Windows
(crbug.com/369219127). To use the graphics card instead, plug the monitor into it, or start Chrome with
`--use-adapter-luid=0,<LUID>`, taking the decimal LUID of the card from chrome://gpu (e.g. `LUID={0,90035}` -> `0,90035`).
`bench.html` times `session.run` per backend/option set and batch size (parameters at the top of the page).

Page timings on this PC (headed Chrome 159, RX 9070 XT unless noted; EXPERIMENTS.md items 16, 18, 25, 28, 36 and 45). Estimate =
what the page shows before solving. "fast" = the fast search (move-head prefilter, `model_q.onnx`).

| board | W | v12b: moves, time (estimate) | v16s: moves, time (estimate) | v22f2: moves, time (estimate) | v23d: moves, time (estimate) | v28_joint: moves, time (estimate) |
|---|---|---|---|---|---|---|
| 9x9 | 100 | 510, 11.2 s (11.8 s) | 514, 5.7 s (4.9 s) | 510, 5.6 s (5.9 s) | 504, 5.4 s (4.3 s) | 518, 5.7 s (5.1 s) |
| 9x9 | 1000 | 496, 43.9 s (38.9 s) | 498, 30.4 s (29.0 s) | 492, 29.2 s (28.9 s) | 484, 30.1 s (24.8 s) | 494, 28.9 s (29.2 s) |
| 9x9 | 4000 | 492, 165 s (155 s) | 492, 118 s (107 s) | | | |
| 6x6 | 1000 | 204, 10.2 s (8.5 s) | 204, 6.5 s (5.6 s) | 202, 6.4 s (6.1 s) | 198, 6.3 s (6.0 s) | 196, 6.1 s (5.9 s) |
| 9x9, integrated GPU | 100 | 510, 175 s (171 s) | 514, 48.2 s (45.9 s) | | | |
| 9x9, plain, Dec 18 | 100 | | | | | 518, 5.4 s (5.0 s) |
| 9x9, plain, Dec 18 | 1000 | | | | | 494, 29.8 s (27.4 s) |
| 6x6, plain, Dec 18 | 1000 | | | | | 196, 6.2 s (5.3 s) |
| 9x9, fast, Dec 18 | 200 | | | | | 488, 6.5 s (6.4 s) |
| 9x9, fast, Dec 18 | 1000 | | | | | 492, 18.2 s (18.4 s) |
| 9x9, fast, Dec 18 | 1500 | | | | | 486, 32.6 s (33.2 s) |
| 9x9, fast, Dec 18 | 1750 | | | | | 486, 32.8 s (32.6 s) |
| 6x6, fast, Dec 18 | 1750 | | | | | 196, 7.6 s (8.6 s) |
| 6x6, CPU (WebAssembly), fast, Dec 18 | 200 | | | | | 202, 29.2 s (33.9 s) |
| 6x6, CPU (WebAssembly), plain, Dec 18 | 100 | | | | | 204, 28.5 s (26.5 s) |

One board per size, so the move counts say nothing about which net is shorter (items 17 and 23 compare the nets on dev
boards; v22f2 is about 1% shorter than v16s at 8x8-10x10, W=1000, at equal time; v23d about 0.35% shorter than v22f2 at 5x5-10x10,
item 27; v28_joint about 0.3% shorter than v23d, item 34).

Updating the network: `python web/export_onnx.py train/models/NEW.pt web/model.onnx` exports the convolutional part
(features -> summed excess, dynamic batch and board size) and checks it against PyTorch at 3x3-13x13. It needs
`pip install onnx onnxruntime` (added to `.venv` on Dec 12 2026; nothing else changed). The current `model.onnx` is
`python web/export_onnx.py train/models/v28_joint.pt web/model.onnx`: largest difference from PyTorch 1.2e-4 (13x13).
`solver.mjs` computes the input features itself (same as `model.features`).

Checked so far (Dec 11 2026): the JS search reproduces the Python endings table exactly (69,264 positions at 6x6, K=12)
and gives the same solution lengths as `beam_gpu.py` on the first 4 dev_6x6 boards at W=200 (175, 203, 194, 173; move
strings differ on 3 of 4 where ties break differently). Full page tested in headless Chrome on the CPU backend only.
Dec 12 2026: full page in headed Chrome 159 on WebGPU (RX 9070 XT and the Ryzen iGPU), 9x9 and 6x6, every solution
replayed (EXPERIMENTS.md item 16). Same runs with v16s: every solution replayed in the page and outside it (item 18).
Dec 14 2026: same runs with v22f2 (9x9 W=100 / 1000, 6x6 W=1000), every solution replayed in the page and outside it (item 25).
Same day, later: the same runs with v22f2 again and v23d, every solution replayed in the page and outside it (item 28).
Dec 16 2026: the same runs with v23d again and v28_joint, every solution replayed in the page and outside it (item 36).
Dec 18 2026: the fast search (`model_q.onnx`) and the plain search, 9x9 and 6x6 on the RX 9070 XT and 6x6 on the CPU
(Chrome `--disable-gpu`), every solution replayed in the page and outside it (item 45). Fast W=1750 takes 1.10x plain
W=1000's time at 9x9 and 1.23x at 6x6; at equal width (9x9, W=1000) 0.61x.
