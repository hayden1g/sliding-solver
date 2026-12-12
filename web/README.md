# Browser solver

A static page that solves sliding puzzles in the visitor's browser: `index.html` (page), `worker.js` (runs the search
off the main thread), `solver.mjs` (beam search, a port of `train/beam_gpu.py`), `model.onnx` (the network).
ONNX Runtime Web is loaded from jsDelivr; it uses WebGPU when the browser has it and WebAssembly on the CPU otherwise.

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

Updating the network: `python web/export_onnx.py train/models/NEW.pt web/model.onnx` exports the convolutional part
(features -> summed excess, dynamic batch and board size) and checks it against PyTorch at 3x3-13x13.
`solver.mjs` computes the input features itself (same as `model.features`).

Checked so far (Dec 11 2026): the JS search reproduces the Python endings table exactly (69,264 positions at 6x6, K=12)
and gives the same solution lengths as `beam_gpu.py` on the first 4 dev_6x6 boards at W=200 (175, 203, 194, 173; move
strings differ on 3 of 4 where ties break differently). Full page tested in headless Chrome on the CPU backend only.
Dec 12 2026: full page in headed Chrome 159 on WebGPU (RX 9070 XT and the Ryzen iGPU), 9x9 and 6x6, every solution
replayed (EXPERIMENTS.md item 16).
