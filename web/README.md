# Browser solver

A static page that solves sliding puzzles in the visitor's browser: `index.html` (page), `worker.js` (runs the search
off the main thread), `solver.mjs` (beam search, a port of `train/beam_gpu.py`), `model.onnx` (the network).
ONNX Runtime Web is loaded from jsDelivr; it uses WebGPU when the browser has it and WebAssembly on the CPU otherwise.

Try it locally (any static server; opening the file directly does not work, browsers block workers from file://):

    cd web
    python -m http.server 8000      # then open http://localhost:8000

Publish: GitHub Pages from the `web/` folder (or copy it to any static host). No server or build step.

Updating the network: `python web/export_onnx.py train/models/NEW.pt web/model.onnx` exports the convolutional part
(features -> summed excess, dynamic batch and board size) and checks it against PyTorch at 3x3-13x13.
`solver.mjs` computes the input features itself (same as `model.features`).

Checked so far (Dec 11 2026): the JS search reproduces the Python endings table exactly (69,264 positions at 6x6, K=12)
and gives the same solution lengths as `beam_gpu.py` on the first 4 dev_6x6 boards at W=200 (175, 203, 194, 173; move
strings differ on 3 of 4 where ties break differently). Full page tested in headless Chrome on the CPU backend only.
