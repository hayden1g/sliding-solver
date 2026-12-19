"""Export a QNet (a network with a move head, train/v27_head.py) for the browser: inputs x (B, 12, n, n) features,
w1 (B, 9) and w2 (B, 25) int64 window indices; outputs excess (B,) and q (B, 4). Checks it against PyTorch's
forward_q at several sizes and writes the ONNX file.

    python web/export_onnx_q.py train/models/v28h.pt web/model_q.onnx

The move head reads 3x3 / 5x5 windows around the blank (QNet._window: zero off the board). Here the maps are padded by
2 cells of zeros on every side and the caller passes, per position, the flat indices of the window's cells in the
padded (n+4) x (n+4) map, row by row (solver.mjs windowIndices). Same numbers as _window, with no board-size arithmetic
inside the graph, so one file serves every size. x is computed by the caller (solver.mjs features, = model.features).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from model import load, features, N_FEATURES  # noqa: E402

PAD = 2


def window_indices(z, n, r):
    """(B, (2r+1)^2) flat indices, in the map padded by PAD, of the cells within r of each blank, row by row."""
    m = n + 2 * PAD
    zr, zc = z // n + PAD, z % n + PAD
    off = torch.arange(-r, r + 1)
    return ((zr[:, None, None] + off[None, :, None]) * m + (zc[:, None, None] + off[None, None, :])).reshape(len(z), -1)


class QExport(nn.Module):
    def __init__(self, net):
        super().__init__()
        if net.qr != 1 or net.qraw != 2:
            raise SystemExit("this exporter expects qr = 1 and qraw = 2 (v27_head.py's defaults)")
        self.net = net

    @staticmethod
    def win(m, idx):
        p = F.pad(m, (PAD, PAD, PAD, PAD)).flatten(2)                       # (B, C, (n+4)^2)
        return torch.gather(p, 2, idx.unsqueeze(1).expand(-1, m.shape[1], -1)).flatten(1)

    def forward(self, x, w1, w2):
        net, parts = self.net, []
        h = net.stem(x)
        for i, blk in enumerate(net.blocks, 1):
            h = blk(h)
            if i in net.qtaps:
                parts.append(self.win(F.relu(h), w1))
        excess = F.softplus(net.head(F.relu(h))).sum((1, 2, 3))
        parts.append(self.win(x, w2))
        u = (torch.cat(parts, 1) - net.q_mu) / net.q_sd
        q = net.q3(F.relu(net.q2(F.relu(net.q1(u)))))
        return excess, q


def main():
    net = load(sys.argv[1], "cpu").eval()
    if not hasattr(net, "forward_q"):
        raise SystemExit(f"{sys.argv[1]} has no move head")
    m = QExport(net).eval()
    n, B = 8, 4
    cells = torch.stack([torch.randperm(n * n) for _ in range(B)])
    x, _ = features(cells, n)
    z = (cells == 0).nonzero()[:, 1]
    torch.onnx.export(m, (x, window_indices(z, n, 1), window_indices(z, n, 2)), sys.argv[2],
                      input_names=["x", "w1", "w2"], output_names=["excess", "q"], opset_version=17,
                      dynamic_axes={"x": {0: "B", 2: "n", 3: "n2"}, "w1": {0: "B"}, "w2": {0: "B"},
                                    "excess": {0: "B"}, "q": {0: "B"}}, dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"])
    worst = [0.0, 0.0]
    for n in (3, 4, 5, 6, 8, 10, 13):
        cells = torch.stack([torch.randperm(n * n) for _ in range(64)])
        with torch.no_grad():
            want_s, want_q = net.forward_q(cells, n)
            xf, md = features(cells, n)
        z = (cells == 0).nonzero()[:, 1]
        ex, q = s.run(None, {"x": xf.numpy(), "w1": window_indices(z, n, 1).numpy(), "w2": window_indices(z, n, 2).numpy()})
        ds, dq = float(np.abs(md.numpy() + ex - want_s.numpy()).max()), float(np.abs(q - want_q.numpy()).max())
        worst = [max(worst[0], ds), max(worst[1], dq)]
        print(f"{n}x{n}: max |score - PyTorch| {ds:.2e}, max |q - PyTorch| {dq:.2e}")
    if max(worst) >= 0.01:
        raise SystemExit("ONNX and PyTorch differ by 0.01 or more")
    print(f"ok: {sys.argv[2]}")


if __name__ == "__main__":
    main()
