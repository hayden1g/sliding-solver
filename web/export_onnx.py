"""Export the conv part of an ExcessNet (features -> summed excess) to ONNX with dynamic batch and board size, and
check it against PyTorch at several sizes. Features (cheap, integer arithmetic) are computed by the caller."""
import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
from model import load, features, N_FEATURES

class Conv(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, x):
        h = self.net.blocks(self.net.stem(x))
        return F.softplus(self.net.head(F.relu(h))).sum((1, 2, 3))

net = load(sys.argv[1], "cpu").eval()
m = Conv(net).eval()
x = torch.randn(4, N_FEATURES, 8, 8)
torch.onnx.export(m, (x,), sys.argv[2], input_names=["x"], output_names=["excess"], opset_version=17,
                  dynamic_axes={"x": {0: "B", 2: "n", 3: "n2"}, "excess": {0: "B"}}, dynamo=False)
import onnxruntime as ort
s = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"])
for n in (3, 4, 5, 8, 10, 13):
    cells = torch.stack([torch.randperm(n * n) for _ in range(64)])
    with torch.no_grad():
        want = net(cells, n)[0].numpy()
        xf, md = features(cells, n)
    got = md.numpy() + s.run(None, {"x": xf.numpy()})[0]
    print(n, float(np.abs(got - want).max()))
cells = torch.stack([torch.randperm(64) for _ in range(3000)]); xf, _ = features(cells, 8)
t = time.time(); s.run(None, {"x": xf.numpy()}); dt = time.time() - t
print(f"CPU onnxruntime, 2 cores: {3000 / dt:,.0f} 8x8 positions/s")
