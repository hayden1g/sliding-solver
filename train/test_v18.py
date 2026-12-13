"""CPU checks for the v18 head correction and dev gate. Run with python train/test_v18.py."""
import csv
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np
import torch

import beam_gpu as bg
import model
import train
import v18
import v18_dev as dev

torch.set_num_threads(2)
torch.manual_seed(18)
HERE = Path(__file__).resolve().parent

# 1. The old loss uses a strict gap. The new fit includes the boundary, ignores failures,
# and shares a start's mass among its informative layers, then among each layer's pairs.
t = np.array([[2, 10, 12, np.nan], [2, 10, 4, 4], [2, 4, 6, 8], [8, 8, 8, 16]])
board = np.array([0, 0, 0, 2])
r, i, j, w = v18.pairs(t, board, 8)
assert list(zip(r, i, j)) == [(0, 0, 1), (0, 0, 2), (1, 0, 1), (3, 0, 3), (3, 1, 3), (3, 2, 3)]
assert np.allclose(w, [1/8, 1/8, 1/4, 1/6, 1/6, 1/6])
h = torch.tensor([[5., 4.]])
old = train.order_pairs_loss(h, torch.tensor([[2., 10.]]), torch.ones_like(h, dtype=torch.bool), gap=8)
assert old[0] == 0 and np.isnan(old[1])
try:
    v18.pairs(t, board, 100)
    assert False, "empty fit should fail"
except ValueError:
    pass
print("1. inclusive gap, censoring, board/record weights: ok")

# 2. Direct regularized least squares with a free base coefficient agrees with partialling it out.
rng = np.random.default_rng(18)
h, jac = rng.normal(size=t.shape), rng.normal(size=(*t.shape, 3))
a, b = v18.moments(h, jac, t, board, 8)
d = v18.direction([(a, b)])
margin = h[r, j] - h[r, i]
x = np.column_stack([jac[r, j] - jac[r, i], margin]) / np.sqrt(w @ margin**2)
ridge = np.sqrt(.1 * np.trace(a) / 3) * np.eye(3, 4)
design = np.vstack([x * np.sqrt(w[:, None]), ridge])
target = np.r_[np.sign(t[r, j] - t[r, i]) * np.sqrt(w), np.zeros(3)]
assert np.allclose(d, np.linalg.lstsq(design, target, rcond=None)[0][:3])
assert np.allclose(d, v18.direction([v18.moments(h[:, ::-1], jac[:, ::-1], t[:, ::-1], board, 8)]))
# Second position is always worse, irrespective of the base. Its extra feature should raise the score.
m = v18.moments(np.array([[0., 1.], [1., 0.]]), np.array([[[0.], [1.]]] * 2),
                np.array([[0., 8.]] * 2), np.arange(2), 8)
assert v18.direction([m])[0] > 0
rr, ii, jj, _ = v18.pairs(t, board, 0)
diff = lambda x: x[rr, jj] - x[rr, ii]
assert np.isclose(v18.rms_ratio(jac @ d, h, t), np.linalg.norm(diff(jac @ d)) / np.linalg.norm(diff(h)))
print("2. ridge, sign, permutation and pairwise RMS: ok")


def fixture(n):
    # Tiny same-depth records from legal walks. Add reversible detours for known, varied labels.
    gen = random.Random(n)
    cells, labels = [], []
    for _ in range(8):
        row, trow = [], []
        for j in range(6):
            cells0, z, inv = list(range(1, n*n)) + [0], n*n-1, ""
            for _ in range(12):
                k = gen.choice([k for k in range(4) if 0 <= z//n + bg.DR[k] < n and 0 <= z%n + bg.DC[k] < n])
                to = z + n * bg.DR[k] + bg.DC[k]
                cells0[z], cells0[to] = cells0[to], 0
                z, inv = to, bg.LET[k ^ 1] + inv
            sol = inv + "DU" * (4 * j)
            assert bg.replay(cells0, n, sol)
            row.append(cells0)
            trow.append(len(sol))
        cells.append(row)
        labels.append(trow)
    return np.array(cells, np.uint8), np.array(labels, np.float32)


# 3. Check the actual head derivative (including softplus and bias) against autograd.
net = model.ExcessNet(ch=8, blocks=1).eval()
cells, _ = fixture(8)
pred, jac = v18.scores(net, cells, 8, jacobian=True, chunk=7)
p = net(torch.from_numpy(cells[0]), 8)[0]
assert np.allclose(pred[0], p.detach().numpy())
for j in range(6):
    grad = torch.autograd.grad(p[j], tuple(net.head.parameters()), retain_graph=True)
    assert np.allclose(jac[0, j], torch.cat([g.flatten() for g in grad]).numpy(), atol=1e-5)
print("3. head Jacobian vs autograd: ok")

# 4. File format, split isolation, actual displacement bounds, unmodified trunk and ordinary model loader.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    base = root / "v16s.pt"
    torch.save({"cfg": net.cfg, "state": net.state_dict()}, base)
    sets = {}
    for n, gap in v18.GAPS.items():
        cells, t = fixture(n)
        ok = np.ones_like(t, bool)
        ok[2, 3] = False
        t[2, 3] = 1000
        path = root / f"out_{n}x{n}.npz"
        source = "life_8x8.npz" if n == 8 else f"life2_{n}x{n}.npz"
        np.savez(path, cells=cells, t=t, solved=ok, board=np.arange(len(t)), n=n, W=32, model=str(base),
                 kind="rollout", source=source)
        sets[n] = (*v18.read_outcomes(path, n, base), gap)
        assert np.isnan(sets[n][1][2, 3])
    subprocess.run([sys.executable, HERE / "v18.py", "--data", root, "--model", base, "--out", root,
                    "--device", "cpu"], check=True)
    for cells, t, board, _ in sets.values():
        t[board % 10 == 1] = 0  # destroy every validation comparison
        cells[board % 10 == 1] = cells[0]
    heads = v18.fit(net, sets)
    for name, limit in (("v18a", .125), ("v18b", .25)):
        got = model.load(root / f"{name}.pt")
        theta = torch.cat([p.detach().flatten() for p in got.head.parameters()]).numpy()
        assert np.allclose(theta, heads[name], atol=1e-6)
        for key, param in net.state_dict().items():
            if not key.startswith("head."):
                assert torch.equal(param, got.state_dict()[key])
        assert not torch.equal(net.head.weight, got.head.weight)
        for n, (cells, t, board, gap) in sets.items():
            tr = board % 10 != 1
            orig = v18.scores(net, cells[tr], n)
            new = v18.scores(got, cells[tr], n)
            assert v18.rms_ratio(new - orig, orig, t[tr]) <= limit + 1e-5
print("4. CLI, held-out independence, checkpoint round trip and limits: ok")

# 5. Synthetic gate arithmetic only. No lengths here come from benchmark boards or solver runs.
runs = {}
for width in (1000, 2500):
    for n in range(5, 11):
        runs[width, n, "v16s"] = (np.full(10, 200), 10.)
        runs[width, n, "v18a"] = (np.full(10, 198), 10.)
assert dev.assess(runs, "v18a", False)[1]
runs[1000, 5, "v18a"] = (np.full(10, 202), 10.)
assert not dev.assess(runs, "v18a", False)[1]
pilot = {k: v for k, v in runs.items() if k[0] == 1000 and k[1] >= 8}
assert dev.assess(pilot, "v18a", True)[1]
pilot[1000, 10, "v18a"] = (np.full(10, 198), 14.)
assert not dev.assess(pilot, "v18a", True)[1]
print("5. pilot and full thresholds: ok")

# 6. Empty/illegal or duplicate CSV rows cannot pass. Exercise C++ replay too if gen_data is built.
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "test.csv"
    starts = [[1, 2, 3, 4, 5, 6, 7, 0, 8]]
    (path.parent / "dev_3.txt").write_text("1 2 3/4 5 6/7 0 8\n")
    exe = HERE.parent / "build/Release/gen_data.exe"
    for sols in ([""], ["R"], ["L", "L"], ["L"]):
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "seconds", "valid", "moves", "solution"])
            writer.writerows([0, 1, int(bool(s)), 999, s] for s in sols)
        if sols == ["L"]:
            if exe.exists():
                assert dev.verified(path, starts, 3, exe)[0].tolist() == [1]
        else:
            try:
                dev.verified(path, starts, 3, exe)
                assert False, "bad row accepted"
            except ValueError:
                pass
print("6. replay gate: ok")
print("all passed")
