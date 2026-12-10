"""Layer sets (layers.py, train.py --layers / --teacher-file, beam_gpu record_every). CPU, about a minute.
1. record_every: recorded depths hold exactly what record_every=1 records there; the others are None; same solutions
2. layers.py build: shapes; a record's positions are distinct, come from one depth of one board (reachable in exactly
   that many moves' parity from the start), and t is the teacher's value of each
3. layer_agreement: 1 for the teacher itself, 0 for its negation, NaN without comparable pairs; agree runs
4. train.py with --layers and --teacher-file: runs, reports layer metrics and layers_loss; the layer loss alone
   (label weight 0, no other teacher) raises layer_pairs on held-out boards
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import beam_gpu as bg  # noqa: E402
import train as tr  # noqa: E402
from model import ExcessNet  # noqa: E402

PY = sys.executable
n, N = 4, 16
GOAL = list(range(1, N)) + [0]


def scramble(seed, steps=70):
    r = random.Random(seed)
    b, z, prev = GOAL[:], N - 1, -1
    for _ in range(steps):
        zr, zc = divmod(z, n)
        opts = [rr * n + cc for rr, cc in ((zr + 1, zc), (zr - 1, zc), (zr, zc + 1), (zr, zc - 1))
                if 0 <= rr < n and 0 <= cc < n and rr * n + cc != prev]
        t = r.choice(opts)
        b[z], b[t] = b[t], b[z]
        prev, z = z, t
    return b


def parity(b):  # blank's checkerboard colour: flips with every move
    z = list(b).index(0)
    return (z // n + z % n) % 2


boards = [scramble(s) for s in range(24)]
tmp = tempfile.mkdtemp()
bf = os.path.join(tmp, "b.txt")
open(bf, "w").write("\n".join("/".join(" ".join(map(str, b[i:i + n])) for i in range(0, N, n)) for b in boards) + "\n")

# 1 ---------------------------------------------------------------------------------------------------------------
caps = [3 * bg.manhattan(b, n) + 50 for b in boards[:4]]
S = bg.Searcher(n, "cpu", None, "md2", K=4)
S.record_top = 30
a_sol = S.solve_batch(boards[:4], 30, caps)
full = S.tops
S.record_every = 3
b_sol = S.solve_batch(boards[:4], 30, caps)
assert a_sol == b_sol and len(full) == len(S.tops) and len(full) >= 6
for d, (x, y) in enumerate(zip(full, S.tops), 1):
    if d % 3:
        assert y is None
    else:
        assert torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])
print("1. record_every: ok")

# 2 ---------------------------------------------------------------------------------------------------------------
torch.manual_seed(0)
def save_net(path, seed):
    torch.manual_seed(seed)
    net = ExcessNet(8, 1)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    torch.save({"cfg": net.cfg, "state": net.state_dict()}, path)
    return net.eval()
stu, tea = os.path.join(tmp, "stu.pt"), os.path.join(tmp, "tea.pt")
save_net(stu, 1)
T = save_net(tea, 2)
npz = os.path.join(tmp, "lay.npz")
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "build", bf, npz, "--model", stu, "--teacher", tea, "--W", "40",
                    "--every", "3", "--m", "8", "--K", "4", "--device", "cpu"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
z = np.load(npz)
C, t, bd, dp = z["cells"], z["t"], z["board"], z["depth"]
R = len(C)
assert C.shape == (R, 8, N) and t.shape == (R, 8) and R > 40 and int(z["n"]) == n and len(set(bd.tolist())) >= 20
assert (dp % 3 == 0).all()
for i in range(R):
    assert len({tuple(x) for x in C[i].tolist()}) == 8, "duplicate positions in a record"
    assert all(sorted(x) == list(range(N)) for x in C[i].tolist())
    want = (parity(boards[bd[i]]) + dp[i]) % 2
    assert all(parity(x) == want for x in C[i]), "position not at the record's depth"
with torch.no_grad():
    direct = T(torch.from_numpy(C.reshape(-1, N)), n)[0].view(R, 8)
assert torch.allclose(torch.from_numpy(t), direct, atol=1e-4)
assert (z["src"] == 0).all()
# two beams: half of a record from each (where both have enough), still distinct and at one depth
npz2 = os.path.join(tmp, "lay2.npz")
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "build", bf, npz2, "--model", stu, "--model2", tea, "--W2", "20",
                    "--teacher", tea, "--W", "40", "--every", "3", "--m", "8", "--K", "4", "--device", "cpu"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
z2 = np.load(npz2)
C2, s2 = z2["cells"], z2["src"]
mixed = (s2.min(1) == 0) & (s2.max(1) == 1)
assert mixed.sum() > 20 and (s2[mixed].sum(1) == 4).all() and "mixed records" in r.stdout
for i in range(len(C2)):
    assert len({tuple(x) for x in C2[i].tolist()}) == 8
    want = (parity(boards[z2["board"][i]]) + z2["depth"][i]) % 2
    assert all(parity(x) == want for x in C2[i])
with torch.no_grad():
    assert torch.allclose(torch.from_numpy(z2["t"]), T(torch.from_numpy(C2.reshape(-1, N)), n)[0].view(len(C2), 8), atol=1e-4)
print(f"2. build: {R} records, positions distinct and at their depth, t = teacher: ok")

# 3 ---------------------------------------------------------------------------------------------------------------
tt = torch.from_numpy(t)
x = tr.layer_agreement(tt, tt, 0.0)
assert x["layer_pairs"] == 1.0 and x["layer_top"] == 1.0, x
x = tr.layer_agreement(-tt, tt, 0.0)
assert x["layer_pairs"] == 0.0 and x["layer_top"] < 0.5, x
x = tr.layer_agreement(tt, tt, 1e9)
assert x["layer_pairs"] != x["layer_pairs"] and x["layer_top"] == 1.0
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "agree", npz, "--model", tea, "--gap", "0", "--device", "cpu"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
row = [l for l in r.stdout.splitlines() if l.strip().startswith("all")][0].split()
assert float(row[2]) == 1.0 and float(row[3]) == 1.0, row   # the teacher agrees with itself
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "agree", npz, "--model", stu + "," + tea, "--agg", "smean",
                    "--gap", "0", "--device", "cpu"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
print("3. layer_agreement and agree: ok")

# 4 ---------------------------------------------------------------------------------------------------------------
ex, up = os.path.join(tmp, "ex.bin"), os.path.join(tmp, "up.bin")
with open(ex, "wb") as f, open(up, "wb") as g:
    f.write(struct.pack("<4sIII", b"SPD1", 4, 24, 0))
    g.write(struct.pack("<4sIII", b"SPD1", 4, 24, 0))
    near = [GOAL[:12] + x for x in ([13, 14, 0, 15], [13, 0, 14, 15], [0, 13, 14, 15])]
    for bid in range(40):
        s0 = near[bid % 3]
        lab = 3 - (s0.index(0) - 12)
        f.write(struct.pack("<IHBB16B", bid, lab, 0, 0, *s0))
        g.write(struct.pack("<IHBB16B", bid, lab, 0, 0, *s0))
        g.write(struct.pack("<IHBB16B", bid, 0, 0, 0, *GOAL))
g_ = torch.Generator().manual_seed(3)
sd = {"fc1.weight": torch.randn(20, N * N, generator=g_) * 0.1, "fc1.bias": torch.zeros(20),
      "fc2.weight": torch.randn(10, 20, generator=g_) * 0.3, "fc2.bias": torch.zeros(10),
      "blocks.0.0.weight": torch.randn(10, 10, generator=g_) * 0.3, "blocks.0.0.bias": torch.zeros(10),
      "blocks.0.1.weight": torch.randn(10, 10, generator=g_) * 0.3, "blocks.0.1.bias": torch.zeros(10),
      "fc_out.weight": torch.randn(1, 10, generator=g_), "fc_out.bias": torch.ones(1) * 5}
sdp = os.path.join(tmp, "model_state_dict.pt")
torch.save(sd, sdp)
out = os.path.join(tmp, "m.pt")
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--upper", up, "--steps", "4", "--eval-every", "2",
                    "--bs", "16", "--ch", "8", "--blocks", "1", "--device", "cpu", "--teacher-file", "4=" + sdp,
                    "--teacher-mode", "order", "--label-weight", "0", "--layers", npz + "@0.5", "--layers-share", "1",
                    "--layers-gap", "0.01", "--out", out], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
m = json.load(open(out.replace(".pt", "_log.json")))[-1]
assert "layers_4x4_lay" in m and "layer_pairs" in m["layers_4x4_lay"] and m["layers_loss"] > 0, m
assert "child_pairs" in m["exact_4x4_ex"], m       # the state-dict teacher is used for size 4
assert "state-dict net" in r.stdout
# the layer loss alone teaches the teacher's layer order (held-out boards)
runs = {}
for steps in (2, 400):
    o = os.path.join(tmp, f"l{steps}.pt")
    r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--steps", str(steps), "--eval-every", str(steps),
                        "--bs", "64", "--ch", "8", "--blocks", "1", "--device", "cpu", "--label-weight", "0",
                        "--layers", npz, "--layers-share", "1", "--layers-gap", "0.01", "--lr", "3e-3", "--out", o],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    runs[steps] = json.load(open(o.replace(".pt", "_log.json")))[-1]["layers_4x4_lay"]["layer_pairs"]
assert runs[400] > runs[2] + 0.05 and runs[400] > 0.7, runs
# no --layers: no layer metrics, and the random stream of a plain run is untouched (same loss as before the change is
# not checkable here; check that the flag's absence leaves no trace)
o = os.path.join(tmp, "plain.pt")
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--steps", "2", "--eval-every", "2", "--bs", "16",
                    "--ch", "8", "--blocks", "1", "--device", "cpu", "--out", o], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
m = json.load(open(o.replace(".pt", "_log.json")))[-1]
assert not any(k.startswith("layers") for k in m), m
print(f"4. train.py --layers / --teacher-file: ok (held-out layer_pairs {runs[2]:.3f} -> {runs[400]:.3f})")
print("all passed")
