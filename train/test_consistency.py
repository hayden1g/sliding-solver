"""Tests for train.py's consistency loss helpers (CPU, seconds).

    python train/test_consistency.py

* children() matches a plain-Python move generator on random boards (4x4, 5x5)
* with the exact 3x3 distance (BFS over all 181,440 states) as the "network", bellman_target equals the exact
  distance on every non-solved state tested: a true distance function is exactly consistent
* a short training run with --cons-weight on a tiny path file finishes and logs the new metrics
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import train as tr  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    fails += not ok


def py_children(b, n):
    z = b.index(0)
    r, c = divmod(z, n)
    out = []
    for dr, dc in zip(tr.DR, tr.DC):
        rr, cc = r + dr, c + dc
        if 0 <= rr < n and 0 <= cc < n:
            t = rr * n + cc
            x = b[:]
            x[z], x[t] = x[t], x[z]
            out.append((True, x))
        else:
            out.append((False, None))
    return out


rng = random.Random(1)
for n in (4, 5):
    bs = []
    for _ in range(50):
        b = list(range(n * n))
        rng.shuffle(b)
        bs.append(b)
    ch, ok = tr.children(torch.tensor(bs, dtype=torch.uint8), n)
    good = True
    for i, b in enumerate(bs):
        for k, (v, x) in enumerate(py_children(b, n)):
            if bool(ok[i, k]) != v or (v and ch[i, k].tolist() != x):
                good = False
    check(f"children() matches reference on {n}x{n}", good)

# exact 3x3 distances by BFS from the goal
goal = (1, 2, 3, 4, 5, 6, 7, 8, 0)
dist = {goal: 0}
q = deque([goal])
while q:
    s = q.popleft()
    for v, x in py_children(list(s), 3):
        if v and tuple(x) not in dist:
            dist[tuple(x)] = dist[s] + 1
            q.append(tuple(x))
check("3x3 BFS covers all 181440 states, max 31", len(dist) == 181440 and max(dist.values()) == 31)


class Exact:
    def __call__(self, cells, n):
        return (torch.tensor([float(dist[tuple(c.tolist())]) for c in cells]),)


states = rng.sample([s for s in dist if s != goal], 3000)
t = tr.bellman_target(Exact(), torch.tensor(states, dtype=torch.uint8), 3)
d = torch.tensor([float(dist[s]) for s in states])
check("bellman_target(exact) == exact distance on 3000 states", torch.equal(t, d), (t - d).abs().max())
check("manhattan_t is 0 only at the goal", float(tr.manhattan_t(torch.tensor([list(goal)], dtype=torch.uint8), 3)[0]) == 0)

# tiny training run
with tempfile.TemporaryDirectory() as tmp:
    p = os.path.join(tmp, "p.bin")
    with open(p, "wb") as f:
        f.write(struct.pack("<4sIII", b"SPD1", 3, 17, 0))
        for bid in range(60):
            s = rng.choice(states)
            path = [s]
            while dist[path[-1]]:
                path.append(next(tuple(x) for v, x in py_children(list(path[-1]), 3) if v and dist[tuple(x)] == dist[path[-1]] - 1))
            for k, st in enumerate(path):
                f.write(struct.pack("<IHBB9B", bid, len(path) - 1 - k, 0, 0, *st))
    out = os.path.join(tmp, "m.pt")
    r = subprocess.run([sys.executable, os.path.join(HERE, "train.py"), "--upper", p + "@0.5", "--steps", "40",
                        "--eval-every", "20", "--bs", "64", "--ch", "8", "--blocks", "1", "--device", "cpu",
                        "--cons-weight", "1", "--cons-start", "5", "--out", out], capture_output=True, text=True)
    ok = r.returncode == 0 and os.path.exists(out.replace(".pt", "_log.json"))
    m = json.load(open(out.replace(".pt", "_log.json")))[-1] if ok else {}
    tag = next((k for k in m if k.startswith("upper_")), None)
    check("training with --cons-weight runs and logs cons_loss + bellman metrics",
          ok and "cons_loss" in m and tag is not None and "bellman_mae" in m[tag], r.stderr[-600:])
print("all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
