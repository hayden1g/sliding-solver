"""Tests for beam_gpu's width schedule (--W2/--switch) and ensemble scoring (--agg). CPU, small random nets.

    python train/test_beam_options.py

Exact invariants:
  * W2 equal to W, or a switch point never reached, gives the same solutions as a constant width W
  * switch 0 gives the same solutions as a constant width W2
  * an ensemble of one network repeated, aggregated by max, gives the same solutions as that network alone
  * with a schedule, a board's result does not depend on the other boards in its batch
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import beam_gpu as bg  # noqa: E402
from model import ExcessNet  # noqa: E402

torch.set_num_threads(2)
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    fails += not ok


def scramble(n, k, seed):
    rng = random.Random(seed)
    b = list(range(1, n * n)) + [0]
    z = n * n - 1
    for _ in range(k):
        r, c = divmod(z, n)
        nb = [(r + dr) * n + c + dc for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= r + dr < n and 0 <= c + dc < n]
        t = rng.choice(nb)
        b[z], b[t] = b[t], b[z]
        z = t
    return b


n = 5
boards = [scramble(n, 40, 100 + i) for i in range(4)]
caps = [120] * len(boards)

# md2 heuristic (no network)
s = bg.Searcher(n, "cpu", heuristic="md2", K=6)
const4 = s.solve_batch(boards, 4, caps)
const16 = s.solve_batch(boards, 16, caps)
check("md2: W2 == W is the same as constant W", s.solve_batch(boards, 4, caps, W2=4, switch=0.3) == const4)
check("md2: unreachable switch is the same as constant W", s.solve_batch(boards, 4, caps, W2=16, switch=100.0) == const4)
check("md2: switch 0 is the same as constant W2", s.solve_batch(boards, 4, caps, W2=16, switch=0.0) == const16)
sch = s.solve_batch(boards, 4, caps, W2=16, switch=0.5)
alone = [s.solve_batch([b], 4, [120], W2=16, switch=0.5)[0] for b in boards]
check("md2: schedule is batch-independent", sch == alone, (sch, alone))
check("md2: schedule solutions replay (unsolved allowed at tiny widths)",
      all(x is None or bg.replay(b, n, x) for b, x in zip(boards, sch)) and any(x is not None for x in sch))

# small random networks
torch.manual_seed(0)
netA = ExcessNet(ch=16, blocks=2).eval()
netB = ExcessNet(ch=16, blocks=2).eval()
one = bg.Searcher(n, "cpu", netA, "net", K=6, blend=0.05)
rep = bg.Searcher(n, "cpu", [netA, netA, netA], "net", K=6, blend=0.05, agg="max")
base = one.solve_batch(boards, 8, caps)
check("net: ensemble of one network (max) == that network", rep.solve_batch(boards, 8, caps) == base)
check("net: unreachable switch == constant W", one.solve_batch(boards, 8, caps, W2=32, switch=100.0) == base)
check("net: switch 0 == constant W2", one.solve_batch(boards, 8, caps, W2=32, switch=0.0) == one.solve_batch(boards, 32, caps))

cells = torch.tensor(boards, dtype=torch.uint8)
ens = {a: bg.Searcher(n, "cpu", [netA, netB], "net", K=2, agg=a, lam=1.0) for a in ("mean", "max", "ucb")}
pa = bg.Searcher(n, "cpu", netA, "net", K=2).estimate(cells)
pb = bg.Searcher(n, "cpu", netB, "net", K=2).estimate(cells)
P = torch.stack([pa, pb])
check("net: mean aggregation", torch.allclose(ens["mean"].estimate(cells), P.mean(0), atol=1e-4))
check("net: max aggregation", torch.allclose(ens["max"].estimate(cells), P.max(0).values, atol=1e-4))
check("net: ucb aggregation", torch.allclose(ens["ucb"].estimate(cells), P.mean(0) + P.std(0), atol=1e-4))
x = ens["ucb"].solve_batch(boards, 8, caps, W2=16, switch=0.4)
check("net: ensemble + schedule solutions replay (unsolved allowed: random nets)",
      all(y is None or bg.replay(b, n, y) for b, y in zip(boards, x)))

print("all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
