"""Tests for beam_gpu's width schedule (--W2/--switch) and ensemble scoring (--agg). CPU, small random nets.

    python train/test_beam_options.py

Exact invariants:
  * W2 equal to W, or a switch point never reached, gives the same solutions as a constant width W
  * switch 0 gives the same solutions as a constant width W2
  * an ensemble of one network repeated, aggregated by max, gives the same solutions as that network alone
  * with a schedule, a board's result does not depend on the other boards in its batch
  * smean: invariant to a member's scale; per-board statistics, so a board's result does not depend on its batch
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

# smean: scale-free mean -- a member scaled by any positive factor gets the same weight
big = bg.Searcher(n, "cpu", [netA, netB], "net", K=2, agg="smean")
e = big.estimate(cells)
pa_, pb_ = P[0], P[1]
ref = (pa_ - pa_.mean()) / pa_.std() + (pb_ - pb_.mean()) / pb_.std()  # centered, then scaled, per member
check("net: smean aggregation", torch.allclose(e * 2, ref, atol=1e-4))


class Scaled(torch.nn.Module):
    def __init__(self, net, k):
        super().__init__(); self.net, self.k = net, k
    def forward(self, c, n):
        return (self.net(c, n)[0] * self.k,)


e2 = bg.Searcher(n, "cpu", [netA, Scaled(netB, 37.0)], "net", K=2, agg="smean").estimate(cells)
check("net: smean is invariant to a member's scale", torch.allclose(e, e2, atol=1e-4))

# per-group statistics: smean over two groups == smean of each group on its own
grp = torch.tensor([0, 0, 1, 1, 1, 0, 1, 0])
c8 = torch.tensor([scramble(n, 30, 200 + i) for i in range(8)], dtype=torch.uint8)
eg = big.estimate(c8, grp)
sep = torch.empty(8)
for k in (0, 1):
    sep[grp == k] = big.estimate(c8[grp == k])
check("net: smean per group == each group alone", torch.allclose(eg, sep, atol=1e-4), (eg, sep))
sm = big.solve_batch(boards, 8, caps)
check("net: smean beam is batch-independent", sm == [big.solve_batch([b], 8, [120])[0] for b in boards])
check("net: smean solutions replay (unsolved allowed: random nets)",
      all(y is None or bg.replay(b, n, y) for b, y in zip(boards, sm)))
try:
    big.solve_batch(boards, 8, caps, W2=16, switch=0.4)
    check("net: smean refuses a width schedule", False)
except ValueError:
    check("net: smean refuses a width schedule", True)
# Codex review: a constant member must not erase another member's ordering
class Const(torch.nn.Module):
    def forward(self, c, n):
        return (torch.full((len(c),), 500.0),)


class MD(torch.nn.Module):
    def forward(self, c, n):
        return (bg.Searcher(n, "cpu", heuristic="md2", K=0).manhattan_t(c),)


b4 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 14, 15]
cm = bg.Searcher(4, "cpu", [Const(), MD()], "net", K=0, agg="smean")
kids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 15],
                     [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 13, 14, 15],
                     [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 11, 12, 13, 10, 14, 15]], dtype=torch.uint8)
ec = cm.estimate(kids)
check("net: smean with a constant member keeps the other member's ordering", int(ec.argmin()) == 0, ec)
x = cm.solve_batch([b4], 1, [10])[0]
check("net: smean with a constant member solves the 2-move board optimally", x is not None and len(x) == 2, x)
# lookahead scorer: equals a plain-Python min over every position exactly d moves away
def walks(b, nn, d):
    out = [b]
    for _ in range(d):
        nxt = []
        for x in out:
            z = x.index(0)
            r, c = divmod(z, nn)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= r + dr < nn and 0 <= c + dc < nn:
                    y = x[:]
                    t = (r + dr) * nn + c + dc
                    y[z], y[t] = y[t], y[z]
                    nxt.append(y)
        out = nxt
    return out


def md_py(b, nn):
    return sum(abs(i // nn - (v - 1) // nn) + abs(i % nn - (v - 1) % nn) for i, v in enumerate(b) if v)


lk_cells = torch.tensor([scramble(n, 25, 300 + i) for i in range(12)], dtype=torch.uint8)
for d in (1, 2, 3):
    got = bg.LookNet(MD(), d, sub=5)(lk_cells, n)[0]
    ref = torch.tensor([float(min(md_py(y, n) for y in walks(b, n, d))) for b in lk_cells.tolist()])
    check(f"LookNet depth {d} == min over all positions {d} moves away", torch.equal(got, ref), (got, ref))
check("LookNet depth 0 == the net itself", torch.equal(bg.LookNet(MD(), 0)(lk_cells, n)[0], MD()(lk_cells, n)[0]))
lk = bg.Searcher(n, "cpu", [bg.LookNet(netA, 1)], "net", K=4)
xs = lk.solve_batch(boards, 8, caps)
check("LookNet in the beam: solutions replay, batch-independent",
      all(x is None or bg.replay(b, n, x) for b, x in zip(boards, xs))
      and xs == [lk.solve_batch([b], 8, [120])[0] for b in boards])
# transpose symmetry: exact 3x3 distances are preserved, twice = identity, SymNet of an exact scorer is exact
from collections import deque  # noqa: E402
g3 = tuple(list(range(1, 9)) + [0])
dist3 = {g3: 0}
dq = deque([g3])
while dq:
    st = dq.popleft()
    for y in walks(list(st), 3, 1):
        if tuple(y) not in dist3:
            dist3[tuple(y)] = dist3[st] + 1
            dq.append(tuple(y))
sample = random.Random(4).sample(sorted(dist3), 2000)
c3 = torch.tensor(sample, dtype=torch.uint8)
t3 = bg.transpose_cells(c3, 3)
check("transpose preserves exact 3x3 distance (2000 states)",
      all(dist3[tuple(x)] == dist3[tuple(y)] for x, y in zip(c3.tolist(), t3.tolist())))
check("transpose twice is the identity", torch.equal(bg.transpose_cells(t3, 3), c3))


class Exact3(torch.nn.Module):
    def forward(self, c, n):
        return (torch.tensor([float(dist3[tuple(x)]) for x in c.tolist()]),)


check("SymNet of an exact scorer is exact", torch.equal(bg.SymNet(Exact3())(c3, 3)[0], Exact3()(c3, 3)[0]))
sy = bg.Searcher(n, "cpu", [bg.SymNet(netA)], "net", K=4)
ys = sy.solve_batch(boards, 8, caps)
check("SymNet in the beam: solutions replay, batch-independent",
      all(x is None or bg.replay(b, n, x) for b, x in zip(boards, ys))
      and ys == [sy.solve_batch([b], 8, [120])[0] for b in boards])
print("all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
