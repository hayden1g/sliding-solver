"""Prefilter (beam_gpu.py --prefilter / --proxy-model / --prefilter-check). CPU, about a minute.
1. net proxy that is the scorer itself (exact proxy): the prefiltered beam finds the same solutions as the plain beam at
   a = 1, 1.3, 2, and the main network scores far fewer positions
2. parent proxy: a >= 3 filters nothing (same solutions as plain); a = 1.25 solves and replays, scores fewer positions,
   and a board's result does not depend on the other boards in its batch
3. prefilter_check: does not change the search; an exact proxy passes 100%; the parent proxy's share rises with a
4. bad settings are refused
5. CLI: --prefilter (parent proxy), --proxy-model, --prefilter-check; a run without them prints no prefilter text and
   gives the plain beam's solutions
"""
import csv
import os
import random
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import beam_gpu as bg  # noqa: E402
import model as M  # noqa: E402

PY = sys.executable
tmp = tempfile.mkdtemp()


def scramble(n, seed, steps=80):
    r = random.Random(seed)
    N = n * n
    b, z, prev = list(range(1, N)) + [0], N - 1, -1
    for _ in range(steps):
        zr, zc = divmod(z, n)
        opts = [rr * n + cc for rr, cc in ((zr + 1, zc), (zr - 1, zc), (zr, zc + 1), (zr, zc - 1))
                if 0 <= rr < n and 0 <= cc < n and rr * n + cc != prev]
        t = r.choice(opts)
        b[z], b[t] = b[t], b[z]
        prev, z = z, t
    return b


class Exact(torch.nn.Module):
    """Integer-valued scorer: the sum of squared tile distances (the md2 heuristic)."""

    def forward(self, cells, n):
        t = cells.long()
        i = torch.arange(n * n)
        d = ((t - 1) // n - i // n).abs() + ((t - 1) % n - i % n).abs()
        return (torch.where(t > 0, d * d, torch.zeros_like(d)).sum(1).float(),)


n = 4
boards = [scramble(n, 100 + s, 120) for s in range(6)]
W = 80


def solve(net, heuristic="net", pre=0.0, proxy_net=None, check=False, bl=None, chunk=512):
    S = bg.Searcher(n, "cpu", net, heuristic, K=4, chunk=chunk)
    S.prefilter, S.prefilter_check = pre, check
    if proxy_net is not None:
        S.proxy, S.proxy_net = "net", proxy_net
    bl = boards if bl is None else bl
    out = S.solve_batch(bl, W, [3 * bg.manhattan(b, n) + 50 for b in bl])
    for b, s in zip(bl, out):
        assert s is None or bg.replay(b, n, s), "invalid solution"
    return out, S


# 1 ---------------------------------------------------------------------------------------------------------------
plain, S0 = solve(Exact())
assert all(x is not None for x in plain)
assert plain == solve(None, "md2")[0]                 # the fake scorer is the md2 heuristic
for a in (1.0, 1.3, 2.0):
    got, S1 = solve(Exact(), pre=a, proxy_net=Exact())
    assert got == plain, a
    assert S1.n_proxy == S0.n_scored and S1.n_scored <= {1.0: 0.6, 1.3: 0.8, 2.0: 1.0}[a] * S0.n_scored, (a, S1.n_scored, S0.n_scored)
print(f"1. exact proxy: same solutions at a = 1, 1.3, 2; main network positions {S0.n_scored} -> "
      f"{solve(Exact(), pre=1.0, proxy_net=Exact())[1].n_scored} at a = 1: ok")

# 2 ---------------------------------------------------------------------------------------------------------------
torch.manual_seed(1)
net4 = M.ExcessNet(8, 1)
with torch.no_grad():
    for p in net4.parameters():
        p.add_(0.05 * torch.randn_like(p))
net4.eval()
plain4, Sp = solve(net4)
assert sum(x is not None for x in plain4) >= 3, plain4
assert solve(net4, pre=3.0)[0] == plain4
got4, Sf = solve(net4, pre=1.25)
assert Sf.n_scored < 0.75 * Sp.n_scored and Sf.n_proxy == 0
for i in (0, 3, 5):
    assert solve(net4, pre=1.25, bl=[boards[i]])[0][0] == got4[i], "result depends on the batch"
assert solve(net4, pre=1.25, bl=boards[::-1])[0] == got4[::-1]
print(f"2. parent proxy: a = 3 same as plain; a = 1.25 valid and batch-independent ({Sp.n_scored} -> {Sf.n_scored} positions): ok")

# 3 ---------------------------------------------------------------------------------------------------------------
got, Sc = solve(Exact(), proxy_net=Exact(), check=True)
assert got == plain
assert all(p == k and k > 0 for p, k in Sc.pf_stats.values()) and set(Sc.pf_stats) == set(bg.PF_ALPHAS)
got, Sc = solve(net4, check=True)
assert got == plain4
sh = [Sc.pf_stats[a][0] / Sc.pf_stats[a][1] for a in bg.PF_ALPHAS]
assert len({Sc.pf_stats[a][1] for a in bg.PF_ALPHAS}) == 1 and all(x <= y for x, y in zip(sh, sh[1:])) and 0 < sh[0] < 1
got, Sc = solve(net4, proxy_net=Exact(), check=True)       # a different net as proxy: an imperfect one
assert got == plain4 and Sc.pf_stats[1.0][0] < Sc.pf_stats[1.0][1]
print("3. prefilter_check: exact proxy 100%; parent proxy " + " / ".join(f"{100 * x:.0f}%" for x in sh) + ": ok")

# 4 ---------------------------------------------------------------------------------------------------------------
for kw, net_, h in (({"pre": 1.5}, None, "md2"), ({"pre": 0.5}, net4, "net"), ({"pre": 1.5, "check": True}, net4, "net"),
                    ({"pre": 1.5}, [net4, net4], "net")):
    try:
        solve(net_, h, **kw)
        raise AssertionError(f"accepted {kw}")
    except ValueError:
        pass
S = bg.Searcher(n, "cpu", net4, "net", K=4, chunk=512)
S.prefilter, S.proxy = 1.5, "net"                          # proxy net not set
try:
    S.solve_batch(boards[:1], W, [200])
    raise AssertionError("accepted proxy 'net' without a network")
except ValueError:
    pass
S = bg.Searcher(n, "cpu", net4, "net", K=4, chunk=512)
S.prefilter, S.keep_links = 1.5, True
try:
    S.solve_batch(boards[:1], W, [200])
    raise AssertionError("accepted keep_links with prefilter")
except ValueError:
    pass
print("4. bad settings refused: ok")

# 5 ---------------------------------------------------------------------------------------------------------------
bf = os.path.join(tmp, "b.txt")
open(bf, "w").write("\n".join("/".join(" ".join(map(str, b[i:i + n])) for i in range(0, n * n, n)) for b in boards) + "\n")
pb, ps = os.path.join(tmp, "net4.pt"), os.path.join(tmp, "small.pt")
torch.save({"cfg": net4.cfg, "state": net4.state_dict()}, pb)
torch.manual_seed(2)
small = M.ExcessNet(4, 1).eval()
torch.save({"cfg": small.cfg, "state": small.state_dict()}, ps)


def cli(*extra):
    out = os.path.join(tmp, "o.csv")
    r = subprocess.run([PY, os.path.join(HERE, "beam_gpu.py"), bf, out, "--model", pb, "--W", str(W), "--K", "4", "--device",
                        "cpu", "--chunk", "512", "--retry", "0", *extra], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == len(boards)
    return r.stdout, [x["solution"] if x["valid"] == "1" else None for x in rows]


o, s_plain = cli()
assert "network scored" in o and "prefilter" not in o and "proxy" not in o and s_plain == plain4
o, s = cli("--prefilter", "1.25")
assert "prefilter 1.25 x W by proxy 'parent'" in o and s == got4
o, s = cli("--prefilter", "1.5", "--proxy-model", ps)
assert "proxy 'net'" in o and "proxy network" in o and sum(x is not None for x in s) >= 3
o, s = cli("--prefilter-check")
assert "prefilter check, share" in o and "a=1.25:" in o and s == plain4
o, s = cli("--prefilter-check", "--proxy-model", ps)
assert "prefilter check, share" in o and s == plain4
print("5. CLI: ok")
print("all passed")
