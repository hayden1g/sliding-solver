"""CPU checks for the move head (item 33): model.QNet and the beam's prefilter proxy "head". Run with
python train/test_qhead.py. A few seconds.

1. QNet: forward() equals the ExcessNet it was built from; forward_q() returns the same score and four move outputs
   (zero at initialisation); the window gather against a plain loop; the head reads only what is near the blank; bad
   qtaps are refused; save / load keeps the class, the configuration and the input statistics.
2. Beam, proxy "head" with an exact oracle head (a toy scorer whose forward_q returns the true differences): the
   prefiltered beam at a = 1, 1.5 and 3 returns the plain beam's solutions letter for letter, the check reports 100%,
   and the network scores W positions per layer at a = 1 instead of every child.
3. Beam, proxy "head" with a useless head (zeros): still a valid search (every solution replays), and at a large enough
   a it is the plain beam again.
4. Refusals: proxy "head" with a network that has no move head; prefilter below 1.
5. v27_head.py: children() against a plain loop; the split by board; a short run on a tiny frozen network leaves every
   trunk weight and every score unchanged, lowers the head's held-out error, and writes a QNet; a QNet is refused as --init.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beam_gpu as bg  # noqa: E402
import model  # noqa: E402

torch.set_num_threads(2)
torch.manual_seed(0)

# 1. QNet
base = model.ExcessNet(ch=8, blocks=2)
for p in base.parameters():
    torch.nn.init.normal_(p, std=0.3)
q = model.QNet(ch=8, blocks=2, q=16, qr=1, qtaps=(1, 2), qraw=2)
missing = q.load_state_dict(base.state_dict(), strict=False)
assert sorted(missing.missing_keys) == sorted(["q_mu", "q_sd"] + [f"q{i}.{w}" for i in (1, 2, 3) for w in ("weight", "bias")])
assert not missing.unexpected_keys and q.q1.in_features == 2 * 9 * 8 + 25 * model.N_FEATURES
with torch.no_grad():
    for n in (4, 5, 7):
        cells = torch.stack([torch.randperm(n * n) for _ in range(6)]).to(torch.uint8)
        a = base(cells, n)[0]
        b, d = q.forward_q(cells, n)
        assert torch.equal(a, q(cells, n)[0]) and torch.allclose(a, b, atol=1e-5) and d.shape == (6, 4) and float(d.abs().max()) == 0
    # the window: against a plain loop, zero beyond the walls
    n = 6
    cells = torch.stack([torch.randperm(36) for _ in range(9)]).to(torch.uint8)
    m = torch.randn(9, 3, n, n)
    z = (cells == 0).nonzero()[:, 1]
    w = model.QNet._window(m, z, n, 2).reshape(9, 3, 5, 5)
    for i in range(9):
        for a in range(-2, 3):
            for b in range(-2, 3):
                r, c = int(z[i]) // n + a, int(z[i]) % n + b
                assert torch.equal(w[i, :, a + 2, b + 2], m[i, :, r, c] if 0 <= r < n and 0 <= c < n else torch.zeros(3))
    # the head reads only what is near the blank: on a 15x15 board with the blank in the middle, a change 7 cells away
    # is outside every window and every tapped feature's reach (stem + 2 blocks = 5 cells, + the window's 1)
    torch.nn.init.normal_(q.q3.weight, std=0.5)
    n = 15
    cells = torch.arange(1, 226).to(torch.uint8)[None].clone()
    cells[0, 224], cells[0, 112] = cells[0, 112], 0                 # blank at the centre (7, 7)
    far, near = cells.clone(), cells.clone()
    far[0, [0, 1]] = far[0, [1, 0]]                                 # two tiles in the corner, 7 rows away
    near[0, [96, 97]] = near[0, [97, 96]]                           # two tiles one row above the blank
    a0, a1, a2 = (q.forward_q(c, n)[1] for c in (cells, far, near))
    assert torch.equal(a0, a1) and not torch.equal(a0, a2)
for bad in ((0,), (3,), (1, 1)):
    try:
        model.QNet(ch=8, blocks=2, qtaps=bad)
        raise AssertionError("accepted")
    except ValueError:
        pass
with tempfile.TemporaryDirectory() as tmp:
    q.q_mu.fill_(0.25)
    torch.save({"cfg": q.cfg, "state": q.state_dict()}, Path(tmp) / "q.pt")
    back = model.load(Path(tmp) / "q.pt")
    assert isinstance(back, model.QNet) and back.cfg == {"ch": 8, "blocks": 2, "q": 16, "qr": 1, "qtaps": [1, 2], "qraw": 2}
    assert float(back.q_mu[0]) == 0.25 and torch.equal(back.forward_q(cells, n)[1], q.forward_q(cells, n)[1])
    torch.save({"cfg": base.cfg, "state": base.state_dict()}, Path(tmp) / "e.pt")
    assert type(model.load(Path(tmp) / "e.pt")) is model.ExcessNet
print("1. QNet: same score as its ExcessNet, zero head at start, the window, the head reads only near the blank, save / load: ok")


class Toy(torch.nn.Module):
    """Score = Manhattan distance + a board-dependent multiple of 1/8 (exact in float32, so sums are exact too)."""

    def __init__(self, n, exact=True):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.w = torch.randint(1, 1000, (n * n,), generator=g)
        self.n, self.exact = n, exact

    def forward(self, cells, n):
        md = model.features(cells, n)[1]
        frac = ((cells.long() * self.w).sum(1) % 16).float() / 8
        return md + frac, None, md

    def forward_q(self, cells, n):
        s, _, md = self(cells, n)
        out = torch.zeros(len(cells), 4)
        if self.exact:
            z = (cells == 0).nonzero()[:, 1]
            rows = torch.arange(len(cells))
            for k in range(4):
                rr, cc = z // n + bg.DR[k], z % n + bg.DC[k]
                ok = ((rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)).nonzero()[:, 0]
                to = (rr * n + cc)[ok]
                ch = cells[ok].clone()
                ch[rows[:len(ok)], z[ok]] = cells[ok, to]
                ch[rows[:len(ok)], to] = 0
                sc, _, mdc = self(ch, n)
                out[ok, k] = (sc - mdc) - (s[ok] - md[ok])               # change in the part beyond Manhattan distance
        return s, out


def run(S, boards, W, **kw):
    S.prefilter, S.prefilter_check, S.proxy = kw.get("prefilter", 0.0), kw.get("check", False), kw.get("proxy", "parent")
    S.n_scored, S.pf_stats = 0, {}
    sols = S.solve_batch(boards, W, [3 * bg.manhattan(b, S.n) + 50 for b in boards])
    assert all(s is not None and bg.replay(b, S.n, s) for b, s in zip(boards, sols))
    return sols, S.n_scored


rng = np.random.default_rng(3)
for n, W in ((4, 24), (5, 40)):
    boards = []
    for _ in range(4):                               # solvable by construction: a random walk from the solved board
        b, z = list(range(1, n * n)) + [0], n * n - 1
        for _ in range(60 if n == 4 else 90):
            k = int(rng.integers(4))
            rr, cc = z // n + bg.DR[k], z % n + bg.DC[k]
            if 0 <= rr < n and 0 <= cc < n:
                b[z], b[rr * n + cc], z = b[rr * n + cc], 0, rr * n + cc
        boards.append(b)
    S = bg.Searcher(n, "cpu", Toy(n), "net", 6, chunk=256)
    plain, cost = run(S, boards, W)
    layers = sum(len(s) for s in plain)
    for a in (1.0, 1.5, 3.0):
        got, c = run(S, boards, W, prefilter=a, proxy="head")
        assert got == plain, (n, a)
        if a == 1.0:
            assert c < 0.62 * cost and c <= W * layers + len(boards), (c, cost)   # W per layer, not every child
    _, c = run(S, boards, W, check=True, proxy="head")
    assert c == cost + len(boards) and all(p == k and k > 0 for p, k in S.pf_stats.values()), (c, cost, S.pf_stats)
    print(f"2. {n}x{n} W={W}: exact head -> the plain beam's solutions at a = 1 / 1.5 / 3 ({plain[0][:12]}...), check 100%, "
          f"positions scored {cost:,} plain, at a = 1 less than 0.62x: ok")
    S0 = bg.Searcher(n, "cpu", Toy(n, exact=False), "net", 6, chunk=256)
    weak, c0 = run(S0, boards, W, prefilter=1.0, proxy="head")           # valid solutions from a head that knows nothing
    assert run(S0, boards, W, prefilter=4.0, proxy="head")[0] == plain    # a >= the branching factor: nothing is filtered
    _, _ = run(S0, boards, W, check=True, proxy="head")
    assert S0.pf_stats[1.0][0] < S0.pf_stats[1.0][1] and S0.pf_stats[2.0][0] >= S0.pf_stats[1.0][0]
print("3. zero head: valid solutions at a = 1, the plain beam at a = 4, the check below 100% at a = 1: ok")

S = bg.Searcher(4, "cpu", model.ExcessNet(ch=8, blocks=1), "net", 6, chunk=64)
for kw, word in ((dict(prefilter=1.0, proxy="head"), "move head"), (dict(prefilter=0.5, proxy="head"), ">= 1")):
    try:
        run(S, [list(range(1, 15)) + [0, 15]], 8, **kw)
        raise AssertionError("accepted")
    except ValueError as e:
        assert word in str(e), e
print("4. refusals: ok")

# 5. v27_head.py: children(), the split by board, a short run on a tiny frozen net
import v27_head as vh  # noqa: E402

n = 4
cells = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0],
                      [5, 1, 2, 3, 0, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12]], dtype=torch.uint8)
ch, legal = vh.children(cells, n)
assert legal.tolist() == [[False, True, False, True], [True, True, True, False]]   # U D L R: the blank steps by DR / DC
for i in range(2):
    for k in range(4):
        want = cells[i].tolist()
        if legal[i, k]:
            z = want.index(0)
            to = (z // n + bg.DR[k]) * n + z % n + bg.DC[k]
            want[z], want[to] = want[to], 0
            assert bg.replay(cells[i].tolist(), n, bg.LET[k]) is not None
        assert ch[i, k].tolist() == want, (i, k)
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    torch.manual_seed(1)
    base = model.ExcessNet(ch=8, blocks=2)
    for p in base.parameters():
        torch.nn.init.normal_(p, std=0.25)
    torch.save({"cfg": base.cfg, "state": base.state_dict()}, tmp / "base.pt")
    files = []
    for n, nb in ((4, 10), (5, 10)):                       # layer files: 10 boards x 6 records x 16 positions, random walks
        rec, bid = [], []
        for b in range(nb):
            for _ in range(6):
                pos = []
                for _ in range(16):
                    c, z = list(range(1, n * n)) + [0], n * n - 1
                    for _ in range(int(rng.integers(20, 60))):
                        k = int(rng.integers(4))
                        rr, cc = z // n + bg.DR[k], z % n + bg.DC[k]
                        if 0 <= rr < n and 0 <= cc < n:
                            c[z], c[rr * n + cc], z = c[rr * n + cc], 0, rr * n + cc
                    pos.append(c)
                rec.append(pos); bid.append(b)
        f = tmp / f"lay_{n}.npz"
        np.savez(f, cells=np.array(rec, dtype=np.uint8), board=np.array(bid, dtype=np.int32), n=np.int32(n))
        files.append(str(f))
    src = vh.Source([files[0]], 0.2, "cpu")
    assert len(src.train) == 8 * 6 * 16 and len(src.test) == 2 * 6 * 16      # the last two of ten boards are held out
    allc = np.load(files[0])["cells"]                                         # records are in board order: 48 train, 12 held out
    assert sorted(map(tuple, src.test.tolist())) == sorted(map(tuple, allc[48:].reshape(-1, 16).tolist()))
    assert sorted(map(tuple, src.train.tolist())) == sorted(map(tuple, allc[:48].reshape(-1, 16).tolist()))
    import contextlib, io  # noqa: E402
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        vh.main(["--init", str(tmp / "base.pt"), "--out", str(tmp / "q.pt"), "--layers", *files, "--steps", "300", "--batch", "64",
                 "--eval-every", "150", "--eval-count", "512", "--held", "0.2", "--q", "32", "--qtaps", "1,2", "--device", "cpu"])
    log = json.loads((tmp / "q_log.json").read_text())
    qn = model.load(tmp / "q.pt")
    ck = torch.load(tmp / "q.pt", map_location="cpu", weights_only=False)
    assert isinstance(qn, model.QNet) and [m["step"] for m in log] == [0, 150, 300] and len(log[0]["held"]) == 2
    assert all(torch.equal(v, qn.state_dict()[k]) for k, v in base.state_dict().items())          # the trunk did not move
    assert log[-1]["r2_mean"] > log[0]["r2_mean"] + 0.1 and all(e["rmse"] < e0["rmse"] for e, e0 in zip(log[-1]["held"], log[0]["held"]))
    assert len(ck["base"]) == 64 and "unchanged, scores equal" in buf.getvalue() and float(qn.q_sd.min()) > 0
    c = torch.from_numpy(np.load(files[1])["cells"].reshape(-1, 25)[:64])
    with torch.no_grad():
        s, d = qn.forward_q(c, 5)
        u, y, lg, dmd = vh.targets(qn, c, 5, False)
        assert torch.equal(base(c, 5)[0], qn(c, 5)[0]) and torch.allclose(d, qn.move_head(u)) and set(dmd[lg].tolist()) <= {-1.0, 1.0}
        kids, _ = vh.children(c, 5)                       # the target is the frozen net's own change beyond Manhattan distance
        want = (base(kids[:, 1], 5)[0] - model.features(kids[:, 1], 5)[1]) - (base(c, 5)[0] - model.features(c, 5)[1])
        assert torch.allclose(y[:, 1][lg[:, 1]], want[lg[:, 1]], atol=1e-5)
    torch.save({"cfg": qn.cfg, "state": qn.state_dict()}, tmp / "notbase.pt")
    try:
        vh.main(["--init", str(tmp / "notbase.pt"), "--out", str(tmp / "x.pt"), "--layers", files[0], "--steps", "1", "--device", "cpu"])
        raise AssertionError("accepted")
    except SystemExit as e:
        assert "plain ExcessNet" in str(e.code)
print(f"5. v27_head.py: children, held-out boards, frozen trunk, the head learns (held-out R2 {log[0]['r2_mean']:.2f} -> {log[-1]['r2_mean']:.2f}), refusal: ok")
print("all passed")
