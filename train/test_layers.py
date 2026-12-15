"""Layer sets (layers.py, train.py --layers / --teacher-file, beam_gpu record_every). CPU, about a minute.
1. record_every: recorded depths hold exactly what record_every=1 records there; the others are None; same solutions
2. layers.py build: shapes; a record's positions are distinct, come from one depth of one board (reachable in exactly
   that many moves' parity from the start), and t is the teacher's value of each
3. layer_agreement: 1 for the teacher itself, 0 for its negation, NaN without comparable pairs; agree runs
4. train.py with --layers and --teacher-file: runs, reports layer metrics and layers_loss; the layer loss alone
   (label weight 0, no other teacher) raises layer_pairs on held-out boards
5. keep_links: the links are exactly the (parent, child) pairs of consecutive layers that are one move apart on the
   same board, including parents whose child was kept as another parent's copy; the search itself is unchanged
6. lifetimes: equal to a direct recursion over the links, with the cap and the end-of-search rule
7. build --life with a network teacher and with --teacher life; the life report; training on a lifetime file
8. --layers-sub, --layers-each, per-file losses
9. --layers FILE.npz@weight@gap: a file's own gap
10. rollout: the stored outcomes equal a direct beam from each position (unsolved = the cap), the source's labels are
    carried over, the same seed picks the same positions; rollout-check; training on an outcome file
11. build --life --narrow: each record is half from the best NARROW of the wide beam's layer (rank = score order),
    up to a quarter violations (below the cutoff, long-lived), the rest from below the cutoff, with the ranks and
    lifetimes of that very layer; without --narrow the file is unchanged; rollout carries rank / stratum; viol-check
12. elite lifetimes (lifetimes(top=N): a line counts only while among the best N of its layer) against a brute-force
    walk of the links; build --elite-out leaves the standard file as it was and writes the file --elite would; rollout
    carries both lifetimes and viol-check splits the violations by them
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

# 5 ---------------------------------------------------------------------------------------------------------------
import layers as ly  # noqa: E402
S = bg.Searcher(n, "cpu", None, "md2", K=4)
S.record_top = 30
plain = S.solve_batch(boards[:4], 30, caps)
S.keep_links = True
assert S.solve_batch(boards[:4], 30, caps) == plain            # recording links does not change the search
links, tops = S.links, S.tops
assert len(links) == len(tops) > 6


def neighbours(P, Cc):
    """(len(P), len(Cc)) bool: Cc[j] is one move from P[i]."""
    diff = P[:, None, :] != Cc[None, :, :]
    two = diff.sum(2) == 2
    zp, zc = (P == 0).argmax(1), (Cc == 0).argmax(1)
    adj = (np.abs(zp[:, None] // n - zc[None, :] // n) + np.abs(zp[:, None] % n - zc[None, :] % n)) == 1
    return two & adj


extra = 0
prev_cells, prev_bid = np.array(boards[:4], np.uint8), np.arange(4)
for d in range(len(links)):
    par, child, bid = (x.numpy() for x in links[d])
    cb_, cc = tops[d][0].numpy(), tops[d][1].numpy()
    assert (cb_ == bid).all() and len(cc) == len(bid)
    nb = neighbours(prev_cells, cc) & (prev_bid[:, None] == cb_[None, :])
    want = {(int(i), int(j)) for i, j in zip(*np.nonzero(nb))}
    got = set(zip(par.tolist(), child.tolist()))
    assert got == want, (d, len(got), len(want))            # every kept parent that reaches a kept child, no others
    assert set(child.tolist()) == set(range(len(cc)))        # every kept position has a parent
    extra += len(got) - len(cc)
    prev_cells, prev_bid = cc, cb_
assert extra > 0, "no position with two parents: the test does not cover the dedup case"
print(f"5. links = all (parent, child) neighbour pairs of consecutive layers ({extra} extra-parent links): ok")

# 6 ---------------------------------------------------------------------------------------------------------------
cap = 5
life = ly.lifetimes(links, cap)
L = len(links)
last = {}
for d in range(L):
    for b in set(links[d][2].tolist()):
        last[b] = d
desc = [None] * L                      # deepest layer with a descendant, by plain recursion over the links
desc[L - 1] = [L - 1] * len(links[L - 1][2])
for d in range(L - 2, -1, -1):
    r = [d] * len(links[d][2])
    for p, c in zip(links[d + 1][0].tolist(), links[d + 1][1].tolist()):
        r[p] = max(r[p], desc[d + 1][c])
    desc[d] = r
short = 0
for d in range(L):
    b = links[d][2].tolist()
    want = [cap if desc[d][i] >= last[b[i]] else min(cap, desc[d][i] - d) for i in range(len(b))]
    assert life[d].tolist() == want, d
    short += sum(x < cap for x in want)
assert short > 50
print(f"6. lifetimes match a direct recursion ({short} positions dropped within {cap} layers): ok")

# 7 ---------------------------------------------------------------------------------------------------------------
npz3, npz4 = os.path.join(tmp, "life_t.npz"), os.path.join(tmp, "life_l.npz")
base = [PY, os.path.join(HERE, "layers.py"), "build", bf, None, "--model", stu, "--W", "40", "--every", "3", "--m", "8",
        "--K", "4", "--device", "cpu", "--life", "6"]
for out_, teach in ((npz3, tea), (npz4, "life")):
    cmd = base[:]; cmd[4] = out_
    r = subprocess.run(cmd + ["--teacher", teach], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "lifetimes (cap 6)" in r.stdout
z3, z4 = np.load(npz3), np.load(npz4)
assert (z3["cells"] == z4["cells"]).all() and (z3["life"] == z4["life"]).all()      # same beam, same sample
lf = z3["life"]
assert lf.shape == z3["t"].shape and lf.min() >= 0 and lf.max() == 6 and (lf < 6).mean() > 0.2
assert np.allclose(z4["t"], -lf / 4.0)
with torch.no_grad():
    assert torch.allclose(torch.from_numpy(z3["t"]), T(torch.from_numpy(z3["cells"].reshape(-1, N)), n)[0].view(len(lf), 8),
                          atol=1e-4)
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "life", npz3, "--model", stu, "--gap", "0", "--device", "cpu"],
                   capture_output=True, text=True)
assert r.returncode == 0 and "T with life" in r.stdout and len(r.stdout.splitlines()) >= 4, r.stderr[-2000:] + r.stdout
# with the teacher itself as --model, teacher and net are the same scorer: 'T with N' is 1 and N never opposes T
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "life", npz3, "--model", tea, "--gap", "0", "--device", "cpu"],
                   capture_output=True, text=True)
row = [x for x in r.stdout.splitlines() if x.strip().startswith("all")][0]
left, right = row.split("|")
assert float(left.split()[-1]) == 1.0, row
assert float(left.split()[3]) == float(left.split()[5]), row     # N with life == T with life (all pairs clear at gap 0)
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "life", npz4, "--model", stu, "--device", "cpu"],
                   capture_output=True, text=True)
assert r.returncode != 0
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "build", bf, npz4, "--model", stu, "--teacher", "life", "--device",
                    "cpu"], capture_output=True, text=True)
assert r.returncode != 0 and "needs --life" in r.stderr
# a lifetime file trains like any layer set
o = os.path.join(tmp, "lt.pt")
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--steps", "3", "--eval-every", "3", "--bs", "32",
                    "--ch", "8", "--blocks", "1", "--device", "cpu", "--label-weight", "0", "--layers", npz4, "--layers-share",
                    "1", "--layers-gap", "0.5", "--out", o], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
assert json.load(open(o.replace(".pt", "_log.json")))[-1]["layers_loss"] > 0
print("7. build --life (network teacher and --teacher life), life report, training on a lifetime file: ok")

# 8 ---------------------------------------------------------------------------------------------------------------
L = tr.LayerSource(npz, "cpu", 1.0)
g8 = torch.Generator().manual_seed(5)
c8, t8 = L.batch(50, g8, sub=3)
assert c8.shape == (50, 3, N) and t8.shape == (50, 3)
recs = {tuple(map(tuple, r.tolist())): L.t[i] for i, r in enumerate(L.cells)}
allpos = {}
for i in range(len(L.cells)):
    for j in range(L.m):
        allpos.setdefault(tuple(L.cells[i, j].tolist()), set()).add(round(float(L.t[i, j]), 4))
for i in range(50):
    rows = [tuple(x) for x in c8[i].tolist()]
    assert len(set(rows)) == 3                                    # distinct positions of one record
    assert all(round(float(t8[i, k]), 4) in allpos[rows[k]] for k in range(3))   # each with its own label
    assert any(all(r in {tuple(x) for x in rec.tolist()} for r in rows) for rec in L.cells)
ca, ta = L.batch(7, torch.Generator().manual_seed(1))
cb, tb = L.batch(7, torch.Generator().manual_seed(1), sub=0)
assert torch.equal(ca, cb) and ca.shape == (7, L.m, N)
o = os.path.join(tmp, "each.pt")
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--steps", "6", "--eval-every", "6", "--bs", "32",
                    "--ch", "8", "--blocks", "1", "--device", "cpu", "--label-weight", "0", "--layers", npz, npz4 + "@0.25",
                    "--layers-share", "1", "--layers-each", "--layers-sub", "4", "--layers-gap", "0.5", "--out", o],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
m = json.load(open(o.replace(".pt", "_log.json")))[-1]
assert m["layers_loss_lay"] > 0 and m["layers_loss_life_l"] > 0, m      # both files drawn, logged separately
assert "train_layer_pairs" in m["layers_4x4_lay"], m
print("8. --layers-sub (distinct positions of one record, own labels), --layers-each, per-file losses: ok")

# 9 ---------------------------------------------------------------------------------------------------------------
# FILE.npz@weight@gap: a file's own gap is used for its loss and its evals (a huge gap leaves no pairs: loss 0, NaN pairs)
o = os.path.join(tmp, "gap.pt")
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--steps", "4", "--eval-every", "4", "--bs", "32",
                    "--ch", "8", "--blocks", "1", "--device", "cpu", "--label-weight", "0", "--layers", npz + "@1@1e9",
                    npz4 + "@0.25", "--layers-share", "1", "--layers-each", "--layers-gap", "0.5", "--out", o],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
assert "weight 1.0, gap 1e+09" in r.stdout and "weight 0.25\n" in r.stdout
m = json.load(open(o.replace(".pt", "_log.json")))[-1]
assert m["layers_loss_lay"] == 0 and m["layers_loss_life_l"] > 0, m
assert m["layers_4x4_lay"]["layer_pairs"] != m["layers_4x4_lay"]["layer_pairs"]          # NaN: no pair clears the gap
assert m["layers_4x4_life_l"]["layer_pairs"] == m["layers_4x4_life_l"]["layer_pairs"]
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--steps", "1", "--device", "cpu", "--layers",
                    npz + "@1@2@3", "--out", o], capture_output=True, text=True)
assert r.returncode != 0 and "expected FILE.npz" in r.stderr
print("9. --layers FILE.npz@weight@gap: ok")

# 10 --------------------------------------------------------------------------------------------------------------
# rollout: outcomes = the length of the solution a narrow beam finds from each sampled position
ro1, ro2 = os.path.join(tmp, "ro1.npz"), os.path.join(tmp, "ro2.npz")
for out_, w_ in ((ro1, "12"), (ro2, "30")):
    r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "rollout", npz3, out_, "--model", stu, "--W", w_, "--records", "9",
                        "--sub", "5", "--seed", "4", "--K", "4", "--device", "cpu"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "9 records x 5" in r.stdout
src_, a1, a2 = np.load(npz3), np.load(ro1), np.load(ro2)
assert a1["cells"].shape == (9, 5, N) and a1["t"].shape == (9, 5) and (a1["cells"] == a2["cells"]).all()   # same seed
assert str(a1["kind"]) == "rollout" and int(a1["W"]) == 12 and int(a2["W"]) == 30
for i in range(9):                                   # each record: 5 distinct positions of one source record, labels kept
    cand = [k for k in range(len(src_["cells"])) if src_["board"][k] == a1["board"][i] and src_["depth"][k] == a1["depth"][i]]
    assert len(cand) == 1
    rows = {tuple(x): j for j, x in enumerate(src_["cells"][cand[0]].tolist())}
    js = [rows[tuple(x)] for x in a1["cells"][i].tolist()]
    assert len(set(js)) == 5
    assert np.allclose(a1["t0"][i], src_["t"][cand[0]][js]) and (a1["life"][i] == src_["life"][cand[0]][js]).all()
Sr = bg.Searcher(n, "cpu", [ly.load_spec(stu, n, "cpu")], "net", 4)
flat = a1["cells"].reshape(-1, N).tolist()
capsr = [3 * bg.manhattan(b, n) + 50 for b in flat]
want = Sr.solve_batch(flat, 12, capsr)
for b, w_, got, ok_, cap_ in zip(flat, want, a1["t"].reshape(-1), a1["solved"].reshape(-1), capsr):
    assert (w_ is not None) == bool(ok_) and got == (len(w_) if w_ is not None else cap_)
assert a1["solved"].sum() >= 20, "too few rollouts solved for the test to mean anything"
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "rollout-check", ro1, "--model", stu, "--other", ro1, "--device", "cpu"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
blk = r.stdout.split("referee = rollout W=12")[1].strip().splitlines()[2:5]
assert len(blk) == 3 and all(x.split()[2] in ("1.0000", "n/a") for x in blk), blk     # a file agrees with itself
assert "referee = teacher" in r.stdout                  # the source file had a network teacher
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "rollout-check", ro1, "--model", stu, "--other", ro2, "--device", "cpu"],
                   capture_output=True, text=True)
assert r.returncode == 0 and "referee = rollout W=30" in r.stdout, r.stderr[-2000:]
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "rollout-check", npz3, "--model", stu, "--device", "cpu"],
                   capture_output=True, text=True)
assert r.returncode != 0
o = os.path.join(tmp, "rot.pt")
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--steps", "3", "--eval-every", "3", "--bs", "32",
                    "--ch", "8", "--blocks", "1", "--device", "cpu", "--label-weight", "0", "--layers", ro1 + "@0.25@1",
                    "--layers-share", "1", "--out", o], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
assert json.load(open(o.replace(".pt", "_log.json")))[-1]["layers_loss_ro1"] > 0
print(f"10. rollout ({int(a1['solved'].sum())}/45 solved at W=12), rollout-check, training on an outcome file: ok")

# 11 --------------------------------------------------------------------------------------------------------------
# build --narrow: records of a wide beam's layer stratified against a narrower beam's cutoff
nw = os.path.join(tmp, "nw.npz")
cmd = base[:]; cmd[4] = nw
r = subprocess.run(cmd + ["--teacher", "life", "--narrow", "10", "--long", "3"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
assert "against a narrow cutoff of 10" in r.stdout and "lifetimes (cap 6)" in r.stdout
zn = np.load(nw)
Cn, rk, km, lfn = zn["cells"], zn["rank"], zn["stratum"], zn["life"]
Rn = len(Cn)
assert Rn > 20 and Cn.shape == (Rn, 8, N) and rk.shape == km.shape == lfn.shape == (Rn, 8)
assert int(zn["narrow"]) == 10 and int(zn["long"]) == 3 and np.allclose(zn["t"], -lfn / 4.0)
assert ((km == 0).sum(1) == 4).all() and ((km == 1).sum(1) <= 2).all() and (km == 1).sum() > 10
assert (rk[km == 0] < 10).all() and (rk[km > 0] >= 10).all() and (lfn[km == 1] >= 3).all()
assert all(len(set(x)) == 8 for x in rk.tolist())
# the same beam run directly: the record's positions are the layer's positions at those ranks, with their lifetimes,
# and rank order is the beam's score order
Sn = bg.Searcher(n, "cpu", [ly.load_spec(stu, n, "cpu")], "net", 4)
Sn.record_top, Sn.record_every, Sn.keep_links = 40, 3, True
bln = [list(map(int, b)) for b in boards]
Sn.solve_batch(bln, 40, [3 * bg.manhattan(b, n) + 50 for b in bln])
lifen = ly.lifetimes(Sn.links, 6)
lastn = {}
for d_, (_, _, b_) in enumerate(Sn.links):
    for x in set(b_.tolist()):
        lastn[x] = d_
full = 0
for i in range(Rn):
    ids, lay = Sn.tops[zn["depth"][i] - 1]
    rows = (ids == int(zn["board"][i])).nonzero(as_tuple=True)[0]
    assert (lay[rows][torch.from_numpy(rk[i]).long()].numpy() == Cn[i]).all()
    assert (lifen[zn["depth"][i] - 1][rows][torch.from_numpy(rk[i]).long()].numpy() == lfn[i]).all()
    sc = Sn.score(lay[rows])
    assert (sc[1:] >= sc[:-1]).all(), "a layer is not stored best score first"
    assert zn["depth"][i] - 1 + 3 <= lastn[int(zn["board"][i])]       # not within --long of the board's last layer
    lv = lifen[zn["depth"][i] - 1][rows].numpy()
    nv = int((lv[10:] >= 3).sum())                   # every violation of the layer is taken while there is room for it
    assert (km[i] == 1).sum() == min(2, nv)
    full += nv >= 2
assert 0 < full, "no layer with enough violations: the test means nothing"
# without --narrow nothing changed: the uniform lifetime file of part 7 is rebuilt bit for bit
again = os.path.join(tmp, "life_again.npz")
cmd = base[:]; cmd[4] = again
r = subprocess.run(cmd + ["--teacher", "life"], capture_output=True, text=True)
assert r.returncode == 0 and "narrow cutoff" not in r.stdout
za = np.load(again)
assert (za["cells"] == z4["cells"]).all() and (za["life"] == z4["life"]).all() and "rank" not in za
for bad, msg in ((["--narrow", "40", "--life", "6"], "must be below"), (["--narrow", "10"], "needs --life")):
    r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "build", bf, nw + ".x", "--model", stu, "--teacher", tea, "--W", "40",
                        "--K", "4", "--device", "cpu"] + bad, capture_output=True, text=True)
    assert r.returncode != 0 and msg in r.stderr, r.stderr[-500:]
# rollout keeps each position's rank and stratum; viol-check compares the strata's real outcomes
ron = os.path.join(tmp, "ron.npz")
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "rollout", nw, ron, "--model", stu, "--W", "12", "--records", "12",
                    "--sub", "6", "--seed", "1", "--K", "4", "--device", "cpu"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
zr = np.load(ron)
assert zr["rank"].shape == zr["stratum"].shape == zr["life"].shape == (12, 6) and int(zr["narrow"]) == 10
for i in range(12):
    k = [j for j in range(Rn) if zn["board"][j] == zr["board"][i] and zn["depth"][j] == zr["depth"][i]]
    assert len(k) == 1
    at = {tuple(x): j for j, x in enumerate(Cn[k[0]].tolist())}
    js = [at[tuple(x)] for x in zr["cells"][i].tolist()]
    assert (zr["rank"][i] == rk[k[0]][js]).all() and (zr["stratum"][i] == km[k[0]][js]).all()
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "viol-check", ron, "--short", "1"], capture_output=True, text=True)
assert r.returncode == 0 and "violations minus another group" in r.stdout, r.stderr[-2000:]
import contextlib, io  # noqa: E401,E402
with contextlib.redirect_stdout(io.StringIO()):
    got = ly.viol_check(type("A", (), {"file": ron, "short": 1})())
tt = np.where(zr["solved"], zr["t"], np.nan).astype(np.float64)
vi, tp = (zr["rank"] >= 10) & (zr["life"] >= 3) & zr["solved"], (zr["rank"] < 10) & zr["solved"]
dl = [tt[i][vi[i]].mean() - tt[i][tp[i]].mean() for i in range(12) if vi[i].any() and tp[i].any()]
assert len(dl) >= 2 and abs(got["all", "top, all"][0] - np.mean(dl)) < 1e-4
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "viol-check", ro1], capture_output=True, text=True)
assert r.returncode != 0 and "viol-check needs" in r.stderr
o = os.path.join(tmp, "nwt.pt")
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--steps", "3", "--eval-every", "3", "--bs", "32",
                    "--ch", "8", "--blocks", "1", "--device", "cpu", "--label-weight", "0", "--layers", nw + "@0.25",
                    "--layers-share", "1", "--layers-gap", "0.5", "--layers-sub", "4", "--out", o], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
assert json.load(open(o.replace(".pt", "_log.json")))[-1]["layers_loss_nw"] > 0
print(f"11. build --narrow ({Rn} records, {int((km == 1).sum())} violations), rollout with ranks, viol-check, training: ok")
# 12 --------------------------------------------------------------------------------------------------------------
# elite lifetimes: brute force over the links of the beam of part 11 (Sn: W=40, cutoff 10, cap 6)
elin = ly.lifetimes(Sn.links, 6, 10)
Ln = len(Sn.links)
rankn = []
for d in range(Ln):
    b = Sn.links[d][2].tolist()
    first = {}
    for k_, x in enumerate(b):
        first.setdefault(x, k_)
    rankn.append([k_ - first[x] for k_, x in enumerate(b)])
kids = [None] + [{} for _ in range(Ln - 1)]
for d in range(1, Ln):
    for p_, c_ in zip(Sn.links[d][0].tolist(), Sn.links[d][1].tolist()):
        kids[d].setdefault(p_, set()).add(c_)
checked = differ = 0
for d in range(0, Ln, 5):
    b = Sn.links[d][2].tolist()
    for i in range(0, len(b), 3):
        cur, reach_all, reach_el = {i}, d, (d if rankn[d][i] < 10 else -1)
        for e in range(d + 1, Ln):
            cur = set().union(*[kids[e].get(x, set()) for x in cur]) if cur else set()
            if not cur:
                break
            reach_all = e
            if any(rankn[e][x] < 10 for x in cur):
                reach_el = e
        want_all = 6 if reach_all >= lastn[b[i]] else min(6, reach_all - d)
        want_el = 6 if reach_el >= lastn[b[i]] else min(6, max(0, reach_el - d))
        assert int(lifen[d][i]) == want_all and int(elin[d][i]) == want_el, (d, i, want_all, want_el)
        assert want_el <= want_all
        checked += 1
        differ += want_el != want_all
assert checked > 200 and differ > 20, (checked, differ)
# build --elite-out: the standard file is the file of part 11 (plus the two lifetimes of each position), the second file
# is what --elite gives with the next seed
nw2, el2, el3 = (os.path.join(tmp, x) for x in ("nw2.npz", "el2.npz", "el3.npz"))
cmd = base[:]; cmd[4] = nw2
r = subprocess.run(cmd + ["--teacher", "life", "--narrow", "10", "--long", "3", "--elite-out", el2], capture_output=True, text=True)
assert r.returncode == 0 and "elite file" in r.stdout and "among the best 10 >= 3 layers later" in r.stdout, r.stderr[-3000:]
z2, ze = np.load(nw2), np.load(el2)
for k_ in ("cells", "t", "life", "rank", "stratum", "board", "depth"):
    assert np.array_equal(z2[k_], zn[k_]), k_
assert np.array_equal(z2["life_all"], z2["life"]) and (z2["life_elite"] <= z2["life_all"]).all() and int(z2["elite"]) == 0
assert int(ze["elite"]) == 1 and np.array_equal(ze["life"], ze["life_elite"]) and (ze["life"] <= ze["life_all"]).all()
assert np.allclose(ze["t"], -ze["life"] / 4.0) and ze["cells"].shape[1:] == (8, N) and len(ze["cells"]) > 20
ek, er = ze["stratum"], ze["rank"]
assert ((ek == 0).sum(1) == 4).all() and (er[ek == 0] < 10).all() and (er[ek > 0] >= 10).all() and (ek == 1).sum() > 5
assert (ze["life"][ek == 1] >= 3).all()         # (stratum 2 may hold more of them when a layer has over m // 4)
for i in range(len(ze["cells"])):                      # positions, plain and elite lifetimes are that layer's
    ids, lay = Sn.tops[ze["depth"][i] - 1]
    rows = (ids == int(ze["board"][i])).nonzero(as_tuple=True)[0][torch.from_numpy(er[i]).long()]
    assert (lay[rows].numpy() == ze["cells"][i]).all()
    assert (elin[ze["depth"][i] - 1][rows].numpy() == ze["life"][i]).all()
    assert (lifen[ze["depth"][i] - 1][rows].numpy() == ze["life_all"][i]).all()
cmd = base[:]; cmd[4] = el3
r = subprocess.run(cmd + ["--teacher", "life", "--narrow", "10", "--long", "3", "--elite", "--seed", "1"], capture_output=True, text=True)
assert r.returncode == 0 and "elite file" not in r.stdout, r.stderr[-3000:]
z3 = np.load(el3)
for k_ in ("cells", "t", "life", "rank", "stratum", "board", "depth", "life_all", "life_elite", "elite"):
    assert np.array_equal(z3[k_], ze[k_]), k_
for bad, msg in ((["--elite"], "need --narrow"), (["--narrow", "10", "--elite", "--elite-out", el3], "not with --elite")):
    cmd = base[:]; cmd[4] = nw + ".y"
    r = subprocess.run(cmd + ["--teacher", "life"] + bad, capture_output=True, text=True)
    assert r.returncode != 0 and msg in r.stderr, r.stderr[-500:]
# rollout carries both lifetimes; viol-check splits the violations of a standard file by the elite lifetime
ro2 = os.path.join(tmp, "ro2.npz")
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "rollout", nw2, ro2, "--model", stu, "--W", "12", "--records", "30",
                    "--sub", "8", "--seed", "1", "--K", "4", "--device", "cpu"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
zq = np.load(ro2)
assert zq["life_all"].shape == zq["life_elite"].shape == (30, 8) and int(zq["elite"]) == 0
with contextlib.redirect_stdout(io.StringIO()) as buf:
    got = ly.viol_check(type("A", (), {"file": ro2, "short": 1})())
assert "elite later = its line is among the best 10 again 3+ layers on" in buf.getvalue()
tq = np.where(zq["solved"], zq["t"], np.nan).astype(np.float64)
lowq = (zq["rank"] >= 10) & (zq["life_all"] >= 3) & zq["solved"]
ve, vn = lowq & (zq["life_elite"] >= 3), lowq & (zq["life_elite"] < 3)
dq = [tq[i][ve[i]].mean() - tq[i][vn[i]].mean() for i in range(30) if ve[i].any() and vn[i].any()]
if len(dq) >= 2:
    assert abs(got["split", "violations"][0] - np.mean(dq)) < 1e-4
else:
    assert ("split", "violations") not in got
ro3 = os.path.join(tmp, "ro3.npz")                         # an elite file has no split (its violations are the elite ones)
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "rollout", el2, ro3, "--model", stu, "--W", "12", "--records", "8",
                    "--sub", "6", "--seed", "1", "--K", "4", "--device", "cpu"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
r = subprocess.run([PY, os.path.join(HERE, "layers.py"), "viol-check", ro3, "--short", "1"], capture_output=True, text=True)
assert r.returncode == 0 and "elite later" not in r.stdout and "violations minus another group" in r.stdout, r.stderr[-2000:]
print(f"12. elite lifetimes ({checked} positions by brute force, {differ} differ from plain), --elite-out / --elite, "
      f"viol-check split ({len(dq)} records with both kinds): ok")
print("all passed")
