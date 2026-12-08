"""Regression tests for the second Codex review (CPU, under a minute).

    python train/test_review2.py

Each check is a failing input from the review. The DeepCubeA fork is not needed: a stand-in with the same API (written
to a temp folder by this test) plays the teacher / A* code, and its "network" is Manhattan distance.
"""
import csv
import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import train as tr  # noqa: E402

fails = 0
PY = sys.executable


def check(name, ok, detail=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    fails += not ok


def b4(last):
    return list(range(1, 13)) + last


GOAL = b4([13, 14, 15, 0])
fmt = lambda b: "/".join(" ".join(map(str, b[r * 4:r * 4 + 4])) for r in range(4))  # noqa: E731


class MD(torch.nn.Module):
    def forward(self, c, n):
        return (tr.manhattan_t(c, n),)


# --- training helpers
t = tr.bellman_target(MD(), torch.tensor([GOAL], dtype=torch.uint8), 4)
check("bellman_target of the solved position is 0", float(t[0]) == 0.0, t)
_, acc = tr.order_pairs_loss(torch.zeros(1, 3), torch.zeros(1, 3), torch.ones(1, 3, dtype=torch.bool))
check("order agreement with no comparable pairs is NaN, not 1.0", acc != acc, acc)

# --- stand-in fork (same API as the parts of dph's fork we use)
tmp = tempfile.mkdtemp()
fork = os.path.join(tmp, "fork")
os.makedirs(os.path.join(fork, "environments"))
os.makedirs(os.path.join(fork, "search_methods"))
os.makedirs(os.path.join(fork, "saved_models", "puzzle15", "current"))
open(os.path.join(fork, "environments", "__init__.py"), "w").close()
open(os.path.join(fork, "search_methods", "__init__.py"), "w").close()
open(os.path.join(fork, "environments", "n_puzzle.py"), "w").write('''
import numpy as np, torch.nn as nn, torch.nn.functional as F
class NPuzzleState:
    def __init__(self, tiles): self.tiles = tiles
class Net(nn.Module):
    def __init__(self, n):
        super().__init__(); self.n = n; self.fc = nn.Linear(n ** 4, 1, bias=False)
    def forward(self, x):
        return self.fc(F.one_hot(x.long(), self.n * self.n).float().view(len(x), -1))
class NPuzzle:
    moves = ['U', 'D', 'L', 'R']
    def __init__(self, dim): self.dim = dim; self.dtype = np.uint8
    def get_nnet_model(self): return Net(self.dim)
''')
open(os.path.join(fork, "search_methods", "astar.py"), "w").write('''
import heapq, numpy as np
DR = {0: (1, 0), 1: (-1, 0), 2: (0, 1), 3: (0, -1)}
class _N:
    def __init__(s, t, g, p, m): s.t, s.g, s.p, s.m = t, g, p, m
class AStar:
    def __init__(s, states, env, hfn, weights):
        s.n, s.w = env.dim, weights[0]; t = tuple(states[0].tiles.tolist())
        s.goal = tuple(list(range(1, s.n * s.n)) + [0]); s.best = {t: 0}; s.open = []; s.found = None; s.k = 0
        s._push([_N(t, 0, None, None)], hfn)
    def _push(s, nodes, hfn):
        from environments.n_puzzle import NPuzzleState
        h = hfn([NPuzzleState(np.array(x.t, np.uint8)) for x in nodes])
        for x, hv in zip(nodes, h):
            if x.t == s.goal and (s.found is None or x.g < s.found.g): s.found = x
            s.k += 1; heapq.heappush(s.open, (s.w * x.g + hv, s.k, x))
    def step(s, hfn, batch, include_solved=False, verbose=False):
        new = []
        for _ in range(min(batch, len(s.open))):
            _, _, x = heapq.heappop(s.open); z = x.t.index(0); r, c = divmod(z, s.n)
            for m, (dr, dc) in DR.items():
                rr, cc = r + dr, c + dc
                if 0 <= rr < s.n and 0 <= cc < s.n:
                    t = list(x.t); q = rr * s.n + cc; t[z], t[q] = t[q], t[z]; t = tuple(t)
                    if s.best.get(t, 1 << 30) > x.g + 1: s.best[t] = x.g + 1; new.append(_N(t, x.g + 1, x, m))
        s._push(new, hfn)
    def has_found_goal(s): return [s.found is not None]
    def get_goal_node_smallest_path_cost(s, i): return s.found
def get_path(node):
    sol = []
    while node.p is not None: sol.append(node.m); node = node.p
    return None, sol[::-1], len(sol)
''')
W = torch.zeros(1, 4 ** 4)
for pos in range(16):
    for tile in range(1, 16):
        W[0, pos * 16 + tile] = abs(pos // 4 - (tile - 1) // 4) + abs(pos % 4 - (tile - 1) % 4)
torch.save({"fc.weight": W}, os.path.join(fork, "saved_models", "puzzle15", "current", "model_state_dict.pt"))

# --- teacher metrics for exact sources; zero fractions mean no loss
ex = os.path.join(tmp, "ex.bin")
up = os.path.join(tmp, "up.bin")
with open(ex, "wb") as f, open(up, "wb") as g:
    f.write(struct.pack("<4sIII", b"SPD1", 4, 24, 0))
    g.write(struct.pack("<4sIII", b"SPD1", 4, 24, 0))
    starts = [b4([13, 14, 0, 15]), b4([13, 0, 14, 15]), b4([0, 13, 14, 15])]
    for bid in range(40):
        s0 = starts[bid % 3]
        d = s0.index(0) - 12
        lab = 3 - d
        f.write(struct.pack("<IHBB16B", bid, lab, 0, 0, *s0))
        g.write(struct.pack("<IHBB16B", bid, lab, 0, 0, *s0))
        g.write(struct.pack("<IHBB16B", bid, 0, 0, 0, *GOAL))
out = os.path.join(tmp, "m.pt")
r = subprocess.run([PY, os.path.join(HERE, "train.py"), "--exact", ex, "--upper", up, "--steps", "4", "--eval-every", "2",
                    "--bs", "16", "--ch", "8", "--blocks", "1", "--device", "cpu", "--teacher", "dca:" + fork,
                    "--teacher-sizes", "4", "--teacher-mode", "order", "--teacher-frac", "0", "--label-weight", "0",
                    "--out", out], capture_output=True, text=True)
m = json.load(open(out.replace(".pt", "_log.json")))[-1] if r.returncode == 0 else {}
check("teacher metrics reported for exact sources", "teacher_mae" in m.get("exact_4x4_ex", {}), r.stderr[-500:] or m)
check("--teacher-frac 0 applies no teacher loss", m.get("teacher_loss", 1) == 0, m.get("teacher_loss"))

# --- A*: an already-solved board is the empty solution, not a crash
bf = os.path.join(tmp, "b.txt")
open(bf, "w").write(fmt(GOAL) + "\n" + fmt(b4([13, 14, 0, 15])) + "\n")
oc = os.path.join(tmp, "a.csv")
r = subprocess.run([PY, os.path.join(HERE, "xsearch.py"), "astar", bf, oc, "--heuristic", "dca:" + fork, "--batch", "10",
                    "--device", "cpu"], capture_output=True, text=True)
rows = list(csv.DictReader(open(oc))) if os.path.exists(oc) else []
check("A*: solved board -> valid empty solution; the run completes",
      r.returncode == 0 and len(rows) == 2 and rows[0]["valid"] == "1" and rows[0]["moves"] == "0"
      and rows[1]["valid"] == "1", r.stderr[-500:] or rows)

# --- endgame_check report: a 'valid' empty re-solve of an unsolved cut is not counted; cut100 is parsed
pre = os.path.join(tmp, "eg")
orig_csv = os.path.join(tmp, "orig.csv")
with open(orig_csv, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
    w.writerow([0, 3, 0, "", 0, 1, "DUL"])
b1 = os.path.join(tmp, "b1.txt")
open(b1, "w").write(fmt(b4([13, 14, 0, 15])) + "\n")
r = subprocess.run([PY, os.path.join(HERE, "endgame_check.py"), "cut", b1, orig_csv, pre, "--fracs", "0,1"],
                   capture_output=True, text=True)
for tag, sol in (("00", ""), ("100", "")):
    with open(f"{pre}_cut{tag}_x.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
        w.writerow([0, 0, 0, "", 0, 1, sol])
r = subprocess.run([PY, os.path.join(HERE, "endgame_check.py"), "report", pre, f"{pre}_cut00_x.csv", f"{pre}_cut100_x.csv"],
                   capture_output=True, text=True)
lines = r.stdout.splitlines()
check("report: invalid empty re-solve at 0% is not counted (no '100%' saving)",
      r.returncode == 0 and not any(x.strip().startswith("0 ") or "100.0%" in x for x in lines)
      and any("did not solve" in x for x in lines), r.stdout + r.stderr[-300:])
check("report: _cut100 is parsed and a goal cut does not divide by zero",
      any(x.strip().startswith("100") and "n/a" in x for x in lines), r.stdout + r.stderr[-300:])

# --- onpolicy build: a valid empty re-solve at a goal cut is used; a goal-only original does not crash
with open(orig_csv, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
    w.writerow([0, 3, 0, "", 0, 1, "LRL"])
r = subprocess.run([PY, os.path.join(HERE, "endgame_check.py"), "cut", b1, orig_csv, pre, "--fracs", "0.4"],
                   capture_output=True, text=True)
with open(f"{pre}_cut40_x.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "solution"])
    w.writerow([0, ""])
op = os.path.join(tmp, "op")
r = subprocess.run([PY, os.path.join(HERE, "onpolicy.py"), "build", b1, orig_csv, pre, op, f"{pre}_cut40_x.csv"],
                   capture_output=True, text=True)
best = [x for x in csv.DictReader(open(op + ".csv")) if x["kind"] == "best"] if os.path.exists(op + ".csv") else []
check("onpolicy: empty re-solve at a goal cut selects the prefix 'L'",
      r.returncode == 0 and len(best) == 1 and best[0]["solution"] == "L", r.stderr[-400:] or best)
g1 = os.path.join(tmp, "g.txt")
open(g1, "w").write(fmt(GOAL) + "\n")
with open(orig_csv, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
    w.writerow([0, 0, 0, "", 0, 1, ""])
subprocess.run([PY, os.path.join(HERE, "endgame_check.py"), "cut", g1, orig_csv, pre + "g", "--fracs", "0"],
               capture_output=True, text=True)
with open(f"{pre}g_cut00_x.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "solution"])
    w.writerow([0, ""])
r = subprocess.run([PY, os.path.join(HERE, "onpolicy.py"), "build", g1, orig_csv, pre + "g", op + "g", f"{pre}g_cut00_x.csv"],
                   capture_output=True, text=True)
check("onpolicy: goal-only original builds without ZeroDivisionError", r.returncode == 0, r.stderr[-400:])

# --- rank_pairs: an empty run writes nothing and says so
dca = os.path.join(tmp, "dca.csv")
with open(dca, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["id", "moves", "md", "solution"])
    w.writerow([1, 2, 2, "LL"])
bb = os.path.join(tmp, "bb.txt")
open(bb, "w").write(fmt(b4([13, 14, 15, 0])) + "\n" + fmt(b4([13, 0, 14, 15])) + "\n")
npz = os.path.join(tmp, "r.npz")
net_ck = os.path.join(tmp, "tiny.pt")
torch.save({"state": tr.ExcessNet(8, 1).state_dict(), "cfg": {"ch": 8, "blocks": 1}}, net_ck)
r = subprocess.run([PY, os.path.join(HERE, "rank_pairs.py"), bb, dca, npz, "--model", net_ck, "--K", "2", "--W", "4",
                    "--device", "cpu", "--chunk", "64"], capture_output=True, text=True)
check("rank_pairs: no records -> exits with a message, writes no file",
      r.returncode != 0 and not os.path.exists(npz) and "no ranking records" in (r.stdout + r.stderr), r.stderr[-400:])

# --- EnsTeacher: output on a move-like scale, so two-move pairs clear the order loss's 0.5 gap
class _MDNet(torch.nn.Module):  # stand-in member: k * Manhattan distance (+ b); any positive scale
    def __init__(self, k, b):
        super().__init__()
        self.k, self.b = k, b

    def forward(self, cells, n):
        return (self.k * tr.manhattan_t(cells, n) + self.b,)


g = torch.Generator().manual_seed(0)
starts = []
for _ in range(64):  # random-walk 6x6 positions from the goal
    c = torch.tensor(list(range(1, 36)) + [0], dtype=torch.uint8)[None]
    for _ in range(int(torch.randint(20, 200, (1,), generator=g))):
        ch, ok = tr.children(c, 6)
        c = ch[0, torch.multinomial(ok[0].float(), 1, generator=g)]
    starts.append(c)
gc, gok = tr.two_step(torch.cat(starts), 6)
ens = tr.EnsTeacher([_MDNet(1.0, 0.0), _MDNet(3.5, 40.0)])
ht = ens(gc.view(-1, 36), 6)[0].view(64, 16)
md = tr.manhattan_t(gc.view(-1, 36), 6).view(64, 16)
dt, dm = ht[:, :, None] - ht[:, None, :], md[:, :, None] - md[:, None, :]
v = gok[:, :, None] & gok[:, None, :] & (dm.abs() >= 2)
check("EnsTeacher: MD-ordered members -> pairs 2 MD apart differ by ~2 (clear the 0.5 gap)",
      bool(v.any()) and float((dt[v] - dm[v]).abs().max()) < 1e-3, f"max dev {float((dt[v] - dm[v]).abs().max()):.4f}")

print("all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
