"""Regression tests for the issues found in the first Codex review (CPU only, ~1 min).

    python train/test_review.py

1. a board's beam must not depend on where it sits in the batch (score ties broken by state hash)
2. dedup / recent-layer checks match the exact (board, hash) pair, never a wrapped combined key
3. an already-solved board is a solution of length 0, not a failure
4. validation solution starts are found before subsampling
5-8. the DCA importer: split by sheet row, repeated boards dropped, bad rows counted, empty splits safe
"""
import os
import random
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import beam_gpu as bg  # noqa: E402
import train as tr  # noqa: E402

torch.set_num_threads(1)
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


# 1. batch-position independence, including the reviewer's input (md2 has many score ties)
s = bg.Searcher(4, "cpu", heuristic="md2", K=0)
b = [5, 2, 3, 4, 1, 9, 0, 8, 6, 14, 7, 11, 13, 15, 10, 12]
a, c = s.solve_batch([b, b], 1, [35, 35])
check("same board twice in a batch gives the same result", a == c, (a, c))
boards = [scramble(4, 60, i) for i in range(6)]
caps = [200] * 6
alone = [s.solve_batch([x], 8, [200])[0] for x in boards]
fwd = s.solve_batch(boards, 8, caps)
rev = s.solve_batch(boards[::-1], 8, caps)[::-1]
check("batched == one at a time (6 boards, W=8)", fwd == alone, (fwd, alone))
check("batch order reversed == forward", rev == fwd, (rev, fwd))
for x, sol in zip(boards, fwd):
    check("solution replays", sol is not None and bg.replay(x, 4, sol))

# 2. a key collision between different (board, hash) pairs must not count as "seen"
kmul = 1 << 40
rb = torch.tensor([0], dtype=torch.int64)
rh = torch.tensor([kmul + 7], dtype=torch.int64)  # board 0, hash kmul+7 -> combined key kmul+7
qb = torch.tensor([1, 0], dtype=torch.int64)
qh = torch.tensor([7, kmul + 7], dtype=torch.int64)  # board 1, hash 7 -> same combined key
seen = bg.Searcher._seen_before(qb, qh, [(rb, rh)], kmul).tolist()
check("colliding combined key is not treated as seen", seen == [False, True], seen)

# 3. solved board
s2 = bg.Searcher(4, "cpu", heuristic="md2", K=2)
r = s2.solve_batch([list(range(1, 16)) + [0]], 10, [5])[0]
check("solved board returns the empty solution", r == "", repr(r))
with tempfile.TemporaryDirectory() as t:
    bf, out = os.path.join(t, "b.txt"), os.path.join(t, "o.csv")
    with open(bf, "w") as f:
        f.write("1 2 3 4/5 6 7 8/9 10 11 12/13 14 15 0\n")
    p = subprocess.run([sys.executable, os.path.join(HERE, "beam_gpu.py"), bf, out,
                        "--heuristic", "md2", "--W", "4", "--K", "2", "--device", "cpu"], capture_output=True, text=True)
    rows = open(out).read().splitlines()[1:] if os.path.exists(out) else []
    check("CLI reports a solved board as solved (ok=1, 0 moves)",
          p.returncode == 0 and len(rows) == 1 and rows[0].split(",")[1] == "0" and rows[0].split(",")[5] == "1",
          p.stderr[-400:] + str(rows))

# 4. validation starts before subsampling
with tempfile.TemporaryDirectory() as t:
    p = os.path.join(t, "v.bin")
    A, B, G = [1, 2, 0, 3], [1, 0, 3, 2], [1, 2, 3, 0]
    with open(p, "wb") as f:
        f.write(struct.pack("<4sIII", b"SPD1", 2, 12, 0))
        for i, x in ((0, A), (1, A), (20, B)):  # board 20 -> validation split
            for y, bd in ((1, x), (0, G)):
                f.write(struct.pack("<IHBB4B", i, y, 0, 0, *bd))
    src = tr.Source(p, "upper", "cpu", val_cap=1, under=0)
    check("validation starts are the true starts", src.val_start_label.tolist() == [1, 1], src.val_start_label)  # boards 0 and 20

# 5-8. importer on a synthetic sheet
try:
    import openpyxl
except ImportError:
    openpyxl = None
if openpyxl is None:
    print("skip importer tests (openpyxl not installed)")
else:
    L3 = "1 2 3/4 5 6/7 0 8"  # solved by "L"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["board", "solution"])
    ws.append([L3, "L"])        # row 0 -> test
    ws.append(["1 2 x/4 5 6/7 8 0", "L"])  # row 1: malformed -> counted, not a crash
    ws.append(["1 2 3/4 5 6/0 7 8", "LL"])  # row 2 -> train
    ws.append(["1 2 3/4 5 6/0 7 8", "LL"])  # row 3: repeat of row 2 -> dropped
    ws.append(["1 2 3/4 0 6/7 5 8", "UL"])  # row 4 -> test
    with tempfile.TemporaryDirectory() as t:
        x = os.path.join(t, "s.xlsx")
        wb.save(x)
        d = os.path.join(t, "train")
        os.makedirs(d)
        import shutil
        shutil.copy(os.path.join(HERE, "fetch_dca.py"), d)
        p = subprocess.run([sys.executable, os.path.join(d, "fetch_dca.py"), "--xlsx", x],
                           capture_output=True, text=True, cwd=t)
        ext = os.path.join(d, "ext")

        def rd(name):
            f = os.path.join(ext, name)
            return open(f).read().split("\n") if os.path.exists(f) else None
        te, trn = rd("dca_3x3_test.txt"), rd("dca_3x3_train.txt")
        te = [r for r in (te or []) if r]
        trn = [r for r in (trn or []) if r]
        check("importer survives a malformed row", p.returncode == 0, p.stderr[-400:])
        check("split by sheet row (rows 0, 4 -> test)", te == [L3, "1 2 3/4 0 6/7 5 8"], te)
        check("repeated board kept once, in one split", trn == ["1 2 3/4 5 6/0 7 8"], trn)
        check("bad and repeated rows reported", "dropped 1 invalid rows, 1 repeated boards" in p.stdout, p.stdout)

print("all passed" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
