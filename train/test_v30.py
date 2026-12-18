"""CPU checks for v30 (the same solutions in less time): beam_gpu.py's plumbing changes, its timer, prof_fast.py and
v30_speed.py. Run with python train/test_v30.py. About a minute.

1. Searcher._rank (two stable sorts on positions that come in (board, hash) order) against the old three-sort rank;
   model.QNet._window_rows (the head's windows read as whole cells) against QNet._window.
2. The duplicate check against recent layers: only every second stored layer is looked at now (a move changes the
   colour of the blank's cell). The beam against a plain-Python beam that looks at EVERY recent layer and sorts by
   (score, hash) directly: the same kept positions in the same order in every layer, also with a short memory
   (seen_layers 3, 4) and with the prefilter (exact head, a = 3); _seen_before with no layer to look at.
3. Searcher.timer: every part is reported once per layer in a fixed order, and a timed search returns the same solutions.
4. prof_fast.py on a small QNet (prefiltered) and a small plain net: runs, the parts add up to the timed run.
5. v30_speed.py with the searches faked: the plan (full and quick), the reference and its manifest, identical -> pass,
   one changed letter / move count / unsolved flag -> exit 1 naming the file and board, seconds against the reference and
   against an earlier tag, a solution that does not replay, no reference, a bad tag.
"""
import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beam_gpu as bg  # noqa: E402
import model  # noqa: E402
import prof_fast  # noqa: E402
import v30_speed as sp  # noqa: E402

torch.set_num_threads(2)
rng = np.random.default_rng(5)


class Toy(torch.nn.Module):
    """test_qhead.py's toy scorer: score = Manhattan distance + a board-dependent multiple of 1/8 (exact in float32),
    with a move head that returns the true differences."""

    def __init__(self, n):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.w = torch.randint(1, 1000, (n * n,), generator=g)

    def forward(self, cells, n):
        md = model.features(cells, n)[1]
        frac = ((cells.long() * self.w).sum(1) % 16).float() / 8
        return md + frac, None, md

    def forward_q(self, cells, n):
        s, _, md = self(cells, n)
        out = torch.zeros(len(cells), 4)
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
            out[ok, k] = (sc - mdc) - (s[ok] - md[ok])
        return s, out


def walk(n, steps):
    b, z = list(range(1, n * n)) + [0], n * n - 1
    for _ in range(steps):
        k = int(rng.integers(4))
        rr, cc = z // n + bg.DR[k], z % n + bg.DC[k]
        if 0 <= rr < n and 0 <= cc < n:
            b[z], b[rr * n + cc], z = b[rr * n + cc], 0, rr * n + cc
    return b


# 1. _rank
def old_rank(key, hh, cb, B):
    o0 = torch.argsort(hh, stable=True)
    o1 = o0[torch.argsort(key[o0], stable=True)]
    o = o1[torch.argsort(cb[o1], stable=True)]
    bs = cb[o]
    counts = torch.bincount(bs, minlength=B)
    rank = torch.empty_like(o)
    rank[o] = torch.arange(len(o)) - (torch.cumsum(counts, 0) - counts)[bs]
    return rank, counts


g = torch.Generator().manual_seed(1)
for trial in range(40):
    B, m = int(torch.randint(1, 6, (1,), generator=g)), int(torch.randint(1, 400, (1,), generator=g))
    cb = torch.randint(0, B, (m,), generator=g)
    hh = torch.randint(-2**62, 2**62, (m,), generator=g, dtype=torch.int64)
    key = torch.randint(0, 6, (m,), generator=g).float() / 4          # many ties
    o = torch.argsort(hh, stable=True)
    o = o[torch.argsort(cb[o], stable=True)]                          # (board, hash) order, as the dedup leaves it
    cb, hh, key = cb[o], hh[o], key[o]
    a, b = bg.Searcher._rank(key, hh, cb, B), old_rank(key, hh, cb, B)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
for n, C, r, dt in ((8, 32, 1, torch.float32), (10, 8, 1, torch.float16), (5, 12, 2, torch.float32), (3, 2, 2, torch.float32)):
    m = torch.randn(97, C, n, n, generator=g).to(dt)
    z = torch.randint(0, n * n, (97,), generator=g)
    a, b = model.QNet._window(m, z, n, r), model.QNet._window_rows(m, z, n, r)
    assert a.shape == b.shape == (97, C * (2 * r + 1) ** 2) and a.dtype == b.dtype and torch.equal(a, b)
print("1. _rank: two stable sorts on (board, hash)-ordered positions = the old three-sort rank (40 random cases, many ties); "
      "QNet._window_rows = QNet._window, bit for bit: ok")


# 2. the beam against a plain-Python beam that checks every recent layer
def children(b, n, prev):
    z = b.index(0)
    out = []
    for k in range(4):
        rr, cc = z // n + bg.DR[k], z % n + bg.DC[k]
        to = rr * n + cc
        if 0 <= rr < n and 0 <= cc < n and to != prev:
            c = list(b)
            c[z], c[to] = c[to], 0
            out.append((c, k))
    return out


def reference(S, toy, board, W, layers):
    n = S.n
    hsh = lambda b: int(S.hash(torch.tensor([b], dtype=torch.uint8))[0])
    score = lambda bs: toy(torch.tensor(bs, dtype=torch.uint8), n)[0].tolist()
    cur, recent, out = [(board, -1)], [{hsh(board)}], []
    for _ in range(layers):
        gen = [(c, b.index(0)) for k in range(4) for b, pv in cur for c, kk in children(b, n, pv) if kk == k]
        first = {}
        for c, pz in gen:
            first.setdefault(hsh(c), (c, pz))
        cand = [(h, c, pz) for h, (c, pz) in first.items() if not any(h in r for r in recent)]   # EVERY recent layer
        if not cand:
            break
        keyed = sorted(zip(score([c for _, c, _ in cand]), [h for h, _, _ in cand], [c for _, c, _ in cand], [p for _, _, p in cand]),
                       key=lambda t: (t[0], t[1]))
        cur = [(c, pz) for _, _, c, pz in keyed[:W]]
        out.append([c for c, _ in cur])
        recent = (recent + [{hsh(c) for c, _ in cur}])[-S.seen_layers:]
        if any(c == list(range(1, n * n)) + [0] for c, _ in cur):
            break
    return out


checked = 0
for n, W, steps, mem in ((3, 3, 60, 32), (3, 4, 80, 3), (4, 6, 80, 32), (4, 9, 120, 4), (4, 5, 100, 32)):
    toy = Toy(n)
    S = bg.Searcher(n, "cpu", toy, "net", 0, chunk=64, seen_layers=mem)     # K = 0: the search ends at the goal itself
    for _ in range(4):
        b = walk(n, steps)
        S.record_top, S.prefilter = W, 0.0
        cap = [3 * bg.manhattan(b, n) + 50]
        sol = S.solve_batch([b], W, cap)[0]
        got = [t[1].tolist() for t in S.tops]
        want = reference(S, toy, b, W, len(got))
        assert len(want) == len(got) >= 1 and all(x == y for x, y in zip(got, want)), (n, W, mem)
        assert sol is None or bg.replay(b, n, sol)
        S.prefilter, S.proxy = 3.0, "head"                                  # every child scored: the plain beam again
        assert S.solve_batch([b], W, cap)[0] == sol and [t[1].tolist() for t in S.tops] == got
        checked += len(got)
assert checked > 150
assert bg.Searcher._seen_before(torch.tensor([0, 1]), torch.tensor([5, 6]), [], torch.tensor(1 << 40)).tolist() == [False, False]
print(f"2. the beam against a plain-Python beam that checks every recent layer ({checked} layers; seen_layers 32, 4, 3; "
      "prefilter a = 3): the same positions in the same order: ok")

# 3. the timer
n = 4
boards = [walk(n, 70) for _ in range(3)]
caps = [3 * bg.manhattan(b, n) + 50 for b in boards]
S = bg.Searcher(n, "cpu", Toy(n), "net", 4, chunk=128)
for kw, want in ((dict(prefilter=0.0), ["loop", "expand", "dedup", "lowest proxy", "seen", "reorder", "endings", "network", "select", "store"]),
                 (dict(prefilter=1.5, proxy="head"), ["loop", "expand", "proxy", "dedup", "lowest proxy", "seen", "reorder", "endings",
                                                      "prefilter", "network", "select", "store"])):
    S.prefilter, S.proxy, S.timer = kw["prefilter"], kw.get("proxy", "parent"), None
    usual = S.solve_batch(boards, 12, caps)
    seen = []
    S.timer = seen.append
    assert S.solve_batch(boards, 12, caps) == usual
    S.timer = None
    full = [seen[i:i + len(want)] for i in range(0, len(seen) - len(want) + 1, len(want))]
    assert len(full) >= 5 and all(x == want for x in full) and seen[len(full) * len(want):] in ([], ["loop"]), seen[:30]
print("3. Searcher.timer: the parts of a layer in a fixed order, the same solutions with a timer: ok")

# 4. prof_fast.py
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    torch.manual_seed(0)
    q = model.QNet(ch=8, blocks=2, q=16, qr=1, qtaps=(1, 2), qraw=2)
    torch.nn.init.normal_(q.q3.weight, std=0.3)
    torch.save({"cfg": q.cfg, "state": q.state_dict()}, tmp / "q.pt")
    e = model.ExcessNet(ch=8, blocks=2)
    torch.save({"cfg": e.cfg, "state": e.state_dict()}, tmp / "e.pt")
    bs = [walk(4, 60) for _ in range(4)]
    (tmp / "b.txt").write_text("\n".join("/".join(" ".join(map(str, x[i * 4:(i + 1) * 4])) for i in range(4)) for x in bs) + "\n")
    for ck, extra, parts in (("q.pt", ["--prefilter", "1.2", "--proxy", "head"], ("proxy", "prefilter", "head windows", "head MLP", "trunk")),
                             ("e.pt", [], ("trunk", "select", "seen"))):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            spent, inner, counts, total = prof_fast.main([str(tmp / "b.txt"), "--model", str(tmp / ck), "--W", "20", "--count", "4",
                                                          "--K", "4", "--chunk", "128", "--device", "cpu", *extra])
        text = buf.getvalue()
        assert all(f"  {p}" in text for p in parts), text
        assert ("head MLP" in text) == bool(extra) and ("  proxy " in text) == bool(extra)
        assert abs(sum(spent.values()) - total) < 1e-6 and sum(inner.values()) <= spent["network"] + 1e-6
        assert counts["layers"] > 5 and counts["children"] > counts["scored"] * (1 if extra else 0.99) > 0
        assert model.features.__name__ == "features" and "move_head" not in q.__dict__
        assert model.QNet._window.__name__ == "_window" and model.QNet._window_rows.__name__ == "_window_rows"
print("4. prof_fast.py: a prefiltered QNet and a plain net, the parts add up, nothing left patched: ok")

# 5. v30_speed.py with fake searches
calls, change, slow, noreplay = [], {}, {}, set()


def fake_run(cmd, check=True, stdout=None, stderr=None, capture_output=False, text=False):
    cmd = [str(c) for c in cmd]
    if cmd[0] == "git":
        return subprocess.CompletedProcess(cmd, 0, stdout="abc1234def\n")
    if cmd[1] == "train/prof_fast.py":           # 3 s per board per 1000 of width, x slow[case_n]; half with --tuned
        n = int(Path(cmd[2]).stem.split("_")[1])
        W, count, net = int(cmd[cmd.index("--W") + 1]), int(cmd[cmd.index("--count") + 1]), Path(cmd[cmd.index("--model") + 1]).stem
        case = [k for k, v in sp.CASES.items() if v[0] == net and all(x in cmd for x in v[1]) and ("--tuned" in cmd) == ("--tuned" in v[1])
                and ("--prefilter" in cmd) == ("--prefilter" in v[1])][0]
        assert "--amp" in cmd and cmd[cmd.index("--chunk") + 1] == ("4096" if "--tuned" in cmd else "16384")
        secs = 3.0 * count * W / 1000 * (0.5 if "--tuned" in cmd else 1.0) * slow.get(f"{case}_{n}", 1.0)
        calls.append(("clock", case, n, count, "--no-parts" in cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{n}x{n}, {count} boards\n  usual run {secs:.2f} s ({secs / count:.3f} s/board)\n  expand 1.00 s\n")
    if cmd[1] == "boards":
        n, count, seed, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
        calls.append(("boards", n, count, seed))
        r = np.random.default_rng(seed)
        rws = [r.permutation(n * n) for _ in range(count)]
        out.write_text("\n".join("/".join(" ".join(map(str, x[i * n:(i + 1) * n])) for i in range(n)) for x in rws) + "\n")
        return None
    assert cmd[1] == "train/beam_gpu.py" and cmd[cmd.index("--retry") + 1] == "0" and "--amp" in cmd
    out, count = Path(cmd[3]), int(cmd[cmd.index("--count") + 1])
    assert cmd[cmd.index("--batch") + 1] == str(count)
    stem = out.stem
    calls.append(("beam", stem, Path(cmd[cmd.index("--model") + 1]).stem, int(cmd[cmd.index("--W") + 1]), count,
                  "--tuned" in cmd, cmd[cmd.index("--prefilter") + 1] if "--prefilter" in cmd else ""))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
        for i in range(count):
            sol = change.get((stem, i), "UDLR"[i % 4] * (10 + i))
            w.writerow([i, len(sol) if sol else 0, 5, 5, 2.0 * slow.get(stem, 1.0), 1 if sol else 0, sol])
    return None


real_run = subprocess.run
sp.subprocess.run = fake_run
sp.g.replay = lambda b, n, sol: (b[0], sol) not in noreplay and not sol.startswith("X")


def run(tmp, *a):
    calls.clear()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            sp.main([*a, "--root", str(tmp), "--device", "cpu"])
        return "ok", buf.getvalue()
    except SystemExit as e:
        return str(e.code), buf.getvalue()


try:
    full, quick = sp.plan(False), sp.plan(True)
    assert len(full) == 30 and len(quick) == 9 and {s for s, *_ in quick} == {f"q_{c}_{n}" for c in ("fast", "narrow", "plain_t") for n in (5, 8, 10)}
    assert all(c == 12 for *_, c in full) and all(c == 6 for *_, c in quick) and ("plain_9", "plain", 9, 12) in full
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        code, text = run(tmp, "base")
        assert code == "ok" and "reference written: 39 searches, commit abc1234" in text and "reference times written" in text, (code, text[-300:])
        assert [c[1:] for c in calls if c[0] == "clock"] == [(c, n, 12, True) for c in ("fast", "plain_t", "plain") for n in range(5, 11)]
        tj = json.loads((tmp / "base" / "time.json").read_text())
        assert tj["count"] == 12 and tj["seconds"]["fast_8"] == 31.5 and tj["seconds"]["plain_10"] == 36.0 and len(tj["seconds"]) == 18
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 20, 77 * 10**11 + n * 10**9) for n in range(5, 11)]
        beams = {c[1]: c for c in calls if c[0] == "beam"}
        assert beams["fast_8"][2:] == ("v28h", 1750, 12, True, "1.2") and beams["fast_a1_10"][2:] == ("v28h", 2050, 12, True, "1")
        assert beams["narrow_5"][2:] == ("v28h", 200, 12, True, "1.2") and beams["plain_t_9"][2:] == ("v28_joint", 1000, 12, True, "")
        assert beams["plain_10"][2:] == ("v28_joint", 1000, 12, False, "") and beams["q_fast_5"][2:] == ("v28h", 1750, 6, True, "1.2")
        man = json.loads((tmp / "base" / "manifest.json").read_text())
        assert man["commit"] == "abc1234def" and set(man["sources"]) == {"beam_gpu.py", "model.py"} and man["seconds"]["fast_8"] == 24.0
        code, text = run(tmp, "check", "--tag", "base")
        assert code.startswith("--tag")
        slow.update({"fast_8": 0.5, "fast_10": 0.5})
        code, text = run(tmp, "check", "--tag", "t1")
        assert code == "ok" and "identical to the reference: 30 searches, 360 boards" in text, (code, text[-400:])
        assert "fast_8             24.0 ->     12.0 s  0.500x" in text and "fast summed: 144.0 -> 120.0 s  0.833x" in text
        assert not any(c[0] == "boards" for c in calls) and json.loads((tmp / "t1" / "report.json").read_text())["identical"]
        slow.update({"fast_8": 0.25, "fast_10": 0.5})
        code, text = run(tmp, "check", "--tag", "t2", "--against", "t1")
        assert code == "ok" and "seconds, t1 -> t2:" in text and "fast_8             12.0 ->      6.0 s  0.500x" in text
        assert "fast summed: 120.0 -> 114.0 s  0.950x" in text
        assert run(tmp, "check", "--tag", "t3", "--against", "nope")[0].startswith("No report")
        code, text = run(tmp, "check", "--tag", "q1", "--quick")
        assert code == "ok" and "identical to the reference: 9 searches, 54 boards" in text and len([c for c in calls if c[0] == "beam"]) == 9
        for stem, i, sol, why in (("fast_7", 3, "RRRRRRRRRRRRL", "one letter"), ("narrow_5", 0, "UUUUUUUUUUUU", "longer"), ("plain_t_10", 11, "", "unsolved")):
            change.clear()
            change[stem, i] = sol
            code, text = run(tmp, "check", "--tag", "bad")
            assert code.startswith("NOT identical") and f"{stem}: boards [{i}] differ from the reference" in text, why
            assert not json.loads((tmp / "bad" / "report.json").read_text())["identical"]
        change.clear()
        change["q_fast_8", 2] = "DD"
        assert run(tmp, "check", "--tag", "bad", "--quick")[0].startswith("NOT identical")
        change.clear()
        change["fast_6", 1] = "XUDL"
        assert run(tmp, "check", "--tag", "bad")[0] == "fast_6: the solution of board 1 does not replay"
        change.clear()
        assert run(tmp, "check", "--tag", "t4")[0] == "ok"
        # the clock: prof_fast.py's usual run, against the reference's or an earlier tag's
        slow.clear()
        slow.update({"fast_8": 0.8})
        squeeze = lambda t: " ".join(t.split())
        code, text = run(tmp, "time", "--tag", "k1")
        assert code == "ok" and [c[1:] for c in calls if c[0] == "clock"] == [("fast", n, 12, False) for n in range(5, 11)]
        assert "usual-run seconds, reference -> k1:" in text and "fast_8 31.50 -> 25.20 s 0.800x" in squeeze(text)
        assert "fast summed: 189.00 -> 182.70 s 0.967x" in squeeze(text) and "  expand 1.00 s" in text
        assert (tmp / "k1" / "prof_fast_8.txt").read_text().startswith("8x8, 12 boards")
        slow.update({"fast_8": 0.4, "fast_5": 0.5})
        code, text = run(tmp, "time", "--tag", "k2", "--against", "k1", "--sizes", "5,8", "--cases", "fast,plain_t")
        assert "usual-run seconds, k1 -> k2:" in text and "fast_8 25.20 -> 12.60 s 0.500x" in squeeze(text) and "plain_t_5" not in text.split("usual-run")[1]
        assert "fast summed: 56.70 -> 28.35 s 0.500x" in squeeze(text)
        code, text = run(tmp, "time", "--tag", "k3", "--sizes", "8", "--count", "6")
        assert "(the earlier run had 12 boards: scaled, rough)" in text and "fast_8 15.75 -> 6.30 s 0.400x" in squeeze(text)
        assert run(tmp, "time", "--tag", "k4", "--cases", "slow")[0].startswith("--cases") and run(tmp, "time", "--tag", "base")[0].startswith("--tag")
    with tempfile.TemporaryDirectory() as tmp:
        assert run(Path(tmp), "check", "--tag", "a")[0].startswith("No reference")
    print("5. v30_speed.py: the plan, the reference, identical -> pass, any changed row -> exit 1 with file and board, "
          "seconds against the reference or an earlier tag, replay, stops: ok")
finally:
    sp.subprocess.run = real_run


# 6. the blank's cells handed to QNet.forward_q (item 40, k1)
with torch.no_grad():
    g = torch.Generator().manual_seed(11)
    for cfg in ({}, {"qr": 2, "qtaps": (1, 3), "qraw": -1}):
        net = model.QNet(ch=8, blocks=4, q=16, **{"qtaps": (2, 4), **cfg}).eval()
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)   # every weight nonzero, so the head's inputs all matter
        for n in (3, 5, 8):
            cells = torch.stack([torch.randperm(n * n, generator=g) for _ in range(37)]).to(torch.uint8)
            z = (cells == 0).nonzero()[:, 1]
            for a, b in zip(net.forward_q(cells, n), net.forward_q(cells, n, z)):
                assert torch.equal(a, b)
        # the search: the same network outputs on every call, and the same solutions, with z passed (takes_blank) and
        # without (the instance flag set to False: the old path); chunk 7 pads the last chunk of nearly every call
        n = 5
        bl = [walk(n, 60) for _ in range(4)]
        caps = [int(3 * bg.manhattan(b, n) + 50) for b in bl]
        logs, sols = [], []
        for takes in (True, False):
            net.takes_blank = takes
            log, real = [], net.forward_q
            net.forward_q = lambda c, nn, z=None, real=real, log=log: log.append(real(c, nn, z)) or log[-1]
            S = bg.Searcher(n, "cpu", [net], "net", 4, chunk=7)
            S.prefilter, S.proxy = 1.2, "head"
            sols.append(S.solve_batch(bl, 20, caps))
            del net.forward_q
            logs.append(log)
        del net.takes_blank
        assert len(logs[0]) == len(logs[1]) > 50 and sols[0] == sols[1]
        assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(*logs))
print("6. QNet.forward_q with the blank's cells given equals forward_q finding them; the prefiltered search gives the "
      "same network outputs call for call and the same solutions either way: ok")
print("all passed")
