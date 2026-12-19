"""CPU checks for v33 (v33_data.py, v33.py, v33_dev.py). Run with python train/test_v33.py.

No GPU run and no training: the generator, layers.py, the searches, train.run and the head training are replaced by
fakes. Part 2 does run real rollouts, on the CPU, with a small random QNet.
1. Data: seeds and commands of build, bad and shared board lists; the fixed choice of records and positions; the
   time-boxed rollout loop (batches, stop on time, unsolved, a wrong count); the outcome file and train.py reading it.
2. Real rollouts: every outcome is a replayed solution of its position.
3. The outcome term: zero for a perfect fit, constants per record do not matter, unsolved positions left out, the upper
   cut, only the first records of a draw, how many records a draw uses; it has a gradient.
4. Updates: both arms' argument lists, the callback (v33_out and out4 files only), the smoke arguments, the mean.
5. Referee: correlations, the numbers, the paired difference, every branch of the decision.
6. The run: the order of the steps, the stops (no candidate, weak head, a failing step), nothing repeated on a rerun,
   a changed file stops it.
7. The search gate: commands, seeds, widths, both rules, unsolved boards, the pilot needed before full.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beam_gpu as bg  # noqa: E402
import model  # noqa: E402
import train  # noqa: E402
import v33  # noqa: E402
import v33_data as data  # noqa: E402
import v33_dev as dv  # noqa: E402

SAVED = dict(exact=["e.bin"], upper=["u.bin@0.5"], exact_share=0.15, under_weight=0.2, steps=4000, bs=1024, lr=0.0002,
             ch=32, blocks=8, eval_every=2000, device="cpu", seed=280, out="x.pt", layers=[f"f{i}.npz@0.5" for i in range(40)],
             layers_share=0.5, layers_sub=32, layers_each=True, layers_gap=2.0, v28_parent="v28_mean")


def walk(n, steps, rng):
    b = list(range(1, n * n)) + [0]
    z, last = n * n - 1, -1
    for _ in range(steps):
        opts = [z + d for d, ok in ((-n, z >= n), (n, z < n * n - n), (-1, z % n), (1, z % n < n - 1)) if ok and z + d != last]
        to = opts[rng.integers(len(opts))]
        b[z], b[to], last, z = b[to], 0, z, to
    return b


def code_of(fn):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            fn()
        return "ok", buf.getvalue()
    except SystemExit as e:
        return str(e.code), buf.getvalue()


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        # ------------------------------------------------------------------------------------------------ 1. data
        calls, same = [], [False]

        def fake_run(cmd, check=True):
            cmd = [str(c) for c in cmd]
            if cmd[1] == "boards":
                n, count, sd, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
                calls.append(("boards", n, count, sd))
                rng = np.random.default_rng(7 if same[0] else sd)
                rows = [rng.permutation(n * n) for _ in range(count)]
                out.write_text("\n".join("/".join(" ".join(map(str, r[i * n:(i + 1) * n])) for i in range(n)) for r in rows) + "\n")
            else:
                calls.append(("layers", cmd))
                Path(cmd[6]).write_text("layer file")
        data.build("train", 5, "gen", "cpu", run=fake_run)
        assert calls[0] == ("boards", 5, 300, 86 * 10**11 + 5 * 10**9), calls[0]
        c = calls[1][1]
        assert c[2:7] == ["-u", "train/layers.py", "build", str(data.boards_file("train", 5)), str(data.layer_file("train", 5))]
        assert c[c.index("--model") + 1] == str(Path("train/models/v28_joint.pt")) and c[-2:] == ["--device", "cpu"]
        want = "--amp --blend 0 --W 4000 --teacher life --life 64 --life-scale 8 --every 8 --m 128 --narrow 1000 --long 32"
        assert " ".join(c[c.index("--amp"):c.index("--device")]) == want
        calls.clear()
        data.build("ref", 10, "gen", "cpu", run=fake_run)
        assert calls[0] == ("boards", 10, 30, 87 * 10**11 + 10 * 10**9) and str(data.layer_file("ref", 10)).endswith("refsrc_10x10.npz")
        same[0] = True
        data.build("train", 6, "gen", "cpu", run=fake_run)
        assert code_of(lambda: data.build("ref", 6, "gen", "cpu", run=fake_run))[0].startswith("ref shares a board with train at 6x6")
        same[0] = False

        def short_run(cmd, check=True):
            if str(cmd[1]) == "boards":
                Path(str(cmd[5])).write_text("1 2/3 0\n")
        assert code_of(lambda: data.build("train", 7, "gen", "cpu", run=short_run))[0].startswith("Bad board list")

        o1, c1 = data.choose(50, 128, "train", 8, 8, 30)
        o2, c2 = data.choose(50, 128, "train", 8, 8, 30)
        assert (o1 == o2).all() and (c1 == c2).all() and len(set(o1.tolist())) == 30 and c1.shape == (30, 8)
        assert all(len(set(r.tolist())) == 8 and list(r) == sorted(r) for r in c1) and c1.max() < 128
        assert not (data.choose(50, 128, "ref", 8, 8, 30)[0] == o1).all() and len(data.choose(50, 128, "train", 8, 8, 8000)[0]) == 50

        rng = np.random.default_rng(0)
        cells = rng.integers(0, 25, size=(20, 12, 25)).astype(np.uint8)
        now, seen = [0.0], []

        def solve(boards):
            seen.append(len(boards))
            now[0] += 60.0                       # a minute per batch
            return [None if b[0] == 3 else int(sum(b)) for b in boards]
        rec, cols, t = data.rollouts(cells, "train", 5, solve, sub=4, most=18, minutes=2.5, clock=lambda: now[0],
                                     per_batch=20, log=lambda *a, **k: None)
        # 5 records per batch; batches start at 0, 1 and 2 minutes, the third finishes after the limit and is kept
        assert seen == [20, 20, 20] and len(rec) == 15 and t.shape == (15, 4) and cols.shape == (15, 4)
        o, c_ = data.choose(20, 12, "train", 5, 4, 18)
        assert (rec == o[:15]).all() and (cols == c_[:15]).all()
        for i in range(15):
            for j in range(4):
                b = cells[rec[i], cols[i, j]]
                assert t[i, j] == (data.UNSOLVED if b[0] == 3 else b.sum())
        assert (t == data.UNSOLVED).any()
        now[0] = 0.0
        assert len(data.rollouts(cells, "train", 5, solve, 4, 7, 99, clock=lambda: now[0], per_batch=20, log=lambda *a, **k: None)[0]) == 7
        try:
            data.rollouts(cells, "train", 5, lambda b: [1], 4, 7, 99, clock=lambda: 0.0, per_batch=20, log=lambda *a, **k: None)
            raise AssertionError("a wrong count must stop")
        except ValueError:
            pass

        data.ROOT.mkdir(parents=True, exist_ok=True)
        z = dict(cells=cells, board=np.arange(20, dtype=np.int32) % 11, depth=np.arange(20, dtype=np.int32) * 8,
                 life=rng.integers(0, 64, (20, 12)), rank=rng.integers(0, 4000, (20, 12)), stratum=rng.integers(0, 3, (20, 12)),
                 n=np.int32(5))
        data.save("train", 5, z, rec, cols, t, 12.5)
        with np.load(data.outcome_file("train", 5)) as zf:           # read everything, then close the file
            f = {k: zf[k] for k in zf.files}
        assert list(f["record"]) == sorted(rec.tolist()) and f["cells"].shape == (15, 4, 25) and int(f["m"]) == 4
        assert str(f["kind"]) == "rollout" and int(f["W"]) == 128 and str(f["model"]) == "v28h"
        for i, r in enumerate(f["record"]):
            k = list(rec).index(r)
            assert (f["cells"][i] == cells[r, cols[k]]).all() and (f["t"][i] == t[k]).all() and f["board"][i] == z["board"][r]
            assert (f["life"][i] == z["life"][r, cols[k]]).all() and f["depth"][i] == z["depth"][r]
            assert (f["solved"][i] == (t[k] < data.UNSOLVED)).all()
        L = train.LayerSource(str(data.outcome_file("train", 5)), "cpu", 0.0, gap=4.0)
        held = int((f["board"] % 10 == 1).sum())
        assert L.m == 4 and len(L.cells) == 15 - held and len(L.vcells) == held and held > 0
        print("1. data: build commands and stops, the fixed choice, the time-boxed loop, the outcome file: ok")

        # -------------------------------------------------------------------------------------------- 2. real rollouts
        torch.manual_seed(0)
        q = model.QNet(ch=8, blocks=2, q=16, qr=1, qtaps=(1, 2), qraw=2)
        data.MODELS.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": q.cfg, "state": q.state_dict()}, data.MODELS / "v28h.pt")
        old_w = data.WIDTH
        data.WIDTH = 24
        solve5 = data.searcher(5, "cpu")
        rng = np.random.default_rng(1)
        boards = [walk(5, 14, rng) for _ in range(6)] + [list(range(1, 25)) + [0]]
        got = solve5(boards)
        assert got[-1] == 0 and all(x is not None and x % 2 == 0 and x <= 14 for x in got[:-1]), got
        cells5 = np.array([[walk(5, 10, rng) for _ in range(6)] for _ in range(4)], dtype=np.uint8)
        rec, cols, t = data.rollouts(cells5, "ref", 5, solve5, sub=3, most=4, minutes=5, per_batch=6, log=lambda *a, **k: None)
        assert len(rec) == 4 and (t <= 10).all() and (t % 2 == 0).all()
        data.WIDTH = old_w
        print(f"2. real rollouts on the CPU (5x5, small random QNet, prefilter 1.2 by its head): {t.size + 7} replayed: ok")

        # ------------------------------------------------------------------------------------------ 3. the outcome term
        torch.manual_seed(1)
        t = torch.tensor([[60., 64., 58., 62.], [100., 104., 96., 100.], [30., 30., 34., 38.]])
        h = t - t.mean(1, keepdim=True) + torch.tensor([[5.], [-3.], [11.]])
        assert float(v33.outcome_loss(h, t, 3)) < 1e-9
        base = float(v33.outcome_loss(h + torch.randn(3, 4), t, 3))
        torch.manual_seed(1)
        assert base > 0.01
        noise = torch.randn(3, 4)
        a = v33.outcome_loss(h + noise, t, 3)
        b = v33.outcome_loss(h + noise + torch.tensor([[7.], [0.], [-2.]]), t + torch.tensor([[-9.], [4.], [0.]]), 3)
        assert abs(float(a) - float(b)) < 1e-5                                     # constants per record do not matter
        # unsolved positions are left out: the loss equals that of the record without them
        tu, hu = t.clone(), h + noise
        tu[0, 1] = data.UNSOLVED
        one = v33.outcome_loss(hu[:1], tu[:1], 1)
        ref = v33.outcome_loss(hu[:1, [0, 2, 3]], t[:1, [0, 2, 3]], 1)
        assert abs(float(one) - float(ref)) < 1e-6
        # the upper cut: an outcome far above the record's median counts as median + 12
        tc1, tc2 = t.clone(), t.clone()
        tc1[1, 1], tc2[1, 1] = 100 + 12, 100 + 70
        assert abs(float(v33.outcome_loss(hu, tc1, 3)) - float(v33.outcome_loss(hu, tc2, 3))) < 1e-6
        tc3 = t.clone()
        tc3[1, 2] = 100 - 70                                                        # a short outcome is not cut
        assert abs(float(v33.outcome_loss(hu, tc3, 3)) - float(v33.outcome_loss(hu, t, 3))) > 0.1
        # only the first `use` records
        assert abs(float(v33.outcome_loss(hu, t, 1)) - float(v33.outcome_loss(hu[:1], t[:1], 1))) < 1e-7
        assert abs(float(v33.outcome_loss(hu, t, 99)) - float(v33.outcome_loss(hu, t, 3))) < 1e-7
        # the scale: residuals far beyond delta cost about |r| / 1 per position (Huber / delta), near zero r^2 / (2 delta)
        big = v33.outcome_loss(torch.tensor([[0., 0.]]), torch.tensor([[0., 200.]]), 1)   # cut to 0 + 12: residual +-6
        assert abs(float(big) - (6 - 2) ) < 1e-5, float(big)
        small = v33.outcome_loss(torch.tensor([[0., 0.]]), torch.tensor([[0., 2.]]), 1)   # residual +-1
        assert abs(float(small) - 0.5 / 4) < 1e-6
        hg = (h + noise).requires_grad_(True)
        v33.outcome_loss(hg, tu, 3).backward()
        assert torch.isfinite(hg.grad).all() and float(hg.grad.abs().sum()) > 0 and float(hg.grad[0, 1]) == 0
        assert abs(float(hg.grad.sum(1).abs().max())) < 1e-6                         # centred: no push on a record's mean
        none = torch.full((2, 4), data.UNSOLVED)
        hz = torch.zeros(2, 4, requires_grad=True)
        z0 = v33.outcome_loss(hz, none, 2)
        z0.backward()
        assert float(z0.detach()) == 0 and float(hz.grad.abs().sum()) == 0
        assert v33.used_records(3000, 2000, 128) == 9 and v33.used_records(100, 2000, 128) == 1
        assert v33.used_records(10**6, 2000, 128) == 128 and v33.used_records(667, 2000, 128) == 3
        print("3. the outcome term: perfect fit, constants, unsolved, the cut, first records only, scale, gradient: ok")

        # ------------------------------------------------------------------------------------------------- 4. updates
        a1, a2 = v33.recipe(SAVED, "v33_life"), v33.recipe(SAVED, "v33_out")
        assert a1.layers == a2.layers and len(a1.layers) == 52 and a1.layers[:40] == SAVED["layers"] and len(SAVED["layers"]) == 40
        assert a1.layers[40:46] == [f"{data.layer_file('train', n)}@0.5" for n in data.SIZES]
        assert a1.layers[46:] == [f"{data.outcome_file('train', n)}@0@4" for n in data.SIZES]
        assert (a1.seed, a1.steps, a1.eval_every, a1.lr) == (330, 4000, 2000, 0.0002) and not hasattr(a1, "v28_parent")
        assert a1.out == str(v33.checkpoint("v33_life")) and a2.out == str(v33.checkpoint("v33_out")) and a2.v33_arm == "v33_out"
        d1, d2 = dict(vars(a1)), dict(vars(a2))
        for k in ("out", "v33_arm"):
            d1.pop(k), d2.pop(k)
        assert d1 == d2 and SAVED["seed"] == 280 and "v28_parent" in SAVED
        for bad in (dict(steps=3000), dict(layers=SAVED["layers"][:39]), dict(layers_sub=16), dict(ch=64)):
            try:
                v33.recipe(SAVED | bad, "v33_life")
                raise AssertionError(f"{bad} must be refused")
            except ValueError:
                pass
        try:
            v33.recipe(SAVED, "v33_other")
            raise AssertionError("unknown arm")
        except ValueError:
            pass
        # train.py reads the new entries as (path, weight, gap)
        name = os.path.basename(a1.layers[46])
        assert name.split("@") == ["out4_5x5.npz", "0", "4"] and os.path.basename(a1.layers[40]).split("@") == ["wl4_5x5.npz", "0.5"]

        outs = []
        for n in (5, 6):
            p = tmp / f"o{n}.npz"
            R = 40 if n == 5 else 3000
            np.savez(p, cells=np.zeros((R, 8, n * n), np.uint8), t=np.zeros((R, 8), np.float32), board=np.arange(R) % 20, n=np.int32(n))
            outs.append(str(p))
        args = types.SimpleNamespace(steps=4000, layers_share=0.5, bs=1024, layers_sub=32)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ex_out, ex_life = v33.make_extra("v33_out", args, outs), v33.make_extra("v33_life", args, outs)
        assert "o5.npz: 36 training records x 8, 1 records of each draw" in buf.getvalue(), buf.getvalue()
        assert "o6.npz: 2,700 training records x 8, 9 records of each draw (about 6.7 uses per record)" in buf.getvalue()
        hh, tt = torch.randn(128, 8), torch.randn(128, 8) * 5 + 50
        lay = types.SimpleNamespace(path=outs[1], n=6)
        assert abs(float(ex_out(lay, hh, tt)) - v33.OUT_WEIGHT * float(v33.outcome_loss(hh, tt, 9))) < 1e-7
        assert ex_life(lay, hh, tt) == 0.0 and ex_out(types.SimpleNamespace(path=str(tmp / "other.npz"), n=6), hh, tt) == 0.0
        lay5 = types.SimpleNamespace(path=str(Path(outs[0]).parent / "." / "o5.npz"), n=5)      # another spelling of the path
        assert abs(float(ex_out(lay5, hh, tt)) - float(v33.outcome_loss(hh, tt, 1))) < 1e-7

        got = {}
        real_parent, real_run_train = v33.parent, train.run
        v33.parent = lambda: dict(args=SAVED, state={"w": torch.ones(2)})

        def fake_train(a, *, initial_state=None, report_korf=True, extra_layer_loss=None):
            got.update(args=a, state=initial_state, korf=report_korf, extra=extra_layer_loss)
        train.run = fake_train
        np.savez(tmp / "w.npz", x=1)
        with contextlib.redirect_stdout(io.StringIO()):
            v33.fit("v33_out", steps=40, out=tmp / "smoke.pt", layer_files=[str(tmp / "w.npz")] * 6, outcome_files=[outs[0]] * 5 + [outs[1]])
        ga = got["args"]
        assert (ga.steps, ga.eval_every, ga.out, ga.seed) == (40, 40, str(tmp / "smoke.pt"), 330) and got["korf"] is False
        assert ga.layers[40:46] == [f"{tmp / 'w.npz'}@0.5"] * 6 and ga.layers[51] == f"{outs[1]}@0@4" and len(ga.layers) == 52
        assert float(got["extra"](lay, hh, tt)) > 0 and got["state"]["w"].sum() == 2
        v33.parent, train.run = real_parent, real_run_train

        s1 = {"a": torch.tensor([1., 3.]), "b": torch.tensor([[2.]])}
        s2 = {"a": torch.tensor([3., 5.]), "b": torch.tensor([[4.]])}
        m = v33.average([s1, s2])
        assert m["a"].tolist() == [2., 4.] and m["b"].tolist() == [[3.]] and m["a"].dtype == torch.float32
        for bad in ([s1], [s1, {"a": s2["a"]}], [s1, {"a": torch.tensor([1., float("nan")]), "b": s2["b"]}],
                    [s1, {"a": s2["a"].double(), "b": s2["b"]}]):
            try:
                v33.average(bad)
                raise AssertionError("bad states must be refused")
            except ValueError:
                pass
        print("4. updates: the arms' arguments, the callback, the smoke arguments, the mean: ok")

        # ------------------------------------------------------------------------------------------------- 5. referee
        tt = np.array([[10., 12., 14., 16., 18., 20., 22., 24.]] * 4)
        hh = np.array([np.arange(8.), -np.arange(8.), np.zeros(8), np.arange(8.)])
        tt[3, :3] = data.UNSOLVED                                             # 5 solved: skipped
        r = v33.record_corr(hh, tt)
        assert abs(r[0] - 1) < 1e-12 and abs(r[1] + 1) < 1e-12 and np.isnan(r[2]) and np.isnan(r[3])
        tt2 = tt.copy()
        tt2[3, :3] = [10., 12., 14.]
        tt2[3, 0] = data.UNSOLVED                                             # 7 solved: used, without the unsolved one
        hh2 = hh.copy()
        hh2[3, 0] = 1e6
        assert abs(v33.record_corr(hh2, tt2)[3] - 1) < 1e-12
        x = np.array([[1., 2., 4., 3., 6., 5., 8., 7.]])
        assert abs(v33.record_corr(x, tt[:1])[0] - np.corrcoef(x[0], tt[0])[0, 1]) < 1e-12

        rng = np.random.default_rng(3)
        keys = [f"{n}x{n}" for n in data.SIZES]

        def table(shift, noise=0.02, count=300, nan=False):
            base = {k: rng.normal(0.2, 0.2, count) for k in keys}
            t_ = {v33.PARENT: base}
            for name, s in zip(v33.CANDIDATES, shift):
                t_[name] = {k: v + s + rng.normal(0, noise, count) for k, v in base.items()}
                if nan:
                    t_[name][keys[0]][:50] = np.nan
            return t_
        tb = table((0.002, 0.010, 0.006))
        best, stats = v33.decide(tb)
        assert best == "v33_out" and 0.008 < stats["v33_out"][0] < 0.012 and stats["v33_out"][1] > 0
        assert abs(stats["v33_life"][0] - (v33.number(tb["v33_life"]) - v33.number(tb[v33.PARENT]))) < 1e-12
        assert v33.decide(table((0.001, 0.003, 0.002)))[0] is None                       # below GO
        best, stats = v33.decide(table((0.006, 0.001, 0.002), noise=0.4, count=40))       # wide interval
        assert best is None or stats[best][1] > 0
        tb = table((0.02, 0.02, 0.02), noise=0.5, count=30)
        best, stats = v33.decide(tb)
        top = max(v33.CANDIDATES, key=lambda k: stats[k][0])
        assert (best == top and stats[top][0] >= v33.GO and stats[top][1] > 0) or best is None
        assert v33.decide(table((-0.01, -0.02, -0.01)))[0] is None
        d, lo, hi = v33.difference(tb[v33.PARENT], tb[v33.PARENT])
        assert d == 0 and lo == 0 and hi == 0
        tn = table((0.01, 0.01, 0.01), nan=True)
        d, lo, hi = v33.difference(tn["v33_out"], tn[v33.PARENT])
        assert 0.008 < d < 0.012 and lo < d < hi
        # the difference weighs the six files equally, whatever their record counts
        ta = {"a": np.full(1000, 0.1), "b": np.full(10, 0.5)}
        tb0 = {"a": np.zeros(1000), "b": np.zeros(10)}
        assert abs(v33.difference(ta, tb0)[0] - 0.3) < 1e-12 and abs(v33.number(ta) - 0.3) < 1e-12

        torch.manual_seed(0)
        net = model.ExcessNet(ch=8, blocks=2)
        torch.save({"cfg": net.cfg, "state": net.state_dict()}, data.MODELS / "tiny.pt")
        rc = np.array([[walk(5, 30, rng) for _ in range(8)] for _ in range(5)], dtype=np.uint8)
        np.savez(tmp / "ref5.npz", cells=rc, t=rng.integers(20, 40, (5, 8)).astype(np.float32), n=np.int32(5))
        tab = v33.referee(["tiny"], {"5x5": tmp / "ref5.npz"}, "cpu")
        with torch.inference_mode():
            direct = net.eval()(torch.from_numpy(rc.reshape(-1, 25)), 5)[0].view(5, 8).numpy()
        with np.load(tmp / "ref5.npz") as zf:
            assert np.allclose(tab["tiny"]["5x5"], v33.record_corr(direct, zf["t"]), atol=1e-6)
        print("5. referee: correlations, numbers, the paired difference, the decision: ok")

        # ------------------------------------------------------------------------------------------------- 6. the run
        log, fail_at, r2, shifts = [], [None], [0.8], [(0.002, 0.010, 0.006)]

        def fake_call(self, cmd, **env):
            cmd = [str(c) for c in cmd]
            key = " ".join(cmd[3:7])
            log.append((key, env))
            if fail_at[0] and fail_at[0] in key:
                print(f"v33: stopped at `{key}`")
                sys.exit(1)
            if "smoke" in cmd:
                Path(cmd[cmd.index("--out") + 1]).write_text("smoke")
            elif "build" in cmd:
                kind, n = cmd[5], int(cmd[6])
                data.boards_file(kind, n).write_text(f"boards {kind} {n}")
                data.layer_file(kind, n).write_text(f"layers {kind} {n}")
            elif "rollout" in cmd:
                data.outcome_file(cmd[5], int(cmd[6])).write_text(f"out {cmd[5]} {cmd[6]}")
            elif "fit" in cmd:
                v33.checkpoint(cmd[5]).write_text("net " + cmd[5])
                v33.checkpoint(cmd[5]).with_name(cmd[5] + "_log.json").write_text("[]")
            elif "v27_head.py" in " ".join(cmd):
                v33.checkpoint("v33_outh").write_text("head")
                v33.checkpoint("v33_outh").with_name("v33_outh_log.json").write_text("[]")
        v33.Run.call = fake_call
        v33.parent = lambda: dict(args=SAVED, state={})
        v33.check_update = lambda name, saved: (dict(state={"w": torch.ones(1)}),
                                                 [{}, {f"layers_{n}x{n}_out4_{n}x{n}": dict(layer_pairs=0.6, train_layer_pairs=0.62)
                                                       for n in data.SIZES}])
        v33.referee = lambda names, files, device: {**{k: {q: np.zeros(300) for q in files} for k in names}, **(
            table(shifts[0]) if set(files) == set(keys) else {k: {q: np.zeros(300) for q in files} for k in names})}
        real_fingerprint = v33.fingerprint
        v33.fingerprint = lambda p: v33.PINS[Path(p).stem] if Path(p).stem in v33.PINS else real_fingerprint(p)
        fake_v31 = types.ModuleType("v31")
        fake_v31.head_command = lambda name: ["py", "-B", "-u", "train/v27_head.py", "--init", name]
        fake_v31.check_head = lambda trunk, head: r2[0]
        sys.modules["v31"] = fake_v31
        for k in v33.PINS:
            v33.checkpoint(k).write_text("pinned")
        a = types.SimpleNamespace(generator="gen", device="cpu")
        (data.ROOT / "done.json").unlink(missing_ok=True)
        for f in data.ROOT.glob("*"):
            f.unlink()
        code, text = code_of(lambda: v33.run(a))
        assert code == "ok" and "v33: full pass. v33_outh is the new default network." in text, (code, text[-800:])
        keys_run = [k for k, _ in log]
        assert keys_run[0].startswith("train/v33.py smoke --out") and len(keys_run) == 1 + 12 + 12 + 2 + 1 + 2, keys_run
        assert keys_run[1:13] == [f"train/v33_data.py build {k} {n}" for k in ("train", "ref") for n in data.SIZES]
        assert keys_run[13:25] == [f"train/v33_data.py rollout {k} {n}" for k in ("ref", "train") for n in data.SIZES]
        assert all(env == {"SLIDING_TUNED": "1"} for k, env in log[13:25]) and all(env == {} for k, env in log[:13])
        assert keys_run[25:27] == ["train/v33.py fit v33_life", "train/v33.py fit v33_out"]
        assert keys_run[27] == "train/v27_head.py --init v33_out" and keys_run[28].startswith("train/v33_dev.py pilot --net v33_outh")
        assert keys_run[29].startswith("train/v33_dev.py full --net v33_outh")
        assert "referee: v33_out goes on" in text and "held-out / training records, 5x5 ... 10x10: 0.600 / 0.620" in text
        ref = json.loads((data.ROOT / "referee.json").read_text())
        assert ref["candidate"] == "v33_out" and set(ref["stats"]) == set(v33.CANDIDATES) and v33.checkpoint(v33.MIX).exists()
        mixed = torch.load(v33.checkpoint(v33.MIX), weights_only=False)
        assert mixed["cfg"] == dict(ch=32, blocks=8) and mixed["state"]["w"].tolist() == [1.0] and mixed["parents"] == list(v33.ARMS)
        # a rerun repeats only the search gate (which reuses its own finished searches)
        log.clear()
        code, text = code_of(lambda: v33.run(a))
        assert code == "ok" and [k.split(" --net")[0] for k, _ in log] == ["train/v33_dev.py pilot", "train/v33_dev.py full"], log
        # stops
        shifts[0] = (0.001, 0.002, 0.001)
        log.clear()
        code, text = code_of(lambda: v33.run(a))
        assert code.startswith("referee: no candidate is 0.004 above v28_joint") and log == [] and "Keep v28h" in code
        assert json.loads((data.ROOT / "referee.json").read_text())["candidate"] is None
        shifts[0], r2[0] = (0.002, 0.010, 0.006), 0.5
        code, text = code_of(lambda: v33.run(a))
        assert code.startswith("v33_outh: R2 below 0.6") and log == []
        r2[0], fail_at[0] = 0.8, "v33_dev.py pilot"
        code, text = code_of(lambda: v33.run(a))
        assert code == "1" and len(log) == 1 and "full pass" not in text
        fail_at[0] = None
        data.outcome_file("train", 7).write_text("changed")
        code, text = code_of(lambda: v33.run(a))
        assert "out4_7x7.npz changed or is missing since it was recorded. Stop." in code
        data.outcome_file("train", 7).write_text("out train 7")
        v33.checkpoint("v28h").write_text("other")
        v33.fingerprint = real_fingerprint
        code, text = code_of(lambda: v33.run(a))
        assert code.startswith("wrong ") and "checkpoint. Stop." in code
        print("6. the run: order of the steps, tuned rollouts, the stops, nothing repeated, a changed file: ok")

        # ---------------------------------------------------------------------------------------------- 7. search gate
        for kind in data.PREFIX:                                      # part 6's stand-in board lists
            for n in data.SIZES:
                data.boards_file(kind, n).unlink(missing_ok=True)
        calls, hashes, delta, unsolved, slow = [], dict(v28h="h1", newh="h2"), {}, {}, {}

        def gate_run(cmd, check=True, timeout=None):
            cmd = [str(c) for c in cmd]
            if cmd[1] == "boards":
                n, count, sd, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
                calls.append(("boards", n, count, sd))
                r_ = np.random.default_rng(sd)
                rows = [r_.permutation(n * n) for _ in range(count)]
                out.write_text("\n".join("/".join(" ".join(map(str, x[i * n:(i + 1) * n])) for i in range(n)) for x in rows) + "\n")
                return
            assert cmd[1] == "train/beam_gpu.py" and all(x in cmd for x in ("--amp", "--warmup", "--tuned"))
            assert all(cmd[cmd.index(k) + 1] == v for k, v in (("--blend", "0"), ("--K", "12"), ("--retry", "0"),
                                                                 ("--prefilter", "1.2"), ("--proxy", "head"), ("--chunk", "4096")))
            net, W = Path(cmd[cmd.index("--model") + 1]).stem, int(cmd[cmd.index("--W") + 1])
            calls.append(("beam", Path(cmd[3]).stem, net, W, int(cmd[cmd.index("--batch") + 1])))
            Path(cmd[3]).write_text("x")

        def gate_partial(path, boards, n, generator, board_file):
            net, rest = path.stem.rsplit("_w", 1)
            W = int(rest.split("_")[0])
            L = np.full(len(boards), 1000.0) + (0 if net == "v28h" else delta.get((W, n), delta.get(n, delta.get("all", 0))))
            L[list(unsolved.get(path.stem, ()))] = -1
            return L, np.full(len(boards), W / 1000 * (1 if net == "v28h" else slow.get(n, 1.0)))
        dv.subprocess.run = gate_run
        dv.v27.verified_partial = gate_partial
        dv.g.fingerprint = lambda name: hashes[name]
        dv.COUNTS = {"pilot": 8, "full": 10}
        (dv.g.MODELS / "newh.pt").write_text("x")
        root = tmp / "gate"

        def go(stage, net="newh"):
            calls.clear()
            return code_of(lambda: dv.main([stage, "--net", net, "--root", str(root), "--device", "cpu"]))
        assert go("full")[0].startswith("No pilot pass for these checkpoints")
        assert go("pilot", "v28h")[0].startswith("--net must be a checkpoint") and go("pilot", "nothere")[0].startswith("--net must be")
        delta["all"] = -2                                             # -0.2%
        code, text = go("pilot")
        assert code == "ok" and "pilot pass: newh" in text, (code, text[-500:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 8, 88 * 10**11 + n * 10**9) for n in dv.SIZES]
        beams = [c for c in calls if c[0] == "beam"]
        assert [(c[2], c[3]) for c in beams] == [(m, dv.WIDTHS[1000][n]) for n in dv.SIZES for m in ("v28h", "newh")]
        assert [dv.WIDTHS[1000][n] for n in dv.SIZES] == [1150, 1650, 2450, 2600, 3000, 2850]
        assert [dv.WIDTHS[2500][n] for n in dv.SIZES] == [3000, 4100, 5900, 6300, 7300, 7150]
        assert all(c[4] == dv.even_batch(8, c[3], 1.2) for c in beams)
        pj = json.loads((root / "pilot" / "pilot.json").read_text())
        assert pj["passed"] and pj["1000"]["change"] == -0.2 and pj["checkpoints"] == dict(v28h="h1", newh="h2")
        code, text = go("pilot")
        assert code == "ok" and text.count("reusing") == 12 and not [c for c in calls if c[0] == "beam"]
        delta["all"] = -1                                             # -0.1%: misses the pilot rule
        assert go("pilot")[0] == "No pilot pass. Keep v28h." and not json.loads((root / "pilot" / "pilot.json").read_text())["passed"]
        assert go("full")[0].startswith("No pilot pass for these checkpoints")
        delta.update({"all": -3, 7: 6})                               # one size +0.6%
        assert go("pilot")[0] == "No pilot pass. Keep v28h."
        delta.pop(7)
        slow[10] = 1.5                                                # summed time above 1.10x
        assert go("pilot")[0] == "No pilot pass. Keep v28h."
        slow.clear()
        assert go("pilot")[0] == "ok"
        code, text = go("full")
        assert code == "ok" and "full pass: newh" in text and "L=2500: meets the full rule" in text, (code, text[-600:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 10, 89 * 10**11 + n * 10**9) for n in dv.SIZES]
        assert len([c for c in calls if c[0] == "beam"]) == 24
        fj = json.loads((root / "full" / "full.json").read_text())
        assert fj["passed"] and fj["1000"]["change"] == -0.3 and fj["1000"]["high"] < 0 and fj["2500"]["passed"]
        delta[(dv.WIDTHS[2500][9], 9)] = 4                            # L=2500: mean -0.18 still passes; then worse
        assert go("full")[0] == "ok"
        for n in dv.SIZES:
            delta[(dv.WIDTHS[2500][n], n)] = -0.5                     # L=2500 mean -0.05%: misses
        code, text = go("full")
        assert code == "No full pass. Keep v28h." and "L=1000: meets the full rule" in text and "L=2500: misses" in text
        for n in dv.SIZES:
            delta.pop((dv.WIDTHS[2500][n], n))
        delta[(dv.WIDTHS[2500][9], 9)] = -3
        slow[8] = 1.4                                                 # time above 1.05x
        assert go("full")[0] == "No full pass. Keep v28h."
        slow.clear()
        unsolved[f"newh_w{dv.WIDTHS[1000][6]}_6"] = [1, 4]
        code, text = go("full")
        assert code == "ok" and "L=1000 6x6: 8/10 boards used (board 1: unsolved by newh; board 4: unsolved by newh)" in text
        unsolved[f"v28h_w{dv.WIDTHS[1000][6]}_6"] = [2]
        assert go("full")[0].startswith("More than 2 unsolved boards at 6x6, L=1000")
        unsolved.clear()
        hashes["newh"] = "h3"                                         # another checkpoint: the pilot does not count
        assert go("full")[0].startswith("No pilot pass for these checkpoints")
        # dev boards must not be training or referee boards
        hashes["newh"] = "h2"
        data.ROOT.mkdir(parents=True, exist_ok=True)
        data.boards_file("ref", 6).write_text((root / "full" / "dev_6.txt").read_text().splitlines()[3] + "\n")
        assert "shares a board with" in go("full")[0]
        data.boards_file("ref", 6).unlink()
        print("7. the search gate: commands, seeds, widths, both rules, unsolved boards, pilot before full, shared boards: ok")
    finally:
        os.chdir(cwd)
print("all passed")
