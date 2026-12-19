"""CPU tests for v24. No optimizer updates, original inputs or GPU required."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np
import torch

import beam_gpu as bg
import compare
import layers
import train
import v24
import v24_data as data
import v24_dev as dev

torch.set_num_threads(2)
gen = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/Release/gen_data.exe")


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, SystemExit):
        return
    raise AssertionError(f"{fn.__name__} accepted invalid input")


# Rank 4 is below the cut. Native top position 1 crosses it, 2 dies early, 3 barely misses 32.
life = np.array([64, 32, 7, 31, 0, 1, 32, 63, 64, 0, 7, 8])
order = np.array([4, 0, 5, 6, 2, 1, 8, 3, 7, 11, 9, 10])
x, top, short, lost = data.groups(life, order, 4)
assert np.flatnonzero(x).tolist() == [1]
assert np.flatnonzero(top).tolist() == [0, 4, 5, 6]
assert np.flatnonzero(short).tolist() == [2]
assert np.flatnonzero(lost).tolist() == [1, 7, 8]
cells = np.arange(12)[:, None]
got = dict(data.pick(41, 8, cells, cells + 100, life, order, 4, 8))
assert np.array_equal(got["self"]["cells"] + 100, got["flip"]["cells"])
for view, row in got.items():
    rank = row["rank"]
    idx = row["native_rank"]
    assert len(set(idx)) == 8 and np.sum(rank < 4) == 4
    assert np.array_equal(idx, order[rank] if view == "cross" else rank)
    assert np.array_equal(order[row["twin_rank"]], idx)
    assert np.array_equal(row["life"], life[idx])
    assert np.array_equal(row["cells"][:, 0], idx + (0 if view == "self" else 100))
    assert np.array_equal(np.flatnonzero(row["stratum"] == 0), np.arange(4))
    assert (life[idx[row["stratum"] == 1]] >= 32).all()
# The random low-rank fill need not be short. Never use the stratum as the label.
full = dict(data.pick(41, 8, cells, cells, np.full(12, 64), order, 4, 8))["cross"]
assert (full["life"][full["stratum"] == 2] == [64, 64]).all()
scores = torch.zeros(1, 3, requires_grad=True)
loss, _ = train.order_pairs_loss(scores, -torch.tensor([[0., 16., 17.]])/8, torch.ones(1, 3, dtype=torch.bool), gap=2)
loss.backward()
assert torch.equal(scores.grad, torch.tensor([[-.5, 0., .5]]))
print("1. disagreement masks and native/twin rank, label and sampling alignment: ok")

# Native order is arbitrary here. Ties must sort by twin hash within board.
s = bg.Searcher(3, "cpu", heuristic="md2", K=0)
p = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 7, 8], [1, 2, 3, 4, 0, 5, 7, 8, 6],
                  [1, 2, 3, 4, 5, 6, 7, 0, 8], [1, 2, 3, 4, 5, 0, 7, 8, 6]], dtype=torch.uint8)
ids = torch.tensor([0, 0, 1, 1])
assert bg.replay(p[0].tolist(), 3, "LL")
t = bg.transpose_cells(p, 3)
assert torch.equal(bg.transpose_cells(t, 3), p) and bg.replay(t[0].tolist(), 3, "UU")
# Board 0 ends exactly 32 layers later, board 1 one earlier. All indices are local to the kept layer.
s.tops = [(ids, p)] + [None] * 32
s.links = [(torch.arange(4), torch.arange(4), ids)] * 32 + [(torch.arange(2), torch.arange(2), ids[:2])]
with mock.patch.object(s, "score", return_value=torch.zeros(4)):
    (b, depth, c, twin, life, order), = list(data.frontiers(s, 2, 1, 2))
assert b == 0 and depth == 1 and np.array_equal(twin, t[:2])
assert np.array_equal(order, np.argsort(s.hash(t[:2]).numpy())) and np.all(life == 64)
with mock.patch.object(s, "score", return_value=torch.full((4,), float("nan"))):
    reject(data.rerank, s, p, ids)
print("2. transpose, hash ties and board-specific censoring boundary: ok")

assert data.coverage([10, 80, 320, 99], 80)
assert not data.coverage([10, 79, 100, 99], 80)
assert not data.coverage([10, 80, 321, 99], 80)
assert not data.coverage([10, 80, 320, 99], 79)
y = np.tile(np.array([10., 11., 11.5])[None, None, :, None], (80, 3, 1, 8))
assert data.advantages(y)
for j in (1, 2):
    f = y.copy()
    f[0, 0, j, 0] -= .1
    assert not data.advantages(f)
f = y.copy()
f[0, :, 0] += 160
f[1, :, 0] -= 160
assert not data.advantages(f)  # repeated positions do not multiply independent starts
f[0, 0, 0, 0] = np.nan
reject(data.advantages, f)
reject(data.advantages, y[:, :2])
# Exercise the screen's batching and reshape across several restart batches.
with tempfile.TemporaryDirectory(prefix="v24_") as tmp, mock.patch.object(data, "ROOT", Path(tmp)):
    fixture = np.broadcast_to(np.arange(3)[None, :, None, None], (80*3, 3, 8, 9))
    keys = [(i, j*8) for i in range(80) for j in (1, 2, 3)]

    def restart(search, boards, width, generator):
        assert width == 128 and len(boards) <= 781
        y = np.array([2 + 2*b[0] for b in boards])
        return y, ["U"*int(k) for k in y]  # stand-ins, never used outside this shape test

    with mock.patch.object(data, "verified", side_effect=restart), redirect_stdout(io.StringIO()):
        data.check(s, gen, fixture, keys, ["D"]*100, [10, 80, 320, 99])
    with np.load(Path(tmp) / "v24_screen.npz") as z:
        assert np.array_equal(z["keys"][:, :, 0], np.repeat(np.arange(80)[:, None], 3, axis=1))
        assert z["paths"].shape == (80, 3, 3, 8) and (z["paths"][:, :, 1] == b"UUUU").all()
print("3. coverage, both restart thresholds, cluster SE, missing paths and batching: ok")

# Use the real argument parser without running training.
specs = [f"{k}@{w}" for k, w in v24.OLD.items()]
argv = ["train.py", "--exact", "exact4.bin", "--upper", *sorted(v24.UPPER), "--ch", "32", "--steps", "4000",
        "--lr", "2e-4", "--teacher", "dca:outside", "--teacher-file", "8=outside.pt", "--teacher-sizes", "4,5,6,7",
        "--teacher-ens", "v9.pt,v9s1.pt,v9s2.pt,v3.pt,v3s1.pt,v3s2.pt", "--teacher-ens-sizes", "10",
        "--teacher-mode", "order", "--label-weight", "0", "--layers", *specs, "--layers-each", "--layers-sub", "32"]
with mock.patch.object(train, "run") as stub, mock.patch.object(sys, "argv", argv):
    train.main()
    saved = vars(stub.call_args.args[0])
arms = {m: v24.recipe(saved, m, "cpu") for m in v24.ARMS}
assert saved["layers"] == specs
for name, a in arms.items():
    assert a.seed == 240 and a.steps == 4000 and not a.keep_all
    assert [Path(q).name for q in a.layers[:-6]] == specs
    assert a.layers[-6:] == [f"{data.archive(v24.ARMS[name][0], n)}@{int(name != 'v24_plain')}" for n in range(5, 11)]
    assert {k for k in vars(a) if vars(a)[k] != vars(arms["v24"])[k]} <= {"out", "layers"}
for bad in [dict(layers=specs[:-1]), dict(layers=specs[:-1]+["wls_7x7.npz@0"]),
            dict(upper=[saved["upper"][0]+"@other@1", *saved["upper"][1:]]),
            dict(upper=["dca_5x5_test.bin", *saved["upper"][1:]]), dict(layers_sub=16), dict(lr=1e-4)]:
    reject(v24.recipe, saved | bad, "v24", "cpu")
with mock.patch.object(v24, "original", return_value={"args": saved, "state": "v23d"}), \
        mock.patch.object(train, "run") as stub:
    v24.fit("v24", "cpu")
    assert stub.call_args.kwargs == dict(initial_state="v23d", report_korf=False)
print("4. full recipe, identical draws, warm start, training allowlist and no Korf: ok")

if gen.is_file():
    # Small real collector. No learning. Check every cell, rank and lifetime against an independent beam trace.
    boards = [[8, 6, 7, 2, 5, 4, 3, 0, 1], [6, 4, 7, 8, 5, 0, 3, 2, 1]]
    with tempfile.TemporaryDirectory(prefix="v24_") as tmp, mock.patch.multiple(
            data, ROOT=Path(tmp), WIDTH=40, CUT=10, LONG=3, CAP=6, EVERY=3, M=8):
        search = bg.Searcher(3, "cpu", heuristic="md2", K=12)
        data.build(search, boards, gen, False)
        search.keep_links = True
        search.record_top = 40
        search.solve_batch(boards, 40, [3 * bg.manhattan(b, 3) + 50 for b in boards])
        lives = layers.lifetimes(search.links, 6)
        ref, draws, states = [], [], []
        for view in data.VIEWS:
            path = data.archive(view, 3)
            with np.load(path) as z:
                for i, (b, d) in enumerate(zip(z["board"], z["depth"])):
                    ids, layer = search.tops[d - 1]
                    r = z["native_rank"][i]
                    raw = layer[ids == b]
                    twin = bg.transpose_cells(raw, 3)
                    exp = raw if view == "self" else twin
                    assert np.array_equal(z["cells"][i], exp[r])
                    assert np.array_equal(z["life"][i], lives[d - 1][ids == b][r])
                    assert np.array_equal(z["t"][i], -z["life"][i].astype(float) / 8)
                    rank = np.lexsort((search.hash(twin).numpy(), search.score(twin).numpy()))
                    assert np.array_equal(rank[z["twin_rank"][i]], r)
                ref.append(np.stack([z["board"], z["depth"]]))
            layer = train.LayerSource(str(path), "cpu", float(view != "self"))
            with np.load(path) as z:
                assert np.array_equal(layer.cells, z["cells"][z["board"] == 0])
                assert np.array_equal(layer.vcells, z["cells"][z["board"] == 1]) and len(layer.vcells) > 0
            rng = torch.Generator().manual_seed(240)
            draws.append(layer.batch(32, rng, sub=4))
            states.append(rng.get_state())
        assert all(np.array_equal(q, ref[0]) for q in ref)
        assert all(torch.equal(r, states[0]) for r in states)
        assert torch.equal(bg.transpose_cells(draws[0][0].reshape(-1, 9), 3), draws[1][0].reshape(-1, 9))
        assert torch.equal(draws[0][1], draws[1][1])
        src = Path(tmp) / "v24_fixture.txt"
        src.write_text("1 2 3/4 5 6/7 0 8\n")
        csvfile = src.with_suffix(".csv")
        binary = src.with_suffix(".bin")
        csvfile.write_bytes(b"id,solution\n0,L\n")
        subprocess.run([gen, "path", src, csvfile, binary], check=True)
        assert v24.check_split(binary, src) == compare.read_boards(src)
        subprocess.run([sys.executable, "-B", "train/check_data.py", binary], check=True)
        src.write_text("1 2 3/4 5 6/0 7 8\n")
        reject(v24.check_split, binary, src)
        for sol in ("R", None):
            with mock.patch.object(search, "solve_batch", return_value=[sol]):
                reject(data.verified, search, [p[2].tolist()], 40, gen)
    print("5. CPU beam trace, archives, held starts, both replays, SPD1 and split check: ok")
else:
    print("5. gen_data not built. Pass path to include real replays.")

# v23 statistics are shared. A better control cannot promote a failed candidate.
def runs(d=-3):
    return {(w, n, name): (np.full(100, 1000 + (d if name == "v24" else -4 if name == "v24_self" else 0)), 1.)
            for n in dev.COUNTS for w in (1000, 2500) for name in (dev.REF, *v24.ARMS)}


with redirect_stdout(io.StringIO()):
    assert dev.assess(runs(), True)[1] and dev.assess(runs(), False)[1]
    with redirect_stdout(io.StringIO()) as log:
        assert dev.assess(runs(-6), False)[1]
        assert "re-mining: True" in log.getvalue()
    a = runs(-4)
    for n in dev.COUNTS:
        a[1000, n, "v24_self"] = (np.full(100, 998), 1.)
    with redirect_stdout(io.StringIO()) as log:
        assert dev.assess(a, False)[1]  # passes adoption and beats all controls but misses the larger target
        assert "re-mining: False" in log.getvalue()
    a = runs(-6)
    for n in dev.COUNTS:
        a[1000, n, "v24_flip"] = a[1000, n, "v24"]
    with redirect_stdout(io.StringIO()) as log:
        assert dev.assess(a, False)[1]  # a tie with ordinary transposition leaves re-mining unproven
        assert "re-mining: False" in log.getvalue()
    assert not dev.assess(runs(-1), True)[1] and not dev.assess(runs(-1), False)[1]
    a = runs()
    a[2500, 5, "v24"] = (np.full(100, 1006), 1.)
    assert not dev.assess(a, False)[1]
    assert dev.assess(a, True)[1]
    a = runs()
    a[1000, 10, "v24"] = (np.full(100, 997), 1.31)
    assert not dev.assess(a, False)[1] and dev.assess(a, True)[1]
    a = runs()
    for n in dev.COUNTS:
        a[1000, n, "v24"] = (np.tile([900, 1094], 50), 1.)
    assert not dev.assess(a, False)[1]
print("6. v23 pilot and full thresholds, control ineligible, time, CI and second width: ok")


# deadline - time.monotonic() can exceed the budget by a rounding error when the clock has not ticked since the start
# (Windows: 15.6 ms ticks; item 40). EPS allows that, nothing more.
EPS = 1e-3


def dry_run(case):
    # Real orchestration, file hashing and decision code. Replace the costly subprocesses.
    calls = []
    with tempfile.TemporaryDirectory(prefix="v24_") as tmp:
        folder = Path(tmp)
        root = folder / "v24"
        ref = folder / "v24_fixture_ref.pt"
        ref.write_bytes(b"parent")

        def fake(cmd, check, timeout):
            assert check and 0 < timeout <= dev.JOB_MINUTES * 60 + EPS
            if cmd[1] == "boards":
                n, count, seed = map(int, cmd[2:5])
                kind = cmd[5].stem.split("_")[1]
                prefix, plan = dev.STAGES[kind]
                assert seed == prefix * 10**11 + n * 10**9 and count == plan[n]
                rng = np.random.default_rng(seed)
                with cmd[5].open("w") as f:
                    for _ in range(count):
                        c = rng.permutation(n*n)
                        print("/".join(" ".join(map(str, row)) for row in c.reshape(n, n)), file=f)
            elif cmd[3] == "train/v24_data.py":
                if "--screen" in cmd:
                    assert timeout <= 90 * 60 + EPS and cmd[4] == "8"
                    if case == "timeout":
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    (root / "v24_screen.npz").write_bytes(b"fixture")
                else:
                    for view in data.VIEWS:
                        data.archive(view, int(cmd[4])).write_bytes(b"fixture")
            elif cmd[3] == "train/v24.py":
                (folder / f"{cmd[4]}.pt").write_bytes(b"fixture")
            else:
                assert cmd[3] == "train/beam_gpu.py"
                name = cmd[cmd.index("--model")+1].stem
                width = int(cmd[cmd.index("--W")+1])
                assert "--amp" in cmd and cmd[cmd.index("--retry")+1] == "0" and cmd[cmd.index("--K")+1] == "12"
                stage, n = cmd[4].stem.split("_")[1:]
                assert timeout <= (180 if stage == "pilot" else 420) * 60 + EPS
                calls.append((stage, int(n), width, name))
                cmd[5].write_text("id,moves\n0,1000\n" if case == "bad_length" else "id,moves\n")
                if case == "change" and stage == "pilot":
                    ref.write_bytes(b"changed")

        def verified(out, boards, n, generator, board_file):
            assert board_file.parent == root and out.parent == root
            ok = case != "miss" and calls[-1][-1] == "v24"
            return np.full(len(boards), 997 if ok else 1000), 1.

        def final(path, **kwargs):
            return dict(metrics={"step": 4000}, state={"x": torch.zeros(1)},
                        args=vars(v24.recipe(saved, path.stem, "cpu")))

        with mock.patch.object(data, "ROOT", root), mock.patch.object(dev, "ROOT", root), \
                mock.patch.multiple(dev.gate, MODELS=folder, verified=verified), \
                mock.patch.object(v24, "original", return_value={"args": saved}), \
                mock.patch.object(dev, "inputs", return_value=[ref]), mock.patch.object(dev, "prior_starts", side_effect=set), \
                mock.patch.object(torch, "load", side_effect=final), mock.patch.object(subprocess, "run", side_effect=fake), \
                redirect_stdout(io.StringIO()):
            if case == "pass":
                dev.job("cpu", ref)
                assert json.loads((root / "v24_full_pass.json").read_text())["winner"] == "v24"
                assert len(calls) == 72
                assert {m for _, _, w, m in calls if w == 2500} == {"v23d", "v24"}
                reject(dev.job, "cpu", ref)  # cannot reuse a stale success
            else:
                reject(dev.job, "cpu", ref)
                assert not list(root.glob("*pass.json")) and not list(root.glob("v24_full*"))
                if case == "timeout":
                    assert not calls and not list(root.glob("v24_train*"))


for case in ("pass", "timeout", "miss", "change", "bad_length"):
    dry_run(case)
seen = set()
dev.add_starts(seen, [p[0].tolist()], 3, 1)
reject(dev.add_starts, seen, [t[0].tolist()], 3, 1)
reject(dev.add_starts, seen, [[0]*9], 3, 1)
print("7. stage isolation, seeds, symmetry overlap, hashes, guards, commands and no stale pass: ok")
print("all passed")
