"""CPU checks for v21. Run from the repo root. No real training inputs or optimizer steps."""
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

import model
import train
import v21
import v21_dev as dev

torch.set_num_threads(2)
gen = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/Release/gen_data.exe")


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, SystemExit):
        return
    raise AssertionError(f"{fn.__name__} accepted invalid input")


def cli_args(*flags):
    with mock.patch.object(train, "run") as run, mock.patch.object(sys, "argv", ["train.py", *flags]):
        train.main()
        return run.call_args.args[0]


# The two boundaries are inclusive. Intermediate lives and pairs across records never vote.
h = torch.zeros(3, 4, requires_grad=True)
t = -torch.tensor([[32., 7., 31., 8.], [0., 64., 32., 12.], [4., 1., 0., 7.]]) / 8
loss = v21.coarse(h, t, 2.)
assert np.isclose(loss.item(), np.log(2))
loss.backward()
assert torch.allclose(h.grad * 12, torch.tensor([[1., -1., 0., 0.], [-2., 1., 1., 0.], [0.]*4]))
assert v21.coarse(-h.grad, t, 2.) < loss
assert v21.coarse(h, t * 0, 1.).item() == 0
assert not torch.autograd.grad(v21.coarse(h, t * 0, 1.), h)[0].any()
print("1. within-layer mask, sign, normalization, temperature and empty batches: ok")

# Use the actual parser and checkpoint vocabulary, never the owner's local files.
upper = [f"path_dca_{n}x{n}.bin@0.5" for n in range(5, 9)]
upper += [f"path_op2_{n}x{n}.bin@0.3" for n in range(6, 9)]
upper += ["path_op3_6x6.bin@0.5", "path_op3_7x7.bin@0.5", "path_op_8x8.bin@0.3", "path_10x10.bin@0.2"]
layers = ["lay_8x8.npz@1.0"] + [f"life_{n}x{n}.npz@0.25" for n in [9, 10, 5, 6, 7, 8]]
layers += [f"wl_{n}x{n}.npz@0.25" for n in (8, 9, 10)]
saved = vars(cli_args("--ch", "32", "--steps", "30000", "--exact", "exact4.bin", "--upper", *upper,
                      "--teacher", "dca:fork", "--teacher-sizes", "4,5,6,7", "--teacher-file", "8=outside.pt",
                      "--teacher-ens", "v9.pt,v9s1.pt,v9s2.pt,v3.pt,v3s1.pt,v3s2.pt", "--teacher-ens-sizes", "10",
                      "--teacher-mode", "order", "--label-weight", "0", "--layers", *layers,
                      "--layers-each", "--layers-sub", "32"))
arms = {m: v21.recipe(saved, m, "cpu") for m in v21.ARMS}
zero, quarter, repeat = (arms[m] for m in dev.REPLICAS)
assert zero.seed == quarter.seed == 21 and zero.steps == quarter.steps == 30000
assert zero.layers[:7] == quarter.layers[:7] and all(x.endswith("@0") for x in zero.layers[7:])
assert [Path(p).name for p in quarter.layers] == layers
assert repeat.v21_parent == "v21_quarter" and repeat.seed == 211
assert arms["v21_plain"].seed == arms["v21"].seed == 210 and not arms["v21_plain"].v21_bonus
assert repeat.v21_bonus == arms["v21"].v21_bonus == {8: .125, 9: .25, 10: .25}
assert all(a.steps == 4000 and a.lr == 1e-4 for a in [repeat, arms["v21"], arms["v21_plain"]])
assert saved["layers"] == layers
for bad in [dict(upper=["other.bin"] + upper[1:]), dict(layers=layers[:-1] + [layers[0]]),
            dict(layers_share=.25), dict(label_weight=1)]:
    reject(v21.recipe, saved | bad, "v21", "cpu")
with mock.patch.object(v21, "original", return_value={"args": saved, "state": "original"}), \
        mock.patch.object(train, "run") as run, redirect_stdout(io.StringIO()):
    v21.fit("v21", "cpu")
    kw = run.call_args.kwargs
    assert kw["initial_state"] == "original" and not kw["report_korf"]
    fn = kw["extra_layer_loss"]
    assert fn(mock.Mock(path="life_8x8.npz"), h, t) == 0
    assert fn(mock.Mock(path="wl_9x9.npz"), h, t) == .25 * v21.coarse(h, t, 1.)
    v21.fit("v21_zero", "cpu")
    assert run.call_args.kwargs["initial_state"] is run.call_args.kwargs["extra_layer_loss"] is None
    with mock.patch.object(torch, "load", return_value=dict(metrics={"step": 30000}, args=vars(quarter), state="new")):
        v21.fit("v21_repeat", "cpu")
        assert run.call_args.kwargs["initial_state"] == "new"
print("2. original recipe, matching draws, initialization and selected layer files: ok")

with tempfile.TemporaryDirectory(prefix="v21_") as tmp, redirect_stdout(io.StringIO()):
    p = Path(tmp) / "v21_fixture.npz"
    life = np.tile(np.arange(128) % 65, (300, 1)).astype(np.int16)
    ranks = np.tile(np.r_[0:64, 1000:1064], (300, 1))
    fields = dict(n=8, W=4000, m=128, narrow=1000, long=32, every=8, life_scale=8, life_cap=64,
                  teacher="life", model="v16s.pt", model2="", blend=0, board=np.arange(300), rank=ranks,
                  life=life, t=-life/8)
    np.savez(p, **fields)
    v21.validate_wl(p, 8)
    for bad in [dict(life_scale=4), dict(t=life/8), dict(W=8000), dict(board=np.arange(300)+1)]:
        np.savez(p, **(fields | bad))
        reject(v21.validate_wl, p, 8)

    # Tiny backward pass using the real loop. Every held cell is a sentinel.
    rng = np.random.default_rng(21)
    cells = np.stack([rng.permutation(9) for _ in range(3*32)]).reshape(3, 32, 9).astype(np.uint8)
    cells[1] = 0
    np.savez(p, n=3, cells=cells, board=[0, 1, 2], t=np.tile([0., -4.]*16, (3, 1)))
    out = Path(tmp) / "v21_toy.pt"
    a = cli_args("--exact", "fixture", "--layers", str(p) + "@0", "--layers-share", "1",
                 "--layers-sub", "16", "--steps", "1", "--bs", "32", "--ch", "4", "--blocks", "1",
                 "--device", "cpu", "--label-weight", "0", "--out", str(out))
    source = mock.Mock(n=3, kind="exact")
    source.batch.return_value = (torch.from_numpy(cells[0]), torch.zeros(32))
    torch.manual_seed(21)
    net = model.ExcessNet(4, 1)
    hook = mock.Mock(side_effect=lambda layer, x, y: v21.coarse(x, y, 1.))
    with mock.patch.object(train, "Source", return_value=source), mock.patch.object(train, "evaluate", return_value={}), \
            mock.patch.object(torch.optim.AdamW, "step", autospec=True) as step, \
            mock.patch.object(train, "read_boards_txt", side_effect=AssertionError("report set")):
        train.run(a, initial_state=net.state_dict(), report_korf=False, extra_layer_loss=hook)
        assert step.call_count == hook.call_count == 1
        layer = hook.call_args.args[0]
        assert layer.cells.shape == (2, 32, 9) and (layer.cells.sum(2) == 36).all() and not layer.vcells.any()
        params = step.call_args.args[0].param_groups[0]["params"]
        assert all(p.grad.isfinite().all() for p in params) and params[0].grad.abs().sum() > 0
    assert all(torch.equal(x, y) for x, y in zip(model.load(out).parameters(), net.parameters()))
print("3. archive checks, split, warm start and gradient through the stem (optimizer disabled): ok")


# Synthetic arrays exercise decision arithmetic only. Nothing is reported as a solve.
def results(pilot, **changes):
    offsets = {"v16s": 0, "v20a": -3, "v21_plain": -4, "v21": -8,
               "v21_zero": 1, "v21_quarter": -2, "v21_repeat": -5} | changes
    return {(w, n, name): (np.full(count, 1000 + offsets[name]), count)
            for n, w, count, names in dev.searches(pilot) for name in names}


with redirect_stdout(io.StringIO()):
    assert dev.assess(results(True), True) and dev.assess(results(False), False)
    assert not dev.assess(results(True, v21_plain=-8), True)
    assert not dev.assess(results(True, v20a=-8), True)
    assert not dev.assess(results(False, v21_repeat=-2), False)
    assert not dev.assess(results(False, v21_quarter=-6), False)
    for w, n, delta in [(2500, 10, 6), (1000, 5, 6), (1000, 9, 6)]:
        r = results(False)
        r[w, n, "v21"][0][:] = 1000 + delta
        assert not dev.assess(r, False)
    r = results(False)
    for n in dev.LARGE:
        r[2500, n, "v21"][0][:] = 998
    assert not dev.assess(r, False)
    r = results(False)
    r[2500, 10, "v21"] = (r[2500, 10, "v21"][0], 200)
    assert not dev.assess(r, False)
print("4. primary, width, time, parent, matched continuation and independent-seed gates: ok")

if gen.is_file():
    with tempfile.TemporaryDirectory(prefix="v21_") as tmp, redirect_stdout(io.StringIO()):
        root = Path(tmp)
        path, out = root / "v21_dev_3.txt", root / "v21_run.csv"
        path.write_text("1 2 3/4 5 6/7 0 8\n")
        rows = dev.compare.read_boards(path)
        for solution in ("R", "L"):
            out.write_text(f"id,moves,seconds,valid,solution\n0,999,1,1,{solution}\n")
            if solution == "R":
                reject(dev.gate.verified, out, rows, 3, gen, board_file=path)
            else:
                assert dev.gate.verified(out, rows, 3, gen, board_file=path)[0].tolist() == [1]
    print("5. Python and C++ replay with v21 names, false length column and illegal path: ok")
else:
    print("5. gen_data not built, pass its path to check both replays")

# Exercise the actual stage runner. Stand-ins replace training and solving only.
with tempfile.TemporaryDirectory(prefix="v21_") as tmp, redirect_stdout(io.StringIO()):
    root = Path(tmp)
    fixture = root / "v21_input"
    fixture.write_text("original")
    for n in dev.LARGE:
        (root / f"wl_boards_{n}x{n}.txt").write_text("")
    builds, beams, seeds = [], [], []
    real_run = subprocess.run

    def process(cmd, **kw):
        if cmd[1] == "boards":
            n, count, seed = map(int, cmd[2:5])
            seeds.append((n, count, seed))
            if gen.is_file():
                return real_run(cmd, **kw)
            rand = np.random.default_rng(seed)
            cmd[-1].write_text("\n".join(" ".join(map(str, rand.permutation(n*n))) for _ in range(count)))
        elif cmd[1] == "-u":
            builds.append(cmd[3])
            (root / f"{cmd[3]}.pt").write_text(cmd[3])
        else:
            assert cmd[1] == "train/beam_gpu.py" and "--amp" in cmd
            assert all(cmd[cmd.index(flag)+1] == val for flag, val in
                       [("--K", "12"), ("--blend", "0"), ("--retry", "0"), ("--device", "cpu")])
            assert cmd[2].name.startswith("v21") and cmd[3].name.startswith("v21")
            beams.append((int(cmd[cmd.index("--W")+1]), int(cmd[2].stem.split("_")[-1]),
                          cmd[cmd.index("--model")+1].stem, int(cmd[cmd.index("--count")+1])))

    def verify(path, boards, n, generator, board_file):
        w, size, name, count = beams[-1]
        assert size == n and count == len(boards) and board_file == dev.board_path(count == 60, n)
        return simulated[w, n, name]

    def stage(name):
        dev.main([name, "--device", "cpu", "--generator", str(gen)])

    with mock.patch.multiple(dev, ROOT=root, DATA=root, MODELS=root), \
            mock.patch.object(dev.gate, "MODELS", root), mock.patch.object(dev, "inputs", return_value=[fixture]), \
            mock.patch.object(dev.subprocess, "run", side_effect=process), mock.patch.object(dev.gate, "verified", verify):
        reject(stage, "full")
        simulated = results(True)
        stage("pilot")
        assert builds == ["v21_plain", "v21"] and len(beams) == 12
        assert seeds == [(n, 60, 45 * 10**11 + n * 10**9) for n in dev.LARGE]
        fixture.write_text("changed")
        reject(stage, "full")
        fixture.write_text("original")
        (root / "v21.pt").write_text("changed")
        reject(stage, "full")
        (root / "v21.pt").write_text("v21")
        assert len(builds) == 2
        simulated = results(False)
        stage("full")
        assert builds[2:] == ["v21_zero", "v21_quarter", "v21_repeat"]
        assert seeds[3:] == [(n, 100, 46 * 10**11 + n * 10**9) for n in range(5, 11)]
        assert len(beams[12:]) == 33 and sorted(beams[12:]) == sorted(
            (w, n, m, len(lengths)) for (w, n, m), (lengths, seconds) in simulated.items())
        assert all(count == 80 and n >= 8 and m in dev.PAIR for w, n, m, count in beams if w == 2500)
        simulated = results(True, v21=0)
        reject(stage, "pilot")
        assert not json.loads((dev.board_path(True, 8).parent / "v21_pass.json").read_text())
        reject(stage, "full")
print("6. stages, seed allocation, fixed arms, hashes and stale pilot rejection: ok")
print("all passed")
