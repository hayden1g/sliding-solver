"""Light CPU tests. No training, external weights, GPU, or experiment boards."""
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch

import train
import v24
import v24_dev
import v28
import v28_data as data
import v28_dev as dev

torch.set_num_threads(1)
generator = Path(sys.argv[1] if len(sys.argv) > 1 else "build/Release/gen_data.exe").resolve()


@contextmanager
def sandbox():
    old = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="v28_") as folder:
        os.chdir(folder)
        try:
            Path("train/models").mkdir(parents=True)
            yield
        finally:
            os.chdir(old)


def reject(fn, *args):
    try:
        fn(*args)
    except (ValueError, SystemExit):
        return
    raise AssertionError(f"{fn.__name__} accepted bad input")


def recipes():
    files = [f"{k}@{w}" for k, w in v24.OLD.items()]
    argv = ["train.py", "--exact", "exact4.bin", "--upper", *sorted(v24.UPPER), "--ch", "32",
            "--steps", "4000", "--lr", "2e-4", "--teacher", "dca:fork", "--teacher-file", "8=weights.pt",
            "--teacher-sizes", "4,5,6,7", "--teacher-ens", "v9.pt,v9s1.pt,v9s2.pt,v3.pt,v3s1.pt,v3s2.pt",
            "--teacher-ens-sizes", "10", "--teacher-mode", "order", "--label-weight", "0", "--layers",
            *files, "--layers-each", "--layers-sub", "32"]
    with mock.patch.object(train, "run") as stub, mock.patch.object(sys, "argv", argv):
        train.main()
        saved = vars(stub.call_args.args[0])
    parents = [v28.REF]*3 + [v28.MEAN]*2
    expected = [(0, 0, 0, 0), (0, 1, 0, 0), (5/16, 5/16, 5/16, 1/16)]
    expected += [expected[0], expected[2]]
    assert v28.ARMS == ("v28_mean", "v28_plain", "v28_flip", "v28_pool", "v28_old", "v28_joint")
    for name, parent, weights in zip(v28.UPDATES, parents, expected, strict=True):
        a = v28.recipe(saved, name, "cpu")
        assert a.v28_parent == parent and a.seed == 280 and a.steps == 4000 and a.lr == .0002
        assert a.ch == 32 and a.blocks == 8 and a.layers_each and a.layers_share == .5
        assert a.layers_sub == 32 and not a.keep_all and a.eval_every == 2000
        assert [Path(p).name for p in a.layers[:16]] == files and len(a.layers) == 40
        for n in range(5, 11):
            specs = a.layers[16+4*(n-5):20+4*(n-5)]
            assert tuple(Path(p.split("@")[0]) for p in specs) == data.sources(n)
            assert tuple(float(p.split("@")[1]) for p in specs) == weights
        with mock.patch.object(v28, "read", side_effect=lambda k: dict(args=saved, state=k)), \
                mock.patch.object(v28, "fingerprint", return_value="fixture"), mock.patch.object(train, "run") as stub:
            v28.fit(name)
            assert stub.call_args.kwargs == dict(initial_state=parent, report_korf=False)
            assert stub.call_args.args[0].out == str(v28.checkpoint(name))
    assert saved["layers"] == files
    for change in (dict(upper=["dca_5x5_test.bin"]), dict(layers=files[:-1]), dict(steps=2000), dict(ch=64)):
        reject(v28.recipe, saved | change, v28.PLAIN, "cpu")

    # Reject a mid-run save even if the model tensors and optimizer settings match.
    with sandbox():
        name = v28.PLAIN
        path, log = dev.outputs(name)
        args = v28.recipe(saved, name, "cuda")
        ck = dict(cfg=v28.CFG, state=train.ExcessNet(**v28.CFG).state_dict(),
                  args=vars(args), metrics=dict(step=4000, loss=.1))
        base = v28.read
        with mock.patch.object(v28, "read", side_effect=lambda k: dict(args=saved) if k == v28.REF else base(k)):
            torch.save(ck, path)
            log.write_text(json.dumps([dict(step=2000, loss=.2), ck["metrics"]]))
            v28.check_update(name)
            for change in (dict(metrics=dict(step=2000)), dict(args=vars(args) | dict(seed=240))):
                torch.save(ck | change, path)
                reject(v28.check_update, name)
            next(iter(ck["state"].values())).fill_(float("nan"))
            torch.save(ck, path)
            reject(v28.check_update, name)


def mean():
    parts = [dict(x=torch.tensor([x, x+1.])) for x in (1e8, 3., -1e8)]
    assert torch.equal(v28.average(parts)["x"], torch.tensor([1., 4/3]))
    assert parts[1]["x"][0] == 3.
    reject(v28.average, parts[:2])
    for bad in ({}, dict(x=torch.ones(1)), dict(x=torch.ones(2).long()), dict(x=torch.full((2,), float("inf")))):
        reject(v28.average, parts[:2] + [bad])


def archive():
    with sandbox():
        path = Path("fixture.npz")
        life = np.arange(256, dtype=np.int16).reshape(2, 128) % 65
        z = dict(cells=np.zeros((2, 128, 25), np.uint8), model="train/models/v23d.pt", model2="",
                 n=5, m=128, W=16000, W2=0, teacher="life", blend=0, agg="mean", narrow=1000,
                 long=32, life_cap=64, life_scale=8, every=8, elite=1,
                 depth=np.array([8, 16], np.int32), board=np.arange(2, dtype=np.int32),
                 rank=np.tile(np.arange(128, dtype=np.int32), (2, 1)),
                 life=life, life_elite=life, life_all=life+1, t=-life.astype(np.float32)/8)

        def check(change):
            np.savez_compressed(path, **(z | change))
            with np.load(path) as loaded:
                data._check(loaded, path, 5, 2, 2, elite=True)

        check({})
        for bad in (dict(t=-z["t"]), dict(life_elite=life+1), dict(W=4000), dict(elite=0),
                    dict(board=np.zeros(2, np.int32)), dict(cells=z["cells"][:, :-1])):
            reject(check, bad)
        # Match train.py's board-level holdout and strict lifetime gap.
        check({})
        layer = train.LayerSource(str(path), "cpu", .0625)
        assert np.array_equal(layer.t, z["t"][:1]) and np.array_equal(layer.vt, z["t"][1:])
        scores = torch.zeros(1, 3, requires_grad=True)
        loss, _ = train.order_pairs_loss(scores, layer.t[:, [0, 16, 17]], torch.ones(1, 3, dtype=torch.bool), gap=2)
        assert torch.equal(torch.autograd.grad(loss, scores)[0], torch.tensor([[-.5, 0., .5]]))


def line(board, n):
    return "/".join(" ".join(map(str, board[i:i+n])) for i in range(0, n*n, n)) + "\n"


def isolation():
    with sandbox(), mock.patch.object(v24_dev, "prior_starts", side_effect=set):
        b = np.random.default_rng(2).permutation(25).tolist()
        p = data.DATA / "v26/full/dev_5.txt"
        p.parent.mkdir(parents=True)
        p.write_text(line(b, 5))
        for file in ("train/ext/dca_5x5_test.txt", "train/data/report_10x10.txt",
                     "data/korf50_5x5.txt", "data/uniform_5x5.txt", "train/data/v28/pilot/dev_5.txt"):
            f = Path(file)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"\xff")
        assert data.board_files() == [p]
        seen = data.prior_starts()
        twin = v24_dev.bg.transpose_cells(torch.tensor([b]), 5).tolist()
        for boards in ([b], twin, [b, b], [[0]*25]):
            reject(v24_dev.add_starts, seen.copy(), boards, 5, len(boards))


def replays():
    with sandbox():
        boards, out = Path("starts.txt"), Path("beam.csv")
        boards.write_text("1 2 3/4 5 6/7 0 8\n")
        header = "id,moves,md,md_lc,seconds,valid,solution\n"
        good = "0,1,1,,0.2,1,L\n"
        for bad in (good.replace(",L", ",R"), good.replace("0,1,", "0,2,"), good + good,
                    good.replace("0.2", "nan"), ""):
            out.write_text(header + bad)
            reject(dev.replay, out, boards, 3, generator)
        if generator.is_file():
            out.write_text(header + good)
            lengths, seconds = dev.replay(out, boards, 3, generator)
            assert lengths.tolist() == [1] and seconds == .2
            subprocess.run([generator, "path", boards, out, "test.bin"], check=True)
            subprocess.run([sys.executable, "-B", Path(__file__).resolve().with_name("check_data.py"),
                            "test.bin"], check=True)
        else:
            print("Pass gen_data path for the optional C++ replay.")


def gates():
    # Synthetic arrays exercise arithmetic only. No solver output is produced.
    plain, flip = dev.PLAIN, "v28_flip"
    sizes = dev.gate.SIZES
    runs = {(w, n, k): (np.full(8, 2000), 1.) for n in sizes for w in (1000, 2500)
            for k in (dev.REF, *dev.ARMS)}

    def set_arm(k, width, delta, dt=1.):
        for n in sizes:
            runs[width, n, k] = (np.full(8, 2000) + delta, dt)

    with redirect_stdout(io.StringIO()):
        assert dev.assess(runs)["winner"] is None
        set_arm(plain, 1000, -3, 1.10)
        set_arm(flip, 1000, -12, 1.11)
        assert dev.assess(runs)["winner"] == plain
        set_arm(flip, 1000, -12)
        runs[1000, 10, flip] = (np.full(8, 2011), 1.)
        assert dev.assess(runs)["winner"] == plain
        set_arm(flip, 1000, -3)
        assert dev.assess(runs)["winner"] == min(plain, flip)
        # Use changes strictly inside the full bars. A mean of six -0.2 floats
        # can land a ULP above -0.2 and the inherited gate uses no epsilon.
        set_arm(plain, 1000, -5)
        assert dev.assess(runs)["winner"] == plain
        assert dev.assess(runs, plain)["winner"] is None
        set_arm(plain, 2500, -3)
        assert dev.assess(runs, plain)["winner"] == plain
        for w, delta in ((1000, -3), (2500, -1)):
            set_arm(plain, w, delta)
            assert dev.assess(runs, plain)["winner"] is None
            set_arm(plain, w, -6, 1.051)
            assert dev.assess(runs, plain)["winner"] is None
            set_arm(plain, w, -12)
            runs[w, 9, plain] = (np.full(8, 2011), 1.)
            assert dev.assess(runs, plain)["winner"] is None
            set_arm(plain, w, -6)
        set_arm(plain, 1000, np.r_[-320, np.full(7, 40)])
        assert dev.assess(runs, plain)["winner"] is None  # mean passes, CI crosses zero


def budget():
    with sandbox(), mock.patch.object(dev, "inputs", return_value={}):
        dev.ROOT.mkdir(parents=True)
        (dev.ROOT / "job.tmp").write_bytes(b"")
        job = dev.Journal(generator)
        job.phase = "pilot"
        job.state["seconds"]["pilot"] = 180*60 - 2
        with mock.patch.object(subprocess, "Popen") as stub:
            p = stub.return_value.__enter__.return_value

            def timeout(timeout):
                assert 0 < timeout <= 2
                job.last -= 3
                raise subprocess.TimeoutExpired("fixture", timeout)

            p.wait.side_effect = timeout
            p.poll.return_value = None
            reject(job.run, ["fixture"])
            p.kill.assert_called_once()
        job.state["seconds"] = {"setup": dev.JOB_MINUTES*60}
        job.save()
        reject(dev.Journal(generator).remaining)


def orchestration():
    """Two crashes, one during fit and one after the pilot. Keep real journal and gate logic."""
    calls, failures = [], ["v28_pool", "v28_joint_w2500_6.csv"]
    ref = dev.checkpoint(dev.REF)

    def worker(job, cmd, **kwargs):
        if cmd[1] == "boards":
            n, count, seed = map(int, cmd[2:5])
            path = cmd[5]
            prefix, expected = {"pilot": (70, 100), "full": (71, 120)}[path.parent.name]
            assert count == expected and seed == prefix * 10**11 + n * 10**9
            rng = np.random.default_rng(seed)
            path.write_text("".join(line(rng.permutation(n*n), n) for _ in range(count)))
            calls.append(("boards", seed))
            return
        if cmd[3] == "train/v28.py":
            tag = cmd[-1]
            for path in dev.outputs(tag):
                path.write_text(tag)
            calls.append(("fit", tag))
        else:
            assert cmd[3] == "train/beam_gpu.py" and "--amp" in cmd
            for arg, value in (("--K", "12"), ("--blend", "0"), ("--retry", "0"), ("--views", "1"),
                               ("--prefilter", "0"), ("--device", "cuda")):
                assert cmd[cmd.index(arg)+1] == value
            n = int(cmd[4].stem.split("_")[-1])
            m, w = cmd[cmd.index("--model")+1].stem, int(cmd[cmd.index("--W")+1])
            out = cmd[5]
            tag = out.name
            assert out.parent == cmd[4].parent and tag == f"{m}_w{w}_{n}.csv"
            calls.append((out.parent.name, n, w, m))
            out.write_text(m)
        if failures and tag == failures[0]:
            failures.pop(0)
            raise InterruptedError(tag)

    def fake_replay(out, path, n, gen):
        name = out.read_text()
        score = {"v28_joint": 995, "v28_plain": 996}.get(name, 1000)
        return np.full(len(dev.compare.read_boards(path)), score), 1.

    with sandbox(), redirect_stdout(io.StringIO()), mock.patch.object(dev.Journal, "run", worker), \
            mock.patch.object(dev, "inputs", side_effect=lambda g: dev.digest([ref])), \
            mock.patch.object(dev, "replay", side_effect=fake_replay), mock.patch.object(data, "validate"), \
            mock.patch.object(v24_dev, "prior_starts", side_effect=set), mock.patch.object(v28, "read"), \
            mock.patch.object(v28, "merged", return_value={}) as merge, mock.patch.object(v28, "check_update"):
        ref.write_text("frozen")
        for _ in range(2):
            try:
                dev.run(generator)
                raise AssertionError("expected interruption")
            except InterruptedError:
                pass
        assert not failures
        before = calls.copy()
        for path in [ref, dev.checkpoint(dev.MEAN), *dev.outputs("v28_joint"), dev.ROOT / "pilot/dev_5.txt",
                     dev.ROOT / "full/v23d_w1000_5.csv"]:
            original = path.read_bytes()
            path.write_bytes(b"changed")
            reject(dev.run, generator)
            path.write_bytes(original)
        assert calls == before
        dev.run(generator)
        merge.assert_called_once()
        state = json.loads((dev.ROOT / "job.json").read_text())
        assert [state["gates"][s]["winner"] for s in ("pilot", "full")] == ["v28_joint"]*2
        assert sum(c[0] == "boards" for c in calls) == 12
        for k in v28.UPDATES:
            assert calls.count(("fit", k)) == 1 + (k == "v28_pool")
        assert [c for c in calls if c[0] == "pilot"] == [
            ("pilot", n, 1000, m) for n in range(5, 11) for m in (dev.REF, *dev.ARMS)]
        full = [c for c in calls if c[0] == "full"]
        full.remove(("full", 6, 2500, "v28_joint"))
        assert full == [("full", n, w, m) for n in range(5, 11) for w in (1000, 2500)
                        for m in (["v23d", "v28_joint", "v28_plain"] if w == 1000 else ["v23d", "v28_joint"])]


if __name__ == "__main__":
    for test in (mean, recipes, archive, isolation, replays, gates, budget, orchestration):
        test()
        print(test.__name__, "ok")
    print("all passed")
