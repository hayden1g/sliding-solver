"""CPU only. Stand-ins for every training and search worker, optional real C++ replay."""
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

import model
import train
import v24
import v28
import v31 as v
import v31_data as pairs
import v31_dev as dev

torch.set_num_threads(1)
GEN = Path(sys.argv[1] if len(sys.argv) > 1 else "build/Release/gen_data.exe").resolve()
if not GEN.is_file():
    if len(sys.argv) > 1:
        raise ValueError(f"missing generator {GEN}")
    GEN = None


@contextmanager
def sandbox():
    old = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="v31_") as folder:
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


def pairing():
    n = 5
    rng = np.random.default_rng(2)
    cells = rng.permuted(np.broadcast_to(np.arange(25, dtype=np.uint8), (17, 128, 25)), axis=2)
    ids = np.arange(len(cells), dtype=np.int32)
    x, board = pairs.pack(cells, ids, n)
    assert np.array_equal(board, ids.repeat(8))
    assert np.array_equal(pairs.pack(cells, ids, n)[0], x)
    for i in ids:
        assert sorted(map(bytes, x[board == i].reshape(128, 25))) == sorted(map(bytes, cells[i]))
    reject(pairs.pack, cells[:, :64], ids, n)

    def toy(c, size):
        return (c[:, 1].float(),)

    both, scores = pairs.score_pairs(toy, x, n, "cpu")
    assert both.shape == (136, 32, 25) and np.array_equal(both[:, :16], x)
    # Transpose positions AND goal indices independently of beam_gpu.
    tr = np.arange(25).reshape(5, 5).T.ravel()
    twin = np.r_[0, tr[:-1]+1][x[..., tr]]
    assert np.array_equal(both[:, 16:], twin) and np.array_equal(scores, both[..., 1])
    with sandbox():
        p = Path("source.npz")
        np.savez(p, n=n, cells=both, board=board, t=scores)
        layer = train.LayerSource(str(p), "cpu", 0., gap=.5)
        assert np.array_equal(layer.vcells, both[board % 10 == 1])
        assert np.array_equal(layer.t, scores[board % 10 != 1])
        draw, t = layer.batch(32, torch.Generator().manual_seed(1), sub=32)
        assert np.array_equal(draw[:, 16:], np.r_[0, tr[:-1]+1][draw[:, :16].numpy()[..., tr]])
        assert torch.equal(draw[:, :, 1].float(), t)


def losses():
    base = torch.arange(16).float().unsqueeze(0)
    t = torch.cat((base, -base+100), dim=1)
    h = t.clone().requires_grad_(True)
    assert pairs.auxiliary(h, t, "v31_copy") == 0
    assert pairs.auxiliary(torch.ones_like(h), t, "v31_sym") == 0
    loss = pairs.auxiliary(h, t, "v31_sym")
    assert loss == base.var(unbiased=False)
    g = torch.autograd.grad(loss, h)[0]
    assert torch.equal(g[:, :16], -g[:, 16:]) and g[0, -1] < 0
    offset = torch.tensor([123., -14., 50., 44.]).repeat_interleave(16).view(2, 32)
    assert pairs.auxiliary(h+offset, t.repeat(2, 1), "v31_sym") == loss
    assert pairs.auxiliary(h+offset, t.repeat(2, 1), "v31_copy") == 0
    common = base.repeat(1, 2)
    assert pairs.auxiliary(common, common, "v31_sym") == 0
    assert pairs.auxiliary(torch.zeros_like(common), common, "v31_sym") > 0
    assert pairs.diagnostics(t, t)["disagreement"] == 1
    reject(pairs.auxiliary, t[:, :16], t[:, :16], "v31_copy")


def saved_args():
    files = [f"{k}@{w}" for k, w in v24.OLD.items()]
    argv = ["train.py", "--exact", "exact4.bin", "--upper", *sorted(v24.UPPER), "--ch", "32",
            "--steps", "4000", "--lr", "2e-4", "--teacher", "dca:fork", "--teacher-file", "8=weights.pt",
            "--teacher-sizes", "4,5,6,7", "--teacher-ens", "v9.pt,v9s1.pt,v9s2.pt,v3.pt,v3s1.pt,v3s2.pt",
            "--teacher-ens-sizes", "10", "--teacher-ens-frac", ".06", "--teacher-mode", "order",
            "--label-weight", "0", "--layers", *files, "--layers-each", "--layers-sub", "32"]
    with mock.patch.object(train, "run") as stub, mock.patch.object(sys, "argv", argv):
        train.main()
    return vars(v28.recipe(vars(stub.call_args.args[0]), v.PARENT, "cuda"))


def recipes():
    saved = saved_args()
    assert v.ARMS == ("v31_plain", "v31_copy", "v31_sym")
    assert len(v.layer_lists()) == 34
    for name in v.ARMS:
        with mock.patch.object(v, "parent", return_value=dict(args=saved, state="fixture")), \
                mock.patch.object(train, "run") as stub:
            v.fit(name)
        a = stub.call_args.args[0]
        assert a.seed == 310 and a.steps == 3200 and a.eval_every == 1600 and not a.keep_all
        assert a.out == str(v.checkpoint(name)) and a.ch == 32 and a.blocks == 8
        assert a.layers[:40] == saved["layers"] and a.layers_sub == 32
        assert a.layers[40:] == [f"{pairs.archive(n)}@0@0.5" for n in range(5, 11)]
        assert stub.call_args.kwargs["report_korf"] is False
        assert stub.call_args.kwargs["initial_state"] == "fixture"
        callback = stub.call_args.kwargs["extra_layer_loss"]
        h = torch.arange(32).float().view(1, 32)
        t = h.clone()
        t[:, 16:] *= -1
        layer = mock.Mock(n=5, path=str(pairs.archive(5)))
        assert callback(layer, h, t) == (0 if name == "v31_plain" else .5*pairs.auxiliary(h, t, name))
        layer.path = "v24_self_5x5.npz"
        assert callback(layer, h, t) == 0
    assert len(saved["layers"]) == 40
    for change in (dict(layers=saved["layers"][:-1]), dict(upper=["unknown.bin"]), dict(ch=64)):
        reject(v.recipe, saved | change, name)


def checkpoints():
    # Matching dummy models, no optimizer or external checkpoint.
    trunk = v.ARMS[0]
    head = trunk+"h"
    saved = saved_args()
    with sandbox(), mock.patch.object(v, "parent", return_value=dict(args=saved)):
        net = model.ExcessNet(32, 8)
        path, log = v.outputs(trunk)
        metrics = [dict(step=i, loss=1.) for i in (1600, 3200)]
        ck = dict(cfg=net.cfg, state=net.state_dict(), args=vars(v.recipe(saved, trunk)), metrics=metrics[-1])
        log.write_text(json.dumps(metrics))
        torch.save(ck | dict(metrics=metrics[0]), path)
        reject(v.check_update, trunk)
        torch.save(ck, path)
        v.check_update(trunk)

        cmd = v.head_command(trunk)
        files = [f"train/data/{tag}_{n}x{n}.npz" for tag, lo, hi in (
            ("wls2", 5, 7), ("wl3", 8, 10), ("we", 5, 10), ("wls", 5, 7), ("wl2", 8, 10))
                 for n in range(lo, hi+1)]
        assert cmd[3:] == ["train/v27_head.py", "--init", path.as_posix(), "--out", v.checkpoint(head).as_posix(),
                           "--amp", "--device", "cuda", "--steps", "30000", "--batch", "2048", "--layers", *files]
        q = model.QNet(32, 8)
        q.load_state_dict(net.state_dict(), strict=False)
        history = [dict(step=i) for i in range(0, 30001, 2000)]
        history[-1].update(held=[dict(n=n, moves=10, r2=.6) for n in range(5, 11)], r2_mean=.6)
        ck = dict(cfg=q.cfg, args=v.head_args(trunk, head), metrics=history[-1],
                  base=v.fingerprint(trunk), state=q.state_dict())
        path, log = v.outputs(head)
        log.write_text(json.dumps(history))
        torch.save(ck, path)
        assert v.check_head(trunk, head) == .6
        for change in (dict(base="stale"), dict(args=ck["args"] | dict(seed=2))):
            torch.save(ck | change, path)
            reject(v.check_head, trunk, head)
        ck["state"]["stem.weight"].add_(.1)
        torch.save(ck, path)
        reject(v.check_head, trunk, head)


def resume():
    calls = []
    interrupted = [True]

    def worker(job, cmd, **kwargs):
        if "--build" in cmd:
            tag = int(cmd[-1])
            pairs.archive(tag).write_text("fixture")
        else:
            tag = cmd[-1] if "--fit" in cmd else Path(cmd[cmd.index("--out")+1]).stem
            for p in v.outputs(tag):
                p.write_text(tag)
        calls.append(tag)
        if interrupted and tag == "v31_copyh":
            interrupted.clear()
            raise InterruptedError(tag)

    with sandbox(), mock.patch.object(v.Job, "run", worker), \
            mock.patch.object(v, "inputs", return_value={"code": "a"}) as inputs, \
            mock.patch.object(v, "check_update"), mock.patch.object(v, "measure", return_value={}), \
            mock.patch.object(v, "check_head", return_value=.6) as check:
        try:
            v.ensure_heads(v.Job(GEN))
            raise AssertionError("interruption lost")
        except InterruptedError:
            pass
        heads = v.ensure_heads(v.Job(GEN))
        assert heads == {k: v.checkpoint(k+"h") for k in ("v28", *v.ARMS)}
        assert calls == [*range(5, 11), "v31_plain", "v31_plainh", "v31_copy", "v31_copyh",
                         "v31_copyh", "v31_sym", "v31_symh"]
        check.return_value = .5999
        reject(v.ensure_heads, v.Job(GEN))
        assert len(calls) == 13
        inputs.return_value = {"code": "b"}
        reject(v.Job, GEN)
        inputs.return_value = {"code": "a"}
        v.checkpoint("v31_symh").write_text("changed")
        reject(v.Job, GEN)


def limits():
    assert v.JOB_MINUTES == 375 * 1.4 <= 540
    with sandbox(), mock.patch.object(v, "inputs", return_value={}):
        job = v.Job(GEN)
        job.state["seconds"]["pairs"] = v.JOB_MINUTES*60 - 2
        job.save()
        job = v.Job(GEN)
        with mock.patch.object(subprocess, "Popen") as stub:
            proc = stub.return_value.__enter__.return_value

            def timeout(timeout):
                assert 0 < timeout <= 2
                job.last -= 3
                raise subprocess.TimeoutExpired("fixture", timeout)

            proc.wait.side_effect = timeout
            proc.poll.return_value = None
            reject(job.run, ["fixture"])
            proc.kill.assert_called_once()
        reject(v.Job, GEN)


def gate_rules():
    # Synthetic arrays for the arithmetic only. Use the real paired bootstrap.
    a, b = v.ARMS[:2]
    raw = {}

    def set_arm(name, width, delta, seconds=100):
        for n in range(5, 11):
            raw[width, n, name] = (np.full(8, 2000) + delta, np.full(8, seconds))

    def winner(name=None):
        return dev.assess(raw, name)["winner"]

    for name in (dev.REF, *v.ARMS):
        set_arm(name, 1750, 0)
    assert winner() is None
    set_arm(a, 1750, -3)
    assert winner() is None
    set_arm(a, 1750, -4, 103)  # inclusive mean and time boundaries
    assert winner() == a
    set_arm(b, 1750, -4)
    assert winner() == min(a, b)
    set_arm(b, 1750, -12, 103.01)
    assert winner() == a
    set_arm(b, 1750, -12)
    raw[1750, 10, b][0][:] = 2011
    assert winner() == a
    raw[1750, 10, b][0][:] = 2010
    assert winner() == b

    # Union of failures, specific to each comparison. Exclude even a solved
    # outlier and its time if the reference failed on that board.
    raw[1750, 5, dev.REF][0][0] = -1
    lengths, times = raw[1750, 5, b]
    lengths[:2], times[:2] = [9000, -1], 9000
    assert winner() == b
    lengths[2] = -1
    assert winner() == a

    set_arm(dev.REF, 1750, 0)
    set_arm(dev.REF, 4400, 0)
    set_arm(a, 1750, -5, 103)
    set_arm(a, 4400, -2, 103)
    assert winner(a) == a
    with mock.patch.object(dev, "report", return_value=(-.4, [-.8, 0.], .5, 1.)):
        assert winner(a) is None  # an upper endpoint of exactly zero fails
    for w, delta in ((1750, -4), (4400, -1)):
        set_arm(a, w, delta)
        assert winner(a) is None
        set_arm(a, w, -12, 103.01)
        assert winner(a) is None
        set_arm(a, w, -12)
        raw[w, 8, a][0][:] = 2011
        assert winner(a) is None
        set_arm(a, w, -12)
    noisy = np.r_[-320, np.full(7, 40)]  # mean passes, interval crosses zero
    set_arm(a, 4400, noisy)
    assert winner(a) == a
    set_arm(a, 1750, noisy)
    assert winner(a) is None
    set_arm(a, 1750, -12)
    raw[4400, 7, a][0][:3] = -1
    reject(dev.assess, raw, a)


def gate_workers():
    calls = []

    def worker(cmd, **kwargs):
        if cmd[1] == "boards":
            n, count, seed = map(int, cmd[2:5])
            path = Path(cmd[5])
            prefix, expected = {"pilot": (80, 100), "full": (81, 120)}[path.parent.name]
            assert count == expected and seed == prefix * 10**11 + n * 10**9
            rng = np.random.default_rng(seed)
            rows = [rng.permutation(n*n).reshape(n, n) for _ in range(count)]
            path.write_text("".join("/".join(" ".join(map(str, row)) for row in b) + "\n" for b in rows))
            return
        args = list(map(str, cmd))
        i = args.index("train/beam_gpu.py")
        path, out = map(Path, args[i+1:i+3])
        n = int(path.stem.split("_")[-1])
        w = int(args[args.index("--W")+1])
        batch = 100 if path.parent.name == "pilot" else (120 if w == 1750 else 40)
        assert "--amp" in args and "--tuned" in args
        for k, val in {"K": 12, "retry": 0, "views": 1, "blend": 0, "device": "cuda", "prefilter": 1.2,
                       "proxy": "head", "chunk": 4096, "batch": batch}.items():
            assert args[args.index("--" + k)+1] == str(val)
        model = Path(args[args.index("--model")+1])
        calls.append((n, w, model))
        out.write_text(model.stem)

    with sandbox(), mock.patch.object(v, "inputs", return_value={}), \
            mock.patch.object(dev, "replay", return_value=(np.ones(8), np.ones(8))) as replay:
        job = v.Job(GEN)
        job.run = worker
        assert dev.REF == "v28"
        heads = {name: Path("train/models") / f"{name}h.pt" for name in (dev.REF, *v.ARMS)}
        for name, model in heads.items():
            model.write_text(name)
        job.seal(*heads.values())
        seen = set()
        for stage, winner in (("pilot", None), ("full", v.ARMS[-1])):
            paths = dev.generate(job, stage, seen)
            assert set(paths) == set(range(5, 11))
            reject(dev.generate, job, stage, seen)
            widths = (1750,) if winner is None else (1750, 4400)
            names = heads if winner is None else (dev.REF, winner)
            expected = [(n, w, heads[k]) for n in paths for w in widths for k in names]
            calls.clear()
            replay.reset_mock()
            for _ in range(2):  # repeat verifies every CSV again without searching
                dev.searches(job, paths, heads, winner)
            assert sorted(calls) == sorted(expected) and replay.call_count == 2*len(expected)
        # Journal the winner. Recomputing a different pilot decision cannot
        # authorize a different full candidate, even with unchanged files.
        with mock.patch.object(dev, "checked_starts", side_effect=set):
            dev.decision(job, "pilot", {"winner": winner})
            resumed = v.Job(GEN)
            assert resumed.state["gates"] == {"pilot": {"winner": winner}}
            reject(dev.decision, resumed, "pilot", {"winner": v.ARMS[0]})
            reject(dev.decision, resumed, "full", {"winner": None})
        stamp = next(paths[5].parent.glob("*.stamp"))
        saved = json.loads(stamp.read_text())
        assert all(saved[k] for k in ("model", "boards", "cmd"))
        # Even a journalled stamp cannot authorize a different command.
        stamp.write_text(json.dumps(dict(saved, cmd=["stale"])))
        job.seal(stamp)
        reject(dev.searches, job, paths, heads, winner)


def gate_inputs():
    with sandbox(), mock.patch.object(dev.v24, "DCA", {}):
        prior = Path("train/data/v28/pilot/dev_5.txt")
        for f in (prior, "train/data/v31/pilot/dev_5.txt", "train/data/scrambles_10x10.txt",
                  "train/data/scramble_9x9.txt", "train/ext/dca_6x6_test.txt", "train/data/report_10x10.txt",
                  "data/korf50_5x5.txt", "results/file.txt"):
            path = Path(f)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\xff")
        assert set(dev.board_files()) == {prior}
        start = [*range(1, 24), 0, 24]
        twin = [*range(1, 20), 0, 21, 22, 23, 24, 20]
        prior.write_text(" ".join(map(str, start)) + "\n")
        seen = dev.prior_starts()
        assert seen == {tuple(start)}
        reject(dev.v24_dev.add_starts, seen, [twin], 5, 1)
        source = Path("train/data/native.txt")
        source.write_text(" ".join(map(str, twin)) + "\n")
        archive = Path("train/data/layer.npz")
        np.savez(archive, n=5, board=[0])
        with mock.patch.object(v, "layer_lists", return_value={source: archive}), \
                mock.patch.object(dev.v24, "UPPER", set()):
            reject(dev.checked_starts)
            prior.write_text("")
            assert dev.checked_starts() == {tuple(start), tuple(twin)}
            np.savez(archive, n=5, board=[1])
            reject(dev.checked_starts)
        if GEN is None:
            return
        boards, out = Path("boards.txt"), Path("beam.csv")
        boards.write_text("1 2 3/4 5 6/7 0 8\n1 2 3/4 5 0/7 8 6\n")
        header = "id,moves,md,md_lc,seconds,valid,solution\n"
        good, miss = "0,1,1,,0.5,1,L\n", "1,0,1,,0.7,0,\n"
        out.write_text(header + miss + good)
        lengths, seconds = dev.replay(out, boards, 3, GEN)
        assert lengths.tolist() == [1, -1] and seconds.tolist() == [.5, .7]
        for bad in (good.replace(",L", ",R"), good.replace("0,1,", "0,2,"),
                    good.replace(".5", ".0"), good.replace(".5", "nan"), good + good, ""):
            out.write_text(header + bad + miss)
            reject(dev.replay, out, boards, 3, GEN)


def gate_tests():
    with redirect_stdout(io.StringIO()):
        gate_inputs()
        gate_rules()
        gate_workers()


if __name__ == "__main__":
    if GEN is None:
        print("gen_data absent, skipping optional C++ replay")
    for test in (pairing, losses, recipes, checkpoints, resume, limits, gate_tests):
        test()
        print(test.__name__, "ok")
    print("all passed")
