"""CPU-only regression tests. Run from the repo root with python -B train/test_v19.py."""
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
import model
import v18
import v19
import v19_data as data
import v19_dev as dev

torch.set_num_threads(2)
torch.manual_seed(19)
rng = np.random.default_rng(19)
gen = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/Release/gen_data.exe")


def rejected(fn, *args):
    try:
        fn(*args)
    except (ValueError, SystemExit):
        return
    raise AssertionError(f"{fn.__name__} accepted bad input")


# 1. The shorter label should lower the score, including exactly at the gap. Censored,
# sub-gap and tied pairs have no gradient. The soft target's optimum is log(3).
shift = torch.zeros(3, 4, requires_grad=True)
t = torch.tensor([[10., 18., 14., np.nan], [18., 10., 10., np.nan], [2., 4., 6., 8.]])
loss = v19.preference(shift, t, 8)
loss.backward()
assert np.isclose(loss.item(), np.log(2))
assert torch.allclose(shift.grad, torch.tensor([[.125, -.125, 0., 0.], [-.125, .0625, .0625, 0.], [0.]*4]))
assert v19.preference(shift, t, 9).item() == 0
optimum = torch.tensor([[0., np.log(3)]], requires_grad=True)
v19.preference(optimum, t[:1, :2], 8).backward()
assert optimum.grad.abs().max() < 1e-8
x = torch.randn(5, 8)
i, j = torch.triu_indices(8, 8, offset=1)
assert torch.allclose(v19.penalty(x), (x[:, i] - x[:, j]).square().mean())
assert torch.allclose(v19.penalty(x), v19.penalty(x + torch.randn(5, 1)))
print("1. sign, soft target, censoring, per-record weights and pair penalty: ok")

# 2. Verify actual exposure, including both complementary halves, at both scales.
for count, steps in [(720, 540), (4320, 3240)]:
    seen = np.zeros((3, count, 8), int)
    for step, (n, rows, cols) in enumerate(v19.batches(dict.fromkeys(dev.LARGE, count), rng), 1):
        assert len(set(rows.ravel())) == 16 and (np.diff(np.sort(cols), axis=1) > 0).all()
        seen[n-8, rows, cols] += 1
        if step == steps // 2:
            assert (seen == 1).all()
    assert step == steps and (seen == 2).all()
print("2. balanced sizes, unique rows, four visits and two exposures: ok")

# 3. The holdout disappears before scores are computed. Exercise the entire backward
# pass on synthetic tensors with the optimizer step disabled. No model training.
net = model.ExcessNet(ch=8, blocks=2).eval()
cells = np.stack([rng.permutation(9) for _ in range(24*8)]).astype(np.uint8).reshape(24, 8, 9)
ids = np.repeat([0, 1, 2], 8)
t = np.tile(np.arange(0, 64, 8), (24, 1)).astype(float)
t[0, 0] = np.nan
sets = {3: (cells, t, ids, 8)}
train = v19.training_sets(net, sets)
cells[ids == 1] = 0
t[ids == 1] = np.nan
for a, b in zip(train[3], v19.training_sets(net, sets)[3]):
    assert np.array_equal(a, b, equal_nan=True)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "life.npz"
    np.savez(path, n=3, board=ids, W=1000, teacher="life", cells=cells)
    life = v19.anchors(path, 3, count=16)
    assert (life.sum(2) == 36).all()
    ck = Path(tmp) / "toy.pt"
    with mock.patch.object(torch.optim.Adam, "step", autospec=True) as step, redirect_stdout(io.StringIO()):
        v19.fit(net, sets, {3: life}, ck)
        assert step.call_count == 4
    assert np.array_equal(v18.scores(model.load(ck), life, 3), v18.scores(net, life, 3))
    for name, p in net.named_parameters():
        expected = name.startswith(("blocks.1.", "head."))
        assert p.requires_grad == expected and (p.grad is not None) == expected
        if expected:
            assert p.grad.isfinite().all()
    assert net.blocks[-1].c2.weight.grad.abs().sum() > 0 and net.head.weight.grad.abs().sum() > 0
    params = v19.unfreeze(net)
    initial = [p.detach().clone() for p in params]
    ref = v18.scores(net, life, 3)
    with torch.no_grad():
        net.head.weight.add_(10.)
    fraction = v19.bound(net, params, initial, train, {3: (life, ref)})
    assert 0 < fraction < 1
    assert v18.rms_ratio(v18.scores(net, life, 3) - ref, ref, np.zeros_like(ref)) <= v19.LIMIT
    c, y, h = train[3]
    assert v18.rms_ratio(v18.scores(net, c, 3) - h, h, y) <= v19.LIMIT
print("3. whole-start split, frozen tensors, gradients, global backoff and model.load: ok")

# 4. Multiple boards, gaps between recorded depths and different per-board counts.
d = data.depths(np.array([300., 600.]))
assert (d == [[32, 64, 96, 128, 160, 192, 224, 256], [64, 128, 192, 256, 320, 400, 464, 528]]).all()
rejected(data.depths, np.array([10.]))
rejected(data.depths, np.array([np.nan]))
tops = [None] * d.max()
for depth in np.unique(d):
    bid = torch.tensor([0]*17 + [1]*9)
    rows = torch.stack([bid, torch.full_like(bid, depth//16), torch.arange(len(bid)), bid], 1)
    tops[depth-1] = (bid, rows)
picked = data.sample(tops, d, 2, 100)
assert np.array_equal(picked, data.sample(tops, d, 2, 100))
assert (picked[..., 0] == np.arange(2)[:, None, None]).all()
assert (picked[..., 1] == d[:, :, None] // 16).all()
assert (np.diff(np.sort(picked[..., 2]), axis=2) > 0).all()
print("4. layer offsets, board-local sampling, depth spacing and distinct positions: ok")

# 5. Old/pass-through artifacts cannot authorize a full job. The dev sets cannot
# include pilot starts. Check the full gate at both widths with synthetic arrays.
with tempfile.TemporaryDirectory() as tmp:
    marker = Path(tmp) / "pass.json"
    rejected(dev.require_pass, marker)
    marker.write_text("{}")
    rejected(dev.require_pass, marker)
    with mock.patch.object(dev, "pilot_files", return_value={"fixture": "old"}):
        marker.write_text(json.dumps(dev.pilot_files()))
        dev.require_pass(marker)
    with mock.patch.object(dev, "pilot_files", return_value={"fixture": "changed"}):
        rejected(dev.require_pass, marker)
used = set()
dev.exclude(used, [[1, 2, 0, 3]], 2, 1)
rejected(dev.exclude, used, [[1, 2, 0, 3]], 2, 1)
rejected(dev.exclude, used, [[1, 0, 3, 2]] * 2, 2, 2)
runs = {}
for width in (1000, 2500):
    for n in (dev.SIZES if width == 1000 else dev.LARGE):
        runs[width, n, "v16s"] = (np.full(8, 1000), 8.)
        runs[width, n, "v19"] = (np.full(8, 993 if width == 1000 else 997), 8.)
with redirect_stdout(io.StringIO()):  # synthetic gate arithmetic is not an experiment report
    assert dev.assess(runs, "v19", True)[1] and dev.assess(runs, "v19", False)[1]
    runs[2500, 9, "v19"] = (np.full(8, 998), 8.)
    assert not dev.assess(runs, "v19", False)[1]
    runs[1000, 9, "v19"] = (np.full(8, 993), 11.)
    assert not dev.assess(runs, "v19", True)[1]
    runs[1000, 9, "v19"] = (np.full(8, 1006), 8.)
    assert not dev.assess(runs, "v19", True)[1]
print("5. pilot artifacts, overlap and paired search gates: ok")

# 6. Real CPU beam, Python replay, C++ sp::verify and archive reload. Tiny boards
# use every layer and the built-in score. No real checkpoints or training data.
if gen.is_file():
    starts = np.array([[8, 6, 7, 2, 5, 4, 3, 0, 1], [6, 4, 7, 8, 5, 0, 3, 2, 1]], np.uint8)
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(data, "EVERY", 1):
        path = Path(tmp) / "out.npz"
        search = bg.Searcher(3, "cpu", heuristic="md2", K=12)
        with mock.patch.object(bg, "Searcher", return_value=search):
            data.collect(path, starts, 100, 3, None, "cpu", gen)
        c, y, ids = data.read(path, starts, 100, 3, gen)
        assert np.array_equal(ids, np.repeat([100, 101], 8))
        direct = data.solve(search, c.reshape(-1, 9), 32)
        for pos, sol, label in zip(c.reshape(-1, 9), direct, y.ravel()):
            assert (sol is None and np.isnan(label)) or (bg.replay(pos, 3, sol) and len(sol) == label)
        rejected(data.read, path, starts[::-1], 100, 3, gen)
        with np.load(path) as z:
            payload = dict(z)
        payload["solution"][2] = b""
        np.savez(path, **payload)
        assert np.isnan(data.read(path, starts, 100, 3, gen)[1][0, 2])
        payload["solution"][2] = b"R"
        np.savez(path, **payload)
        rejected(data.read, path, starts, 100, 3, gen)
        payload["cells"][0, 0, 1] = payload["cells"][0, 0, 0]
        np.savez(path, **payload)
        rejected(data.read, path, starts, 100, 3, gen)
        p = np.array([[1, 2, 3, 4, 5, 6, 7, 0, 8]], np.uint8)
        with mock.patch.object(data, "replay", return_value=True):
            rejected(data.verified_lengths, p, ["R"], 3, gen)  # skipped by C++ only
        # Also check the complete SPD1 paths, including every intermediate position.
        boards = Path(tmp) / "boards.txt"
        paths = Path(tmp) / "paths.csv"
        binary = Path(tmp) / "paths.bin"
        boards.write_text("8 6 7/2 5 4/3 0 1\n6 4 7/8 5 0/3 2 1\n")
        paths.write_bytes(b"id,solution\n" + b"".join(
            str(i).encode() + b"," + s + b"\n" for i, s in enumerate(payload["source"])))
        subprocess.run([gen, "path", boards, paths, binary], check=True)
        subprocess.run([sys.executable, "-B", "train/check_data.py", binary], check=True)
    print("6. CPU beam, both replays, archived paths and invalid inputs: ok")

    # 7. Use the real start plan. Stub expensive collection and optimization to check
    # the extension loads the previous 100 and collects only the new 500 per size.
    def records(path, starts, first, n, generator):
        ids = np.repeat(np.arange(len(starts)) + first, 8)
        return ids[:, None], ids[:, None], ids

    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(dev, "ROOT", Path(tmp)), \
            mock.patch.object(dev, "old_starts", side_effect=set), mock.patch.object(dev, "MODELS", Path(tmp)):
        for stage in ("pilot", "full"):
            dest = dev.ROOT / stage
            dest.mkdir()
            dev.generate(dest, stage == "pilot", gen)
        with mock.patch.object(model, "load", return_value=mock.Mock(cfg={"ch": 32, "blocks": 8})) as load, \
                mock.patch.object(v19, "anchors"), mock.patch.object(data, "collect") as collect, \
                mock.patch.object(data, "read", side_effect=records), mock.patch.object(v19, "fit") as fit:
            dev.prepare(dest, False, "v19", "cpu", gen)
            load.assert_called_once_with(Path(tmp) / "v16s.pt", "cpu")
            assert [(len(c.args[1]), c.args[2]) for c in collect.call_args_list] == [(500, 100)] * 3
            for n, (_, _, ids, gap) in fit.call_args.args[1].items():
                assert np.array_equal(ids, np.repeat(np.arange(600), 8)) and gap == v18.GAPS[n]
    print("7. real board generation, pilot reuse, global IDs and restart from v16s: ok")
else:
    print("6-7. gen_data not built, pass its path to exercise both replays and stage assembly")
print("all passed")
