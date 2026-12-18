"""CPU checks for v32_dev.py (per-size widths at equal time) and beam_gpu.py --warmup. Run with python train/test_v32.py.

No GPU search runs in parts 1-3: the generator, beam_gpu.py and the replay check are replaced by fakes with a simple
clock. Part 4 runs beam_gpu.py on the CPU with a small random QNet.
1. Widths: first guesses, next width, the fit loop (taken at once, cut, widened, four tries, the widest within 1.00x,
   no width fits -> stop), commands (reference plain FAST, arm prefilter 1.2 head tuned chunk 4096, --warmup both,
   even batches, seeds and board counts), fit.json, reuse by stamp.
2. Confirm: seeds, the fitted widths per size, every part of both rules (mean, interval, worst size, time per size,
   summed time), unsolved boards, result.json.
3. Stops: no fit, changed checkpoint, shared boards, too many unsolved boards.
4. beam_gpu.py --warmup: the same solutions as without, a header line for the warm-up, plain and prefiltered.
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
import v32_dev as dv  # noqa: E402

calls, hashes, delta, speed, unsolved, same_as = [], {}, {}, {}, {}, [None]


def fake_run(cmd, check=True, timeout=None):
    cmd = [str(c) for c in cmd]
    if cmd[1] == "boards":
        n, count, seed, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
        calls.append(("boards", n, count, seed))
        rng = np.random.default_rng(same_as[0] * 10**11 + n * 10**9 if same_as[0] else seed)
        rows = [rng.permutation(n * n) for _ in range(count)]
        out.write_text("\n".join("/".join(" ".join(map(str, r[i * n:(i + 1) * n])) for i in range(n)) for r in rows) + "\n")
        return
    assert cmd[1] == "train/beam_gpu.py" and "--amp" in cmd and "--warmup" in cmd
    assert all(cmd[cmd.index(k) + 1] == v for k, v in (("--blend", "0"), ("--K", "12"), ("--retry", "0")))
    net, W = Path(cmd[cmd.index("--model") + 1]).stem, int(cmd[cmd.index("--W") + 1])
    arm = net == "v28h"
    if arm:
        assert cmd[cmd.index("--prefilter") + 1] == "1.2" and cmd[cmd.index("--proxy") + 1] == "head"
        assert "--tuned" in cmd and cmd[cmd.index("--chunk") + 1] == "4096"
    else:
        assert net == "v28_joint" and not any(x in cmd for x in ("--prefilter", "--tuned", "--chunk"))
    calls.append(("beam", Path(cmd[3]).stem, net, W, int(cmd[cmd.index("--batch") + 1])))
    Path(cmd[3]).write_text("x")


def fake_partial(path, boards, n, generator, board_file):
    """Reference: 1000 moves, 1 s per board per 1000 of width. Arm: speed[n] (default item 40's ratio / 1.75) seconds
    per board per 1000 of width, 1000 + delta[(L or width or size)] moves; unsolved[(stem)] boards -1."""
    kind, rest = path.stem.split("_w")
    W = int(rest.split("_")[0])
    if kind == "ref":
        s, L = W / 1000, np.full(len(boards), 1000.0)
    else:
        s = speed.get(n, dv.ITEM40[n] / 1.75) * W / 1000
        d = delta.get((W, n), delta.get(n, delta.get("all", 0)))
        L = np.full(len(boards), 1000.0) + d
    L[list(unsolved.get(path.stem, ()))] = -1
    return L, np.full(len(boards), s)


real_run = subprocess.run
dv.subprocess.run = fake_run
dv.v27.verified_partial = fake_partial
dv.g.fingerprint = lambda name: hashes[name]


def run(tmp, stage):
    calls.clear()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            dv.main([stage, "--root", str(tmp), "--device", "cpu", "--fit-boards", "6", "--confirm-boards", "8"])
        return "ok", buf.getvalue()
    except SystemExit as e:
        return str(e.code), buf.getvalue()


def beams(kind=None):
    return [c for c in calls if c[0] == "beam" and (kind is None or c[1].startswith(kind))]


NO = "No pass. Keep the search as it is (W=1750 / 4400 at every size)."
try:
    # 1. widths
    assert [dv.round50(1000 * dv.GUESS[n]) for n in dv.SIZES] == [1350, 1550, 2050, 2200, 3150, 3350]
    assert [dv.round50(2500 * dv.GUESS[n]) for n in dv.SIZES] == [3400, 3850, 5100, 5550, 7850, 8350]
    assert dv.next_width(1350, 1.02) == 1250 and dv.next_width(1350, 0.90) == 1450 and dv.next_width(1000, 0.969) == 1050
    assert dv.next_width(1000, 0.971) == 950
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hashes.update(v28_joint="h0", v28h="h1")
        code, text = run(tmp, "fit")
        assert code == "ok" and "fit done" in text, (code, text[-600:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 6, 78 * 10**11 + n * 10**9) for n in dv.SIZES]
        fitj = json.loads((tmp / "fit" / "fit.json").read_text())
        # the guesses aim at 0.97x and the fake clock is exactly item 40's: every first width is taken
        assert fitj["widths"]["1000"] == {str(n): w for n, w in zip(dv.SIZES, [1350, 1550, 2050, 2200, 3150, 3350])}, fitj
        assert fitj["v28_joint"] == "h0" and fitj["v28h"] == "h1" and len(beams("arm")) == 12 and len(beams("ref")) == 12
        assert all(c[4] == dv.even_batch(6, c[3], 1.2 if c[2] == "v28h" else 0.0) for c in beams())
        speed.update({5: 1.255 / 1.75 * 1.08, 10: 0.508 / 1.75 * 0.85})     # 5x5 8% slower, 10x10 15% faster than guessed
        code, text = run(tmp, "fit")
        w = json.loads((tmp / "fit" / "fit.json").read_text())["widths"]
        tried = json.loads((tmp / "fit" / "tried.json").read_text())
        assert w["1000"]["5"] == 1250 and list(tried["1000"]["5"]) == ["1350", "1250"]                 # cut once
        assert w["1000"]["10"] == 3900 and list(tried["1000"]["10"]) == ["3350", "3900"]              # widened once
        assert "L=1000 5x5: width 1350, time 1.046x" in text and "reusing" in text
        speed[6] = 1.105 / 1.75 * 1.2                             # 1550 -> 1.165x -> 1250 -> 0.94x+: the widest within 1.00x
        code, text = run(tmp, "fit")
        t6 = json.loads((tmp / "fit" / "tried.json").read_text())["1000"]["6"]
        assert json.loads((tmp / "fit" / "fit.json").read_text())["widths"]["1000"]["6"] == max(int(x) for x, t in t6.items() if t <= 1.0)
        speed[6] = 1.105 / 1.75 * 50                              # nothing fits in four tries
        code, text = run(tmp, "fit")
        assert code.startswith("No width within 1x of the reference's time at 6x6, L=1000") and json.loads((tmp / "fit" / "fit.json").read_text()) == {}
        speed.clear()
        assert run(tmp, "fit")[0] == "ok"
        print("1. widths: guesses, next width, the fit (taken, cut, widened, widest within 1.00x, no fit), commands, "
              "seeds, fit.json, reuse: ok")

        # 2. confirm. Item 40's clock: every size at 0.97x; arm 0.4% shorter everywhere by default
        delta["all"] = -4
        code, text = run(tmp, "confirm")
        assert code == "ok" and "confirm pass: per-size widths L=1000: 1350 / 1550 / 2050 / 2200 / 3150 / 3350" in text, (code, text[-700:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 8, 79 * 10**11 + n * 10**9) for n in dv.SIZES]
        res = json.loads((tmp / "confirm" / "result.json").read_text())
        assert res["1000"]["change"] == -0.4 and res["2500"]["passed"] and 0.95 <= res["1000"]["time"] <= 1.0
        assert all(0.94 <= x <= 1.0 for x in res["1000"]["time_per_size"]) and "time per size " in text
        delta["all"] = -3.4                                       # -0.34%: under the L=1000 bar
        assert run(tmp, "confirm")[0] == NO
        delta.clear()
        delta.update({"all": -5, 7: 11})                          # mean -0.23% with one size +1.1%
        assert run(tmp, "confirm")[0] == NO
        delta.clear()
        delta.update({"all": -5, 7: 2})                           # +0.2% at 7x7: fails L=1000 (0.10), passes L=2500 (0.25)
        code, text = run(tmp, "confirm")
        assert code == NO and "L=1000: misses" in text and "L=2500: meets" in text
        delta.clear()
        delta["all"] = -5
        speed[8] = 0.768 / 1.75 * 1.10                            # 8x8 takes about 1.06x on the confirm boards: too slow
        code, text = run(tmp, "confirm")
        assert code == NO and json.loads((tmp / "confirm" / "result.json").read_text())["1000"]["time_per_size"][3] > 1.05
        speed.clear()

        def noisy(path, boards, n, generator, board_file):     # mean -0.4% but one board decides at every size
            L, s = fake_partial(path, boards, n, generator, board_file)
            if path.stem.startswith("arm") and int(path.stem.split("_w")[1].split("_")[0]) < 4000:
                k = len(boards)
                L = np.full(k, 1000.0) + np.r_[-4 * k - 30 * (k - 1), np.full(k - 1, 30)]
            return L, s
        dv.v27.verified_partial = noisy
        code, text = run(tmp, "confirm")
        assert code == NO and "L=1000: misses" in text
        dv.v27.verified_partial = fake_partial
        unsolved["ref_w1000_9"] = [1, 2]
        code, text = run(tmp, "confirm")
        assert code == "ok" and "L=1000 9x9: 6/8 boards used (board 1: unsolved by reference; board 2: unsolved by reference)" in text
        unsolved["arm_w3150_9"] = [5]
        assert run(tmp, "confirm")[0] == "More than 2 unsolved boards at 9x9, L=1000. Stop without a result."
        unsolved.clear()
        print("2. confirm: seeds, fitted widths, mean, interval, worst size, time per size, unsolved boards, result.json: ok")

        # 3. stops
        hashes["v28h"] = "changed"
        assert run(tmp, "confirm")[0] == "Checkpoint changed since the fit. Stop."
        hashes["v28h"] = "h1"
        same_as[0] = 78
        assert run(tmp, "confirm")[0] == "confirm shares a board with fit at 5x5"
        same_as[0] = None
    with tempfile.TemporaryDirectory() as tmp:
        assert run(Path(tmp), "confirm")[0].startswith("No fit.")
    print("3. stops: no fit, changed checkpoint, shared boards: ok")
finally:
    subprocess.run = real_run

# 4. beam_gpu.py --warmup on the CPU
rng = np.random.default_rng(3)


def walk(n, steps):
    b, z = list(range(1, n * n)) + [0], n * n - 1
    for _ in range(steps):
        k = int(rng.integers(4))
        rr, cc = z // n + bg.DR[k], z % n + bg.DC[k]
        if 0 <= rr < n and 0 <= cc < n:
            b[z], b[rr * n + cc], z = b[rr * n + cc], 0, rr * n + cc
    return b


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    torch.manual_seed(0)
    q = model.QNet(ch=8, blocks=2, q=16, qr=1, qtaps=(1, 2), qraw=2)
    torch.nn.init.normal_(q.q3.weight, std=0.3)
    torch.save({"cfg": q.cfg, "state": q.state_dict()}, tmp / "q.pt")
    n = 4
    boards = [walk(n, 60) for _ in range(4)]
    (tmp / "b.txt").write_text("\n".join("/".join(" ".join(map(str, x[i * n:(i + 1) * n])) for i in range(n)) for x in boards) + "\n")

    def cli(out, *extra):
        r = real_run([sys.executable, str(HERE / "beam_gpu.py"), str(tmp / "b.txt"), str(tmp / out), "--model", str(tmp / "q.pt"),
                      "--W", "40", "--K", "6", "--retry", "0", "--device", "cpu", "--chunk", "256", "--batch", "2", *extra],
                     capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        rows = list(csv.DictReader(open(tmp / out)))
        assert len(rows) == 4 and all(x["valid"] == "1" and bg.replay(boards[int(x["id"])], n, x["solution"]) for x in rows)
        return r.stdout, [x["solution"] for x in rows]

    for extra in ((), ("--prefilter", "1.2", "--proxy", "head")):
        o0, s0 = cli("a.csv", *extra)
        o1, s1 = cli("b.csv", "--warmup", *extra)
        assert s0 == s1 and "warm-up" not in o0 and "warm-up (board 0 at W=40, not timed, discarded)" in o1
print("4. beam_gpu.py --warmup: same solutions, plain and prefiltered: ok")
print("all passed")
