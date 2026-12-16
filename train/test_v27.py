"""CPU checks for v27_dev.py (the equal-time gate of item 33). Run with python train/test_v27.py. A few seconds.

No search runs: the generator, beam_gpu.py and the replay check are replaced by fakes with a simple clock (seconds grow
with the width; a prefiltered search costs a share of a plain one). What is checked: seeds and board counts of the two
stages, which commands run (plain reference, `--prefilter A --proxy head` arms, even batches), how the pilot fits each
arm's width by time alone (first guess, the proportional cut, giving up), arms.json and choice.json, every part of the
pilot and full rules (mean of sizes, worst size, interval, second width, time), the winner, the widths of the full
stage, reuse by stamp, and every stop.
"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v27_dev as dv  # noqa: E402

calls, hashes, delta, power, extra_time, same_as = [], {}, {}, {}, {}, [None]


def alpha_of(tag):
    return float(tag.split("_")[0][1:]) if tag.startswith("a") and tag[1].isdigit() else 0.0


def fake_run(cmd, check=True, timeout=None):
    cmd = [str(c) for c in cmd]
    if cmd[1] == "boards":                      # generator boards N COUNT SEED OUT
        n, count, seed, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
        calls.append(("boards", n, count, seed))
        rng = np.random.default_rng(same_as[0] * 10**11 + n * 10**9 if same_as[0] else seed)
        rows = [rng.permutation(n * n) for _ in range(count)]
        out.write_text("\n".join("/".join(" ".join(map(str, r[i * n:(i + 1) * n])) for i in range(n)) for r in rows) + "\n")
    else:                                       # python train/beam_gpu.py BOARDS OUT --model CKPT ... --W w [--prefilter a --proxy head]
        assert cmd[1].endswith("beam_gpu.py") and cmd[cmd.index("--retry") + 1] == "0" and "--amp" in cmd
        a = float(cmd[cmd.index("--prefilter") + 1]) if "--prefilter" in cmd else 0.0
        assert ("--proxy" in cmd) == (a > 0) and (a == 0 or cmd[cmd.index("--proxy") + 1] == "head")
        calls.append(("beam", Path(cmd[cmd.index("--model") + 1]).stem, int(cmd[cmd.index("--W") + 1]), a, int(cmd[cmd.index("--batch") + 1])))
        Path(cmd[3]).write_text("x")


def fake_verified(path, boards, n, generator):
    """1000 moves per board + delta[tag] (a number or {label: number}); seconds: 10 per board per 1000 of width for a plain
    search, times (alpha / 2.7 + 0.08) for a prefiltered one, times (width / 1000) ** (power - 1), plus extra_time."""
    tag, rest = path.stem.rsplit("_w", 1)
    width = int(rest.split("_")[0])
    a = alpha_of(tag)
    d = delta.get(tag, 0)
    if isinstance(d, dict):
        d = d.get(width, d.get(n, 0))
    cost = 1.0 if a == 0 else a / 2.7 + 0.08
    secs = 10.0 * len(boards) * cost * (width / 1000) ** power.get(tag, 1.0) * extra_time.get(tag, 1.0)
    return np.full(len(boards), 1000) + d, secs


real_run = subprocess.run
dv.subprocess.run = fake_run
dv.g.verified = fake_verified  # noqa: the default verifier
unsolved = {}                                   # (tag, width, n) -> board ids left unsolved


def fake_partial(path, boards, n, generator, board_file):
    """The full stage's verifier: per-board seconds, -1 for an unsolved board."""
    L, secs = dv.g.verified(path, boards, n, generator)
    tag, rest = path.stem.rsplit("_w", 1)
    L = np.array(L, dtype=float)
    L[list(unsolved.get((tag, int(rest.split("_")[0]), n), ()))] = -1
    return L, np.full(len(boards), secs / len(boards))


real_partial = dv.verified_partial
dv.verified_partial = fake_partial
dv.g.fingerprint = lambda name: hashes[name]


def run(tmp, stage, extra=()):
    calls.clear()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            dv.main([stage, "--net", "q", "--reference", "ref", "--root", str(tmp), "--device", "cpu", "--pilot-boards", "6",
                     "--full-boards", "8", *extra])
        return "ok", buf.getvalue()
    except SystemExit as e:
        return str(e.code), buf.getvalue()


def beams():
    return [c for c in calls if c[0] == "beam"]


try:
    assert dv.widen(1000, 1.4947) == 1500 and dv.widen(2500, 1.5) == 3750 and dv.widen(2500, 1.15) == 2900 and dv.widen(10, 0.1) == 50
    # even batches: the auto size (300k positions per layer: 3 per kept position plain, A with the prefilter), spread evenly
    assert dv.even_batch(100, 1000, 0) == 100 and dv.even_batch(120, 1000, 0) == 60 and dv.even_batch(120, 2500, 0) == 40
    assert dv.even_batch(120, 2000, 1.2) == 120 and dv.even_batch(120, 5000, 1.2) == 40 and dv.even_batch(100, 2400, 1) == 100
    assert dv.even_batch(7, 10**7, 1) == 1
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hashes.update(ref="h0", q="h1")
        # 1. pilot, widths. Equal-width time of an arm = A / 2.7 + 0.08 of the reference's.
        #    a2: 0.8207 -> first guess 0.95 / 0.8207 -> 1150, time 0.944: taken. a1.5: 0.6356 -> 1500, 0.953: taken.
        #    a1.25 costs width ** 1.2: guess 1750 is 1.063x -> cut in proportion to 1550 (0.919x): taken at the second try.
        #    Moves: a1.5 0.4% shorter everywhere, a2 0.1%, a1.25 1.1% shorter but 2% longer at 7x7; at equal width +0.1%.
        power.update({"a1.25": 1.2})
        delta.update({"a1.5": -4, "a2": -1, "a1.25": {n: (20 if n == 7 else -11) for n in range(5, 11)},
                      "a1.25_eq": 1, "a1.5_eq": 1, "a2_eq": 1})
        code, text = run(tmp, "pilot", ("--alphas", "2,1.25,1.5"))
        assert code == "ok" and "pilot pass: a1.5" in text, (code, text[-700:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 6, 68 * 10**11 + n * 10**9) for n in range(5, 11)]
        ran = {}
        for _, model, width, a, batch in beams():
            ran.setdefault((model, a), []).append(width)
            assert batch == 6
        assert ran[("ref", 0.0)] == [1000] * 6
        assert sorted(set(ran[("q", 1.25)])) == [1000, 1550, 1750] and sorted(set(ran[("q", 1.5)])) == [1000, 1500]
        assert sorted(set(ran[("q", 2.0)])) == [1000, 1150]
        arms = json.loads((tmp / "pilot" / "arms.json").read_text())
        assert list(arms) == ["a1.25", "a1.5", "a2"] and [arms[k]["width"] for k in arms] == [1550, 1500, 1150]
        assert abs(arms["a1.5"]["time"] - 0.9533) < 1e-3 and abs(arms["a1.5"]["equal_width_time"] - 0.6356) < 1e-3
        assert arms["a1.5"]["equal_width_change"] == 0.1 and arms["a1.5"]["change"] == -0.4 and arms["a1.25"]["mult"] == 1.55
        assert "a1.5: meets the pilot rule" in text and "a2: misses the pilot rule" in text and "a1.25: misses the pilot rule" in text
        assert "a1.25: width 1750, time 1.063x" in text and "a1.25: width 1550, time 0.919x" in text
        assert text.count("report only: ") == 3
        ch = json.loads((tmp / "pilot" / "choice.json").read_text())
        assert ch == {"winner": "a1.5", "reference": "ref", "net": "q", "arm": arms["a1.5"], "ref": "h0", "q": "h1"}
        code, text = run(tmp, "pilot", ("--alphas", "2,1.25,1.5"))
        assert code == "ok" and not beams() and text.count("reusing") == 48          # 6 sizes x (ref + 3 equal-width + 4 widths)
        extra_time["a1.5"] = 100.0                              # nothing fits: 1500 is 95x, the cut goes to 0
        code, text = run(tmp, "pilot", ("--alphas", "1.5",))
        assert code == "No pass. Keep the plain beam with ref." and "a1.5: no width within 0.97x" in text
        assert json.loads((tmp / "pilot" / "choice.json").read_text()) == {}
        extra_time["a1.5"] = 1.06                               # 1500 is 1.011x -> cut to 1400 (0.943x): the third width is not needed
        code, text = run(tmp, "pilot", ("--alphas", "1.5",))
        assert code == "ok" and "a1.5: width 1400, time 0.943x" in text and json.loads((tmp / "pilot" / "arms.json").read_text())["a1.5"]["width"] == 1400
        extra_time.clear()
        delta["a1.5"] = -1.9                                    # -0.19%: under the -0.20% bar
        assert run(tmp, "pilot", ("--alphas", "1.5,2"))[0] == "No pass. Keep the plain beam with ref."
        delta["a1.5"] = -4
        delta["a2"] = -7                                        # now a2 passes too and has the lower mean
        code, text = run(tmp, "pilot", ("--alphas", "1.5,2"))
        assert code == "ok" and "pilot pass: a2" in text
        delta["a2"] = -1
        assert "pilot pass: a1.5" in run(tmp, "pilot", ("--alphas", "2,1.25,1.5"))[1]
        assert run(tmp, "pilot", ("--alphas", "0.9",))[0].startswith("--alphas") and run(tmp, "pilot", ("--alphas", "2,2"))[0].startswith("--alphas")
        assert "pilot pass: a1.5" in run(tmp, "pilot", ("--alphas", "2,1.25,1.5"))[1]
        print("1. pilot: seeds, plain reference and prefiltered arms, width by time (guess, cut, giving up), rule, winner, reuse: ok")

        # 2. full: reference at 1000 and 2500, the winner at 1500 and 3750.
        delta["a1.5"] = {1500: -4, 3750: -2}
        code, text = run(tmp, "full")
        assert code == "ok" and "full pass: a1.5 (prefilter 1.5, 1.50x the width)" in text, (code, text[-600:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 8, 69 * 10**11 + n * 10**9) for n in range(5, 11)]
        assert sorted({(c[1], c[2], c[3]) for c in beams()}) == [("q", 1500, 1.5), ("q", 3750, 1.5), ("ref", 1000, 0.0), ("ref", 2500, 0.0)]
        for d, why in (({1500: -2.4, 3750: -2}, "W=1000 mean above -0.25%"), ({1500: -4, 3750: -0.9}, "W=2500 mean above -0.10%")):
            delta["a1.5"] = d
            assert run(tmp, "full")[0] == "No pass. Keep the plain beam with ref.", why
        delta["a1.5"] = {1500: -4, 3750: -2}
        extra_time["a1.5"] = 1.07                               # 0.953 * 1.07 = 1.020x: inside the 3%
        assert run(tmp, "full")[0] == "ok"
        extra_time["a1.5"] = 1.09                               # 1.039x: too slow
        assert run(tmp, "full")[0] == "No pass. Keep the plain beam with ref."
        extra_time.clear()

        def noisy(count):                                       # mean -0.4% but one board decides: the interval reaches zero
            return np.r_[-4 * count - 30 * (count - 1), np.full(count - 1, 30)]

        def with_noise(path, boards, n, generator):
            L, s = fake_verified(path, boards, n, generator)
            return (np.full(len(boards), 1000) + noisy(len(boards)), s) if path.stem.startswith("a1.5_w1500") else (L, s)
        dv.g.verified = with_noise
        code, text = run(tmp, "full")
        assert code == "No pass. Keep the plain beam with ref." and "-0.400%" in text, (code, text[-500:])
        dv.g.verified = fake_verified
        # unsolved boards (added Dec 16): dropped from both sides at that size and width, in moves and seconds
        delta["a1.5"] = {1500: -4, 3750: -2}
        unsolved[("ref", 1000, 10)] = [3]
        unsolved[("a1.5", 3750, 6)] = [0, 5]
        code, text = run(tmp, "full")
        assert code == "ok" and "full pass: a1.5" in text, (code, text[-600:])
        assert "W=1000 10x10: 7/8 boards used (board 3: unsolved by ref)" in text, text[-900:]
        assert "W=2500 6x6: 6/8 boards used (board 0: unsolved by a1.5; board 5: unsolved by a1.5)" in text
        assert text.count("boards used") == 2 and "a1.5 vs ref W=1000 10x10: -0.400%" in text
        captured = {}
        real_drop = dv.drop_unsolved

        def spy(runs, width, names):
            real_drop(runs, width, names)
            captured.update({k: v for k, v in runs.items() if k[0] == width})
        dv.drop_unsolved = spy
        run(tmp, "full")
        dv.drop_unsolved = real_drop
        assert len(captured[1000, 10, "ref"][0]) == 7 and len(captured[1000, 10, "a1.5"][0]) == 7
        assert abs(captured[1000, 10, "ref"][1] - 7 * 10.0) < 1e-9          # seconds of the 7 kept boards only
        assert len(captured[1000, 9, "ref"][0]) == 8
        unsolved[("a1.5", 1500, 7)] = [1, 2, 4]                               # three at one size: stop
        code, text = run(tmp, "full")
        assert code == "More than 2 unsolved boards at 7x7, W=1000. Stop without a result.", code
        unsolved.clear()
        # the verifier itself, on a real CSV (the C++ check is replaced)
        with tempfile.TemporaryDirectory() as t2:
            t2 = Path(t2)
            b0, b1 = [1, 2, 3, 4, 5, 6, 7, 0, 8], [1, 2, 3, 4, 5, 6, 0, 7, 8]
            f = t2 / "x_w10_3.csv"
            f.write_text("id,solution,valid,seconds\n0,L,1,0.5\n1,,0,2.0\n")
            real_run, real_read = dv.subprocess.run, dv.g.read_spd1
            dv.subprocess.run = lambda cmd, check=True: None
            dv.g.read_spd1 = lambda p: {"board": np.array([0, 0]), "label": np.array([1, 0]),
                                        "cells": np.array([b0, [1, 2, 3, 4, 5, 6, 7, 8, 0]])}
            try:
                L, secs = real_partial(f, [b0, b1], 3, "gen", t2 / "dev_3.txt")
                assert L.tolist() == [1, -1] and secs.tolist() == [0.5, 2.0]
                dv.g.read_spd1 = lambda p: {"board": np.array([0, 1]), "label": np.array([1, 2]), "cells": np.array([b0, b1])}
                try:
                    real_partial(f, [b0, b1], 3, "gen", t2 / "dev_3.txt")
                    raise AssertionError("accepted")
                except ValueError as e:
                    assert "disagrees" in str(e)
                f.write_text("id,solution,valid,seconds\n0,L,1,0.5\n")
                try:
                    real_partial(f, [b0, b1], 3, "gen", t2 / "dev_3.txt")
                    raise AssertionError("accepted")
                except ValueError as e:
                    assert "missing rows" in str(e)
            finally:
                dv.subprocess.run, dv.g.read_spd1 = real_run, real_read
        print("2. full: seeds, the winner's two widths, both means, the interval, time <= 1.03x, unsolved boards dropped "
              "from both sides (moves and seconds), more than 2 stops, the verifier: ok")

        # 3. stops
        hashes["q"] = "changed"
        assert run(tmp, "full")[0] == "Checkpoint changed since pilot. Stop."
        hashes["q"] = "h1"
        same_as[0] = 68
        assert run(tmp, "full")[0] == "full shares a board with pilot at 5x5"
        same_as[0] = None
        (tmp / "pilot" / "choice.json").write_text("{}")
        assert run(tmp, "full")[0] == "No pilot pass. Stop."
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        assert run(tmp, "full")[0] == "No pilot pass. Stop."
        try:
            dv.main(["pilot", "--net", "ref", "--reference", "ref", "--root", str(tmp), "--device", "cpu"])
            raise AssertionError("accepted")
        except SystemExit as e:
            assert "must differ" in str(e.code)
    print("3. stops (changed checkpoint, shared boards, no pilot pass, net = reference): ok")
finally:
    subprocess.run = real_run
print("all passed")
