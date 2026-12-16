"""CPU checks for v29_dev.py (the equal-time gate of the fast search). Run with python train/test_v29.py. A few seconds.

No search runs: the generator, beam_gpu.py and the replay check are replaced by fakes with a simple clock (seconds grow
with the width; `--tuned --chunk 4096` and the prefilter each cost a share of a plain search). What is checked: seeds and
board counts, which commands run (the reference plain and untuned, every arm tuned with chunk 4096, the right network and
prefilter per arm, even batches), how a width is fitted by time alone (first guess, widening, cutting, three tries, the
widest that fits, the cap), unsolved boards in both stages, arms.json / choice.json / result.json, every part of both
rules, the full stage's second width, reuse by stamp, every stop, and beam_gpu.py's --tuned switch.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v29_dev as dv  # noqa: E402

calls, hashes, delta, power, time_at, unsolved, how, same_as = [], {}, {}, {}, {}, {}, {}, [None]
TUNED_COST = 0.65


def fake_run(cmd, check=True, timeout=None):
    cmd = [str(c) for c in cmd]
    if cmd[1] == "boards":                      # generator boards N COUNT SEED OUT
        n, count, seed, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
        calls.append(("boards", n, count, seed))
        rng = np.random.default_rng(same_as[0] * 10**11 + n * 10**9 if same_as[0] else seed)
        rows = [rng.permutation(n * n) for _ in range(count)]
        out.write_text("\n".join("/".join(" ".join(map(str, r[i * n:(i + 1) * n])) for i in range(n)) for r in rows) + "\n")
    else:
        assert cmd[1].endswith("beam_gpu.py") and cmd[cmd.index("--retry") + 1] == "0" and "--amp" in cmd
        assert cmd[cmd.index("--blend") + 1] == "0" and cmd[cmd.index("--K") + 1] == "12"
        a = float(cmd[cmd.index("--prefilter") + 1]) if "--prefilter" in cmd else 0.0
        assert ("--proxy" in cmd) == (a > 0) and (a == 0 or cmd[cmd.index("--proxy") + 1] == "head")
        tuned = "--tuned" in cmd
        assert ("--chunk" in cmd) == tuned and (not tuned or cmd[cmd.index("--chunk") + 1] == "4096")
        model, width = Path(cmd[cmd.index("--model") + 1]).stem, int(cmd[cmd.index("--W") + 1])
        calls.append(("beam", Path(cmd[3]).stem, model, width, a, tuned, int(cmd[cmd.index("--batch") + 1])))
        how[Path(cmd[3]).name] = (a, tuned)
        Path(cmd[3]).write_text("x")


def fake_partial(path, boards, n, generator, board_file):
    """1000 moves per board + delta[tag] (a number or {width or size: number}); -1 for boards in unsolved[tag, width, n].
    Seconds per board: 10 per 1000 of width ** power[tag], x 0.65 if tuned, x (a / 2.7 + 0.08) with a prefilter; or
    time_at[tag, width] x the plain search's at width 1000."""
    tag, rest = path.stem.rsplit("_w", 1)
    width = int(rest.split("_")[0])
    a, tuned = how[path.name]
    d = delta.get(tag, 0)
    if isinstance(d, dict):
        d = d.get(width, d.get(n, 0))
    cost = (TUNED_COST if tuned else 1.0) * (a / 2.7 + 0.08 if a else 1.0) * (width / 1000) ** power.get(tag, 1.0)
    cost = time_at.get((tag, width), cost)
    L = np.full(len(boards), 1000.0) + d
    L[list(unsolved.get((tag, width, n), ()))] = -1
    return L, np.full(len(boards), 10.0 * cost)


real_run = subprocess.run
dv.subprocess.run = fake_run
dv.v27.verified_partial = fake_partial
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


def widths(tag):
    return sorted({c[3] for c in beams() if c[1].rsplit("_w", 1)[0] == tag})


NO = "No pass. Keep the search as it is (ref, plain)."
try:
    # the next width: scaled to 0.95x, down to the next 50, at least one step away
    assert dv.next_width(1450, 0.875) == 1550 and dv.next_width(1450, 1.015) == 1350 and dv.next_width(1450, 0.80) == 1700
    assert dv.next_width(1000, 0.96) == 950 and dv.next_width(1000, 0.949) == 1050 and dv.next_width(1700, 0.99) == 1600
    assert dv.next_width(50, 30.0) == 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hashes.update(ref="h0", q="h1")
        # 1. pilot. Equal-width time: fast 0.65, fast_a1 0.65 * 0.4504 = 0.2927, fast_a1.2 0.65 * 0.5244 = 0.3409.
        #    First guesses 1450 (0.9425x), 3250 (0.951x), 2800 (0.9545x): all inside 0.92-0.97, taken at once.
        delta.update({"fast": -3, "fast_a1": {3250: -5, 7: 30}, "fast_a1.2": -4,
                      "fast_eq": 0, "fast_a1_eq": 3, "fast_a1.2_eq": 2})
        delta["fast_a1"] = {n: (60 if n == 7 else -17) for n in range(5, 11)}      # mean -0.42% but 7x7 is +6%
        code, text = run(tmp, "pilot")
        assert code == "ok" and "pilot pass: fast_a1.2" in text, (code, text[-900:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 6, 75 * 10**11 + n * 10**9) for n in range(5, 11)]
        seen = {(c[1].rsplit("_w", 1)[0], c[2], c[4], c[5]) for c in beams()}
        assert seen == {("ref", "ref", 0.0, False), ("fast_eq", "ref", 0.0, True), ("fast", "ref", 0.0, True),
                        ("fast_a1_eq", "q", 1.0, True), ("fast_a1", "q", 1.0, True),
                        ("fast_a1.2_eq", "q", 1.2, True), ("fast_a1.2", "q", 1.2, True)}, seen
        assert all(c[6] == 6 for c in beams())
        assert widths("ref") == [1000] and widths("fast") == [1450] and widths("fast_a1") == [3250] and widths("fast_a1.2") == [2800]
        arms = json.loads((tmp / "pilot" / "arms.json").read_text())
        assert list(arms) == ["fast", "fast_a1", "fast_a1.2"] and [arms[k]["width"] for k in arms] == [1450, 3250, 2800]
        assert arms["fast"]["net"] == "ref" and arms["fast_a1.2"]["net"] == "q" and arms["fast_a1.2"]["alpha"] == 1.2
        assert abs(arms["fast"]["time"] - 0.9425) < 1e-3 and abs(arms["fast"]["equal_width_time"] - 0.65) < 1e-3
        assert arms["fast_a1.2"]["equal_width_change"] == 0.2 and arms["fast_a1.2"]["change"] == -0.4 and arms["fast_a1.2"]["mult"] == 2.8
        assert arms["fast"]["tried"] == {"1450": 0.9425}
        assert "fast: meets the pilot rule" in text and "fast_a1: misses the pilot rule" in text and text.count("report only: ") == 3
        ch = json.loads((tmp / "pilot" / "choice.json").read_text())
        assert ch == {"winner": "fast_a1.2", "reference": "ref", "net": "q", "arm": arms["fast_a1.2"], "ref": "h0", "q": "h1"}
        code, text = run(tmp, "pilot")
        assert code == "ok" and not beams() and text.count("reusing") == 42          # 6 sizes x (ref + 3 equal-width + 3 widths)
        print("1. pilot: seeds, the plain untuned reference, tuned arms with the right network and prefilter, even "
              "batches, first guess, rule (mean, worst size), winner, arms.json, choice.json, reuse: ok")

        # 2. fitting the width by time alone
        power["fast"] = 0.8                                     # 1450 is 0.875x -> widen to 1550 (0.923x): taken
        code, text = run(tmp, "pilot", ("--arms", "fast"))
        assert code == "ok" and widths("fast") == [1550] and "fast: width 1450, time 0.875x" in text and "fast: width 1550, time 0.923x" in text
        assert json.loads((tmp / "pilot" / "arms.json").read_text())["fast"]["width"] == 1550
        power["fast"] = 1.2                                     # 1450 is 1.015x -> cut to 1350 (0.932x): taken
        code, text = run(tmp, "pilot", ("--arms", "fast"))
        assert code == "ok" and json.loads((tmp / "pilot" / "arms.json").read_text())["fast"]["width"] == 1350
        power.clear()
        time_at.update({("fast", 1450): 0.80, ("fast", 1700): 0.99, ("fast", 1600): 0.98})   # three tries; only 1450 fits
        code, text = run(tmp, "pilot", ("--arms", "fast"))
        a = json.loads((tmp / "pilot" / "arms.json").read_text())["fast"]
        assert code == "ok" and a["width"] == 1450 and a["tried"] == {"1450": 0.8, "1700": 0.99, "1600": 0.98} and a["time"] == 0.8
        time_at.update({("fast", 1450): 0.90, ("fast", 1500): 0.96})                 # 0.90 -> 1500 (0.96x): the wider one counts
        code, text = run(tmp, "pilot", ("--arms", "fast"))
        assert json.loads((tmp / "pilot" / "arms.json").read_text())["fast"]["width"] == 1500
        time_at.update({("fast", 1450): 1.2, ("fast", 1100): 1.1, ("fast", 950): 0.98})  # nothing fits in three tries
        code, text = run(tmp, "pilot", ("--arms", "fast"))
        assert code == NO and "fast: no width within 0.97x of the reference's time in 3 tries" in text
        assert json.loads((tmp / "pilot" / "choice.json").read_text()) == {}
        assert json.loads((tmp / "pilot" / "arms.json").read_text())["fast"]["width"] is None
        time_at.clear()
        code, text = run(tmp, "pilot", ("--arms", "fast_a1", "--max-mult", "2"))     # the cap: 3250 -> 2000 (0.585x), widening stays at the cap
        assert widths("fast_a1") == [2000] and json.loads((tmp / "pilot" / "arms.json").read_text())["fast_a1"]["tried"] == {"2000": 0.5855}
        delta["fast"] = -1.9                                    # -0.19%: under the -0.20% bar
        assert run(tmp, "pilot", ("--arms", "fast"))[0] == NO
        delta["fast"] = -6                                      # now fast has the lowest mean
        assert "pilot pass: fast\n" in run(tmp, "pilot")[1]
        delta["fast"] = -3
        assert run(tmp, "pilot", ("--arms", "slow"))[0].startswith("--arms") and run(tmp, "pilot", ("--arms", "fast,fast"))[0].startswith("--arms")
        print("2. width by time alone: widening, cutting, three tries, the widest that fits, giving up, the cap; the "
              "-0.20% bar, the lowest mean wins, bad --arms: ok")

        # 3. unsolved boards in the pilot: dropped from both sides, in moves and seconds
        unsolved[("ref", 1000, 10)] = [3]
        unsolved[("fast_a1.2", 2800, 6)] = [0, 5]
        code, text = run(tmp, "pilot")
        assert code == "ok" and "pilot pass: fast_a1.2" in text
        assert "W=1000 10x10: 5/6 boards used (board 3: unsolved by ref)" in text
        assert "W=1000 6x6: 4/6 boards used (board 0: unsolved by fast_a1.2; board 5: unsolved by fast_a1.2)" in text
        st = dv.Stage.__new__(dv.Stage)
        st.raw = {(t, w, n): fake_partial(Path(f"{t}_w{w}_{n}.csv"), range(6), n, None, None)
                  for t, w in (("ref", 1000), ("fast_a1.2", 2800)) for n in range(5, 11)}
        with contextlib.redirect_stdout(io.StringIO()):
            runs, ratio, dropped = st.pair("ref", 1000, "fast_a1.2", 2800, 1000, "fast_a1.2")
        assert dropped == 2 and len(runs[1000, 10, "ref"][0]) == 5 and len(runs[1000, 10, "fast_a1.2"][0]) == 5
        assert abs(runs[1000, 10, "ref"][1] - 50.0) < 1e-9 and len(runs[1000, 6, "ref"][0]) == 4 and len(runs[1000, 9, "ref"][0]) == 6
        assert abs(ratio - 0.3409 * 2.8) < 1e-3
        unsolved[("fast_a1.2", 2800, 6)] = [0, 1, 5]            # three at one size: the arm misses, the next best passes
        code, text = run(tmp, "pilot")
        assert "fast_a1.2: misses the pilot rule (more than 2 unsolved boards at one size)" in text and "pilot pass: fast\n" in text
        unsolved.clear()
        assert "pilot pass: fast_a1.2" in run(tmp, "pilot")[1]
        print("3. unsolved boards in the pilot: dropped from both sides (moves and seconds), more than 2 misses: ok")

        # 4. full: the reference at 1000 and 2500, the winner at 2.8x each (2800: 0.9545x; 7000: 0.9545x)
        delta["fast_a1.2"] = {2800: -4, 7000: -2}
        code, text = run(tmp, "full")
        assert code == "ok" and "full pass: fast_a1.2 (q, prefilter 1.2, --tuned --chunk 4096; widths 2800 for 1000, 7000 for 2500)" in text, (code, text[-700:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 8, 76 * 10**11 + n * 10**9) for n in range(5, 11)]
        assert sorted({(c[2], c[3], c[4], c[5]) for c in beams()}) == [("q", 2800, 1.2, True), ("q", 7000, 1.2, True),
                                                                      ("ref", 1000, 0.0, False), ("ref", 2500, 0.0, False)]
        assert json.loads((tmp / "full" / "result.json").read_text())["widths"] == {"1000": 2800, "2500": 7000}
        for d, why in (({2800: -2.4, 7000: -2}, "W=1000 mean above -0.25%"), ({2800: -4, 7000: -0.9}, "W=2500 mean above -0.10%"),
                       ({2800: {n: (60 if n == 7 else -17) for n in range(5, 11)}, 7000: -2}, "a size above +0.50%")):
            delta["fast_a1.2"] = d if not isinstance(d[2800], dict) else {**d[2800], 7000: -2}
            assert run(tmp, "full")[0] == NO, why
        delta["fast_a1.2"] = {2800: -4, 7000: -2, 3250: -4, 2700: -4, 7900: -2}
        time_at[("fast_a1.2", 2800)] = 0.82                     # too fast: one more width, 2800 * 0.95 / 0.82 -> 3200
        time_at[("fast_a1.2", 3200)] = 0.96
        delta["fast_a1.2"][3200] = -5
        code, text = run(tmp, "full")
        assert code == "ok" and "widths 3200 for 1000, 7000 for 2500" in text and "fast_a1.2 vs ref W=1000 10x10: -0.500%" in text
        time_at[("fast_a1.2", 3200)] = 1.01                     # the wider one is too slow: 2800 counts
        code, text = run(tmp, "full")
        assert code == "ok" and "widths 2800 for 1000, 7000 for 2500" in text
        time_at.clear()
        time_at[("fast_a1.2", 2800)] = 1.02                     # too slow: one more width, 2800 * 0.95 / 1.02 -> 2600
        delta["fast_a1.2"][2600] = -3
        code, text = run(tmp, "full")
        assert code == "ok" and "widths 2600 for 1000, 7000 for 2500" in text
        time_at[("fast_a1.2", 2600)] = 1.001                    # still too slow: no width within the reference's time
        code, text = run(tmp, "full")
        assert code == NO and "no width within the reference's time at 1000" in text
        time_at.clear()

        def noisy(count):                                       # mean -0.4% but one board decides: the interval reaches zero
            return np.r_[-4 * count - 30 * (count - 1), np.full(count - 1, 30)]

        def with_noise(path, boards, n, generator, board_file):
            L, s = fake_partial(path, boards, n, generator, board_file)
            return (np.full(len(boards), 1000.0) + noisy(len(boards)), s) if path.stem.startswith("fast_a1.2_w2800") else (L, s)
        dv.v27.verified_partial = with_noise
        code, text = run(tmp, "full")
        assert code == NO and "-0.400%" in text, (code, text[-500:])
        dv.v27.verified_partial = fake_partial
        unsolved[("ref", 2500, 9)] = [1, 2]
        code, text = run(tmp, "full")
        assert code == "ok" and "W=2500 9x9: 6/8 boards used" in text
        unsolved[("fast_a1.2", 7000, 9)] = [4]
        assert run(tmp, "full")[0] == "More than 2 unsolved boards at one size, W=2500. Stop without a result."
        unsolved.clear()
        assert run(tmp, "full")[0] == "ok"
        print("4. full: seeds, both widths at the pilot's multiple, one more width when the time is off (the widest within "
              "the reference's time counts), both means, worst size, the interval, unsolved boards, result.json: ok")

        # 5. stops
        hashes["q"] = "changed"
        assert run(tmp, "full")[0] == "Checkpoint changed since pilot. Stop."
        hashes["q"] = "h1"
        same_as[0] = 75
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
    print("5. stops (changed checkpoint, shared boards, no pilot pass, net = reference): ok")

    # 6. beam_gpu.py's --tuned switch (read before torch is imported)
    probe = ("import os, sys; sys.path.insert(0, r'%s'); import beam_gpu; "
             "print(beam_gpu.TUNED, os.environ.get('MIOPEN_FIND_MODE'), os.environ.get('MIOPEN_USER_DB_PATH'), "
             "os.environ.get('MIOPEN_CUSTOM_CACHE_DIR'), sep='|')" % HERE)
    base = {k: v for k, v in os.environ.items() if not k.startswith("MIOPEN_") and k != "SLIDING_TUNED"}

    def ask(env, *argv):
        return real_run([sys.executable, "-c", probe, *argv], env={**base, **env}, capture_output=True, text=True,
                        check=True).stdout.strip().split("|")
    assert ask({}) == ["False", "FAST", "None", "None"]
    assert ask({"MIOPEN_FIND_MODE": "NORMAL"}) == ["False", "NORMAL", "None", "None"]
    db = HERE / "data" / "miopen_tuned"
    for got in (ask({}, "--tuned"), ask({"SLIDING_TUNED": "1"}), ask({"MIOPEN_FIND_MODE": "FAST"}, "--tuned")):
        assert got == ["True", "None", str(db / "db"), str(db / "cache")], got
    assert ask({"MIOPEN_USER_DB_PATH": "elsewhere"}, "--tuned")[2] == "elsewhere"
    print("6. beam_gpu.py --tuned: FAST by default, find mode absent and the repo's own database when tuned: ok")
finally:
    subprocess.run = real_run
print("all passed")
