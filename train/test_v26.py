"""CPU checks for v26_dev.py (v25_dev.py with seeds 66 / 65 and --chosen-from for a candidate chosen by an earlier pilot). Run with python train/test_v26.py. A few seconds.
The searches, the replays and the checkpoints are replaced by stand-ins (the real replay check is v18_dev's, tested in
test_v18.py): what is checked is which nets run on which boards and widths, the seeds, the deciding number (mean of
the six sizes' changes, with its bootstrap interval), every part of the pilot and full rules, choice.json, reuse of
finished searches, the report-only comparisons, every stop, and a run without --control.
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v26_dev as dv  # noqa: E402

calls, hashes, delta, slow, same_boards = [], {}, {}, {}, [False]


def fake_run(cmd, check=True, timeout=None):
    cmd = [str(c) for c in cmd]
    if cmd[1] == "boards":                      # generator boards N COUNT SEED OUT
        n, count, seed, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
        calls.append(("boards", n, count, seed))
        rng = np.random.default_rng(66 * 10**11 + n * 10**9 if same_boards[0] else seed)   # same_boards: the pilot's again
        rows = [rng.permutation(n * n) for _ in range(count)]
        out.write_text("\n".join("/".join(" ".join(map(str, r[i * n:(i + 1) * n])) for i in range(n)) for r in rows) + "\n")
    else:                                       # python train/beam_gpu.py BOARDS OUT --model CKPT ... --W w
        assert cmd[1].endswith("beam_gpu.py") and cmd[cmd.index("--retry") + 1] == "0" and "--amp" in cmd
        calls.append(("beam", Path(cmd[cmd.index("--model") + 1]).stem, int(cmd[cmd.index("--W") + 1]), Path(cmd[2]).name))
        Path(cmd[3]).write_text("x")


def fake_verified(path, boards, n, generator):
    """1000 moves per board for everyone, plus delta[name]: a number, {size: number}, or a function (size, count) -> array."""
    name, w = path.stem.rsplit("_w", 1)[0], int(path.stem.rsplit("_w", 1)[1].split("_")[0])
    d = delta.get((name, w), delta.get(name, 0))
    d = d.get(n, 0) if isinstance(d, dict) else d
    d = d(n, len(boards)) if callable(d) else d
    return np.full(len(boards), 1000) + d, 10.0 * len(boards) * slow.get(name, 1.0)


real_run = subprocess.run
dv.subprocess.run = fake_run
dv.g.verified = fake_verified
dv.g.fingerprint = lambda name: hashes[name]
ARGS = ("--control", "vc", "--compare", "va:vs,vs:vc")


def run(tmp, stage, arms="vc,vs,va", extra=ARGS):
    calls.clear()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            dv.main([stage, "--arms", arms, "--reference", "ref", "--root", str(tmp), "--device", "cpu", "--pilot-boards", "6",
                     "--full-boards", "8", *extra])
        return "ok", buf.getvalue()
    except SystemExit as e:
        return str(e.code), buf.getvalue()


def beams():
    return [c for c in calls if c[0] == "beam"]


try:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        hashes.update(ref="h0", vc="h1", vs="h2", va="h3", vx="h4")
        # 1. pilot: the reference and every arm at W=1000 on the same 6 new boards of all six sizes. vs is 2% shorter at
        #    5x5-7x7 only: mean of sizes -1%, pooled 8-10 0. va is 1% shorter everywhere. vc (the control) is level.
        delta.update(vs={5: -20, 6: -20, 7: -20}, va=-10, vc=0)
        code, text = run(tmp, "pilot")
        assert code == "ok", (code, text[-400:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 6, 66 * 10**11 + n * 10**9) for n in range(5, 11)]
        assert len(beams()) == 4 * 6 and {c[1] for c in beams()} == {"ref", "vc", "vs", "va"} and {c[2] for c in beams()} == {1000}
        assert "vs vs ref W=1000 6x6: -2.000%, short/equal/long 6/0/0" in text
        assert "5-10 mean of sizes -1.000% (95% paired bootstrap -1.000 to -1.000%); 8-10 pooled +0.000%" in text
        assert "5-10 mean of sizes -1.000% (95% paired bootstrap -1.000 to -1.000%); 8-10 pooled -1.000%" in text
        assert "vc: misses the pilot rule" in text and "vs: meets the pilot rule" in text and "va: meets the pilot rule" in text
        # a tie on the mean goes to the name that sorts first; the comparisons are printed and decide nothing
        assert "pilot pass: va" in text
        assert "report only: va against vc" in text and "report only: va against vs" in text
        assert text.count("report only: vs against vc") == 1          # asked for twice (--control and --compare), printed once
        assert "va vs vs W=1000 5x5: +1.020%" in text and "va vs vs W=1000 9x9: -1.000%" in text
        choice = json.loads((tmp / "pilot" / "choice.json").read_text())
        assert choice == {"winner": "va", "reference": "ref", "ref": "h0", "vc": "h1", "vs": "h2", "va": "h3"}
        print("1. pilot: six sizes, the mean of sizes decides (not the 8-10 pool), winner, comparisons, choice.json: ok")

        # 2. each part of the pilot rule: the mean (-0.15%), one size above +0.50%, search time above 1.10x
        delta.update(va={n: -2 for n in range(5, 11)}, vs={n: -1 for n in range(5, 11)})          # -0.2% / -0.1%
        code, text = run(tmp, "pilot")
        assert code == "ok" and "pilot pass: va" in text and "vs: misses the pilot rule" in text
        assert beams() == [] and text.count("reusing ") == 24                  # same checkpoints, same boards: no search
        delta.update(va={5: -30, 6: -30, 7: -30, 8: -30, 9: -30, 10: 6})                           # mean -2.4%, 10x10 +0.6%
        assert run(tmp, "pilot")[0] == "No pass. Keep ref."
        delta.update(va={5: -30, 6: -30, 7: -30, 8: -30, 9: -30, 10: 4})                           # 10x10 +0.4%: allowed
        assert run(tmp, "pilot")[0] == "ok"
        slow["va"] = 1.2
        assert run(tmp, "pilot")[0] == "No pass. Keep ref."
        slow.clear()
        assert json.loads((tmp / "pilot" / "choice.json").read_text()) == {}
        print("2. pilot rule: mean of sizes, no size above +0.50%, time; finished searches reused: ok")

        # 3. reuse is only for the same checkpoint and boards; a stamp without its CSV, or with other content, is not trusted
        delta.update(va=-10, vs=-5)
        hashes["vs"] = "h2b"
        (tmp / "pilot" / "va_w1000_8.csv").unlink()
        (tmp / "pilot" / "vc_w1000_9.stamp").write_text("{}")
        code, text = run(tmp, "pilot")
        assert code == "ok" and "pilot pass: va" in text
        assert sorted((c[1], c[3]) for c in beams()) == sorted([("vs", f"dev_{n}.txt") for n in range(5, 11)]
                                                                + [("va", "dev_8.txt"), ("vc", "dev_9.txt")])
        print("3. a changed checkpoint, a missing CSV or a foreign stamp is searched again: ok")

        # 4. full: reference, winner and control at W=1000, reference and winner at W=2500, 8 other new boards of six sizes
        code, text = run(tmp, "full")
        assert code == "ok" and "full pass: va" in text, (code, text[-400:])
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 8, 65 * 10**11 + n * 10**9) for n in range(5, 11)]
        assert sorted((c[1], c[2]) for c in beams() if c[3] == "dev_7.txt") == [("ref", 1000), ("ref", 2500), ("va", 1000),
                                                                                 ("va", 2500), ("vc", 1000)]
        assert len(beams()) == 6 * 5 and "va vs ref W=2500 10x10: -1.000%" in text
        assert "report only: va against vc" in text and "report only, cannot pass: vc" in text and "vs vs ref" not in text
        # each part of the full rule. W=1000: the mean must reach -0.20%; -0.3% does, -0.1% misses
        delta[("va", 1000)] = {n: -3 for n in range(5, 11)}
        assert run(tmp, "full")[0] == "ok"
        delta[("va", 1000)] = {n: -1 for n in range(5, 11)}
        assert run(tmp, "full")[0] == "No pass. Keep ref."
        # the interval: one board 16% shorter and seven 2% longer per size is -0.25% on average, but not reliably below zero
        delta[("va", 1000)] = lambda n, c: np.r_[-160, np.full(c - 1, 20)]
        code, text = run(tmp, "full")
        assert code == "No pass. Keep ref." and "W=1000 5x5: -0.250%" in text
        lo, hi = text.split("va vs ref W=1000 10x10")[1].split("bootstrap ")[1].split("%")[0].split(" to ")
        assert float(lo) < -0.25 < 0 < float(hi)
        del delta[("va", 1000)]
        # W=2500: the mean must reach -0.10% (-0.2% does, 0 misses); a size above +0.50% fails; time above 1.05x fails
        delta[("va", 2500)] = {n: -2 for n in range(5, 11)}
        assert run(tmp, "full")[0] == "ok"
        delta[("va", 2500)] = 0
        assert run(tmp, "full")[0] == "No pass. Keep ref."
        delta[("va", 2500)] = {5: -30, 6: -30, 7: -30, 8: -30, 9: -30, 10: 6}
        assert run(tmp, "full")[0] == "No pass. Keep ref."
        del delta[("va", 2500)]
        slow["va"] = 1.08
        assert run(tmp, "full")[0] == "No pass. Keep ref."
        slow.clear()
        assert run(tmp, "full")[0] == "ok"
        print("4. full: nets and widths, and every part of the full rule (mean, interval, worst size, W=2500, time): ok")

        # 5. stops: a changed checkpoint (winner, reference or control), boards shared with the pilot, another reference
        for m in ("va", "ref", "vc"):
            old, hashes[m] = hashes[m], "changed"
            assert "Checkpoint changed since pilot" in run(tmp, "full")[0]
            hashes[m] = old
        same_boards[0] = True
        assert "Pilot overlap" in run(tmp, "full")[0]
        same_boards[0] = False
        calls.clear()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                dv.main(["full", "--arms", "vc,vs,va", "--reference", "vx", "--root", str(tmp), "--device", "cpu"])
            raise AssertionError("another reference was accepted")
        except SystemExit as e:
            assert str(e.code) == "No pilot pass. Stop."
        # the control as winner: nothing else to run beside it
        delta.update(vc=-30, va=-10, vs=0)
        assert "pilot pass: vc" in run(tmp, "pilot")[1]
        code, text = run(tmp, "full")
        assert code == "ok" and "full pass: vc" in text and "va vs" not in text and "report only" not in text
        assert {(c[1], c[2]) for c in beams()} == {("vc", 2500)}      # the rest is reused from the runs above
        # nobody passes: no winner is left, and full refuses to start
        delta.update(vc=0, va=-1, vs=5)
        assert run(tmp, "pilot")[0] == "No pass. Keep ref."
        assert run(tmp, "full")[0] == "No pilot pass. Stop."
        assert "--arms" in run(tmp, "pilot", arms="va,ref")[0] and "--arms" in run(tmp, "pilot", arms="va,va")[0]
        assert "--control" in run(tmp, "pilot", arms="va,vs", extra=("--control", "vc"))[0]
        assert "--compare" in run(tmp, "pilot", arms="va,vs", extra=("--compare", "va:vq"))[0]
        # --also: run and reported in the pilot, never chosen even when it is the best
        delta.update(vx=-50, va=-10)
        code, text = run(tmp, "pilot", arms="va,vs", extra=("--also", "vx"))
        assert code == "ok" and "pilot pass: va" in text and "report only, cannot pass: vx" in text
        print("5. stops (changed checkpoint, shared boards, other reference, no pilot pass, bad arguments), --also: ok")

    with tempfile.TemporaryDirectory() as tmp:   # 6. no --control (the way item 30 runs it): three arms, comparisons only
        tmp = Path(tmp)
        delta.clear()
        delta.update(va=-10, vw=-20, vm=-5)
        hashes.update(vw="h5", vm="h6")
        code, text = run(tmp, "pilot", arms="va,vw,vm", extra=("--compare", "vw:va,vm:va"))
        assert code == "ok" and "pilot pass: vw" in text, (code, text)
        assert {c[1] for c in beams()} == {"ref", "va", "vw", "vm"} and {c[2] for c in beams()} == {1000}
        assert text.count("report only: vw against va") == 1 and text.count("report only: vm against va") == 1
        assert "against vc" not in text
        code, text = run(tmp, "full", arms="va,vw,vm", extra=())
        assert code == "ok" and "full pass: vw" in text, (code, text)
        assert sorted((c[1], c[2]) for c in beams()) == sorted([(m, w) for m in ("ref", "vw") for w in (1000, 2500)] * 6)
        print("6. no --control: the arms and the reference in the pilot; reference and winner only in the full stage: ok")

    with tempfile.TemporaryDirectory() as tmp:   # 7. --chosen-from (item 32): one arm, no choice.json, overlap with that pilot
        tmp = Path(tmp)
        delta.clear(); slow.clear()
        hashes.update(vf="h7")
        earlier = tmp / "earlier"
        earlier.mkdir()
        rng = np.random.default_rng(1)
        for n in range(5, 11):
            (earlier / f"p_{n}.txt").write_text("/".join(" ".join(map(str, r)) for r in rng.permutation(n * n).reshape(n, n)) + "\n")
        pattern = str(earlier / "p_{n}.txt")
        delta.update(vf=-5)                       # -0.5% everywhere, interval below zero
        code, text = run(tmp, "full", arms="vf", extra=("--chosen-from", pattern))
        assert code == "ok" and "full pass: vf" in text, (code, text)
        assert not (tmp / "pilot" / "choice.json").exists()
        assert [c for c in calls if c[0] == "boards"] == [("boards", n, 8, 65 * 10**11 + n * 10**9) for n in range(5, 11)]
        assert sorted((c[1], c[2]) for c in beams()) == sorted([(m, w) for m in ("ref", "vf") for w in (1000, 2500)] * 6)
        delta.update(vf=-1)                       # -0.1%: misses W=1000's -0.20%
        code, text = run(tmp, "full", arms="vf", extra=("--chosen-from", pattern))
        assert code == "No pass. Keep ref." and "full pass" not in text, (code, text)
        delta.update(vf=-5)
        (earlier / "p_7.txt").write_text((tmp / "full" / "dev_7.txt").read_text())   # the earlier pilot shares boards
        code, text = run(tmp, "full", arms="vf", extra=("--chosen-from", pattern))
        assert code == "Pilot overlap at 7x7", code
        assert run(tmp, "full", arms="vf,vc", extra=("--chosen-from", pattern))[0].startswith("--chosen-from: exactly one")
        assert run(tmp, "full", arms="vf", extra=("--chosen-from", pattern, "--control", "vf"))[0].startswith("--chosen-from: exactly one")
        assert run(tmp, "pilot", arms="vf", extra=("--chosen-from", pattern))[0] == "--chosen-from is for the full stage"
        print("7. --chosen-from: one arm, seeds 65, no choice.json, the full rule, overlap with the earlier pilot, bad arguments: ok")
finally:
    subprocess.run = real_run
print("all passed")
