"""CPU checks for v20_dev.py (the v18 gate with any arm names). Run with python train/test_v20.py. A few seconds.
The searches, the replays and the checkpoints are replaced by stand-ins here: what is checked is the flow around the
gate (which nets run on which boards and widths, the seeds, choice.json, and every stop). The gate arithmetic and the
real replay check are v18_dev's, tested in test_v18.py."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v20_dev as dv  # noqa: E402

calls, hashes, delta, same_boards = [], {}, {}, [False]


def fake_run(cmd, check=True, timeout=None):
    cmd = [str(c) for c in cmd]
    if cmd[1] == "boards":                      # generator boards N COUNT SEED OUT
        n, count, seed, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
        calls.append(("boards", n, count, seed))
        rng = np.random.default_rng(42 * 10**11 + n * 10**9 if same_boards[0] else seed)   # same_boards: the pilot's again
        rows = [rng.permutation(n * n) for _ in range(count)]
        out.write_text("\n".join("/".join(" ".join(map(str, r[i * n:(i + 1) * n])) for i in range(n)) for r in rows) + "\n")
    else:                                       # python train/beam_gpu.py BOARDS OUT --model CKPT ... --W w
        assert cmd[1].endswith("beam_gpu.py") and cmd[cmd.index("--retry") + 1] == "0" and "--amp" in cmd
        calls.append(("beam", Path(cmd[cmd.index("--model") + 1]).stem, int(cmd[cmd.index("--W") + 1]), Path(cmd[2]).name))
        Path(cmd[3]).write_text("x")


def fake_verified(path, boards, n, generator):
    name = path.stem.split("_w")[0]
    return np.full(len(boards), 1000) + delta.get(name, 0), 10.0 * len(boards)


dv.subprocess.run = fake_run
dv.g.verified = fake_verified
dv.g.fingerprint = lambda name: hashes[name]


def run(tmp, stage, arms="va,vb", extra=()):
    calls.clear()
    try:
        dv.main([stage, "--arms", arms, "--root", str(tmp), "--device", "cpu", "--pilot-boards", "6", "--full-boards", "8",
                 *extra])
        return "ok"
    except SystemExit as e:
        return str(e.code)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    hashes.update(v16s="h0", va="h1", vb="h2")
    # 1. pilot: every arm and the baseline at W=1000 on the same 6 new boards of 8x8-10x10; the best passing arm wins
    delta.update(va=-10, vb=-20)                # -1% and -2% everywhere
    assert run(tmp, "pilot") == "ok"
    assert [c for c in calls if c[0] == "boards"] == [("boards", n, 6, 42 * 10**11 + n * 10**9) for n in (8, 9, 10)]
    beams = [c for c in calls if c[0] == "beam"]
    assert len(beams) == 9 and {c[1] for c in beams} == {"v16s", "va", "vb"} and {c[2] for c in beams} == {1000}
    choice = json.loads((tmp / "pilot" / "choice.json").read_text())
    assert choice == {"winner": "vb", "v16s": "h0", "va": "h1", "vb": "h2"}
    print("1. pilot: boards, runs, winner and choice.json: ok")

    # 2. full: the winner and the baseline only, 8 other new boards at 5x5-10x10, W=2500 too at 8x8-10x10
    assert run(tmp, "full") == "ok"
    assert [c for c in calls if c[0] == "boards"] == [("boards", n, 8, 43 * 10**11 + n * 10**9) for n in range(5, 11)]
    beams = [c for c in calls if c[0] == "beam"]
    assert {c[1] for c in beams} == {"v16s", "vb"} and len(beams) == 2 * (6 + 3)
    assert sorted(c[2] for c in beams if c[3] == "dev_9.txt") == [1000, 1000, 2500, 2500]
    assert {c[2] for c in beams if c[3] == "dev_6.txt"} == {1000}
    print("2. full: only the pilot's winner, six sizes, both widths at 8-10: ok")

    # 3. stops: a changed checkpoint, boards shared with the pilot, an arm that does not clear the full gate
    hashes["vb"] = "changed"
    assert "Checkpoint changed since pilot" in run(tmp, "full")
    hashes["vb"] = "h2"
    same_boards[0] = True
    assert "Pilot overlap" in run(tmp, "full")
    same_boards[0] = False
    delta["vb"] = -3                            # -0.3%: short of the full gate's -0.65%
    assert run(tmp, "full") == "No pass. Keep v16s."
    print("3. full stops on a changed checkpoint, shared boards, a missed gate: ok")

    # 4. a pilot nobody passes leaves no winner, and full then refuses to start
    delta.update(va=-3, vb=+10)
    assert run(tmp, "pilot") == "No pass. Keep v16s."
    assert json.loads((tmp / "pilot" / "choice.json").read_text()) == {}
    assert run(tmp, "full") == "No pilot pass. Stop."
    # a winner that is not one of --arms is refused too
    delta.update(va=-10)
    assert run(tmp, "pilot", arms="va") == "ok"
    assert run(tmp, "full", arms="vb") == "No pilot pass. Stop."
    assert "--arms" in run(tmp, "pilot", arms="va,v16s") and "--arms" in run(tmp, "pilot", arms="va,va")
    print("4. no pilot pass -> no full run; bad --arms refused: ok")
print("all passed")
