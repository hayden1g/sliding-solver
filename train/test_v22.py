"""CPU checks for item 23's two new files. Run with python train/test_v22.py. Well under a minute.
1-5. v22_dev.py, with the searches, replays and checkpoints replaced by stand-ins (the gate arithmetic and the real
     replay check are v18_dev's, tested in test_v18.py): which nets run on which boards and widths, the seeds,
     choice.json, --also nets never win, the control comparison, reuse of a finished search, and every stop.
6.   v22_ft.py: train.py starts from the --init weights (one step at --lr 0 leaves them unchanged; a real step
     changes them), refuses a net of another shape, and a --layers file at weight 0 leaves the run unchanged.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v22_dev as dv  # noqa: E402

calls, hashes, delta, same_boards = [], {}, {}, [False]


def fake_run(cmd, check=True, timeout=None):
    cmd = [str(c) for c in cmd]
    if cmd[1] == "boards":                      # generator boards N COUNT SEED OUT
        n, count, seed, out = int(cmd[2]), int(cmd[3]), int(cmd[4]), Path(cmd[5])
        calls.append(("boards", n, count, seed))
        rng = np.random.default_rng(49 * 10**11 + n * 10**9 if same_boards[0] else seed)   # same_boards: the pilot's again
        rows = [rng.permutation(n * n) for _ in range(count)]
        out.write_text("\n".join("/".join(" ".join(map(str, r[i * n:(i + 1) * n])) for i in range(n)) for r in rows) + "\n")
    else:                                       # python train/beam_gpu.py BOARDS OUT --model CKPT ... --W w
        assert cmd[1].endswith("beam_gpu.py") and cmd[cmd.index("--retry") + 1] == "0" and "--amp" in cmd
        calls.append(("beam", Path(cmd[cmd.index("--model") + 1]).stem, int(cmd[cmd.index("--W") + 1]), Path(cmd[2]).name))
        Path(cmd[3]).write_text("x")


def fake_verified(path, boards, n, generator):
    name = path.stem.split("_w")[0]
    return np.full(len(boards), 1000) + delta.get(name, 0), 10.0 * len(boards)


real_run = subprocess.run
dv.subprocess.run = fake_run          # dv.subprocess is the subprocess module itself: restored before part 6
dv.g.verified = fake_verified
dv.g.fingerprint = lambda name: hashes[name]


def run(tmp, stage, arms="va,vb", extra=()):
    calls.clear()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            dv.main([stage, "--arms", arms, "--root", str(tmp), "--device", "cpu", "--pilot-boards", "6", "--full-boards", "8",
                     *extra])
        return "ok", buf.getvalue()
    except SystemExit as e:
        return str(e.code), buf.getvalue()


def beams():
    return [c for c in calls if c[0] == "beam"]


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    hashes.update(v16s="h0", va="h1", vb="h2", vc="h3", vd="h4")
    # 1. pilot: arms, --also nets and the baseline at W=1000 on the same 6 new boards of 8x8-10x10. The control vc is
    #    "better" than every arm here and still cannot win; each arm is also compared with it.
    delta.update(va=-10, vb=-20, vc=-30, vd=+5)
    code, text = run(tmp, "pilot", extra=("--also", "vc,vd", "--control", "vc"))
    assert code == "ok", code
    assert [c for c in calls if c[0] == "boards"] == [("boards", n, 6, 49 * 10**11 + n * 10**9) for n in (8, 9, 10)]
    assert len(beams()) == 15 and {c[1] for c in beams()} == {"v16s", "va", "vb", "vc", "vd"} and {c[2] for c in beams()} == {1000}
    choice = json.loads((tmp / "pilot" / "choice.json").read_text())
    assert choice == {"winner": "vb", "v16s": "h0", "va": "h1", "vb": "h2", "vc": "h3", "vd": "h4"}
    assert "pilot pass: vb" in text and "report only, cannot pass: vc" in text and "vc vs v16s W=1000 8x8: -3.000%" in text
    assert "vb vs vc (control) W=1000: 8-10 pooled +1.031%" in text      # 980 against 970
    assert "va vs vc (control) W=1000: 8-10 pooled +2.062%" in text
    print("1. pilot: boards, runs, --also nets reported but never chosen, control comparison: ok")

    # 2. the same pilot again runs no search (same checkpoints, same boards); a changed checkpoint reruns only its own
    code, text = run(tmp, "pilot", extra=("--also", "vc,vd", "--control", "vc"))
    assert code == "ok" and beams() == [] and text.count("reusing ") == 15
    hashes["va"] = "h1b"
    code, text = run(tmp, "pilot", extra=("--also", "vc,vd", "--control", "vc"))
    assert code == "ok" and sorted(c[3] for c in beams()) == ["dev_10.txt", "dev_8.txt", "dev_9.txt"] and {c[1] for c in beams()} == {"va"}
    # a new arm on top: only it is searched; a stamp without its CSV, or with other content, is not trusted
    hashes["ve"] = "h5"; delta["ve"] = -25
    (tmp / "pilot" / "vb_w1000_8.csv").unlink()
    (tmp / "pilot" / "vd_w1000_9.stamp").write_text("{}")
    code, text = run(tmp, "pilot", arms="va,vb,ve", extra=("--also", "vc,vd", "--control", "vc"))
    assert code == "ok" and "pilot pass: ve" in text
    assert sorted((c[1], c[3]) for c in beams()) == sorted([("ve", f"dev_{n}.txt") for n in (8, 9, 10)] + [("vb", "dev_8.txt"), ("vd", "dev_9.txt")])
    print("2. finished searches are reused only for the same checkpoint and boards: ok")

    # 3. full: the winner, the baseline and the --also nets, 8 other new boards at 5x5-10x10, W=2500 too at 8x8-10x10
    code, text = run(tmp, "full", arms="va,vb,ve", extra=("--also", "vc", "--control", "vc"))
    assert code == "ok" and "full pass: ve" in text, (code, text[-300:])
    assert [c for c in calls if c[0] == "boards"] == [("boards", n, 8, 50 * 10**11 + n * 10**9) for n in range(5, 11)]
    assert {c[1] for c in beams()} == {"v16s", "ve", "vc"} and len(beams()) == 3 * (6 + 3)
    assert sorted(c[2] for c in beams() if c[3] == "dev_9.txt") == [1000] * 3 + [2500] * 3
    assert {c[2] for c in beams() if c[3] == "dev_6.txt"} == {1000}
    assert "ve vs vc (control) W=2500" in text and "report only, cannot pass: vc" in text
    print("3. full: only the pilot's winner (+ --also), six sizes, both widths at 8-10: ok")

    # 4. stops: a changed checkpoint (arm or --also), an --also net the pilot never ran, boards shared with the pilot, a missed gate
    hashes["ve"] = "changed"
    assert "Checkpoint changed since pilot" in run(tmp, "full", arms="ve", extra=("--also", "vc"))[0]
    hashes["ve"] = "h5"; hashes["vc"] = "changed"
    assert "Checkpoint changed since pilot" in run(tmp, "full", arms="ve", extra=("--also", "vc"))[0]
    hashes["vc"] = "h3"; hashes["vz"] = "h9"
    assert "Checkpoint changed since pilot" in run(tmp, "full", arms="ve", extra=("--also", "vz"))[0]
    same_boards[0] = True
    assert "Pilot overlap" in run(tmp, "full", arms="ve")[0]
    same_boards[0] = False
    delta["ve"] = -3                            # -0.3%: short of the full gate's -0.65%
    hashes["ve"] = "h5"
    assert run(tmp, "full", arms="ve")[0] == "No pass. Keep v16s."
    print("4. full stops on a changed checkpoint, an unknown --also net, shared boards, a missed gate: ok")

    # 5. a pilot nobody passes leaves no winner (even when an --also net would pass), and full then refuses to start
    delta.update(va=-3, vb=+10, vc=-30)
    assert run(tmp, "pilot", extra=("--also", "vc"))[0] == "No pass. Keep v16s."
    assert json.loads((tmp / "pilot" / "choice.json").read_text()) == {}
    assert run(tmp, "full")[0] == "No pilot pass. Stop."
    assert "--arms" in run(tmp, "pilot", arms="va,v16s")[0] and "--arms" in run(tmp, "pilot", arms="va", extra=("--also", "va"))[0]
    assert "--control" in run(tmp, "pilot", arms="va", extra=("--also", "vc", "--control", "vd"))[0]
    print("5. no pilot pass -> no full run; bad --arms / --also / --control refused: ok")

# 6 ------------------------------------------------------------------------------------------------------------
subprocess.run = real_run
from model import ExcessNet  # noqa: E402

PY = sys.executable
with tempfile.TemporaryDirectory() as tmp:
    ex = os.path.join(tmp, "exact4.bin")
    rng = np.random.default_rng(0)
    with open(ex, "wb") as f:                      # SPD1: header, then (board id, label, 2 pad bytes, 16 cells) records
        f.write(struct.pack("<4sIII", b"SPD1", 4, 24, 0))
        for bid in range(400):
            f.write(struct.pack("<IHBB16B", bid, int(rng.integers(0, 60)), 0, 0, *map(int, rng.permutation(16))))
    lay = os.path.join(tmp, "lay.npz")
    np.savez(lay, cells=np.array([[rng.permutation(16) for _ in range(6)] for _ in range(40)], dtype=np.uint8),
             t=rng.normal(size=(40, 6)).astype(np.float32) * 5, board=np.arange(40), n=np.int32(4))
    torch.manual_seed(1)
    net = ExcessNet(8, 1)
    init = os.path.join(tmp, "init.pt")
    torch.save({"cfg": net.cfg, "state": net.state_dict()}, init)
    common = ["--exact", ex, "--bs", "32", "--ch", "8", "--blocks", "1", "--device", "cpu", "--eval-every", "2"]

    def ft(out, *more, ok=True):
        r = subprocess.run([PY, str(HERE / "v22_ft.py"), "--init", init, *common, "--out", os.path.join(tmp, out), *more],
                           capture_output=True, text=True)
        assert (r.returncode == 0) == ok, r.stderr[-2000:]
        return r if not ok else (torch.load(os.path.join(tmp, out), weights_only=False)["state"], r.stdout)

    same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)  # noqa: E731
    s0, text = ft("lr0.pt", "--steps", "2", "--lr", "0")
    assert "init: weights of" in text and same(s0, net.state_dict()), "the run did not start from --init"
    s1, _ = ft("a.pt", "--steps", "2", "--lr", "1e-3")
    assert not same(s1, net.state_dict())
    r = subprocess.run([PY, str(HERE / "train.py"), *common, "--steps", "2", "--lr", "0", "--out", os.path.join(tmp, "scratch.pt")],
                       capture_output=True, text=True)
    assert r.returncode == 0 and not same(torch.load(os.path.join(tmp, "scratch.pt"), weights_only=False)["state"], net.state_dict())
    # weight 0: drawn and scored like any layer file, nothing added to the loss -> the same weights as with weight 0.5
    # only if the file teaches nothing; and two weight-0 runs are identical
    lopt = ["--layers-share", "1", "--layers-gap", "0.5", "--layers-sub", "4", "--label-weight", "1"]
    z0, _ = ft("z0.pt", "--steps", "4", "--lr", "1e-3", "--layers", lay + "@0", *lopt)
    z0b, _ = ft("z0b.pt", "--steps", "4", "--lr", "1e-3", "--layers", lay + "@0", *lopt)
    z5, _ = ft("z5.pt", "--steps", "4", "--lr", "1e-3", "--layers", lay + "@0.5", *lopt)
    assert same(z0, z0b) and not same(z0, z5)
    for bad, msg in ((["--ch", "16"], "the arguments ask for"),):
        r = subprocess.run([PY, str(HERE / "v22_ft.py"), "--init", init, *common[:6], *bad, "--blocks", "1", "--device", "cpu",
                            "--steps", "1", "--out", os.path.join(tmp, "bad.pt")], capture_output=True, text=True)
        assert r.returncode != 0 and msg in r.stderr, r.stderr[-800:]
    r = subprocess.run([PY, str(HERE / "v22_ft.py"), *common, "--out", os.path.join(tmp, "x.pt")], capture_output=True, text=True)
    assert r.returncode != 0 and "needs --init" in r.stderr
    print("6. v22_ft.py starts train.py from the --init weights; weight-0 layer files change nothing but are drawn: ok")
print("all passed")
