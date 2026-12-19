"""v33 search gate: a new network (with its own move head) against v28h in the search we use, at the same widths.

    python train/v33_dev.py pilot --net NAMEh --device cuda       100 fresh boards per size (seed prefix 88)
    python train/v33_dev.py full  --net NAMEh --device cuda       120 other boards per size (seed prefix 89)

Fixed before any run:
  search     both nets: `--amp --blend 0 --K 12 --retry 0 --prefilter 1.2 --proxy head --tuned --chunk 4096 --warmup`,
             v27_dev.even_batch, at item 43's widths W_n(L): L=1000: 1150 / 1650 / 2450 / 2600 / 3000 / 2850
             (5x5 ... 10x10); L=2500: 3000 / 4100 / 5900 / 6300 / 7300 / 7150. Same network size, so equal width is
             equal time; the time is still measured and limited.
  pilot      L=1000 only. Pass (items 30 and 34's rule): mean of the six sizes' changes <= -0.15%, no size above
             +0.50%, time <= 1.10x.
  full       needs pilot.json with a pass for the same checkpoint. L=1000: mean <= -0.20% with its 95% interval below
             zero, no size above +0.50%, time <= 1.05x. L=2500: mean <= -0.10%, no size above +0.50%, time <= 1.05x.
  unsolved   item 33's rule: a board either net leaves unsolved (within 3 x MD + 50 layers) is dropped from both at
             that size; more than 2 at one size: stop without a result.
  the number v25_dev.py's: the mean of the six sizes' changes in total moves, paired bootstrap interval (5,000 draws).
Every kept solution is replayed twice (v27_dev.verified_partial). A finished search is reused only for the same checkpoint,
boards and command (.stamp). The stages' boards are checked to be disjoint from each other and from v33's training and
referee boards. No benchmark board, DCA test row, Korf-50, report_10x10 board or scramble is read. Run from the repo root.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import compare
import v18_dev as g
import v27_dev as v27
from v25_dev import SIZES, report
from v27_dev import even_batch
import v33_data as data

REF, ALPHA, CHUNK = "v28h", 1.2, 4096
WIDTHS = {1000: {5: 1150, 6: 1650, 7: 2450, 8: 2600, 9: 3000, 10: 2850},
          2500: {5: 3000, 6: 4100, 7: 5900, 8: 6300, 9: 7300, 10: 7150}}
SEEDS = {"pilot": 88, "full": 89}
COUNTS = {"pilot": 100, "full": 120}
RULES = {"pilot": {1000: dict(mean=-0.15, worst=0.50, time=1.10, interval=False)},
         "full": {1000: dict(mean=-0.20, worst=0.50, time=1.05, interval=True),
                  2500: dict(mean=-0.10, worst=0.50, time=1.05, interval=False)}}
MAX_DROPPED = 2


class Stage:
    def __init__(self, args, stage):
        self.args, self.dest, self.count = args, args.root / stage, COUNTS[stage]
        self.dest.mkdir(parents=True, exist_ok=True)
        self.deadline = time.monotonic() + args.minutes * 60
        self.boards, self.starts, self.bhash, self.raw = {}, {}, {}, {}
        for n in SIZES:
            f = self.dest / f"dev_{n}.txt"
            seed = SEEDS[stage] * 10**11 + n * 10**9
            subprocess.run([args.generator, "boards", str(n), str(self.count), str(seed), f], check=True)
            starts = compare.read_boards(f)
            unique = set(map(tuple, starts))
            if len(starts) != self.count or len(unique) != self.count or any(len(b) != n * n for b in starts):
                sys.exit(f"Bad dev set {f}")
            others = [args.root / s / f.name for s in SEEDS if s != stage]
            others += [data.boards_file(kind, n) for kind in data.PREFIX]
            for o in others:
                if o.exists() and unique.intersection(map(tuple, compare.read_boards(o))):
                    sys.exit(f"{stage} shares a board with {o} at {n}x{n}")
            self.boards[n], self.starts[n], self.bhash[n] = f, starts, hashlib.sha256(f.read_bytes()).hexdigest()

    def search(self, n, net, width):
        """One search (reused if its stamp matches). Returns (lengths, -1 where unsolved; seconds per board)."""
        a = self.args
        out = self.dest / f"{net}_w{width}_{n}.csv"
        cmd = [sys.executable, "train/beam_gpu.py", self.boards[n], out, "--model", g.MODELS / f"{net}.pt", "--amp",
               "--blend", "0", "--W", str(width), "--K", "12", "--retry", "0", "--batch",
               str(even_batch(self.count, width, ALPHA)), "--device", a.device, "--warmup",
               "--prefilter", f"{ALPHA:g}", "--proxy", "head", "--tuned", "--chunk", str(CHUNK)]
        stamp = out.with_suffix(".stamp")
        want = json.dumps({"model": g.fingerprint(net), "boards": self.bhash[n], "cmd": [str(c) for c in cmd[4:]]})
        if out.exists() and stamp.exists() and stamp.read_text() == want:
            print(f"reusing {out.name} (same checkpoint, boards and command)", flush=True)
        else:
            stamp.unlink(missing_ok=True)
            try:
                subprocess.run(cmd, check=True, timeout=max(0, self.deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                sys.exit(f"{self.dest.name} time budget exhausted. Stop without a result.")
        res = v27.verified_partial(out, self.starts[n], n, a.generator, self.boards[n])
        stamp.write_text(want)  # only a run that verified can be reused
        self.raw[net, width, n] = res
        return res


def gate(args, stage):
    net = args.net
    if net == REF or not (g.MODELS / f"{net}.pt").exists():
        sys.exit(f"--net must be a checkpoint in train/models other than {REF}. Stop.")
    marks = {m: g.fingerprint(m) for m in (REF, net)}
    if stage == "full":
        f = args.root / "pilot" / "pilot.json"
        seen = json.loads(f.read_text()) if f.exists() else {}
        if not seen.get("passed") or seen.get("checkpoints") != marks:
            sys.exit("No pilot pass for these checkpoints. Run `v33_dev.py pilot` first. Stop.")
    st = Stage(args, stage)
    good, result = True, {}
    for L, rule in RULES[stage].items():
        runs = {}
        for n in SIZES:
            w = WIDTHS[L][n]
            (La, sa), (Lb, sb) = st.search(n, REF, w), st.search(n, net, w)
            keep = (La >= 0) & (Lb >= 0)
            gone = np.flatnonzero(~keep)
            if len(gone):
                print(f"L={L} {n}x{n}: {keep.sum()}/{len(keep)} boards used (" + "; ".join(
                    f"board {i}: unsolved by {', '.join(m for m, x in ((REF, La), (net, Lb)) if x[i] < 0)}"
                    for i in gone) + ")", flush=True)
            if len(gone) > MAX_DROPPED:
                sys.exit(f"More than {MAX_DROPPED} unsolved boards at {n}x{n}, L={L}. Stop without a result.")
            runs[L, n, REF] = (La[keep], float(sa[keep].sum()))
            runs[L, n, net] = (Lb[keep], float(sb[keep].sum()))
        mean, ci, worst, ratio = report(runs, L, net, REF)
        ok = (mean <= rule["mean"] and worst <= rule["worst"] and ratio <= rule["time"]
              and (ci[1] < 0 if rule["interval"] else True))
        print(f"  L={L}: {'meets' if ok else 'misses'} the {stage} rule", flush=True)
        good &= bool(ok)
        result[str(L)] = dict(change=round(mean, 4), low=round(float(ci[0]), 4), high=round(float(ci[1]), 4),
                              worst=round(worst, 4), time=round(ratio, 4), passed=bool(ok))
    (st.dest / f"{stage}.json").write_text(json.dumps({"checkpoints": marks, "passed": bool(good), **result}, indent=1))
    if not good:
        sys.exit(f"No {stage} pass. Keep {REF}.")
    print(f"{stage} pass: {net}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "full"])
    ap.add_argument("--net", required=True, help="checkpoint name in train/models (a QNet: the trunk with its move head)")
    ap.add_argument("--root", type=Path, default=Path("train/data/v33"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    ap.add_argument("--minutes", type=float, default=300, help="time budget of the stage")
    args = ap.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)
    gate(args, args.stage)


if __name__ == "__main__":
    main()
