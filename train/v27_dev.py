"""Dev gate for v27 (item 33): the move head as the beam's prefilter proxy, judged at EQUAL SEARCH TIME.

    python train/v27_dev.py pilot --net v27h --alphas 1,1.2,1.5 --device cuda
    python train/v27_dev.py full  --net v27h --device cuda                 only after a pilot pass

The candidate is not a new network: --net is a model.QNet whose score is the reference's, bit for bit (v27_head.py), and
an arm is a way of searching with it, `--prefilter A --proxy head`, at a WIDER beam that costs no more time than the
reference's plain beam. Fixed here before any run:
  reference   --reference (default v23d), plain beam, `--amp --blend 0 --K 12 --retry 0`, as in every gate so far.
  boards      100 (pilot) / 120 (full) new boards of every size 5x5-10x10, seed prefixes 68 and 69, never used.
  batches     every search splits its boards evenly over the fewest passes that keep beam_gpu.py's `--batch auto`
              size (about 300k network positions per layer), so no search ends on a small, wasteful pass.
  pilot       the reference at width 1000. Then for every A (--alphas): (1) the arm at width 1000: what the prefilter
              costs in moves and saves in time at equal width (report only); (2) the arm's width: first guess
              0.95 x 1000 / (its time ratio at equal width), rounded to 50; measured on the pilot boards; if its time
              (seconds summed over the six sizes / the reference's) is above 0.97x, the width is cut in proportion
              (down to the next 50) and measured again, at most three widths in all. The width is chosen by time
              alone; the moves at that width are the arm's result.
              Pass: mean of the six sizes' changes <= -0.20% and no size above +0.50% (time <= 0.97x holds by
              construction; an arm with no such width fails). Winner: the lowest mean among the passers.
  full        the reference at 1000 and 2500; the winner at its multiple of each (rounded to 50), same A.
              Pass: against 1000, mean of sizes <= -0.25% with its 95% interval below zero; against 2500, mean of
              sizes <= -0.10%; both: no size above +0.50% and time <= 1.03x (the width was fitted on other boards and
              another number of boards per pass, hence the 3%; at 0.7% per doubling of width, 3% of time is 0.03%).
  unsolved    (added Dec 16 after the first full run, approved by Hayden, before any arm search of the full stage:
              v23d at W=1000 left one 10x10 board unsolved there, and v18_dev.verified stops on that.) In the full
              stage only: a board that either side leaves unsolved (within the beam's 3 x MD + 50 layers, --retry 0) is
              dropped from BOTH sides at that size and width, in moves and in seconds, and reported as used/attempted
              with which side failed. More than 2 such boards at any size and width stops without a result. The pilot is
              unchanged (it had none). Every kept solution is still replayed twice.
  the number  v25_dev.py's: the mean of the six sizes' changes in total moves, paired bootstrap interval (5,000 draws).
Every solution is replayed twice (v18_dev.verified). A finished search is reused only for the same checkpoint, boards and
command (.stamp). The two stages' boards are checked to be disjoint. No benchmark board, DCA test row, Korf-50 or
report_10x10 board is read. Run from the repo root.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import csv
import tempfile

import numpy as np

import compare
import v18_dev as g
from v25_dev import SIZES, report

PILOT = dict(mean=-0.20, worst=0.50)
FULL = {1000: dict(mean=-0.25, worst=0.50, time=1.03, interval=True),
        2500: dict(mean=-0.10, worst=0.50, time=1.03, interval=False)}
SEEDS = {"pilot": 68, "full": 69}
STEP, GUESS, LIMIT, TRIES = 50, 0.95, 0.97, 3
MAX_DROPPED = 2


def verified_partial(path, boards, n, generator, board_file):
    """v18_dev.verified, but an unsolved board is allowed: its length is -1. Returns (lengths, seconds per board).
    Every solved row is replayed in Python and by gen_data path (sp::verify), which must agree on ids and lengths."""
    count = len(boards)
    lengths = np.full(count, -1, dtype=np.int64)
    secs = np.full(count, np.nan)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["id"])
            if not 0 <= i < count or not np.isnan(secs[i]):
                raise ValueError(f"{path}: duplicate or invalid id {i}")
            dt = float(row["seconds"])
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError(f"{path}: invalid timing for {i}")
            secs[i] = dt
            sol = row["solution"]
            if row["valid"] == "1" and not set(sol).difference("UDLR") and g.replay(boards[i], n, sol):
                lengths[i] = len(sol)
    if np.isnan(secs).any():
        raise ValueError(f"{path}: missing rows")
    solved = np.flatnonzero(lengths >= 0)
    with tempfile.TemporaryDirectory() as tmp:
        clean, out = Path(tmp) / "run.csv", Path(tmp) / "verify.bin"
        clean.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        subprocess.run([generator, "path", board_file, clean, out], check=True)
        d = g.read_spd1(out)
        ids, idx = np.unique(d["board"], return_index=True)
        if (not np.array_equal(ids, solved) or not np.array_equal(d["label"][idx], lengths[solved])
                or not np.array_equal(d["cells"][idx], np.asarray(boards)[solved])):
            raise ValueError(f"{path}: C++ verification disagrees")
    print(f"{path.stem}: {len(solved)}/{count} verified, {secs.sum() / count:.3f} s/board", flush=True)
    return lengths, secs


def drop_unsolved(runs, width, names):
    """The full stage's rule for unsolved boards: drop a board from every side at that size and width."""
    for n in SIZES:
        L = {m: runs[width, n, m][0] for m in names}
        keep = np.all([L[m] >= 0 for m in names], axis=0)
        gone = np.flatnonzero(~keep)
        if len(gone):
            who = "; ".join(f"board {i}: unsolved by {', '.join(m for m in names if L[m][i] < 0)}" for i in gone)
            print(f"W={width} {n}x{n}: {keep.sum()}/{len(keep)} boards used ({who})", flush=True)
        if len(gone) > MAX_DROPPED:
            sys.exit(f"More than {MAX_DROPPED} unsolved boards at {n}x{n}, W={width}. Stop without a result.")
        for m in names:
            lengths, secs = runs[width, n, m]
            runs[width, n, m] = (lengths[keep], float(secs[keep].sum()))


def arm_name(a):
    return f"a{a:g}"


def widen(width, mult):
    return max(STEP, int(round(width * mult / STEP)) * STEP)


def even_batch(count, width, alpha):
    """Boards per pass: beam_gpu.py's auto size (300k network positions per layer), spread evenly over the passes."""
    auto = max(1, int(300000 // ((alpha if alpha >= 1 else 3) * width)))
    return math.ceil(count / math.ceil(count / auto))


class Stage:
    def __init__(self, args, stage, count, others, partial=False):
        self.args, self.dest, self.count, self.partial = args, args.root / stage, count, partial
        self.dest.mkdir(parents=True, exist_ok=True)
        self.deadline = time.monotonic() + args.minutes * 60
        self.boards, self.starts, self.bhash = {}, {}, {}
        for n in SIZES:
            f = self.dest / f"dev_{n}.txt"
            seed = SEEDS[stage] * 10**11 + n * 10**9
            subprocess.run([args.generator, "boards", str(n), str(count), str(seed), f], check=True)
            starts = compare.read_boards(f)
            unique = set(map(tuple, starts))
            if len(starts) != count or len(unique) != count or any(len(b) != n * n for b in starts):
                sys.exit(f"Bad dev set {f}")
            for other in others:
                o = args.root / other / f.name
                if o.exists() and unique.intersection(map(tuple, compare.read_boards(o))):
                    sys.exit(f"{stage} shares a board with {other} at {n}x{n}")
            self.boards[n], self.starts[n], self.bhash[n] = f, starts, hashlib.sha256(f.read_bytes()).hexdigest()

    def search(self, n, tag, net, width, alpha):
        """One search (reused if its stamp matches). Returns (lengths, seconds)."""
        a = self.args
        out = self.dest / f"{tag}_w{width}_{n}.csv"
        cmd = [sys.executable, "train/beam_gpu.py", self.boards[n], out, "--model", g.MODELS / f"{net}.pt", "--amp",
               "--blend", "0", "--W", str(width), "--K", "12", "--retry", "0", "--batch",
               str(even_batch(self.count, width, alpha)), "--device", a.device]
        if alpha:
            cmd += ["--prefilter", f"{alpha:g}", "--proxy", "head"]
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
        if self.partial:
            res = verified_partial(out, self.starts[n], n, a.generator, self.boards[n])
        else:
            res = g.verified(out, self.starts[n], n, a.generator)
        stamp.write_text(want)  # only a run that verified can be reused
        return res

    def sweep(self, runs, label, tag, net, width, alpha):
        for n in SIZES:
            runs[label, n, tag] = self.search(n, tag, net, width, alpha)
        return sum(np.sum(runs[label, n, tag][1]) for n in SIZES)


def pilot(args, ref, net):
    alphas = sorted(float(x) for x in args.alphas.split(","))
    if not alphas or any(a < 1 for a in alphas) or len(set(alphas)) != len(alphas):
        sys.exit("--alphas: distinct numbers >= 1")
    st = Stage(args, "pilot", args.pilot_boards, ())
    choice = args.root / "pilot" / "choice.json"
    choice.write_text("{}")  # invalidate any previous pass before starting
    hashes = {m: g.fingerprint(m) for m in (ref, net)}
    runs, arms, passing = {}, {}, []
    t_ref = st.sweep(runs, 1000, ref, ref, 1000, 0)
    for a in alphas:
        name = arm_name(a)
        t_eq = st.sweep(runs, 1000, name + "_eq", net, 1000, a)
        print(f"report only: {name} at the reference's width (what the prefilter costs and saves at equal width)")
        eq_mean, _, _, eq_ratio = report(runs, 1000, name + "_eq", ref)
        width = min(widen(1000, args.max_mult), widen(1000, GUESS * t_ref / t_eq))
        fitted = None
        for attempt in range(TRIES):
            tried = {}
            t = st.sweep(tried, 1000, name, net, width, a)
            print(f"{name}: width {width}, time {t / t_ref:.3f}x the reference's", flush=True)
            if t <= LIMIT * t_ref:
                fitted = width
                break
            cut = int(width * LIMIT * t_ref / t / STEP) * STEP        # in proportion, down to the next 50
            width = min(width - STEP, cut)
            if width < STEP:
                break
        if fitted is None:
            print(f"  {name}: no width within {LIMIT:g}x of the reference's time in {TRIES} tries: misses the pilot rule")
            arms[name] = dict(alpha=a, width=None, equal_width_time=round(eq_ratio, 4), equal_width_change=round(eq_mean, 4))
            continue
        runs.update(tried)
        print(f"{name}: prefilter {a:g} at width {fitted} against {ref} at 1000")
        mean, ci, worst, ratio = report(runs, 1000, name, ref)
        good = mean <= PILOT["mean"] and worst <= PILOT["worst"] and ratio <= LIMIT
        print(f"  {name}: {'meets' if good else 'misses'} the pilot rule")
        arms[name] = dict(alpha=a, width=fitted, mult=fitted / 1000, time=round(ratio, 4), change=round(mean, 4),
                          equal_width_time=round(eq_ratio, 4), equal_width_change=round(eq_mean, 4))
        if good:
            passing.append((mean, name))
    if any(g.fingerprint(m) != h for m, h in hashes.items()):
        sys.exit("Checkpoint changed during search. Stop.")
    (args.root / "pilot" / "arms.json").write_text(json.dumps(arms, indent=1))
    for name, v in arms.items():
        if v["width"]:
            print(f"{name}: prefilter {v['alpha']:g}: at equal width {v['equal_width_change']:+.3f}% in "
                  f"{v['equal_width_time']:.3f}x the time; at width {v['width']} ({v['mult']:.2f}x) {v['change']:+.3f}% in {v['time']:.3f}x")
    if not passing:
        sys.exit(f"No pass. Keep the plain beam with {ref}.")
    winner = min(passing)[1]
    choice.write_text(json.dumps({"winner": winner, "reference": ref, "net": net, "arm": arms[winner], **hashes}))
    print(f"pilot pass: {winner}")


def full(args, ref, net):
    choice = args.root / "pilot" / "choice.json"
    passed = json.loads(choice.read_text()) if choice.exists() else {}
    if not passed.get("winner") or passed.get("reference") != ref or passed.get("net") != net:
        sys.exit("No pilot pass. Stop.")
    if any(passed.get(m) != g.fingerprint(m) for m in (ref, net)):
        sys.exit("Checkpoint changed since pilot. Stop.")
    name, v = passed["winner"], passed["arm"]
    st = Stage(args, "full", args.full_boards, ("pilot",), partial=True)
    runs = {}
    for width in FULL:
        st.sweep(runs, width, ref, ref, width, 0)
        st.sweep(runs, width, name, net, widen(width, v["mult"]), v["alpha"])
        drop_unsolved(runs, width, (ref, name))
    print(f"{name}: prefilter {v['alpha']:g} at widths {', '.join(str(widen(w, v['mult'])) for w in FULL)} "
          f"against {ref} at {', '.join(map(str, FULL))}")
    good = True
    for width, rule in FULL.items():
        mean, ci, worst, ratio = report(runs, width, name, ref)
        good &= mean <= rule["mean"] and worst <= rule["worst"] and ratio <= rule["time"]
        if rule["interval"]:
            good &= ci[1] < 0
    print(f"  {name}: {'meets' if good else 'misses'} the full rule")
    if not good:
        sys.exit(f"No pass. Keep the plain beam with {ref}.")
    print(f"full pass: {name} (prefilter {v['alpha']:g}, {v['mult']:.2f}x the width)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "full"])
    ap.add_argument("--net", required=True, help="the QNet checkpoint in train/models (without .pt)")
    ap.add_argument("--reference", default="v23d")
    ap.add_argument("--alphas", default="1,1.2,1.5", help="pilot: the prefilter multiples to try")
    ap.add_argument("--max-mult", type=float, default=3.0, help="pilot: never wider than this multiple")
    ap.add_argument("--root", type=Path, default=Path("train/data/v27"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    ap.add_argument("--pilot-boards", type=int, default=100)
    ap.add_argument("--full-boards", type=int, default=120)
    ap.add_argument("--minutes", type=float, default=420, help="time budget of the stage")
    args = ap.parse_args(argv)
    if args.reference == args.net:
        sys.exit("--net must differ from the reference")
    args.root.mkdir(parents=True, exist_ok=True)
    (pilot if args.stage == "pilot" else full)(args, args.reference, args.net)


if __name__ == "__main__":
    main()
