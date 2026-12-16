"""Dev gate for v29 (the fast search): tuned MIOpen kernels, small chunks and the move head's prefilter on v28_joint,
judged at EQUAL SEARCH TIME against the search as it is run today.

    python train/v29_dev.py pilot --net v28h --device cuda
    python train/v29_dev.py full  --net v28h --device cuda                 only after a pilot pass

Nothing about the heuristic changes: --net is a model.QNet whose score is the reference network's (v27_head.py), and an
arm is a way of searching, at a WIDER beam that takes no more time than the reference. Fixed here before any run:
  reference   --reference (default v28_joint), plain beam, `--amp --blend 0 --K 12 --retry 0`, MIOpen FAST, chunk 16384:
              exactly how every gate so far has searched.
  arms        fast        the reference network, plain beam, `--tuned --chunk 4096` (item 35: 0.62-0.67x the time)
              fast_a1     --net with `--prefilter 1 --proxy head`, `--tuned --chunk 4096`
              fast_a1.2   --net with `--prefilter 1.2 --proxy head`, `--tuned --chunk 4096`
  boards      100 (pilot) / 120 (full) new boards of every size 5x5-10x10, seed prefixes 75 and 76, never used.
  batches     as v27_dev.py: boards split evenly over the fewest passes of beam_gpu.py's `--batch auto` size.
  unsolved    item 33's rule, now in both stages: a board that either side of a comparison leaves unsolved (within
              3 x MD + 50 layers, --retry 0) is dropped from BOTH sides at that size, in moves and in seconds, and
              reported; more than 2 at one size: the arm misses (pilot) / the stage stops without a result (full).
  time        an arm's seconds summed over the six sizes / the reference's, on the boards kept.
  pilot       the reference at width 1000. Then per arm: (1) the arm at width 1000 (what it costs in moves and saves
              in time at equal width; report only); (2) its width, by time alone, at most three widths: first
              0.95 x 1000 / (its time at equal width), rounded to 50; while the measured time is outside 0.92-0.97x the
              next width is the last one scaled to 0.95x (down to the next 50, at least one step away). The arm's
              width is the widest measured one with time <= 0.97x (none: the arm misses).
              Pass: mean of the six sizes' changes <= -0.20% and no size above +0.50%. Winner: the lowest mean.
  full        the reference at 1000 and 2500; the winner at its multiple of each (rounded to 50). If its time there is
              above 1.00x or below 0.90x, one more width, scaled to 0.95x, is run; the widest with time <= 1.00x counts
              (none: no pass). Widths are chosen by time alone, never by moves.
              Pass: against 1000, mean of sizes <= -0.25% with its 95% interval below zero; against 2500, mean of
              sizes <= -0.10%; both: no size above +0.50%.
  the number  v25_dev.py's: the mean of the six sizes' changes in total moves, paired bootstrap interval (5,000 draws).
Every kept solution is replayed twice (v27_dev.verified_partial). A finished search is reused only for the same
checkpoint, boards and command (.stamp). The two stages' boards are checked to be disjoint. No benchmark board, DCA test
row, Korf-50 or report_10x10 board is read. Run from the repo root, after every board size has been tuned once
(`beam_gpu.py --tuned --chunk 4096`), so that no search here pays for tuning.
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
from v27_dev import STEP, even_batch, widen

PILOT = dict(mean=-0.20, worst=0.50)
FULL = {1000: dict(mean=-0.25, worst=0.50, interval=True), 2500: dict(mean=-0.10, worst=0.50, interval=False)}
SEEDS = {"pilot": 75, "full": 76}
TARGET, LOW, LIMIT, TRIES = 0.95, 0.92, 0.97, 3
FULL_LOW, FULL_LIMIT = 0.90, 1.00
CHUNK, MAX_DROPPED = 4096, 2
ARMS = {"fast": (False, 0.0), "fast_a1": (True, 1.0), "fast_a1.2": (True, 1.2)}   # name: (uses --net, prefilter)


class Stage:
    def __init__(self, args, stage, count, others):
        self.args, self.dest, self.count = args, args.root / stage, count
        self.dest.mkdir(parents=True, exist_ok=True)
        self.deadline = time.monotonic() + args.minutes * 60
        self.boards, self.starts, self.bhash, self.raw = {}, {}, {}, {}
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

    def search(self, n, tag, net, width, alpha, tuned):
        """One search (reused if its stamp matches). Returns (lengths, -1 where unsolved; seconds per board)."""
        a = self.args
        out = self.dest / f"{tag}_w{width}_{n}.csv"
        cmd = [sys.executable, "train/beam_gpu.py", self.boards[n], out, "--model", g.MODELS / f"{net}.pt", "--amp",
               "--blend", "0", "--W", str(width), "--K", "12", "--retry", "0", "--batch",
               str(even_batch(self.count, width, alpha)), "--device", a.device]
        if alpha:
            cmd += ["--prefilter", f"{alpha:g}", "--proxy", "head"]
        if tuned:
            cmd += ["--chunk", str(CHUNK), "--tuned"]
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
        return res

    def sweep(self, tag, net, width, alpha, tuned):
        """All six sizes; kept under (tag, width)."""
        for n in SIZES:
            self.raw[tag, width, n] = self.search(n, tag, net, width, alpha, tuned)

    def pair(self, ref, ref_w, tag, width, label, name, quiet=False):
        """The reference and an arm on the boards both solved. Returns (runs for v25_dev.report, time ratio, worst
        number of boards dropped at one size)."""
        runs, dropped = {}, 0
        for n in SIZES:
            (La, sa), (Lb, sb) = self.raw[ref, ref_w, n], self.raw[tag, width, n]
            keep = (La >= 0) & (Lb >= 0)
            gone = np.flatnonzero(~keep)
            if len(gone) and not quiet:
                who = "; ".join(f"board {i}: unsolved by {', '.join(m for m, L in ((ref, La), (name, Lb)) if L[i] < 0)}"
                                for i in gone)
                print(f"W={label} {n}x{n}: {keep.sum()}/{len(keep)} boards used ({who})", flush=True)
            dropped = max(dropped, len(gone))
            runs[label, n, ref] = (La[keep], float(sa[keep].sum()))
            runs[label, n, name] = (Lb[keep], float(sb[keep].sum()))
        ratio = sum(runs[label, n, name][1] for n in SIZES) / sum(runs[label, n, ref][1] for n in SIZES)
        return runs, ratio, dropped


def next_width(width, t):
    """The width scaled to TARGET x the reference's time: down to the next 50, at least one step away from this one."""
    w = int(width * TARGET / t / STEP + 1e-9) * STEP
    return min(w, width - STEP) if t > TARGET else max(w, width + STEP)


def spec(name, ref, net):
    uses_head, alpha = ARMS[name]
    return (net if uses_head else ref), alpha


def pilot(args, ref, net, names):
    st = Stage(args, "pilot", args.pilot_boards, ())
    choice = args.root / "pilot" / "choice.json"
    choice.write_text("{}")  # invalidate any previous pass before starting
    hashes = {m: g.fingerprint(m) for m in (ref, net)}
    arms, passing = {}, []
    st.sweep(ref, ref, 1000, 0, False)
    cap = widen(1000, args.max_mult)
    for name in names:
        model, alpha = spec(name, ref, net)
        st.sweep(name + "_eq", model, 1000, alpha, True)
        print(f"report only: {name} at the reference's width (what it costs and saves at equal width)")
        runs, eq_ratio, _ = st.pair(ref, 1000, name + "_eq", 1000, 1000, name + "_eq")
        eq_mean = report(runs, 1000, name + "_eq", ref)[0]
        tried, width = {}, widen(1000, TARGET / eq_ratio)
        for _ in range(TRIES):
            width = max(STEP, min(cap, width))
            if width in tried:
                break
            st.sweep(name, model, width, alpha, True)
            t = tried[width] = st.pair(ref, 1000, name, width, 1000, name, quiet=True)[1]
            print(f"{name}: width {width}, time {t:.3f}x the reference's", flush=True)
            if LOW <= t <= LIMIT:
                break
            width = next_width(width, t)
        ok = [w for w, t in tried.items() if t <= LIMIT]
        arms[name] = dict(net=model, alpha=alpha, width=None, equal_width_time=round(eq_ratio, 4),
                          equal_width_change=round(eq_mean, 4), tried={str(w): round(t, 4) for w, t in tried.items()})
        if not ok:
            print(f"  {name}: no width within {LIMIT:g}x of the reference's time in {len(tried)} tries: misses the pilot rule")
            continue
        fitted = max(ok)
        print(f"{name}: width {fitted} against {ref} at 1000")
        runs, ratio, dropped = st.pair(ref, 1000, name, fitted, 1000, name)
        mean, ci, worst, _ = report(runs, 1000, name, ref)
        good = mean <= PILOT["mean"] and worst <= PILOT["worst"] and dropped <= MAX_DROPPED
        print(f"  {name}: {'meets' if good else 'misses'} the pilot rule"
              + (f" (more than {MAX_DROPPED} unsolved boards at one size)" if dropped > MAX_DROPPED else ""))
        arms[name].update(width=fitted, mult=fitted / 1000, time=round(ratio, 4), change=round(mean, 4))
        if good:
            passing.append((mean, name))
    if any(g.fingerprint(m) != h for m, h in hashes.items()):
        sys.exit("Checkpoint changed during search. Stop.")
    (args.root / "pilot" / "arms.json").write_text(json.dumps(arms, indent=1))
    for name, v in arms.items():
        if v["width"]:
            print(f"{name}: at equal width {v['equal_width_change']:+.3f}% in {v['equal_width_time']:.3f}x the time; "
                  f"at width {v['width']} ({v['mult']:.2f}x) {v['change']:+.3f}% in {v['time']:.3f}x")
    if not passing:
        sys.exit(f"No pass. Keep the search as it is ({ref}, plain).")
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
    st = Stage(args, "full", args.full_boards, ("pilot",))
    good, used = True, {}
    for label, rule in FULL.items():
        st.sweep(ref, ref, label, 0, False)
        tried, width = {}, widen(label, v["mult"])
        for _ in range(2):
            st.sweep(name, v["net"], width, v["alpha"], True)
            t = tried[width] = st.pair(ref, label, name, width, label, name, quiet=True)[1]
            print(f"{name}: width {width}, time {t:.3f}x the reference's at {label}", flush=True)
            if FULL_LOW <= t <= FULL_LIMIT:
                break
            width = next_width(width, t)
            if width < STEP or width in tried:
                break
        ok = [w for w, t in tried.items() if t <= FULL_LIMIT]
        if not ok:
            print(f"  {name}: no width within the reference's time at {label}")
            good = False
            continue
        used[label] = max(ok)
        print(f"{name}: width {used[label]} against {ref} at {label}")
        runs, ratio, dropped = st.pair(ref, label, name, used[label], label, name)
        if dropped > MAX_DROPPED:
            sys.exit(f"More than {MAX_DROPPED} unsolved boards at one size, W={label}. Stop without a result.")
        mean, ci, worst, _ = report(runs, label, name, ref)
        good &= mean <= rule["mean"] and worst <= rule["worst"]
        if rule["interval"]:
            good &= ci[1] < 0
    print(f"  {name}: {'meets' if good else 'misses'} the full rule")
    if not good:
        sys.exit(f"No pass. Keep the search as it is ({ref}, plain).")
    (args.root / "full" / "result.json").write_text(json.dumps({"winner": name, "arm": v, "widths": used}))
    print(f"full pass: {name} ({v['net']}, prefilter {v['alpha']:g}, --tuned --chunk {CHUNK}; widths "
          + ", ".join(f"{w} for {label}" for label, w in used.items()) + ")")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "full"])
    ap.add_argument("--net", required=True, help="the QNet checkpoint in train/models (without .pt)")
    ap.add_argument("--reference", default="v28_joint")
    ap.add_argument("--arms", default=",".join(ARMS), help="pilot: which arms to run")
    ap.add_argument("--max-mult", type=float, default=4.0, help="pilot: never wider than this multiple")
    ap.add_argument("--root", type=Path, default=Path("train/data/v29"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    ap.add_argument("--pilot-boards", type=int, default=100)
    ap.add_argument("--full-boards", type=int, default=120)
    ap.add_argument("--minutes", type=float, default=480, help="time budget of the stage")
    args = ap.parse_args(argv)
    if args.reference == args.net:
        sys.exit("--net must differ from the reference")
    names = [a for a in args.arms.split(",") if a]
    if not names or len(set(names)) != len(names) or any(a not in ARMS for a in names):
        sys.exit(f"--arms: distinct names from {', '.join(ARMS)}")
    args.root.mkdir(parents=True, exist_ok=True)
    if args.stage == "pilot":
        pilot(args, args.reference, args.net, names)
    else:
        full(args, args.reference, args.net)


if __name__ == "__main__":
    main()
