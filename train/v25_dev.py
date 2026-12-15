"""Dev gate for v25: candidate nets against the current best net, on fresh dev boards of all six sizes. This is
v23_dev.py (item 27) with only the reference (v23d), the board seeds (60 / 61) and the data folder changed.

    python train/v25_dev.py pilot --arms v25a,v25w,v25m --compare v25w:v25a,v25m:v25a --device cuda
    python train/v25_dev.py full  --arms v25a,v25w,v25m --device cuda                      only after a pilot pass

The machinery is v22_dev.py's: every search is `beam_gpu.py --amp --blend 0 --K 12 --retry 0`, every solution is replayed
twice (`v18_dev.verified`: Python and gen_data), a finished search is reused only for the same checkpoint and the same
boards (.stamp), and the full stage runs only the pilot's winner, unchanged (checkpoint hashes), on other boards.
What is new, and fixed here before any run:
  reference   the net to beat is --reference (default v23d).
  boards      100 (pilot) / 120 (full) fresh boards of EVERY size 5x5-10x10; seed prefixes 60 (pilot) and 61 (full),
              never used before. W=1000 in the pilot; W=1000 and W=2500 in the full stage (W=2500: reference and winner).
  the number  the mean of the six sizes' changes (each 100 * (sum of candidate moves / sum of reference moves - 1)), so
              every size counts the same; its 95% interval is a paired bootstrap (5,000 draws, boards resampled within
              each size, seed 18). v18's pooled 8x8-10x10 change is printed beside it, for comparison with items 20-24.
  pilot pass  mean of sizes <= -0.15%, no size above +0.50%, search time <= 1.10x. Winner: the lowest mean of sizes.
  full pass   W=1000: mean of sizes <= -0.20% with the interval entirely below zero, no size above +0.50%, time <= 1.05x;
              W=2500: mean of sizes <= -0.10%, no size above +0.50%, time <= 1.05x.
  (The bars are lower than v18's -0.40 / -0.65% because the step is smaller and better measured: this is a second
  round on top of a net that already passed that gate, the candidate costs the same search time, six sizes and a matched
  control replace three sizes and none, and a difference of 0.2% with its interval below zero is no longer noise.)
--control NET       optional, one of --arms: every other arm is also compared with it (mean of sizes, report only). In
                    the full stage it is run at W=1000 beside the winner (unless it is the winner).
--compare A:B,...   more report-only comparisons of nets that were run (per size and mean of sizes, W=1000).
--also NETS         run and reported like the arms in the pilot, but never chosen.
Run from the repo root. No benchmark board, DCA test row, Korf-50 or report_10x10 board is read.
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

SIZES = tuple(range(5, 11))
PILOT = {1000: dict(mean=-0.15, worst=0.50, time=1.10, interval=False)}
FULL = {1000: dict(mean=-0.20, worst=0.50, time=1.05, interval=True),
        2500: dict(mean=-0.10, worst=0.50, time=1.05, interval=False)}


def sizes_stat(runs, width, name, ref):
    """Mean over the six sizes of name's change against ref (%), its paired bootstrap interval, and the six changes."""
    rng = np.random.default_rng(18)
    per, boot = {}, np.zeros(5000)
    for n in SIZES:
        pair = np.stack([runs[width, n, m][0] for m in (name, ref)])
        per[n] = float(g.change(pair[0], pair[1]))
        picks = rng.integers(pair.shape[1], size=(5000, pair.shape[1]))
        s = pair[:, picks].sum(2)
        boot += 100 * (s[0] / s[1] - 1)
    return float(np.mean(list(per.values()))), np.percentile(boot / len(SIZES), [2.5, 97.5]), per


def report(runs, width, name, ref):
    mean, ci, per = sizes_stat(runs, width, name, ref)
    for n in SIZES:
        x, y = runs[width, n, name][0], runs[width, n, ref][0]
        print(f"{name} vs {ref} W={width} {n}x{n}: {per[n]:+.3f}%, "
              f"short/equal/long {(x < y).sum()}/{(x == y).sum()}/{(x > y).sum()}")
    p, pci = g.pooled(runs, width, name, reference=ref)
    secs = [sum(runs[width, n, m][1] for n in SIZES) for m in (name, ref)]
    ratio = secs[0] / secs[1]
    print(f"  5-10 mean of sizes {mean:+.3f}% (95% paired bootstrap {ci[0]:+.3f} to {ci[1]:+.3f}%); "
          f"8-10 pooled {p:+.3f}% ({pci[0]:+.3f} to {pci[1]:+.3f}%); time {ratio:.3f}x", flush=True)
    return mean, ci, max(per.values()), ratio


def decide(runs, name, ref, pilot):
    """The predeclared rule (module docstring). Returns (mean of sizes at W=1000, pass)."""
    good, first = True, None
    for width, rule in (PILOT if pilot else FULL).items():
        mean, ci, worst, ratio = report(runs, width, name, ref)
        good &= mean <= rule["mean"] and worst <= rule["worst"] and ratio <= rule["time"]
        if rule["interval"]:
            good &= ci[1] < 0
        first = mean if first is None else first
    return first, bool(good)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "full"])
    ap.add_argument("--arms", required=True, help="comma-separated checkpoint names in train/models (without .pt)")
    ap.add_argument("--reference", default="v23d", help="the net to beat")
    ap.add_argument("--control", default="", help="one of --arms: the others are also compared with it (report only)")
    ap.add_argument("--compare", default="", help="A:B,C:D report-only comparisons at W=1000")
    ap.add_argument("--also", default="", help="comma-separated nets run and reported in the pilot but never chosen")
    ap.add_argument("--root", type=Path, default=Path("train/data/v25"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    ap.add_argument("--pilot-boards", type=int, default=100)
    ap.add_argument("--full-boards", type=int, default=120)
    args = ap.parse_args(argv)
    ref, arms = args.reference, args.arms.split(",")
    also = [a for a in args.also.split(",") if a]
    pairs = [tuple(p.split(":")) for p in args.compare.split(",") if p]
    if ref in arms + also or len(set(arms + also)) != len(arms + also) or not all(arms):
        sys.exit("--arms / --also: distinct names, without the reference")
    if args.control and args.control not in arms:
        sys.exit("--control must be one of --arms")
    if any(len(p) != 2 or not set(p) <= set(arms + also + [ref]) or p[0] == p[1] for p in pairs):
        sys.exit("--compare: A:B pairs of the reference, --arms and --also")
    pilot = args.stage == "pilot"
    deadline = time.monotonic() + (180 if pilot else 420) * 60
    dest = args.root / args.stage
    dest.mkdir(parents=True, exist_ok=True)
    choice = args.root / "pilot" / "choice.json"
    if pilot:
        choice.write_text("{}")  # invalidate any previous pass before starting
        cand, count = arms, args.pilot_boards
        nets = {1000: [ref] + arms + also}
    else:
        passed = json.loads(choice.read_text()) if choice.exists() else {}
        if passed.get("winner") not in arms or passed.get("reference") != ref:
            sys.exit("No pilot pass. Stop.")
        cand, count = [passed["winner"]], args.full_boards
        extra = [args.control] if args.control and args.control != cand[0] else []
        nets = {1000: [ref] + cand + extra, 2500: [ref] + cand}
        if any(m not in passed or g.fingerprint(m) != passed[m] for m in nets[1000]):
            sys.exit("Checkpoint changed since pilot. Stop.")
    names = nets[1000]
    hashes = {m: g.fingerprint(m) for m in names}
    runs = {}
    for n in SIZES:
        boards = dest / f"dev_{n}.txt"
        seed = (60 if pilot else 61) * 10**11 + n * 10**9
        subprocess.run([args.generator, "boards", str(n), str(count), str(seed), boards], check=True)
        starts = compare.read_boards(boards)
        unique = set(map(tuple, starts))
        if len(starts) != count or len(unique) != count or any(len(b) != n * n for b in starts):
            sys.exit(f"Bad dev set {boards}")
        if not pilot and unique.intersection(map(tuple, compare.read_boards(choice.parent / boards.name))):
            sys.exit(f"Pilot overlap at {n}x{n}")
        bhash = hashlib.sha256(boards.read_bytes()).hexdigest()
        for w, group in nets.items():
            for name in group:
                out = dest / f"{name}_w{w}_{n}.csv"
                stamp = out.with_suffix(".stamp")
                want = json.dumps({"model": hashes[name], "boards": bhash})
                if out.exists() and stamp.exists() and stamp.read_text() == want:
                    print(f"reusing {out.name} (same checkpoint, same boards)", flush=True)
                else:
                    stamp.unlink(missing_ok=True)
                    cmd = [sys.executable, "train/beam_gpu.py", boards, out, "--model", g.MODELS / f"{name}.pt",
                           "--amp", "--blend", "0", "--W", str(w), "--K", "12", "--retry", "0", "--device", args.device]
                    try:
                        subprocess.run(cmd, check=True, timeout=max(0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        sys.exit(f"{args.stage} time budget exhausted. Stop without a result.")
                runs[w, n, name] = g.verified(out, starts, n, args.generator)
                stamp.write_text(want)  # only a run that verified can be reused
    if any(g.fingerprint(m) != hashes[m] for m in names):
        sys.exit("Checkpoint changed during search. Stop.")
    passing = []
    for name in cand:
        mean, good = decide(runs, name, ref, pilot)
        print(f"  {name}: {'meets' if good else 'misses'} the {args.stage} rule")
        if good:
            passing.append((mean, name))
    here = set(names)
    wanted = [(c, args.control) for c in cand if args.control and c != args.control] + pairs
    for a, b in dict.fromkeys(wanted):          # each pair once, in order
        if a in here and b in here:
            print(f"report only: {a} against {b}")
            report(runs, 1000, a, b)
    for name in [m for m in names if m != ref and m not in cand]:
        print(f"report only, cannot pass: {name}")
        report(runs, 1000, name, ref)
    if not passing:
        sys.exit(f"No pass. Keep {ref}.")
    winner = min(passing)[1]
    if pilot:
        choice.write_text(json.dumps({"winner": winner, "reference": ref, **hashes}))
    print(f"{args.stage} pass: {winner}")


if __name__ == "__main__":
    main()
