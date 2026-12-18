"""v30: the same solutions in less time. Reference solutions and times of the searches in use, and a check that changed
code still returns exactly those solutions, with its times next to the reference's.

    python train/v30_speed.py base  --device cuda                     code as on main: writes the reference
    python train/v30_speed.py check --device cuda --tag NAME [--quick] [--against TAG]
    python train/v30_speed.py time  --device cuda --tag NAME [--sizes 5,8,10] [--count 8] [--cases fast] [--against TAG]

A change to the search's plumbing (sorting, duplicate checks, how the move head's inputs are gathered, ...) that leaves
every score and every choice as it was must leave every solution as it was, letter for letter. `check` runs the fixed
set of searches below with the code as it is now and fails (exit 1) unless every row of every file (id, moves, valid,
solution) equals the reference's. It then prints seconds next to the reference's (or next to --against TAG's).
Boards: the first 12 of 20 per size 5x5-10x10, seed prefix 77 (reserved in v29, never used; no gate uses them). All
searches: `--amp --blend 0 --K 12 --retry 0`, one batch.
  fast      v28h   --prefilter 1.2 --proxy head --tuned --chunk 4096 --W 1750      the search adopted in item 38
  fast_a1   v28h   --prefilter 1 --proxy head --tuned --chunk 4096 --W 2050
  narrow    v28h   --prefilter 1.2 --proxy head --tuned --chunk 4096 --W 200
  plain_t   v28_joint --tuned --chunk 4096 --W 1000
  plain     v28_joint --W 1000 (MIOpen FAST, default chunk)                         the search every gate before item 38 used
--quick: fast, narrow and plain_t on the first 6 boards of sizes 5, 8 and 10 only (about 3 minutes), for trying a change;
the full set (30 searches, about 17 minutes) decides. `base` writes both sets. `check` also prints the sums of the per-board seconds
beam_gpu.py wrote, but those hold each run's one-off loading of GPU kernels (several seconds, most of a small board's
run), so they are a rough guide only.
`time` is the clock that counts: prof_fast.py runs a case's search in one process after a warm-up (kernels loaded,
tables built) and reports that run's wall time ("usual run") and, with code that has Searcher.timer, where it goes.
`base` records it for fast, plain_t and plain at every size (12 boards, no parts). A ratio is trusted to about 2%.
Nothing here reads a dev-gate, benchmark or report-only board. Run from the repo root.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import compare
import v18_dev as g

SIZES = (5, 6, 7, 8, 9, 10)
QUICK_SIZES, QUICK_COUNT, COUNT, FILE_COUNT, SEED = (5, 8, 10), 6, 12, 20, 77
FAST = ["--tuned", "--chunk", "4096"]
HEAD = ["--proxy", "head"]
CASES = {  # name: (net, arguments, sizes)
    "fast": ("v28h", ["--prefilter", "1.2", *HEAD, *FAST, "--W", "1750"], SIZES),
    "fast_a1": ("v28h", ["--prefilter", "1", *HEAD, *FAST, "--W", "2050"], SIZES),
    "narrow": ("v28h", ["--prefilter", "1.2", *HEAD, *FAST, "--W", "200"], SIZES),
    "plain_t": ("v28_joint", [*FAST, "--W", "1000"], SIZES),
    "plain": ("v28_joint", ["--W", "1000"], SIZES),
}
QUICK = ("fast", "narrow", "plain_t")
SOURCES = ("beam_gpu.py", "model.py")


def plan(quick):
    """(file stem, case, size, boards) for every search of a set."""
    if quick:
        return [(f"q_{c}_{n}", c, n, QUICK_COUNT) for c in QUICK for n in QUICK_SIZES]
    return [(f"{c}_{n}", c, n, COUNT) for c, (_, _, sizes) in CASES.items() for n in sizes]


def boards(args):
    out = {}
    args.root.mkdir(parents=True, exist_ok=True)
    for n in SIZES:
        f = args.root / f"dev_{n}.txt"
        if not f.exists():
            subprocess.run([args.generator, "boards", str(n), str(FILE_COUNT), str(SEED * 10**11 + n * 10**9), f], check=True)
        b = compare.read_boards(f)
        if len(b) != FILE_COUNT or len(set(map(tuple, b))) != FILE_COUNT or any(len(x) != n * n for x in b):
            sys.exit(f"Bad board file {f}")
        out[n] = (f, b)
    return out


def search(args, dest, stem, case, n, count, bfile):
    net, extra, _ = CASES[case]
    out = dest / f"{stem}.csv"
    cmd = [sys.executable, "train/beam_gpu.py", bfile, out, "--model", g.MODELS / f"{net}.pt", "--amp", "--blend", "0",
           "--K", "12", "--retry", "0", "--batch", str(count), "--count", str(count), "--device", args.device, *extra]
    with open(dest / f"{stem}.log", "w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    return out


def rows(path):
    with open(path, newline="") as f:
        r = sorted(csv.DictReader(f), key=lambda x: int(x["id"]))
    return [(int(x["id"]), x["moves"], x["valid"], x["solution"]) for x in r], sum(float(x["seconds"]) for x in r)


def fingerprint():
    here = Path(__file__).resolve().parent
    return {s: hashlib.sha256((here / s).read_bytes()).hexdigest()[:16] for s in SOURCES}


def run_set(args, dest, quick, bds):
    """Runs one set into dest. Returns {stem: (rows, seconds)}; every valid solution is replayed."""
    dest.mkdir(parents=True, exist_ok=True)
    got = {}
    for stem, case, n, count in plan(quick):
        bfile, b = bds[n]
        r, secs = rows(search(args, dest, stem, case, n, count, bfile))
        if [x[0] for x in r] != list(range(count)):
            sys.exit(f"{stem}: rows missing")
        for i, moves, valid, sol in r:
            if valid == "1" and not (g.replay(b[i], n, sol) and len(sol) == int(moves)):
                sys.exit(f"{stem}: the solution of board {i} does not replay")
        got[stem] = (r, secs)
        print(f"{stem}: {sum(x[2] == '1' for x in r)}/{count} solved, {secs:.1f} s", flush=True)
    return got


def clock(args, dest, case, n, count, bfile, parts):
    """prof_fast.py on one case and size: (the usual run's seconds, its printed report)."""
    net, extra, _ = CASES[case]
    cmd = [sys.executable, "train/prof_fast.py", bfile, "--model", g.MODELS / f"{net}.pt", "--amp", "--count", str(count),
           "--device", args.device, *extra] + ([] if parts else ["--no-parts"])
    if "--chunk" not in extra:
        cmd += ["--chunk", "16384"]
    r = subprocess.run(cmd, check=True, capture_output=True, text=True)
    (dest / f"prof_{case}_{n}.txt").write_text(r.stdout)
    m = re.search(r"usual run ([0-9.]+) s", r.stdout)
    if not m:
        sys.exit(f"prof_fast.py printed no time for {case} {n}x{n}")
    return float(m.group(1)), r.stdout


def clocks(args, dest, cases, sizes, count, parts, bds):
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for case in cases:
        for n in sizes:
            if n not in CASES[case][2]:
                continue
            out[f"{case}_{n}"], text = clock(args, dest, case, n, count, bds[n][0], parts)
            print(f"{case}_{n} ({count} boards): {out[f'{case}_{n}']:.2f} s", flush=True)
            if parts:
                print("\n".join(text.splitlines()[2:]), flush=True)
    return out


def base(args):
    bds = boards(args)
    dest = args.root / "base"
    t0 = time.time()
    got = {**run_set(args, dest, False, bds), **run_set(args, dest, True, bds)}
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (dest / "manifest.json").write_text(json.dumps({"commit": head, "sources": fingerprint(),
                                                    "seconds": {k: round(v[1], 3) for k, v in got.items()}}, indent=1))
    print(f"reference written: {len(got)} searches, commit {head[:7]}, {(time.time() - t0) / 60:.1f} min")
    t = clocks(args, dest, ("fast", "plain_t", "plain"), SIZES, COUNT, False, bds)
    (dest / "time.json").write_text(json.dumps({"count": COUNT, "seconds": t}, indent=1))
    print(f"reference times written, {(time.time() - t0) / 60:.1f} min in all")


def timing(args):
    bds = boards(args)
    if args.tag in ("base", ""):
        sys.exit("--tag must name this state of the code (not 'base')")
    cases = [c for c in args.cases.split(",") if c]
    sizes = [int(x) for x in args.sizes.split(",") if x]
    if not cases or any(c not in CASES for c in cases) or not sizes or any(n not in SIZES for n in sizes):
        sys.exit("--cases: names of searches above; --sizes: 5 ... 10")
    dest = args.root / args.tag
    t = clocks(args, dest, cases, sizes, args.count, True, bds)
    f = dest / "time.json"
    old = json.loads(f.read_text()) if f.exists() else {"count": args.count, "seconds": {}}
    if old["count"] != args.count:
        old = {"count": args.count, "seconds": {}}
    old["seconds"].update(t)
    f.write_text(json.dumps(old, indent=1))
    ref = args.root / (args.against or "base") / "time.json"
    if not ref.exists():
        print(f"no times under {args.against or 'base'} to compare with")
        return
    than = json.loads(ref.read_text())
    scale = args.count / than["count"]          # boards 0..count-1 of the same file: only a rough guide if counts differ
    note = "" if than["count"] == args.count else f" (the earlier run had {than['count']} boards: scaled, rough)"
    print(f"usual-run seconds, {args.against or 'reference'} -> {args.tag}{note}:")
    for case in cases:
        a = b = 0.0
        for n in sizes:
            k = f"{case}_{n}"
            if k in t and k in than["seconds"]:
                print(f"  {k:12s} {than['seconds'][k] * scale:8.2f} -> {t[k]:8.2f} s  {t[k] / (than['seconds'][k] * scale):.3f}x")
                a, b = a + t[k], b + than["seconds"][k] * scale
        if b:
            print(f"  {case} summed: {b:.2f} -> {a:.2f} s  {a / b:.3f}x")


def check(args):
    bds = boards(args)
    ref_dir = args.root / "base"
    if not (ref_dir / "manifest.json").exists():
        sys.exit("No reference. Run `v30_speed.py base` with main's code first.")
    man = json.loads((ref_dir / "manifest.json").read_text())
    if args.tag in ("base", ""):
        sys.exit("--tag must name this state of the code (not 'base')")
    dest = args.root / args.tag
    got = run_set(args, dest, args.quick, bds)
    than = man["seconds"]
    if args.against:
        f = args.root / args.against / "report.json"
        if not f.exists():
            sys.exit(f"No report for --against {args.against}")
        than = json.loads(f.read_text())["seconds"]
    bad, lines, sums = [], [], {}
    for stem, case, n, count in plan(args.quick):
        want, _ = rows(ref_dir / f"{stem}.csv")
        r, secs = got[stem]
        diff = [x[0] for x, y in zip(r, want) if x != y]
        if diff or len(r) != len(want):
            bad.append(f"{stem}: boards {diff[:8]}{' ...' if len(diff) > 8 else ''} differ from the reference")
        if stem in than:
            a, b = sums.get(case, (0.0, 0.0))
            sums[case] = (a + secs, b + than[stem])
            lines.append(f"  {stem:14s} {than[stem]:8.1f} -> {secs:8.1f} s  {secs / than[stem]:.3f}x")
    print(f"sources now {fingerprint()}, reference {man['sources']} (commit {man['commit'][:7]})")
    print(f"seconds, {args.against or 'reference'} -> {args.tag}:")
    print("\n".join(lines))
    for case, (a, b) in sums.items():
        print(f"  {case} summed: {b:.1f} -> {a:.1f} s  {a / b:.3f}x")
    (dest / "report.json").write_text(json.dumps({"quick": args.quick, "identical": not bad, "sources": fingerprint(),
                                                  "seconds": {k: round(v[1], 3) for k, v in got.items()}}, indent=1))
    if bad:
        print("\n".join(bad))
        sys.exit("NOT identical to the reference. This change alters the search: do not keep it as a speed-up.")
    print(f"identical to the reference: {len(got)} searches, {sum(len(v[0]) for v in got.values())} boards")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["base", "check", "time"])
    ap.add_argument("--tag", default="", help="check: a name for this state of the code (its folder under --root)")
    ap.add_argument("--quick", action="store_true", help="check: the small set only")
    ap.add_argument("--against", default="", help="check / time: compare seconds with this earlier tag instead of the reference")
    ap.add_argument("--cases", default="fast", help="time: which searches")
    ap.add_argument("--sizes", default="5,6,7,8,9,10", help="time: which board sizes")
    ap.add_argument("--count", type=int, default=COUNT, help="time: boards per size (the first ones of the file)")
    ap.add_argument("--root", type=Path, default=Path("train/data/v30/speed"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    args = ap.parse_args(argv)
    if args.mode == "base":
        base(args)
    elif args.mode == "check":
        check(args)
    else:
        timing(args)


if __name__ == "__main__":
    main()
