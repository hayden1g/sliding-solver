"""v32: the adopted search with one width per board size, each fitted to the plain beam's time at that size.

    python train/v32_dev.py fit     --device cuda        widths by time alone, on 40 boards per size (seed prefix 78)
    python train/v32_dev.py confirm --device cuda        the rule, on 120 other boards per size (seed prefix 79)

Item 38 adopted v28h with `--prefilter 1.2 --proxy head --tuned --chunk 4096` at W=1750 / 4400 in place of the plain
beam's 1000 / 2500, at equal time SUMMED over the six sizes. Item 40 made that search 0.68x as long with the same
solutions, and measured its time per size against the plain beam at W=1000: 1.26 / 1.11 / 0.83 / 0.77 / 0.54 / 0.51x
(5x5 ... 10x10). So the small sizes run over the plain beam's time and the large ones far under it. Here every size gets
its own width, fitted to the plain beam's time at that size, and the result is judged size by size. Fixed before any run:
  reference  v28_joint, plain beam: `--amp --blend 0 --K 12 --retry 0`, MIOpen FAST, default chunk, at W = L
             (L = 1000 and 2500: the two budgets every gate has used).
  arm        v28h: `--amp --blend 0 --K 12 --retry 0 --prefilter 1.2 --proxy head --tuned --chunk 4096`, at W_n(L).
  both       `--warmup` (the one-off loading of GPU kernels is outside the timed batches) and v27_dev.even_batch.
  time       per size: the arm's seconds summed over the boards kept / the reference's.
  fit        40 boards per size, seed prefix 78. Per L and size: first width round50(L x GUESS[n]) (from item 40's
             ratios, aiming at 0.97x); at most 4 widths; while a measured time is outside 0.94-1.00x the next width is
             the last one scaled to 0.97x (down to a multiple of 50, at least one step away). W_n(L) = the widest
             measured width with time <= 1.00x; none: stop, no result. Widths are chosen by time alone; the fit never
             looks at moves. fit.json keeps them.
  confirm    120 other boards per size, seed prefix 79; the reference at L and the arm at W_n(L), every size.
             Pass at L=1000: mean of the six sizes' changes <= -0.35% with its 95% interval below zero; no size above
             +0.10%. At L=2500: mean <= -0.20%; no size above +0.25%. Both: every size's time <= 1.05x and the summed
             time <= 1.02x. A pass at both: the default search becomes the arm at W_n(1000) / W_n(2500).
  unsolved   item 33's rule: a board either side leaves unsolved (within 3 x MD + 50 layers) is dropped from both sides
             at that size; more than 2 at one size: stop without a result.
  the number v25_dev.py's: the mean of the six sizes' changes in total moves, paired bootstrap interval (5,000 draws).
Every kept solution is replayed twice (v27_dev.verified_partial). A finished search is reused only for the same checkpoint,
boards and command (.stamp). The two stages' boards are checked to be disjoint. No benchmark board, DCA test row,
Korf-50, report_10x10 board or scramble is read. Run from the repo root.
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
from v27_dev import STEP, even_batch

REF, NET, ALPHA, CHUNK = "v28_joint", "v28h", 1.2, 4096
BUDGETS = (1000, 2500)
SEEDS = {"fit": 78, "confirm": 79}
COUNTS = {"fit": 40, "confirm": 120}
ITEM40 = {5: 1.255, 6: 1.105, 7: 0.829, 8: 0.768, 9: 0.539, 10: 0.508}     # fast W=1750 / plain W=1000, item 40
GUESS = {n: 1.75 * 0.97 / r for n, r in ITEM40.items()}                     # width per unit of L, aiming at 0.97x
TARGET, LOW, LIMIT, TRIES = 0.97, 0.94, 1.00, 4
RULE = {1000: dict(mean=-0.35, worst=0.10, interval=True), 2500: dict(mean=-0.20, worst=0.25, interval=False)}
SIZE_TIME, SUM_TIME, MAX_DROPPED = 1.05, 1.02, 2


def round50(x):
    return max(STEP, int(round(x / STEP)) * STEP)


def next_width(width, t):
    """The width scaled to TARGET x the reference's time: down to a multiple of 50, at least one step away."""
    w = int(width * TARGET / t / STEP + 1e-9) * STEP
    return min(w, width - STEP) if t > TARGET else max(w, width + STEP)


class Stage:
    def __init__(self, args, stage, others):
        self.args, self.dest, self.count = args, args.root / stage, args.counts[stage]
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
            for other in others:
                o = args.root / other / f.name
                if o.exists() and unique.intersection(map(tuple, compare.read_boards(o))):
                    sys.exit(f"{stage} shares a board with {other} at {n}x{n}")
            self.boards[n], self.starts[n], self.bhash[n] = f, starts, hashlib.sha256(f.read_bytes()).hexdigest()

    def search(self, n, arm, width):
        """One search (reused if its stamp matches). Returns (lengths, -1 where unsolved; seconds per board)."""
        a = self.args
        net, alpha = (NET, ALPHA) if arm else (REF, 0.0)
        out = self.dest / f"{'arm' if arm else 'ref'}_w{width}_{n}.csv"
        cmd = [sys.executable, "train/beam_gpu.py", self.boards[n], out, "--model", g.MODELS / f"{net}.pt", "--amp",
               "--blend", "0", "--W", str(width), "--K", "12", "--retry", "0", "--batch",
               str(even_batch(self.count, width, alpha)), "--device", a.device, "--warmup"]
        if arm:
            cmd += ["--prefilter", f"{ALPHA:g}", "--proxy", "head", "--tuned", "--chunk", str(CHUNK)]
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
        self.raw[arm, width, n] = res
        return res

    def ratio(self, n, L, w, quiet=True):
        """The arm at w against the reference at L, size n, on the boards both solved: (time ratio, kept mask)."""
        (La, sa), (Lb, sb) = self.raw[False, L, n], self.raw[True, w, n]
        keep = (La >= 0) & (Lb >= 0)
        gone = np.flatnonzero(~keep)
        if len(gone) and not quiet:
            who = "; ".join(f"board {i}: unsolved by {', '.join(m for m, L_ in (('reference', La), ('arm', Lb)) if L_[i] < 0)}"
                            for i in gone)
            print(f"L={L} {n}x{n}: {keep.sum()}/{len(keep)} boards used ({who})", flush=True)
        if len(gone) > MAX_DROPPED:
            sys.exit(f"More than {MAX_DROPPED} unsolved boards at {n}x{n}, L={L}. Stop without a result.")
        return float(sb[keep].sum() / sa[keep].sum()), keep


def fit(args):
    st = Stage(args, "fit", ())
    out = args.root / "fit" / "fit.json"
    out.write_text("{}")  # invalidate any previous fit before starting
    fp = {m: g.fingerprint(m) for m in (REF, NET)}
    widths, tried = {}, {}
    for L in BUDGETS:
        widths[str(L)], tried[str(L)] = {}, {}
        for n in SIZES:
            st.search(n, False, L)
            t_of, w = {}, round50(L * GUESS[n])
            for _ in range(TRIES):
                if w in t_of or w < STEP:
                    break
                st.search(n, True, w)
                t = t_of[w] = st.ratio(n, L, w)[0]
                print(f"L={L} {n}x{n}: width {w}, time {t:.3f}x the reference's", flush=True)
                if LOW <= t <= LIMIT:
                    break
                w = next_width(w, t)
            ok = [x for x, t in t_of.items() if t <= LIMIT]
            tried[str(L)][str(n)] = {str(x): round(t, 4) for x, t in t_of.items()}
            if not ok:
                (args.root / "fit" / "tried.json").write_text(json.dumps(tried, indent=1))
                sys.exit(f"No width within {LIMIT:g}x of the reference's time at {n}x{n}, L={L}. Stop without a result.")
            widths[str(L)][str(n)] = max(ok)
            print(f"L={L} {n}x{n}: W = {max(ok)} ({max(ok) / L:.2f}x L, time {t_of[max(ok)]:.3f}x)", flush=True)
    if any(g.fingerprint(m) != h for m, h in fp.items()):
        sys.exit("Checkpoint changed during the fit. Stop.")
    (args.root / "fit" / "tried.json").write_text(json.dumps(tried, indent=1))
    out.write_text(json.dumps({"widths": widths, **fp}, indent=1))
    for L in BUDGETS:
        print(f"widths for L={L}: " + " / ".join(f"{widths[str(L)][str(n)]}" for n in SIZES) + " (5x5 ... 10x10)")
    print("fit done")


def confirm(args):
    f = args.root / "fit" / "fit.json"
    fitted = json.loads(f.read_text()) if f.exists() else {}
    if not fitted.get("widths"):
        sys.exit("No fit. Run `v32_dev.py fit` first. Stop.")
    if any(fitted.get(m) != g.fingerprint(m) for m in (REF, NET)):
        sys.exit("Checkpoint changed since the fit. Stop.")
    st = Stage(args, "confirm", ("fit",))
    good, result = True, {}
    for L in BUDGETS:
        rule, runs, per, sa, sb = RULE[L], {}, [], 0.0, 0.0
        for n in SIZES:
            w = fitted["widths"][str(L)][str(n)]
            st.search(n, False, L)
            st.search(n, True, w)
            t, keep = st.ratio(n, L, w, quiet=False)
            (La, a_s), (Lb, b_s) = st.raw[False, L, n], st.raw[True, w, n]
            runs[L, n, REF] = (La[keep], float(a_s[keep].sum()))
            runs[L, n, "per-size"] = (Lb[keep], float(b_s[keep].sum()))
            per.append(t)
            sa, sb = sa + float(a_s[keep].sum()), sb + float(b_s[keep].sum())
        print(f"per-size widths vs {REF} W={L}: time per size " + " / ".join(f"{x:.3f}x" for x in per)
              + f" (5x5 ... 10x10), summed {sb / sa:.3f}x")
        mean, ci, worst, _ = report(runs, L, "per-size", REF)
        ok = (mean <= rule["mean"] and worst <= rule["worst"] and max(per) <= SIZE_TIME and sb / sa <= SUM_TIME
              and (ci[1] < 0 if rule["interval"] else True))
        print(f"  L={L}: {'meets' if ok else 'misses'} the rule")
        good &= ok
        result[str(L)] = dict(change=round(mean, 4), low=round(ci[0], 4), high=round(ci[1], 4), worst=round(worst, 4),
                              time=round(sb / sa, 4), time_per_size=[round(x, 4) for x in per], passed=bool(ok))
    (args.root / "confirm" / "result.json").write_text(json.dumps({"widths": fitted["widths"], **result}, indent=1))
    if not good:
        sys.exit("No pass. Keep the search as it is (W=1750 / 4400 at every size).")
    print("confirm pass: per-size widths " + "; ".join(
        f"L={L}: " + " / ".join(str(fitted["widths"][str(L)][str(n)]) for n in SIZES) for L in BUDGETS))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["fit", "confirm"])
    ap.add_argument("--root", type=Path, default=Path("train/data/v32"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    ap.add_argument("--fit-boards", type=int, default=COUNTS["fit"])
    ap.add_argument("--confirm-boards", type=int, default=COUNTS["confirm"])
    ap.add_argument("--minutes", type=float, default=300, help="time budget of the stage")
    args = ap.parse_args(argv)
    args.counts = {"fit": args.fit_boards, "confirm": args.confirm_boards}
    args.root.mkdir(parents=True, exist_ok=True)
    (fit if args.stage == "fit" else confirm)(args)


if __name__ == "__main__":
    main()
