"""Dev gate for candidate nets against v16s on fresh dev boards: v20_dev.py (= the v18 gate) with three additions.

    python train/v22_dev.py pilot --arms v22f1,v22f2 --also v22c0,v20a --device cuda
    python train/v22_dev.py full --arms v22f1,v22f2,v22r --also v22c0 --device cuda     only after a pilot pass

--also NETS         run and reported exactly like the arms, but they can never win or pass (controls, references).
--control NET       one of --also: each arm is also compared with it (same paired bootstrap), report only.
reuse               a search whose CSV is already there for the same checkpoint and the same boards is not run again
                    (a .stamp file beside the CSV holds both hashes); the CSV is still replayed and verified in full.
Run from the repo root. Everything that decides is v18_dev's, unchanged: both replays of every solution (`verified`), the
paired bootstrap (`pooled`) and the thresholds (`assess`; V18_DESIGN.md "What counts as success"). Boards: seed prefixes
49 (pilot) and 50 (full), never used before. No benchmark board, DCA test row, Korf-50 or report_10x10 board is read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import compare
import v18_dev as g

LARGE = g.LARGE


def against(runs, width, name, ref):
    """name against ref instead of v16s: g.pooled on the two nets' runs (8x8-10x10, same boards)."""
    two = {(width, n, m): runs[width, n, r] for n in LARGE for m, r in ((name, name), ("v16s", ref))}
    return g.pooled(two, width, name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "full"])
    ap.add_argument("--arms", required=True, help="comma-separated checkpoint names in train/models (without .pt)")
    ap.add_argument("--also", default="", help="comma-separated nets run and reported but never chosen")
    ap.add_argument("--control", default="", help="one of --also: every arm is also compared with it (report only)")
    ap.add_argument("--root", type=Path, default=Path("train/data/v22"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    ap.add_argument("--pilot-boards", type=int, default=100)
    ap.add_argument("--full-boards", type=int, default=120)
    args = ap.parse_args(argv)
    arms = args.arms.split(",")
    also = [a for a in args.also.split(",") if a]
    if "v16s" in arms + also or len(set(arms + also)) != len(arms + also) or not all(arms):
        sys.exit("--arms / --also: distinct names, without the baseline v16s")
    if args.control and args.control not in also:
        sys.exit("--control must be one of --also")
    pilot = args.stage == "pilot"
    deadline = time.monotonic() + (150 if pilot else 480) * 60
    dest = args.root / args.stage
    dest.mkdir(parents=True, exist_ok=True)
    choice = args.root / "pilot" / "choice.json"
    if pilot:
        choice.write_text("{}")  # invalidate any previous pass before starting
        cand, count = arms, args.pilot_boards
    else:
        passed = json.loads(choice.read_text()) if choice.exists() else {}
        if passed.get("winner") not in arms:
            sys.exit("No pilot pass. Stop.")
        cand, count = [passed["winner"]], args.full_boards
        if any(m not in passed or g.fingerprint(m) != passed[m] for m in ["v16s"] + cand + also):
            sys.exit("Checkpoint changed since pilot. Stop.")
    names = ["v16s"] + cand + also
    hashes = {m: g.fingerprint(m) for m in names}
    runs = {}
    for n in (LARGE if pilot else range(5, 11)):
        boards = dest / f"dev_{n}.txt"
        seed = (49 if pilot else 50) * 10**11 + n * 10**9
        subprocess.run([args.generator, "boards", str(n), str(count), str(seed), boards], check=True)
        starts = compare.read_boards(boards)
        unique = set(map(tuple, starts))
        if len(starts) != count or len(unique) != count or any(len(b) != n * n for b in starts):
            sys.exit(f"Bad dev set {boards}")
        if not pilot and n in LARGE and unique.intersection(map(tuple, compare.read_boards(choice.parent / boards.name))):
            sys.exit(f"Pilot overlap at {n}x{n}")
        bhash = hashlib.sha256(boards.read_bytes()).hexdigest()
        for w in ([1000] if pilot or n < 8 else [1000, 2500]):
            for name in names:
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
        pct, good = g.assess(runs, name, pilot)
        if good:
            passing.append((pct, name))
        if args.control:
            for w in ([1000] if pilot else [1000, 2500]):
                p, ci = against(runs, w, name, args.control)
                print(f"  {name} vs {args.control} (control) W={w}: 8-10 pooled {p:+.3f}% "
                      f"(95% paired bootstrap {ci[0]:+.3f} to {ci[1]:+.3f}%)")
    for name in also:
        print(f"report only, cannot pass: {name}")
        g.assess(runs, name, pilot)
    if not passing:
        sys.exit("No pass. Keep v16s.")
    winner = min(passing)[1]
    if pilot:
        choice.write_text(json.dumps({"winner": winner, **hashes}))
    print(f"{args.stage} pass: {winner}")


if __name__ == "__main__":
    main()
