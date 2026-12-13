"""Dev gate for one or more candidate nets against v16s, on fresh dev boards (the v18 gate, any arm names).

    python train/v20_dev.py pilot --arms v20a --device cuda     60 new boards each at 8x8-10x10, W=1000
    python train/v20_dev.py full --arms v20a --device cuda      only after a pilot pass: the pilot's winner, unchanged,
                                                                on 120 other new boards per size at 5x5-10x10
                                                                (W=1000, and W=2500 at 8x8-10x10)
Run from the repo root. Everything that decides is v18_dev's, unchanged: both replays of every solution (`verified`),
the paired bootstrap (`pooled`) and the predeclared thresholds (`assess`; see V18_DESIGN.md "What counts as success").
Only the names, the board seeds (prefix 42 / 43, never used before) and the number of boards differ. No benchmark
board, DCA test row, Korf-50 or report_10x10 board is read.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import compare
import v18_dev as g

LARGE = g.LARGE


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "full"])
    ap.add_argument("--arms", required=True, help="comma-separated checkpoint names in train/models (without .pt)")
    ap.add_argument("--root", type=Path, default=Path("train/data/v20"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    ap.add_argument("--pilot-boards", type=int, default=60)
    ap.add_argument("--full-boards", type=int, default=120)
    args = ap.parse_args(argv)
    arms = args.arms.split(",")
    if "v16s" in arms or len(set(arms)) != len(arms) or not all(arms):
        sys.exit("--arms: distinct candidate names, without the baseline v16s")
    pilot = args.stage == "pilot"
    deadline = time.monotonic() + (90 if pilot else 480) * 60
    dest = args.root / args.stage
    dest.mkdir(parents=True, exist_ok=True)
    choice = args.root / "pilot" / "choice.json"
    if pilot:
        choice.write_text("{}")  # invalidate any previous pass before starting
        names, count = ["v16s"] + arms, args.pilot_boards
    else:
        passed = json.loads(choice.read_text()) if choice.exists() else {}
        if passed.get("winner") not in arms:
            sys.exit("No pilot pass. Stop.")
        names, count = ["v16s", passed["winner"]], args.full_boards
        if any(g.fingerprint(m) != passed[m] for m in names):
            sys.exit("Checkpoint changed since pilot. Stop.")
    hashes = {m: g.fingerprint(m) for m in names}
    runs = {}
    for n in (LARGE if pilot else range(5, 11)):
        boards = dest / f"dev_{n}.txt"
        seed = (42 if pilot else 43) * 10**11 + n * 10**9
        subprocess.run([args.generator, "boards", str(n), str(count), str(seed), boards], check=True)
        starts = compare.read_boards(boards)
        unique = set(map(tuple, starts))
        if len(starts) != count or len(unique) != count or any(len(b) != n * n for b in starts):
            sys.exit(f"Bad dev set {boards}")
        if not pilot and n in LARGE and unique.intersection(map(tuple, compare.read_boards(choice.parent / boards.name))):
            sys.exit(f"Pilot overlap at {n}x{n}")
        for w in ([1000] if pilot or n < 8 else [1000, 2500]):
            for name in names:
                out = dest / f"{name}_w{w}_{n}.csv"
                cmd = [sys.executable, "train/beam_gpu.py", boards, out, "--model", g.MODELS / f"{name}.pt",
                       "--amp", "--blend", "0", "--W", str(w), "--K", "12", "--retry", "0", "--device", args.device]
                try:
                    subprocess.run(cmd, check=True, timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    sys.exit(f"{args.stage} time budget exhausted. Stop without a result.")
                runs[w, n, name] = g.verified(out, starts, n, args.generator)
    if any(g.fingerprint(m) != hashes[m] for m in names):
        sys.exit("Checkpoint changed during search. Stop.")
    passing = []
    for name in names[1:]:
        pct, good = g.assess(runs, name, pilot)
        if good:
            passing.append((pct, name))
    if not passing:
        sys.exit("No pass. Keep v16s.")
    winner = min(passing)[1]
    if pilot:
        choice.write_text(json.dumps({"winner": winner, **hashes}))
    print(f"{args.stage} pass: {winner}")


if __name__ == "__main__":
    main()
