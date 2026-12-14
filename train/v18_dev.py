"""Run v18 on fresh dev boards, recheck both replays and apply the predeclared gates.

Run from the repo root after v18.py, first with 'pilot', then 'full' only on a pass.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

import compare
from data import read_spd1

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import replay  # noqa: E402

ROOT = Path("train/data/v18")
MODELS = Path("train/models")
LARGE = (8, 9, 10)


def verified(path, boards, n, generator, *, board_file=None):
    """Require one replay per start. gen_data path calls sp::verify but can silently skip rows."""
    count = len(boards)
    lengths = np.full(count, -1, dtype=np.int64)
    seen = set()
    seconds = 0.0
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["id"])
            if not 0 <= i < count or i in seen:
                raise ValueError(f"{path}: duplicate or invalid id {i}")
            seen.add(i)
            dt = float(row["seconds"])
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError(f"{path}: invalid timing for {i}")
            seconds += dt
            s = row["solution"]
            if row["valid"] == "1" and not set(s).difference("UDLR") and replay(boards[i], n, s):
                lengths[i] = len(s)
    solved = int((lengths >= 0).sum())
    if solved != count:
        raise ValueError(f"{path}: only {solved}/{count} verified")
    with tempfile.TemporaryDirectory() as tmp:
        # Normalize CRLF for gen_data's simple CSV reader on non-Windows hosts.
        clean, out = Path(tmp) / "run.csv", Path(tmp) / "verify.bin"
        clean.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        subprocess.run([generator, "path", board_file or path.parent / f"dev_{n}.txt", clean, out], check=True)
        d = read_spd1(out)
        ids, idx = np.unique(d["board"], return_index=True)
        if (not np.array_equal(ids, np.arange(count)) or not np.array_equal(d["label"][idx], lengths)
                or not np.array_equal(d["cells"][idx], boards)):
            raise ValueError(f"{path}: C++ verification disagrees")
    md = np.array([compare.manhattan(b, n) for b in boards])
    print(f"{path.stem}: {solved}/{count} verified, mean {lengths.mean():.2f}, "
          f"moves/MD {lengths.sum()/md.sum():.4f}, median {np.median(lengths/md):.4f}, "
          f"{seconds/count:.3f} s/board", flush=True)
    return lengths, seconds


def change(ours, ref):
    return 100 * (np.sum(ours) - np.sum(ref)) / np.sum(ref)


def pooled(runs, width, name, *, reference="v16s"):
    """Paired, stratified by size, with each sampled board contributing both lengths."""
    rng = np.random.default_rng(18)
    sums = np.zeros((2, 5000))
    totals = np.zeros(2)
    for n in LARGE:
        pair = np.stack([runs[width, n, m][0] for m in (name, reference)])
        totals += pair.sum(1)
        picks = rng.integers(pair.shape[1], size=(5000, pair.shape[1]))
        sums += pair[:, picks].sum(2)
    interval = np.percentile(100 * (sums[0] / sums[1] - 1), [2.5, 97.5])
    return change(*totals), interval


def assess(runs, name, pilot, *, reference="v16s"):
    good = True
    for width in ([1000] if pilot else [1000, 2500]):
        delta = {}
        for n in (LARGE if pilot or width == 2500 else range(5, 11)):
            x, _ = runs[width, n, name]
            y, _ = runs[width, n, reference]
            delta[n] = change(x, y)
            print(f"{name} vs {reference} W={width} {n}x{n}: {delta[n]:+.3f}%, "
                  f"short/equal/long {(x < y).sum()}/{(x == y).sum()}/{(x > y).sum()}")
        pct, ci = pooled(runs, width, name, reference=reference)
        secs = [sum(runs[width, n, m][1] for n in LARGE) for m in (name, reference)]
        time_ratio = secs[0] / secs[1]
        print(f"  8-10 pooled {pct:+.3f}% (95% paired bootstrap {ci[0]:+.3f} to {ci[1]:+.3f}%), "
              f"time {time_ratio:.3f}x")
        good &= max(delta.values()) <= 0.5 and time_ratio <= (1.10 if pilot else 1.05)
        if width == 1000:
            primary = pct
            if pilot:
                good &= pct <= -0.40 and sum(delta[n] < 0 for n in LARGE) >= 2
            else:
                good &= pct <= -0.65 and ci[1] < 0 and sum(delta[n] <= -0.5 for n in LARGE) >= 2
        else:
            good &= pct <= -0.30
    return primary, bool(good)


def fingerprint(name):
    return hashlib.sha256((MODELS / f"{name}.pt").read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["pilot", "full"])
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    args = ap.parse_args()
    pilot = args.stage == "pilot"
    deadline = time.monotonic() + (75 if pilot else 480) * 60
    dest = ROOT / args.stage
    dest.mkdir(parents=True, exist_ok=True)
    choice = ROOT / "pilot" / "choice.json"
    if pilot:
        choice.write_text("{}")  # invalidate any previous pass before starting
        names, count = ["v16s", "v18a", "v18b"], 60
    else:
        passed = json.loads(choice.read_text()) if choice.exists() else {}
        if passed.get("winner") not in ("v18a", "v18b"):
            sys.exit("No pilot pass. Stop.")
        names, count = ["v16s", passed["winner"]], 200
        if any(fingerprint(m) != passed[m] for m in names):
            sys.exit("Checkpoint changed since pilot. Stop.")
    hashes = {m: fingerprint(m) for m in names}
    runs = {}
    for n in (LARGE if pilot else range(5, 11)):
        boards = dest / f"dev_{n}.txt"
        seed = (33 if pilot else 34) * 10**11 + n * 10**9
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
                cmd = [sys.executable, "train/beam_gpu.py", boards, out, "--model", MODELS / f"{name}.pt",
                       "--amp", "--blend", "0", "--W", str(w), "--K", "12", "--retry", "0", "--device", args.device]
                try:
                    subprocess.run(cmd, check=True, timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    sys.exit(f"{args.stage} time budget exhausted. Stop without a result.")
                runs[w, n, name] = verified(out, starts, n, args.generator)
    if any(fingerprint(m) != hashes[m] for m in names):
        sys.exit("Checkpoint changed during search. Stop.")
    passing = []
    for name in names[1:]:
        pct, good = assess(runs, name, pilot)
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
