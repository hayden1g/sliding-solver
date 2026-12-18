"""Run or resume v31 from the populated repo root. See V31_DESIGN.md.

Search every trunk with its own move head under item 38's adopted settings.
Only the lowest passing pilot mean advances. No width fitting or second choice.
"""
import argparse
import csv
from itertools import combinations
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import compare
from data import read_spd1
from v21_dev import digest
import v24
import v24_dev
from v25_dev import SIZES, report
import v27_dev as v27
import v31 as v

REF = "v28"
BOARDS = {"pilot": (80, 100), "full": (81, 120)}
PILOT = {1750: -.20}
FULL = {1750: -.25, 4400: -.10}
ALPHA, MAX_DROPPED = 1.2, 2


def board_files(omit=()):
    """Like v28_data, but include v28's own jobs and skip the owner's scrambles."""
    skip = {v.ROOT / stage / f"dev_{n}.txt" for stage in BOARDS for n in SIZES}
    skip.update(omit)
    for root in (Path("train/data"), Path("train/ext")):
        for path in sorted(root.rglob("*.txt")):
            name = path.relative_to(root).as_posix().lower()
            if (path in skip or path.is_symlink() or not path.is_file()
                    or re.search(r"scramble|korf|report|(?:^|[._/-])test|benchmark|solution|(?:^|/)results/", name)
                    or name.startswith("queue/") or name.endswith((".out.txt", ".log.txt", ".ufdb.txt"))):
                continue
            yield path


def prior_starts(omit=()):
    seen = set()
    for binary, train_list in v24.DCA.items():
        seen.update(map(tuple, v24.check_split(v24.DATA / binary, train_list)))
    for path in board_files(omit):
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if re.fullmatch(r"[0-9/\s]+", line):
                    row = tuple(map(int, line.replace("/", " ").split()))
                    if len(row) in (25, 36, 49, 64, 81, 100):
                        seen.add(row)
    return seen


def checked_starts():
    """Exclude every old layer start and twin against all other permitted lists."""
    sources = v.layer_lists()
    seen = prior_starts(omit=sources)
    # The legacy path files can have multiple text exports of the same start.
    # Require coverage of each binary start before checking the layer archives.
    for name in sorted(v24.UPPER - set(v24.DCA)):
        d = read_spd1(v24.DATA / name)
        first = np.r_[True, d["board"][1:] != d["board"][:-1]]
        if not all(tuple(row) in seen for row in d["cells"][first]):
            raise ValueError(f"unaccounted training start in {name}")
    total = 0
    for path, archive in sources.items():
        starts = compare.read_boards(path)
        with np.load(archive) as z:
            n = int(z["n"])
            if not np.array_equal(np.unique(z["board"]), np.arange(len(starts))):
                raise ValueError(f"wrong source ids in {archive}")
        v24_dev.add_starts(seen, starts, n, len(starts))
        total += len(starts)
    print(f"{len(sources)} layer lists, {total} native starts and their transposes disjoint", flush=True)
    return seen


def generate(job, stage, seen):
    prefix, count = BOARDS[stage]
    dest = v.ROOT / stage
    dest.mkdir(exist_ok=True)
    paths = {}
    for n in SIZES:
        path = dest / f"dev_{n}.txt"
        cached = job.cached(path)
        if not cached:
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(b"")  # gen_data boards can fail to write without a nonzero exit
            seed = prefix * 10**11 + n * 10**9
            job.run([job.generator, "boards", str(n), str(count), str(seed), tmp])
            tmp.replace(path)
        v24_dev.add_starts(seen, compare.read_boards(path), n, count)
        if not cached:
            job.seal(path)
        paths[n] = path
    return paths


def replay(out, path, n, generator):
    boards = compare.read_boards(path)
    lengths, secs = v27.verified_partial(out, boards, n, generator, path)
    # Only a genuinely empty failure may be dropped. An invalid path, flag or
    # stored length is a broken result, even if both verifiers skipped the row.
    with out.open(newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["id"])
            solved = lengths[i] >= 0
            if (row["valid"] != ("1" if solved else "0")
                    or bool(row["solution"]) != solved
                    or int(row["moves"]) != len(row["solution"])):
                raise ValueError(f"{out}: invalid solution or stored length for board {i}")
    keep = lengths >= 0
    if keep.any():
        moves = lengths[keep]
        md = np.array([compare.manhattan(b, n) for b in boards])[keep]
        print(f"{out.stem}: {len(moves)}/{len(boards)} solved, mean {moves.mean():.2f}, "
              f"moves/MD {moves.sum()/md.sum():.4f}, median {np.median(moves/md):.4f}", flush=True)
    return lengths, secs


def search(job, path, n, name, model, width):
    out = path.parent / f"{name}_w{width}_{n}.csv"
    batch = v27.even_batch(len(compare.read_boards(path)), width, ALPHA)
    cmd = [sys.executable, "-B", "-u", "train/beam_gpu.py", path, out, "--model", model,
           "--amp", "--blend", "0", "--W", str(width), "--K", "12", "--retry", "0", "--views", "1",
           "--batch", str(batch), "--prefilter", str(ALPHA), "--proxy", "head",
           "--tuned", "--chunk", "4096", "--device", "cuda"]
    stamp = out.with_suffix(".stamp")
    hashes = digest([path, model])
    pinned = job.state["inputs"] | job.state["done"]
    if any(pinned.get(k) != h for k, h in hashes.items()):
        raise ValueError(f"untracked or changed search input for {out}")
    want = dict(model=hashes[str(model)], boards=hashes[str(path)], cmd=list(map(str, cmd)))
    cached = job.cached(out, stamp)
    if cached:
        if json.loads(stamp.read_text()) != want:
            raise ValueError(f"wrong search stamp for {out}")
    else:
        print(f"searching {out}", flush=True)
        out.write_bytes(b"")
        job.run(cmd, stdout=subprocess.DEVNULL)
    result = replay(out, path, n, job.generator)
    if digest([path, model]) != hashes:
        raise ValueError(f"search input changed during {out}")
    if not cached:
        stamp.write_text(json.dumps(want))
        job.seal(out, stamp)
    return result


def searches(job, paths, heads, winner):
    names = (REF, *v.ARMS) if winner is None else (REF, winner)
    widths = PILOT if winner is None else FULL
    return {(w, n, name): search(job, paths[n], n, name, heads[name], w)
            for n in SIZES for w in widths for name in names}


def pair(raw, width, name, ref):
    """Drop the union of failures in this pair only, in both moves and time."""
    runs = {}
    for n in SIZES:
        a, b = (raw[width, n, m][0] for m in (name, ref))
        keep = (a >= 0) & (b >= 0)
        gone = np.flatnonzero(~keep)
        if len(gone):
            who = "; ".join(f"board {i} unsolved by " + ", ".join(
                m for m, lengths in ((name, a), (ref, b)) if lengths[i] < 0) for i in gone)
            print(f"{name} vs {ref} W={width} {n}x{n}: {keep.sum()}/{len(keep)} used ({who})", flush=True)
        if len(gone) > MAX_DROPPED:
            return None
        for m in (name, ref):
            lengths, secs = raw[width, n, m]
            runs[width, n, m] = lengths[keep], float(secs[keep].sum())
    return runs


def assess(raw, winner=None):
    pilot = winner is None
    passing, arms = [], {}
    for name in (v.ARMS if pilot else (winner,)):
        stats, good = {}, True
        for w, limit in (PILOT if pilot else FULL).items():
            runs = pair(raw, w, name, REF)
            if runs is None:
                if not pilot:
                    raise SystemExit(f"More than {MAX_DROPPED} dropped at one size, W={w}. No result.")
                print(f"{name}: more than {MAX_DROPPED} dropped at one size")
                good = False
                break
            mean, ci, worst, ratio = report(runs, w, name, REF)
            stats[str(w)] = dict(mean=mean, interval=list(map(float, ci)), worst=worst, time=ratio)
            # Allow floating point summation error at inclusive bounds. The
            # interval endpoint must be strictly below zero at full W=1750.
            good &= (mean <= limit + 1e-14 and worst <= .50 and ratio <= 1.03 + 1e-14
                     and (pilot or w != 1750 or ci[1] < 0))
        arms[name] = dict(passed=bool(good), widths=stats)
        if good:
            passing.append((stats["1750"]["mean"], name))
        print(f"{name}: {'meets' if good else 'misses'} the {'pilot' if pilot else 'full'} rule")
    if pilot:
        for ref, name in combinations(v.ARMS, 2):
            print(f"report only: {name} vs {ref}")
            runs = pair(raw, 1750, name, ref)
            if runs is not None:
                report(runs, 1750, name, ref)
    return dict(reference=REF, winner=min(passing)[1] if passing else None, arms=arms)


def decision(job, stage, result):
    # Recheck all starts through this stage, even when resuming a finished job.
    seen = checked_starts()
    for phase, (_, count) in BOARDS.items():
        for n in SIZES:
            path = v.ROOT / phase / f"dev_{n}.txt"
            v24_dev.add_starts(seen, compare.read_boards(path), n, count)
        if phase == stage:
            break
    job.verify()
    job.remaining()
    if job.state["gates"].setdefault(stage, result) != result:
        raise ValueError(f"inconsistent {stage} decision")
    job.save()
    if not result["winner"]:
        raise SystemExit(f"{stage} missed. Keep v28h.")
    print(f"{stage} pass: {result['winner']}", flush=True)


def run(generator):
    # beam_gpu --tuned removes FAST and selects the repo's own kernel database.
    os.environ["MIOPEN_FIND_MODE"] = "FAST"
    for key in ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR", "SLIDING_TUNED"):
        os.environ.pop(key, None)
    job = v.Job(generator)
    v.validate_inputs()
    seen = checked_starts()
    paths = generate(job, "pilot", seen)
    heads = v.ensure_heads(job)
    job.verify()
    winner = None
    for stage in BOARDS:
        job.remaining()
        job.phase = stage
        if stage == "full":
            paths = generate(job, stage, seen)
        result = assess(searches(job, paths, heads, winner), winner)
        decision(job, stage, result)
        winner = result["winner"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", choices=["cuda"], required=True)
    run(ap.parse_args().generator)
