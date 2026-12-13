"""Run from the repo root: v19_dev.py pilot --device cuda, then full only on a pass."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

import compare
from v18_dev import LARGE, MODELS, assess, fingerprint, verified

ROOT = Path("train/data/v19")
PILOT = "v19_pilot"
SIZES = range(5, 11)


def exclude(seen, boards, n, count):
    keys = set(map(tuple, boards))
    if (len(keys) != count or len(boards) != count
            or any(sorted(b) != list(range(n*n)) for b in keys)):
        raise ValueError(f"bad starts at {n}x{n}")
    if seen.intersection(keys):
        raise ValueError(f"start overlap at {n}x{n}")
    seen.update(keys)


def old_starts():
    # Exclusion only. Never load any labels, scores or solutions from the report sets.
    seen = set()
    for folder in (Path("data"), Path("train/ext"), ROOT.parent, ROOT.parent / "v18"):
        paths = folder.rglob("*.txt") if folder.name == "v18" else folder.glob("*.txt")
        for path in paths:
            with path.open(errors="ignore") as f:
                for line in f:
                    if line.count("/") >= 4 and all(c in "0123456789 /" for c in line.strip()):
                        seen.add(tuple(map(int, line.replace("/", " ").split())))
    return seen


def generate(dest, pilot, generator):
    seen = old_starts()
    if not pilot:
        for n in LARGE:
            for kind, count in (("train", 100), ("dev", 60)):
                exclude(seen, compare.read_boards(ROOT / "pilot" / f"{kind}_{n}.txt"), n, count)
    with tempfile.TemporaryDirectory() as tmp:
        def make(kind, n, count, seed):
            # A fresh path each time: gen_data boards does not check output stream errors.
            path = Path(tmp) / f"{kind}_{n}.txt"
            subprocess.run([generator, "boards", str(n), str(count), str(seed), path], check=True)
            exclude(seen, compare.read_boards(path), n, count)
            (dest / path.name).write_bytes(path.read_bytes())

        for n in (LARGE if pilot else SIZES):
            if n in LARGE:
                make("train", n, 100 if pilot else 500, 35 * 10**11 + n * 10**9 + (0 if pilot else 100))
            make("dev", n, 60 if pilot else 200, (36 if pilot else 37) * 10**11 + n * 10**9)


def prepare(dest, pilot, name, device, generator):
    """Run separately so the dev beam gets all GPU memory back."""
    import model
    import v18
    import v19
    import v19_data as data

    net = model.load(MODELS / "v16s.pt", device)
    if net.cfg != {"ch": 32, "blocks": 8}:
        raise ValueError("expected v16s")
    # Check all six inputs before spending time on the source beams.
    life = {n: v19.anchors(ROOT.parent / f"life_{n}x{n}.npz", n) for n in SIZES}
    sets = {}
    for n in LARGE:
        parts = []
        for folder, first in ([(dest, 0)] if pilot else [(ROOT / "pilot", 0), (dest, 100)]):
            starts = np.array(compare.read_boards(folder / f"train_{n}.txt"), np.uint8)
            path = folder / f"out_{n}.npz"
            if folder == dest:
                data.collect(path, starts, first, n, net, device, generator)
            parts.append(data.read(path, starts, first, n, generator))
        sets[n] = (*map(np.concatenate, zip(*parts)), v18.GAPS[n])
    v19.fit(net, sets, life, MODELS / f"{name}.pt")


def pilot_files():
    folder = ROOT / "pilot"
    files = [MODELS / f"{m}.pt" for m in ("v16s", PILOT)]
    files += [ROOT.parent / f"life_{n}x{n}.npz" for n in SIZES]
    for n in LARGE:
        files += [folder / f for f in (f"train_{n}.txt", f"dev_{n}.txt", f"out_{n}.npz")]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def require_pass(marker):
    stamp = json.loads(marker.read_text()) if marker.exists() else {}
    if not stamp or stamp != pilot_files():
        sys.exit("Missing pilot pass or changed inputs. Stop.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("pilot", "full"))
    ap.add_argument("--device", required=True, choices=("cuda", "cpu"))
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    args = ap.parse_args()
    pilot = args.stage == "pilot"
    name = PILOT if pilot else "v19"
    deadline = time.monotonic() + (120 if pilot else 600) * 60
    dest = ROOT / args.stage
    dest.mkdir(parents=True, exist_ok=True)
    marker = ROOT / "pilot" / "pass.json"
    if pilot:
        marker.write_text("{}")
    else:
        require_pass(marker)
    base = fingerprint("v16s")
    generate(dest, pilot, args.generator)
    worker = mp.get_context("spawn").Process(target=prepare, args=(dest, pilot, name, args.device, args.generator))
    worker.start()
    worker.join(max(0, deadline - time.monotonic()))
    if worker.is_alive():
        worker.kill()
        worker.join()
        sys.exit("Preparation exceeded time budget. Stop without a result.")
    if worker.exitcode != 0:
        sys.exit("Preparation failed. Stop without a result.")

    hashes = {"v16s": base, name: fingerprint(name)}
    runs = {}
    for w in ([1000] if pilot else [1000, 2500]):
        count = 60 if pilot else (200 if w == 1000 else 120)
        for n in (LARGE if pilot or w == 2500 else SIZES):
            path = dest / f"dev_{n}.txt"
            boards = compare.read_boards(path)[:count]
            if len(boards) != count:
                sys.exit(f"Missing dev boards in {path}. Stop.")
            for m in hashes:
                out = dest / f"{m}_w{w}_{n}.csv"
                cmd = [sys.executable, "train/beam_gpu.py", path, out, "--model", MODELS / f"{m}.pt",
                       "--amp", "--blend", "0", "--W", str(w), "--K", "12", "--retry", "0",
                       "--device", args.device, "--count", str(count)]
                try:
                    subprocess.run(cmd, check=True, timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    sys.exit("Search exceeded time budget. Stop without a result.")
                runs[w, n, m] = verified(out, boards, n, args.generator)
    if any(fingerprint(m) != h for m, h in hashes.items()):
        sys.exit("Checkpoint changed. Stop.")
    if not pilot:
        require_pass(marker)
    if not assess(runs, name, pilot)[1]:
        sys.exit("No pass. Keep v16s.")
    if time.monotonic() > deadline:
        sys.exit("Time budget exceeded. Stop without a result.")
    if pilot:
        marker.write_text(json.dumps(pilot_files(), indent=2))
    print(f"{args.stage} pass: {name}")


if __name__ == "__main__":
    main()
