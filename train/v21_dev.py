"""Run v21 from the repository root, pilot first and full only on a pass."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import compare
import v18_dev as gate
from v19_dev import exclude
from v21 import DATA, LARGE, MODELS, original, recipe
from xsearch import PUZZLE_DIR

ROOT = DATA / "v21"
PAIR = ("v16s", "v21")
PILOT = PAIR + ("v20a", "v21_plain")
REPLICAS = ("v21_zero", "v21_quarter", "v21_repeat")


def board_path(pilot, n):
    return ROOT / ("v21_pilot" if pilot else "v21_full") / f"v21_dev_{n}.txt"


def digest(paths):
    hashes = {}
    for p in paths:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        hashes[str(p)] = h.hexdigest()
    return hashes


def inputs(device):
    a = recipe(original()["args"], "v21", device)
    files = [MODELS / "v16s.pt", MODELS / "v20a.pt"]
    files += [DATA / f"wl_boards_{n}x{n}.txt" for n in LARGE]
    files += [Path(p.split("@")[0]) for p in a.exact + a.upper + a.layers]
    files += [Path(p) for p in a.teacher_ens.split(",")]
    files.append(Path(a.teacher_file[0].split("=", 1)[1]))
    fork = Path(a.teacher[4:])
    files += [fork / "saved_models" / sub / "current" / "model_state_dict.pt" for sub in PUZZLE_DIR.values()]
    return files


def snapshot(files, device):
    return {"device": device, "inputs": digest(files),
            "pilot": digest([MODELS / f"{m}.pt" for m in ("v21", "v21_plain")]
                            + [board_path(True, n) for n in LARGE])}


def require_pass(marker, files, device):
    stamp = json.loads(marker.read_text()) if marker.is_file() else {}
    if not stamp or stamp != snapshot(files, device):
        sys.exit("Missing pilot pass or changed inputs. Stop.")
    return stamp


def generate(pilot, generator):
    seen = set()
    for n in LARGE:
        for b in compare.read_boards(DATA / f"wl_boards_{n}x{n}.txt"):
            seen.add(tuple(b))
        if not pilot:
            exclude(seen, compare.read_boards(board_path(True, n)), n, 60)
    count, prefix = (60, 45) if pilot else (100, 46)
    with tempfile.TemporaryDirectory(prefix="v21_") as tmp:
        for n in (LARGE if pilot else range(5, 11)):
            path = board_path(pilot, n)
            fresh = Path(tmp) / path.name
            seed = prefix * 10**11 + n * 10**9
            subprocess.run([generator, "boards", str(n), str(count), str(seed), fresh], check=True)
            exclude(seen, compare.read_boards(fresh), n, count)
            path.write_bytes(fresh.read_bytes())


def searches(pilot):
    for n in (LARGE if pilot else range(5, 11)):
        names = PILOT if pilot else (PAIR if n < 8 else PILOT + REPLICAS)
        yield n, 1000, 60 if pilot else 100, names
    if not pilot:
        for n in LARGE:
            yield n, 2500, 80, PAIR


def assess(runs, pilot):
    primary = gate.assess(runs, "v21", pilot)[1]
    old, _ = gate.assess(runs, "v20a", True)
    parent, _ = gate.assess(runs, "v21", True, reference="v20a")
    extra, _ = gate.assess(runs, "v21", True, reference="v21_plain")
    if pilot:
        return primary and parent <= -.10 and extra < 0
    fresh, _ = gate.assess(runs, "v21_quarter", True, reference="v21_zero")
    # Two conditional board intervals, never a bootstrap over pseudo-independent seed x board rows.
    original_ci = gate.pooled(runs, 1000, "v20a")[1]
    fresh_ci = gate.pooled(runs, 1000, "v21_quarter", reference="v21_zero")[1]
    supported = max(original_ci[1], fresh_ci[1]) < 0
    print(f"Item 21 pooled changes: original {old:+.3f}%, new seed {fresh:+.3f}%, "
          f"both board intervals below zero: {supported}")
    _, confirmed = gate.assess(runs, "v21_repeat", True, reference="v21_zero")
    increment, _ = gate.assess(runs, "v21_repeat", True, reference="v21_quarter")
    return primary and parent <= -.10 and extra < 0 and confirmed and increment < 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("pilot", "full"))
    ap.add_argument("--device", choices=("cuda", "cpu"), required=True)
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    a = ap.parse_args(argv)
    pilot = a.stage == "pilot"
    deadline = time.monotonic() + (120 if pilot else 600) * 60
    dest = board_path(pilot, 8).parent
    dest.mkdir(parents=True, exist_ok=True)
    marker = board_path(True, 8).parent / "v21_pass.json"
    if pilot:
        marker.write_text("{}")
    elif not marker.exists() or not json.loads(marker.read_text()):
        sys.exit("No pilot pass. Stop.")
    files = inputs(a.device)
    if pilot:
        before = digest(files)
    else:
        stamp = require_pass(marker, files, a.device)
        before = stamp["inputs"]
    generate(pilot, a.generator)
    boards = [board_path(pilot, n) for n in (LARGE if pilot else range(5, 11))]
    starts = digest(boards)

    def run(cmd, **kwargs):
        try:
            subprocess.run(cmd, check=True, timeout=max(0, deadline - time.monotonic()), **kwargs)
        except subprocess.TimeoutExpired:
            sys.exit("Time budget exhausted. Stop without a result.")

    # Each training or search process releases its GPU memory before the next starts.
    trained = {}
    for name in (("v21_plain", "v21") if pilot else REPLICAS):
        run([sys.executable, "-u", "train/v21.py", name, "--device", a.device])
        trained[name] = gate.fingerprint(name)
    runs = {}
    for n, width, count, names in searches(pilot):
        path = board_path(pilot, n)
        rows = compare.read_boards(path)[:count]
        if len(rows) != count:
            sys.exit(f"Missing boards in {path}. Stop.")
        for name in names:
            out = dest / f"v21_{name}_w{width}_{n}.csv"
            # Suppress the beam's own summary until the independent replays have also passed.
            print(f"Searching {out}", flush=True)
            run([sys.executable, "train/beam_gpu.py", path, out, "--model", MODELS / f"{name}.pt",
                 "--amp", "--blend", "0", "--W", str(width), "--K", "12", "--retry", "0",
                 "--device", a.device, "--count", str(count)], stdout=subprocess.DEVNULL)
            runs[width, n, name] = gate.verified(out, rows, n, a.generator, board_file=path)

    after = snapshot(files, a.device)
    if (after["inputs"] != before or (not pilot and after != stamp) or starts != digest(boards)
            or any(gate.fingerprint(m) != h for m, h in trained.items())):
        sys.exit("Inputs, boards or checkpoints changed. Stop.")
    if not assess(runs, pilot):
        sys.exit("No pass. Keep v16s.")
    if time.monotonic() > deadline:
        sys.exit("Time budget exhausted. Stop without a result.")
    if pilot:
        marker.write_text(json.dumps(after, indent=2))
    print(f"{a.stage} pass: v21")


if __name__ == "__main__":
    main()
