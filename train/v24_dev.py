"""One serial v24 job from the repository root. No cache, no resampling, one eligible checkpoint."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import beam_gpu as bg
import compare
import v18_dev as gate
from v19_dev import exclude
from v21_dev import digest
import v23_dev
import v24
from v24_data import ROOT, COUNTS, VIEWS, starts, archive
from xsearch import PUZZLE_DIR

REF, CAND = "v23d", "v24"
# The whole job, screen included. Was 600 (the design's own estimate is 570-597 min when both gates run); raised by
# Claude at review so a run that is merely slow is not thrown away. The pilot / full limits (180 / 420) are unchanged.
JOB_MINUTES = 840
STAGES = {"screen": (56, {8: 100}), "train": (57, COUNTS),
          "pilot": (58, dict.fromkeys(COUNTS, 100)), "full": (59, dict.fromkeys(COUNTS, 120))}


def inputs(device):
    a = v24.recipe(v24.original()["args"], CAND, device)
    fork = Path(a.teacher[4:])
    return ([gate.MODELS / "v23d.pt", *v24.DCA.values(), v24.DATA / "exact4.bin"]
            + [v24.DATA / p for p in sorted(v24.UPPER | set(v24.OLD))]
            + [Path(p) for p in a.teacher_ens.split(",")] + [Path(a.teacher_file[0].split("=", 1)[1])]
            + [fork / "saved_models" / p / "current/model_state_dict.pt" for p in PUZZLE_DIR.values()])


def prior_starts():
    """No reads of benchmark files or test splits."""
    seen = set()
    for file, train_list in v24.DCA.items():
        seen.update(map(tuple, v24.check_split(v24.DATA / file, train_list)))
    for tag in ("wl", "wl2", "wls", "life", "lay", "op", "op2", "op3", "train"):
        for path in v24.DATA.glob(f"{tag}_boards_*x*.txt"):
            seen.update(map(tuple, compare.read_boards(path)))
    return seen


def add_starts(seen, boards, n, count):
    """Disjoint even under the symmetry used for training."""
    exclude(seen, boards, n, count)
    twins = bg.transpose_cells(torch.tensor(boards), n).tolist()
    exclude(seen, twins, n, count)


def generate(stage, seen, generator, run):
    prefix, plan = STAGES[stage]
    files = []
    for n, count in plan.items():
        path = starts(stage, n)
        seed = prefix * 10**11 + n * 10**9
        run([generator, "boards", str(n), str(count), str(seed), path])
        add_starts(seen, compare.read_boards(path), n, count)
        files.append(path)
    return files


def check_hashes(hashes):
    if digest(map(Path, hashes)) != hashes:
        raise ValueError("v24 input, boards or checkpoint changed")


def assess(runs, pilot):
    """Only v24 can advance. Use v23's unchanged statistic, intervals and limits."""
    mean, passed = v23_dev.decide(runs, CAND, REF, pilot)
    controls = {}
    for a, b in [("v24_plain", REF), ("v24_self", "v24_plain"), ("v24_flip", "v24_self"),
                 (CAND, "v24_plain"), (CAND, "v24_self"), (CAND, "v24_flip")]:
        print("report only")
        delta, ci, _, _ = v23_dev.report(runs, 1000, a, b)
        if a == CAND:
            controls[b] = (delta, ci[1])
    if not pilot:
        # Separate the adoption question from attributing a larger step to mining.
        strong = (passed and mean <= -.50 and controls["v24_self"][0] <= -.10
                  and all(upper < 0 for _, upper in controls.values()))
        print(f"report only: larger step attributable to re-mining: {strong}")
    return mean, passed


def search(stage, device, generator, run):
    runs = {}
    for w in ([1000] if stage == "pilot" else [1000, 2500]):
        names = [REF, *v24.ARMS] if w == 1000 else [REF, CAND]
        for n in v23_dev.SIZES:
            path = starts(stage, n)
            boards = compare.read_boards(path)
            for name in names:
                out = ROOT / f"v24_{stage}_{name}_w{w}_{n}.csv"
                run([sys.executable, "-B", "-u", "train/beam_gpu.py", path, out,
                     "--model", gate.MODELS / f"{name}.pt", "--amp", "--blend", "0", "--W", str(w),
                     "--K", "12", "--retry", "0", "--device", device])
                lengths, secs = gate.verified(out, boards, n, generator, board_file=path)
                with out.open(newline="") as f:
                    for row in csv.DictReader(f):
                        if int(row["moves"]) != lengths[int(row["id"])]:
                            raise ValueError(f"stored length disagrees with replay in {out}")
                runs[w, n, name] = lengths, secs
    return assess(runs, stage == "pilot")


def job(device, generator):
    start = time.monotonic()
    deadline = start + 90 * 60

    def remaining():
        t = deadline - time.monotonic()
        if t <= 0:
            raise SystemExit("Time budget exhausted. No pass.")
        return t

    def run(cmd):
        try:
            subprocess.run(cmd, check=True, timeout=remaining())
        except subprocess.TimeoutExpired:
            raise SystemExit("Time budget exhausted. No pass.") from None

    def log(message):
        print(f"v24 +{(time.monotonic() - start)/60:.1f} min: {message}", flush=True)

    if ROOT.exists() or any((gate.MODELS / f"{name}{suffix}").exists()
                            for name in v24.ARMS for suffix in (".pt", "_log.json")):
        raise SystemExit("Expected a fresh train/data/v24 and unused v24 model names. No files overwritten.")
    frozen = digest(inputs(device) + [generator])
    seen = prior_starts()
    ROOT.mkdir(parents=True)
    py = [sys.executable, "-B", "-u"]
    opts = ["--device", device, "--generator", generator]
    frozen.update(digest(generate("screen", seen, generator, run)))
    run([*py, "train/v24_data.py", "8", "--screen", *opts])
    frozen.update(digest([ROOT / "v24_screen.npz"]))
    remaining()
    log("screen passed")
    deadline = start + JOB_MINUTES * 60
    frozen.update(digest(generate("train", seen, generator, run)))
    for n in COUNTS:
        run([*py, "train/v24_data.py", str(n), *opts])
        frozen.update(digest([archive(view, n) for view in VIEWS]))
    log("sets complete")
    check_hashes(frozen)
    for name in v24.ARMS:
        run([*py, "train/v24.py", name, "--device", device])
        path = gate.MODELS / f"{name}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        expected = v24.recipe(v24.original()["args"], name, device)
        if (ck["metrics"]["step"] != expected.steps or ck["args"] != vars(expected)
                or not all(torch.isfinite(p).all() for p in ck["state"].values())):
            raise ValueError(f"bad final checkpoint {name}")
        frozen.update(digest([path]))
        log(f"{name} complete")
    check_hashes(frozen)
    for stage, minutes in (("pilot", 180), ("full", 420)):
        # Retain the v23 stage limits inside the overall job limit.
        deadline = min(start + JOB_MINUTES * 60, time.monotonic() + minutes * 60)
        frozen.update(digest(generate(stage, seen, generator, run)))
        mean, passed = search(stage, device, generator, run)
        check_hashes(frozen)
        remaining()
        if not passed:
            raise SystemExit(f"{stage} missed. Keep v23d.")
        result = dict(stage=stage, winner=CAND, reference=REF, device=device, mean=mean, sha256=frozen)
        (ROOT / f"v24_{stage}_pass.json").write_text(json.dumps(result, indent=2))
        log(f"{stage} pass: {CAND}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cuda", "cpu"))
    parser.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    cli = parser.parse_args()
    job(cli.device, cli.generator)
