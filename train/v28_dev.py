"""Run or resume v28 serially from the populated repo root. See V28_DESIGN.md."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

import compare
import v18_dev
from v21_dev import digest
import v24_dev
import v25_dev as gate
import v28
from v28 import ARMS, MEAN, PLAIN, REF, checkpoint
import v28_data

ROOT = Path("train/data/v28")
BOARDS = {"pilot": (70, 100), "full": (71, 120)}
JOB_MINUTES = 780
LIMITS = {"pilot": 180, "full": 420}
PY = [sys.executable, "-B", "-u"]


def inputs(generator):
    code = ("v28", "v28_data", "v28_dev", "v24", "v24_data", "v24_dev", "v25_dev", "v21_dev",
            "v19_dev", "v18_dev", "compare", "model", "beam_gpu", "data", "train", "xsearch", "layers")
    files = [generator, Path("summarize.py"), *(Path("train") / f"{name}.py" for name in code)]
    files += v24_dev.inputs("cuda") + [checkpoint(k) for k in v28.SIBLINGS]
    files += [p for n in gate.SIZES for p in v28_data.sources(n)]
    files += [p for n in gate.SIZES for p in v28_data.source_starts(n)]
    return digest(files)


class Journal:
    """Atomic, per-output SHA-256 receipts. An interrupted worker has no receipt."""

    def __init__(self, generator):
        self.generator = generator
        self.path = ROOT / "job.json"
        self.phase = "setup"
        self.last = time.monotonic()
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            self.verify()
        else:
            if (any(p.name != "job.tmp" for p in ROOT.glob("*"))
                    or any(p.exists() for k in ARMS for p in outputs(k))):
                raise ValueError("untracked v28 files, refusing to overwrite")
            ROOT.mkdir(parents=True, exist_ok=True)
            self.state = dict(inputs=inputs(generator), done={}, seconds={}, gates={})
            self.save()

    def verify(self):
        if inputs(self.generator) != self.state["inputs"]:
            raise ValueError("changed v28 inputs, generator or code")
        if digest(map(Path, self.state["done"])) != self.state["done"]:
            raise ValueError("changed v28 output")

    def remaining(self):
        used = self.state["seconds"]
        now = time.monotonic()
        used[self.phase] = used.get(self.phase, 0) + now - self.last
        self.last = now
        left = min(JOB_MINUTES * 60 - sum(used.values()),
                   LIMITS.get(self.phase, JOB_MINUTES) * 60 - used[self.phase])
        if left <= 0:
            self.save()
            raise SystemExit(f"v28 {self.phase} time limit. No pass.")
        return left

    def save(self, reserve=0):
        # Reserve the next wait on disk in case of power loss. A normal save
        # replaces the reservation with actual elapsed time, excluding downtime.
        used = self.state["seconds"].copy()
        used[self.phase] = used.get(self.phase, 0) + reserve
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(self.state, seconds=used), indent=2))
        tmp.replace(self.path)

    def run(self, cmd, **kwargs):
        self.remaining()
        with subprocess.Popen(cmd, **kwargs) as proc:
            try:
                while True:
                    wait = min(60, self.remaining())
                    self.save(reserve=wait)
                    try:
                        code = proc.wait(timeout=wait)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if code:
                    raise subprocess.CalledProcessError(code, cmd)
            finally:
                if proc.poll() is None:
                    proc.kill()
                self.remaining()
                self.save()

    def cached(self, *paths):
        self.remaining()
        done = self.state["done"]
        if not any(str(p) in done for p in paths):
            return False
        if digest(paths) != {str(p): done[str(p)] for p in paths}:
            raise ValueError(f"changed output {paths[0]}")
        print(f"verified SHA-256, reusing {paths[0]}", flush=True)
        return True

    def seal(self, *paths):
        self.state["done"].update(digest(paths))
        self.remaining()
        self.save()

    def decision(self, stage, result):
        # Other jobs may have added dev files since setup. Reject any overlap.
        seen = v28_data.prior_starts()
        for phase, (_, count) in BOARDS.items():
            for n in gate.SIZES:
                path = ROOT / phase / f"dev_{n}.txt"
                v24_dev.add_starts(seen, compare.read_boards(path), n, count)
            if phase == stage:
                break
        self.verify()
        self.remaining()
        if self.state["gates"].setdefault(stage, result) != result:
            raise ValueError(f"inconsistent {stage} decision")
        self.save()
        if not result["winner"]:
            raise SystemExit(f"{stage} missed. Keep {REF}.")
        print(f"{stage} pass: {result['winner']}", flush=True)


def outputs(name):
    p = checkpoint(name)
    return [p] if name == MEAN else [p, p.with_name(name + "_log.json")]


def prepare(job):
    if not job.cached(checkpoint(MEAN)):
        torch.save(v28.merged(), checkpoint(MEAN))
        v28.read(MEAN)
        job.seal(checkpoint(MEAN))
    for name in v28.UPDATES:
        files = outputs(name)
        if not job.cached(*files):
            job.run([*PY, "train/v28.py", "--fit", name])
            v28.check_update(name)
            job.seal(*files)
    job.verify()


def generate(job, stage, seen):
    prefix, count = BOARDS[stage]
    dest = ROOT / stage
    dest.mkdir(exist_ok=True)
    paths = {}
    for n in gate.SIZES:
        path = dest / f"dev_{n}.txt"
        cached = job.cached(path)
        if not cached:
            # gen_data does not signal write errors. Never accept an old file.
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(b"")
            seed = prefix * 10**11 + n * 10**9
            job.run([job.generator, "boards", str(n), str(count), str(seed), tmp])
            tmp.replace(path)
        v24_dev.add_starts(seen, compare.read_boards(path), n, count)
        if not cached:
            job.seal(path)
        paths[n] = path
    return paths


def replay(out, path, n, generator):
    with out.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["moves"]) != len(row["solution"]):
                raise ValueError(f"wrong stored length in {out}")
    return v18_dev.verified(out, compare.read_boards(path), n, generator, board_file=path)


def searches(job, paths, winner):
    # As in v25 --control, repeat plain at W=1000 unless it won.
    nets = ({1000: [REF, *ARMS]} if winner is None else
            {1000: list(dict.fromkeys([REF, winner, PLAIN])), 2500: [REF, winner]})
    runs = {}
    for n, path in paths.items():
        for w, names in nets.items():
            for name in names:
                out = path.parent / f"{name}_w{w}_{n}.csv"
                cached = job.cached(out)
                if not cached:
                    print(f"searching {out}", flush=True)
                    job.run([*PY, "train/beam_gpu.py", path, out, "--model", checkpoint(name),
                             "--amp", "--blend", "0", "--W", str(w), "--K", "12", "--retry", "0",
                             "--views", "1", "--prefilter", "0", "--device", "cuda"], stdout=subprocess.DEVNULL)
                runs[w, n, name] = replay(out, path, n, job.generator)
                if not cached:
                    job.seal(out)
    return runs


def assess(runs, winner=None):
    pilot = winner is None
    candidates = ARMS if pilot else [winner]
    results = {k: gate.decide(runs, k, REF, pilot) for k in candidates}
    for name, (_, ok) in results.items():
        print(f"{name}: {'meets' if ok else 'misses'} the {'pilot' if pilot else 'full'} rule")
    passing = [(mean, k) for k, (mean, ok) in results.items() if ok]
    comparisons = [(k, PLAIN) for k in candidates if k != PLAIN]
    if pilot:
        comparisons += [("v28_pool", "v28_flip"), (MEAN, "v28_flip"), ("v28_old", MEAN),
                        ("v28_joint", MEAN), ("v28_joint", "v28_pool"), ("v28_joint", "v28_old"),
                        ("v28_joint", "v28_flip")]
    elif winner != PLAIN:
        comparisons.append((PLAIN, REF))
    for a, b in comparisons:
        print("report only")
        gate.report(runs, 1000, a, b)
    return dict(reference=REF, winner=min(passing)[1] if passing else None,
                arms={k: dict(mean1000=m, passed=p) for k, (m, p) in results.items()})


def run(generator):
    job = Journal(generator)
    seen = v28_data.prior_starts()
    v28_data.validate()
    paths = generate(job, "pilot", seen)
    prepare(job)
    winner = None
    for stage in BOARDS:
        job.remaining()
        job.phase = stage
        if stage == "full":
            paths = generate(job, stage, seen)
        result = assess(searches(job, paths, winner), winner)
        job.decision(stage, result)
        winner = result["winner"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", choices=["cuda"], required=True)
    run(ap.parse_args().generator)
