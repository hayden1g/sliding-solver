"""v33: real outcomes as labels, at scale, and a referee that judges networks before any search.

    python train/v33.py run --device cuda          everything below, in order; a finished step is not repeated

What a beam needs from its network is the order of one layer's positions by how short a solution each leads to. Every
label used so far is indirect: solution paths give one position per layer, lifetimes say how long the beam itself kept
a line. An outcome is direct: the length of the solution a narrow search really finds from a position. Item 19 tried
outcomes once (650 records per size, W=32, the same 32 positions every pass, 740 passes) and the net memorised them.
Here: W=128 rollouts (about seven times less noise per label), every record's positions seen about 6 times in all,
a regression on the differences inside a record instead of pair orders, and a paired control that sees the same
batches without the outcome term. Sandbox, old files (CPU): the mean correlation, inside a record, between a net's
score and the outcome rose with every adopted net (v16s .180 -> v22f2 .212 -> v23d .237 -> v28_joint .259 on
roc128_8x8) and did not move for the matched controls, so that correlation on boards no net has seen is the referee.
Fixed before any run:
  data      v33_data.py: lifetime sets from v28_joint's W=4000 beam on fresh boards (prefix 86: wl4_N) and W=128
            outcomes of 8 positions per record (out4_N); the same for referee boards (prefix 87, 16 positions: refo_N).
  arms      both start from v28_joint and run its saved recipe (4,000 steps, lr 2e-4, the 40 layer files) with seed
            330, the six wl4 files at weight 0.5 and the six out4 files at weight 0 (drawn and scored, no loss):
            v33_life: nothing else. A fourth lifetime round.
            v33_out:  plus OUT_WEIGHT x the outcome term on the first U_n records of each out4 draw, U_n chosen so a
                      record is used about PASSES = 6 times over the run. The term, per record: outcomes above the
                      record's median + 12 moves are cut to it (a long outcome can be bad luck, a short one is a real
                      solution); score minus the record's mean score should equal outcome minus the record's mean
                      outcome; Huber loss (delta 4 moves) divided by delta; unsolved positions are left out.
            The two arms see the same random batches, so their difference is the outcome term.
  mix       v33_mix = the parameter mean of the two arms (item 34: averaging siblings helped).
  referee   for a net and a size: the mean over referee records of the correlation between its scores and the
            outcomes (solved positions; records with fewer than 6 solved or no spread are skipped); its number is
            the mean of the six sizes. Candidates v33_life, v33_out, v33_mix: the one with the highest number goes on
            if it is at least GO = 0.004 above v28_joint's and the 95% paired bootstrap interval of that difference
            (records resampled within each size, 5,000 draws) is above zero. Otherwise: stop, keep v28h.
  head      the candidate's move head as items 38 and 42 (v27_head.py, 30,000 steps); held-out R2 below 0.60: stop.
  search    v33_dev.py pilot, then full (rules there). A full pass: the candidate's head becomes the default network.
Report only: the referee numbers of earlier nets, the old outcome files, and the arms' held-out agreement on out4.
Every step's files are listed in train/data/v33/done.json with their SHA-256; a changed file stops the run.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

import v33_data as data
from v33_data import ROOT, MODELS, SIZES

PARENT, PARENT_HEAD = "v28_joint", "v28h"
PINS = {PARENT: "357363826d617c4271db66426fe1a557d8515dc638f42b947bcf9773156902e4",
        PARENT_HEAD: "beffd2fd434d478f0267d75b0125b5f86c0a2ddc8b2f8ebfcbcc7ff35a8fc798"}
ARMS = ("v33_life", "v33_out")
MIX = "v33_mix"
CANDIDATES = (*ARMS, MIX)
SEED, STEPS, LIFE_WEIGHT = 330, 4000, 0.5
OUT_WEIGHT, DELTA, CLIP, PASSES, OUT_GAP = 1.0, 4.0, 12.0, 6, 4
LEAST_SOLVED, GO, HEAD_R2 = 6, 0.004, 0.60
HISTORY = ("v16s", "v22c0", "v22f2", "v23c", "v23d", "v24", "v24_self", "v24_flip", "v25m", "v28_plain", "v28_pool",
           "v28_old", "v28_mean", "v28_joint", "v31_plain", "v31_copy", "v31_sym")
OLD_FILES = ("out_5x5", "out_6x6", "out_7x7", "out_8x8", "out_9x9", "out_10x10", "roc128_8x8")
PY = [sys.executable, "-B", "-u"]


def checkpoint(name):
    return MODELS / f"{name}.pt"


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parent():
    if fingerprint(checkpoint(PARENT)) != PINS[PARENT]:
        raise ValueError("wrong v28_joint checkpoint")
    return torch.load(checkpoint(PARENT), map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------------------------------- the outcome term
def outcome_loss(h, t, use):
    """h, t: (records, P) scores and outcomes of one draw. Uses the first `use` records. A 0-dim tensor."""
    h, t = h[:use].float(), t[:use].float()
    ok = t < data.UNSOLVED
    count = ok.sum(1, keepdim=True)
    rows = (count >= 2).squeeze(1)
    if not bool(rows.any()):
        return h.sum() * 0
    med = torch.where(ok, t, torch.full_like(t, float("nan"))).nanmedian(1, keepdim=True).values
    t = torch.minimum(t, torch.nan_to_num(med, nan=0.0) + CLIP)
    w = (ok & rows[:, None]).float()
    c = count.clamp(min=1)
    hm, tm = (h * w).sum(1, keepdim=True) / c, (t * w).sum(1, keepdim=True) / c
    r = (h - hm) - (t - tm)
    loss = F.huber_loss(r, torch.zeros_like(r), delta=DELTA, reduction="none") / DELTA
    return (loss * w).sum() / w.sum()


def used_records(train_records, draws, per_draw):
    """Records of a draw that feed the outcome term, so that a record is used about PASSES times over the run."""
    return int(min(per_draw, max(1, math.ceil(PASSES * train_records / draws))))


def train_records(path):
    with np.load(path) as z:
        return int((z["board"] % 10 != 1).sum()), int(z["cells"].shape[1])


# ------------------------------------------------------------------------------------------------------------ updates
def recipe(saved, name, layer_files=None, outcome_files=None):
    """v28_joint's saved arguments with the new files appended. Both arms get the same list."""
    a = argparse.Namespace(**json.loads(json.dumps(saved)))
    if (a.steps != 4000 or a.lr != 2e-4 or a.bs != 1024 or len(a.layers) != 40 or not a.layers_each
            or a.layers_sub != 32 or a.layers_share != 0.5 or (a.ch, a.blocks) != (32, 8)):
        raise ValueError("unexpected v28_joint recipe")
    if name not in ARMS:
        raise ValueError(f"unknown arm {name}")
    vars(a).pop("v28_parent", None)
    a.v33_parent, a.v33_arm = PINS[PARENT], name
    a.seed, a.steps, a.eval_every = SEED, STEPS, STEPS // 2
    a.out = str(checkpoint(name))
    wl = layer_files or [data.layer_file("train", n) for n in SIZES]
    out = outcome_files or [data.outcome_file("train", n) for n in SIZES]
    a.layers = a.layers + [f"{p}@{LIFE_WEIGHT:g}" for p in wl] + [f"{p}@0@{OUT_GAP}" for p in out]
    return a


def make_extra(name, args, outcome_files):
    """The callback for train.run: the outcome term for v33_out, on the out4 files only."""
    files = {Path(p).resolve(): p for p in outcome_files}
    use = {}
    for key, p in files.items():
        records, m = train_records(p)
        use[key] = used_records(records, args.steps * args.layers_share, max(1, args.bs // min(m, args.layers_sub)))
        print(f"outcome term on {Path(p).name}: {records:,} training records x {m}, {use[key]} records of each draw "
              f"(about {use[key] * args.steps * args.layers_share / max(1, records):.1f} uses per record)", flush=True)

    def extra(layer, h, t):
        key = Path(layer.path).resolve()
        if name != "v33_out" or key not in use:
            return 0.0
        return OUT_WEIGHT * outcome_loss(h, t, use[key])
    return extra


def fit(name, steps=None, out=None, layer_files=None, outcome_files=None):
    import train
    ck = parent()
    a = recipe(ck["args"], name, layer_files, outcome_files)
    if steps:                                   # smoke run: a few steps into a scratch file
        a.steps, a.eval_every, a.out = steps, steps, str(out)
    outs = [s.split("@")[0] for s in a.layers[-len(SIZES):]]
    print(f"{PARENT} ({PINS[PARENT][:16]}) -> {name}, seed {a.seed}, {a.steps} steps, {len(a.layers)} layer files",
          flush=True)
    train.run(a, initial_state=ck["state"], report_korf=False, extra_layer_loss=make_extra(name, a, outs))


def check_update(name, saved):
    ck = torch.load(checkpoint(name), map_location="cpu", weights_only=False)
    log = json.loads(checkpoint(name).with_name(name + "_log.json").read_text())
    want = vars(recipe(saved, name))
    if (ck["cfg"] != dict(ch=32, blocks=8) or ck["args"] != want or [m["step"] for m in log] != [STEPS // 2, STEPS]
            or not all(math.isfinite(m["loss"]) for m in log)
            or any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in ck["state"].values())):
        raise ValueError(f"incomplete or wrong update {name}")
    return ck, log


def average(states):
    """The parameter mean (ExcessNet has no running statistics)."""
    if len(states) < 2 or any(s.keys() != states[0].keys() for s in states):
        raise ValueError("need matching states")
    out = {}
    for key, first in states[0].items():
        parts = [s[key] for s in states]
        if any(p.shape != first.shape or p.dtype != torch.float32 or not torch.isfinite(p).all() for p in parts):
            raise ValueError(f"incompatible parameter {key}")
        out[key] = torch.stack(parts).double().mean(0).float()
    return out


# ------------------------------------------------------------------------------------------------------------ referee
def record_corr(h, t):
    """Per record: the correlation of scores with outcomes over its solved positions (NaN: fewer than LEAST_SOLVED
    solved, or no spread in either)."""
    h, t = np.asarray(h, dtype=np.float64), np.asarray(t, dtype=np.float64)
    ok = t < data.UNSOLVED
    out = np.full(len(h), np.nan)
    for i in range(len(h)):
        m = ok[i]
        if m.sum() < LEAST_SOLVED:
            continue
        x, y = h[i, m] - h[i, m].mean(), t[i, m] - t[i, m].mean()
        den = math.sqrt(float((x * x).sum() * (y * y).sum()))
        if den > 0:
            out[i] = float((x * y).sum() / den)
    return out


@torch.inference_mode()
def scores(net, cells, n, device, bs=64):
    R, M, N = cells.shape
    out = []
    for i in range(0, R, bs):
        c = torch.from_numpy(np.ascontiguousarray(cells[i:i + bs])).to(device).reshape(-1, N)
        out.append(net(c, n)[0].float().view(-1, M).cpu())
    return torch.cat(out).numpy()


def referee(names, files, device):
    """{name: {file key: per-record correlations}} for checkpoints `names` on outcome files {key: path}."""
    import model
    loaded = {}
    for k, p in files.items():
        with np.load(p) as z:
            loaded[k] = (z["cells"], int(z["n"]), z["t"])
    table = {}
    for name in names:
        net = model.load(str(checkpoint(name)), device)
        table[name] = {k: record_corr(scores(net, cells, n, device), t) for k, (cells, n, t) in loaded.items()}
    return table


def number(row):
    """A net's referee number: the mean over files of the mean record correlation."""
    return float(np.mean([np.nanmean(v) for v in row.values()]))


def difference(row, base, draws=5000, seed=33):
    """row's number minus base's on the records both have, and its 95% paired bootstrap interval."""
    rng = np.random.default_rng(seed)
    mean, boot = 0.0, np.zeros(draws)
    for k in row:
        d = row[k] - base[k]
        d = d[~np.isnan(d)]
        if len(d) == 0:
            raise ValueError(f"no usable referee records in {k}")
        mean += d.mean() / len(row)
        boot += d[rng.integers(len(d), size=(draws, len(d)))].mean(1) / len(row)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(mean), float(low), float(high)


def decide(table):
    """The candidate that goes on (or None) and every candidate's (difference, low, high) against the parent."""
    stats = {name: difference(table[name], table[PARENT]) for name in CANDIDATES}
    best = max(CANDIDATES, key=lambda k: (stats[k][0], k))
    d, low, _ = stats[best]
    return (best if d >= GO and low > 0 else None), stats


# ------------------------------------------------------------------------------------------------------ the whole run
class Run:
    def __init__(self, a):
        self.a = a
        ROOT.mkdir(parents=True, exist_ok=True)
        self.file = ROOT / "done.json"
        self.done = json.loads(self.file.read_text()) if self.file.exists() else {}
        for p, h in self.done.items():
            if not Path(p).exists() or fingerprint(p) != h:
                sys.exit(f"{p} changed or is missing since it was recorded. Stop.")

    def have(self, *paths):
        return all(str(p) in self.done for p in paths)

    def seal(self, *paths):
        for p in paths:
            self.done[str(p)] = fingerprint(p)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.done, indent=1))
        os.replace(tmp, self.file)

    def call(self, cmd, **env):
        """Run a step. A step that stops (a rule not met, or an error) stops the run with the same exit code; its own
        last line says why."""
        print("> " + " ".join(str(c) for c in cmd), flush=True)
        code = subprocess.run([str(c) for c in cmd], env={**os.environ, **env} if env else None).returncode
        if code:
            print(f"v33: stopped at `{' '.join(str(c) for c in cmd[3:6])}` (exit code {code}). Keep {PARENT_HEAD}.", flush=True)
            sys.exit(code)


def run(a):
    r = Run(a)
    for k, h in PINS.items():
        if fingerprint(checkpoint(k)) != h:
            sys.exit(f"wrong {k} checkpoint. Stop.")
    saved = parent()["args"]
    # 0. smoke: the update code end to end, 40 steps, old files standing in for the new ones
    smoke = ROOT / "smoke.pt"
    if not r.have(smoke):
        old_wl = [Path("train/data") / f"{'wls2' if n < 8 else 'wl3'}_{n}x{n}.npz" for n in SIZES]
        old_out = [Path("train/data") / f"out_{n}x{n}.npz" for n in SIZES]
        r.call([*PY, "train/v33.py", "smoke", "--out", smoke, "--layers", *old_wl, "--outcomes", *old_out])
        r.seal(smoke)
    # 1. layer files, 2. outcomes
    for kind in ("train", "ref"):
        for n in SIZES:
            f = data.layer_file(kind, n)
            if not r.have(f):
                r.call([*PY, "train/v33_data.py", "build", kind, n, "--generator", a.generator, "--device", a.device])
                r.seal(data.boards_file(kind, n), f)
    for kind in ("ref", "train"):
        for n in SIZES:
            f = data.outcome_file(kind, n)
            if not r.have(f):
                r.call([*PY, "train/v33_data.py", "rollout", kind, n, "--device", a.device], SLIDING_TUNED="1")
                r.seal(f)
    # 3. the two updates and their mean
    for name in ARMS:
        files = (checkpoint(name), checkpoint(name).with_name(name + "_log.json"))
        if not r.have(*files):
            r.call([*PY, "train/v33.py", "fit", name])
            check_update(name, saved)
            r.seal(*files)
    logs = {name: check_update(name, saved)[1] for name in ARMS}
    mix = checkpoint(MIX)
    if not r.have(mix):
        states = [check_update(name, saved)[0]["state"] for name in ARMS]
        torch.save(dict(cfg=dict(ch=32, blocks=8), state=average(states), parents=list(ARMS)), mix)
        r.seal(mix)
    # 4. referee
    held = {}
    for name in ARMS:
        m = logs[name][-1]
        rows = [m.get(f"layers_{n}x{n}_out4_{n}x{n}", {}) for n in SIZES]
        held[name] = [[x.get("layer_pairs"), x.get("train_layer_pairs")] for x in rows]
        print(f"{name}: share of out4 pairs (>= {OUT_GAP} moves apart) ordered as the outcome, held-out / training "
              "records, 5x5 ... 10x10: " + "; ".join(
                  "n/a" if x is None or y is None else f"{x:.3f} / {y:.3f}" for x, y in held[name]), flush=True)
    new = {f"{n}x{n}": data.outcome_file("ref", n) for n in SIZES}
    names = list(dict.fromkeys([*[h for h in HISTORY if checkpoint(h).exists()], PARENT, *CANDIDATES]))
    table = referee(names, new, a.device)
    print("referee (mean correlation inside a record between score and W=128 outcome; boards no net has seen):")
    print(f"{'net':12s} " + " ".join(f"{k:>7s}" for k in new) + "    mean   vs v28_joint (95% interval)")
    for name in names:
        d, low, high = difference(table[name], table[PARENT])
        print(f"{name:12s} " + " ".join(f"{np.nanmean(v):7.3f}" for v in table[name].values())
              + f"  {number(table[name]):.4f}  {d:+.4f} ({low:+.4f} to {high:+.4f})", flush=True)
    old = {k: Path("train/data") / f"{k}.npz" for k in OLD_FILES if (Path("train/data") / f"{k}.npz").exists()}
    if old:
        told = referee([PARENT, *CANDIDATES], old, a.device)
        print("report only, the old outcome files (" + ", ".join(old) + "):")
        for name in CANDIDATES:
            d, low, high = difference(told[name], told[PARENT])
            print(f"{name:12s} {number(told[name]):.4f}  {d:+.4f} ({low:+.4f} to {high:+.4f})", flush=True)
    best, stats = decide(table)
    result = dict(candidate=best, go=GO, stats={k: [round(x, 5) for x in v] for k, v in stats.items()},
                  numbers={k: round(number(v), 5) for k, v in table.items()}, held_out4_pairs=held)
    (ROOT / "referee.json").write_text(json.dumps(result, indent=1))
    if best is None:
        sys.exit(f"referee: no candidate is {GO} above {PARENT} with its interval above zero. No pass. Keep {PARENT_HEAD}.")
    print(f"referee: {best} goes on ({stats[best][0]:+.4f}, {stats[best][1]:+.4f} to {stats[best][2]:+.4f})", flush=True)
    # 5. the move head
    import v31
    head = best + "h"
    files = (checkpoint(head), checkpoint(head).with_name(head + "_log.json"))
    if not r.have(*files):
        r.call(v31.head_command(best))
        r.seal(*files)
    score = v31.check_head(best, head)
    print(f"{head}: mean held-out R2 {score:.4f}", flush=True)
    if score < HEAD_R2:
        sys.exit(f"{head}: R2 below {HEAD_R2}. No pass. Keep {PARENT_HEAD}.")
    # 6. search
    for stage in ("pilot", "full"):
        r.call([*PY, "train/v33_dev.py", stage, "--net", head, "--generator", a.generator, "--device", a.device])
    print(f"v33: full pass. {head} is the new default network.", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    p.add_argument("--device", required=True)
    f = sub.add_parser("fit")
    f.add_argument("name", choices=ARMS)
    s = sub.add_parser("smoke")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--layers", nargs=6, required=True)
    s.add_argument("--outcomes", nargs=6, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a)
    elif a.cmd == "fit":
        fit(a.name)
    else:
        fit("v33_out", steps=40, out=a.out, layer_files=a.layers, outcome_files=a.outcomes)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
