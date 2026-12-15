"""The four fixed v24 updates. Use v23d's saved recipe, including all old layer weights."""
import argparse
from pathlib import Path

import numpy as np
import torch

import compare
from data import read_spd1
import train
from v18_dev import MODELS
from v24_data import COUNTS, archive

DATA = Path("train/data")
ARMS = {"v24_plain": ("self", 0), "v24_self": ("self", 1),
        "v24_flip": ("flip", 1), "v24": ("cross", 1)}
DCA = {f"path_dca_{n}x{n}.bin": Path(f"train/ext/dca_{n}x{n}_train.txt") for n in range(5, 9)}
UPPER = {"path_10x10.bin", "path_op_8x8.bin", *DCA}
UPPER.update(f"path_op{k}_{n}x{n}.bin" for k, sizes in [(2, (6, 7, 8)), (3, (6, 7))] for n in sizes)
OLD = {"lay_8x8.npz": 1., **{f"life_{n}x{n}.npz": .25 for n in COUNTS},
       **{f"wls_{n}x{n}.npz": 1. for n in (5, 6, 7)},
       **{f"{tag}_{n}x{n}.npz": .5 for tag in ("wl", "wl2") for n in (8, 9, 10)}}


def original():
    ck = torch.load(MODELS / "v23d.pt", map_location="cpu", weights_only=False)
    if ck["cfg"] != {"ch": 32, "blocks": 8} or ck["metrics"]["step"] != 4000:
        raise ValueError("expected final v23d")
    return ck


def recipe(saved, name, device):
    """Preserve source order. Only permit the training inputs from item 27."""
    a = argparse.Namespace(**saved)
    if not (a.steps == 4000 and a.lr == 2e-4 and a.ch == 32 and a.blocks == 8 and a.bs == 1024
            and a.layers_each and a.layers_share == .5 and a.layers_sub == 32 and a.layers_gap == 2
            and a.teacher_mode == "order" and a.label_weight == 0 and a.cons_weight == 0
            and not a.rank and not a.eval_only and a.teacher_sizes == "4,5,6,7"
            and a.teacher_ens_sizes == "10" and a.teacher.startswith("dca:")
            and len(a.teacher_file) == 1 and a.teacher_file[0].startswith("8=")):
        raise ValueError("expected v23d's recipe")
    a.exact = [str(DATA / Path(p).name) for p in a.exact]
    a.upper = [str(DATA / Path(p).name) for p in a.upper]
    if (a.exact != [str(DATA / "exact4.bin")] or len(a.upper) != len(UPPER)
            or any(Path(p).name.count("@") > 1 for p in a.upper)
            or {Path(p).name.split("@")[0] for p in a.upper} != UPPER):
        raise ValueError("expected original training paths")
    ens = [Path(p).name for p in a.teacher_ens.split(",")]
    if len(ens) != 6 or set(ens) != {f"v{k}{s}.pt" for k in (9, 3) for s in ("", "s1", "s2")}:
        raise ValueError("expected v9/v3 ensemble")
    a.teacher_ens = ",".join(str(MODELS / p) for p in ens)
    weights = OLD.copy()
    specs = []
    for p in a.layers:
        parts = Path(p).name.split("@")
        w = float(parts[1]) if len(parts) > 1 else 1.
        if weights.pop(parts[0], None) != w or len(parts) > 3 or (len(parts) == 3 and float(parts[2]) != 2):
            raise ValueError(f"unexpected layer {p}")
        specs.append(str(DATA / Path(p).name))
    if weights:
        raise ValueError("missing v23d layers")
    view, weight = ARMS[name]
    a.layers = specs + [f"{archive(view, n)}@{weight}" for n in COUNTS]
    a.device, a.seed, a.eval_every, a.keep_all = device, 240, 2000, False
    a.out = str(MODELS / f"{name}.pt")
    return a


def check_split(binary, train_list):
    """The original path_dca files have local, contiguous IDs from the TRAIN export."""
    d = read_spd1(binary)
    ids = d["board"]
    first = np.r_[True, ids[1:] != ids[:-1]]
    boards = compare.read_boards(train_list)
    if (not len(ids) or not np.array_equal(ids[first], np.arange(len(boards)))
            or not np.array_equal(d["cells"][first], boards)):
        raise ValueError(f"{binary} does not match {train_list}")
    return boards


def fit(name, device):
    ck = original()
    args = recipe(ck["args"], name, device)
    print(f"v23d -> {name}, view and weight {ARMS[name]}, seed {args.seed}", flush=True)
    # Same trainer and warm start as v22_ft. Skip its CLI's automatic Korf report.
    train.run(args, initial_state=ck["state"], report_korf=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=ARMS)
    ap.add_argument("--device", required=True, choices=("cuda", "cpu"))
    cli = ap.parse_args()
    fit(cli.name, cli.device)
