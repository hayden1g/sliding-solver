"""Fixed v28 consolidation arms. The runner is v28_dev.py."""
import argparse
import json

import numpy as np
import torch

import model
import train
import v24
import v28_data
from v18_dev import MODELS, fingerprint
from v25_dev import SIZES

REF, MEAN, PLAIN = "v23d", "v28_mean", "v28_plain"
ORIGINALS = {
    REF: "3966ca6ea43ab0f888fa27c1486d5fb0b61934c64c2d13ff13db7dc7b70c01e3",
    "v24_self": "8fc6a959d4f737360e3066595204140ad135d249b33b05a731db98054ae802b0",
    "v24_flip": "512da2e8c3243fe9b327de6b4d828e2d1954a9889cf2c65da80aaeb584874d61",
    "v25m": "8a5876289db42da5bf19a530babe85eee931c623d68570da096a58ed73caf440",
}
SIBLINGS = tuple(k for k in ORIGINALS if k != REF)
CFG = {"ch": 32, "blocks": 8}
# Per size, in v28_data.sources order. Zeroes keep the random streams matched.
OLD = (0, 0, 0, 0)
POOL = (5/16, 5/16, 5/16, 1/16)
UPDATES = {
    PLAIN: (REF, OLD),
    "v28_flip": (REF, (0, 1, 0, 0)),
    "v28_pool": (REF, POOL),
    "v28_old": (MEAN, OLD),
    "v28_joint": (MEAN, POOL),
}
ARMS = (MEAN, *UPDATES)


def checkpoint(name):
    return MODELS / f"{name}.pt"


def read(name):
    if name in ORIGINALS and fingerprint(name) != ORIGINALS[name]:
        raise ValueError(f"unexpected original checkpoint {name}")
    ck = torch.load(checkpoint(name), map_location="cpu", weights_only=False)
    if ck["cfg"] != CFG or (name != MEAN and ck["metrics"]["step"] != 4000):
        raise ValueError(f"wrong network or step in {name}")
    if any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in ck["state"].values()):
        raise ValueError(f"bad parameters in {name}")
    model.ExcessNet(**CFG).load_state_dict(ck["state"], strict=True)
    return ck


def average(states):
    """A parameter mean. ExcessNet has no running statistics to recalibrate."""
    if len(states) != 3 or any(s.keys() != states[0].keys() for s in states):
        raise ValueError("need three matching states")
    result = {}
    for key, first in states[0].items():
        parts = [s[key] for s in states]
        if any(p.shape != first.shape or p.dtype != torch.float32 or not torch.isfinite(p).all()
               for p in parts):
            raise ValueError(f"incompatible parameter {key}")
        result[key] = torch.stack(parts).double().mean(0).float()
    return result


def merged():
    state = average([read(name)["state"] for name in SIBLINGS])
    return dict(cfg=CFG, state=state, parents={k: ORIGINALS[k] for k in SIBLINGS}, weights=[1/3]*3)


def recipe(saved, name, device):
    parent, weights = UPDATES[name]
    # Reuse v24's full allowlist and path normalization. Replace its six view files.
    args = v24.recipe(saved, "v24_plain", device)
    args.layers = args.layers[:len(v24.OLD)] + [
        f"{path}@{w}" for n in SIZES for path, w in zip(v28_data.sources(n), weights, strict=True)]
    args.seed, args.out = 280, str(checkpoint(name))
    args.v28_parent = parent
    return args


def fit(name):
    base = read(REF)
    args = recipe(base["args"], name, "cuda")
    parent = args.v28_parent
    state = base["state"] if parent == REF else read(parent)["state"]
    print(f"{parent} ({fingerprint(parent)}) -> {name}, seed {args.seed}", flush=True)
    train.run(args, initial_state=state, report_korf=False)


def check_update(name):
    ck = read(name)
    expected = recipe(read(REF)["args"], name, "cuda")
    log = json.loads(checkpoint(name).with_name(name + "_log.json").read_text())
    if (ck["args"] != vars(expected) or [m["step"] for m in log] != [2000, 4000]
            or not all(np.isfinite(m["loss"]) for m in log) or log[-1]["loss"] != ck["metrics"]["loss"]):
        raise ValueError(f"incomplete or wrong update {name}")


@torch.inference_mode()
def probe():
    """Optional one-thread compatibility check. Read cells and board IDs only."""
    torch.set_num_threads(1)
    nets = []
    for ck in [read(k) for k in ORIGINALS] + [merged()]:
        net = model.ExcessNet(**CFG).eval()
        net.load_state_dict(ck["state"])
        nets.append(net)
    for n in (6, 8, 10):
        with np.load(v28_data.sources(n)[2]) as z:
            held = np.flatnonzero(z["board"] % 10 == 1)
            idx = held[np.linspace(0, len(held)-1, 24, dtype=int)]
            x = torch.from_numpy(z["cells"][idx, :32].reshape(-1, n*n))
        y = np.stack([net(x, n)[0].view(24, 32).numpy() for net in nets])
        y -= y.mean(-1, keepdims=True)
        target = y[1:4].mean(0)
        corr = np.corrcoef(y[-1].ravel(), target.ravel())[0, 1]
        print(f"{n}x{n} corr {corr:.4f}, RMS vs score mean: merge {np.std(y[-1]-target):.4f}, "
              f"members {np.std(y[1:4]-target):.4f}, v23d {np.std(y[0]-target):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", action="store_true")
    group.add_argument("--fit", choices=UPDATES, help="internal worker for v28_dev.py")
    cli = parser.parse_args()
    if cli.probe:
        probe()
    else:
        fit(cli.fit)
