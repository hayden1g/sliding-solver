"""Fixed training arms for v21_dev.py. Reuse the item 21 recipe and cached wide layers."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train
from model import load
from v18_dev import LARGE, MODELS

DATA = Path("train/data")
WL = {f"wl_{n}x{n}.npz": n for n in LARGE}
BONUS = {8: .125, 9: .25, 10: .25}
# Output -> (initial model, training RNG seed, add the coarse loss).
ARMS = {
    "v21_plain": ("v20a", 210, False),
    "v21": ("v20a", 210, True),
    "v21_zero": (None, 21, False),
    "v21_quarter": (None, 21, False),
    "v21_repeat": ("v21_quarter", 211, True),
}


def coarse(h, t, tau):
    """Mean over long vs short pairs in the same record. The validated wl labels are -life/8."""
    pairs = (t[:, :, None] <= -4) & (t[:, None, :] >= -7/8)
    margins = h[:, :, None] - h[:, None, :]
    return F.softplus(margins[pairs] / tau).sum() / pairs.sum().clamp_min(1)


def validate_wl(path, n):
    with np.load(path) as z:
        expected = dict(n=n, m=128, W=4000, narrow=1000, long=32, life_cap=64,
                        life_scale=8, every=8, teacher="life", blend=0)
        if (any(z[k].item() != v for k, v in expected.items())
                or Path(str(z["model"])).name != "v16s.pt" or str(z["model2"])):
            raise ValueError(f"{path}: expected the item 21 wide-beam file")
        board, life, rank = z["board"], z["life"], z["rank"]
        if (not np.array_equal(np.unique(board), np.arange(300))
                or life.shape != (len(board), 128) or rank.shape != life.shape
                or not np.issubdtype(life.dtype, np.integer) or life.min() < 0 or life.max() > 64
                or not np.array_equal(z["t"], -life.astype(np.float32) / 8)
                or rank.min() < 0 or rank.max() >= 4000 or not ((rank < 1000).sum(1) == 64).all()):
            raise ValueError(f"{path}: inconsistent boards, labels or ranks")
        print(f"{path}: {len(board)} records, {(board % 10 != 1).sum()} train")


def recipe(saved, name, device):
    """Keep source and layer order, including zero-weight draws. Allow only the original training inputs."""
    a = argparse.Namespace(**saved)
    if not (a.steps == 30000 and a.seed == 0 and a.ch == 32 and a.blocks == 8 and a.bs == 1024
            and a.layers_each and a.layers_share == .5 and a.layers_sub == 32 and a.layers_gap == 2
            and a.teacher_mode == "order" and a.label_weight == 0 and a.cons_weight == 0
            and not a.rank and not a.eval_only and a.teacher_sizes == "4,5,6,7"
            and a.teacher_ens_sizes == "10" and a.teacher.startswith("dca:")
            and len(a.teacher_file) == 1 and a.teacher_file[0].startswith("8=")):
        raise ValueError("expected v20a's training arguments")

    a.exact = [str(DATA / Path(p).name) for p in a.exact]
    a.upper = [str(DATA / Path(p).name) for p in a.upper]
    upper = {"path_10x10.bin", "path_op_8x8.bin"}
    upper.update(f"path_dca_{n}x{n}.bin" for n in range(5, 9))
    upper.update(f"path_op{k}_{n}x{n}.bin" for k, sizes in [(2, (6, 7, 8)), (3, (6, 7))] for n in sizes)
    if (a.exact != [str(DATA / "exact4.bin")] or len(a.upper) != len(upper)
            or {Path(p).name.split("@")[0] for p in a.upper} != upper):
        raise ValueError("expected original training-only paths")
    ens = [str(MODELS / Path(p).name) for p in a.teacher_ens.split(",")]
    if len(ens) != 6 or {Path(p).stem for p in ens} != {f"v{k}{s}" for k in (9, 3) for s in ("", "s1", "s2")}:
        raise ValueError("expected v9/v3 ensemble")
    a.teacher_ens = ",".join(ens)

    weights = {"lay_8x8.npz": 1., **{f"life_{n}x{n}.npz": .25 for n in range(5, 11)},
               **dict.fromkeys(WL, .25)}
    layers = []
    for p in a.layers:
        file, weight = Path(p).name.split("@")
        if weights.pop(file, None) != float(weight):
            raise ValueError(f"unexpected layer spec {p}")
        if name == "v21_zero" and file in WL:
            weight = "0"
        layers.append(f"{DATA / file}@{weight}")
    if weights:
        raise ValueError("incomplete layer list")
    a.layers = layers
    parent, a.seed, boost = ARMS[name]
    a.v21_parent = parent
    a.v21_bonus = BONUS if boost else {}
    if parent:
        a.steps, a.lr = 4000, 1e-4
    a.device, a.out = device, str(MODELS / f"{name}.pt")
    a.eval_every, a.keep_all = 2000, False
    return a


@torch.no_grad()
def diagnostics(names, device):
    """Separate rescue from indiscriminate promotion. Metadata never enters the network."""
    nets = {name: load(MODELS / f"{name}.pt", device) for name in names}
    for file, n in WL.items():
        with np.load(DATA / file) as z:
            board, cells, life, rank = z["board"], z["cells"], z["life"], z["rank"]
        for split, use in [("train", board % 10 != 1), ("held", board % 10 == 1)]:
            idx = np.flatnonzero(use)
            idx = idx[np.linspace(0, len(idx)-1, min(len(idx), 512), dtype=int)]
            top = rank[idx] < 1000
            long, short = life[idx] >= 32, life[idx] <= 7
            positions = torch.from_numpy(cells[idx]).to(device)
            for name, net in nets.items():
                h = train.layer_scores(net, positions, n, bs=32).cpu().numpy()
                if not np.isfinite(h).all():
                    raise ValueError(f"{name}: non-finite diagnostic scores")
                wins = h[:, :, None] < h[:, None, :]
                for tag, left, right in [("rescue", ~top, top), ("protect", top, ~top),
                                         ("within_top", top, top), ("within_below", ~top, ~top)]:
                    mask = (long & left)[:, :, None] & (short & right)[:, None, :]
                    print(f"{name} {file} {split} {tag}: {(wins & mask).sum()}/{mask.sum()} pairs correct")


def original():
    base = torch.load(MODELS / "v20a.pt", map_location="cpu", weights_only=False)
    if base["metrics"]["step"] != 30000 or base["cfg"] != {"ch": 32, "blocks": 8}:
        raise ValueError("expected final v20a")
    return base


def fit(name, device):
    base = original()
    args = recipe(base["args"], name, device)
    initial = None
    if args.v21_parent:
        if args.v21_parent != "v20a":
            expected = recipe(base["args"], args.v21_parent, device)
            base = torch.load(MODELS / f"{args.v21_parent}.pt", map_location="cpu", weights_only=False)
            if base["metrics"]["step"] != 30000 or base["args"] != vars(expected):
                raise ValueError("wrong replica parent")
        initial = base["state"]

    def extra(layer, h, t):
        n = WL.get(Path(layer.path).name)
        return args.v21_bonus[n] * coarse(h, t, args.teacher_tau) if n in args.v21_bonus else 0.

    print(f"{name} parent={args.v21_parent} seed={args.seed} steps={args.steps} "
          f"lr={args.lr} extra={args.v21_bonus}", flush=True)
    train.run(args, initial_state=initial, report_korf=False, extra_layer_loss=extra if args.v21_bonus else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=ARMS)
    ap.add_argument("--device", required=True)
    cli = ap.parse_args()
    if cli.name == "v21_plain":
        for file, n in WL.items():
            validate_wl(DATA / file, n)
    fit(cli.name, cli.device)
    if cli.name == "v21":
        diagnostics(["v16s", "v20a", "v21_plain", "v21"], cli.device)
    if cli.name == "v21_repeat":
        diagnostics(["v21_zero", "v21_quarter", "v21_repeat"], cli.device)
