"""Fit a small correction to the last 1x1 convolution of v16s. See V18_DESIGN.md.

    python train/v18.py --model train/models/v16s.pt --data train/data --out train/models --device cuda

Only the training boards of the three item 19 outcome files determine the correction.
Both outputs are ordinary ExcessNet checkpoints. No change to training or search defaults.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import model


# Minimum *inclusive* solved outcome difference, in single-tile moves.
GAPS = {8: 8, 9: 14, 10: 28}


def read_outcomes(path, n, base):
    with np.load(path) as z:
        source = ("life" if n == 8 else "life2") + f"_{n}x{n}.npz"
        if (str(z["kind"]) != "rollout" or int(z["W"]) != 32 or int(z["n"]) != n
                or str(z["source"]) != source or Path(str(z["model"]).replace("\\", "/")).name != base.name):
            raise ValueError(f"{path}: expected item 19 W=32 rollouts from {source} with {base.name}")
        cells, t, solved, board = (z[k] for k in ("cells", "t", "solved", "board"))
    if (cells.ndim != 3 or cells.shape[2] != n * n or cells.shape[:2] != t.shape or t.shape != solved.shape
            or solved.dtype != bool or board.shape != (len(cells),) or board.dtype.kind not in "iu"):
        raise ValueError(f"{path}: invalid rollout arrays")
    if not np.all(np.isfinite(t[solved]) & (t[solved] >= 0) & (t[solved] == np.floor(t[solved]))):
        raise ValueError(f"{path}: bad solved label")
    # Never use the numeric cap stored in t, even in diagnostics.
    return cells, np.where(solved, t, np.nan).astype(np.float64), board


@torch.no_grad()
def scores(net, cells, n, jacobian=False, chunk=2048):
    """Exact forward scores and optionally their derivatives w.r.t. the head weights and bias."""
    shape = cells.shape[:2]
    flat = torch.from_numpy(cells.reshape(-1, n * n))
    h, jac = [], []

    def capture(_head, inputs, logits):
        # Each cell contributes softplus(logit) to the board sum.
        slope = logits.sigmoid()
        jac.append(torch.cat([(slope * inputs[0]).sum((2, 3)), slope.sum((2, 3))], 1).cpu())

    handle = net.head.register_forward_hook(capture) if jacobian else None
    try:
        for batch in flat.split(chunk):
            h.append(net(batch.to(net.head.weight.device), n)[0].cpu())
    finally:
        if handle is not None:
            handle.remove()
    pred = torch.cat(h).double().numpy().reshape(shape)
    if not jacobian:
        return pred
    return pred, torch.cat(jac).double().numpy().reshape(*shape, -1)


def pairs(t, board, gap):
    """Unordered solved pairs, weighted uniformly by start, then eligible record, then pair."""
    a, b = np.triu_indices(t.shape[1], 1)
    r, k = np.nonzero(np.abs(t[:, b] - t[:, a]) >= gap)  # NaN (unsolved) fails the comparison
    if not len(r):
        raise ValueError("no solved pairs clear the gap")
    records, counts = np.unique(r, return_counts=True)
    starts, inverse, per_start = np.unique(board[records], return_inverse=True, return_counts=True)
    w = np.repeat(1.0 / (len(starts) * per_start[inverse] * counts), counts)
    return r, a[k], b[k], w


def moments(h, jac, t, board, gap):
    """Normal equations for pairwise sign regression, partialling out the base margin per size."""
    r, i, j, w = pairs(t, board, gap)
    margin = h[r, j] - h[r, i]
    scale = np.sqrt(w @ (margin ** 2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("no spread in base scores")
    z = margin / scale
    x = (jac[r, j] - jac[r, i]) / scale
    y = np.sign(t[r, j] - t[r, i])
    # z has weighted second moment 1. Eliminate its free coefficient from the joint fit.
    # residual is orthogonal to z, so projecting y again on the right is unnecessary.
    residual = x - z[:, None] * ((w * z) @ x)
    return residual.T @ (w[:, None] * residual), residual.T @ (w * y)


def direction(stats):
    a, b = (np.mean(parts, axis=0) for parts in zip(*stats))
    penalty = 0.1 * np.trace(a) / len(b)
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("no independent head features")
    return np.linalg.solve(a + penalty * np.eye(len(b)), b)


def rms_ratio(change, base, t):
    """Relative RMS pair-margin change over ALL solved pairs, including small gaps and ties."""
    def energy(values):
        valid = np.isfinite(t)
        m = valid.sum(1, keepdims=True)
        mean = np.where(valid, values, 0).sum(1, keepdims=True) / m.clip(min=1)
        # Sum_{i<j} (x_i - x_j)^2 = m * sum_i (x_i - mean)^2.
        return (m * np.where(valid, values - mean, 0) ** 2).sum()

    return np.sqrt(energy(change) / energy(base))


@torch.no_grad()
def set_head(net, theta):
    net.head.weight.copy_(torch.as_tensor(theta[:-1]).view_as(net.head.weight))
    net.head.bias.fill_(float(theta[-1]))


def fit(net, sets):
    """sets maps size to (cells, t with NaNs for failures, board, gap). Return two bounded heads."""
    theta = torch.cat([p.detach().flatten() for p in net.head.parameters()]).cpu().double().numpy()
    stats, train = [], {}
    for n, (cells, t, board, gap) in sets.items():
        tr = board % 10 != 1
        c, y, ids = cells[tr], t[tr], board[tr]
        h, jac = scores(net, c, n, jacobian=True)
        stats.append(moments(h, jac, y, ids, gap))
        train[n] = (c, y, h, jac)
        print(f"{n}x{n} fit: {len(np.unique(ids))} starts, {len(ids)} records, "
              f"{np.isfinite(y).sum()}/{y.size} solved, gap >= {gap}")
    d = direction(stats)
    # Cap both parameter displacement and the effect on within-layer score differences.
    ratio = max(rms_ratio(jac @ d, h, y) for _, y, h, jac in train.values())
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("no usable outcome direction")
    step = min(2.0, 0.25 / ratio, 0.10 * np.linalg.norm(theta) / np.linalg.norm(d))
    heads = {}
    try:
        for name, fraction in (("v18b", 1.0), ("v18a", 0.5)):
            # Check the nonlinear score too. Halve the shared step if the linear estimate was low.
            for _ in range(12):
                head = theta + fraction * step * d
                set_head(net, head)
                ratios = [rms_ratio(scores(net, c, n) - h, h, y) for n, (c, y, h, _) in train.items()]
                if np.all(np.isfinite(ratios)) and max(ratios) <= 0.25 * fraction:
                    heads[name] = head
                    print(f"{name}: step {fraction * step:.5g}, RMS change by size {np.round(ratios, 4)}")
                    break
                step *= 0.5
            else:
                raise ValueError("could not bound the head update")
    finally:
        set_head(net, theta)
    return heads


def report(net, name, sets):
    for n, (cells, t, board, gap) in sets.items():
        h = scores(net, cells, n)
        for split, use in (("train", board % 10 != 1), ("held", board % 10 == 1)):
            y, ids, pred = t[use], board[use], h[use]
            if not len(y) or not np.any(np.abs(y[:, :, None] - y[:, None, :]) >= gap):
                print(f"{name} {n}x{n} {split}: no comparable pairs")
                continue
            r, i, j, w = pairs(y, ids, gap)
            acc = w @ ((pred[r, j] - pred[r, i]) * (y[r, j] - y[r, i]) > 0)
            print(f"{name} {n}x{n} {split}: {len(np.unique(ids[r]))} contributing starts, "
                  f"{len(r)} pairs, agreement {acc:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("train/models/v16s.pt"))
    ap.add_argument("--data", type=Path, default=Path("train/data"))
    ap.add_argument("--out", type=Path, default=Path("train/models"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    sets = {n: (*read_outcomes(args.data / f"out_{n}x{n}.npz", n, args.model), gap) for n, gap in GAPS.items()}
    net = model.load(args.model, args.device)
    heads = fit(net, sets)
    report(net, args.model.stem, sets)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, head in heads.items():
        set_head(net, head)
        report(net, name, sets)
        torch.save({"cfg": net.cfg, "state": net.state_dict(), "base": args.model.name, "gaps": GAPS},
                   args.out / f"{name}.pt")


if __name__ == "__main__":
    main()
