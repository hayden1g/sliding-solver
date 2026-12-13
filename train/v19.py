"""The fixed v19 update. Run via v19_dev.py to enforce the pilot and full gates."""
import numpy as np
import torch
from torch.nn import functional as F

import v18

BATCH = 16
LIMIT = .25


def anchors(path, n, count=2048):
    """Use ordinary life positions, never the lifetime labels or validation starts."""
    with np.load(path) as z:
        if int(z["n"]) != n or str(z["teacher"]) != "life" or int(z["W"]) != 1000:
            raise ValueError(f"{path}: expected W=1000 lifetime records for {n}x{n}")
        board = z["board"]
        cells = z["cells"]
    if (cells.ndim != 3 or cells.shape[1] < 8 or cells.shape[2] != n*n or cells.dtype != np.uint8
            or board.shape != (len(cells),) or board.dtype.kind not in "iu"):
        raise ValueError(f"{path}: invalid lifetime arrays")
    rows = np.flatnonzero(board % 10 != 1)
    rng = np.random.default_rng([19, n])
    rows = rng.choice(rows, count, replace=False)
    cols = rng.random((count, cells.shape[1])).argsort(axis=1)[:, :8]
    return cells[rows[:, None], cols]


def batches(counts, rng):
    """Four shuffled passes. Two independent partitions per record, both halves used once."""
    for _ in range(2):
        perm = {n: rng.random((count, 8)).argsort(axis=1) for n, count in counts.items()}
        for half in (0, 4):
            work = []
            for n, count in counts.items():
                for rows in rng.permutation(count).reshape(-1, BATCH):
                    work.append((n, rows[:, None], perm[n][rows, half:half+4]))
            rng.shuffle(work)
            yield from work


def preference(shift, t, gap):
    """i shorter than j calls for an increase in (h_j - h_i) relative to v16s."""
    keep = t[:, None, :] - t[:, :, None] >= gap  # inclusive, NaN on either side fails
    z = shift[:, None, :] - shift[:, :, None]
    loss = F.softplus(-z) + .25 * z  # BCE with soft target .75
    count = keep.sum((1, 2))
    per = loss.masked_fill(~keep, 0.).sum((1, 2)) / count.clamp_min(1)
    return per.sum() / (count > 0).sum().clamp_min(1)


def penalty(shift):
    """Mean squared change of within-record pair differences. Common offsets cancel."""
    return 2 * shift.var(dim=1, unbiased=True).mean()


def unfreeze(net):
    net.requires_grad_(False)
    net.blocks[-1].requires_grad_(True)
    net.head.requires_grad_(True)
    return [p for p in net.parameters() if p.requires_grad]


def training_sets(net, sets):
    out = {}
    for n, (cells, t, ids, gap) in sets.items():
        tr = ids % 10 != 1
        c, y = cells[tr], t[tr]
        if not (y[:, None, :] - y[:, :, None] >= gap).any():
            raise ValueError(f"{n}x{n}: no eligible training pairs")
        out[n] = c, y, v18.scores(net, c, n)
    return out


@torch.no_grad()
def bound(net, params, initial, train, life):
    """One common interpolation on training data only. Keep the first safe fraction."""
    final = [p.clone() for p in params]
    for k in range(12):
        fraction = 2. ** -k
        for p, a, b in zip(params, initial, final):
            p.copy_(torch.lerp(a, b, fraction))
        ratios = {}
        for n, (c, h) in life.items():
            ratios[f"life{n}"] = v18.rms_ratio(v18.scores(net, c, n) - h, h, np.zeros_like(h))
        for n, (c, t, h) in train.items():
            ratios[f"out{n}"] = v18.rms_ratio(v18.scores(net, c, n) - h, h, t)
        print(f"fraction {fraction:g}, relative RMS " + " ".join(f"{s}={r:.4f}" for s, r in ratios.items()))
        if all(np.isfinite(r) and r <= LIMIT for r in ratios.values()):
            return fraction
    raise ValueError("could not bound margin changes")


def update(net, sets, life_cells):
    train = training_sets(net, sets)
    life = {n: (c, v18.scores(net, c, n)) for n, c in life_cells.items()}
    params = unfreeze(net)
    initial = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=1e-5)
    device = params[0].device

    def shift(n, cells, h):
        batch = torch.from_numpy(cells.reshape(-1, n*n)).to(device)
        return net(batch, n)[0].view(h.shape) - torch.as_tensor(h, dtype=torch.float32, device=device)

    rng = np.random.default_rng(19)
    sizes = list(life)
    schedule = batches({n: len(c) for n, (c, _, _) in train.items()}, rng)
    for step, (n, r, j) in enumerate(schedule):
        c, t, h = train[n]
        labels = torch.as_tensor(t[r, j], dtype=torch.float32, device=device)
        pref = preference(shift(n, c[r, j], h[r, j]), labels, sets[n][3])
        a = sizes[step % len(sizes)]
        x, base = life[a]
        i = rng.choice(len(x), BATCH, replace=False)
        drift = penalty(shift(a, x[i], base[i]))
        opt.zero_grad(set_to_none=True)
        (pref + .04 * drift).backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 270 == 0:
            print(f"step {step+1}: batch preference {pref.item():.5f}, anchor MSE {drift.item():.5f}", flush=True)
    return bound(net, params, initial, train, life)


def fit(net, sets, life, path):
    v18.report(net, "v16s", sets)
    fraction = update(net, sets, life)
    v18.report(net, path.stem, sets)
    torch.save({"cfg": net.cfg, "state": net.state_dict(), "base": "v16s.pt",
                "gaps": v18.GAPS, "fraction": fraction}, path)
