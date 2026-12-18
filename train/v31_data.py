"""v31 training pairs and an optional CPU diagnostic. Nothing here searches."""
from pathlib import Path

import numpy as np
import torch

import beam_gpu
import model
import v24_data
from v25_dev import SIZES
from v28 import checkpoint

ROOT = Path("train/data/v31")
PARENT = "v28_joint"
HALF = 16


def archive(n):
    return ROOT / f"paired_{n}x{n}.npz"


def pack(cells, board, n):
    """Partition each native layer separately. Each output row stays on one board at one depth."""
    if (cells.shape != (len(board), 128, n*n) or cells.dtype != np.uint8
            or board.shape != (len(cells),) or board.dtype != np.int32):
        raise ValueError("wrong source shape or dtype")
    # The original columns are stratified. Shuffle before splitting into groups.
    rng = np.random.default_rng([310, n])
    j = rng.permuted(np.broadcast_to(np.arange(128), cells.shape[:2]), axis=1)
    x = cells[np.arange(len(board))[:, None], j].reshape(-1, HALF, n*n)
    return x, np.repeat(board, 128 // HALF)


@torch.inference_mode()
def score_pairs(net, x, n, device):
    """Keep aligned native and transpose columns together, including in the final short batch."""
    cells = np.empty((len(x), 2*HALF, n*n), dtype=np.uint8)
    scores = np.empty(cells.shape[:2], dtype=np.float32)
    for lo in range(0, len(x), 128):
        sl = slice(lo, lo+128)
        a = torch.from_numpy(x[sl]).to(device)
        b = beam_gpu.transpose_cells(a.reshape(-1, n*n), n).reshape_as(a)
        batch = torch.cat((a, b), dim=1)
        cells[sl] = batch.cpu().numpy()
        scores[sl] = net(batch.flatten(0, 1), n)[0].view(len(a), 2*HALF).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite parent scores")
    return cells, scores


def centered(scores):
    """One independent intercept per layer group and orientation."""
    h = scores.reshape(-1, 2, HALF)
    return h - h.mean(-1, keepdim=True)


def auxiliary(h, t, arm):
    if h.shape != t.shape or h.ndim != 2 or h.shape[1] != 2*HALF:
        raise ValueError("expected intact paired records")
    target = centered(t)
    if arm == "v31_sym":
        target = target.mean(1, keepdim=True)
    elif arm != "v31_copy":
        raise ValueError(arm)
    return (centered(h) - target).square().mean()


def diagnostics(h, t):
    """Compare two orientations and measure progress toward the frozen mean."""
    a, b = centered(h).unbind(1)
    target = centered(t).mean(1)
    error = ((a-target).square() + (b-target).square()).mean() / 2
    i, j = torch.triu_indices(HALF, HALF, 1)
    da, db = a[:, i] - a[:, j], b[:, i] - b[:, j]
    return dict(rms=float(((a-b)/2).square().mean().sqrt()),
                teacher_rmse=float(error.sqrt()),
                disagreement=float(((da * db) < 0).float().mean()),
                spread=float(centered(h).square().mean().sqrt()))


def sample(n):
    with np.load(v24_data.archive("self", n)) as z:
        ids = z["board"]
        held = np.flatnonzero(ids % 10 == 1)
        idx = held[np.linspace(0, len(held)-1, 48, dtype=int)]
        return pack(z["cells"][idx], ids[idx], n)[0]


def probe():
    torch.set_num_threads(1)
    net = model.load(checkpoint(PARENT), "cpu")
    for n in SIZES:
        _, t = score_pairs(net, sample(n), n, "cpu")
        print(n, diagnostics(torch.from_numpy(t), torch.from_numpy(t)), flush=True)


def build(n):
    # Internal GPU worker. The supervisor checks the source archives first.
    with np.load(v24_data.archive("self", n)) as z:
        x, board = pack(z["cells"], z["board"], n)
    cells, t = score_pairs(model.load(checkpoint(PARENT), "cuda"), x, n, "cuda")
    np.savez(archive(n), n=n, board=board, cells=cells, t=t)
    print(f"{archive(n)}: {len(t)} rows, {(board % 10 != 1).sum()} train", flush=True)
