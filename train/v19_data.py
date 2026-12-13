"""Fresh v16s layers and replayable rollout archives for the v19 experiment."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import beam_gpu as bg
from data import manhattan_np, read_spd1
from v18_dev import replay  # summarize.replay

LAYERS = 8
POSITIONS = 8
EVERY = 16


def verified_lengths(cells, solutions, n, generator):
    """Verify nonempty paths twice. These samples exclude the goal, so empty means censored."""
    if len(cells) != len(solutions):
        raise ValueError("one solution slot required per position")
    t = np.full(len(cells), np.nan)
    # gen_data path writes every intermediate state. Bound temporary disk and RAM.
    with tempfile.TemporaryDirectory() as tmp:
        boards, csv, out = (Path(tmp) / f for f in ("boards.txt", "paths.csv", "paths.bin"))
        for first in range(0, len(t), 512):
            ids = []
            with boards.open("w") as b, csv.open("w", newline="") as f:
                f.write("id,solution\n")
                for i in range(first, min(first + 512, len(t))):
                    p = list(map(int, cells[i]))
                    if p == list(range(1, n*n)) + [0]:
                        raise ValueError("goal in nonterminal sample")
                    s = solutions[i]
                    if not s:
                        continue
                    if set(s).difference("UDLR") or not replay(p, n, s):
                        raise ValueError(f"bad replay at position {i}")
                    b.write("/".join(" ".join(map(str, p[j:j+n])) for j in range(0, n*n, n)) + "\n")
                    f.write(f"{len(ids)},{s}\n")
                    ids.append(i)
                    t[i] = len(s)
            if not ids:
                continue
            subprocess.run([generator, "path", boards, csv, out], check=True, stderr=subprocess.PIPE)
            d = read_spd1(out)
            found, ix = np.unique(d["board"], return_index=True)
            if (not np.array_equal(found, np.arange(len(ids)))
                    or not np.array_equal(d["label"][ix], t[ids])
                    or not np.array_equal(d["cells"][ix], np.asarray(cells)[ids])):
                raise ValueError("C++ verification disagrees with Python")
    return t


def depths(lengths):
    """Eight well-separated preterminal depths, rounded down to recorded layers."""
    if not np.isfinite(lengths).all():
        raise ValueError("incomplete source beam")
    d = lengths.astype(int)[:, None] * np.arange(1, LAYERS + 1) // ((LAYERS + 1) * EVERY) * EVERY
    if (d[:, 0] == 0).any() or (np.diff(d, axis=1) <= 0).any():
        raise ValueError("too few distinct source layers")
    return d


def sample(tops, depth, n, first):
    """Searcher.tops[d-1] is sorted by batch-local board ID, then by score and hash."""
    cells = np.empty((*depth.shape, POSITIONS, n*n), np.uint8)
    for b, row in enumerate(depth):
        rng = np.random.default_rng([19, n, first + b])
        for k, d in enumerate(row):
            ids, layer = tops[d - 1]
            lo, hi = np.searchsorted(ids.numpy(), [b, b + 1])
            if hi - lo < POSITIONS:
                raise ValueError("source layer too small")
            cells[b, k] = layer.numpy()[lo + rng.choice(hi - lo, POSITIONS, replace=False)]
    return cells


def solve(search, cells, width):
    boards = cells.tolist()
    caps = [3 * bg.manhattan(b, search.n) + 50 for b in boards]
    return search.solve_batch(boards, width, caps)


def collect(path, starts, first, n, net, device, generator):
    search = bg.Searcher(n, device, net, K=12, amp=True, blend=0.)
    search.record_top, search.record_every = 1000, EVERY
    records, layers, sources = [], [], []
    for i in range(0, len(starts), 100):
        chunk = starts[i:i+100]
        sols = solve(search, chunk, 1000)
        t = verified_lengths(chunk, sols, n, generator)
        print(f"{n}x{n} source {first+i}: {np.isfinite(t).sum()}/{len(t)} verified", flush=True)
        d = depths(t)
        records.append(sample(search.tops, d, n, first + i))
        layers.append(d)
        sources.extend(sols)
        search.tops = []
    cells = np.concatenate(records)
    flat = cells.reshape(-1, n*n)
    search.record_top = 0
    solutions = []
    for i in range(0, len(flat), 3125):
        sols = solve(search, flat[i:i+3125], 32)
        solutions.extend(s or "" for s in sols)
        print(f"{n}x{n} rollouts {len(solutions)}/{len(flat)} attempted", flush=True)
    # No trusted numeric labels. Reconstruct them on every load, including pilot reuse.
    np.savez_compressed(path, starts=starts, first=first, depth=np.concatenate(layers), cells=cells,
                        source=np.array(sources, dtype="S"), solution=np.array(solutions, dtype="S"))


def read(path, starts, first, n, generator):
    with np.load(path) as z:
        cells, d = z["cells"], z["depth"]
        if (int(z["first"]) != first or not np.array_equal(z["starts"], starts)
                or cells.shape != (len(starts), LAYERS, POSITIONS, n*n) or cells.dtype != np.uint8):
            raise ValueError(f"{path}: wrong starts or layer shape")
        source = [s.decode("ascii") for s in z["source"]]
        solutions = [s.decode("ascii") for s in z["solution"]]
    if not np.array_equal(d, depths(verified_lengths(starts, source, n, generator))):
        raise ValueError(f"{path}: wrong depths")
    flat = cells.reshape(-1, n*n)
    records = cells.reshape(-1, POSITIONS, n*n)
    if (not np.all(np.sort(flat, axis=1) == np.arange(n*n))
            or any(len({p.tobytes() for p in row}) != POSITIONS for row in records)):
        raise ValueError(f"{path}: invalid or duplicate positions")
    parity = (manhattan_np(starts, n)[:, None] + d) % 2
    if (manhattan_np(flat, n).reshape(cells.shape[:3]) % 2 != parity[:, :, None]).any():
        raise ValueError(f"{path}: depth parity mismatch")
    t = verified_lengths(flat, solutions, n, generator).reshape(-1, POSITIONS)
    print(f"{path}: {len(starts)} starts, {len(t)} records, {np.isfinite(t).sum()}/{t.size} rollouts verified")
    return records, t, np.repeat(first + np.arange(len(starts)), LAYERS)
