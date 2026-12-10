"""Readers for the training data written by gen_data (SPD1 binary) and for text board files."""
import numpy as np

SPD1_HEADER = 16


def read_spd1(path):
    """Return dict with n, cells (M, n*n) uint8, label (M,) int32, exact (M,) bool, board (M,) uint32."""
    with open(path, "rb") as f:
        head = f.read(SPD1_HEADER)
        if head[:4] != b"SPD1":
            raise ValueError(f"{path}: not an SPD1 file")
        n, rec, _ = np.frombuffer(head[4:16], dtype="<u4")
        n, rec = int(n), int(rec)
        if rec != 8 + n * n:
            raise ValueError(f"{path}: record size {rec} != 8 + n*n")
        dt = np.dtype([("board", "<u4"), ("label", "<u2"), ("flags", "u1"), ("pad", "u1"), ("cells", "u1", (n * n,))])
        arr = np.fromfile(f, dtype=dt)
    return {
        "n": n,
        "cells": np.ascontiguousarray(arr["cells"]),
        "label": arr["label"].astype(np.int32),
        "exact": (arr["flags"] & 1).astype(bool),
        "board": arr["board"].astype(np.uint32),
    }


def read_boards_txt(path):
    """Boards in '1 2 3/4 5 6/7 8 0' format -> (n, cells (B, n*n) uint8)."""
    rows = []
    n = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("/")
            n = len(parts)
            rows.append([int(x) for p in parts for x in p.split()])
    return n, np.array(rows, dtype=np.uint8 if n * n <= 256 else np.int16)  # int16 past 16x16 (tiles > 255)


def split_by_board(d, val_mod=20, val_rem=0):
    """Train/validation split by board id, so positions from one solution never straddle the split."""
    val = (d["board"] % val_mod) == val_rem
    take = lambda m: {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    return take(~val), take(val)


def manhattan_np(cells, n):
    """Manhattan distance for each board (B, n*n) -> (B,) int32."""
    cells = cells.astype(np.int32)
    idx = np.arange(n * n)
    r, c = idx // n, idx % n
    t = cells
    gr, gc = (t - 1) // n, (t - 1) % n
    d = np.abs(gr - r) + np.abs(gc - c)
    d[t == 0] = 0
    return d.sum(1).astype(np.int32)


def _lis(seq):
    import bisect
    tails = []
    for x in seq:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def linear_conflict_np(cells, n):
    """Admissible linear conflict (same definition as core.hpp), Python loop: use on small sets only."""
    out = np.zeros(len(cells), dtype=np.int32)
    for b, row in enumerate(cells):
        g = row.reshape(n, n).astype(int)
        extra = 0
        for i in range(n):
            seq = [(t - 1) % n for t in g[i] if t and (t - 1) // n == i]
            extra += 2 * (len(seq) - _lis(seq))
            seq = [(t - 1) // n for t in g[:, i] if t and (t - 1) % n == i]
            extra += 2 * (len(seq) - _lis(seq))
        out[b] = extra
    return out
