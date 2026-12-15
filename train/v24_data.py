"""v24 data. One frozen wide beam, two rankings of exactly the same states.

Run through v24_dev.py. A transpose changes both the cell coordinates and tile
names. The lifetime follows the state, even when its student rank changes.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import beam_gpu as bg
import compare
import layers
import model
from v18_dev import MODELS
from v19_data import verified_lengths

ROOT = Path("train/data/v24")
WIDTH, CUT, LONG, CAP, EVERY, M = 4000, 1000, 32, 64, 8, 128
COUNTS = {5: 600, 6: 400, 7: 300, 8: 200, 9: 175, 10: 150}
VIEWS = ("self", "flip", "cross")
GROUP, DEPTHS = 8, 3


def starts(kind, n):
    return ROOT / f"v24_{kind}_{n}.txt"


def archive(view, n):
    return ROOT / f"v24_{view}_{n}x{n}.npz"


def verified(search, boards, width, generator):
    caps = [3 * bg.manhattan(b, search.n) + 50 for b in boards]
    paths = search.solve_batch(boards, width, caps)
    lengths = verified_lengths(boards, paths, search.n, generator)
    if not np.isfinite(lengths).all():
        raise ValueError(f"only {np.isfinite(lengths).sum()}/{len(boards)} verified at W={width}")
    return lengths, paths


def rerank(search, cells, ids):
    """Score the twin layer in one batch. Break ties by the twin's own hash."""
    twin = bg.transpose_cells(cells.to(search.dev), search.n)
    scores = search.score(twin, ids.to(search.dev)).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("non-finite twin score")
    hashes = search.hash(twin).cpu().numpy()
    return twin.cpu().numpy(), scores, hashes


def frontiers(search, width, cut, m):
    """Yield board-local rows in *native* order, with order[twin rank] = native rank."""
    life = layers.lifetimes(search.links, CAP)
    last = {}
    for j, (_, _, ids) in enumerate(search.links):
        for b in torch.unique_consecutive(ids).tolist():
            last[b] = j
    search.links = []
    for j, top in enumerate(search.tops):
        if top is None:
            continue
        ids, cells = top
        if len(cells) != len(life[j]):
            raise ValueError("need the entire kept layer")
        twin, scores, hashes = rerank(search, cells, ids)
        for b in torch.unique_consecutive(ids).tolist():
            lo, hi = np.searchsorted(ids.numpy(), [b, b + 1])
            if j + LONG > last[b] or hi - lo < cut + m - m // 2:
                continue
            if hi - lo > width:
                raise ValueError("layer exceeds beam width")
            s = slice(lo, hi)
            order = np.lexsort((hashes[s], scores[s]))
            yield b, j + 1, cells[s].numpy(), twin[s], life[j][s].numpy(), order
    search.tops = []


def pick(board, depth, cells, twin, life, order, cut=CUT, m=M):
    """All three files have identical record keys and shapes. Only cross re-mines."""
    inverse = np.argsort(order)
    for view in VIEWS:
        idx = order if view == "cross" else np.arange(len(life))
        rng = np.random.default_rng([24, cells.shape[1], board, depth])
        stats = dict(records=0, kept=0, long=0, viol=0, full=0)
        rank, stratum = layers.strata(rng, life[idx], cut, LONG, m, stats)
        r = idx[rank]
        yield view, dict(cells=(cells if view == "self" else twin)[r], life=life[r].astype(np.int16),
                         board=np.int32(board), depth=np.int32(depth), rank=rank.astype(np.int32),
                         native_rank=r.astype(np.int32), twin_rank=inverse[r].astype(np.int32), stratum=stratum)


def groups(life, order, cut=CUT):
    """Masks in native indexing. X survived AND was top in the expert, below in the student."""
    expert = np.arange(len(life)) < cut
    student = np.argsort(order) < cut
    lost = (life >= LONG) & ~student
    return lost & expert, student, expert & ~student & (life <= 7), lost


def build(search, boards, generator, screen):
    n = search.n
    records = {v: [] for v in VIEWS}
    samples, keys, sources = [], [], []
    counts = np.zeros(4, dtype=np.int64)
    rng = np.random.default_rng(240)
    batch = 100000 // WIDTH
    search.record_top, search.record_every, search.keep_links = WIDTH, EVERY, True
    for i in range(0, len(boards), batch):
        chunk = boards[i:i + batch]
        _, paths = verified(search, chunk, WIDTH, generator)
        sources.extend(paths)
        eligible = [[] for _ in chunk]
        for b, d, c, t, life, order in frontiers(search, WIDTH, CUT, M):
            x, top, short, lost = groups(life, order, CUT)
            counts += (1, x.sum(), lost.sum(), (life[CUT:] >= LONG).sum())
            if screen:
                if min(x.sum(), short.sum()) >= GROUP:
                    idx = [rng.choice(np.flatnonzero(mask), GROUP, replace=False) for mask in (x, top, short)]
                    eligible[b].append((d, t[np.array(idx)]))
            else:
                for view, row in pick(i + b, d, c, t, life, order, CUT, M):
                    records[view].append(row)
        if screen:
            for b, rows in enumerate(eligible):
                if len(rows) >= DEPTHS:
                    for j in sorted(rng.choice(len(rows), DEPTHS, replace=False)):
                        d, sample = rows[j]
                        keys.append((i + b, d))
                        samples.append(sample)
        print(f"{n}x{n} source {len(sources)}/{i + len(chunk)} verified, {counts[0]} layers", flush=True)
    search.record_top, search.keep_links = 0, False
    total, new, lost, native = map(int, counts)
    if not total:
        raise ValueError("no eligible layers")
    print(f"per layer native {native/total:.2f}, twin {lost/total:.2f}, newly exposed {new/total:.2f} "
          f"({new/max(1, lost):.1%} of twin violations)", flush=True)
    if screen:
        check(search, generator, samples, keys, sources, counts)
        return
    for view, rows in records.items():
        data = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
        exposed = (data["life"] >= LONG) & (data["native_rank"] < CUT) & (data["twin_rank"] >= CUT)
        print(f"{view}: sampled X per record {exposed.sum(1).mean():.2f}")
        if not np.array_equal(np.unique(data["board"]), np.arange(len(boards))):
            raise ValueError("a training start contributed no records")
        np.savez(archive(view, n), **data, n=n, m=M, model="v23d.pt", teacher="life", view=view,
                 W=WIDTH, narrow=CUT, long=LONG, life_cap=CAP, life_scale=8, every=EVERY,
                 model2="", W2=0, blend=0., agg="mean", src=np.zeros_like(data["stratum"]),
                 t=-data["life"].astype(np.float32)/8, source=np.asarray(sources, dtype="S"))
    print(f"{n}x{n} wrote {total} records per view, {sum(r['board'] % 10 != 1 for r in records['self'])} train")


def coverage(counts, starts_used):
    total, new, lost, _ = map(int, counts)
    return starts_used >= 80 and total > 0 and new >= 8 * total and 4 * new >= lost


def advantages(y):
    """[start, depth, group, sample]. Average within starts before computing SE."""
    if y.ndim != 4 or y.shape[1:] != (DEPTHS, 3, GROUP) or len(y) < 2 or not np.isfinite(y).all():
        raise ValueError("bad restart results")
    means = y.mean(axis=(1, 3))
    diff = means[:, :1] - means[:, 1:]
    delta = diff.mean(0)
    upper = delta + 2 * diff.std(0, ddof=1) / np.sqrt(len(diff))
    print(f"X - [student top, same disagreement short], {len(y)} starts: mean {delta}, mean + 2 SE {upper}")
    return bool((delta <= [-1., -1.5]).all() and (upper < 0).all())


def check(search, generator, samples, keys, sources, counts):
    used = len(samples) // DEPTHS
    if not coverage(counts, used):
        raise SystemExit(f"Insufficient new lines or eligible starts ({used}). Keep v23d.")
    cells = np.asarray(samples).reshape(used, DEPTHS, 3, GROUP, -1)
    flat = cells.reshape(-1, search.N)
    lengths, paths = [], []
    batch = 100000 // 128
    for i in range(0, len(flat), batch):
        y, p = verified(search, flat[i:i + batch].tolist(), 128, generator)
        lengths.extend(y)
        paths.extend(p)
    print(f"restart solutions {len(paths)}/{len(flat)} verified", flush=True)
    np.savez(ROOT / "v24_screen.npz", cells=cells, keys=np.asarray(keys).reshape(used, DEPTHS, 2),
             source=np.asarray(sources, dtype="S"), paths=np.asarray(paths, dtype="S").reshape(cells.shape[:-1]),
             counts=counts)
    if not advantages(np.asarray(lengths).reshape(cells.shape[:-1])):
        raise SystemExit("Restart screen missed. Keep v23d.")
    print("v24 screen passed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("n", type=int, choices=COUNTS)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"))
    ap.add_argument("--generator", required=True, type=Path)
    args = ap.parse_args()
    if args.screen and args.n != 8:
        ap.error("screen only at 8x8")
    net = model.load(MODELS / "v23d.pt", args.device)
    s = bg.Searcher(args.n, args.device, net, K=12, amp=True)
    build(s, compare.read_boards(starts("screen" if args.screen else "train", args.n)), args.generator, args.screen)
