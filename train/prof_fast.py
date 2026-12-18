"""Where a beam search's time goes, part by part, for any search beam_gpu.py can run (the prefilter and the move head
included). A diagnostic: nothing here changes a search. prof_beam.py is the older, coarser version for the plain beam.

    python train/prof_fast.py BOARDS.txt --model train/models/v28h.pt --W 1750 --prefilter 1.2 --proxy head
        --tuned --chunk 4096 --amp --device cuda [--count 20]

The first --count boards run as one batch, twice: once as usual (the wall time that counts), once with a timer at the end
of every part of a layer (Searcher.timer) and around three pieces of the network call. Every timer waits for the GPU
(torch.cuda.synchronize), so work is charged to the part that asked for it; that makes the timed run slower than the
usual one, and the shares are what matters. Parts, in the order a layer runs them:
  expand        children and their hashes (Searcher.expand)
  proxy         prefilter only: each child's proxy from its parent's score and move head
  dedup         duplicates within the layer (two stable sorts)
  lowest proxy  prefilter only: the lowest proxy among the copies of a state (scatter_reduce), the copies dropped
  seen          duplicates against the recent layers (Searcher._seen_before)
  reorder       the children's arrays brought into (board, hash) order
  endings       endings-table lookups and solutions found
  prefilter     prefilter only: rank by proxy, keep the best a x W per board
  network       scoring: input planes | trunk (convolutions, per-cell head, sums, chunk padding) | head windows | head MLP
  select        the best W per board by score (two stable sorts)
  store         the kept layer: parents and moves to the CPU, the new arrays, the recent-layers list
  loop          which boards are still active, the loop itself
"""
import argparse
import sys
import time

import beam_gpu as bg  # first: it sets MIOpen's mode (--tuned) before torch is imported
import torch

import model
from data import read_boards_txt

ORDER = ["expand", "proxy", "dedup", "lowest proxy", "seen", "reorder", "endings", "prefilter", "network", "select", "store", "loop"]
INSIDE = ["input planes", "head windows", "head MLP"]


def profile(S, net, boards, W, caps, dev):
    """Runs one timed batch. Returns (seconds per part, seconds per piece of the network call, counts, solutions)."""
    spent, inner, counts = {}, {}, {"layers": 0, "children": 0, "calls": 0}

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    last = [0.0]

    def mark(name):
        sync()
        now = time.perf_counter()
        spent[name] = spent.get(name, 0.0) + now - last[0]
        last[0] = now
        counts["layers"] += name == "store"

    def timed(name, f):
        def g(*x, **k):
            sync()
            t = time.perf_counter()
            out = f(*x, **k)
            sync()
            inner[name] = inner.get(name, 0.0) + time.perf_counter() - t
            return out
        return g

    def counted(f):
        def g(*x, **k):
            out = f(*x, **k)
            counts["children"] += len(out[4])
            return out
        return g

    wins = {w: getattr(type(net), w) for w in ("_window", "_window_rows") if hasattr(type(net), w)}
    keep = (model.features, S.expand, getattr(net, "move_head", None))
    model.features = timed("input planes", keep[0])
    S.expand = counted(keep[1])
    if keep[2] is not None:
        net.move_head = timed("head MLP", keep[2])
    for w, f in wins.items():
        setattr(type(net), w, staticmethod(timed("head windows", f)))
    S.timer, S.n_scored = mark, 0
    try:
        sync()
        last[0] = t0 = time.perf_counter()
        sols = S.solve_batch(boards, W, caps)
        sync()
        total = time.perf_counter() - t0
    finally:
        model.features, S.expand, S.timer = keep[0], keep[1], None
        if keep[2] is not None:
            del net.move_head
        for w, f in wins.items():
            setattr(type(net), w, staticmethod(f))
    spent["loop"] = spent.get("loop", 0.0) + total - sum(spent.values())   # the tail after the last mark
    counts["scored"] = S.n_scored
    return spent, inner, counts, sols, total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("boards")
    ap.add_argument("--model", required=True)
    ap.add_argument("--W", type=int, default=1750)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--prefilter", type=float, default=0.0)
    ap.add_argument("--proxy", default="parent", choices=["parent", "head"])
    ap.add_argument("--tuned", action="store_true", help="as beam_gpu.py --tuned (read before torch is imported)")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-parts", action="store_true", help="only the usual run's wall time (after the warm-up)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    n, boards = read_boards_txt(a.boards)
    bl = [list(map(int, b)) for b in boards[:a.count]]
    net = model.load(a.model, dev)
    S = bg.Searcher(n, dev, [net], "net", a.K, amp=a.amp, blend=0.0, chunk=a.chunk)
    S.prefilter, S.proxy = a.prefilter, a.proxy
    caps = [int(3 * bg.manhattan(b, n) + 50) for b in bl]
    S.solve_batch(bl[:1], min(a.W, 100), caps[:1])          # warm-up: kernels chosen, tables built
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    plain = S.solve_batch(bl, a.W, caps)
    if dev == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    assert all(s is None or bg.replay(b, n, s) for b, s in zip(bl, plain))
    solved = [len(s) for s in plain if s is not None]
    how = (f", prefilter {a.prefilter:g} x W by proxy '{a.proxy}'" if a.prefilter else "") + (", MIOpen tuned" if bg.TUNED else "")
    print(f"{n}x{n}, {len(bl)} boards in one batch, W={a.W}, {a.model}, chunk {a.chunk}{how}, device {dev}{', amp' if S.amp else ''}: "
          f"{len(solved)}/{len(bl)} solved, mean {sum(solved) / max(1, len(solved)):.1f} moves")
    if a.no_parts:
        print(f"  usual run {wall:.2f} s ({wall / len(bl):.3f} s/board)")
        return None
    spent, inner, counts, sols, total = profile(S, net, bl, a.W, caps, dev)
    assert sols == plain, "the timed run must give the usual run's solutions"
    print(f"  usual run {wall:.2f} s ({wall / len(bl):.3f} s/board); timed run {total:.2f} s; {counts['layers']:,} layers, "
          f"{counts['children']:,} children, {counts['scored']:,} positions scored")
    rows = []
    for name in ORDER:
        x = spent.get(name, 0.0)
        if name == "network":
            rest = x - sum(inner.values())
            rows.append((name, x))
            rows += [("  input planes", inner.get("input planes", 0.0)), ("  trunk", rest)]
            rows += [(f"  {k}", inner[k]) for k in INSIDE[1:] if k in inner]
        elif name not in ("proxy", "prefilter") or x > 0:
            rows.append((name, x))
    for name, x in rows:
        per = 1e6 * x / max(1, counts["scored"] if name.startswith("  ") or name == "network" else counts["children"])
        print(f"  {name:16s} {x:8.2f} s  {100 * x / total:5.1f}%   {per:6.3f} us per {'position scored' if name.startswith('  ') or name == 'network' else 'child'}")
    return spent, inner, counts, total


if __name__ == "__main__":
    main()
