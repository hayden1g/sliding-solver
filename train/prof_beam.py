"""Where a beam search's time goes: a diagnostic, nothing here changes a search.

    python train/prof_beam.py BOARDS.txt --model train/models/v23d.pt --W 1000 [--count 20] [--amp] [--device cuda]

Runs beam_gpu.Searcher.solve_batch on the first --count boards (one batch) with timers around its parts, each timer
bracketed by torch.cuda.synchronize() so that GPU work is charged to the part that asked for it (this makes the run a
little slower than a normal one; the shares are what matters). Parts:
  net: features    building the input planes (model.features)
  net: the rest    convolutions, head, sum (Searcher.estimate minus features); includes padding to fixed chunks
  expand           generating children and their hashes (Searcher.expand)
  seen             duplicate check against the recent layers (Searcher._seen_before)
  endings          endings-table lookups (Searcher.lookup)
  everything else  dedup within the layer, the three sorts, selection, bookkeeping, moving results to the CPU
"""
import argparse
import time

import torch

import beam_gpu as bg
import model
from data import read_boards_txt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("boards")
    ap.add_argument("--model", required=True)
    ap.add_argument("--W", type=int, default=1000)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    n, boards = read_boards_txt(a.boards)
    bl = [list(map(int, b)) for b in boards[:a.count]]
    net = model.load(a.model, dev)
    S = bg.Searcher(n, dev, [net], "net", a.K, amp=a.amp, blend=0.0, chunk=a.chunk)
    caps = [int(3 * bg.manhattan(b, n) + 50) for b in bl]
    S.solve_batch(bl[:1], min(a.W, 100), caps[:1])          # warm-up: kernels chosen, tables built

    spent = {}

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def timed(name, f):
        def g(*x, **k):
            sync()
            t = time.perf_counter()
            out = f(*x, **k)
            sync()
            spent[name] = spent.get(name, 0.0) + time.perf_counter() - t
            return out
        return g

    model.features = timed("features", model.features)
    S.estimate = timed("estimate", S.estimate)
    S.expand = timed("expand", S.expand)
    S.lookup = timed("endings", S.lookup)
    bg.Searcher._seen_before = staticmethod(timed("seen", bg.Searcher._seen_before))
    sync()
    t0 = time.perf_counter()
    sols = S.solve_batch(bl, a.W, caps)
    sync()
    total = time.perf_counter() - t0
    assert all(s is None or bg.replay(b, n, s) for b, s in zip(bl, sols))
    solved = [len(s) for s in sols if s is not None]
    parts = [("net: features", spent.get("features", 0.0)),
             ("net: the rest", spent.get("estimate", 0.0) - spent.get("features", 0.0)),
             ("expand", spent.get("expand", 0.0)), ("seen", spent.get("seen", 0.0)), ("endings", spent.get("endings", 0.0))]
    parts.append(("everything else", total - sum(x for _, x in parts)))
    print(f"{n}x{n}, {len(bl)} boards in one batch, W={a.W}, {a.model}, device {dev}{', amp' if S.amp else ''}: "
          f"{len(solved)}/{len(bl)} solved, mean {sum(solved) / max(1, len(solved)):.1f} moves, {total:.1f} s "
          f"({total / len(bl):.2f} s/board with timers), {S.n_scored:,} positions scored")
    for name, x in parts:
        print(f"  {name:16s} {x:8.2f} s  {100 * x / total:5.1f}%")


if __name__ == "__main__":
    main()
