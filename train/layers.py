"""Same-layer sets: samples of what a beam layer holds, each position labelled with a teacher's value.

The order-mode teacher loss (train.py) compares positions two moves from a common start, at most four moves apart. A
beam does something else: it ranks a whole layer, thousands of positions from different subtrees, and keeps the best W.
A net can order every small neighbourhood like its teacher and still mis-rank far-apart positions, because the local
loss never compares them (v10: 1-2 moves of lookahead barely help, width helps a lot, so its errors are long-range).
These records supply that comparison, for a teacher whose values are coherent across a layer.

  python train/layers.py build BOARDS OUT.npz --model SPEC[,SPEC...] --teacher SPEC [--W 1000] [--every 8] [--m 32]
         [--model2 SPEC --W2 250] [--agg mean] [--amp] [--blend 0] [--K 12] [--batch auto] [--first 0] [--count N]
         [--seed 0]
  python train/layers.py agree FILE.npz --model SPEC[,SPEC...] [--agg mean|smean] [--gap 2] [--amp]

SPEC: one of our checkpoints, dca:FORKDIR, or dca:PATH/model_state_dict.pt (see xsearch.load_dca_net).
build runs the beam of --model (the student's own beam: the positions it likes, right or wrong) on TRAINING boards, and
at every --every-th depth takes --m positions at random from each board's kept layer. With --model2 (the teacher's
own beam, --W2 wide) a record is half from each beam at the same depth of the same board, so the positions the
student kept are compared with the ones a better search would have kept (all from one beam where the other has too
few, e.g. after it solved the board). --teacher then scores every position.
Output .npz: cells (R, m, N) uint8, t (R, m) float32, src (R, m) uint8 (0 = --model's beam, 1 = --model2's), board (R,)
int32, depth (R,) int32, n, m, plus the settings.
agree prints how well --model ranks each record compared with the stored teacher values: layer_pairs / layer_top
(train.layer_agreement), overall and by third of each board's search, next to Manhattan distance as the scorer.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beam_gpu as bg  # noqa: E402
from data import read_boards_txt  # noqa: E402
from model import load as load_model  # noqa: E402


def load_spec(spec, n, dev):
    if spec.startswith("dca:"):
        from xsearch import load_dca_net
        return load_dca_net(spec[4:], n, dev)
    return load_model(spec, dev)


@torch.no_grad()
def score_all(S, cells, bs=16384):
    """Searcher scores (net or ensemble, as the beam would use them within one record) for (R, M, N) records."""
    R, M, N = cells.shape
    out = []
    per = max(1, bs // M)
    for i in range(0, R, per):
        c = cells[i:i + per].to(S.dev)
        r = len(c)
        grp = torch.arange(r, device=S.dev).repeat_interleave(M)  # one group per record (smean statistics)
        out.append(S.score(c.reshape(r * M, N), grp).float().view(r, M).cpu())
    return torch.cat(out)


def pick(rng, a, b, m):
    """m distinct positions for one (board, depth): half from each beam's layer when both can give half, else all from
    the one that has m. Returns (cells (m, N), src (m,) 0 = first beam, 1 = second) or None."""
    if b is not None and len(a) >= m // 2 and len(b) >= m // 2:
        xa = a[rng.choice(len(a), m // 2, replace=False)]
        seen = {x.tobytes() for x in xa}
        rest = [x for x in b[rng.permutation(len(b))] if x.tobytes() not in seen][:m - m // 2]
        if len(rest) == m - m // 2:
            return np.concatenate([xa, np.array(rest)]), np.r_[np.zeros(m // 2, np.uint8), np.ones(m - m // 2, np.uint8)]
    for src, x in ((0, a), (1, b)):
        if x is not None and len(x) >= m:
            return x[rng.choice(len(x), m, replace=False)], np.full(m, src, np.uint8)
    return None


def build(a):
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    n, boards = read_boards_txt(a.boards)
    N = n * n
    if N > 256:
        sys.exit("layer sets store uint8 tiles (boards up to 16x16)")
    ids = list(range(a.first, min(len(boards), a.first + a.count)))
    cache = {}

    def get(spec):
        if spec not in cache:
            cache[spec] = load_spec(spec, n, dev)
        return cache[spec]

    S = bg.Searcher(n, dev, [get(m) for m in a.model.split(",")], "net", a.K, amp=a.amp, blend=a.blend, agg=a.agg,
                    chunk=a.chunk)
    S.record_top, S.record_every = a.W, a.every
    S2 = None
    if a.model2:
        S2 = bg.Searcher(n, dev, [get(a.model2)], "net", a.K, amp=False, blend=0.0, chunk=a.chunk)
        S2.record_top, S2.record_every = a.W2, a.every
    rng = np.random.default_rng(a.seed)
    bsz = max(1, 300000 // (3 * max(a.W, a.W2 if S2 else 0))) if a.batch == "auto" else int(a.batch)
    C, Sr, Bd, Dp = [], [], [], []
    solved = [0, 0]
    t0 = time.time()
    for s0 in range(0, len(ids), bsz):
        chunk = ids[s0:s0 + bsz]
        bl = [boards[i].tolist() for i in chunk]
        caps = [int(3 * bg.manhattan(b, n) + 50) for b in bl]
        solved[0] += sum(x is not None for x in S.solve_batch(bl, a.W, caps))
        ta, S.tops = S.tops, []
        tb = []
        if S2:
            solved[1] += sum(x is not None for x in S2.solve_batch(bl, a.W2, caps))
            tb, S2.tops = S2.tops, []
        for d in range(max(len(ta), len(tb))):
            ea = ta[d] if d < len(ta) else None
            eb = tb[d] if d < len(tb) else None
            if ea is None and eb is None:
                continue
            for j, i in enumerate(chunk):
                xa = ea[1][ea[0] == j].numpy() if ea is not None else np.zeros((0, N), np.uint8)
                xb = eb[1][eb[0] == j].numpy() if eb is not None else None
                got = pick(rng, xa, xb, a.m)
                if got is None:
                    continue
                C.append(got[0]); Sr.append(got[1]); Bd.append(i); Dp.append(d + 1)
        print(f"  boards {chunk[0]}..{chunk[-1]}: {len(C):,} records, {(time.time() - t0) / (s0 + len(chunk)):.2f} s/board",
              flush=True)
    if not C:
        sys.exit(f"no records (boards: {len(ids)}); nothing written to {a.out}")
    cells = torch.from_numpy(np.array(C, np.uint8))
    src = np.array(Sr, np.uint8)
    T = bg.Searcher(n, dev, [get(a.teacher)], "net", 0, amp=False, blend=0.0, chunk=a.chunk)
    t = score_all(T, cells).numpy().astype(np.float32)
    np.savez_compressed(a.out, cells=cells.numpy(), t=t, src=src, board=np.array(Bd, np.int32),
                        depth=np.array(Dp, np.int32), n=np.int32(n), m=np.int32(a.m), model=a.model,
                        model2=a.model2 or "", teacher=a.teacher, W=np.int32(a.W), W2=np.int32(a.W2 if S2 else 0),
                        every=np.int32(a.every), blend=np.float32(a.blend), agg=a.agg)
    sp = t.max(1) - t.min(1)
    print(f"{n}x{n}: {len(ids)} boards ({solved[0]} solved{f', {solved[1]} by the second beam' if S2 else ''}) -> "
          f"{len(C):,} records x {a.m} -> {a.out}; teacher spread within a record: mean {sp.mean():.1f}, median "
          f"{np.median(sp):.1f} moves; wall {time.time() - t0:.0f}s")
    mixed = (src.min(1) == 0) & (src.max(1) == 1)
    if mixed.any():
        d = np.array([t[i][src[i] == 0].mean() - t[i][src[i] == 1].mean() for i in np.nonzero(mixed)[0]])
        print(f"mixed records: {int(mixed.sum()):,}; teacher value of the first beam's positions minus the second beam's, "
              f"same board and depth: mean {d.mean():+.2f} moves (first beam's worse on {100 * (d > 0).mean():.0f}% of records)")


def agree(a):
    from train import layer_agreement, manhattan_t
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    z = np.load(a.file)
    n = int(z["n"])
    cells, t = torch.from_numpy(z["cells"]), torch.from_numpy(z["t"]).float()
    board, depth = z["board"], z["depth"]
    S = bg.Searcher(n, dev, [load_spec(m, n, dev) for m in a.model.split(",")], "net", 0, amp=a.amp, blend=a.blend,
                    agg=a.agg, chunk=a.chunk)
    h = score_all(S, cells)
    R, M, N = cells.shape
    md = torch.cat([manhattan_t(cells[i:i + 512].reshape(-1, N).to(dev), n).view(-1, M).cpu() for i in range(0, R, 512)])
    last = {}
    for b, d in zip(board, depth):
        last[b] = max(last.get(b, 0), d)
    frac = np.array([d / last[b] for b, d in zip(board, depth)])
    print(f"{os.path.basename(a.file)}: {R:,} records x {M} from {len(last)} boards; teacher {z['teacher']}; "
          f"layers from {z['model']} W={int(z['W'])}; pairs need a teacher gap > {a.gap:g}")
    print(f"{'records':>22s} {'n':>7s}  model: layer_pairs layer_top   Manhattan: layer_pairs layer_top")
    for name, sel in (("all", np.ones(R, bool)), ("first third", frac <= 1 / 3), ("middle third", (frac > 1 / 3) & (frac <= 2 / 3)),
                      ("last third", frac > 2 / 3)):
        k = torch.from_numpy(np.nonzero(sel)[0])
        x, y = layer_agreement(h[k], t[k], a.gap), layer_agreement(md[k], t[k], a.gap)
        print(f"{name:>22s} {len(k):7d}  {x['layer_pairs']:18.4f} {x['layer_top']:9.4f} {y['layer_pairs']:24.4f} {y['layer_top']:9.4f}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build")
    p.add_argument("boards")
    p.add_argument("out")
    p.add_argument("--model", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--W", type=int, default=1000)
    p.add_argument("--model2", default=None, help="a second beam on the same boards (e.g. the teacher's own)")
    p.add_argument("--W2", type=int, default=250)
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--m", type=int, default=32)
    p.add_argument("--K", type=int, default=12)
    p.add_argument("--batch", default="auto")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int, default=1 << 30)
    p.add_argument("--seed", type=int, default=0)
    q = sp.add_parser("agree")
    q.add_argument("file")
    q.add_argument("--model", required=True)
    q.add_argument("--gap", type=float, default=2.0)
    for x in (p, q):
        x.add_argument("--agg", default="mean", choices=["mean", "max", "ucb", "smean"])
        x.add_argument("--blend", type=float, default=0.0)
        x.add_argument("--amp", action="store_true")
        x.add_argument("--chunk", type=int, default=16384)
        x.add_argument("--device", default="auto")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else agree(a)


if __name__ == "__main__":
    main()
