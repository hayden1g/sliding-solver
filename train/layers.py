"""Same-layer sets: samples of what a beam layer holds, each position labelled with a teacher's value.

The order-mode teacher loss (train.py) compares positions two moves from a common start, at most four moves apart. A
beam does something else: it ranks a whole layer, thousands of positions from different subtrees, and keeps the best W.
A net can order every small neighbourhood like its teacher and still mis-rank far-apart positions, because the local
loss never compares them (v10: 1-2 moves of lookahead barely help, width helps a lot, so its errors are long-range).
These records supply that comparison, for a teacher whose values are coherent across a layer.

  python train/layers.py build BOARDS OUT.npz --model SPEC[,SPEC...] --teacher SPEC [--W 1000] [--every 8] [--m 32]
         [--model2 SPEC --W2 250] [--agg mean] [--amp] [--blend 0] [--K 12] [--batch auto] [--first 0] [--count N]
         [--seed 0]
         [--life DELTA [--life-scale 4]]   (--teacher may then be the word life)
  python train/layers.py rollout IN.npz OUT.npz --model SPEC [--W 64] [--records N] [--sub 32]
  python train/layers.py rollout-check OUT.npz --model SPEC [--other OUT2.npz]
  python train/layers.py agree FILE.npz --model SPEC[,SPEC...] [--agg mean|smean] [--gap 2] [--amp]

SPEC: one of our checkpoints, dca:FORKDIR, or dca:PATH/model_state_dict.pt (see xsearch.load_dca_net).
build runs the beam of --model (the student's own beam: the positions it likes, right or wrong) on TRAINING boards, and
at every --every-th depth takes --m positions at random from each board's kept layer. With --model2 (the teacher's
own beam, --W2 wide) a record is half from each beam at the same depth of the same board, so the positions the
student kept are compared with the ones a better search would have kept (all from one beam where the other has too
few, e.g. after it solved the board). --teacher then scores every position.
Output .npz: cells (R, m, N) uint8, t (R, m) float32, src (R, m) uint8 (0 = --model's beam, 1 = --model2's), board (R,)
int32, depth (R,) int32, n, m, plus the settings.
Lifetimes (build --life DELTA, one beam only): a teacher that needs no network. For every kept position the beam's
own record says how many layers later it still had a descendant in the beam (its lifetime, capped at DELTA; positions
whose line is still alive when the board's search ends count as DELTA). Width helps because decisions deferred to
later layers are better than the same decisions made now, so a long-lived position is one the search, looking further,
judged worth keeping. Stored as life (R, m); with --teacher life the labels are t = -life / --life-scale, so the files
train like any layer set (a --layers-gap of 2 is then 2 * life-scale layers), at any board size.
  python train/layers.py life FILE.npz --model SPEC [--gap 2] [--amp]
checks that idea where a real teacher exists (FILE built with --life and a network --teacher, --model = the net whose
beam it was): for pairs of a record whose lifetimes differ by at least 8 / 16 / 32 layers, how often the teacher and
the net each agree with the lifetime order, and, where the net ranks the shorter-lived position better, whose side the
teacher takes. Above one half there, lifetimes know something the net does not.
Outcomes (rollout): the most direct teacher, and one that needs no network. For sampled positions of a layer file, run
a narrow beam from each position to the goal and record the length of the solution it finds: a real, replayed upper
bound on that position's distance. Positions of one record are at the same depth of the same board, so their outcomes
compare directly: which of them the search itself finishes shorter from. Unlike a lifetime (how long the beam kept a
line), an outcome also exists for the lines the beam dropped.
  python train/layers.py rollout IN.npz OUT.npz --model SPEC [--W 64] [--records N] [--sub 32] [--seed 0] [--amp]
writes OUT.npz in the layer-set format with t = solution length in moves (unsolved within the depth cap: the cap), so
it trains like any layer set: train.py --layers OUT.npz@weight@gap, gap in moves. The source's own labels are kept
as t0 (and life, src) for the check below.
  python train/layers.py rollout-check OUT.npz --model SPEC [--other OUT2.npz] [--amp]
asks whether outcomes carry information the net lacks. Referees: the source file's network teacher (t0), if it had
one, and --other, the same positions rolled out at another width. For pairs of a record whose outcomes differ by at
least 4 / 8 / 12 moves: how often the net and each referee order them as the outcome does, and, where the net orders
them the other way, whose side the referee takes (above one half: the outcome knows something the net does not).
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


def lifetimes(links, cap):
    """links: Searcher.links of one solve_batch. Returns, per layer, an int tensor: for each kept position the number
    of later layers in which it still has a descendant in the beam, capped at cap; positions with a descendant in
    their board's last layer (the search ended, they were never dropped) get cap."""
    L = len(links)
    if L == 0:
        return []
    B = int(max(int(b.max()) for _, _, b in links)) + 1
    last = torch.zeros(B, dtype=torch.long)
    for d, (_, _, b) in enumerate(links):
        last[torch.unique(b.long())] = d
    reach = [None] * L
    reach[L - 1] = torch.full((len(links[L - 1][2]),), L - 1, dtype=torch.long)
    for d in range(L - 2, -1, -1):
        r = torch.full((len(links[d][2]),), d, dtype=torch.long)
        par, child, _ = links[d + 1]
        if len(par):
            r.scatter_reduce_(0, par.long(), reach[d + 1][child.long()], reduce="amax", include_self=True)
        reach[d] = r
    out = []
    for d in range(L):
        life = (reach[d] - d).clamp(max=cap)
        out.append(torch.where(reach[d] >= last[links[d][2].long()], torch.full_like(life, cap), life))
    return out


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
    if a.life:
        if a.model2:
            sys.exit("--life records one beam's own lifetimes: not with --model2")
        S.keep_links = True
    elif a.teacher == "life":
        sys.exit("--teacher life needs --life DELTA")
    S2 = None
    if a.model2:
        S2 = bg.Searcher(n, dev, [get(a.model2)], "net", a.K, amp=False, blend=0.0, chunk=a.chunk)
        S2.record_top, S2.record_every = a.W2, a.every
    rng = np.random.default_rng(a.seed)
    bsz = max(1, 300000 // (3 * max(a.W, a.W2 if S2 else 0))) if a.batch == "auto" else int(a.batch)
    C, Sr, Bd, Dp, Lf = [], [], [], [], []
    solved = [0, 0]
    t0 = time.time()
    for s0 in range(0, len(ids), bsz):
        chunk = ids[s0:s0 + bsz]
        bl = [boards[i].tolist() for i in chunk]
        caps = [int(3 * bg.manhattan(b, n) + 50) for b in bl]
        solved[0] += sum(x is not None for x in S.solve_batch(bl, a.W, caps))
        ta, S.tops = S.tops, []
        life = None
        if a.life:
            life = lifetimes(S.links, a.life)
            S.links = []
        tb = []
        if S2:
            solved[1] += sum(x is not None for x in S2.solve_batch(bl, a.W2, caps))
            tb, S2.tops = S2.tops, []
        for d in range(max(len(ta), len(tb))):
            ea = ta[d] if d < len(ta) else None
            eb = tb[d] if d < len(tb) else None
            if ea is None and eb is None:
                continue
            if life is not None:   # one beam, uniform sample of the layer, with each position's lifetime
                if ea is None:
                    continue
                assert len(ea[0]) == len(life[d]), "recorded layer and links differ (record_top < W?)"
                for j, i in enumerate(chunk):
                    rows = (ea[0] == j).nonzero(as_tuple=True)[0]
                    if len(rows) < a.m:
                        continue
                    rows = rows[torch.from_numpy(rng.choice(len(rows), a.m, replace=False))]
                    C.append(ea[1][rows].numpy()); Sr.append(np.zeros(a.m, np.uint8)); Bd.append(i); Dp.append(d + 1)
                    Lf.append(life[d][rows].numpy().astype(np.int16))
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
    lf = np.array(Lf, np.int16) if a.life else np.zeros((0, a.m), np.int16)
    if a.teacher == "life":
        t = (-lf.astype(np.float32) / a.life_scale)
    else:
        T = bg.Searcher(n, dev, [get(a.teacher)], "net", 0, amp=False, blend=0.0, chunk=a.chunk)
        t = score_all(T, cells).numpy().astype(np.float32)
    np.savez_compressed(a.out, cells=cells.numpy(), t=t, src=src, life=lf, life_cap=np.int32(a.life),
                        life_scale=np.float32(a.life_scale), board=np.array(Bd, np.int32),
                        depth=np.array(Dp, np.int32), n=np.int32(n), m=np.int32(a.m), model=a.model,
                        model2=a.model2 or "", teacher=a.teacher, W=np.int32(a.W), W2=np.int32(a.W2 if S2 else 0),
                        every=np.int32(a.every), blend=np.float32(a.blend), agg=a.agg)
    if a.life:
        print(f"lifetimes (cap {a.life}): " + ", ".join(f">= {k}: {100 * (lf >= k).mean():.1f}%" for k in (1, 4, 8, 16, 32, a.life)
                                                         if k <= a.life) + f"; median {np.median(lf):.0f}")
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


def life_cmd(a):
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    z = np.load(a.file)
    if "life" not in z or len(z["life"]) == 0 or str(z["teacher"]) == "life":
        sys.exit("life needs a file built with --life DELTA and a network --teacher")
    n, cap = int(z["n"]), int(z["life_cap"])
    cells, t, lf = torch.from_numpy(z["cells"]), torch.from_numpy(z["t"]).float(), torch.from_numpy(z["life"]).float()
    S = bg.Searcher(n, dev, [load_spec(m, n, dev) for m in a.model.split(",")], "net", 0, amp=a.amp, blend=a.blend,
                    agg=a.agg, chunk=a.chunk)
    h = score_all(S, cells)
    board, depth = z["board"], z["depth"]
    last = {}
    for b, d in zip(board, depth):
        last[b] = max(last.get(b, 0), d)
    frac = np.array([d / last[b] for b, d in zip(board, depth)])
    R, M = t.shape
    print(f"{os.path.basename(a.file)}: {R:,} records x {M} from {len(last)} boards, beam of {z['model']} W={int(z['W'])}; "
          f"teacher {z['teacher']}; lifetimes capped at {cap}: " +
          ", ".join(f">= {k}: {100 * float((lf >= k).float().mean()):.1f}%" for k in (1, 8, 16, 32, cap) if k <= cap))
    print("pairs (i lives at least D layers longer than j). T = teacher, N = the net's score. 'T clear' = teacher gap > "
          f"{a.gap:g} moves.")
    print(f"{'records':>13s} {'D':>3s} {'pairs':>10s} {'N with life':>12s} {'T clear':>10s} {'T with life':>12s} "
          f"{'T with N':>9s} | {'N against life, T clear':>24s} {'T with life there':>18s}")
    for name, sel in (("all", np.ones(R, bool)), ("first third", frac <= 1 / 3), ("middle third", (frac > 1 / 3) & (frac <= 2 / 3)),
                      ("last third", frac > 2 / 3)):
        k = torch.from_numpy(np.nonzero(sel)[0])
        dl = lf[k][:, :, None] - lf[k][:, None, :]      # > 0: i lives longer
        dt = t[k][:, :, None] - t[k][:, None, :]        # < 0: teacher prefers i
        dh = h[k][:, :, None] - h[k][:, None, :]        # < 0: net prefers i
        for D in ([x for x in (8, 16, 32) if x <= cap] or [cap]):
            v = dl >= D
            c = v & (dt.abs() > a.gap)
            x = c & (dh > 0)
            f = lambda q, w: f"{float(q[w].float().mean()):.4f}" if w.any() else "n/a"  # noqa: E731
            print(f"{name:>13s} {D:3d} {int(v.sum()):10,d} {f(dh < 0, v):>12s} {int(c.sum()):10,d} {f(dt < 0, c):>12s} "
                  f"{f((dt * dh) > 0, c):>9s} | {int(x.sum()):24,d} {f(dt < 0, x):>18s}")


def rollout(a):
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    z = np.load(a.inp)
    n = int(z["n"])
    cells = z["cells"]
    R, M, N = cells.shape
    rng = np.random.default_rng(a.seed)
    rec = rng.permutation(R)[:a.records] if a.records else np.arange(R)
    rec.sort()
    sub = min(a.sub, M) if a.sub else M
    cols = np.stack([np.sort(rng.choice(M, sub, replace=False)) for _ in rec])
    pick_ = lambda x: x[rec[:, None], cols]  # noqa: E731
    C = pick_(cells)
    flat = C.reshape(-1, N)
    S = bg.Searcher(n, dev, [load_spec(m, n, dev) for m in a.model.split(",")], "net", a.K, amp=a.amp, blend=a.blend,
                    agg=a.agg, chunk=a.chunk)
    bsz = max(1, 300000 // (3 * a.W)) if a.batch == "auto" else int(a.batch)
    t = np.zeros(len(flat), np.float32)
    solved = np.zeros(len(flat), bool)
    t0 = time.time()
    for i in range(0, len(flat), bsz):
        bl = flat[i:i + bsz].tolist()
        caps = [int(3 * bg.manhattan(b, n) + 50) for b in bl]
        for j, (b, sol) in enumerate(zip(bl, S.solve_batch(bl, a.W, caps))):
            if sol is not None:
                assert bg.replay(b, n, sol), "rollout solution does not replay"
                t[i + j], solved[i + j] = len(sol), True
            else:
                t[i + j] = caps[j]
        done = min(len(flat), i + bsz)
        print(f"  {done:,} / {len(flat):,} rollouts, {(time.time() - t0) / done * 1000:.0f} ms each", flush=True)
    t, solved = t.reshape(len(rec), sub), solved.reshape(len(rec), sub)
    extra = {}
    if "t" in z:
        extra["t0"] = pick_(z["t"])
    for k in ("src", "life"):
        if k in z and len(z[k]) == R:
            extra[k] = pick_(z[k])
    np.savez_compressed(a.out, cells=C, t=t, solved=solved, board=z["board"][rec], depth=z["depth"][rec], n=np.int32(n),
                        m=np.int32(sub), model=a.model, W=np.int32(a.W), source=os.path.basename(a.inp),
                        source_teacher=str(z["teacher"]) if "teacher" in z else "", kind="rollout", **extra)
    sd = t.std(1)
    print(f"{n}x{n}: {len(rec):,} records x {sub} from {os.path.basename(a.inp)} ({len(set(z['board'][rec].tolist()))} boards), "
          f"beam W={a.W} of {a.model}: {int(solved.sum()):,} / {solved.size:,} solved; outcome mean {t.mean():.1f} moves, spread "
          f"within a record: sd {sd.mean():.2f}, max - min {np.mean(t.max(1) - t.min(1)):.1f}; "
          f"{(time.time() - t0) / solved.size * 1000:.0f} ms per rollout, {(time.time() - t0) / 60:.1f} min -> {a.out}")


def _corr(x, y):
    """Mean over records of the Pearson correlation between two (R, M) arrays (records with no spread skipped)."""
    x = x - x.mean(1, keepdim=True)
    y = y - y.mean(1, keepdim=True)
    den = (x.pow(2).sum(1) * y.pow(2).sum(1)).sqrt()
    ok = den > 0
    return float(((x * y).sum(1)[ok] / den[ok]).mean()) if ok.any() else float("nan")


def rollout_check(a):
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    z = np.load(a.file)
    if "kind" not in z or str(z["kind"]) != "rollout":
        sys.exit("rollout-check needs a file written by layers.py rollout")
    n = int(z["n"])
    cells, ell = torch.from_numpy(z["cells"]), torch.from_numpy(z["t"]).double()
    S = bg.Searcher(n, dev, [load_spec(m, n, dev) for m in a.model.split(",")], "net", 0, amp=a.amp, blend=a.blend,
                    agg=a.agg, chunk=a.chunk)
    h = score_all(S, cells).double()
    refs = []
    if "t0" in z and str(z["source_teacher"]) not in ("", "life"):
        refs.append((f"teacher {os.path.basename(str(z['source_teacher']))[:24]}", torch.from_numpy(z["t0"]).double()))
    if a.other:
        o = np.load(a.other)
        if o["cells"].shape != z["cells"].shape or not (o["cells"] == z["cells"]).all():
            sys.exit("--other must hold the same positions (same source, --records, --sub and --seed)")
        refs.append((f"rollout W={int(o['W'])}", torch.from_numpy(o["t"]).double()))
    R, M = ell.shape
    print(f"{os.path.basename(a.file)}: {R:,} records x {M}, {n}x{n}, rollouts W={int(z['W'])} of {z['model']}; unsolved "
          f"{int((~z['solved']).sum())}; outcome sd within a record {float(ell.std(1).mean()):.2f} moves")
    print(f"mean correlation within a record: outcome vs net score {_corr(ell, h):.3f}"
          + "".join(f"; outcome vs {nm} {_corr(ell, r):.3f}; net vs {nm} {_corr(h, r):.3f}" for nm, r in refs))
    dl = ell[:, None, :] - ell[:, :, None]            # > 0: i has the shorter outcome
    dh = h[:, :, None] - h[:, None, :]                # < 0: the net prefers i
    f = lambda q, w: f"{float(q[w].double().mean()):.4f}" if w.any() else "n/a"  # noqa: E731
    for nm, r in [("", None)] + refs:
        if r is None:
            print("pairs (i's outcome at least D moves shorter than j's): share the net orders the same way")
            print(f"{'D':>4s} {'pairs':>11s} {'net with outcome':>17s}")
        else:
            dr = r[:, :, None] - r[:, None, :]        # < 0: the referee prefers i
            print(f"referee = {nm} (pairs where it has a preference)")
            print(f"{'D':>4s} {'pairs':>11s} {'ref with outcome':>17s} {'ref with net':>13s} | {'net against outcome':>20s} "
                  f"{'ref with outcome there':>23s}")
        for D in (4, 8, 12):
            v = dl >= D
            if r is None:
                print(f"{D:4d} {int(v.sum()):11,d} {f(dh < 0, v):>17s}")
            else:
                c = v & (dr != 0)
                x = c & (dh > 0)
                print(f"{D:4d} {int(c.sum()):11,d} {f(dr < 0, c):>17s} {f((dr * dh) > 0, c):>13s} | {int(x.sum()):20,d} "
                      f"{f(dr < 0, x):>23s}")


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
    p.add_argument("--life", type=int, default=0, help="record each position's lifetime in the beam, capped at this")
    p.add_argument("--life-scale", type=float, default=4.0, help="--teacher life: t = -life / this")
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
    l = sp.add_parser("life")
    l.add_argument("file")
    l.add_argument("--model", required=True)
    l.add_argument("--gap", type=float, default=2.0)
    ro = sp.add_parser("rollout")
    ro.add_argument("inp")
    ro.add_argument("out")
    ro.add_argument("--model", required=True)
    ro.add_argument("--W", type=int, default=64)
    ro.add_argument("--records", type=int, default=0, help="this many records, chosen at random (0 = all)")
    ro.add_argument("--sub", type=int, default=32, help="positions per record, chosen at random (0 = all)")
    ro.add_argument("--K", type=int, default=12)
    ro.add_argument("--batch", default="auto")
    ro.add_argument("--seed", type=int, default=0)
    rc = sp.add_parser("rollout-check")
    rc.add_argument("file")
    rc.add_argument("--model", required=True)
    rc.add_argument("--other", default=None)
    for x in (p, q, l, ro, rc):
        x.add_argument("--agg", default="mean", choices=["mean", "max", "ucb", "smean"])
        x.add_argument("--blend", type=float, default=0.0)
        x.add_argument("--amp", action="store_true")
        x.add_argument("--chunk", type=int, default=16384)
        x.add_argument("--device", default="auto")
    a = ap.parse_args()
    {"build": build, "agree": agree, "life": life_cmd, "rollout": rollout, "rollout-check": rollout_check}[a.cmd](a)


if __name__ == "__main__":
    main()
