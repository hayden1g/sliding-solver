"""Beam search on the GPU, guided by the excess-field network (or a simple built-in score for testing).

Many boards are solved at once: every board keeps its own beam of width W, but all beams live in one
tensor batch, so each layer is a few large GPU operations. Per layer: expand every state, update hashes
incrementally, drop duplicates (within the layer and against recent layers, per board), score children
with the network, keep the best W per board. A backward BFS "endings" table (all positions within K moves
of solved) lets a search finish early; a hit is completed by walking down the table.

Robustness: each board stops after cap = cap_mult * MD + cap_add layers (a solution longer than that is
junk anyway); boards left unsolved are retried at a wider beam (--retry factor). Optional --blend adds
blend * (sum of squared tile distances) to the network score, which pushes the beam to fix far tiles first.

Speed: network inputs go in fixed-size padded chunks, so MIOpen sees one batch shape per board size and
never re-tunes; --amp runs the convolutions in fp16 (the final per-board sum stays fp32).
Every returned solution is replayed before it is written.

Usage:
  python train/beam_gpu.py <boards.txt> <out.csv> --model train/models/v0.pt [--W 1000] [--K 12]
         [--batch auto] [--amp] [--blend 0] [--retry 4] [--first 0] [--count N] [--heuristic net|md2]
Output CSV columns match beam_baseline (id,moves,md,md_lc,seconds,valid,solution); md_lc is left blank.
"seconds" is the board's share of its batch's wall time.
"""
import argparse
import csv
import re
import os
import sys
import time

# Layer batch sizes vary; MIOpen's default (ROCm) searches kernels for every new shape, 4-11 s each. So: FAST (no
# search, a rule of thumb picks the kernel) unless --tuned (or SLIDING_TUNED=1) is given: then MIOpen's own default mode
# is left on (MIOPEN_FIND_MODE absent), it times its kernels once per shape and saves the choice, in a database of this
# repo (train/data/miopen_tuned/, so the PC's saved choices that FAST runs read are not touched). Item 35: 1.2-1.6x
# faster with a fixed --chunk, and slightly different float results, hence other (equally valid) solutions. Use --tuned
# only with a fixed --chunk, and expect the first run of a board size to spend up to a minute tuning.
TUNED = "--tuned" in sys.argv[1:] or os.environ.get("SLIDING_TUNED") == "1"
if TUNED:
    os.environ.pop("MIOPEN_FIND_MODE", None)
    _db = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "miopen_tuned")
    for _var, _sub in (("MIOPEN_USER_DB_PATH", "db"), ("MIOPEN_CUSTOM_CACHE_DIR", "cache")):
        if _var not in os.environ:
            os.makedirs(os.path.join(_db, _sub), exist_ok=True)
            os.environ[_var] = os.path.join(_db, _sub)
else:
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import read_boards_txt  # noqa: E402
from model import load as load_model  # noqa: E402

# tile-move letter -> blank displacement (row, col); same convention as core.hpp
LET = "UDLR"
DR = [1, -1, 0, 0]
DC = [0, 0, 1, -1]
PF_ALPHAS = (1.0, 1.25, 1.5, 2.0)  # prefilter multiples reported by --prefilter-check
KMUL = -7046029254386353131  # 0x9E3779B97F4A7C15 as int64: separates hash keys of different boards


def replay(board, n, moves):
    b = list(board)
    z = b.index(0)
    for m in moves:
        k = LET.index(m)
        r, c = z // n + DR[k], z % n + DC[k]
        if not (0 <= r < n and 0 <= c < n):
            return False
        to = r * n + c
        b[z], b[to] = b[to], 0
        z = to
    return b == list(range(1, n * n)) + [0]


def manhattan(board, n):
    return sum(abs((v - 1) // n - c // n) + abs((v - 1) % n - c % n) for c, v in enumerate(board) if v)


def transpose_lut(n, device):
    """Position map and tile relabelling for the transpose symmetry: reflect across the main diagonal and relabel each
    tile by its reflected goal cell. The goal maps to itself and every move maps to a move (U<->L, D<->R), so a board
    and its transpose have the same optimal distance (checked exhaustively on 3x3)."""
    i = torch.arange(n * n, device=device)
    tr = (i % n) * n + i // n
    lut = torch.zeros(n * n, dtype=torch.long, device=device)
    lut[1:] = tr[:-1] + 1  # tile v (goal cell v-1) -> tile whose goal cell is tr(v-1)
    return tr, lut


def transpose_cells(cells, n):
    tr, lut = transpose_lut(n, cells.device)
    out = torch.empty_like(cells)
    out[:, tr] = lut[cells.long()].to(cells.dtype)
    return out


class SymNet(torch.nn.Module):
    """Symmetric views: the mean of a net's score on a board and on its transpose (same distance by symmetry), a
    two-view ensemble whose diversity comes from the puzzle's geometry. Both views use one net, so the scales match.
    CLI: --views 2."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, cells, n):
        a = self.net(cells, n)[0].float()
        b = self.net(transpose_cells(cells, n), n)[0].float()
        return ((a + b) / 2,)


class LookNet(torch.nn.Module):
    """Lookahead scorer: a position's score is the lowest score its wrapped net gives any position exactly `depth`
    moves away (every move sequence, back-moves included). A uniform depth adds the same number of moves to every
    candidate, so the min alone orders them; it works for nets without a scale. 4**depth net evaluations per position,
    done in sub-batches of `sub` positions to bound memory. --model lookD:ckpt in the CLI."""

    def __init__(self, net, depth, sub=1024):
        super().__init__()
        self.net, self.depth, self.sub = net, depth, sub

    @staticmethod
    def expand(cells, ok, n):
        """All four blank moves of each position: (B*4, N) cells and validity (invalid moves inherit the parent)."""
        B, N = cells.shape
        z = (cells == 0).int().argmax(1)
        zr, zc = z // n, z % n
        ch = cells.unsqueeze(1).repeat(1, 4, 1)
        okk = ok.unsqueeze(1).repeat(1, 4)
        rows = torch.arange(B, device=cells.device)
        for k, (dr, dc) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
            rr, cc = zr + dr, zc + dc
            v = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
            to = (rr.clamp(0, n - 1) * n + cc.clamp(0, n - 1)).long()
            c = ch[:, k]
            t = cells[rows, to]
            c[rows[v], z[v].long()] = t[v]
            c[rows[v], to[v]] = 0
            okk[:, k] &= v
        return ch.view(B * 4, N), okk.view(B * 4)

    def forward(self, cells, n):
        if self.depth == 0:
            return self.net(cells, n)
        out = []
        for i in range(0, len(cells), self.sub):
            f = cells[i:i + self.sub]
            ok = torch.ones(len(f), dtype=torch.bool, device=cells.device)
            for _ in range(self.depth):
                f, ok = self.expand(f, ok, n)
            h = self.net(f, n)[0].float()
            h = torch.where(ok, h, torch.full_like(h, float("inf")))
            out.append(h.view(-1, 4 ** self.depth).min(1).values)
        return (torch.cat(out),)


class Searcher:
    def __init__(self, n, device, net=None, heuristic="net", K=12, seed=12345, seen_layers=32,
                 amp=False, blend=0.0, chunk=16384, agg="mean", lam=1.0):
        """net: one network or a list (an ensemble). agg combines ensemble predictions per state:
        mean, max (most pessimistic cost), ucb (mean + lam * std across members), or smean: each member divided by its
        own standard deviation over one board's positions in the current beam layer, then averaged -- for nets
        trained on ordering only, whose values have arbitrary, different scales. A positive scale per member, board and
        layer does not change that member's ordering within the board's layer, and per-board statistics keep a board's
        beam independent of the other boards in its batch."""
        self.n, self.N, self.dev = n, n * n, device
        self.nets = list(net) if isinstance(net, (list, tuple)) else ([net] if net is not None else [])
        self.net = self.nets[0] if self.nets else None
        if agg not in ("mean", "max", "ucb", "smean"):
            raise ValueError(f"unknown agg {agg}")
        self.agg, self.lam = agg, lam
        self.heuristic, self.seen_layers = heuristic, seen_layers
        self.record_cutoffs = False  # if True, solve_batch keeps per-layer score cutoffs in self.cutoffs
        self.record_top = 0          # if > 0, solve_batch keeps each layer's best record_top positions per board in self.tops
        self.record_every = 1        # with record_top: only depths that are multiples of this (None for the others)
        self.keep_links = False      # if True, solve_batch keeps every layer's (parent, child, board) links in self.links
        # Prefilter: the network normally scores every child of a layer (~2.7 per kept position). With prefilter = a
        # (>= 1), a board's children are first ranked by a cheap proxy, and only the best
        # ceil(a * W) are scored; the layer's W are then chosen among those by the network's score as usual.
        #   proxy "parent": the parent's score + c * (the move's change in Manhattan distance, +1 / -1), with c fitted
        #                   per board from the children scored so far; no extra network call. A state reached from
        #                   several parents takes the lowest of their proxies.
        #   proxy "net":    the score of a second, cheaper network (proxy_net) on every child: a cascade
        #   proxy "head":   the parent's score + the move's change in Manhattan distance + the network's own move head
        #                   (model.QNet.forward_q: its estimate of how the rest of the child's score differs from the
        #                   parent's), read off when the parent itself was scored; no extra network call. With
        #                   prefilter = 1 the proxy alone picks each layer's W, and the network scores only those.
        self.prefilter = 0.0
        self.proxy = "parent"
        self.proxy_net = None
        self.n_proxy = 0              # positions scored by proxy_net
        self.prefilter_check = False  # score every child as usual, and count how many of each layer's kept W the
        self.pf_stats = {}            # prefilter would have passed at a = PF_ALPHAS: {a: [passed, kept]}
        self.n_scored = 0             # positions scored by the network in solve_batch (all calls)
        self.timer = None             # prof_fast.py: called with a part's name where that part of a layer ends
        self.amp, self.blend, self.chunk = amp and device == "cuda", blend, chunk
        g = torch.Generator().manual_seed(seed + n)
        self._step_t = {}
        self.Z = torch.randint(-2**62, 2**62, (self.N, self.N), generator=g, dtype=torch.int64).to(device)
        idx = torch.arange(self.N, device=device)
        self.r, self.c = idx // n, idx % n
        self.dt = torch.uint8 if self.N <= 256 else torch.int16  # tiles above 255 past 16x16
        self.goal = torch.tensor(list(range(1, self.N)) + [0], dtype=self.dt, device=device)
        self._build_endings(K)

    # ---------- basics ----------
    def hash(self, cells):
        return self.Z[torch.arange(self.N, device=self.dev), cells.long()].sum(1)

    def expand(self, cells, z, prev, h):
        """All legal children except undoing the previous move. Returns child tensors and (parent, move)."""
        n = self.n
        zr, zc = z // n, z % n
        # all four moves at once: rows of the (4, N) mask are the moves, so its nonzero entries come move by move and,
        # within a move, by parent -- the order of one nonzero per move, concatenated (item 40: one sync, not four)
        dr, dc = self._steps(z)
        rr, cc = zr[None, :] + dr[:, None], zc[None, :] + dc[:, None]
        to = rr * n + cc
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n) & (to != prev[None, :])
        mv, par = ok.nonzero(as_tuple=True)
        nz = to[mv, par]
        ch = cells[par].clone()
        z0 = z[par]
        rows = torch.arange(len(par), device=self.dev)
        t = ch[rows, nz].long()
        ch[rows, z0] = t.to(ch.dtype)
        ch[rows, nz] = 0
        hh = h[par] + self.Z[z0, t] - self.Z[nz, t] + self.Z[nz, 0] - self.Z[z0, 0]
        return ch, nz, z0, hh, par, mv

    def _steps(self, z):
        """DR and DC as tensors on z's device with z's dtype (cached)."""
        key = (z.dtype, str(z.device))
        if key not in self._step_t:
            self._step_t[key] = (torch.tensor(DR, dtype=z.dtype, device=z.device),
                                 torch.tensor(DC, dtype=z.dtype, device=z.device))
        return self._step_t[key]

    def sumsq(self, cells):
        t = cells.long()
        tile = t > 0
        gr = torch.where(tile, (t - 1) // self.n, self.r)
        gc = torch.where(tile, (t - 1) % self.n, self.c)
        d = (gr - self.r).abs() + (gc - self.c).abs()
        return (d * d).sum(1).float()

    def estimate(self, cells, groups=None):
        """Network cost-to-go (ensemble-aggregated), without the blend term. groups (board id per position) sets the
        sets over which smean computes each member's std; None = all positions of this call form one set."""
        m, C = len(cells), self.chunk
        pad = (-m) % C
        if pad:  # fixed chunk shape -> MIOpen tunes once per board size
            cells = torch.cat([cells, self.goal[None].expand(pad, -1)])
        preds = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            for net in self.nets:
                out = [net(cells[i:i + C], self.n)[0].float() for i in range(0, len(cells), C)]
                preds.append(torch.cat(out)[:m])
        if len(preds) == 1:
            return preds[0]
        P = torch.stack(preds)
        if self.agg == "max":
            return P.max(0).values
        if self.agg == "ucb":
            return P.mean(0) + self.lam * P.std(0)
        if self.agg == "smean":
            # center each member per group, then scale by its std: a constant member contributes 0 instead of a huge
            # offset that would swamp the others in float32; neither step changes a member's order within a group
            mu, sd = self._group_stats(P, groups)
            Z = torch.where(sd > 1e-9, (P.double() - mu) / sd.clamp(min=1e-9), torch.zeros_like(mu))
            return Z.mean(0).float()
        return P.mean(0)

    @staticmethod
    def _group_stats(P, groups):
        """Mean and sample std of each member's predictions within each group, broadcast back to positions (members x
        m), float64. Two-pass (mean, then squared deviations); a group of one position gets std 0."""
        P = P.double()
        if groups is None:
            groups = torch.zeros(P.shape[1], dtype=torch.long, device=P.device)
        u, g = torch.unique(groups, return_inverse=True)
        G = len(u)
        cnt = torch.bincount(g, minlength=G).double()
        sums = torch.zeros(P.shape[0], G, dtype=P.dtype, device=P.device).index_add_(1, g, P)
        dev = P - (sums / cnt)[:, g]
        ss = torch.zeros_like(sums).index_add_(1, g, dev * dev)
        return (sums / cnt)[:, g], (ss / (cnt - 1).clamp(min=1)).sqrt()[:, g]

    def score_q(self, cells, z=None):
        """The single network's score of each position and its move head's four outputs (proxy "head"). z: the blank's
        cell of each position, if known; a network that takes it (model.QNet.takes_blank) then need not find it with
        .nonzero(), which made the CPU wait for the GPU once per chunk (item 40). The padding rows are goal boards,
        whose blank is the last cell."""
        m, C = len(cells), self.chunk
        pad = (-m) % C
        if pad:
            cells = torch.cat([cells, self.goal[None].expand(pad, -1)])
        if not getattr(self.net, "takes_blank", False):
            z = None
        if z is not None and pad:
            z = torch.cat([z.long(), torch.full((pad,), self.N - 1, dtype=torch.long, device=z.device)])
        ss, qs = [], []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            for i in range(0, len(cells), C):
                if z is None:
                    a, b = self.net.forward_q(cells[i:i + C], self.n)
                else:
                    a, b = self.net.forward_q(cells[i:i + C], self.n, z[i:i + C].long())
                ss.append(a.float()); qs.append(b.float())
        return torch.cat(ss)[:m], torch.cat(qs)[:m]

    def proxy_scores(self, cells):
        """proxy_net's value for each position."""
        m, C = len(cells), self.chunk
        pad = (-m) % C
        if pad:
            cells = torch.cat([cells, self.goal[None].expand(pad, -1)])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            out = [self.proxy_net(cells[i:i + C], self.n)[0].float() for i in range(0, len(cells), C)]
        return torch.cat(out)[:m]

    @staticmethod
    def _rank(key, hh, cb, B):
        """Rank of every position within its board by (key, hash): 0 = lowest key. The positions must come ordered by
        (board, hash), as solve_batch's dedup leaves them: two stable sorts (key, then board) then give
        (board, key, hash) without sorting the hashes again (item 40; hh is kept for the callers' signature)."""
        o1 = torch.argsort(key, stable=True)
        o = o1[torch.argsort(cb[o1], stable=True)]
        bs = cb[o]
        counts = torch.bincount(bs, minlength=B)
        rank = torch.empty_like(o)
        rank[o] = torch.arange(len(o), device=o.device) - (torch.cumsum(counts, 0) - counts)[bs]
        return rank, counts

    def score(self, cells, groups=None):
        if self.heuristic == "md2":
            return self.sumsq(cells)
        s = self.estimate(cells, groups)
        if self.blend:
            s = s + self.blend * self.sumsq(cells)
        return s

    def manhattan_t(self, cells):
        t = cells.long()
        tile = t > 0
        gr = torch.where(tile, (t - 1) // self.n, self.r)
        gc = torch.where(tile, (t - 1) % self.n, self.c)
        return torch.where(tile, (gr - self.r).abs() + (gc - self.c).abs(), torch.zeros_like(t)).sum(1).float()

    # ---------- endings table (backward BFS from solved) ----------
    def _build_endings(self, K):
        cells = self.goal[None].clone()
        z = torch.tensor([self.N - 1], device=self.dev)
        prev = torch.tensor([-1], device=self.dev)
        h = self.hash(cells)
        all_h, all_d = [h], [torch.zeros(1, dtype=torch.int16, device=self.dev)]
        seen = h.clone()
        for d in range(1, K + 1):
            ch, nz, z0, hh, par, mv = self.expand(cells, z, prev, h)
            hs, order = torch.sort(hh)
            keep = torch.ones_like(hs, dtype=torch.bool)
            keep[1:] = hs[1:] != hs[:-1]
            order = order[keep]
            hh = hh[order]
            new = ~torch.isin(hh, seen)
            order = order[new]
            cells, z, prev, h = ch[order], nz[order], z0[order], hh[new]
            all_h.append(h); all_d.append(torch.full((len(h),), d, dtype=torch.int16, device=self.dev))
            seen = torch.cat([seen, h])
        H, D = torch.cat(all_h), torch.cat(all_d)
        self.end_h, o = torch.sort(H)
        self.end_d = D[o]

    @staticmethod
    def _seen_before(b, h, recent, kmul):
        """True where the exact (board, hash) pair occurs in the recent layers. Candidates are found by a
        combined 64-bit key, then confirmed on both board id and hash, so a key collision between two
        different pairs can never suppress a state (at worst a rare revisit is not caught)."""
        if not recent:
            return torch.zeros_like(h, dtype=torch.bool)
        rb = torch.cat([x[0] for x in recent])
        rh = torch.cat([x[1] for x in recent])
        rk = rh + rb * kmul
        rk, o = torch.sort(rk)
        rb, rh = rb[o], rh[o]
        k = h + b * kmul
        i = torch.searchsorted(rk, k).clamp(max=len(rk) - 1)
        return (rk[i] == k) & (rb[i] == b) & (rh[i] == h)

    def lookup(self, h):
        """Distance-to-solved for hashes in the endings table, -1 if absent."""
        i = torch.searchsorted(self.end_h, h).clamp(max=len(self.end_h) - 1)
        hit = self.end_h[i] == h
        return torch.where(hit, self.end_d[i].long(), torch.full_like(h, -1))

    def finish(self, cells, z, h):
        """Walk down the endings table from one position; returns the move letters."""
        moves = ""
        cells, z, h = cells[None].clone(), z.view(1), h.view(1)
        prev = torch.tensor([-1], device=self.dev)
        d = int(self.lookup(h)[0])
        while d > 0:
            ch, nz, z0, hh, par, mv = self.expand(cells, z, prev, h)
            dd = self.lookup(hh)
            j = int(((dd == d - 1).nonzero(as_tuple=True)[0])[0])
            moves += LET[int(mv[j])]
            cells, z, prev, h, d = ch[j:j + 1], nz[j:j + 1], z0[j:j + 1], hh[j:j + 1], d - 1
        return moves

    # ---------- batched beam ----------
    def solve_batch(self, boards, W, caps, W2=None, switch=0.0):
        """boards: list of flat tile lists; caps: max layers per board. Returns a solution string per board,
        or None where no solution was found ("" is the valid solution of an already-solved board).
        Width schedule: with W2 set, a board's beam is W wide until layer round(switch * est) and W2 after it,
        where est is the network's estimate of the board's solution length (1.3 * MD for md2)."""
        dev, B = self.dev, len(boards)
        cells = torch.tensor(boards, dtype=self.dt, device=dev)
        z = (cells == 0).nonzero()[:, 1]
        prev = torch.full((B,), -1, dtype=torch.long, device=dev)
        h = self.hash(cells)
        bid = torch.arange(B, device=dev)
        kmul = torch.tensor(KMUL, dtype=torch.int64, device=dev)
        best_len = [1 << 30] * B
        best = [None] * B
        d0 = self.lookup(h).tolist()
        for b in range(B):
            if d0[b] >= 0:
                best_len[b], best[b] = d0[b], (0, None, None, cells[b].clone(), z[b].clone(), h[b].clone())
        caps_t = torch.tensor(caps, device=dev)
        if W2 is None or W2 == W:
            wb = torch.full((B,), W, dtype=torch.long, device=dev)
            sw = None
        else:
            if self.heuristic == "net" and self.agg == "smean":
                raise ValueError("a width schedule needs a length estimate; smean values have no scale")
            est = self.estimate(cells) if self.heuristic == "net" else 1.3 * self.manhattan_t(cells)
            sw = torch.round(switch * est).long()                # first layer that uses W2
            wb = torch.full((B,), W, dtype=torch.long, device=dev)
        layers = []          # per layer: (parent index into previous stored layer, move), on CPU
        self.cutoffs = []    # per layer (depth g+1): worst kept score per board, inf where the board kept none
        self.tops = []       # per layer (depth g+1): (board ids, cells) of each board's best record_top kept positions
        self.links = []      # per layer (keep_links): (parent index in the previous layer, child index in this layer)
                             # for every parent that generated a kept position, and the kept positions' board ids
        recent = [(bid, h)]  # (board ids, hashes) of the last seen_layers stored layers
        pre = float(self.prefilter or 0.0)
        use_px = pre > 0 or self.prefilter_check
        by_parent = use_px and self.proxy in ("parent", "head")   # the proxy starts from the parent's own score
        by_head = use_px and self.proxy == "head"
        if use_px:
            if 0 < pre < 1:
                raise ValueError("prefilter must be >= 1 (a multiple of the beam width)")
            if pre and self.prefilter_check:
                raise ValueError("prefilter_check measures the unfiltered beam: run it without prefilter")
            if self.heuristic != "net" or len(self.nets) != 1 or self.blend:
                raise ValueError("prefilter needs a single network scorer and blend 0")
            if self.keep_links:
                raise ValueError("prefilter cannot be combined with keep_links")
            if self.proxy not in ("parent", "net", "head") or (self.proxy == "net" and self.proxy_net is None):
                raise ValueError("proxy must be 'parent', 'head', or 'net' with proxy_net set")
            if by_head and not hasattr(self.net, "forward_q"):
                raise ValueError("proxy 'head' needs a network with a move head (model.QNet)")
        if by_parent:
            # scores of the stored layer's positions (and, for "head", their move heads' outputs)
            pv, qv = self.score_q(cells, z) if by_head else (self.score(cells, bid), None)
            self.n_scored += B
            # per-board running sums of (child score - parent score) by sign of dMD: n+, sum+, n-, sum-
            fit = torch.zeros(B, 4, dtype=torch.float64, device=dev)
            cscale = torch.ones(B, device=dev)
        tm = self.timer or (lambda name: None)
        g = 0
        while True:
            tm("loop")
            lim = torch.minimum(torch.tensor(best_len, device=dev) - 1, caps_t)
            act = g < lim                                # boards still searching at this depth
            idx = act[bid].nonzero(as_tuple=True)[0]     # states of active boards (indices into stored layer)
            if len(idx) == 0:
                break
            ch, nz, z0, hh, par, mv = self.expand(cells[idx], z[idx], prev[idx], h[idx])
            cb = bid[idx][par]
            tm("expand")
            if by_parent:
                # the moved tile now sits in the parent's blank cell z0; it came from nz
                t = ch[torch.arange(len(par), device=dev), z0].long()
                gr, gc = (t - 1) // self.n, (t - 1) % self.n
                dmd = ((gr - z0 // self.n).abs() + (gc - z0 % self.n).abs()
                       - (gr - nz // self.n).abs() - (gc - nz % self.n).abs())
                px = pv[idx[par]] + (dmd + qv[idx[par], mv] if by_head else cscale[cb] * dmd)
                tm("proxy")
            # dedup on the exact (board, hash) pair, grouped by board then hash; stable sorts keep the
            # first-generated duplicate, and nothing depends on a board's position in the batch
            o = torch.argsort(hh, stable=True)
            order = o[torch.argsort(cb[o], stable=True)]
            hb, bb = hh[order], cb[order]
            keep = torch.ones_like(hb, dtype=torch.bool)
            keep[1:] = (hb[1:] != hb[:-1]) | (bb[1:] != bb[:-1])
            if self.keep_links:  # every generated child (duplicates included): its group and its parent
                lk_grp = torch.cumsum(keep, 0) - 1
                lk_par = idx[par[order]]
            tm("dedup")
            ko = order[keep]
            if by_parent:  # one proxy per state: the lowest among the duplicates (one group per kept child)
                grp = torch.cumsum(keep, 0) - 1
                pmin = torch.full((len(ko),), float("inf"), dtype=px.dtype, device=dev)
                pmin.scatter_reduce_(0, grp, px[order], reduce="amin")
            order = ko
            tm("lowest proxy")
            # a move changes the colour of the blank's cell, so a child can only repeat a layer an even number of
            # moves back: every second stored layer, starting with its grandparents' (item 40; same result, half the keys)
            fresh = ~self._seen_before(cb[order], hh[order], recent[-2::-2], kmul)
            fi = fresh.nonzero(as_tuple=True)[0]   # one sync for order and pmin below (item 40)
            order = order[fi]
            tm("seen")
            if len(order) == 0:
                break
            ch, nz, z0, hh, par, mv, cb = ch[order], nz[order], z0[order], hh[order], par[order], mv[order], cb[order]
            if by_parent:
                px, dmd = pmin[fi], dmd[order]
            tm("reorder")
            dist = self.lookup(hh)
            hit = (dist >= 0).nonzero(as_tuple=True)[0]
            if len(hit):
                tot = (g + 1 + dist[hit]).tolist()
                hb = cb[hit].tolist()
                for j, (t, b) in enumerate(zip(tot, hb)):
                    if t < best_len[b]:
                        i = int(hit[j])
                        best_len[b] = t
                        best[b] = (g + 1, int(idx[par[i]]), int(mv[i]), ch[i].clone(), nz[i].clone(), hh[i].clone())
            tm("endings")
            if sw is not None:
                wb = torch.where(sw <= g, W2, W)
            if use_px and not by_parent:
                px = self.proxy_scores(ch)
                self.n_proxy += len(ch)
            if pre:  # only the best ceil(pre * W) children of each board by proxy go to the network
                rk, _ = self._rank(px, hh, cb, B)
                kp = (rk < torch.ceil(pre * wb.double()).long()[cb]).nonzero(as_tuple=True)[0]
                ch, nz, z0, hh, par, mv, cb, px = (x[kp] for x in (ch, nz, z0, hh, par, mv, cb, px))
                if by_parent:
                    dmd = dmd[kp]
                tm("prefilter")
            s, qs = self.score_q(ch, nz) if by_head else (self.score(ch, cb), None)
            self.n_scored += len(ch)
            tm("network")
            if by_parent and not by_head:
                diff = (s - pv[idx[par]]).double()
                for col, m in ((0, dmd > 0), (2, dmd < 0)):
                    fit[:, col].index_add_(0, cb[m], torch.ones(int(m.sum()), dtype=torch.float64, device=dev))
                    fit[:, col + 1].index_add_(0, cb[m], diff[m])
                both = (fit[:, 0] > 0) & (fit[:, 2] > 0)
                c = (fit[:, 1] / fit[:, 0].clamp(min=1) - fit[:, 3] / fit[:, 2].clamp(min=1)) / 2
                cscale = torch.where(both, c.clamp(min=0), torch.ones_like(c)).float()
            # best W per board: order by (board, score, hash) -- ties broken by the state's own hash, so a
            # board gets the same beam whatever else is in the batch; rank within board < W. The children are in
            # (board, hash) order since the dedup above, so two stable sorts (score, then board) do it.
            o1 = torch.argsort(s, stable=True)
            o = o1[torch.argsort(cb[o1], stable=True)]
            bs = cb[o]
            counts = torch.bincount(bs, minlength=B)
            starts = torch.cumsum(counts, 0) - counts
            rank = torch.arange(len(o), device=dev) - starts[bs]
            if sw is not None:
                wb = torch.where(sw <= g, W2, W)
            keep = rank < wb[bs]
            sel = o[keep]
            tm("select")
            if self.prefilter_check:  # of the kept positions (boards that dropped something), how many pass at each a
                rk, cnt = self._rank(px, hh, cb, B)
                kept = torch.zeros(len(hh), dtype=torch.bool, device=dev)
                kept[sel] = True
                kept &= (cnt > wb)[cb]
                for a in PF_ALPHAS:
                    st = self.pf_stats.setdefault(a, [0, 0])
                    st[0] += int((kept & (rk < torch.ceil(a * wb.double()).long()[cb])).sum())
                    st[1] += int(kept.sum())
            if by_parent:
                pv = s[sel]
                if by_head:
                    qv = qs[sel]
            if self.record_top:
                if (g + 1) % self.record_every == 0:
                    tk = keep & (rank < self.record_top)
                    self.tops.append((bs[tk].cpu(), ch[o[tk]].cpu()))
                else:
                    self.tops.append(None)   # depth not recorded (record_every)
            if self.record_cutoffs:
                cut = torch.full((B,), float("inf"), device=dev)
                cut.scatter_reduce_(0, bs[keep], s[o][keep].float(), reduce="amax", include_self=False)
                self.cutoffs.append(cut.cpu())
            pm = torch.stack([idx[par[sel]].to(torch.int32), mv[sel].to(torch.int32)]).cpu()   # one copy (item 40)
            layers.append((pm[0], pm[1].to(torch.int8)))
            if self.keep_links:
                # a kept position reached from several parents in this layer is one state: the dedup keeps one copy,
                # but every parent that generated it has it as a child (else a parent whose only good child was also
                # reached another way would look like a dead end)
                ridx = torch.where(fresh, torch.cumsum(fresh, 0) - 1, torch.full_like(lk_grp[:len(fresh)], -1))
                newi = torch.full((len(hh),), -1, dtype=torch.long, device=dev)
                newi[sel] = torch.arange(len(sel), device=dev)
                r = ridx[lk_grp]
                j = torch.where(r >= 0, newi[r.clamp(min=0)], torch.full_like(r, -1))
                okl = j >= 0
                self.links.append((lk_par[okl].to(torch.int32).cpu(), j[okl].to(torch.int32).cpu(),
                                   cb[sel].to(torch.int32).cpu()))
            cells, z, prev, h, bid = ch[sel], nz[sel], z0[sel], hh[sel], cb[sel]
            recent.append((bid, h))
            if len(recent) > self.seen_layers:
                recent.pop(0)
            g += 1
            tm("store")
        sols = []
        for b in range(B):
            if best[b] is None:
                sols.append(None)
                continue
            depth, p, m, bc, bz, bh = best[b]
            tail = self.finish(bc, bz, bh)
            if depth == 0:
                sols.append(tail)
                continue
            prefix = [LET[m]]
            i = p
            for L in range(depth - 2, -1, -1):  # parent p lives in the layer stored after depth-1 expansions
                pp, mm = layers[L]
                prefix.append(LET[int(mm[i])])
                i = int(pp[i])
            sols.append("".join(reversed(prefix)) + tail)
        return sols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("boards")
    ap.add_argument("out")
    ap.add_argument("--model", default=None, help="checkpoint, or comma-separated checkpoints for an ensemble; "
                                                   "dca:FORKDIR uses DeepCubeA's net from a local fork (4x4-7x7), dca:FILE.pt a released state dict; "
                                                   "lookD:SPEC scores each position by the best of SPEC's scores D moves ahead")
    ap.add_argument("--views", type=int, default=1, choices=[1, 2],
                    help="2 = score each position as the mean over it and its transpose (same distance by symmetry)")
    ap.add_argument("--agg", default="mean", choices=["mean", "max", "ucb", "smean"],
                    help="ensemble aggregation: mean, max (pessimistic), ucb (mean + lam * std), smean (scale-free mean, "
                         "for ordering-only nets; use with --blend 0)")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--heuristic", default="net", choices=["net", "md2"])
    ap.add_argument("--W", type=int, default=1000)
    ap.add_argument("--W2", type=int, default=None, help="width after the switch point (default: W throughout)")
    ap.add_argument("--switch", type=float, default=0.4,
                    help="switch to W2 at this fraction of the network's estimated solution length")
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--batch", default="auto", help="boards per GPU pass (auto: keep ~300k network positions per layer)")
    ap.add_argument("--amp", action="store_true", help="fp16 convolutions (sums stay fp32)")
    ap.add_argument("--blend", type=float, default=0.0, help="weight of sum of squared tile distances added to the score")
    ap.add_argument("--cap-mult", type=float, default=3.0)
    ap.add_argument("--cap-add", type=int, default=50)
    ap.add_argument("--retry", type=int, default=4, help="re-solve unsolved boards at W*retry (0 = off)")
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--tuned", action="store_true",
                    help="let MIOpen time its kernels once per shape (its default mode, own database in train/data/"
                         "miopen_tuned) instead of FAST; read before torch is imported, see the top of this file")
    ap.add_argument("--prefilter", type=float, default=0.0,
                    help="a >= 1: the network scores only each board's best ceil(a * W) children by a cheap proxy "
                         "(see --proxy), instead of all ~2.7 * W; 0 = off")
    ap.add_argument("--proxy-model", default=None,
                    help="prefilter proxy: this (cheaper) network's score of every child. Without it the proxy is the "
                         "parent's score + fitted c * the move's change in Manhattan distance (no network call)")
    ap.add_argument("--proxy", default="parent", choices=["parent", "head"],
                    help="prefilter proxy when no --proxy-model is given. head: the model's own move head (a model.QNet): "
                         "the parent's score + the move's change in Manhattan distance + the head's output for the move")
    ap.add_argument("--prefilter-check", action="store_true",
                    help="score every child as usual and report how many of each layer's kept positions the prefilter "
                         "would have passed at a = 1, 1.25, 1.5, 2")
    ap.add_argument("--warmup", action="store_true",
                    help="before the timed batches, solve the first board once at width min(W, 200) and discard it, so "
                         "the one-off loading of GPU kernels (about 7 s on the RX 9070 XT, item 40) is not in any "
                         "board's seconds; the solutions are unchanged")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int, default=1 << 30)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    n, boards = read_boards_txt(args.boards)
    net = None
    if args.heuristic == "net":
        if not args.model:
            sys.exit("--model is required for --heuristic net")
        net = []
        for m in args.model.split(","):
            look = re.match(r"look(\d+):(.*)$", m)
            if look:  # lookahead scorer around a checkpoint (or dca: spec)
                inner = look.group(2)
                if inner.startswith("dca:"):
                    from xsearch import load_dca_net
                    base = load_dca_net(inner[4:], n, dev)
                else:
                    base = load_model(inner, dev)
                net.append(LookNet(base, int(look.group(1))).eval())
            elif m.startswith("dca:"):  # DeepCubeA's network from a local fork checkout (see xsearch.py)
                from xsearch import load_dca_net
                net.append(load_dca_net(m[4:], n, dev))
            else:
                net.append(load_model(m, dev))
    if args.views == 2 and net:
        net = [SymNet(m).eval() for m in net]
    t0 = time.time()
    S = Searcher(n, dev, net, args.heuristic, args.K, amp=args.amp, blend=args.blend, chunk=args.chunk,
                 agg=args.agg, lam=args.lam)
    S.prefilter, S.prefilter_check, S.proxy = args.prefilter, args.prefilter_check, args.proxy
    if args.proxy_model:
        S.proxy, S.proxy_net = "net", load_model(args.proxy_model, dev)
    sched = f", W2={args.W2} after {args.switch:g} of est. length" if args.W2 else ""
    if args.prefilter or args.prefilter_check:
        sched += (f", prefilter {args.prefilter:g} x W by proxy '{S.proxy}'" if args.prefilter
                  else f", prefilter check (proxy '{S.proxy}')")
    ens = f", ensemble of {len(S.nets)} ({args.agg}{f' lam={args.lam:g}' if args.agg == 'ucb' else ''})" if len(S.nets) > 1 else ""
    if TUNED:
        sched += f", MIOpen tuned (chunk {args.chunk})"
    print(f"{n}x{n} on {dev}{' (amp)' if S.amp else ''}{sched}{ens}: endings table {len(S.end_h):,} positions within {args.K} moves ({time.time() - t0:.1f}s)")
    ids = list(range(args.first, min(len(boards), args.first + args.count)))
    blist = {i: boards[i].tolist() for i in ids}
    mds = {i: manhattan(blist[i], n) for i in ids}
    sol, secs, tries = {}, {}, {}

    def run(id_list, W, W2):
        # auto: about 300k network positions per layer: every child (~3 per kept position), or the prefilter's share
        per = args.prefilter if args.prefilter >= 1 and not args.proxy_model else 3
        bsz = max(1, int(300000 // (per * max(W, W2 or 0)))) if args.batch == "auto" else int(args.batch)
        for s in range(0, len(id_list), bsz):
            chunk = id_list[s:s + bsz]
            t = time.time()
            caps = [int(args.cap_mult * mds[i] + args.cap_add) for i in chunk]
            out = S.solve_batch([blist[i] for i in chunk], W, caps, W2=W2, switch=args.switch)
            dt = (time.time() - t) / len(chunk)
            for i, x in zip(chunk, out):
                secs[i] = secs.get(i, 0.0) + dt
                tries[i] = tries.get(i, 0) + 1
                if x is not None:
                    sol[i] = x
            print(f"  boards {chunk[0]}..{chunk[-1]} at W={W}{f'->{W2}' if W2 else ''}: {sum(1 for i in chunk if i in sol)}/{len(chunk)} solved, "
                  f"{dt:.2f} s/board", flush=True)

    if args.warmup and ids:
        i0 = ids[0]
        tw = time.time()
        S.solve_batch([blist[i0]], min(args.W, 200), [int(args.cap_mult * mds[i0] + args.cap_add)])
        S.n_scored, S.n_proxy, S.pf_stats = 0, 0, {}
        print(f"  warm-up (board {i0} at W={min(args.W, 200)}, not timed, discarded): {time.time() - tw:.1f}s", flush=True)
    run(ids, args.W, args.W2)
    left = [i for i in ids if i not in sol]
    if left and args.retry:
        print(f"retrying {len(left)} unsolved boards at W={args.W * args.retry}")
        run(left, args.W * args.retry, max(args.W2, args.W * args.retry) if args.W2 else None)

    rows, bad = [], 0
    for i in ids:
        x = sol.get(i)
        ok = x is not None and replay(blist[i], n, x)
        bad += x is not None and not ok
        rows.append([i, len(x or ""), mds[i], "", f"{secs[i]:.3f}", int(ok), x or ""])
        if x is not None and not ok:
            print(f"#{i} INVALID SOLUTION (bug)")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
        w.writerows(rows)
    good = [r for r in rows if r[5]]
    total = time.time() - t0
    if S.n_scored:
        print(f"network scored {S.n_scored / max(1, len(rows)):,.0f} positions per board"
              + (f", proxy network {S.n_proxy / max(1, len(rows)):,.0f}" if S.n_proxy else ""))
    if S.pf_stats:
        print("prefilter check, share of each layer's kept positions that the proxy ranks within a x W: "
              + ", ".join(f"a={a:g}: {100 * p / max(1, k):.2f}%" for a, (p, k) in sorted(S.pf_stats.items())))
    msg = f"solved {len(good)}/{len(rows)}"
    if good:
        msg += (f", mean moves {sum(r[1] for r in good) / len(good):.2f}, moves/MD "
                f"{sum(r[1] for r in good) / max(1, sum(r[2] for r in good)):.4f}")
    print(msg + f", wall {total:.1f}s ({total / max(1, len(rows)):.2f} s/board), retried {sum(1 for i in ids if tries[i] > 1)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
