"""Beam search on the GPU, guided by the excess-field network (or a simple built-in score for testing).

Everything per layer is batched tensor work: expand all beam states, update hashes incrementally, drop
duplicates (within the layer and against recent layers), score children with the network, keep the best
W. A backward BFS "endings" table (all positions within K moves of solved) lets a search finish early;
a hit is completed by walking down the table. Every returned solution is replayed before it is written.

Usage:
  python train/beam_gpu.py <boards.txt> <out.csv> --model train/models/v0b.pt [--W 1000] [--K 12]
         [--first 0] [--count N] [--heuristic net|md2]
Output CSV columns match beam_baseline (id,moves,md,md_lc,seconds,valid,solution), so summarize.py /
polish / gen_data path can consume it. md_lc is left blank here.
"""
import argparse
import csv
import os
import sys
import time

# Every layer has a different batch size; MIOpen's default (ROCm) searches kernels per new shape, 4-11 s each.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import read_boards_txt  # noqa: E402
from model import load as load_model  # noqa: E402

# tile-move letter -> blank displacement (row, col); same convention as core.hpp
LET = "UDLR"
DR = [1, -1, 0, 0]
DC = [0, 0, 1, -1]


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


class Searcher:
    def __init__(self, n, device, net=None, heuristic="net", K=12, seed=12345, seen_layers=32):
        self.n, self.N, self.dev = n, n * n, device
        self.net, self.heuristic, self.seen_layers = net, heuristic, seen_layers
        g = torch.Generator().manual_seed(seed + n)
        self.Z = torch.randint(-2**62, 2**62, (self.N, self.N), generator=g, dtype=torch.int64).to(device)
        idx = torch.arange(self.N, device=device)
        self.r, self.c = idx // n, idx % n
        goal = torch.tensor(list(range(1, self.N)) + [0], dtype=torch.uint8, device=device)
        self.goal = goal
        self._build_endings(K)

    # ---------- basics ----------
    def hash(self, cells):
        return self.Z[torch.arange(self.N, device=self.dev), cells.long()].sum(1)

    def expand(self, cells, z, prev, h):
        """All legal children except undoing the previous move. Returns child tensors and (parent, move)."""
        B, n = cells.shape[0], self.n
        zr, zc = z // n, z % n
        par, mv, nz = [], [], []
        for k in range(4):
            rr, cc = zr + DR[k], zc + DC[k]
            to = rr * n + cc
            ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n) & (to != prev)
            i = ok.nonzero(as_tuple=True)[0]
            par.append(i); mv.append(torch.full_like(i, k)); nz.append(to[i])
        par, mv, nz = torch.cat(par), torch.cat(mv), torch.cat(nz)
        ch = cells[par].clone()
        z0 = z[par]
        rows = torch.arange(len(par), device=self.dev)
        t = ch[rows, nz].long()
        ch[rows, z0] = t.to(ch.dtype)
        ch[rows, nz] = 0
        hh = h[par] + self.Z[z0, t] - self.Z[nz, t] + self.Z[nz, 0] - self.Z[z0, 0]
        return ch, nz, z0, hh, par, mv

    def score(self, cells):
        if self.heuristic == "md2":  # sum of squared tile distances: cheap stand-in for testing
            t = cells.long()
            tile = t > 0
            gr = torch.where(tile, (t - 1) // self.n, self.r)
            gc = torch.where(tile, (t - 1) % self.n, self.c)
            d = (gr - self.r).abs() + (gc - self.c).abs()
            return (d * d).sum(1).float()
        out = []
        with torch.no_grad():
            for i in range(0, len(cells), 32768):
                out.append(self.net(cells[i:i + 32768], self.n)[0].float())
        return torch.cat(out)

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

    # ---------- beam ----------
    def solve(self, board, W):
        dev = self.dev
        cells = torch.tensor(board, dtype=torch.uint8, device=dev)[None]
        z = (cells[0] == 0).nonzero()[0]
        prev = torch.tensor([-1], device=dev)
        h = self.hash(cells)
        layers = []  # (parent idx, move) per layer, on CPU
        recent = [h]
        best_len, best = 1 << 30, None
        d0 = int(self.lookup(h)[0])
        if d0 >= 0:
            best_len, best = d0, (0, None, None, cells[0], z[0], h[0])
        g = 0
        while g + 1 < best_len and g < 50 * self.N:
            ch, nz, z0, hh, par, mv = self.expand(cells, z, prev, h)
            # dedup within the layer (keep first of each hash) and against recent layers
            hs, order = torch.sort(hh, stable=True)
            keep = torch.ones_like(hs, dtype=torch.bool)
            keep[1:] = hs[1:] != hs[:-1]
            order = order[keep]
            order = order[~torch.isin(hh[order], torch.cat(recent))]
            if len(order) == 0:
                break
            ch, nz, z0, hh, par, mv = ch[order], nz[order], z0[order], hh[order], par[order], mv[order]
            dist = self.lookup(hh)
            hit = (dist >= 0).nonzero(as_tuple=True)[0]
            if len(hit):
                tot = g + 1 + dist[hit]
                j = int(torch.argmin(tot))
                if int(tot[j]) < best_len:
                    i = int(hit[j])
                    best_len = int(tot[j])
                    best = (g + 1, int(par[i]), int(mv[i]), ch[i].clone(), nz[i].clone(), hh[i].clone())
            s = self.score(ch)
            if len(s) > W:
                sel = torch.topk(s, W, largest=False, sorted=True).indices
            else:
                sel = torch.argsort(s, stable=True)
            layers.append((par[sel].cpu(), mv[sel].cpu()))
            # remap best hit's parent index into the kept set is not needed: best stores its own parent (in previous layer)
            cells, z, prev, h = ch[sel], nz[sel], z0[sel], hh[sel]
            recent.append(h)
            if len(recent) > self.seen_layers:
                recent.pop(0)
            g += 1
        if best is None:
            return ""
        depth, p, m, bc, bz, bh = best
        tail = self.finish(bc, bz, bh)
        if depth == 0:
            return tail
        prefix = [LET[m]]
        idx = p
        for L in range(depth - 2, -1, -1):  # parent p lives in the beam kept after layer depth-2
            pp, mm = layers[L]
            prefix.append(LET[int(mm[idx])])
            idx = int(pp[idx])
        return "".join(reversed(prefix)) + tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("boards")
    ap.add_argument("out")
    ap.add_argument("--model", default=None)
    ap.add_argument("--heuristic", default="net", choices=["net", "md2"])
    ap.add_argument("--W", type=int, default=1000)
    ap.add_argument("--K", type=int, default=12)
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
        net = load_model(args.model, dev)
    t0 = time.time()
    S = Searcher(n, dev, net, args.heuristic, args.K)
    print(f"{n}x{n} on {dev}: endings table {len(S.end_h):,} positions within {args.K} moves ({time.time() - t0:.1f}s)")
    ids = list(range(args.first, min(len(boards), args.first + args.count)))
    rows, bad = [], 0
    for i in ids:
        b = boards[i].tolist()
        t = time.time()
        sol = S.solve(b, args.W)
        sec = time.time() - t
        ok = bool(sol) and replay(b, n, sol)
        bad += not ok
        md = sum(abs((v - 1) // n - c // n) + abs((v - 1) % n - c % n) for c, v in enumerate(b) if v)
        rows.append([i, len(sol), md, "", f"{sec:.3f}", int(ok), sol])
        print(f"#{i} {len(sol)} moves (MD {md}, {len(sol) / md:.3f}x) {sec:.1f}s {'ok' if ok else 'INVALID'}", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
        w.writerows(rows)
    good = [r for r in rows if r[5]]
    if good:
        print(f"solved {len(good)}/{len(rows)}, mean moves {sum(r[1] for r in good) / len(good):.2f}, "
              f"moves/MD {sum(r[1] for r in good) / sum(r[2] for r in good):.4f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
