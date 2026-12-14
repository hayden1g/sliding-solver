"""Train the excess-field network.

Example (full run on the GPU machine):
    python train/train.py --exact train/data/exact4.bin \
        --upper train/data/path_6x6.bin train/data/path_8x8.bin \
        --steps 60000 --out train/models/v0.pt

Labels:
  * exact (from gen_data exact4): Huber loss on (pred - true distance).
  * upper bound (from gen_data path): the true distance is <= label, so overshooting is penalised fully
    and undershooting only lightly (--under-weight, or per file with path@w: near-optimal labels such as
    DeepCubeA's deserve a higher weight than our beam's).
Consistency (--cons-weight > 0, after --cons-start steps): the true distance satisfies
    h(s) = 1 + min over neighbours s' of h(s')   (h(goal) = 0),
so positions on upper-bound paths, and with probability --cons-offpath one of their neighbours instead (the
siblings a beam actually compares), get the target 1 + min_child h_ema(child), clipped to the position's upper
bound (label, or label + 1 for a neighbour) and to at least its Manhattan distance. h_ema is an exponential moving
average of the network (--ema decay), so targets move slowly. This gives every visited position a value tied
to its neighbours, rather than only loose path labels.
Ranking (--rank FILE.npz@w, from rank_pairs.py): at a depth t of a DeepCubeA solution, DeepCubeA's position
should get a better beam score than the positions our beam liked best at that depth. With
score = h + blend * (sum of squared tile distances) as in beam_gpu, the loss is
    w * mean over valid negatives of softplus(score(pos) - score(neg) + margin)
(--rank-margin, --rank-blend). With probability --rank-share a step adds one ranking batch of --bs // 4 records.
Records of boards with id % 10 == 1 are held out for validation (rank accuracy). Caveat: those boards' DeepCubeA paths
are in the label-training split of path_dca_* (which holds out id % 20 == 0, the rank_check boards that rank_pairs.py
skips), so rank accuracy measures new comparisons on positions the label loss has seen.
Teacher (--teacher dca:FORKDIR, sizes --teacher-sizes): distillation from DeepCubeA's network (dph's fork; 4x4-7x7).
On every batch of a teacher size, the positions -- each swapped for a random legal neighbour with probability
--teacher-offpath, the siblings a beam compares -- get the teacher's cost-to-go as a target (Huber, weight
--teacher-weight). With --teacher-mode order the teacher's values are not copied, only its ordering: for each of
--teacher-frac of a batch's positions, all distinct positions two moves away (the kind of same-depth set a beam layer
compares) are scored by both nets, and every pair the teacher orders by more than 0.5 gets the pairwise logistic loss
softplus((h_better - h_worse) / --teacher-tau). That is scale-free, so it cannot conflict with the upper-bound labels
(DeepCubeA's net overestimates uniformly random boards, by ~50 moves at 7x7 starts). Evals then report, for those
sizes, MAE vs the teacher and how often net and teacher agree on the order of a position's children (top1: same best
child; pairs: same order of each pair of children) and of its two-move neighbourhood (grand_pairs).
Ensemble teacher (--teacher-ens a.pt,b.pt,... for --teacher-ens-sizes): our own nets as the teacher where DeepCubeA has
no model (8x8 and up). Order mode only: within each scoring call every member is centered and divided by its std, then
averaged (the same scale-free mean as beam_gpu --agg smean), so ordering-only and labelled nets can be mixed; the
mean is then multiplied by the std of Manhattan distance over the call, so the order loss's 0.5 gap and tau stay
roughly in moves (in z-units no two-move pair at 8x8/10x10 clears the gap).
Released checkpoints as teachers (--teacher-file SIZE=PATH/model_state_dict.pt ...): a DeepCubeA-style net of any size
built from its state dict (xsearch.SDResnet), e.g. Daanbe's 8x8; used exactly like --teacher for that size.
Layer sets (--layers FILE.npz@w, from layers.py): records of M positions from ONE beam layer of one board, with a
teacher's value for each. The two-move order loss only ever compares positions up to four moves apart, but a beam
ranks a whole layer, whose positions come from different subtrees; nothing in that loss ties far-apart positions
together. With probability --layers-share a step adds a batch of --bs // M records and the same pairwise logistic
loss over every pair of a record that the teacher orders by more than --layers-gap moves (weight w). Only for a
teacher whose values are coherent across a layer (Daanbe's 8x8 net: correlation 0.9992 with remaining moves along
solutions; the released 7x7 net: 0.94, which is why copying its values hurt). Records of boards with id % 10 == 1 are
held out; evals report layer_pairs (pairs ordered as the teacher), layer_top (overlap of the best quarter) and
train_layer_pairs (layer_pairs on training records). --layers-sub K trains on a fresh random K of each drawn record's
M positions (large records, less to memorize); --layers-each draws every file independently. FILE.npz@w@gap gives
one file its own gap (in its teacher's units), e.g. a coarser one for a file whose positions are close together.
Validation (every --eval-every steps, and at the end):
  * held-out exact boards (split by board id): MAE of the net vs MAE of MD+LC,
  * held-out upper-bound boards: how often the net predicts above a known solution length (provably wrong),
  * Korf-Felner 50 5x5 starts (never trained on): mean prediction and MAE vs the true optimal lengths.
    Korf-50 is the TEST set: report it, never pick checkpoints or settings with it. Pick with --keep-all
    checkpoints evaluated on dev boards (training seeds), e.g. by beam solution length.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import read_spd1, read_boards_txt, split_by_board, manhattan_np, linear_conflict_np  # noqa: E402
from model import ExcessNet  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pick_device(name):
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


class Source:
    def __init__(self, path, kind, device, val_cap=20000, under=None):
        self.under = under
        d = read_spd1(path)
        tr, va = split_by_board(d)
        self.path, self.kind, self.n = path, kind, d["n"]
        self.cells = torch.from_numpy(tr["cells"]).to(device)
        self.label = torch.from_numpy(tr["label"]).float().to(device)
        # starts of validation solutions (label = full solution length), found BEFORE any subsampling so a
        # subsample can never mistake an interior or solved position for a start
        first = np.r_[True, va["board"][1:] != va["board"][:-1]] if len(va["board"]) else np.zeros(0, bool)
        self.val_start_cells, self.val_start_label = va["cells"][first], va["label"][first]
        if len(va["label"]) > val_cap:  # deterministic subsample of validation positions
            sel = np.linspace(0, len(va["label"]) - 1, val_cap).astype(np.int64)
            va = {k: (v[sel] if isinstance(v, np.ndarray) else v) for k, v in va.items()}
        self.val = va
        self.val_mdlc = None
        uw = "" if under is None else f", under-weight {under}"
        print(f"{kind:5s} {os.path.basename(path)}: {self.n}x{self.n}, train {len(self.label):,}, val {len(va['label']):,}{uw}")

    def batch(self, bs, gen):
        i = torch.randint(0, len(self.label), (bs,), device=self.cells.device, generator=gen)
        return self.cells[i], self.label[i]


DR = (1, -1, 0, 0)  # blank displacement per move (any fixed order; all four are tried)
DC = (0, 0, 1, -1)


def children(cells, n):
    """All four blank moves of each position. Returns (B, 4, N) uint8 children and a (B, 4) validity mask."""
    B, N = cells.shape
    z = (cells == 0).int().argmax(1)
    zr, zc = z // n, z % n
    ch = cells.unsqueeze(1).repeat(1, 4, 1)
    ok = torch.zeros(B, 4, dtype=torch.bool, device=cells.device)
    rows = torch.arange(B, device=cells.device)
    for k in range(4):
        rr, cc = zr + DR[k], zc + DC[k]
        v = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
        to = (rr.clamp(0, n - 1) * n + cc.clamp(0, n - 1)).long()
        t = cells[rows, to]
        c = ch[:, k]
        c[rows[v], z[v].long()] = t[v]
        c[rows[v], to[v]] = 0
        ok[:, k] = v
    return ch, ok


def manhattan_t(cells, n):
    t = cells.long()
    tile = t > 0
    idx = torch.arange(n * n, device=cells.device)
    r, c = idx // n, idx % n
    gr, gc = (t - 1) // n, (t - 1) % n
    return torch.where(tile, (gr - r).abs() + (gc - c).abs(), torch.zeros_like(t)).sum(1).float()


def sumsq_t(cells, n):
    t = cells.long()
    tile = t > 0
    idx = torch.arange(n * n, device=cells.device)
    r, c = idx // n, idx % n
    gr = torch.where(tile, (t - 1) // n, r)
    gc = torch.where(tile, (t - 1) % n, c)
    d = (gr - r).abs() + (gc - c).abs()
    return (d * d).sum(1).float()


class RankSource:
    def __init__(self, path, device, w):
        z = np.load(path)
        self.path, self.n, self.w = path, int(z["n"]), w
        board = z["board"]
        va = board % 10 == 1
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        self.pos, self.neg, self.valid = to(z["pos"][~va]), to(z["neg"][~va]), to(z["valid"][~va])
        k = np.nonzero(va)[0][:20000]
        self.vpos, self.vneg, self.vvalid = to(z["pos"][k]), to(z["neg"][k]), to(z["valid"][k])
        if z["neg"].ndim != 3 or len(self.pos) == 0:
            sys.exit(f"rank file {path}: no training records (empty file, or every record is a validation board)")
        print(f"rank  {os.path.basename(path)}: {self.n}x{self.n}, train {len(self.pos):,} records x top {self.neg.shape[1]}, "
              f"val {len(k):,}, weight {w}")

    def batch(self, bs, gen):
        i = torch.randint(0, len(self.pos), (bs,), device=self.pos.device, generator=gen)
        return self.pos[i], self.neg[i], self.valid[i]


class LayerSource:
    """Same-layer records from layers.py: cells (R, M, N), teacher values t (R, M), board (R,)."""

    def __init__(self, path, device, w, val_cap=2000, gap=None):
        z = np.load(path)
        self.path, self.n, self.w, self.gap = path, int(z["n"]), w, gap  # gap None: --layers-gap
        va = z["board"] % 10 == 1
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        self.cells, self.t = to(z["cells"][~va]), to(z["t"][~va]).float()
        k = np.nonzero(va)[0]
        if len(k) > val_cap:
            k = k[np.linspace(0, len(k) - 1, val_cap).astype(np.int64)]
        self.vcells, self.vt = to(z["cells"][k]), to(z["t"][k]).float()
        if z["cells"].ndim != 3 or len(self.cells) == 0:
            sys.exit(f"layer file {path}: no training records (empty file, or every record is a validation board)")
        self.m = self.cells.shape[1]
        print(f"layer {os.path.basename(path)}: {self.n}x{self.n}, train {len(self.cells):,} records x {self.m}, "
              f"val {len(k):,}, weight {w}" + (f", gap {gap:g}" if gap is not None else ""))

    def batch(self, recs, gen, sub=0):
        """recs random training records; with 0 < sub < M, a fresh random sub of each record's M positions."""
        dev = self.cells.device
        i = torch.randint(0, len(self.cells), (recs,), device=dev, generator=gen)
        if not sub or sub >= self.m:
            return self.cells[i], self.t[i]
        j = torch.rand(recs, self.m, device=dev, generator=gen).argsort(1)[:, :sub]
        return self.cells[i[:, None], j], self.t[i[:, None], j]

    def train_sample(self, cap=1000):
        k = torch.linspace(0, len(self.cells) - 1, min(cap, len(self.cells)), device=self.cells.device).long()
        return self.cells[k], self.t[k]


def layer_scores(net, cells, n, bs=256):
    """net's value for every position of (R, M, N) records -> (R, M)."""
    R, M, N = cells.shape
    out = [net(cells[i:i + bs].reshape(-1, N), n)[0].float().view(-1, M) for i in range(0, R, bs)]
    return torch.cat(out) if out else torch.zeros(0, M, device=cells.device)


def layer_agreement(h, t, gap):
    """h, t: (R, M) scores of a net and the teacher on same-layer records. layer_pairs: share of the pairs the teacher
    orders by more than gap that the net orders the same way; layer_top: mean overlap of the net's best M // 4 of a
    record with the teacher's best M // 4 (both NaN when there is nothing to compare)."""
    if h.numel() == 0:
        return {"layer_pairs": float("nan"), "layer_top": float("nan")}
    dt = t[:, :, None] - t[:, None, :]
    dh = h[:, :, None] - h[:, None, :]
    v = dt < -gap
    k = max(1, h.shape[1] // 4)
    a = torch.zeros_like(h, dtype=torch.bool).scatter_(1, h.topk(k, dim=1, largest=False).indices, True)
    b = torch.zeros_like(t, dtype=torch.bool).scatter_(1, t.topk(k, dim=1, largest=False).indices, True)
    return {"layer_pairs": float((dh[v] < 0).float().mean()) if v.any() else float("nan"),
            "layer_top": float((a & b).sum(1).float().mean() / k)}


def rank_margins(net, pos, neg, valid, n, blend):
    """score(pos) - score(neg) for every (record, negative); NaN where the negative is invalid."""
    R, T, N = neg.shape
    hp = net(pos, n)[0].float() + blend * sumsq_t(pos, n)
    hn = net(neg.reshape(R * T, N), n)[0].float().view(R, T) + blend * sumsq_t(neg.reshape(R * T, N), n).view(R, T)
    d = hp[:, None] - hn
    return torch.where(valid, d, torch.full_like(d, float("nan")))


@torch.no_grad()
def bellman_target(target_net, cells, n):
    """1 + min over legal neighbours of target_net (0 for the solved position)."""
    ch, ok = children(cells, n)
    B = len(cells)
    h = target_net(ch.view(B * 4, -1), n)[0].float().view(B, 4)
    goal = manhattan_t(ch.view(B * 4, -1), n).view(B, 4) == 0
    h = torch.where(goal, torch.zeros_like(h), h)
    h = torch.where(ok, h, torch.full_like(h, float("inf")))
    t = 1 + h.min(1).values
    return torch.where(manhattan_t(cells, n) == 0, torch.zeros_like(t), t)  # the solved position itself is 0


@torch.no_grad()
def predict(net, cells_np, n, device, bs=8192):
    out = []
    for i in range(0, len(cells_np), bs):
        c = torch.from_numpy(cells_np[i:i + bs]).to(device)
        out.append(net(c, n)[0].float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


class EnsTeacher(torch.nn.Module):
    """Scale-free mean of several of our nets (per call: center and scale each member, then average)."""

    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    @torch.no_grad()
    def forward(self, cells, n):
        P = torch.stack([m(cells, n)[0].float() for m in self.nets]).double()
        mu, sd = P.mean(1, keepdim=True), P.std(1, keepdim=True)
        Z = torch.where(sd > 1e-9, (P - mu) / sd.clamp(min=1e-9), torch.zeros_like(P))
        # back to a move-like scale: z-units would put every two-move pair under the order loss's 0.5 gap (and make
        # tau meaningless), so multiply by the std of Manhattan distance over the same call (member-independent)
        md_sd = manhattan_t(cells, n).double().std() if len(cells) > 1 else torch.ones((), dtype=torch.float64,
                                                                                          device=cells.device)
        return ((Z.mean(0) * md_sd).float(),)


@torch.no_grad()
def teacher_agreement(net, teacher, cells, n):
    """MAE vs teacher, and agreement on the order of each position's children (top-1 and pairwise)."""
    p = net(cells, n)[0].float()
    t = teacher(cells, n)[0].float()
    ch, ok = children(cells, n)
    B = len(cells)
    hn = net(ch.view(B * 4, -1), n)[0].float().view(B, 4)
    ht = teacher(ch.view(B * 4, -1), n)[0].float().view(B, 4)
    inf = torch.full_like(hn, float("inf"))
    hn, ht = torch.where(ok, hn, inf), torch.where(ok, ht, inf)
    top1 = (hn.argmin(1) == ht.argmin(1)).float().mean()
    agree = tot = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            v = ok[:, i] & ok[:, j] & ((ht[:, i] - ht[:, j]).abs() > 0.5)  # pairs the teacher clearly orders
            agree += float((((hn[:, i] - hn[:, j]) * (ht[:, i] - ht[:, j])) > 0)[v].sum())
            tot += float(v.sum())
    return {"teacher_mae": float((p - t).abs().mean()), "teacher_bias": float((p - t).mean()),
            "child_top1": float(top1), "child_pairs": agree / tot if tot else float("nan")}


def two_step(cells, n):
    """Positions two moves away: (B, 16, N) cells and a (B, 16) mask of valid ones that differ from the start."""
    B, N = cells.shape
    ch, ok = children(cells, n)
    gc, gok = children(ch.view(B * 4, N), n)
    gc = gc.view(B, 16, N)
    gok = (gok.view(B, 4, 4) & ok[:, :, None]).view(B, 16)
    gok &= (gc != cells[:, None, :]).any(2)
    return gc, gok


def order_pairs_loss(h, t, ok, tau=1.0, gap=0.5):
    """Mean softplus((h_i - h_j) / tau) over valid pairs with t_i < t_j - gap; also the share already ordered right."""
    dt = t[:, :, None] - t[:, None, :]
    dh = h[:, :, None] - h[:, None, :]
    v = (dt < -gap) & ok[:, :, None] & ok[:, None, :]
    if not v.any():
        return h.sum() * 0, float("nan")  # nothing to compare: no loss, and no agreement to report
    return F.softplus(dh[v] / tau).mean(), float((dh[v] < 0).float().mean())


@torch.no_grad()
def grand_agreement(net, teacher, cells, n):
    gc, gok = two_step(cells, n)
    B = len(cells)
    hn = net(gc.view(B * 16, -1), n)[0].float().view(B, 16)
    ht = teacher(gc.view(B * 16, -1), n)[0].float().view(B, 16)
    return order_pairs_loss(hn, ht, gok)[1]


def evaluate(net, sources, korf, device, rank=None, rank_blend=0.05, teachers=None, layers=None, layers_gap=2.0):
    net.eval()
    m = {}
    for s in sources:
        tag = f"{s.kind}_{s.n}x{s.n}_{os.path.splitext(os.path.basename(s.path))[0]}"
        v = s.val
        if len(v["label"]) == 0:
            continue
        p = predict(net, v["cells"], s.n, device)
        y = v["label"].astype(np.float64)
        if s.kind == "exact":
            if s.val_mdlc is None:
                k = min(len(y), 5000)
                s.val_mdlc = (manhattan_np(v["cells"][:k], s.n) + linear_conflict_np(v["cells"][:k], s.n)).astype(np.float64)
            k = len(s.val_mdlc)
            m[tag] = {"mae": float(np.abs(p - y).mean()), "bias": float((p - y).mean()),
                      "within1": float((np.abs(p - y) <= 1).mean()), "over": float((p > y + 0.5).mean()),
                      "mae_mdlc": float(np.abs(s.val_mdlc - y[:k]).mean()), "mae_net_same": float(np.abs(p[:k] - y[:k]).mean())}
            if teachers and s.n in teachers:
                c = torch.from_numpy(v["cells"][:min(len(y), 2000)]).to(device)
                m[tag].update(teacher_agreement(net, teachers[s.n], c, s.n))
                m[tag]["grand_pairs"] = grand_agreement(net, teachers[s.n], c[:500], s.n)
        else:
            ps = predict(net, s.val_start_cells, s.n, device)
            m[tag] = {"start_mean_pred": float(ps.mean()), "start_mean_label": float(s.val_start_label.mean()),
                      "over_label": float((p > y + 0.5).mean()), "mean_gap": float((y - p).mean())}
            # Bellman residual h(s) - (1 + min_child h(child)) on up to 2000 validation positions: 0 for a
            # consistent heuristic; > 0 means h is higher than its best neighbour allows
            k = min(len(y), 2000)
            c = torch.from_numpy(v["cells"][:k]).to(device)
            with torch.no_grad():
                res = (net(c, s.n)[0].float() - bellman_target(net, c, s.n)).cpu().numpy()
            m[tag].update({"bellman_mean": float(res.mean()), "bellman_mae": float(np.abs(res).mean())})
            if teachers and s.n in teachers:
                m[tag].update(teacher_agreement(net, teachers[s.n], c, s.n))
                m[tag]["grand_pairs"] = grand_agreement(net, teachers[s.n], c[:500], s.n)
    for r in (rank or []):
        tag = f"rank_{r.n}x{r.n}_{os.path.splitext(os.path.basename(r.path))[0]}"
        if len(r.vpos) == 0:
            continue
        ds = []
        with torch.no_grad():
            for i in range(0, len(r.vpos), 2048):
                ds.append(rank_margins(net, r.vpos[i:i + 2048], r.vneg[i:i + 2048], r.vvalid[i:i + 2048], r.n, rank_blend))
        d = torch.cat(ds)
        ok = ~torch.isnan(d)
        dv = d[ok]
        best = torch.where(ok, d, torch.full_like(d, -float("inf"))).max(1).values  # vs the hardest valid negative
        m[tag] = {"pair_acc": float((dv < 0).float().mean()), "beats_all": float((best < 0).float().mean()),
                  "mean_margin": float(dv.mean())}
    for L in (layers or []):
        if len(L.vcells):
            with torch.no_grad():
                lg = layers_gap if L.gap is None else L.gap
                d = layer_agreement(layer_scores(net, L.vcells, L.n, bs=64), L.vt, lg)
                tc, tt = L.train_sample()   # the same on training records: a gap to held-out = memorized records
                d["train_layer_pairs"] = layer_agreement(layer_scores(net, tc, L.n, bs=64), tt, lg)["layer_pairs"]
                m[f"layers_{L.n}x{L.n}_{os.path.splitext(os.path.basename(L.path))[0]}"] = d
    if korf is not None:
        cells, opt, mdlc = korf
        p = predict(net, cells, 5, device)
        m["korf50"] = {"mean_pred": float(p.mean()), "mean_opt": float(opt.mean()), "mae": float(np.abs(p - opt).mean()),
                       "bias": float((p - opt).mean()), "mdlc_mean": float(mdlc.mean()), "mdlc_mae": float(np.abs(mdlc - opt).mean())}
    net.train()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", nargs="*", default=[])
    ap.add_argument("--upper", nargs="*", default=[],
                    help="upper-bound label files; append @w to set that file's under-weight (e.g. path_dca_8x8.bin@0.5)")
    ap.add_argument("--exact-share", type=float, default=0.5, help="fraction of batches from exact sources when both kinds exist")
    ap.add_argument("--under-weight", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "train/models/v0.pt"))
    ap.add_argument("--keep-all", action="store_true", help="also save a checkpoint per eval: <out>_step<N>.pt")
    ap.add_argument("--label-weight", type=float, default=1.0,
                    help="weight of the exact/upper-bound label loss; 0 trains only on the other losses (e.g. a teacher)")
    ap.add_argument("--teacher", default=None, help="distill from DeepCubeA's net: dca:FORKDIR")
    ap.add_argument("--teacher-sizes", default="6,7", help="board sizes that get the teacher loss (fork has 4-7)")
    ap.add_argument("--teacher-ens", default=None, help="ensemble teacher from our checkpoints: a.pt,b.pt,... (order mode)")
    ap.add_argument("--teacher-ens-sizes", default="8", help="board sizes taught by --teacher-ens")
    ap.add_argument("--teacher-ens-frac", type=float, default=None,
                    help="order mode: fraction of a batch scored for the ensemble-taught sizes (default: --teacher-frac); "
                         "the ensemble scores every two-move neighbour with each member, so this sets most of its cost")
    ap.add_argument("--teacher-weight", type=float, default=1.0)
    ap.add_argument("--teacher-offpath", type=float, default=0.5, help="probability of a random neighbour instead")
    ap.add_argument("--teacher-mode", default="value", choices=["value", "order"],
                    help="value: copy the teacher's cost-to-go; order: only its ordering of two-move neighbourhoods")
    ap.add_argument("--teacher-frac", type=float, default=0.25, help="order mode: fraction of a batch used")
    ap.add_argument("--teacher-tau", type=float, default=1.0, help="order mode: logistic temperature, in moves")
    ap.add_argument("--teacher-file", nargs="*", default=[],
                    help="SIZE=PATH/model_state_dict.pt: a released DeepCubeA-style checkpoint as that size's teacher")
    ap.add_argument("--layers", nargs="*", default=[], help="same-layer sets from layers.py: FILE.npz[@weight[@gap]] (gap overrides --layers-gap for that file)")
    ap.add_argument("--layers-share", type=float, default=0.5, help="probability that a step adds a layer-set batch")
    ap.add_argument("--layers-sub", type=int, default=0,
                    help="train on a fresh random subset of this many positions of each drawn record (0 = all M)")
    ap.add_argument("--layers-each", action="store_true",
                    help="each --layers file is drawn independently with probability --layers-share (default: one "
                         "file, picked at random, per layer step)")
    ap.add_argument("--layers-gap", type=float, default=2.0, help="teacher gap (moves) for a same-layer pair to count")
    ap.add_argument("--rank", nargs="*", default=[], help="ranking pair files from rank_pairs.py, FILE.npz@weight")
    ap.add_argument("--rank-share", type=float, default=0.5, help="probability that a step adds a ranking batch")
    ap.add_argument("--rank-margin", type=float, default=1.0)
    ap.add_argument("--rank-blend", type=float, default=0.05, help="blend used by the beam score (beam_gpu --blend)")
    ap.add_argument("--eval-only", default=None, help="load this checkpoint, print the validation metrics for the given data, exit")
    ap.add_argument("--cons-weight", type=float, default=0.0, help="weight of the Bellman consistency loss (0 = off)")
    ap.add_argument("--cons-start", type=int, default=10000, help="step at which the consistency loss starts")
    ap.add_argument("--cons-frac", type=float, default=0.5, help="fraction of each upper-bound batch also used for consistency")
    ap.add_argument("--cons-offpath", type=float, default=0.5, help="probability of using a random neighbour instead of the path position")
    ap.add_argument("--ema", type=float, default=0.999, help="decay of the target network's moving average")
    run(ap.parse_args())


def run(args, *, initial_state=None, report_korf=True, extra_layer_loss=None):
    """Run a recipe from the CLI or a saved argument namespace. A warm start only restores weights."""
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    def split_w(p):
        if "@" in os.path.basename(p):
            head, w = p.rsplit("@", 1)
            return head, float(w)
        return p, args.under_weight
    sources = [Source(p, "exact", device) for p in args.exact] + \
              [Source(q, "upper", device, under=w) for q, w in map(split_w, args.upper)]
    rank = [RankSource(q, device, w) for q, w in map(lambda p: split_w(p) if "@" in os.path.basename(p) else (p, 1.0), args.rank)]
    def layer_spec(p):  # FILE.npz, FILE.npz@weight or FILE.npz@weight@gap
        name = os.path.basename(p)
        parts = name.split("@")
        if len(parts) > 3:
            sys.exit(f"--layers {p}: expected FILE.npz[@weight[@gap]]")
        return (p[:len(p) - len(name)] + parts[0], float(parts[1]) if len(parts) > 1 else 1.0,
                float(parts[2]) if len(parts) > 2 else None)
    layers = [LayerSource(q, device, w, gap=gp) for q, w, gp in map(layer_spec, args.layers)]
    teachers = {}
    ens_sizes = set()
    if args.teacher_ens:
        if args.teacher_mode != "order":
            sys.exit("--teacher-ens needs --teacher-mode order (its values have no scale)")
        from model import load as load_ckpt
        ens = EnsTeacher([load_ckpt(c, device) for c in args.teacher_ens.split(",")]).to(device).eval()
        for q in ens.parameters():
            q.requires_grad_(False)
        for tn in sorted({int(x) for x in args.teacher_ens_sizes.split(",") if x}):
            teachers[tn] = ens
            ens_sizes.add(tn)
        print(f"ensemble teacher: {len(ens.nets)} nets for sizes {sorted(teachers)}"
              + (f", batch fraction {args.teacher_ens_frac}" if args.teacher_ens_frac is not None else ""))
    if args.teacher:
        kind, fork = args.teacher.split(":", 1)
        if kind != "dca":
            sys.exit("--teacher must be dca:FORKDIR")
        from xsearch import load_dca_net
        for tn in sorted({int(x) for x in args.teacher_sizes.split(",") if x}):
            if tn in teachers:
                sys.exit(f"size {tn} has two teachers (--teacher-sizes and --teacher-ens-sizes overlap)")
            teachers[tn] = load_dca_net(fork, tn, device)
            for q in teachers[tn].parameters():
                q.requires_grad_(False)
        print(f"teacher: DeepCubeA net for sizes {sorted(teachers)}, mode {args.teacher_mode}, weight "
              f"{args.teacher_weight}" + (f", off-path {args.teacher_offpath}" if args.teacher_mode == "value" else
                                         f", frac {args.teacher_frac}, tau {args.teacher_tau}"))
    for spec in args.teacher_file:
        tn, path = spec.split("=", 1)
        tn = int(tn)
        if tn in teachers:
            sys.exit(f"size {tn} has two teachers (--teacher-file overlaps --teacher-sizes or --teacher-ens-sizes)")
        from xsearch import load_dca_net
        teachers[tn] = load_dca_net(path, tn, device)
        for q in teachers[tn].parameters():
            q.requires_grad_(False)
        print(f"teacher: state-dict net {path} for size {tn}, mode {args.teacher_mode}")
    if not sources:
        sys.exit("no data: pass --exact and/or --upper")
    ex = [s for s in sources if s.kind == "exact"]
    up = [s for s in sources if s.kind == "upper"]
    share = args.exact_share if ex and up else (1.0 if ex else 0.0)
    probs = ([share / len(ex)] * len(ex) if ex else []) + ([(1 - share) / len(up)] * len(up) if up else [])

    korf = None
    kp = os.path.join(ROOT, "data/korf50_5x5.txt")
    if report_korf and os.path.exists(kp):
        n5, kc = read_boards_txt(kp)
        opt = np.array([int(r["optimal"]) for r in csv.DictReader(open(os.path.join(ROOT, "data/korf50_5x5_optimal.csv")))], dtype=np.float64)
        korf = (kc, opt, (manhattan_np(kc, 5) + linear_conflict_np(kc, 5)).astype(np.float64))

    if args.eval_only:
        from model import load
        print(json.dumps(evaluate(load(args.eval_only, device), sources, korf, device, rank, args.rank_blend, teachers, layers,
                                  args.layers_gap)))
        return
    net = ExcessNet(args.ch, args.blocks).to(device)
    if initial_state is not None:
        net.load_state_dict(initial_state)
    print(f"params: {sum(p.numel() for p in net.parameters()):,}")
    ema = None
    if args.cons_weight > 0:
        import copy
        ema = copy.deepcopy(net).eval()
        for q in ema.parameters():
            q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    log = []
    t0 = time.time(); run_loss = 0.0; run_cons = 0.0; n_cons = 0; run_rank = 0.0; n_rank = 0; run_teach = 0.0; n_teach = 0; run_lay = 0.0; n_lay = 0; lay_by = {}
    for step in range(1, args.steps + 1):
        s = sources[rng.choice(len(sources), p=probs)]
        cells, y = s.batch(args.bs, gen)
        pred = net(cells, s.n)[0]
        diff = pred - y
        l = F.huber_loss(diff, torch.zeros_like(diff), reduction="none", delta=2.0)
        if s.kind == "upper":
            l = torch.where(diff > 0, l, s.under * l)
        loss = args.label_weight * l.mean()
        lc = None
        if ema is not None and s.kind == "upper" and step > args.cons_start and int(args.bs * args.cons_frac) > 0:
            k = int(args.bs * args.cons_frac)
            cs, ub = cells[:k], y[:k]
            off = torch.rand(k, device=device, generator=gen) < args.cons_offpath
            if off.any():  # swap in a random legal neighbour: the siblings a beam compares
                ch, ok = children(cs, s.n)
                pick = torch.multinomial(ok.float(), 1, generator=gen).squeeze(1)
                nb = ch[torch.arange(k, device=device), pick]
                cs = torch.where(off[:, None], nb, cs)
                ub = torch.where(off, ub + 1, ub)
            t = torch.minimum(bellman_target(ema, cs, s.n), ub)
            t = torch.maximum(t, manhattan_t(cs, s.n))
            pc = pred[:k] if not off.any() else torch.where(off, net(cs, s.n)[0], pred[:k])
            lc = F.huber_loss(pc, t, delta=2.0)
            loss = loss + args.cons_weight * lc
        lt = None
        if teachers and s.n in teachers and args.teacher_mode == "order":
            frac = args.teacher_ens_frac if (args.teacher_ens_frac is not None and s.n in ens_sizes) else args.teacher_frac
            k = int(len(cells) * frac)
        if teachers and s.n in teachers and args.teacher_mode == "order" and k > 0:
            gc, gok = two_step(cells[:k], s.n)
            with torch.no_grad():
                ht = teachers[s.n](gc.view(k * 16, -1), s.n)[0].float().view(k, 16)
            hn = net(gc.view(k * 16, -1), s.n)[0].float().view(k, 16)
            lt, _ = order_pairs_loss(hn, ht, gok, tau=args.teacher_tau)
            loss = loss + args.teacher_weight * lt
        elif teachers and s.n in teachers and args.teacher_mode == "value":
            cs = cells
            off = torch.rand(len(cs), device=device, generator=gen) < args.teacher_offpath
            if off.any():
                ch, ok = children(cs, s.n)
                pick = torch.multinomial(ok.float(), 1, generator=gen).squeeze(1)
                cs = torch.where(off[:, None], ch[torch.arange(len(cs), device=device), pick], cs)
            with torch.no_grad():
                tt = teachers[s.n](cs, s.n)[0].float()
            pt = net(cs, s.n)[0] if off.any() else pred
            lt = F.huber_loss(pt, tt, delta=2.0)
            loss = loss + args.teacher_weight * lt
        lr_ = None
        if rank and rng.random() < args.rank_share:
            r = rank[rng.integers(len(rank))]
            rp, rn, rv = r.batch(max(1, args.bs // 4), gen)
            d = rank_margins(net, rp, rn, rv, r.n, args.rank_blend)
            lr_ = F.softplus(torch.nan_to_num(d, nan=-1e4) + args.rank_margin)
            lr_ = (lr_ * rv).sum() / rv.sum().clamp(min=1)
            loss = loss + r.w * lr_
        ll = None
        if layers and args.layers_each:
            drawn = [L for L in layers if rng.random() < args.layers_share]
        elif layers and rng.random() < args.layers_share:
            drawn = [layers[rng.integers(len(layers))]]
        else:
            drawn = []
        for L in drawn:
            k = min(L.m, args.layers_sub) if args.layers_sub else L.m
            lcells, ltea = L.batch(max(1, args.bs // k), gen, args.layers_sub)
            hl = layer_scores(net, lcells, L.n, bs=len(lcells))
            l1, _ = order_pairs_loss(hl, ltea, torch.ones_like(ltea, dtype=torch.bool), tau=args.teacher_tau,
                                     gap=args.layers_gap if L.gap is None else L.gap)
            loss = loss + L.w * l1
            if extra_layer_loss is not None:
                loss = loss + extra_layer_loss(L, hl, ltea)
            ll = l1 if ll is None else ll + l1
            lay_by[L.path] = lay_by.get(L.path, [0.0, 0]); lay_by[L.path][0] += l1.item(); lay_by[L.path][1] += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sched.step()
        if ema is not None:
            with torch.no_grad():
                for qe, qn in zip(ema.parameters(), net.parameters()):
                    qe.mul_(args.ema).add_(qn.detach(), alpha=1 - args.ema)
        run_loss += loss.item()
        if lc is not None:
            run_cons += lc.item(); n_cons += 1
        if lr_ is not None:
            run_rank += lr_.item(); n_rank += 1
        if lt is not None:
            run_teach += lt.item(); n_teach += 1
        if ll is not None:
            run_lay += ll.item(); n_lay += 1
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(net, sources, korf, device, rank, args.rank_blend, teachers, layers, args.layers_gap)
            m["step"] = step; m["loss"] = run_loss / args.eval_every; m["sec"] = round(time.time() - t0, 1)
            if ema is not None:
                m["cons_loss"] = run_cons / max(1, n_cons)
            if rank:
                m["rank_loss"] = run_rank / max(1, n_rank)
            if teachers:
                m["teacher_loss"] = run_teach / max(1, n_teach)
            if layers:
                m["layers_loss"] = run_lay / max(1, n_lay)
                for q, (sm, c) in lay_by.items():
                    m["layers_loss_" + os.path.splitext(os.path.basename(q))[0]] = sm / max(1, c)
                lay_by = {}
            run_loss = 0.0; run_cons = 0.0; n_cons = 0; run_rank = 0.0; n_rank = 0; run_teach = 0.0; n_teach = 0; run_lay = 0.0; n_lay = 0
            log.append(m)
            print(json.dumps(m))
            ck = {"cfg": net.cfg, "state": net.state_dict(), "args": vars(args), "metrics": m}
            torch.save(ck, args.out)
            if args.keep_all:
                torch.save(ck, args.out.replace(".pt", f"_step{step}.pt"))
    with open(args.out.replace(".pt", "_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
