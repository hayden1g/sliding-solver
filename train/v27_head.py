"""Train the move head of a model.QNet on a frozen network (item 33).

    python train/v27_head.py --init train/models/v23d.pt --out train/models/v27h.pt --layers train/data/wl3_8x8.npz ...

The trunk and the score head are the --init network's, frozen: the QNet's score of every position stays exactly that
network's (checked at the end: every weight unchanged, same scores). Only the move head is trained, by regression: for a position p and each
legal move, the target is the frozen network's own change in the excess part of its score,
    (score(child) - MD(child)) - (score(p) - MD(p)),
so score(p) + dMD + q[move] estimates score(child). Positions are drawn from layer files (layers.py build: the cells of
beam positions), one board size per step in turn, so the head sees the positions a beam really expands. The last
--held share of each file's boards is never trained on; every --eval-every steps the script prints, per size, R2 and
RMSE of the head on those boards next to the best constant-per-sign guess (what a head that only knew the move's change
in Manhattan distance could do).
No teacher, no labels, no benchmark boards: the network explains itself.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import model
from beam_gpu import DC, DR


def children(cells, n):
    """All four moves of every position. Returns (child cells (B, 4, N), legal (B, 4)); an illegal move's row is the
    parent itself."""
    B, N = cells.shape
    dev = cells.device
    t = cells.long()
    z = (t == 0).nonzero()[:, 1]
    rows = torch.arange(B, device=dev)
    out = cells[:, None, :].repeat(1, 4, 1)
    legal = torch.zeros(B, 4, dtype=torch.bool, device=dev)
    for k in range(4):
        rr, cc = z // n + DR[k], z % n + DC[k]
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
        to = (rr * n + cc).clamp(0, N - 1)
        ch = cells.clone()
        ch[rows, z] = cells[rows, to]
        ch[rows, to] = 0
        out[:, k] = torch.where(ok[:, None], ch, cells)
        legal[:, k] = ok
    return out, legal


class Source:
    """Positions of one board size from layer files, split by board into train and held-out."""

    def __init__(self, files, held, device):
        tr, te = [], []
        self.n = None
        for f in files:
            z = np.load(f)
            n = int(z["n"])
            assert self.n in (None, n)
            self.n = n
            cells, board = z["cells"], z["board"]
            ids = np.unique(board)
            cut = ids[int(round(len(ids) * (1 - held))):]           # the file's last boards are held out
            is_te = np.isin(board, cut)
            tr.append(cells[~is_te].reshape(-1, n * n))
            te.append(cells[is_te].reshape(-1, n * n))
        self.train = torch.from_numpy(np.concatenate(tr)).to(device)
        te = torch.from_numpy(np.concatenate(te))
        self.test = te[torch.randperm(len(te), generator=torch.Generator().manual_seed(0))].to(device)   # mixed over files

    def batch(self, B, gen):
        i = torch.randint(0, len(self.train), (B,), generator=gen, device="cpu").to(self.train.device)
        return self.train[i]


def targets(net, cells, n, amp):
    """Frozen network: the head's input for each position, the change in excess for each move, and the legal mask."""
    B = len(cells)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        s, u = net.trunk_q(cells, n)
        md = model.features(cells, n)[1]
        ch, legal = children(cells, n)
        sc, _, mdc = net(ch.reshape(B * 4, -1), n)
    y = (sc.float() - mdc.float()).reshape(B, 4) - (s.float() - md.float())[:, None]
    dmd = (mdc.float().reshape(B, 4) - md.float()[:, None]) * legal
    return u.float(), y, legal, dmd


def r2(p, t):
    return 1 - float(((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum().clamp(min=1e-12))


def evaluate(net, src, amp, count, bs=4096):
    net.eval()
    P, Y, D = [], [], []
    for i in range(0, min(count, len(src.test)), bs):
        u, y, legal, dmd = targets(net, src.test[i:i + bs], src.n, amp)
        with torch.no_grad():
            q = net.move_head(u)
        P.append(q[legal]); Y.append(y[legal]); D.append(dmd[legal])
    p, y, d = torch.cat(P), torch.cat(Y), torch.cat(D)
    by_sign = torch.where(d < 0, y[d < 0].mean(), y[d > 0].mean())
    return {"n": src.n, "moves": len(y), "std": round(float(y.std()), 4), "r2": round(r2(p, y), 4),
            "rmse": round(float(((p - y) ** 2).mean().sqrt()), 4),
            "by_sign_rmse": round(float(((by_sign - y) ** 2).mean().sqrt()), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="the frozen network (an ExcessNet checkpoint)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", nargs="+", required=True, help="layer files (.npz from layers.py build), any sizes")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=2048, help="positions per step (each has up to four moves)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--q", type=int, default=256, help="hidden width of the head")
    ap.add_argument("--qr", type=int, default=1)
    ap.add_argument("--qtaps", default="2,4,6,8")
    ap.add_argument("--qraw", type=int, default=2)
    ap.add_argument("--held", type=float, default=0.1, help="share of each file's boards kept out of training")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-count", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args(argv)
    dev = args.device
    amp = args.amp and dev == "cuda"
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    base = model.load(args.init, dev)
    if type(base) is not model.ExcessNet:
        raise SystemExit("--init must be a plain ExcessNet checkpoint")
    net = model.QNet(**base.cfg, q=args.q, qr=args.qr, qtaps=[int(t) for t in args.qtaps.split(",") if t], qraw=args.qraw).to(dev)
    net.load_state_dict(base.state_dict(), strict=False)
    head = [p for k, p in net.named_parameters() if k.startswith("q")]
    for k, p in net.named_parameters():
        p.requires_grad_(k.startswith("q"))
    by_n = {}
    for f in args.layers:
        by_n.setdefault(int(np.load(f)["n"]), []).append(f)
    srcs = [Source(fs, args.held, dev) for _, fs in sorted(by_n.items())]
    for s in srcs:
        print(f"{s.n}x{s.n}: {len(s.train):,} training positions, {len(s.test):,} held out, from {len(by_n[s.n])} file(s)", flush=True)
    net.eval()                                   # the trunk has no dropout or batch norm; eval for good measure
    # fixed input statistics from the training positions (a few batches of every size)
    us = torch.cat([targets(net, s.batch(args.batch, gen), s.n, amp)[0] for s in srcs for _ in range(4)])
    net.q_mu.copy_(us.mean(0))
    net.q_sd.copy_(us.std(0).clamp(min=1e-3))
    opt = torch.optim.AdamW(head, lr=args.lr, weight_decay=args.wd)
    log, t0 = [], time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            ev = [evaluate(net, s, amp, args.eval_count) for s in srcs]
            m = {"step": step, "sec": round(time.time() - t0, 1), "held": ev,
                 "r2_mean": round(float(np.mean([e["r2"] for e in ev])), 4)}
            log.append(m)
            print(json.dumps(m), flush=True)
        if step == args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        s = srcs[step % len(srcs)]
        u, y, legal, _ = targets(net, s.batch(args.batch, gen), s.n, amp)
        q = net.move_head(u)
        w = legal.float()
        loss = (F.smooth_l1_loss(q, y, reduction="none", beta=0.25) * w).sum() / w.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # the score must still be the frozen network's: every one of its weights unchanged, and the same scores
    state = net.state_dict()
    if not all(torch.equal(v, state[k]) for k, v in base.state_dict().items()):
        raise SystemExit("a weight of the frozen network changed")
    for s in srcs:
        c = s.test[:2048]
        with torch.no_grad():
            a, b = base(c, s.n)[0], net(c, s.n)[0]
            b2 = net.forward_q(c, s.n)[0]
        if float((a - b).abs().max()) > 1e-3 or float((a - b2).abs().max()) > 1e-3:
            raise SystemExit(f"score changed at {s.n}x{s.n}")
    out = Path(args.out)
    ck = {"cfg": net.cfg, "state": net.state_dict(), "args": vars(args), "metrics": log[-1],
          "base": hashlib.sha256(Path(args.init).read_bytes()).hexdigest()}
    torch.save(ck, out)
    out.with_name(out.stem + "_log.json").write_text(json.dumps(log, indent=1))
    print(f"saved {out}: every weight of {args.init} unchanged, scores equal on held-out positions of every size; "
          f"head R2 mean {log[-1]['r2_mean']}")


if __name__ == "__main__":
    main()
