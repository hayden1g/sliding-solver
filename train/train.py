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


@torch.no_grad()
def predict(net, cells_np, n, device, bs=8192):
    out = []
    for i in range(0, len(cells_np), bs):
        c = torch.from_numpy(cells_np[i:i + bs]).to(device)
        out.append(net(c, n)[0].float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def evaluate(net, sources, korf, device):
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
        else:
            ps = predict(net, s.val_start_cells, s.n, device)
            m[tag] = {"start_mean_pred": float(ps.mean()), "start_mean_label": float(s.val_start_label.mean()),
                      "over_label": float((p > y + 0.5).mean()), "mean_gap": float((y - p).mean())}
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
    args = ap.parse_args()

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
    if not sources:
        sys.exit("no data: pass --exact and/or --upper")
    ex = [s for s in sources if s.kind == "exact"]
    up = [s for s in sources if s.kind == "upper"]
    share = args.exact_share if ex and up else (1.0 if ex else 0.0)
    probs = ([share / len(ex)] * len(ex) if ex else []) + ([(1 - share) / len(up)] * len(up) if up else [])

    korf = None
    kp = os.path.join(ROOT, "data/korf50_5x5.txt")
    if os.path.exists(kp):
        n5, kc = read_boards_txt(kp)
        opt = np.array([int(r["optimal"]) for r in csv.DictReader(open(os.path.join(ROOT, "data/korf50_5x5_optimal.csv")))], dtype=np.float64)
        korf = (kc, opt, (manhattan_np(kc, 5) + linear_conflict_np(kc, 5)).astype(np.float64))

    net = ExcessNet(args.ch, args.blocks).to(device)
    print(f"params: {sum(p.numel() for p in net.parameters()):,}")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    log = []
    t0 = time.time(); run_loss = 0.0
    for step in range(1, args.steps + 1):
        s = sources[rng.choice(len(sources), p=probs)]
        cells, y = s.batch(args.bs, gen)
        pred = net(cells, s.n)[0]
        diff = pred - y
        l = F.huber_loss(diff, torch.zeros_like(diff), reduction="none", delta=2.0)
        if s.kind == "upper":
            l = torch.where(diff > 0, l, s.under * l)
        loss = l.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sched.step()
        run_loss += loss.item()
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(net, sources, korf, device)
            m["step"] = step; m["loss"] = run_loss / args.eval_every; m["sec"] = round(time.time() - t0, 1)
            run_loss = 0.0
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
