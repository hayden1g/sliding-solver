"""Would DeepCubeA's position survive in our beam?  Net ranking vs search reach.

Our beam keeps, at each depth t, the W best-scoring positions of that layer. Run it on boards that DeepCubeA
solved (its path is ~7% shorter than ours at 8x8) and record each layer's cutoff: the worst score it kept.
Then score DeepCubeA's own position at the same depth t with the same scorer. If it scores better than the
cutoff, our beam would have kept it had it been generated; if worse, our scorer ranks it out of the beam.

  * DeepCubeA's positions mostly survive  -> the scorer ranks them fine; the beam just never gets there
                                              (it diverged earlier): a search problem.
  * they are ranked out, especially early -> the scorer misranks better positions against our own: a net
                                              problem that a same-depth ranking signal could fix.

  python train/rank_check.py BOARDS DCA.csv --model a.pt[,b.pt,c.pt] [--agg mean] [--W 1000] [--blend 0.05]
                             [--every 20] [--amp] [--K 12]
BOARDS / DCA.csv: DeepCubeA boards and solutions (train/ext/dca_NxN_train.*). --every 20 keeps ids % 20 == 0,
the training run's held-out validation boards (never trained on). Dev-style diagnostic: never use test boards.
Depths in the last K moves (inside the endings table) are skipped.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beam_gpu as bg  # noqa: E402
from endgame_check import path_states, read_boards  # noqa: E402
from model import load as load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("boards")
    ap.add_argument("dca")
    ap.add_argument("--model", required=True)
    ap.add_argument("--agg", default="mean", choices=["mean", "max", "ucb"])
    ap.add_argument("--W", type=int, default=1000)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--blend", type=float, default=0.05)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    B = read_boards(a.boards)
    n = int(round(len(B[0]) ** 0.5))
    rows = [r for r in csv.DictReader(open(a.dca)) if int(r["id"]) % a.every == 0]
    nets = [load_model(m, dev) for m in a.model.split(",")]
    S = bg.Searcher(n, dev, nets, "net", a.K, amp=a.amp, blend=a.blend, agg=a.agg, chunk=a.chunk)
    S.record_cutoffs = True
    surv_all, first_prune, ratio, per_bin, ties_all = [], [], [], [[] for _ in range(10)], []
    for s0 in range(0, len(rows), a.batch):
        chunk = rows[s0:s0 + a.batch]
        boards = [B[int(r["id"])] for r in chunk]
        caps = [int(3 * bg.manhattan(b, n) + 50) for b in boards]
        sols = S.solve_batch(boards, a.W, caps)
        cut = torch.stack(S.cutoffs).numpy() if S.cutoffs else np.zeros((0, len(chunk)))  # (layers, boards)
        for j, r in enumerate(chunk):
            sol = r["solution"]
            L = len(sol)
            st = path_states(boards[j], n, sol)
            ts = np.arange(1, max(1, L - a.K))
            ts = ts[ts <= cut.shape[0]]
            if len(ts) == 0:
                continue
            with torch.no_grad():
                sc = S.score(torch.tensor(st[ts], dtype=torch.uint8, device=dev)).float().cpu().numpy()
            c = cut[ts - 1, j]
            ok = np.isfinite(c)
            ts, sc, c = ts[ok], sc[ok], c[ok]
            surv = sc < c  # a tie at the cutoff is decided by state hash in the beam: counted as not kept, reported
            ties_all.append(float((sc == c).mean()))
            surv_all.append(surv.mean())
            bad = np.nonzero(~surv)[0]
            first_prune.append(ts[bad[0]] / L if len(bad) else 1.0)
            if sols[j] is not None and bg.replay(boards[j], n, sols[j]):  # single attempt, no retry; replayed
                ratio.append(len(sols[j]) / L)
            fb = np.minimum((ts / L * 10).astype(int), 9)
            for k in range(10):
                if (fb == k).any():
                    per_bin[k].append(surv[fb == k].mean())
        print(f"  boards {s0}..{s0 + len(chunk) - 1} done", flush=True)
    fp = np.array(first_prune)
    print(f"{n}x{n}: {len(surv_all)} held-out DeepCubeA boards, our beam W={a.W} ({len(nets)} net(s), {a.agg}); "
          f"our beam solved {len(ratio)}/{len(surv_all)} (no retry); our length / DeepCubeA length = "
          f"{np.mean(ratio) if ratio else float('nan'):.4f} (mean over solved boards)")
    print(f"DeepCubeA position kept by our beam's cutoff: {100 * np.mean(surv_all):.1f}% of depths on average; "
          f"never ranked out on {int((fp >= 1).sum())}/{len(fp)} boards")
    print("first depth where it is ranked out, as % of DeepCubeA's length: median "
          f"{100 * np.median(fp):.0f}%, quartiles {100 * np.quantile(fp, 0.25):.0f}% / {100 * np.quantile(fp, 0.75):.0f}%")
    print(f"exact score ties at the cutoff (counted as not kept): {100 * np.mean(ties_all):.2f}% of depths")
    print("kept fraction by part of the path (0-10%, ..., 90-100%): "
          + " ".join(f"{100 * np.mean(x):.0f}" if x else "-" for x in per_bin))


if __name__ == "__main__":
    main()
