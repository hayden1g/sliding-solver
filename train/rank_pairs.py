"""Same-depth ranking pairs: DeepCubeA's position vs the positions our beam liked best at that depth.

rank_check.py showed that our scorer ranks DeepCubeA's positions out of the beam early on every board (median 3-12%
into its path), although DeepCubeA's solutions are 4-7% shorter than ours. This builds the training signal for
exactly that decision: on a DeepCubeA board, at depth t, DeepCubeA's position s_t should score better than the
best-scoring positions in our beam's layer t (which lead, on average, to longer solutions).

Any better solver's solutions work as the positives: DeepCubeA's sheet, or our own beam at a much larger width (then use
--exclude-every 0 for fresh training boards, and the narrow beam's settings for --W / --blend).

  python train/rank_pairs.py BOARDS DCA.csv OUT.npz --model a.pt[,b.pt,...] [--agg mean] [--W 1000] [--top 4]
                             [--blend 0.05] [--amp] [--K 12] [--exclude-every 20] [--limit N]

Boards: DeepCubeA TRAIN-split boards (train/ext/dca_NxN_train.*). Ids % --exclude-every == 0 are skipped: they are
the held-out validation boards that rank_check.py uses. Never the test split.
Output .npz: pos (P, N) uint8, neg (P, top, N) uint8, valid (P, top) bool, board (P,) int32, depth (P,) int32,
n. One record per depth t = 1 .. len(DeepCubeA path) - K at which our beam kept a layer; negatives identical to
s_t are marked invalid.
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
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--agg", default="mean", choices=["mean", "max", "ucb"])
    ap.add_argument("--W", type=int, default=1000)
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--blend", type=float, default=0.05)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--exclude-every", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    B = read_boards(a.boards)
    n = int(round(len(B[0]) ** 0.5))
    N = n * n
    rows = [r for r in csv.DictReader(open(a.dca)) if (a.exclude_every <= 0 or int(r["id"]) % a.exclude_every != 0)
            and r.get("valid", "1") == "1" and r.get("solution")]  # beam_gpu output: skip unsolved boards
    if a.limit:
        rows = rows[:a.limit]
    nets = [load_model(m, dev) for m in a.model.split(",")]
    S = bg.Searcher(n, dev, nets, "net", a.K, amp=a.amp, blend=a.blend, agg=a.agg, chunk=a.chunk)
    S.record_top = a.top
    P_pos, P_neg, P_val, P_board, P_depth = [], [], [], [], []
    better = total = 0
    for s0 in range(0, len(rows), a.batch):
        chunk = rows[s0:s0 + a.batch]
        boards = [B[int(r["id"])] for r in chunk]
        caps = [int(3 * bg.manhattan(b, n) + 50) for b in boards]
        S.solve_batch(boards, a.W, caps)
        k0 = len(P_pos)
        for j, r in enumerate(chunk):
            sol = r["solution"]
            st = path_states(boards[j], n, sol)
            for t in range(1, len(sol) - a.K):
                if t > len(S.tops):
                    break
                ids, cells = S.tops[t - 1]
                mine = cells[ids == j].numpy()
                if len(mine) == 0:
                    continue
                neg = np.zeros((a.top, N), np.uint8)
                val = np.zeros(a.top, bool)
                neg[:len(mine)] = mine
                val[:len(mine)] = (mine != st[t]).any(1)
                if not val.any():
                    continue
                P_pos.append(st[t])
                P_neg.append(neg)
                P_val.append(val)
                P_board.append(int(r["id"]))
                P_depth.append(t)
        # how often DeepCubeA's position already beats our layer's best (diagnostic)
        if len(P_pos) > k0:
            pos = torch.tensor(np.array(P_pos[k0:]), device=dev)
            best = torch.tensor(np.array([x[0] for x in P_neg[k0:]]), device=dev)
            with torch.no_grad():
                better += int((S.score(pos) < S.score(best)).sum())
            total += len(pos)
        print(f"  boards {s0}..{s0 + len(chunk) - 1}: {len(P_pos):,} pairs", flush=True)
    if not P_pos:
        sys.exit(f"no ranking records (boards: {len(rows)}); nothing written to {a.out}")
    np.savez_compressed(a.out, pos=np.array(P_pos, np.uint8), neg=np.array(P_neg, np.uint8),
                        valid=np.array(P_val, bool), board=np.array(P_board, np.int32),
                        depth=np.array(P_depth, np.int32), n=np.int32(n))
    print(f"{n}x{n}: {len(rows)} boards -> {len(P_pos):,} depth records x top {a.top} -> {a.out}; "
          f"the better solution's position already scores better than our layer's best at {100 * better / max(1, total):.1f}% of depths")


if __name__ == "__main__":
    main()
