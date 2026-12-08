"""On-policy training paths (v2): label the positions our own beam visits, not just DeepCubeA's.

Why: along DeepCubeA paths the net is calibrated within ~1%, but along our beam's solutions it is
optimistic in the second half (8x8: predicted 426, took 521), and averaging three nets helps while
pessimistic aggregation does not -- a bias shared by all nets trained on the same data. The fix is data
from the states the search actually reaches.

Pipeline per board (all boards are fresh TRAINING boards, never dev/test):
  1. solve with the deployed search (e.g. v1 ensemble mean, W=1000)                 -> ORIG.csv
  2. endgame_check.py cut BOARDS ORIG.csv PREFIX       (cut states at 40/60/80%)     -> PREFIX_cutXX.txt
  3. re-solve every cut state with a wider beam                                     -> RESOLVED csvs
  4. onpolicy.py build BOARDS ORIG.csv PREFIX OUT RESOLVED...                        -> OUT.txt / OUT.csv
  5. gen_data path OUT.txt OUT.csv OUT.bin, then train with --upper OUT.bin@w

build writes one path per row (boards file + solutions csv in gen_data's format):
  * the best full solution per board: min over the original and prefix-to-cut + re-solved suffix
  * each abandoned original suffix (from the chosen cut state): those positions were visited by the beam
    and their own remainder is a valid upper bound, so the net learns they are not as good as it thought
  * every other re-solve that was shorter than the original suffix from its cut state
Every path is replayed. Positions shared by two rows get two upper-bound labels; training's asymmetric loss
lets the smaller one dominate.

  python train/onpolicy.py build BOARDS ORIG.csv PREFIX OUT RESOLVED.csv [RESOLVED.csv ...]
RESOLVED files must be named ..._cutXX_....csv (XX = cut percent), with ids = rows of PREFIX_cut.csv. Any solver's
output works if it has id and solution columns (a valid column, if present, must be 1; rows without one are kept and
replayed). A cut at 0% (endgame_check cut --fracs 0,...) re-solves the start board itself.
"""
import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from endgame_check import fmt, path_states, read_boards  # noqa: E402


def manhattan(b, n):
    s = 0
    for i, t in enumerate(b):
        if t:
            s += abs(i // n - (t - 1) // n) + abs(i % n - (t - 1) % n)
    return s


def cmd_build(a):
    B = read_boards(a.boards)
    n = int(round(len(B[0]) ** 0.5))
    orig = {}
    for r in csv.DictReader(open(a.orig)):
        if r.get("valid", "1") == "1" and r.get("solution") is not None:  # "" is valid for a solved board (replayed below)
            orig[int(r["id"])] = r["solution"]
    meta = list(csv.DictReader(open(f"{a.prefix}_cut.csv")))
    # resolved[(board, cut_index)] = shortest re-solved suffix from that cut state
    resolved = {}
    for rf in a.resolved:
        m = re.search(r"_cut(\d+)", os.path.basename(rf))
        if not m:
            sys.exit(f"cannot find _cutXX in {rf}")
        mm = {int(r["row"]): r for r in meta if r["cut"] == m.group(1)}
        for r in csv.DictReader(open(rf)):
            if r.get("valid", "1") != "1" or r.get("solution") is None or int(r["id"]) not in mm:
                continue  # an empty solution is kept: it is valid when the cut state is already solved (replayed below)
            row = mm[int(r["id"])]
            key = (int(row["board"]), int(row["cut_index"]))
            if key not in resolved or len(r["solution"]) < len(resolved[key]):
                resolved[key] = r["solution"]
    rows = []  # (start board, solution, kind)
    tot_orig = tot_best = improved = 0
    for b, sol in sorted(orig.items()):
        S = path_states(B[b], n, sol)  # replays the original
        cands = [(len(sol), None)]
        for (bb, c), suf in list(resolved.items()):
            if bb == b:
                if suf == "" and S[c].tolist() != list(range(1, n * n)) + [0]:
                    del resolved[(bb, c)]  # an empty re-solve of an unsolved cut state is no solution: drop it
                    continue
                path_states(S[c].tolist(), n, suf)  # replays the re-solve from the cut state (fails loudly)
                cands.append((c + len(suf), c))
        best_len, best_c = min(cands, key=lambda x: (x[0], -1 if x[1] is None else x[1]))
        tot_orig += len(sol)
        tot_best += best_len
        if best_c is None:
            rows.append((B[b], sol, "best"))
        else:
            improved += 1
            full = sol[:best_c] + resolved[(b, best_c)]
            path_states(B[b], n, full)
            rows.append((B[b], full, "best"))
            rows.append((S[best_c].tolist(), sol[best_c:], "abandoned"))
        for (bb, c), suf in sorted(resolved.items()):
            if bb == b and c != best_c and len(suf) < len(sol) - c:
                rows.append((S[c].tolist(), suf, "resolve"))
    with open(f"{a.out}.txt", "w") as f:
        for st, _, _ in rows:
            f.write(fmt(st, n) + "\n")
    with open(f"{a.out}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")  # gen_data splits on "\n" only
        w.writerow(["id", "moves", "md", "kind", "solution"])
        for i, (st, s, k) in enumerate(rows):
            w.writerow([i, len(s), manhattan(st, n), k, s])
    kinds = {k: sum(1 for r in rows if r[2] == k) for k in ("best", "abandoned", "resolve")}
    md = sum(manhattan(B[b], n) for b in orig)
    nb = max(1, len(orig))
    ratio = (lambda x: f"{x / md:.4f} x MD") if md else (lambda x: "n/a x MD")
    print(f"{len(orig)} boards: original {tot_orig / nb:.1f} moves ({ratio(tot_orig)}), "
          f"best {tot_best / nb:.1f} ({ratio(tot_best)}), improved on {improved}")
    print(f"{len(rows)} paths -> {a.out}.txt/.csv: " + ", ".join(f"{v} {k}" for k, v in kinds.items()))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("build")
    p.add_argument("boards")
    p.add_argument("orig")
    p.add_argument("prefix")
    p.add_argument("out")
    p.add_argument("resolved", nargs="+")
    a = ap.parse_args()
    cmd_build(a)


if __name__ == "__main__":
    main()
