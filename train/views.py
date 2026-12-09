"""Transpose symmetry: solve a board's transposed twin and map the solution back.

Reflecting a board across its main diagonal and relabelling every tile by its reflected goal cell gives a board with
the same optimal distance (the goal maps to itself; a move maps to a move, with tile letters U<->L and D<->R). Our
network does not score the two the same way, so solving both and keeping the shorter is a free two-way best-of.

  python train/views.py transpose BOARDS OUT.txt          # write the transposed twins
  python train/views.py back BOARDS SOLS.csv OUT.csv      # map solutions of the twins (beam_gpu output) back to
                                                          # BOARDS; every mapped solution is replayed on the original
Then train/best_of.py keeps the shorter solution per board.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from endgame_check import fmt, path_states, read_boards  # noqa: E402

SWAP = str.maketrans("UDLR", "LRUD")


def transpose(b, n):
    tr = [(i % n) * n + i // n for i in range(n * n)]
    out = [0] * (n * n)
    for i, v in enumerate(b):
        out[tr[i]] = tr[v - 1] + 1 if v else 0
    return out


def manhattan(b, n):
    return sum(abs(i // n - (v - 1) // n) + abs(i % n - (v - 1) % n) for i, v in enumerate(b) if v)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("transpose")
    p.add_argument("boards")
    p.add_argument("out")
    p = sp.add_parser("back")
    p.add_argument("boards")
    p.add_argument("sols")
    p.add_argument("out")
    a = ap.parse_args()
    B = read_boards(a.boards)
    n = int(round(len(B[0]) ** 0.5))
    if a.cmd == "transpose":
        with open(a.out, "w") as f:
            for b in B:
                f.write(fmt(transpose(b, n), n) + "\n")
        print(f"{len(B)} transposed boards -> {a.out}")
        return
    rows, bad = [], 0
    for r in csv.DictReader(open(a.sols)):
        i = int(r["id"])
        sol = r.get("solution") or ""
        ok = r.get("valid", "1") == "1" and (bool(sol) or manhattan(B[i], n) == 0)
        back = sol.translate(SWAP) if ok else ""
        if ok:
            try:
                path_states(B[i], n, back)  # replays on the original board
            except ValueError:
                ok, back, bad = False, "", bad + 1
        rows.append([i, len(back) if ok else 0, manhattan(B[i], n), "", r.get("seconds", ""), int(ok), back])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "moves", "md", "md_lc", "seconds", "valid", "solution"])
        w.writerows(rows)
    if bad:
        sys.exit(f"{bad} mapped solutions did not replay on the original boards")
    print(f"{sum(r[5] for r in rows)}/{len(rows)} solutions mapped back and replayed -> {a.out}")


if __name__ == "__main__":
    main()
