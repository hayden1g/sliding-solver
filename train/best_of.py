"""Per board, keep the shortest valid solution across several solution CSVs (same board file).

Usage: python train/best_of.py <boards.txt> <out.csv> <a.csv> <b.csv> [...]
Inputs need columns id and solution (beam_baseline, beam_gpu, polish, fetch_dca outputs all qualify).
Every candidate is replayed; invalid or missing ones are ignored. The output has columns
id,moves,md,source,solution, where source is the input file the kept solution came from.
"""
import csv
import os
import sys

DELTA = {"U": (1, 0), "D": (-1, 0), "L": (0, 1), "R": (0, -1)}


def read_boards(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            out.append([int(x) for p in line.split("/") for x in p.split()])
    return out


def replay(b, n, moves):
    b = list(b)
    z = b.index(0)
    for m in moves:
        if m not in DELTA:
            return False
        dr, dc = DELTA[m]
        r, c = z // n + dr, z % n + dc
        if not (0 <= r < n and 0 <= c < n):
            return False
        t = r * n + c
        b[z], b[t] = b[t], 0
        z = t
    return b == list(range(1, n * n)) + [0]


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    boards = read_boards(sys.argv[1])
    n = int(round(len(boards[0]) ** 0.5))
    best = {}
    for path in sys.argv[3:]:
        for r in csv.DictReader(open(path)):
            sol = (r.get("solution") or "").strip()
            i = int(r["id"])
            if not sol or i >= len(boards) or not replay(boards[i], n, sol):
                continue
            if i not in best or len(sol) < len(best[i][0]):
                best[i] = (sol, os.path.basename(path))
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "moves", "md", "source", "solution"])
        for i in sorted(best):
            b = boards[i]
            md = sum(abs((v - 1) // n - c // n) + abs((v - 1) % n - c % n) for c, v in enumerate(b) if v)
            w.writerow([i, len(best[i][0]), md, best[i][1], best[i][0]])
    src = {}
    for s, f in best.values():
        src[f] = src.get(f, 0) + 1
    tot = sum(len(s) for s, _ in best.values())
    print(f"{len(best)}/{len(boards)} boards covered, mean moves {tot / max(1, len(best)):.2f}; kept from: {src}")


if __name__ == "__main__":
    main()
