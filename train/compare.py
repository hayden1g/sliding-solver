"""Board-by-board comparison of two solution CSVs on the same board file.

Usage: python train/compare.py <boards.txt> <ours.csv> <ref.csv> [--count N]
  ours.csv: columns id, solution (beam_gpu / beam_baseline / polish output).
  ref.csv:  columns id and either solution (replayed like ours) or optimal (a known optimal length,
            e.g. data/korf50_5x5_optimal.csv; then the excess over optimal is reported).
Only the first --count boards are used (default: all boards in the file). Every solution is replayed;
a missing or invalid solution counts as unsolved. Means and moves/MD (ratio of sums) are over the boards
both sides solved; solved counts are reported separately.
"""
import argparse
import csv
import sys


def read_boards(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            out.append([int(x) for p in line.split("/") for x in p.split()])
    return out


def replay(b, n, moves):
    d = {"U": (1, 0), "D": (-1, 0), "L": (0, 1), "R": (0, -1)}  # blank displacement per tile-move letter
    b = list(b)
    z = b.index(0)
    for m in moves:
        if m not in d:
            return False
        r, c = z // n + d[m][0], z % n + d[m][1]
        if not (0 <= r < n and 0 <= c < n):
            return False
        t = r * n + c
        b[z], b[t] = b[t], 0
        z = t
    return b == list(range(1, n * n)) + [0]


def manhattan(b, n):
    return sum(abs((v - 1) // n - c // n) + abs((v - 1) % n - c % n) for c, v in enumerate(b) if v)


def lengths(path, boards, n, allow_optimal):
    out, kind = {}, "solution"
    for r in csv.DictReader(open(path)):
        i = int(r["id"])
        if i >= len(boards):
            continue
        if "solution" in r:
            sol = (r["solution"] or "").strip()
            if sol and replay(boards[i], n, sol):
                out[i] = len(sol)
        elif allow_optimal and "optimal" in r:
            kind = "optimal"
            out[i] = int(r["optimal"])
        else:
            sys.exit(f"{path}: needs a solution column")
    return out, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("boards")
    ap.add_argument("ours")
    ap.add_argument("ref")
    ap.add_argument("--count", type=int, default=None)
    a = ap.parse_args()
    boards = read_boards(a.boards)
    if a.count is not None:
        boards = boards[:a.count]
    n = int(round(len(boards[0]) ** 0.5))
    ours, _ = lengths(a.ours, boards, n, False)
    ref, kind = lengths(a.ref, boards, n, True)
    both = sorted(set(ours) & set(ref))
    md = {i: manhattan(boards[i], n) for i in both}
    lo, lr = sum(ours[i] for i in both), sum(ref[i] for i in both)
    M = sum(md.values())
    sh = sum(ours[i] < ref[i] for i in both)
    eq = sum(ours[i] == ref[i] for i in both)
    lg = sum(ours[i] > ref[i] for i in both)
    print(f"{n}x{n}: {len(boards)} boards; solved ours {len(ours)}, ref {len(ref)}, both {len(both)}")
    if not both:
        return 0
    k = len(both)
    print(f"  ours: mean {lo / k:.2f}, moves/MD {lo / M:.4f}")
    print(f"  ref ({kind}): mean {lr / k:.2f}, moves/MD {lr / M:.4f}")
    print(f"  ours - ref: {(lo - lr) / k:+.2f} moves/board ({(lo / lr - 1) * 100:+.2f}%); "
          f"shorter {sh}, equal {eq}, longer {lg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
