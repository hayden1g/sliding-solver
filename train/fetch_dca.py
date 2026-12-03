"""Download dph's public DeepCubeA solve sheet (5x5-8x8), validate every solution, and split it.

Source: "8x8 sliding puzzle - 100 almost optimal solves by AI" (dph, YouTube, Oct 2024) links a Google
Sheet with ~1,000 solves per size from 5x5 to 8x8. Solver: DeepCubeA (Agostinelli et al.,
github.com/forestagostinelli/DeepCubeA) trained by Daanbe for 8x8. Boards are uniformly random.
The data stays out of the repo (train/ext/ is gitignored); this script reproduces it.

Output in train/ext/ for each size n (5..8):
  dca_NxN_train.txt / dca_NxN_test.txt          boards, one per line (repo format)
  dca_NxN_train.csv / dca_NxN_test.csv          id,moves,md,solution (DeepCubeA's solution per board)
Split: data-row index in the sheet % 4 == 0 -> test (held out for head-to-head comparisons, never trained
on), everything else -> train. The index counts every data row, valid or not, so fixing or dropping one
row never moves other boards across the split. Every solution is replayed; malformed or invalid rows are
dropped and reported. A board that appears more than once is kept only at its first row (so it can never
land in both splits).

Usage: python train/fetch_dca.py [--xlsx path]   (downloads the sheet when --xlsx is not given)
Needs openpyxl (pip install openpyxl).
"""
import argparse
import csv
import io
import os
import sys
import urllib.request

SHEET = "https://docs.google.com/spreadsheets/d/1pxqFLjzV-FGxo3taUwax4_EF31Qi65fY8n6rtTlVfoY/export?format=xlsx"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "train", "ext")
DELTA = {"U": (1, 0), "D": (-1, 0), "L": (0, 1), "R": (0, -1)}  # tile-move letter -> blank displacement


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


def manhattan(b, n):
    return sum(abs((v - 1) // n - c // n) + abs((v - 1) % n - c % n) for c, v in enumerate(b) if v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=None)
    args = ap.parse_args()
    import openpyxl
    if args.xlsx:
        data = open(args.xlsx, "rb").read()
    else:
        print("downloading", SHEET)
        data = urllib.request.urlopen(SHEET, timeout=120).read()
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True)
    os.makedirs(OUT, exist_ok=True)
    for ws in wb.worksheets:
        recs, bad, dup, seen = [], 0, 0, set()
        for row_idx, row in enumerate(list(ws.iter_rows(values_only=True))[1:]):
            if not row or not row[0] or not row[1]:
                continue
            s, sol = str(row[0]).strip(), str(row[1]).strip()
            try:
                b = [int(x) for p in s.split("/") for x in p.split()]
            except ValueError:
                bad += 1
                continue
            n = int(round(len(b) ** 0.5))
            if n < 2 or n * n != len(b) or sorted(b) != list(range(n * n)) or not replay(b, n, sol):
                bad += 1
                continue
            if tuple(b) in seen:
                dup += 1
                continue
            seen.add(tuple(b))
            recs.append((s, sol, n, b, row_idx))
        if not recs:
            continue
        n = recs[0][2]
        tag = f"{n}x{n}"
        for split in ("train", "test"):
            sel = [r[:4] for r in recs if (r[4] % 4 == 0) == (split == "test")]
            with open(os.path.join(OUT, f"dca_{tag}_{split}.txt"), "w", newline="\n") as f:
                for s, sol, _, b in sel:
                    f.write("/".join(" ".join(str(x) for x in b[r * n:(r + 1) * n]) for r in range(n)) + "\n")
            with open(os.path.join(OUT, f"dca_{tag}_{split}.csv"), "w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["id", "moves", "md", "solution"])
                for i, (s, sol, _, b) in enumerate(sel):
                    w.writerow([i, len(sol), manhattan(b, n), sol])
            L = sum(len(r[1]) for r in sel); M = sum(manhattan(r[3], n) for r in sel)
            if sel:
                print(f"{tag} {split}: {len(sel)} boards, mean moves {L / len(sel):.2f}, moves/MD {L / max(1, M):.4f}")
            else:
                print(f"{tag} {split}: 0 boards")
        if bad or dup:
            print(f"{tag}: dropped {bad} invalid rows, {dup} repeated boards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
