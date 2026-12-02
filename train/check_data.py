"""Sanity-check SPD1 training files: every board's records form a legal move-by-move path ending solved,
labels count down by one to 0, and no label is below Manhattan distance (labels are path lengths, so
MD <= label must hold). Usage: python train/check_data.py train/data/*.bin
"""
import sys

import numpy as np

from data import read_spd1, manhattan_np


def check(path):
    d = read_spd1(path)
    n, cells, label, board = d["n"], d["cells"].astype(np.int16), d["label"], d["board"]
    M = len(label)
    goal = np.r_[np.arange(1, n * n), 0]
    same = board[1:] == board[:-1]
    # within a board: consecutive positions differ in exactly two cells (a tile and the blank), adjacent, label -1
    diff = (cells[1:] != cells[:-1]).sum(1)
    bad_step = same & ((diff != 2) | (label[1:] != label[:-1] - 1))
    z0, z1 = np.argmax(cells[:-1] == 0, 1), np.argmax(cells[1:] == 0, 1)
    adj = (np.abs(z0 // n - z1 // n) + np.abs(z0 % n - z1 % n)) == 1
    bad_step |= same & ~adj
    last = np.r_[~same, True]
    bad_end = last & ((label != 0) | ~(cells == goal).all(1))
    md = manhattan_np(d["cells"], n)
    bad_md = md > label
    boards = int(last.sum())
    ok = not (bad_step.any() or bad_end.any() or bad_md.any())
    print(f"{path}: {n}x{n}, {M:,} positions, {boards:,} boards, exact {d['exact'].mean():.0%}, "
          f"mean start label {label[np.r_[True, ~same]].mean():.2f} | bad steps {int(bad_step.sum())}, "
          f"bad ends {int(bad_end.sum())}, label<MD {int(bad_md.sum())} -> {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    results = [check(p) for p in sys.argv[1:]]
    sys.exit(0 if all(results) else 1)
