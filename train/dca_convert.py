"""Convert output of dph's DeepCubeA fork (https://github.com/dphdmn/DeepCubeA, kept outside this repo) to our CSV.

Input: the board file DeepCubeA was run on (one board per line, `1 2 3/4 5 6/7 8 0`), and either its log
(`results/output.txt` of `search_methods/astar.py`: per board "State i/N", "Moves: m, Time: t", "Solution: s")
or its `<input>_solutions.txt` (one solution per line, no times). Output: id,moves,md,seconds,solution
(seconds blank for a solutions file). Boards are numbered by their line in the board file.

Move letters: DeepCubeA's U/D/L/R (environments/n_puzzle.py, letters printed by astar.py) name the direction the
TILE moves, the same as ours, so letters are copied unchanged. Checked by replay on a README 5x5 example
and on the first 5 boards of train/ext/dca_6x6_train.txt.

Every solution is replayed against its board with our convention; the script exits with an error if any fails
(or if its printed move count differs from the solution length). A partial log (a run stopped early) is fine:
only the boards it finished are written, and solved/attempted is printed.

Usage: python train/dca_convert.py <boards.txt> <output.txt|solutions.txt> <out.csv>
"""
import csv
import re
import sys

from compare import manhattan, read_boards, replay

LETTER_MAP = str.maketrans("UDLR", "UDLR")  # DeepCubeA letter -> ours (identity; see docstring)


def parse_log(path):
    """Return {board index: (solution, seconds or None)} from an astar.py log or a solutions file."""
    lines = [ln.rstrip("\n") for ln in open(path)]
    if any(re.match(r"State \d+/\d+$", ln.strip()) for ln in lines):
        out, cur, moves, secs = {}, None, None, None
        for ln in lines:
            ln = ln.strip()
            m = re.match(r"State (\d+)/(\d+)$", ln)
            if m:
                cur, moves, secs = int(m.group(1)) - 1, None, None
                continue
            m = re.match(r"Moves: (\d+), Time: ([\d.]+)$", ln)
            if m:
                moves, secs = int(m.group(1)), float(m.group(2))
                continue
            if ln.startswith("Solution:"):
                sol = ln[len("Solution:"):].strip()
                if cur is None or moves is None:
                    sys.exit(f"{path}: Solution line without State/Moves header")
                if moves != len(sol):
                    sys.exit(f"{path}: board {cur}: Moves: {moves} but solution has {len(sol)} letters")
                if cur in out:
                    sys.exit(f"{path}: board {cur} solved twice")
                out[cur] = (sol, secs)
        return out
    sols = [ln.strip() for ln in lines if ln.strip()]
    return {i: (s, None) for i, s in enumerate(sols)}


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    boards_path, log_path, out_path = sys.argv[1:]
    boards = read_boards(boards_path)
    if not boards:
        sys.exit(f"{boards_path}: no boards")
    n = round(len(boards[0]) ** 0.5)
    got = parse_log(log_path)
    bad = []
    rows = []
    for i in sorted(got):
        if i >= len(boards):
            sys.exit(f"{log_path}: board index {i} beyond the {len(boards)} boards in {boards_path}")
        sol, secs = got[i]
        sol = sol.translate(LETTER_MAP)
        if not replay(boards[i], n, sol):
            bad.append(i)
            continue
        rows.append((i, len(sol), manhattan(boards[i], n), "" if secs is None else f"{secs:.2f}", sol))
    if bad:
        sys.exit(f"ERROR: {len(bad)} solution(s) do not solve their board: ids {bad[:20]}")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "moves", "md", "seconds", "solution"])
        w.writerows(rows)
    tm = sum(r[1] for r in rows)
    tmd = sum(r[2] for r in rows)
    secs = [float(r[3]) for r in rows if r[3]]
    msg = f"{out_path}: solved {len(rows)}/{len(boards)} (all replayed)"
    if rows:
        msg += f", mean {tm / len(rows):.2f} moves, moves/MD {tm / tmd:.4f}"
    if secs:
        msg += f", {sum(secs) / len(secs):.1f} s/board search time"
    print(msg)


if __name__ == "__main__":
    main()
