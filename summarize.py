"""Summarize benchmark CSVs into a markdown table (results/summary.md).

Reads results/beam_W1e4_NxN.csv and results/opt_4x4.csv. Every solution is re-verified here too,
independently of the C++ code, by replaying it in Python.
"""
import csv
import glob
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(s):
    rows = s.split("/")
    return [int(x) for r in rows for x in r.split()], len(rows)


def replay(board, n, moves):
    b = board[:]
    z = b.index(0)
    d = {"U": (1, 0), "D": (-1, 0), "L": (0, 1), "R": (0, -1)}  # blank displacement per tile-move letter
    for m in moves:
        dr, dc = d[m]
        r, c = z // n + dr, z % n + dc
        if not (0 <= r < n and 0 <= c < n):
            return False
        to = r * n + c
        b[z], b[to] = b[to], 0
        z = to
    return b == list(range(1, n * n)) + [0]


def load_boards(n):
    with open(os.path.join(HERE, f"data/uniform_{n}x{n}.txt")) as f:
        return [parse(l.strip())[0] for l in f if l.strip()]


def main():
    lines = ["| Size | Solved (verified) | Mean MD | Mean MD+LC | Mean moves | Moves / MD | Median ratio | Worst ratio | Sec/board |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    files = sorted(glob.glob(os.path.join(HERE, "results/beam_W1e4_*x*.csv")),
                   key=lambda p: int(re.search(r"_(\d+)x", p).group(1)))
    for path in files:
        n = int(re.search(r"_(\d+)x", path).group(1))
        boards = load_boards(n)
        allrows = list(csv.DictReader(open(path)))
        rows = [r for r in allrows if replay(boards[int(r["id"])], n, r["solution"])]
        ok = len(rows)
        md = [int(r["md"]) for r in rows]
        lc = [int(r["md_lc"]) for r in rows]
        mv = [int(r["moves"]) for r in rows]
        sec = [float(r["seconds"]) for r in rows]
        ratio = sum(mv) / sum(md)
        worst = max(m / d for m, d in zip(mv, md))
        med = st.median(m / d for m, d in zip(mv, md))
        lines.append(f"| {n}x{n} | {ok}/{len(allrows)} | {st.mean(md):.1f} | {st.mean(lc):.1f} | {st.mean(mv):.1f} | "
                     f"{ratio:.3f} | {med:.3f} | {worst:.3f} | {st.mean(sec):.2f} |")
    out = "\n".join(lines)

    opt_path = os.path.join(HERE, "results/opt_4x4.csv")
    beam4 = os.path.join(HERE, "results/beam_W1e4_4x4.csv")
    if os.path.exists(opt_path):
        boards = load_boards(4)
        opt = {int(r["id"]): r for r in csv.DictReader(open(opt_path))}
        okopt = sum(replay(boards[i], 4, r["solution"]) for i, r in opt.items())
        o = [int(r["optimal"]) for r in opt.values()]
        md = [int(r["md"]) for r in opt.values()]
        out += (f"\n\n4x4 ground truth: {len(o)} boards solved optimally ({okopt} verified), "
                f"mean optimal {st.mean(o):.2f}, optimal / MD = {sum(o)/sum(md):.3f}")
        if os.path.exists(beam4):
            b = {int(r["id"]): int(r["moves"]) for r in csv.DictReader(open(beam4))}
            ex = [b[i] - int(opt[i]["optimal"]) for i in b if i in opt]
            out += (f"\n4x4 beam vs optimal: mean excess {st.mean(ex):.2f} moves, "
                    f"optimal on {sum(e == 0 for e in ex)}/{len(ex)} boards, worst +{max(ex)}")
    korf = os.path.join(HERE, "results/beam_W1e4_korf50.csv")
    if os.path.exists(korf):
        with open(os.path.join(HERE, "data/korf50_5x5.txt")) as f:
            kb = [parse(l.strip())[0] for l in f if l.strip()]
        optk = {int(r["id"]): int(r["optimal"]) for r in csv.DictReader(open(os.path.join(HERE, "data/korf50_5x5_optimal.csv")))}
        rows = list(csv.DictReader(open(korf)))
        ok = sum(replay(kb[int(r["id"])], 5, r["solution"]) for r in rows)
        ex = [int(r["moves"]) - optk[int(r["id"])] for r in rows]
        mdk = [int(r["md"]) for r in rows]
        out += (f"\n5x5 (Korf-Felner 50, known optimal): mean optimal {st.mean(optk.values()):.2f} "
                f"(optimal / MD = {sum(optk.values())/sum(mdk):.3f}); beam mean {st.mean(int(r['moves']) for r in rows):.2f}, "
                f"mean excess {st.mean(ex):.2f}, optimal on {sum(e == 0 for e in ex)}/{len(ex)}, worst +{max(ex)}, verified {ok}/{len(rows)}")
    # polished results (beam + exact window re-solving)
    plines = []
    for tag, n, bfile in [("korf50", 5, "data/korf50_5x5.txt"), ("6x6", 6, "data/uniform_6x6.txt"),
                          ("8x8", 8, "data/uniform_8x8.txt"), ("10x10", 10, "data/uniform_10x10.txt")]:
        p = os.path.join(HERE, f"results/polish_{tag}.csv")
        if not os.path.exists(p):
            continue
        with open(os.path.join(HERE, bfile)) as f:
            bb = [parse(l.strip())[0] for l in f if l.strip()]
        rows = [r for r in csv.DictReader(open(p)) if replay(bb[int(r["id"])], n, r["solution"])]
        allr = list(csv.DictReader(open(p)))
        before = [int(r["before"]) for r in rows]; after = [int(r["moves"]) for r in rows]; md = [int(r["md"]) for r in rows]
        line = (f"| {tag} | {len(rows)}/{len(allr)} | {st.mean(before):.1f} | {st.mean(after):.1f} | "
                f"{st.mean(b - a for b, a in zip(before, after)):.2f} | {sum(before)/sum(md):.3f} | {sum(after)/sum(md):.3f} | "
                f"{st.mean(float(r['seconds']) for r in rows):.1f} |")
        if tag == "korf50":
            optk = {int(r["id"]): int(r["optimal"]) for r in csv.DictReader(open(os.path.join(HERE, "data/korf50_5x5_optimal.csv")))}
            ex = [int(r["moves"]) - optk[int(r["id"])] for r in rows]
            line += f" excess over optimal {st.mean(ex):.2f}, optimal on {sum(e == 0 for e in ex)}/{len(ex)} |"
        else:
            line += "  |"
        plines.append(line)
    if plines:
        out += ("\n\nBeam + polish (exact window re-solving, windows 12–100, 30 s/board):\n\n"
                "| Set | Verified | Beam moves | Polished moves | Saved | Beam / MD | Polished / MD | Sec/board | Notes |\n"
                "|---|---:|---:|---:|---:|---:|---:|---:|---|\n" + "\n".join(plines))
    with open(os.path.join(HERE, "results/summary.md"), "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
