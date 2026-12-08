"""Where does the beam lose moves, and is it the network or the search?

f(t) = t + net(s_t) along a solution. On DeepCubeA paths v1 keeps f flat (the net agrees with them); on our
own paths f is flat for the first ~40% and then climbs, i.e. the second half took more moves than the net
predicted. Two explanations:
  search: the states we reached are fine, the beam just finished them badly
  net:    the states we reached are worse than the net thinks (it under-estimates them, and the beam,
          which picks the lowest scores, walks into exactly those states)
Test: cut each of our solutions at 40/60/80%, re-solve from the cut state with a much wider beam, and see
whether the remainder gets much shorter than our original remainder (search) or not (net).

  python train/endgame_check.py profile MODEL BOARDS SOLUTIONS.csv
  python train/endgame_check.py cut BOARDS SOLUTIONS.csv OUT_PREFIX [--model MODEL] [--fracs 0.4,0.6,0.8]
      -> OUT_PREFIX_cutXX.txt (boards) and OUT_PREFIX_cut.csv (id, frac, cut index, original remainder, net)
  python train/endgame_check.py report OUT_PREFIX RESOLVE_CSV [RESOLVE_CSV ...]
      RESOLVE_CSV are beam_gpu.py outputs on the _cutXX.txt files; named ..._cutXX_*.csv
Dev boards only (CLAUDE.md): this is a diagnostic, but it steers design, so it never touches test sets.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MV = {"U": (1, 0), "D": (-1, 0), "L": (0, 1), "R": (0, -1)}


def read_boards(f):
    return [list(map(int, l.replace("/", " ").split())) for l in open(f) if l.strip()]


def fmt(b, n):
    return "/".join(" ".join(str(x) for x in b[r * n:(r + 1) * n]) for r in range(n))


def path_states(b, n, sol):
    b = b[:]
    z = b.index(0)
    out = [b[:]]
    for m in sol:
        r, c = divmod(z, n)
        t = (r + MV[m][0]) * n + c + MV[m][1]
        if not (0 <= r + MV[m][0] < n and 0 <= c + MV[m][1] < n):
            raise ValueError("illegal move")
        b[z], b[t] = b[t], b[z]
        z = t
        out.append(b[:])
    if out[-1] != list(range(1, n * n)) + [0]:
        raise ValueError("does not solve")
    return np.array(out, dtype=np.uint8)


def solutions(boards_f, sol_f):
    B = read_boards(boards_f)
    n = int(round(len(B[0]) ** 0.5))
    out = []
    for r in csv.DictReader(open(sol_f)):
        if r.get("valid", "1") == "1" and r["solution"]:
            i = int(r["id"])
            out.append((i, B[i], r["solution"]))
    return n, out


def net_fn(model):
    import torch
    import beam_gpu as bg
    from train import predict
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = bg.load_model(model, dev)
    return lambda S, n: predict(net, S, n, dev)


def cmd_profile(a):
    n, sols = solutions(a.boards, a.solutions)
    pred = net_fn(a.model)
    fr = np.linspace(0, 1, 11)
    rows, st = [], []
    for _, b, sol in sols:
        S = path_states(b, n, sol)
        L = len(sol)
        p = pred(S, n)
        p[-1] = 0
        f = np.arange(L + 1) + p
        rows.append((f[np.round(fr * L).astype(int)] - f[0]) / L * 100)
        st.append((f[0], L))
    st = np.array(st)
    print(f"{len(sols)} paths: net start {st[:, 0].mean():.1f}, actual {st[:, 1].mean():.1f}")
    print("rise of f(t) above f(0), % of path length, at t = 0..100% of the path:")
    print(" ".join(f"{x:5.1f}" for x in np.array(rows).mean(0)))


def cmd_cut(a):
    n, sols = solutions(a.boards, a.solutions)
    fracs = [float(x) for x in a.fracs.split(",")]
    pred = net_fn(a.model) if a.model else None
    meta = []
    for fr in fracs:
        tag = f"{round(fr * 100):02d}"
        with open(f"{a.out}_cut{tag}.txt", "w") as f:
            for k, (i, b, sol) in enumerate(sols):
                S = path_states(b, n, sol)
                c = int(round(fr * len(sol)))
                f.write(fmt(S[c].tolist(), n) + "\n")
                p = float(pred(S[c:c + 1], n)[0]) if pred else float("nan")
                meta.append([tag, k, i, c, len(sol) - c, f"{p:.1f}"])
    with open(f"{a.out}_cut.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cut", "row", "board", "cut_index", "orig_remaining", "net_pred"])
        w.writerows(meta)
    print(f"{len(sols)} solutions x {len(fracs)} cuts -> {a.out}_cut*.txt, {a.out}_cut.csv")


def cmd_report(a):
    meta = list(csv.DictReader(open(f"{a.prefix}_cut.csv")))
    print(f"{'cut':>4} {'run':>28} {'solved':>7} {'orig rem':>9} {'net':>7} {'re-solved':>9} {'saved':>7} {'shorter/eq/longer':>18}")
    for rf in a.resolved:
        m = re.search(r"_cut(\d+)", os.path.basename(rf))
        if not m:
            sys.exit(f"cannot find _cutXX in {rf}")
        tag = m.group(1)
        mm = {int(r["row"]): r for r in meta if r["cut"] == tag}
        res = {int(r["id"]): r for r in csv.DictReader(open(rf))}
        cut_boards = read_boards(f"{a.prefix}_cut{tag}.txt")
        n = int(round(len(cut_boards[0]) ** 0.5)) if cut_boards else 0
        o = p = q = 0.0
        k = sh = eq = lo = bad = 0
        for row, r in res.items():
            if r.get("valid", "1") != "1" or row not in mm or r.get("solution") is None:
                continue
            try:  # count a re-solve only if it actually solves its cut state
                path_states(cut_boards[row], n, r["solution"])
            except ValueError:
                bad += 1
                continue
            orig, nl, new = int(mm[row]["orig_remaining"]), float(mm[row]["net_pred"]), len(r["solution"])
            k += 1
            o += orig
            p += nl
            q += new
            sh += new < orig
            eq += new == orig
            lo += new > orig
        if bad:
            print(f"  {os.path.basename(rf)}: {bad} rows marked valid did not solve their cut state; not counted")
        if k:
            saved = f"{100 * (o - q) / o:6.1f}%" if o else "    n/a"  # a cut at the goal has nothing to save
            print(f"{tag:>4} {os.path.basename(rf)[-28:]:>28} {k:>3}/{len(mm):<3} {o / k:9.1f} {p / k:7.1f} {q / k:9.1f} "
                  f"{saved} {sh:>6}/{eq}/{lo}")
    print("saved = how much shorter the wider beam finishes the same cut state than our original solution did.\n"
          "Large savings at a cut -> the search lost the moves after it; near zero (with re-solved >> net) -> the\n"
          "net misjudged the state we had already reached.")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("profile")
    p.add_argument("model")
    p.add_argument("boards")
    p.add_argument("solutions")
    p = sp.add_parser("cut")
    p.add_argument("boards")
    p.add_argument("solutions")
    p.add_argument("out")
    p.add_argument("--model")
    p.add_argument("--fracs", default="0.4,0.6,0.8")
    p = sp.add_parser("report")
    p.add_argument("prefix")
    p.add_argument("resolved", nargs="+")
    a = ap.parse_args()
    {"profile": cmd_profile, "cut": cmd_cut, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
