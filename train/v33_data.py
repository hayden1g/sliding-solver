"""v33 data: a fourth round of lifetime sets from v28_joint's own wide beam, and real outcomes for positions of them.

    python train/v33_data.py build   KIND N --device cuda     fresh boards and `layers.py build` (item 27's flags)
    python train/v33_data.py rollout KIND N --device cuda     outcomes of a few positions per record, for a fixed time

KIND is train (boards from seed prefix 86) or ref (prefix 87, the referee: never trained on).
build    `gen_data boards N COUNT PREFIX * 10^11 + N * 10^9`, then item 27's command with v28_joint:
         `layers.py build ... --amp --blend 0 --W 4000 --teacher life --life 64 --life-scale 8 --every 8 --m 128
         --narrow 1000 --long 32` -> wl4_NxN.npz (train) or refsrc_NxN.npz (ref): records of 128 positions of one layer
         of one board (64 from the best 1000, up to 32 violations, the rest from below the cutoff).
rollout  an outcome is the length of the solution a narrow search finds from a position: a real, replayed upper bound
         on its distance. Records are taken in a fixed random order; P positions of each (a fixed random choice) are
         solved by the search we use (v28h, `--prefilter 1.2 --proxy head`, tuned kernels, chunk 4096, K=12) at W=128,
         in batches, until the size's minutes are used or MOST records are done. Fewer than LEAST records: stop.
         train: P=8, at most 8,000 records -> out4_NxN.npz; ref: P=16, at most 400 -> refo_NxN.npz.
         Files are in the layer-set format (train.py --layers): t = outcome in moves, UNSOLVED (9999) where the search
         found no solution within 3 x MD + 50 layers; life, rank and stratum of the source are kept.
Boards with id % 10 == 1 are held out by train.py, as for every layer file. Run from the repo root.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path("train/data/v33")
MODELS = Path("train/models")
SIZES = tuple(range(5, 11))
PREFIX = {"train": 86, "ref": 87}
BOARDS = {"train": {5: 300, 6: 200, 7: 150, 8: 100, 9: 90, 10: 80},
          "ref": {5: 60, 6: 50, 7: 40, 8: 36, 9: 30, 10: 30}}
BUILD = ["--amp", "--blend", "0", "--W", "4000", "--teacher", "life", "--life", "64", "--life-scale", "8", "--every", "8",
         "--m", "128", "--narrow", "1000", "--long", "32"]
BEAM, ROLLER, WIDTH, ALPHA, CHUNK, K = "v28_joint", "v28h", 128, 1.2, 4096, 12
ROLL = {"train": dict(sub=8, most=8000, least=400, minutes={5: 15, 6: 20, 7: 25, 8: 35, 9: 40, 10: 45}),
        "ref": dict(sub=16, most=400, least=100, minutes={5: 5, 6: 6, 7: 8, 8: 10, 9: 12, 10: 14})}
PER_BATCH = 800        # rollouts per search batch (about 120k network positions per layer at W=128)
UNSOLVED = 9999.0


def boards_file(kind, n):
    return ROOT / f"{kind}_boards_{n}.txt"


def layer_file(kind, n):
    return ROOT / (f"wl4_{n}x{n}.npz" if kind == "train" else f"refsrc_{n}x{n}.npz")


def outcome_file(kind, n):
    return ROOT / (f"out4_{n}x{n}.npz" if kind == "train" else f"refo_{n}x{n}.npz")


def seed(kind, n):
    return PREFIX[kind] * 10**11 + n * 10**9


def read_boards(path):
    return [tuple(int(v) for v in line.replace("/", " ").split()) for line in Path(path).read_text().splitlines()
            if line.strip()]


def build(kind, n, generator, device, run=subprocess.run):
    ROOT.mkdir(parents=True, exist_ok=True)
    f, count = boards_file(kind, n), BOARDS[kind][n]
    run([str(generator), "boards", str(n), str(count), str(seed(kind, n)), str(f)], check=True)
    rows = read_boards(f)
    if len(rows) != count or len(set(rows)) != count or any(len(r) != n * n for r in rows):
        sys.exit(f"Bad board list {f}")
    for other in PREFIX:
        o = boards_file(other, n)
        if other != kind and o.exists() and set(rows).intersection(read_boards(o)):
            sys.exit(f"{kind} shares a board with {other} at {n}x{n}")
    run([sys.executable, "-B", "-u", "train/layers.py", "build", str(f), str(layer_file(kind, n)), "--model",
         str(MODELS / f"{BEAM}.pt"), *BUILD, "--device", device], check=True)


def choose(records, positions, kind, n, sub, most):
    """The fixed random order of the records and the P positions of each (sorted): the same for every run."""
    rng = np.random.default_rng(seed(kind, n) + 33)
    order = rng.permutation(records)[:most]
    cols = np.stack([np.sort(rng.choice(positions, sub, replace=False)) for _ in order])
    return order, cols


def rollouts(cells, kind, n, solve, sub, most, minutes, clock=time.monotonic, per_batch=PER_BATCH, log=print):
    """solve(list of boards) -> list of outcome lengths (None = unsolved). Returns (record ids, columns, t) of the
    records finished before the time ran out; a batch that has started is finished."""
    R, M, _ = cells.shape
    order, cols = choose(R, M, kind, n, sub, most)
    step = max(1, per_batch // sub)
    t = np.full((len(order), sub), np.nan, dtype=np.float32)
    start, done = clock(), 0
    while done < len(order) and clock() - start < minutes * 60:
        k = slice(done, min(len(order), done + step))
        flat = cells[order[k, None], cols[k]].reshape(-1, cells.shape[2])
        got = solve(flat.tolist())
        if len(got) != len(flat):
            raise ValueError("the search returned a different number of boards")
        t[k] = np.array([UNSOLVED if x is None else x for x in got], dtype=np.float32).reshape(-1, sub)
        done = k.stop
        log(f"  {n}x{n} {kind}: {done:,} / {len(order):,} records, {(clock() - start) / (done * sub) * 1000:.0f} ms "
            f"per rollout", flush=True)
    return order[:done], cols[:done], t[:done]


def searcher(n, device):
    """The search we use, at W=128: v28h with its move head as the prefilter. Returns solve(boards)."""
    import torch
    import beam_gpu as bg
    import model
    net = model.load(str(MODELS / f"{ROLLER}.pt"), device)
    S = bg.Searcher(n, device, [net], "net", K, amp=str(device) != "cpu", blend=0.0, chunk=CHUNK)
    S.prefilter, S.proxy = ALPHA, "head"

    def solve(boards):
        caps = [int(3 * bg.manhattan(b, n) + 50) for b in boards]
        with torch.no_grad():
            sols = S.solve_batch(boards, WIDTH, caps)
        out = []
        for b, s in zip(boards, sols):
            if s is not None and not bg.replay(b, n, s):
                raise ValueError("a rollout solution does not replay")
            out.append(None if s is None else len(s))
        return out
    return solve


def save(kind, n, z, rec, cols, t, seconds):
    pick = lambda x: x[rec[:, None], cols]  # noqa: E731
    by = np.argsort(rec, kind="stable")
    extra = {k: pick(z[k])[by] for k in ("life", "rank", "stratum") if k in z and len(z[k]) == len(z["cells"])}
    np.savez_compressed(outcome_file(kind, n), cells=pick(z["cells"])[by], t=t[by], solved=(t < UNSOLVED)[by],
                        board=z["board"][rec][by], depth=z["depth"][rec][by], record=rec[by].astype(np.int32),
                        n=np.int32(n), m=np.int32(t.shape[1]), W=np.int32(WIDTH), model=ROLLER, kind="rollout",
                        source=layer_file(kind, n).name, seconds=np.float32(seconds), **extra)


def rollout(kind, n, device):
    spec = ROLL[kind]
    with np.load(layer_file(kind, n)) as f:
        z = {k: f[k] for k in ("cells", "board", "depth", "n", "life", "rank", "stratum") if k in f.files}
    if int(z["n"]) != n or z["cells"].ndim != 3 or z["cells"].shape[1] < spec["sub"]:
        sys.exit(f"Bad layer file {layer_file(kind, n)}")
    t0 = time.monotonic()
    rec, cols, t = rollouts(z["cells"], kind, n, searcher(n, device), spec["sub"], spec["most"], spec["minutes"][n])
    if len(rec) < spec["least"]:
        sys.exit(f"Only {len(rec)} records in {spec['minutes'][n]} minutes at {n}x{n} ({kind}); at least "
                 f"{spec['least']} are needed. Stop.")
    save(kind, n, z, rec, cols, t, time.monotonic() - t0)
    ok = t < UNSOLVED
    sd = np.array([row[m].std() for row, m in zip(t, ok) if m.sum() > 1])
    print(f"{n}x{n} {kind}: {len(rec):,} records x {t.shape[1]} from {len(set(z['board'][rec].tolist()))} boards, "
          f"{int(ok.sum()):,} / {ok.size:,} solved; outcome mean {t[ok].mean():.1f} moves, sd within a record "
          f"{sd.mean():.2f}; {(time.monotonic() - t0) / 60:.1f} min -> {outcome_file(kind, n)}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "rollout"])
    ap.add_argument("kind", choices=list(PREFIX))
    ap.add_argument("n", type=int, choices=SIZES)
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--device", required=True)
    a = ap.parse_args(argv)
    if a.stage == "build":
        build(a.kind, a.n, a.generator, a.device)
    else:
        if os.environ.get("SLIDING_TUNED") != "1":
            sys.exit("Set SLIDING_TUNED=1 (the search we use runs with tuned kernels). Stop.")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        rollout(a.kind, a.n, a.device)


if __name__ == "__main__":
    main()
