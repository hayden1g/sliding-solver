"""Optional CPU-only v24 feasibility probe on the repository's browser export.

Use twelve 6x6 starts for small-width restarts, or eight 5x5 starts at W=4000
for sampling and pair counts. Neither can authorize training or satisfy a gate.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort
import torch

import beam_gpu as bg
import compare
from model import features
import v24_data as data


class Browser(bg.Searcher):
    def __init__(self, n):
        path = Path("web/model.onnx")
        if hashlib.sha256(path.read_bytes()).hexdigest() != "30fbd254cc85a58c66f3aab8c75d3ea80b5ac16bcc7a0ceea376ece7ce9ce812":
            raise ValueError("expected item 28 browser export")
        super().__init__(n, "cpu", K=12)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def estimate(self, cells, groups=None):
        x, md = features(cells, self.n)
        y = self.session.run(None, {"x": x.numpy()})[0]
        return md + torch.from_numpy(y)


def wide_probe(search, boards, generator):
    """At the actual cutoff, count X's representation among records and pair votes."""
    search.keep_links, search.record_top, search.record_every = True, data.WIDTH, data.EVERY
    data.verified(search, boards, data.WIDTH, generator)
    counts = []
    votes = {v: np.zeros(3, dtype=np.int64) for v in data.VIEWS}
    for b, d, c, t, life, order in data.frontiers(search, data.WIDTH, data.CUT, data.M):
        x, top, _, lost = data.groups(life, order)
        counts.append((top[:data.CUT].sum(), (life[data.CUT:] >= data.LONG).sum(), lost.sum(), x.sum()))
        for view, row in data.pick(b, d, c, t, life, order):
            chosen = x[row["native_rank"]]
            y = row["life"]
            better = y[:, None] > y[None, :] + 16
            votes[view] += (chosen.sum(), better[chosen].sum(), better.sum())
    print(f"{len(boards)}/8 verified, {len(counts)} layers, overlap/native/twin/X totals {np.sum(counts, axis=0)}")
    for view, (k, pos, total) in votes.items():
        print(f"{view}: {k/len(counts):.2f} X per record, X preferred in {pos}/{total} ({pos/total:.2%}) pairs")


def probe(generator, wide):
    torch.set_num_threads(2)
    n, count = (5, 8) if wide else (6, 12)
    with tempfile.TemporaryDirectory(prefix="v24_probe_") as folder:
        path = Path(folder) / f"v24_cpu_{n}.txt"
        subprocess.run([generator, "boards", str(n), str(count), str(56 * 10**11 + n * 10**9), path], check=True)
        boards = compare.read_boards(path)
    search = Browser(n)
    if wide:
        return wide_probe(search, boards, generator)
    search.keep_links, search.record_top, search.record_every = True, 384, 8
    data.verified(search, boards, 384, generator)
    rows, counts = [[] for _ in boards], []
    rng = np.random.default_rng(240)
    for b, d, c, t, life, order in data.frontiers(search, 384, 96, 128):
        if len(c) != 384:
            continue
        x, top, short, lost = data.groups(life, order, 96)
        counts.append((top[:96].sum(), (life[96:] >= 32).sum(), lost.sum(), x.sum()))
        if min(x.sum(), short.sum()) >= 3:
            rows[b].append(t[[rng.choice(np.flatnonzero(mask), 3, replace=False) for mask in (x, top, short)]])
    sums = np.sum(counts, axis=0)
    print(f"{len(boards)}/12 verified, {len(counts)} full layers, overlap/native/twin/X totals {sums}", flush=True)
    chosen = [np.array(r)[rng.choice(len(r), 3, replace=False)] for r in rows if len(r) >= 3]
    flat = np.asarray(chosen).reshape(-1, 36)
    search.keep_links, search.record_top = False, 0
    y, _ = data.verified(search, flat.tolist(), 32, generator)
    means = y.reshape(len(chosen), 3, 3, 3).mean(axis=(1, 3))
    delta = means[:, :1] - means[:, 1:]
    print(f"{len(y)}/{len(flat)} verified, {len(chosen)} starts, X - [top, short] "
          f"{delta.mean(0)}, SE {delta.std(0, ddof=1)/np.sqrt(len(delta))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generator", type=Path, default=Path("build/Release/gen_data.exe"))
    ap.add_argument("--wide", action="store_true", help="5x5 W=4000 sampling check only")
    args = ap.parse_args()
    probe(args.generator, args.wide)
