"""v28 cached layer sets and exclusion of prior training and dev starts."""
from pathlib import Path
import re

import numpy as np

import compare
import v24_data
import v24_dev
from v19_dev import exclude

DATA = Path("train/data")
OWN = {DATA / "v28" / stage / f"dev_{n}.txt"
       for stage in ("pilot", "full") for n in range(5, 11)}


def board_files():
    """Include nested jobs and old cut lists. Filter protected names before opening."""
    files = []
    for root in (DATA, Path("train/ext")):
        for p in root.rglob("*.txt"):
            name = p.relative_to(root).as_posix().lower()
            if (p in OWN or p.is_symlink() or not p.is_file()
                    or re.search(r"korf|report|(?:^|[._/-])test|benchmark|solution", name)
                    or name.startswith("queue/") or name.endswith((".out.txt", ".log.txt"))):
                continue
            files.append(p)
    return sorted(files)


def prior_starts():
    # Includes the original TRAIN-export vs SPD1 checks. Only board rows count
    # in the extra lists, some of which contain other text.
    seen = v24_dev.prior_starts()
    for path in board_files():
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if re.fullmatch(r"[0-9/\s]+", line):
                    row = tuple(map(int, line.replace("/", " ").split()))
                    if len(row) in (25, 36, 49, 64, 81, 100):
                        seen.add(row)
    return seen


def sources(n):
    tag = "wls2" if n < 8 else "wl3"
    return (v24_data.archive("self", n), v24_data.archive("flip", n),
            DATA / f"{tag}_{n}x{n}.npz", DATA / f"we_{n}x{n}.npz")


def source_starts(n):
    return (v24_data.starts("train", n),
            *(DATA / f"{p.stem.split('_')[0]}_boards_{n}x{n}.txt" for p in sources(n)[2:]))


# Items 31 and 30, rows ordered by size 5..10, columns v24 (both views), standard, elite.
RECORDS = ((4893, 1957, 1197), (7037, 2809, 1770), (9233, 3696, 1846),
           (9632, 4833, 1425), (12430, 7107, 1761), (15004, 9986, 1978))
STANDARD = (240, 160, 120, 100, 100, 100)
ELITE = (150, 100, 60, 30, 25, 20)


def _check(z, path, n, count, rows, view=None, elite=False):
    width = 16000 if elite else 4000
    meta = dict(n=n, m=128, W=width, W2=0, model2="", teacher="life", blend=0, agg="mean",
                narrow=1000, long=32, life_cap=64, life_scale=8, every=8)
    meta.update({"view": view} if view else {"elite": int(elite)})
    if (Path(str(z["model"])).name != "v23d.pt"
            or any(z[k].item() != value for k, value in meta.items())):
        raise ValueError(f"unexpected teacher or settings in {path}")

    # Read the NPY header directly, even inside a compressed archive. Avoid
    # unpacking all the cell tensors in the supervisor before each resume.
    with z.zip.open("cells.npy") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError(f"unexpected cells format in {path}")
        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != (rows, 128, n*n) or dtype != np.uint8:
            raise ValueError(f"bad cell layout in {path}")
    board, depth, rank, life = (z[k] for k in ("board", "depth", "rank", "life"))
    if (any(x.dtype != np.int32 for x in (board, depth, rank))
            or board.shape != (rows,) or not np.array_equal(np.unique(board), np.arange(count))
            or depth.shape != board.shape or (depth <= 0).any() or (depth % 8).any()
            or len(set(zip(board, depth))) != rows
            or rank.shape != (rows, 128) or (rank < 0).any() or (rank >= width).any()
            or life.shape != rank.shape or life.dtype != np.int16 or (life < 0).any() or (life > 64).any()
            or not np.array_equal(z["t"], -life.astype(np.float32) / 8)):
        raise ValueError(f"bad layer records in {path}")
    if view:
        if not np.array_equal(z["native_rank"], rank):
            raise ValueError(f"re-mined ranks in {path}")
        return board, depth, rank, life
    if not np.array_equal(life, z["life_elite" if elite else "life_all"]):
        raise ValueError(f"wrong lifetime labels in {path}")


def validate():
    """Check original source counts, file identities and record alignment without training."""
    seen = set()
    for n, count in v24_data.COUNTS.items():
        i = n - 5
        rows, standard, elite = RECORDS[i]
        a, b, c, d = sources(n)
        native, normal, wide = source_starts(n)
        exclude(seen, compare.read_boards(native), n, count)
        with np.load(a) as x, np.load(b) as y:
            left = _check(x, a, n, count, rows, view="self")
            right = _check(y, b, n, count, rows, view="flip")
            if not all(np.array_equal(l, r) for l, r in zip(left, right)):
                raise ValueError(f"v24 views disagree at {n}x{n}")
        for path, boards, starts, size in ((c, normal, STANDARD[i], standard), (d, wide, ELITE[i], elite)):
            exclude(seen, compare.read_boards(boards), n, starts)
            with np.load(path) as z:
                _check(z, path, n, starts, size, elite=path == d)
