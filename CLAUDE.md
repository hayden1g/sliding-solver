# CLAUDE.md — sliding-solver

Project: a solver for large sliding puzzles (6x6–10x10) that gets as close to optimal as possible,
in single-tile moves (STM). Owner: Hayden (competitive speedslider). C++ for search, Python/PyTorch
for the learned heuristic.

Machine-specific setup (GPU, driver, install commands, local paths) lives in `CLAUDE.local.md`,
which is gitignored and loaded after this file when present.

Codex is used for independent code reviews and narrow side jobs (one `codex/<topic>` branch and PR
each), following `AGENTS.md`.

## Rules that matter
- **Never report a move count that hasn't been replayed.** Every solution goes through
  `sp::verify` (C++) and `summarize.py` (Python) before it counts. Report solved/attempted too.
- Benchmarks use the fixed sets in `data/` only (`uniform_NxN.txt`, seed `n*1000003+i`;
  `korf50_5x5.txt` with known optimal lengths). The checked-in files ARE the benchmark: never
  regenerate or reorder them (`gen_sets` output depends on the standard library's
  `uniform_int_distribution`). Verify with `cd data && sha256sum -c SHA256SUMS`.
- Metrics: mean moves, moves/MD (ratio of sums), median ratio, solved count, sec/board, and
  excess over optimal where known (4x4 via `opt4`, Korf-50 for 5x5).
- Conventions: goal = tiles 1..n²-1 row-major, blank bottom-right; boards written `1 2 3/4 5 6/7 8 0`;
  move letters = direction the TILE moves (U D L R).
- Any incremental update (heuristic, hash) needs a random-walk check against full recomputation
  (see `BEAM_CHECK` in `beam_baseline.cpp`).
- Results must be identical across compilers: no step may depend on standard-library tie-breaking
  (the beam layer is fully sorted by score, then hash).

## Build
- Linux/WSL/MSYS2: commands in README.md (`g++ -O3 -march=native -std=c++17 [-fopenmp]`).
- Windows (MSVC): `cmake -B build && cmake --build build --config Release` -> binaries in
  `build\Release\`. Code avoids GCC-only builtins and POSIX calls so MSVC works.
- GPU: training code uses PyTorch device `"cuda"` (ROCm builds expose AMD GPUs the same way).
  Smoke test and throughput benchmark: `python train/gpu_check.py`.


## Current state (Dec 10 2026)
- Best nets: **v12b** (best at 5x5-8x8) and **v14b** (v12b + lifetime layer sets at 9x9/10x10; 1.3-1.4% shorter than
  v12b at 10x10, -0.86% at 9x9 W=1000, unchanged at 8x8, +0.4% at 6x6/7x7; one seed). Dev moves/MD, W=1000: v12b 1.324
  (8x8), 1.324 (9x9), 1.345 (10x10, 30 boards); v14b 1.321 / 1.313 / 1.328.
- Recipe: ordering-only distillation (`--label-weight 0 --teacher-mode order`): DeepCubeA nets teach 4x4-7x7
  (`--teacher dca:FORK`), Daanbe's 8x8 DeepCubeA net teaches 8x8 (`--teacher-file 8=...`, weights outside the repo),
  the v9/v3 6-net ensemble teaches 10x10; plus same-layer sets (`train/layers.py`, `--layers`): `lay_8x8` (two beams,
  Daanbe-labelled) and lifetime sets (labels from how long a position's line survives in our own beam).
  Exact commands: `train/data/v12_train.sh`, `v14_train.sh` (local).
- Report-only numbers (v10, item 7) are in README.md; the report-only evaluation has not been rerun for v12b/v14b.
- Lessons: width beats lookahead, symmetry views and ensembles at equal cost; the net, not the search, is the
  bottleneck; fine-grained ranking data gets memorised (v11, v13 lay2), coarse pairs with random subsets do not (v14b);
  held-out layer agreement alone does not predict search quality; select only on dev-board search.

## Experiment log
Everything else (status history, plan items 1-13 with every result table) is in **`EXPERIMENTS.md`**. Read the relevant
item there before designing or interpreting an experiment. Record each new experiment as the next numbered item at the
end of `EXPERIMENTS.md` (not here), and keep this file short (Claude Code loads it into every session).
