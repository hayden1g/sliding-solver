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


## Current state (Dec 13 2026)
- Best net: **v15a** (v14b + lifetime layer sets at 5x5-8x8; one seed): shorter than v12b and v14b on every dev set at
  W=1000; vs v12b -0.2% (5x5), -0.4% (6x6), -1.2% (7x7), -1.1% (8x8), -1.0% (9x9), -1.7% (10x10). Dev moves/MD, W=1000:
  v15a 1.328 / 1.319 / 1.329 / 1.310 / 1.311 / 1.323 (5x5 ... 10x10). Its W=4000 runs exist only at 6x6-8x8 (8x8: 1.297, level
  with Daanbe's net at equal time). v14b = v12b + lifetime sets at 9x9/10x10; v15b (a second round of those) added nothing
  measurable. Run-to-run noise is up to about 0.5% at one size.
- Dec 12-13: v16s (v15a at 32 channels, item 17; ~2.2x faster, shorter at equal time) is the browser net (item 18) and stays the
  base. Rollout-outcome labels failed three times: v17 layer sets (item 19) memorised, +2.3/+3.0/+3.7% at 8x8/9x9/10x10; v18 frozen-trunk
  head correction (item 20, Codex design) -0.05% pooled at 8-10, pilot gate not passed; v19 last-block update on fresh v16s rollouts
  (item 22, Codex design) barely moved the net (margins ~1% RMS), -0.01% pooled, pilot gate not passed. v20a (item 21: + wide-beam violation sets
  wl_8x8-10x10, positions a W=4000 beam ranks below 1000 yet keeps alive 32+ layers) -0.33% pooled at 8-10 (-0.70% at 10x10),
  learned not memorised, but missed the -0.40% pilot gate: v16s stays.
- Recipe: ordering-only distillation (`--label-weight 0 --teacher-mode order`): DeepCubeA nets teach 4x4-7x7
  (`--teacher dca:FORK`), Daanbe's 8x8 DeepCubeA net teaches 8x8 (`--teacher-file 8=...`, weights outside the repo),
  the v9/v3 6-net ensemble teaches 10x10; plus same-layer sets (`train/layers.py`, `--layers`): `lay_8x8` (two beams,
  Daanbe-labelled) and lifetime sets (labels from how long a position's line survives in our own beam).
  Exact commands: `train/data/v12_train.sh`, `v14_train.sh`, `v15_train.sh` (local).
- Report-only numbers are in README.md: v15a (item 15, Dec 11-12 2026; at 8x8 W=4000 +0.20% vs DeepCubeA's published
  solutions, +0.16% vs Daanbe's net at about equal time), v10 (item 7). Those boards are used up: never tune or select on them.
- Lessons: width beats lookahead, symmetry views and ensembles at equal cost; the net, not the search, is the
  bottleneck; fine-grained ranking data gets memorised (v11, v13 lay2), coarse pairs with random subsets do not (v14b, v15a);
  held-out layer agreement alone does not predict search quality; select only on dev-board search.

## Experiment log
Everything else (status history, plan items 1-15 with every result table) is in **`EXPERIMENTS.md`**. Read the relevant
item there before designing or interpreting an experiment. Record each new experiment as the next numbered item at the
end of `EXPERIMENTS.md` (not here), and keep this file short (Claude Code loads it into every session).
