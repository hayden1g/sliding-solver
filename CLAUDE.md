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


## Current state (Dec 18 2026)
- Best net: **v28_joint** (item 34, Dec 16; Astra's design): the elementwise mean M of v24_self, v24_flip and v25m (three
  4,000-step updates of v23d), then 4,000 steps (seed 280) of v23d's recipe plus self / flip / standard / wide round-3 files at
  5/16, 5/16, 5/16, 1/16 (`train/v28_dev.py`). Full gate on fresh dev boards vs v23d: -0.31% mean of sizes at W=1000 (-0.40 to
  -0.22; -0.15 / -0.16 / -0.40 / -0.37 / -0.30 / -0.49% at 5x5 ... 10x10), -0.21% at W=2500, equal time. The gain is the average:
  M alone was -0.25% vs v23d in the pilot and level with v28_joint (-0.01%); continuing M on the old recipe alone hurt (+0.12%).
  One seed. web/ runs v28_joint since Dec 16 (item 36); README report-only numbers are v28_joint (item 37).
- Default search on this PC: **v32** (item 43, Dec 18), ADOPTED: v29's command (below) at one width per size, fitted to
  the plain beam's time: in place of W=1000 1150 / 1650 / 2450 / 2600 / 3000 / 2850, in place of W=2500 3000 / 4100 / 5900 /
  6300 / 7300 / 7150 (5x5 ... 10x10). Confirm on 120 fresh dev boards per size vs v28_joint plain: -0.515% mean of sizes at
  W=1000 (-0.59 to -0.44), 0.948x time; -0.488% at W=2500 (-0.55 to -0.42), 0.971x; every size shorter, every size's time
  <= 1.02x. `beam_gpu.py --warmup` keeps the ~7 s kernel loading out of timed boards. Future gates use v32 as their reference
  only when a job says so.
- v30 (item 40, Dec 17-18; merged by job 027): exact speed-ups (no `.nonzero()` per chunk, fewer syncs per layer), the same
  solutions in 0.68x the time (`v30_speed.py check`). `train/v24_test.py` is flaky on this PC (clock rounding, item 40).
  Scrambles (item 41): 10x10 best per board sums to 3,989; 9x9 476.
- v29 (item 38, Dec 16), ADOPTED then, superseded by v32's widths. It is v28_joint plus its move head v28h (`train/models/v28h.pt`,
  local) as prefilter at A=1.2, with tuned MIOpen kernels and chunk 4096:
  `beam_gpu.py --model train/models/v28h.pt --amp --blend 0 --K 12 --prefilter 1.2 --proxy head --tuned --chunk 4096`.
  It ran at W=1750 in place of 1000 and W=4400 in place of 2500.
  - Full gate on fresh dev boards vs v28_joint plain (FAST, chunk 16384): -0.378% mean of sizes at W=1000 (-0.45 to -0.31), 0.905x
    time; -0.357% at W=2500, 0.946x. Every size shorter.
  - Equal time holds only in the sum over sizes: 5x5-8x8 take 1.1-1.8x the time, 9x9/10x10 0.8-0.87x.
  - Tuned kernels (`train/data/miopen_tuned/`) are per machine, so solutions are reproducible on this PC only. web/ and README
    are unchanged.
- v31 (item 42, Dec 18; Astra's design): distilling the mean of the two orientations (sym), with copy / plain controls, NOT
  ADOPTED. Pilot at W=1750 vs v28h, mean of sizes: sym -0.064% (-0.14 to +0.01; rule -0.20%), copy -0.010%, plain +0.003%,
  0.99x time. Sym cut reversals 34.6 -> 31.9% at 10x10, but search barely moved; 8-10 pooled -0.16% vs both controls
  (report only).
- v27 (item 33, Dec 16): a move head on frozen v23d (`model.QNet`, `train/v27_head.py`; R2 .85 of the net's own child-minus-
  parent change) as the beam's prefilter (`--prefilter A --proxy head`): score only the best ceil(A x W) children, spend the
  saving on width. NOT ADOPTED, by 0.007 points: A=1.2 at 1.45x width vs v23d's plain beam on fresh boards -0.243% mean of
  sizes at W=1000 (rule -0.25%; interval -0.32 to -0.16), -0.260% at W=2500, every size shorter, 0.78x / 0.82x time. Full stage
  rule: a board either side leaves unsolved is dropped from both (v23d W=1000 left one 10x10 board). Probe: MIOPEN_FIND_MODE=
  FAST is 11-18% slower than NORMAL on a fixed shape; untried in a beam. v28_joint would need its own head.
- Previous best: **v23d** (item 27, Dec 14): v22f2 + 4,000 steps of the same recipe (`train/data/v23_train.sh`, local) with v22f2's own
  W=4000 violation sets `wl2_8x8/9x9/10x10@0.5`, first-round sets at 5x5-7x7 `wls_*@1`, the old wl files at 0.5. Full gate on fresh dev
  boards vs v22f2: -0.35% mean of sizes at W=1000 and at W=2500 (W=1000: -0.28 / -0.35 / -0.60 / -0.26 / -0.22 / -0.38% at 5x5 ...
  10x10), 0.99x time; matched control (more of the same) level. Small sets helped 6x6/7x7, own-beam sets helped 8-10. One seed.
  web/ runs v23d since Dec 14 (item 28); README report-only numbers are v23d (item 29).
- v25 (item 30, Dec 15): a third violation round on v23d, NOT ADOPTED. Three matched 4,000-step updates: one more standard W=4000
  round (v25a), a W=16000 teacher with elite lifetimes (v25w; 3.6x the violations per layer, 40% outside a W=4000 beam), both at half
  dose (v25m). Pilot vs v23d, mean of sizes: -0.09 / -0.06 / -0.13% (rule -0.15%); v25w vs v25a +0.03%. Each round is worth about a
  third of the one before (-0.96, -0.35, ~-0.13%). The net is 95-97% of search time (prof_beam.py).
- v24 (item 31, Dec 15; Astra's design): mining v23d's own beam across the transpose, NOT ADOPTED (pilot: v24 -0.04% vs v23d;
  re-mining at the student's cutoff +0.17% vs transposed copies, which were level with plain round-3 data). A plain 4,000-step
  update alone gave -0.09% vs v23d there, so item 30 (no control) may partly be extra steps. Report only: its round-3 controls
  v24_self / v24_flip were -0.20% / -0.21% vs v23d (intervals below zero) but could not advance by design.
- v26 (item 32, Dec 15): full gate for v24_flip (chosen from item 31's report-only pilot lines), NOT ADOPTED. Fresh boards vs
  v23d: -0.175% mean of sizes at W=1000 (interval -0.27 to -0.09; rule -0.20%), -0.154% at W=2500, every size shorter, 1.00x time.
- Before that: **v22f2** (item 23, Dec 13-14): v16s + 4,000 steps of its own recipe (`train/v22_ft.py --init v16s.pt --steps 4000
  --lr 2e-4`) with the wide-beam violation sets `wl_8x8/9x9/10x10.npz@1` added (positions v16s's W=4000 beam ranks below 1000 yet
  keeps alive 32+ layers). Passed the predeclared full gate on fresh dev boards: vs v16s -0.96% pooled at 8-10, W=1000 (-0.55 / -0.56 /
  -1.45% at 8x8 / 9x9 / 10x10; 7x7 -0.48%, 5x5/6x6 flat), -0.82% at W=2500, equal time; a matched control update (wl weight 0) is level
  with v16s, so the gain is the violation loss. Dev moves/MD, W=1000 (120 boards): 1.354 / 1.322 / 1.321 / 1.305 / 1.303 / 1.310
  (5x5 ... 10x10). One seed; command `train/data/v22_train.sh v22f2` (local). web/ ran v22f2 on Dec 14 (item 25).
- Before: v16s (v15a at 32 channels, item 17; ~2.2x faster than v15a, shorter at equal time) is the browser net (item 18). v15a is
  the 64-channel predecessor (item 14). Rollout-outcome labels failed three times (items 19, 20, 22). v20a (item 21, violation sets
  trained from scratch) missed its 60-board pilot at -0.33% but gave -0.75% on item 23's 100-board pilot: 60 boards are too few.
  v21 (item 24, Astra's design: a long-vs-short lifetime bonus on a v20a update) missed its pilot: level with v20a and with a plain
  continuation (+0.04% / +0.08%), so a finer bonus on the same sets adds nothing; v20a vs v16s there -0.52%.
  Run-to-run noise is up to about 0.5% at one size.
- Recipe: ordering-only distillation (`--label-weight 0 --teacher-mode order`): DeepCubeA nets teach 4x4-7x7
  (`--teacher dca:FORK`), Daanbe's 8x8 DeepCubeA net teaches 8x8 (`--teacher-file 8=...`, weights outside the repo),
  the v9/v3 6-net ensemble teaches 10x10; plus same-layer sets (`train/layers.py`, `--layers`): `lay_8x8` (two beams,
  Daanbe-labelled) and lifetime sets (labels from how long a position's line survives in our own beam).
  Exact commands: `train/data/v12_train.sh`, `v14_train.sh`, `v15_train.sh` (local).
- Report-only numbers are in README.md: v28_joint (item 37, Dec 16 2026; W=4000 vs DeepCubeA's published solutions +0.48 / +0.79 /
  -0.95 / -0.29% at 5x5-8x8, -1.13% at 8x8 W=16000; vs v23d -0.02 / -0.18 / -0.23 / -0.26%, -0.61% on report_10x10, -0.29% at 8x8
  W=16000, equal time), v23d (item 29, Dec 15 2026; W=4000 vs DeepCubeA's published solutions +0.50 / +0.98 /
  -0.73 / -0.03% at 5x5-8x8, -0.85% at 8x8 W=16000; vs v22f2 -0.11 / -0.19 / -0.31 / -0.19%, -0.49% on report_10x10, equal time),
  v22f2 (item 26; vs v15a equal at 5x5/6x6/8x8, -0.80% at 7x7, -1.11% at 10x10, at 0.4x the time), v15a (item 15), v10 (item 7). Those boards are used up: never tune or select on them.
- Lessons: width beats lookahead, symmetry views and ensembles at equal cost; the net, not the search, is the
  bottleneck; fine-grained ranking data gets memorised (v11, v13 lay2), coarse pairs with random subsets do not (v14b, v15a);
  held-out layer agreement alone does not predict search quality; select only on dev-board search.

## Experiment log
Everything else (status history, plan items 1-15 with every result table) is in **`EXPERIMENTS.md`**. Read the relevant
item there before designing or interpreting an experiment. Record each new experiment as the next numbered item at the
end of `EXPERIMENTS.md` (not here), and keep this file short (Claude Code loads it into every session).
