# sliding-solver — large sliding-puzzle solver workbench

Goal: near-optimal single-tile-move (STM) solutions for uniformly random 6x6–10x10 boards, measured honestly
against ground truth where it exists and against the strongest available reference where it doesn't.

In short: like DeepCubeA, a neural network estimates which positions are closer to solved and a search follows it.
Unlike DeepCubeA, it is one small convolutional network (~150k parameters) for every board size, trained to *rank*
positions rather than predict exact distances, and the search is a wide GPU beam search rather than weighted A*.
Being small, the network scores positions fast, so the same time buys a much wider beam.

## Results

Final, report-only evaluation (no tuning or model selection on these boards). Every solution, ours and the
references', is replayed before it is counted. moves/MD = solution length divided by Manhattan distance
(lower is better).

| Method | 5x5 (250 boards) | 6x6 (262) | 7x7 (270) | 8x8 (232) | 10x10 (50) |
|---|---|---|---|---|---|
| DeepCubeA (published solutions) | 1.343 | 1.298 | 1.308 | 1.290 | none available |
| **Ours: one network (v28_joint), beam width 4000** | **1.349** (+0.5%), 0.5 s/board | **1.308** (+0.8%), 1.1 s/board | **1.295** (-1.0%), 2.7 s/board | **1.287** (-0.3%), 5.1 s/board | **1.280**, 16 s/board |
| Ours: v28_joint, beam width 16000 | | | | 1.276 (-1.1%), 20 s/board | |
| Ours: previous network (v23d), beam width 4000 / 16000 | 1.350 (+0.5%), 0.5 s/board | 1.311 (+1.0%), 1.1 s/board | 1.298 (-0.7%), 2.7 s/board | 1.290 (-0.03%), 5.1 s/board / 1.279 (-0.85%), 20 s/board | 1.288, 16 s/board |
| Ours: v22f2, beam width 4000 / 16000 | 1.351 (+0.6%), 0.5 s/board | 1.313 (+1.2%), 1.1 s/board | 1.302 (-0.4%), 2.7 s/board | 1.293 (+0.2%), 5.1 s/board / 1.282 (-0.7%), 20 s/board | 1.295, 16 s/board |
| Ours: 64-channel network (v15a), beam width 4000 / 16000 | 1.351 (+0.6%), 1.2 s/board | 1.312 (+1.1%), 2.7 s/board | 1.313 (+0.4%), 6.8 s/board | 1.293 (+0.2%), 12 s/board / 1.282 (-0.6%), 47 s/board | 1.309, 39 s/board |
| DeepCubeA's network in our beam, width 4000 | 1.343 (+0.03%), 1.8 s/board | 1.303 (+0.4%), 4.0 s/board | 1.322 (+1.1%), 8.3 s/board | | no 10x10 model |
| Daanbe's 8x8 DeepCubeA network in our beam, width 1000 / 4000 | | | | 1.291 (+0.03%), 13 s/board / 1.278 (-0.9%), 49 s/board | no 10x10 model |
| Classical beam baseline, width 10000 | | | | | 1.583 (49/50 solved) |
| Ours: earlier network (v10), beam width 4000, for reference | 1.355 (+0.9%) | 1.323 (+1.9%) | 1.337 (+2.3%) | 1.354 (+5.0%) | 1.385 |

* 5x5-8x8: the held-out quarter of dph's public DeepCubeA solve sheet (see External reference data);
  percentages are total moves vs DeepCubeA's published solutions on the same boards. Every run solved every board,
  except the classical baseline on one 10x10 board.
* v28_joint (Dec 16 2026) is shorter than v23d at every size at equal width and time: by 0.02% / 0.18% / 0.23% / 0.26%
  (5x5-8x8), 0.61% at 10x10 and 0.29% at 8x8 width 16000. v23d was shorter than v22f2 by 0.11% / 0.19% / 0.31% / 0.19%,
  0.49% at 10x10. v22f2 had the same length as v15a at 5x5-8x8 width 4000 (+0.05% / +0.07% / -0.80% / -0.03%) and was 1.1%
  shorter at 10x10, at about 0.4x the time per board (32 instead of 64 channels). v15a was shorter than v10 at every size:
  by 0.3% / 0.8% / 1.8% / 4.5% (5x5-8x8) and 5.5% at 10x10.
* 8x8: v28_joint at width 4000 is 0.29% shorter than DeepCubeA's published solutions (shorter on 122 of 232) and 0.32%
  shorter than Daanbe's network in our beam at width 1000, in 40% of its time (5.1 vs 12.6 s/board); at width 16000 it is
  1.13% shorter than DeepCubeA's published solutions (shorter on 181 of 232) and 0.21% shorter than Daanbe's width 4000
  (20 vs 49 s/board).
* 7x7: v28_joint is 0.95% shorter than DeepCubeA's published solutions (shorter on 167 of 270) and 2.0% shorter than
  DeepCubeA's own 7x7 network in our beam; at 5x5 / 6x6 it is 0.45% / 0.42% longer than that network.
* 10x10: 50 fresh report-only boards. Ours is 19.1% shorter than the classical beam baseline on every one of the 49
  boards both solved, and solves the 50th.
* DeepCubeA networks inside our layered beam match the published solutions at 5x5 (DeepCubeA's 5x5 network) and 8x8
  (Daanbe's, width 1000) and come within 0.4% / 1.1% at 6x6 / 7x7; DeepCubeA's own weighted A* took ~45-60 s per 6x6/7x7 board on the same machine at batch
  size 4000 (dev-board timing).
* Our network learned in part from DeepCubeA's networks (distilling their ordering at 4x4-8x8, see How it works), and
  its training positions include DeepCubeA's published solutions from the training split, never the test split.
* Timings: one AMD Radeon RX 9070 XT, PyTorch (ROCm) on Windows, our beam batching several boards at once.
  Full numbers: `EXPERIMENTS.md` items 7 (v10), 15 (v15a), 26 (v22f2), 29 (v23d) and 37 (v28_joint). These boards were run
  once per network; v28_joint was chosen on dev boards only (item 34), before these runs.
* The browser solver (`web/`) now runs v28_joint (item 36).
* Faster search (item 38): on this PC (RX 9070 XT) the default search is now v28_joint's scores with a small move head
  that picks which children the network scores (prefilter 1.2), plus tuned GPU kernels. On 120 new dev boards per size it
  gives 0.38% shorter solutions than the plain beam at W=1000 in 0.91x the time (0.36% shorter at W=2500, 0.95x). Time is
  summed over sizes: 5x5-8x8 are slower, 9x9-10x10 faster. Tuned kernels are per machine, so its solutions are reproducible
  on this PC only. The report-only numbers above are the plain beam's.
* Same solutions, less time (item 40): the default search now finds exactly the same solutions in 0.68x the time
  (fewer CPU-GPU waits per layer).
* Our own scrambles (not used for any choice): best so far 476 moves on the 9x9 scramble (first v23d at width 64000; five
  later runs tie it) and 3,989 summed over the five 10x10 scrambles: best per board over every run, 796 / 771 / 828 / 774 /
  820 (fast search at width 128000 (item 39); prefilter 1 at 128000; plain v28_joint at 128000; prefilter 1 at 128000; fast
  search on the transposed twin at 128000). Items 35, 39 and 41.

## Current results (dev boards)

These are the latest networks on the development boards used for all selection, so they are **not** the
report-only numbers above (those are for v15a, v22f2, v23d and v28_joint, which were selected on these boards; their dev results are in
`EXPERIMENTS.md` items 14, 23, 27 and 34). Every solution replayed; moves/MD, single network, `--amp --blend 0`.

| Network, beam width | 8x8 (60 boards) | 9x9 (30) | 10x10 (10) |
|---|---|---|---|
| v10, W=1000 | 1.384 | 1.398 | 1.402 |
| **v12b**, W=1000 | **1.324** (-4.3%, shorter on 59/60) | **1.324** (-5.3%, 29/30) | **1.355** (-3.4%, 8/10) |
| v10, W=4000 | 1.356 | | 1.391 |
| **v12b**, W=4000 (12 s/board at 8x8) | **1.307** (-3.6%, 57/60) | | **1.329** (-4.5%, 10/10) |
| Daanbe's 8x8 DeepCubeA network in our beam, W=1000 / W=4000 | 1.296 / 1.284 (13 / 49 s/board) | no 9x9 model | no 10x10 model |

* v12b learned 8x8 from Daanbe's 8x8 DeepCubeA network instead of from an ensemble of our earlier nets, plus
  "whole-layer" comparisons (see How it works). No network is trained on 9x9 boards; v12b transfers to them.
* At 8x8 v12b is 2.2% / 1.8% longer than Daanbe's network at the same beam width, at about a quarter of the time per
  board; at about equal time (v12b W=4000 vs Daanbe's net W=1000) it is 0.85% longer.
* Daanbe's network inside our beam, on 40 boards from the *training* split of the DeepCubeA sheet (chosen because they
  have published solutions): 0.04% longer than the published solutions at W=1000 (equal on 28 of 40), 1.03% shorter
  at W=4000 (32 of 40), 1.70% shorter at W=16000 (shorter on 37 of 40, 3.2 min/board). On the test split: see Results.

## How it works

1. **Search**: a GPU layered beam search (`train/beam_gpu.py`). Each layer keeps the best W positions per board
   by network score, with exact (board, hash) deduplication, a K-move backward "endings" table, and replay of every
   solution. A board's result never depends on which other boards share its batch.
2. **Network**: fully convolutional, size-independent: it predicts Manhattan distance plus a learned per-cell
   "excess" (`train/model.py`), so one set of weights runs on any board size.
3. **Training signal** (`train/train.py`), in the order it was learned:
   * Solution-path labels (exact 4x4 optima, DeepCubeA's paths, our own paths). On top of them, one round of training
     on the positions our own beam visits (re-solving them with a wider beam) took a 3-net ensemble at 8x8 from 1.52
     to 1.40 moves/MD (dev boards, W=1000).
   * A 2x2 test (our net / DeepCubeA's net x our beam / DeepCubeA's A*) showed the gap was the network, not the search.
   * **Ordering-only distillation**: training our net to order two-move neighbourhoods the way DeepCubeA's
     network does (first 6x6/7x7, later 4x4-7x7), with no value labels at all, beat every label-trained single net
     it was compared with (by 2.2-3.9% at 6x6-8x8), and the ordering transferred to 8x8, which it never saw.
   * **Ensemble distillation**: an ensemble of differently trained nets (scale-free mean) beats each of its members
     at 8x8 and both same-family 3-net ensembles at 8x8/10x10; one student trained to order like that ensemble (v10) matches it at 8x8 at about
     a sixth of the cost, and the saved compute goes into beam width (v10 at W=4000 beats the ensemble at W=1000).
   * **A native 8x8 teacher** (v12a): Daanbe's 8x8 DeepCubeA network, loaded from its released weights
     (`beam_gpu.py --model dca:FILE.pt`, `train.py --teacher-file`), replaces our own ensemble as the 8x8 teacher:
     3.4% shorter at 8x8.
   * **Whole-layer comparisons** (v12b, `train/layers.py`): the two-move ordering loss only ever compares positions a
     few moves apart, but a beam ranks a whole layer of positions from different parts of the search. Samples of
     real beam layers (our beam's and the teacher's, side by side), ranked by the teacher, add another 0.6-0.9% at
     8x8 and about 2% at 10x10, a size they do not contain.
4. Full experiment log, including every negative result, with numbers: `EXPERIMENTS.md` (plan items 3-15).

What did not help, or helped little (all measured on dev boards, details in `EXPERIMENTS.md`): 4x network capacity
(1-3% shorter than single seeds, within the seed spread; a 3-net ensemble at equal time did better); a Bellman
consistency loss; copying DeepCubeA's values (they overestimate uniform boards); same-depth ranking pairs
(learned, but did not change search; from a few hundred of our own wide-beam solutions they were memorised and
broke 8x8); 1-2 move lookahead scoring (width is better at equal cost); polishing short windows (exact windows up
to 100 moves save 0.1-0.3% on network solutions); averaging the network over a board and its transposed twin (width
is better at equal cost); a second, finer round of whole-layer comparisons (memorised; 2.5% worse at 8x8, 6-9% at
9x9/10x10).

## Layout

| Path | What |
|---|---|
| `src/core.hpp` | Board, moves, solvability, seeded uniform random boards, Manhattan distance, admissible linear conflict, solution verifier |
| `src/test_core.cpp` | Exhaustive 3x3 check (181,440 states, God's number 31, MD+LC never exceeds true distance), parity and parsing tests |
| `src/gen_sets.cpp` | How `data/uniform_NxN.txt` were generated (board i of size n uses seed `n*1000003+i`); output depends on the standard library, so the checked-in files are canonical |
| `src/pdb4.hpp`, `src/opt4.cpp` | Exact 4x4 solver: IDA* + additive 6-6-3 pattern databases, maxed with the transposed board (library + CLI) |
| `src/gen_data.cpp` | Training data: exact labels from optimal 4x4 solves, upper-bound labels from solution paths, fresh portable random boards |
| `src/beam_baseline.cpp` | Layered beam search baseline (see header comment for exact scoring) |
| `src/polish.cpp` | Shortens solutions by exact IDA* re-solving of windows s_i -> s_j (MD+LC to an arbitrary target), node budget per window |
| `train/gpu_check.py` | PyTorch GPU smoke test and small-CNN throughput benchmark |
| `train/make_data.sh`, `train/check_data.py` | Build the v0 training set; check every file replays as legal paths with consistent labels |
| `train/fetch_dca.py` | Downloads, replays and splits dph's public DeepCubeA solves (5x5–8x8) into train / held-out test |
| `train/dca_convert.py` | Converts output of dph's DeepCubeA fork (run outside this repo) to our CSV, replaying every solution |
| `train/best_of.py` | Keeps the shortest valid solution per board across solution files |
| `train/compare.py` | Board-by-board comparison of two solution files (or against known optimal lengths); replays both |
| `train/make_data_v1.sh` | v1 data: DeepCubeA train paths + fresh 10x10 baseline/polish paths |
| `train/model.py`, `train/train.py`, `train/data.py` | Excess-field network (fully convolutional, size-independent inputs) and its training/evaluation: label losses, teacher distillation (`--teacher`, `--teacher-ens`, `--teacher-mode order`), ranking and consistency losses |
| `train/beam_gpu.py` | GPU layered beam search: batched boards, network or ensemble scoring (`--agg mean/max/ucb/smean`), width schedule, lookahead scorer, DeepCubeA's network via `dca:` |
| `train/xsearch.py` | Cross-test: our net in DeepCubeA's weighted A* (needs a local checkout of dph's fork; DeepCubeA's net in our beam is `beam_gpu.py --model dca:`); builds a DeepCubeA network of any size from a released `model_state_dict.pt` without running the release's code |
| `train/onpolicy.py`, `train/endgame_check.py` | On-policy training paths (cut our solutions, re-solve, keep the best) and the cut/profile diagnostics behind them |
| `train/rank_check.py`, `train/rank_pairs.py` | Would a better solver's position survive our beam? Same-depth ranking pairs |
| `train/layers.py` | Whole-layer comparison sets from real beam layers (one or two beams, any teacher), agreement reports, and beam "lifetimes" (how long each kept position's line survives) |
| `train/views.py` | Transposed twins of a board file, and mapping their solutions back (replayed on the originals) |
| `train/test_*.py` | Regression tests (two independent code reviews' failing inputs, beam options, consistency/teacher code) |
| `summarize.py` | Re-verifies every solution in Python and writes `results/summary.md` |
| `data/korf50_5x5.txt` | Korf & Felner's 50 random 24-puzzle instances (optimal lengths in `korf50_5x5_optimal.csv`), converted to our goal convention |
| `results/` | CSVs with every solution string, logs, summary |

## Conventions

* Goal: tiles `1..n²-1` row-major, blank bottom-right. Boards are written `1 2 3/4 5 6/7 8 0`.
* Move letters are the direction the **tile** moves (`U D L R`), one letter = one STM move.
* Korf's instances use a blank-top-left goal; they are converted by a 180° rotation with tile
  `v -> n²-v`, which preserves optimal length.
* The files in `data/` **are** the benchmark: do not regenerate them. `gen_sets` uses
  `std::uniform_int_distribution`, whose output differs between standard libraries, so rerunning it
  on another compiler gives different boards. Check your copy with `cd data && sha256sum -c SHA256SUMS`.

## Build and run

Linux / WSL / MSYS2 (needs g++ with OpenMP):

```bash
mkdir -p bin results
(cd data && sha256sum -c SHA256SUMS)                            # data/ is canonical; never regenerate it
g++ -O3 -march=native -std=c++17 src/test_core.cpp -o bin/test_core && ./bin/test_core
g++ -O3 -march=native -std=c++17 src/gen_sets.cpp -o bin/gen_sets      # reference only; don't write over data/
g++ -O3 -march=native -std=c++17 src/opt4.cpp -o bin/opt4
g++ -O3 -march=native -std=c++17 -fopenmp src/beam_baseline.cpp -o bin/beam_baseline
g++ -O3 -march=native -std=c++17 -fopenmp src/polish.cpp -o bin/polish

./bin/opt4 data/uniform_4x4.txt results/opt_4x4.csv pdb          # builds PDBs once (~30 s)
./bin/beam_baseline data/uniform_8x8.txt results/beam_W1e4_8x8.csv 10000 14
BEAM_CHECK=1 ./bin/beam_baseline data/uniform_8x8.txt /dev/null      # incremental-scoring self-test
./bin/polish data/uniform_6x6.txt results/beam_W1e4_6x6.csv results/polish_6x6.csv 30 3000000 12,20,28,36,44,60,80,100
python3 summarize.py
```

Or `cmake -B build && cmake --build build`.

To regenerate everything in `results/`: `./run_beam.sh`, then `./run_polish.sh`. Both take the
binaries from `./bin` unless `BIN` says otherwise, so with a CMake build (e.g. from Git Bash on
Windows) run `BIN=build/Release ./run_beam.sh` and `BIN=build/Release ./run_polish.sh`. Set
`PYTHON` if `python3` isn't the right interpreter (e.g. `PYTHON=.venv/Scripts/python`).

`beam_baseline <boards> <out.csv> [W=10000] [K=14] [first=0] [count=all]`: W is beam width, K the
depth of the backward "endings" table.

## Learned heuristic

The network predicts distance-to-solved as Manhattan distance plus a learned per-cell "excess" field.
Inputs are each tile's goal offset, the blank, and wall distances clipped at 4, so one set of weights
runs on any board size. Training mixes exact 4x4 labels (positions on optimal solutions) with
upper-bound labels from polished 6x6/8x8 solutions (overshooting a known solution length is penalised
fully, undershooting lightly). The Korf-Felner 5x5 boards are never trained on and serve as the
transfer test.

The first version (v0):

```bash
BIN=build/Release ./train/make_data.sh          # ~5M exact 4x4 positions + 6x6/8x8 paths (defaults; see script)
python train/check_data.py train/data/*.bin
python train/train.py --exact train/data/exact4.bin --upper train/data/path_6x6.bin train/data/path_8x8.bin \
    --steps 60000 --out train/models/v0.pt
```

The current network (v28_joint) is an ordering-only student: DeepCubeA's networks teach 4x4-7x7, Daanbe's 8x8
DeepCubeA network teaches 8x8 (plus whole-layer comparisons and beam-lifetime sets), and an ensemble of earlier nets
teaches 10x10. It is v16s (v15a's recipe at 32 channels) after two short updates that add positions our own wide beam
ranked low but kept alive (EXPERIMENTS.md items 23 and 27; the second also at 5x5-7x7); v28_joint is the average of three
further 4,000-step updates of v23d, then 4,000 more steps (item 34). The exact commands for every version are in `EXPERIMENTS.md`; training needs the earlier nets, a local checkout of dph's
DeepCubeA fork and Daanbe's released 8x8 weights. Solving with it, at any size:

```bash
python train/beam_gpu.py boards.txt out.csv --model train/models/v28_joint.pt --amp --blend 0 --W 4000
```

The default search on our PC (item 43) uses v28_joint with its move head (`train/models/v28h.pt`, not committed) as a
prefilter. It gets one width per board size, fitted to the plain beam's time at W=1000 / W=2500:

```bash
python train/beam_gpu.py boards.txt out.csv --model train/models/v28h.pt --amp --blend 0 --K 12 \
    --prefilter 1.2 --proxy head --tuned --chunk 4096 --W 2850
```

| Budget | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
|---|---|---|---|---|---|---|
| plain W=1000 | 1150 | 1650 | 2450 | 2600 | 3000 | 2850 |
| plain W=2500 | 3000 | 4100 | 5900 | 6300 | 7300 | 7150 |

On 120 new dev boards per size this gives 0.52% shorter solutions than the plain beam at W=1000 (0.49% at W=2500) in
0.95x / 0.97x the time, and shorter solutions at every size. The tuned kernels (`--tuned`) are per machine.

Training data and models are not committed (`train/data/`, `train/models/` are gitignored).

## Correctness checks in place

* 3x3 exhaustive BFS reproduces 181,440 states and God's number 31.
* `opt4` reproduces Korf's published optimal lengths (57, 55, 59 for his instances 1–3) and every
  solution is replayed; MD+LC is checked never to exceed the optimum.
* Beam incremental scoring matches full recomputation on 20,000-move random walks (4x4, 6x6, 10x10).
* Every solution is replayed in C++ and again in Python before it is counted.
* Beam results are bit-identical across g++ and MSVC: each beam layer is sorted by score, then by
  state hash, so no step depends on standard-library tie-breaking. Checked on the 4x4 set (identical
  solution strings).
* `data/SHA256SUMS` pins the benchmark files.
* `gen_data exact4` reproduces the known mean optimal 4x4 length (52.58 over 2,000 fresh boards) and
  `train/check_data.py` replays every stored path (legal adjacent moves, labels counting down to a solved
  board, no label below MD); a corrupted label is caught.
* New random boards use `random_board_portable` (identical on every compiler); the benchmark sets keep
  their original generator.
* Board sets have fixed roles: training seeds, dev seeds (all selection), and report-only sets (DeepCubeA's held-out
  test split, Korf-50, the 10x10 report set) that are never used to tune or select anything.
* The GPU beam was independently code-reviewed twice (OpenAI Codex); every concrete finding was fixed and its failing
  input added as a regression test (`train/test_review.py`, `train/test_review2.py`).

## External reference data

`train/fetch_dca.py` downloads a public Google Sheet linked from dph's YouTube playlist "Sliding puzzle
AI solves": about 1,000 uniformly random boards per size from 5x5 to 8x8, each solved by DeepCubeA
(Agostinelli et al.) trained for 8x8 by Daanbe. Measured moves/MD: 1.342 (5x5), 1.302 (6x6),
1.310 (7x7), 1.293 (8x8). Every solution is replayed. A quarter of each size is held out as a
head-to-head test set and never used for training. The data is not redistributed in this repo.

## Credits

* Beam baseline: scoring and search structure adapted from daanbe's sliding-puzzle solver (JS port: https://github.com/dphdmn/daanbotjs).
* DeepCubeA solve data: shared by dph (YouTube playlist "Sliding puzzle AI solves"); solver by
  Agostinelli et al. (github.com/forestagostinelli/DeepCubeA), 8x8 model trained by Daanbe.
* Daanbe's 8x8 DeepCubeA network (released weights, linked from dph's openslidy README; used with his permission) serves as the
  8x8 teacher and as a reference inside our beam. Its weights are loaded from a local copy; they are not redistributed here.
* DeepCubeA fork used as an external labeler: dph's sliding-puzzle fork (https://github.com/dphdmn/DeepCubeA, MIT);
  models by Agostinelli et al. Run outside this repo; its code and model weights are not redistributed here.
* Korf/Felner 50 instances: R. E. Korf and A. Felner, "Disjoint pattern database heuristics",
  Artificial Intelligence 134 (2002); list taken from `fuzxxl/24puzzle` (`doc/korf.txt`).

## License

MIT, see [LICENSE](LICENSE).
