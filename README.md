# sliding-solver

Near-optimal single-tile-move (STM) solutions for large sliding puzzles (5x5 to 10x10 and beyond), measured honestly
against ground truth where it exists and against the strongest available reference where it doesn't.

Like DeepCubeA, a neural network estimates how far each position is from solved and a search follows it. Unlike
DeepCubeA, it is **one small convolutional network (~150k parameters) for every board size**, trained to *rank*
positions rather than predict exact distances, and the search is a **wide GPU beam search** rather than weighted A*.
The network is small, so it scores positions fast, and the same time buys a much wider beam.

## Results

Report-only boards (never used to tune or select anything); every solution, ours and the references', is replayed
before it is counted. moves/MD = solution length / Manhattan distance (lower is better). Percentages are total moves
against DeepCubeA's published solutions on the same boards.

| Method | 5x5 (250 boards) | 6x6 (262) | 7x7 (270) | 8x8 (232) | 10x10 (50) |
|---|---|---|---|---|---|
| DeepCubeA (published solutions) | 1.343 | 1.298 | 1.308 | 1.290 | none available |
| **Ours (v28_joint), beam width 4000** | **1.349** (+0.5%), 0.5 s | **1.308** (+0.8%), 1.1 s | **1.295** (-1.0%), 2.7 s | **1.287** (-0.3%), 5.1 s | **1.280**, 16 s |
| Ours (v28_joint), beam width 16000 | | | | **1.276** (-1.1%), 20 s | |
| Ours: default search (v28h, prefilter, per-size widths), same time as width 4000 | **1.349** (+0.5%), 0.5 s | **1.306** (+0.6%), 1.0 s | **1.290** (-1.4%), 2.6 s | **1.279** (-0.8%), 4.9 s; same time as width 16000: **1.270** (-1.5%), 19 s | **1.272**, 16 s |
| DeepCubeA's network in our beam, width 4000 | 1.343 (+0.0%), 1.8 s | 1.303 (+0.4%), 4.0 s | 1.322 (+1.1%), 8.3 s | | no model |
| Daanbe's 8x8 DeepCubeA network in our beam, width 1000 / 4000 | | | | 1.291 (+0.0%), 13 s / 1.278 (-0.9%), 49 s | no model |
| Classical beam baseline, width 10000 | | | | | 1.583 (49/50 solved) |

Times are per board on one AMD Radeon RX 9070 XT (PyTorch, ROCm, Windows), several boards per batch.

* **5x5-8x8:** the held-out quarter of dph's public DeepCubeA solve sheet (see External reference data). At 8x8,
  width 16000 is shorter than DeepCubeA's published solution on 181 of 232 boards.
* **10x10:** 50 fresh boards; 19.1% shorter than the classical baseline on every board both solved.
* The default search row: the default search below, with widths 4,800 / 6,550 / 9,450 / 10,100 / 11,450 (40,300 for
  8x8 at width 16000's time), took 0.91-0.99x the plain rows' time (EXPERIMENTS.md item 46). The other "Ours" rows use
  the plain beam.
* Default search, 30 random 10x10 boards: W=128000 gives 1.255 moves/MD (95% interval 1.247-1.264), about 3 min/board
  (item 44).
* Progress, same boards and width: v10 → v28_joint went from 1.354 to 1.287 at 8x8 and 1.385 to 1.280 at 10x10.
  Every version, with its numbers and every negative result: [`EXPERIMENTS.md`](EXPERIMENTS.md).

**Own scrambles** (not used for any choice; best per board over all runs): five 10x10 scrambles **3,989** moves in
total (796 / 771 / 828 / 774 / 820), one 9x9 scramble **476**. EXPERIMENTS.md items 35, 39 and 41.

## Usage

The default search (EXPERIMENTS.md item 43): v28_joint with its move head (`v28h.pt`) as a prefilter, tuned GPU kernels,
and one beam width per board size, fitted to the plain beam's time:

```bash
python train/beam_gpu.py boards.txt out.csv --model train/models/v28h.pt --amp --blend 0 --K 12 \
    --prefilter 1.2 --proxy head --tuned --chunk 4096 --W 2850
```

| Time budget | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
|---|---|---|---|---|---|---|
| = plain beam at W=1000 | 1150 | 1650 | 2450 | 2600 | 3000 | 2850 |
| = plain beam at W=2500 | 3000 | 4100 | 5900 | 6300 | 7300 | 7150 |

On 120 new dev boards per size this is 0.52% / 0.49% shorter than the plain beam in the same time, and shorter at every
size (most at 7x7-10x10). `--tuned` lets MIOpen pick kernels for this machine, so exact solutions are reproducible on the
same PC only. The plain beam, on any machine:

```bash
python train/beam_gpu.py boards.txt out.csv --model train/models/v28_joint.pt --amp --blend 0 --W 4000
```

Boards are one per line, rows separated by `/`. Training data and models are not committed (`train/data/`,
`train/models/` are gitignored). A browser version of the solver is in `web/` (not deployed).

## How it works

1. **Network** (`train/model.py`): fully convolutional; predicts Manhattan distance plus a learned per-cell "excess",
   so one set of weights runs on any board size. A small **move head** reads the network's features around the blank
   and predicts how each of the four moves changes the score, at almost no cost.
2. **Search** (`train/beam_gpu.py`): a layered GPU beam. Each layer expands every kept position, removes duplicates
   and recent repeats, checks a 12-move backward "endings" table for finished solutions, lets the move head pick the
   best 1.2 x W children per board, scores those with the network, and keeps the best W. A board's result never depends
   on which other boards share its batch.
3. **Training** (`train/train.py`, `train/layers.py`), in the order it was learned:
   * **Ordering-only distillation:** the network learns to *order* positions the way strong teachers do, with no
     distance labels: DeepCubeA's networks at 4x4-7x7, Daanbe's 8x8 network at 8x8, an ensemble of our earlier
     networks at 10x10. It transfers to sizes it never saw.
   * **Whole-layer comparisons:** samples of real beam layers ranked by the teacher, since a beam compares positions
     far apart in the search, not just neighbours.
   * **Its own mistakes:** positions our wide beam kept alive but ranked low ("lifetimes" and violations).
   * **Weight averaging:** v28_joint is the average of three such updates, plus a short final round (item 34).
4. **Testing:** every change is judged on fresh dev boards against bars fixed before the run, at equal search time,
   first in a pilot and then a larger confirmation. Report-only sets are run once per adopted network.

Tried and not kept, with numbers in EXPERIMENTS.md: bigger networks (shorter at equal width, longer at equal time), Bellman consistency, copying
DeepCubeA's values, same-depth ranking pairs, lookahead scoring, window polishing, averaging a board with its
transposed twin (at search time or in training), outcome-label training, and several search-side variants.

## Layout

| Path | What |
|---|---|
| `src/` | C++: board core and tests, exact 4x4 solver (`opt4`), data generator (`gen_data`), classical beam baseline, window polisher |
| `train/model.py`, `train/train.py`, `train/data.py` | The network, its move head, and training (labels, distillation, ranking losses) |
| `train/beam_gpu.py` | The GPU beam search |
| `train/layers.py` | Whole-layer comparison sets and beam lifetimes |
| `train/v*_dev.py` | The dev-board gate of each experiment (its docstring is its rule) |
| `train/v30_speed.py`, `train/prof_fast.py` | Exact-solution speed check and per-part profiler of the search |
| `train/views.py`, `train/compare.py`, `train/best_of.py` | Transposed twins, board-by-board comparison, best-of-runs |
| `train/fetch_dca.py`, `train/dca_convert.py`, `train/xsearch.py` | DeepCubeA reference data and cross-tests |
| `train/test_*.py` | Regression tests |
| `web/` | Browser solver (ONNX) |
| `data/` | The benchmark board sets (canonical; see Conventions) and Korf's 50 5x5 instances |
| `summarize.py`, `results/` | Re-verification of every solution, and the solution files |

## Conventions

* Goal: tiles `1..n²-1` row-major, blank bottom-right. Boards are written `1 2 3/4 5 6/7 8 0`.
* Move letters are the direction the **tile** moves (`U D L R`); one letter = one STM move.
* Korf's instances use a blank-top-left goal; they are converted by a 180° rotation with tile `v -> n²-v`.
* The files in `data/` **are** the benchmark: do not regenerate them (`gen_sets` output differs between standard
  libraries). Check your copy with `cd data && sha256sum -c SHA256SUMS`.

## Build

C++ (g++ with OpenMP, or `cmake -B build && cmake --build build`):

```bash
mkdir -p bin && (cd data && sha256sum -c SHA256SUMS)
g++ -O3 -march=native -std=c++17 src/test_core.cpp -o bin/test_core && ./bin/test_core
g++ -O3 -march=native -std=c++17 src/opt4.cpp -o bin/opt4
g++ -O3 -march=native -std=c++17 -fopenmp src/beam_baseline.cpp -o bin/beam_baseline
g++ -O3 -march=native -std=c++17 -fopenmp src/polish.cpp -o bin/polish
```

The jobs here use the CMake build (`build/Release/gen_data.exe` and friends on Windows).

Python: PyTorch (CUDA or ROCm) and NumPy; `python train/gpu_check.py` checks the GPU.

## Correctness checks

* Every solution is replayed in C++ and again in Python before it is counted.
* The 3x3 exhaustive search reproduces 181,440 states and God's number 31; `opt4` reproduces Korf's published optimal
  4x4 lengths; MD+LC is checked never to exceed the optimum.
* Board sets have fixed roles: training seeds, dev seeds (all selection), report-only sets (DeepCubeA's held-out
  split, Korf-50, the 10x10 report set). `data/SHA256SUMS` pins the benchmark files.
* Search speed-ups must reproduce every solution letter for letter on a fixed set of 360 boards (`train/v30_speed.py`).
* The GPU beam was independently code-reviewed twice (OpenAI Codex); every finding was fixed and added as a regression
  test (`train/test_review.py`, `train/test_review2.py`).

## External reference data

`train/fetch_dca.py` downloads a public Google Sheet linked from dph's YouTube playlist "Sliding puzzle AI solves":
about 1,000 uniformly random boards per size from 5x5 to 8x8, each solved by DeepCubeA (Agostinelli et al.) trained for
8x8 by Daanbe. Every solution is replayed. A quarter of each size is held out as the test set above and never used for
training. The data is not redistributed in this repo.

## Credits

* Beam baseline: scoring and search structure adapted from daanbe's sliding-puzzle solver (JS port:
  https://github.com/dphdmn/daanbotjs).
* DeepCubeA solve data: shared by dph (YouTube playlist "Sliding puzzle AI solves"); solver by Agostinelli et al.
  (github.com/forestagostinelli/DeepCubeA), 8x8 model trained by Daanbe.
* Daanbe's 8x8 DeepCubeA network (released weights, linked from dph's openslidy README; used with his permission) serves
  as the 8x8 teacher and as a reference inside our beam. Its weights are loaded from a local copy and not redistributed.
* DeepCubeA fork used as an external labeler: dph's sliding-puzzle fork (https://github.com/dphdmn/DeepCubeA, MIT);
  models by Agostinelli et al. Run outside this repo; its code and weights are not redistributed here.
* The move head's idea of reading the children's values off the parent follows Q* search (Agostinelli et al., 2021).
* Korf/Felner 50 instances: R. E. Korf and A. Felner, "Disjoint pattern database heuristics", Artificial Intelligence
  134 (2002); list taken from `fuzxxl/24puzzle` (`doc/korf.txt`).

## License

MIT, see [LICENSE](LICENSE).
