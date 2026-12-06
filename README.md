# sliding-solver — large sliding-puzzle solver workbench

Goal: near-optimal single-tile-move (STM) solutions for 6x6–10x10, measured honestly against
ground truth where it exists and against lower bounds where it doesn't.

This is step 1 of the plan: a verified core, fixed benchmark sets, an exact 4x4 solver, 5x5 ground
truth, and a strong classical beam-search baseline to beat.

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
| `train/model.py`, `train/train.py`, `train/data.py` | Excess-field network (fully convolutional, size-independent inputs) and its training/evaluation |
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

## Learned heuristic (v0)

The network predicts distance-to-solved as Manhattan distance plus a learned per-cell "excess" field.
Inputs are each tile's goal offset, the blank, and wall distances clipped at 4, so one set of weights
runs on any board size. Training mixes exact 4x4 labels (positions on optimal solutions) with
upper-bound labels from polished 6x6/8x8 solutions (overshooting a known solution length is penalised
fully, undershooting lightly). The Korf-Felner 5x5 boards are never trained on and serve as the
transfer test.

```bash
BIN=build/Release ./train/make_data.sh          # ~5M exact 4x4 positions + 6x6/8x8 paths (defaults; see script)
python train/check_data.py train/data/*.bin
python train/train.py --exact train/data/exact4.bin --upper train/data/path_6x6.bin train/data/path_8x8.bin \
    --steps 60000 --out train/models/v0.pt
```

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
* DeepCubeA fork used as an external labeler: dph's sliding-puzzle fork (https://github.com/dphdmn/DeepCubeA, MIT);
  models by Agostinelli et al. Run outside this repo; its code and model weights are not redistributed here.
* Korf/Felner 50 instances: R. E. Korf and A. Felner, "Disjoint pattern database heuristics",
  Artificial Intelligence 134 (2002); list taken from `fuzxxl/24puzzle` (`doc/korf.txt`).

## License

MIT, see [LICENSE](LICENSE).
