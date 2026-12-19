# EXPERIMENTS.md — sliding-solver experiment log

Full record of every experiment, with numbers, including negative results. Moved out of CLAUDE.md on Dec 10 2026
(it had grown past Claude Code's 150k-character limit); item numbers and contents are unchanged. New experiments
are appended here as the next numbered item, in the same format.

## Status (Dec 1 2026)
Baseline = `beam_baseline` (layered beam search, W=10000, K=14 endings table). See `results/summary.md`.
- 4x4: 0.22 moves over optimal on average, optimal on 90/100.
- 5x5 Korf-50: 106.26 vs optimal 100.78 (+5.5).
- moves/MD: 1.41 (5x5), 1.43 (6x6), 1.46 (7x7), 1.50 (8x8), 1.68 (9x9, 50/50 solved; median 1.54,
  one 3325-move runaway), 1.69 (10x10, 47/50; median 1.60). 9x9/10x10 means are dominated by runaways.
- `polish` (exact IDA* windows 12–100, MD+LC bound, 3M nodes/window, 30 s/board) on beam output saves
  0.6 (5x5 Korf-50, excess over optimal 5.48 -> 4.92), 1.3 (6x6), 4.8 (8x8), 66 (10x10, mostly the
  runaway solutions) moves. Polish is wall-clock limited, so its numbers vary slightly between runs
  and machines; beam numbers are exact. Takeaway: beam solutions are already optimal over short windows; the
  remaining excess is long-range, so the lever is better guidance (the network), plus stronger window
  bounds so windows >100 can be searched exactly.

## Plan and experiment log
1. Polishing loop: exact-window version done (`src/polish.cpp`). Still to add: bounded-beam windows
   for long stretches, stronger window bounds (walking distance / learned).
2. Training data: done (`src/gen_data.cpp`, `train/make_data.sh`, `train/check_data.py`). Never train on
   benchmark boards (`data/`); training boards use separate seeds and `random_board_portable`.
3. "Excess field" network v0: done (`train/model.py`, `train/train.py`). GPU run (Dec 2 2026; 598k params,
   60k steps x 1024, 19 min; data = `make_data.sh` defaults: 100k optimal 4x4 boards / 5.36M positions,
   1000 6x6 + 300 8x8 polished solutions): held-out 4x4 MAE 0.785 (MD+LC 4.15), 70% within 1 move.
   Korf-50 5x5 starts (never trained on): best MAE 2.48 at step 4k, final 3.41 with bias +2.0 (mean
   prediction 102.8 vs optimal 100.78; MD+LC MAE 22.6). Held-out 6x6/8x8 positions predicted above a
   known solution length: 37% / 39% at the end (lowest 25% / 29% at step 10k). Transfer to 5x5 degrades
   as training goes on, likely pulled toward the inflated upper-bound labels; `v0.pt` is the final step,
   not the best checkpoint.
   v0b (`--under-weight 0`: upper-bound labels act purely as caps; `--keep-all`, 16 min): held-out 4x4
   MAE 0.735, 72% within 1. 6x6/8x8 over_label 0.000, but only because predictions collapse low:
   held-out start positions predicted 163.5 vs solution length 189.1 (6x6) and 387.7 vs 494.0 (8x8),
   i.e. ~1.18x MD at 8x8. Korf-50 (report-only) MAE 5.25, bias -5.1 (mean 95.6 vs 100.78), worse than
   v0's 3.41 / +2.0. So caps alone give no signal for large boards: the target is between v0 (pulled up
   to inflated labels) and v0b (unconstrained below).
   GPU beam (`train/beam_gpu.py`, net-scored layered beam with a K-move endings table) on DEV boards only
   (`gen_data boards` seeds 3004/3006/3008000000000: 50 4x4, 30 6x6, 20 8x8), W=1000, K=12, vs
   `beam_baseline` at the same W/K. All solutions replayed; "unsolved" = no solution within the 50·n²
   layer cap (never a wrong one).
   | Model | 4x4 (excess over opt) | 6x6 moves/MD | 8x8 solved, moves/MD |
   |---|---|---|---|
   | baseline | +1.04 (29/50 optimal) | 1.498 | 20/20, 1.773 |
   | v0 | +0.00 (50/50 optimal) | 1.386 (28/30 boards shorter) | 19/20, 1.724 (12 of 19 shorter) |
   | v0b | +0.00 | 1.606 | 0/20 |
   | v0b step 4k / 10k / 30k | +0.00 each | 1.638 (29/30 solved) / 1.630 / 1.617 | 2/20 / 0/20 / 4/20 |
   v0 is the best checkpoint on dev: -7.5% moves at 6x6, -3% at 8x8 on the boards it solves, but one 8x8
   board unsolved and one 1179-move runaway (3.5x MD). The v0b family underestimates large boards and the
   beam wanders. Speed: GPU 2.5–3 s/board (4x4, 6x6) and 11 s (8x8), sequential; baseline wall time per
   set is 0.6 / 1.0 / 1.7 s on 16 threads. Needs `MIOPEN_FIND_MODE=FAST` (set by the script): MIOpen's
   default searches kernels for every new batch shape (4–11 s each, ~350 s per 4x4 board).
   beam_gpu v2 (Dec 2 2026; boards batched, fixed-shape net chunks, `--amp`, `--blend`, depth cap
   3·MD+50 with retry at 4W), v0.pt, dev boards only, all solutions replayed:
   - Same search as v1 when uncapped (`--cap-mult 1000 --retry 0`): 6x6 lengths identical on 30/30.
   - Speed, W=1000: 6x6 1.59 s/board (fp32) / 1.10 (amp); 8x8 13.3 / 8.1 incl. retries (v1: 2.5 / 11).
     amp changes results only at noise level (6x6 1.3856 -> 1.3860 moves/MD, 8x8 1.6039 -> 1.5960).
   - Blend (amp), moves/MD for blend 0 / 0.02 / 0.05 / 0.1 / 0.2: 6x6 1.386 / 1.383 / 1.382 / 1.408 / 1.432;
     8x8 1.596 / 1.598 / 1.539 / 1.616 / 1.605 (all solved; 1–3 boards needed the retry). Best: 0.05.
   - Blend 0.05 vs `beam_baseline` W=10000 K=14 (20 8x8, 10 10x10 dev boards):
     | Run | 8x8 solved, moves/MD | 10x10 solved, moves/MD (baseline on same boards) |
     |---|---|---|
     | baseline W=10000 | 20/20, 1.508 (0.8 s/board wall, 16 threads) | 10/10, 1.574 (2.1 s/board wall) |
     | GPU W=1000 | 20/20, 1.539 (7.1 s/board) | 5/10, 1000.6 vs 1017.8 moves (75 s/board) |
     | GPU W=4000 | 20/20, 1.475 (17.8 s/board), shorter on 13/20 | 8/10, 993.0 vs 1014.5 moves (241 s/board) |
     At 8x8, GPU W=4000 beats the W=10000 baseline by 2.2%. At 10x10 (never trained on) its solutions
     are ~2% shorter where it finds one, but 5/10 (W=1000) and 2/10 (W=4000) boards stay unsolved after the
   retry (every attempt runs into the 3·MD+50 cap):
     the net doesn't transfer well enough to steer 10x10 to the endings table.
   Next: 10x10 coverage (train on 10x10 paths, or fall back to the baseline/blend for unsolved boards), a
   small nonzero under-weight and/or lower-bound targets for large boards; select checkpoints on dev only.
4. v1 (done, see results below): DeepCubeA reference data from dph's public sheet (`train/fetch_dca.py`): ~1,000
   uniformly random boards per size 5x5-8x8, all replay-verified; moves/MD 1.342 / 1.302 / 1.310 / 1.293.
   This is the strongest known baseline (the "DeepCubeA CSV" numbers in older notes came from it).
   Split: sheet row % 4 == 0 -> held-out test (report-only, never trained on), rest -> training labels.
   Polishing 6 DeepCubeA 8x8 solutions saved 0 moves: they are already optimal over windows <= 100, so
   the gap to our solver (8x8 dev: 1.475 at W=4000) is global strategy. v1 = v0 setup trained on
   exact 4x4 + DeepCubeA train paths (under-weight 0.5) + fresh 10x10 baseline/polish paths (0.2),
   via `train/make_data_v1.sh` and `train.py --upper file@w`. Evaluate on dev boards, then head-to-head
   on the DeepCubeA test split at equal boards.
   All v1 search numbers below come from `beam_gpu.py` at f1991fe, before the Codex-review fixes
   (batch-independent tie-break by state hash, exact (board, hash) dedup). Re-check after the fixes:
   v1.pt blend 0.05 W=1000 on dev 6x6 gives 1.3992 again, identical lengths on 30/30 boards. The fixed
   `fetch_dca.py` (split by raw sheet row, repeated boards dropped) reproduces train/ext byte for byte.
   The fix that finds validation starts before subsampling does not affect v1's training log: every v1
   upper-bound validation set was under the 20,000 cap, so none was subsampled.
   v1 run (Dec 2-3 2026). Data (`make_data_v1.sh`, 19.8 min: fetch + paths ~0.5 min, 10x10 beam 10.5,
   polish 9.2): DeepCubeA train 750 / 784 / 808 / 695 boards (5x5-8x8; 77k / 138k / 231k / 296k
   positions; 0 invalid rows); 10x10: beam W=10000 solved 285/300 (moves/MD 1.609), polish -> 1.564,
   291k positions. check_data OK on all five files. Training: 100k steps x 1024, exact-share 0.3,
   38.8 min. End of training: held-out 4x4 MAE 0.815 (69% within 1); held-out start positions predicted
   98.4 / 172.6 / 284.2 / 422.5 / 994.6 vs label 101.6 / 174.4 / 288.8 / 425.1 / 1026.7 (5x5-8x8, 10x10),
   over_label 0.30 / 0.40 / 0.34 / 0.30 / 0.32. Korf-50 report-only: MAE 3.39, bias -3.0.
   Dev boards, W=1000, `--amp`, vs v0 blend 0.05 on the same boards (moves/MD over boards both solved):
   | v1 checkpoint, blend | 6x6 moves/MD (v0 1.382) | 8x8 solved, moves/MD, retried | 8x8 vs v0 |
   |---|---|---|---|
   | step 40k, 0 | 1.379 | 19/20, 1.624, 7 | +5.6% |
   | step 40k, 0.05 | 1.390 | 18/20, 1.558, 13 | +1.4% |
   | step 70k, 0 | 1.379 | 17/20, 1.566, 10 | +1.4% |
   | step 70k, 0.05 | 1.419 | 16/20, 1.589, 12 | +3.2% |
   | step 100k, 0 | 1.379 | 18/20, 1.648, 10 | +7.2% |
   | step 100k, 0.05 | 1.399 | 19/20, 1.577, 8 | +2.6% |
   (6x6 blend 0 sums to 5652 moves for all three checkpoints; per-board lengths differ, checked.)
   Every v1 setting is worse than v0 at 8x8 (more unsolved, more retries, longer). Chosen: step 100k
   (`v1.pt`) blend 0.05, the most 8x8 boards solved and shorter than the other 19/20 setting.
   At W=4000: 8x8 20/20, 1.498 (v0 1.475, baseline W=10000 1.508; 34 s/board, 6 retried); 10x10 10/10
   solved (v0 8/10) but 1.773 vs baseline 1.574 (+12.6%, longer on 9/10; 106 s/board). So the 10x10
   paths fixed coverage, not quality.
   Head-to-head (report-only), v1 blend 0.05 W=4000, first 50 boards of the DeepCubeA test split:
   | Size | ours solved, mean, moves/MD | DeepCubeA mean, moves/MD | ours shorter / equal / longer | s/board |
   |---|---|---|---|---|
   | 5x5 | 50/50, 102.12, 1.362 | 100.96, 1.346 | 0 / 31 / 19 | 1.3 |
   | 6x6 | 50/50, 186.44, 1.361 | 177.84, 1.298 | 0 / 2 / 48 | 2.9 |
   | 7x7 | 50/50, 311.24, 1.420 | 285.28, 1.302 | 0 / 0 / 50 | 7.5 |
   | 8x8 | 49/50, 499.22, 1.503 | 429.51, 1.293 | 0 / 0 / 49 | 35 |
   (8x8 means over the 49 boards both solved.) Korf-50 at W=4000: 50/50, mean 102.26 vs optimal 100.78,
   excess +1.48 (baseline +5.48, baseline + polish +4.92), optimal on 23/50.
   Takeaway: DeepCubeA labels made the net much better at 5x5 (unseen Korf-50 excess 5.5 -> 1.5) but not
   at 8x8, where we are +16% behind DeepCubeA and v1 is slightly worse than v0. The gap grows with size
   (+1% / +5% / +9% / +16%), so the 8x8+ value estimate or the beam's use of it is the bottleneck.
   Not yet tried: v0 on the test split, a larger net / longer training on the DeepCubeA sizes only, or
   training without the 10x10 paths (which may hurt 8x8).
   v1 endgame diagnostic (Dec 3 2026, dev boards only, `train/endgame_check.py`; beam_gpu after the
   review fixes). Profile of f(t) = t + net(s_t) along v1 blend 0.05 W=1000 dev solutions, as the rise
   above f(0) in % of path length at t = 0, 10, ..., 100%:
   8x8 (19 paths; net start 425.9, actual 520.8): 0.0 -0.5 -0.5 0.0 0.8 1.9 3.2 4.8 7.5 12.0 17.1
   6x6 (30 paths; net start 175.3, actual 191.1): 0.0 0.3 -0.3 -0.6 -0.3 0.4 1.2 2.5 4.4 7.0 8.1
   Each solution was cut at 40/60/80%, and the cut state re-solved with v1 blend 0.05 `--amp --retry 0` at
   W=1000 (control) and W=16000. orig rem = remainder of our original solution, net = v1's prediction at
   the cut, re-solved = new remainder; all over the cuts that run solved (so orig rem differs per row).
   ```
    cut                          run  solved  orig rem     net re-solved   saved  shorter/eq/longer
     40          eg8_cut40_W1000.csv  12/19      315.0   221.8     314.8    0.1%      3/4/5
     40         eg8_cut40_W16000.csv  19/19      312.5   222.0     272.6   12.8%     15/0/4
     60          eg8_cut60_W1000.csv  13/19      199.4   141.6     210.3   -5.5%      1/4/8
     60         eg8_cut60_W16000.csv  18/19      209.1   130.3     171.2   18.1%     16/2/0
     80          eg8_cut80_W1000.csv  17/19      102.1    54.8     100.5    1.5%      7/5/5
     80         eg8_cut80_W16000.csv  19/19      104.1    50.9      79.7   23.5%     16/2/1

    cut                          run  solved  orig rem     net re-solved   saved  shorter/eq/longer
     40          eg6_cut40_W1000.csv  30/30      114.6    98.3     112.5    1.9%     11/18/1
     40         eg6_cut40_W16000.csv  30/30      114.6    98.3     109.4    4.6%     24/6/0
     60          eg6_cut60_W1000.csv  30/30       76.5    63.0      75.0    2.0%     10/20/0
     60         eg6_cut60_W16000.csv  30/30       76.5    63.0      73.4    4.1%     15/15/0
     80          eg6_cut80_W1000.csv  30/30       38.2    30.9      37.0    3.1%      4/26/0
     80         eg6_cut80_W16000.csv  30/30       38.2    30.9      36.9    3.3%      5/25/0
   ```
   Caveats: 8 of the 19 original 8x8 solutions came from the W=4000 retry, so the W=1000 control with
   `--retry 0` leaves 7 / 6 / 2 cut states unsolved (40 / 60 / 80%). Restarting a beam at the cut also
   changes the dedup history, so even the control does not reproduce the original remainders exactly.
   Run times for 8x8 W=16000: 30 / 20 / 8 s per cut state.
   v1 width-schedule and ensemble tests (Dec 3 2026, dev boards only, `beam_gpu.py` at 23c0bc9, all with
   `--amp --blend 0.05`, default retry 4x; files `train/data/dev4_*`). All solutions replayed again
   independently of beam_gpu. Reruns of v1 W=1000 (6x6, 8x8) and W=4000 (8x8) give the same length as
   the dev3 runs on every board (solution strings differ: dev3 predates the tie-break fix).
   Width schedule, v1.pt, 20 dev 8x8 boards (`--W 1000 --W2 16000 --switch f`: W=1000 until layer
   round(f * net estimate), then 16000):
   | Run | solved | moves/MD (all 20) | retried | s/board |
   |---|---|---|---|---|
   | W=4000 | 20/20 | 1.4982 | 6 | 33.8 |
   | W=16000 | 20/20 | 1.4560 | 0 | 52.0 |
   | 1000 -> 16000 at 0.4 | 20/20 | 1.4933 | 0 | 38.0 |
   | 1000 -> 16000 at 0.2 | 20/20 | 1.5000 | 0 | 46.5 |
   Two more v1 seeds (v1 command with `--seed 1` / `--seed 2`; data files and under-weights as v1:
   DeepCubeA 5x5-8x8 @0.5, 10x10 @0.2, exact-share 0.3, 100k steps; 35 min each). End of training,
   v1 / v1s1 / v1s2: held-out 4x4 MAE 0.815 / 0.834 / 0.825 (69% within 1 for each); 8x8 held-out
   start prediction 422.5 / 422.8 / 422.2 (label 425.1); Korf-50 (report-only) MAE 3.39 / 3.48 / 3.21.
   Ensembles of v1, v1s1, v1s2 at W=1000 (each state is scored by all three nets; ucb = mean + 1·std):
   | Run | 6x6 solved, moves/MD (all 30), retried, s/board | 8x8 solved, moves/MD (19 all solved), retried, s/board |
   |---|---|---|
   | v1 | 30/30, 1.3992, 0, 1.1 | 19/20, 1.5773, 8, 13.9 |
   | v1s1 | 30/30, 1.3997, 0, 1.1 | 20/20, 1.5910, 6, 10.7 |
   | v1s2 | 30/30, 1.3953, 0, 1.1 | 20/20, 1.5186, 1, 6.7 |
   | mean | 30/30, 1.3865, 0, 2.5 | 20/20, 1.4998, 3, 21.2 |
   | max | 30/30, 1.3782, 0, 2.5 | 20/20, 1.5298, 1, 18.0 |
   | ucb, lam 1 | 30/30, 1.3777, 0, 2.5 | 20/20, 1.5461, 1, 19.6 |
   8x8 moves/MD over all 20 boards for the configs that solved all of them: v1s1 1.5848, v1s2 1.5805,
   mean 1.5043, max 1.5316, ucb 1.5504. Seed spread among single nets: 0.3% at 6x6, 4.8% at 8x8.
   v2 on-policy round 1 (Dec 3 2026, 8x8; `train/onpolicy.py`). Fresh TRAINING boards: `gen_data boards 8
   200 2108000000000` -> `op_boards_8x8.txt`. New DEV boards: `gen_data boards 8 40 3108000000000` ->
   `dev2_8x8.txt` (no board repeats across these, `dev_8x8` and `train_boards_8x8`). Pipeline: v1 ensemble
   mean `--amp --blend 0.05 --W 1000` solved 200/200 (moves/MD 1.5518, 9 retried, 12.5 s/board); cut at
   40/60/80% (`endgame_check.py cut`); cut states re-solved with v1.pt `--W 4000 --retry 0`: 161 / 159 /
   170 of 200 solved (31.5 / 19.6 / 8.2 min). `onpolicy.py build`: "200 boards: original 511.2 moves
   (1.5518 x MD), best 482.9 (1.4660 x MD), improved on 155"; 478 paths (200 best, 155 abandoned, 123
   resolve) -> `path_op_8x8.bin`, 150,782 positions, check_data OK. (Its train/val split is by path row,
   so paths from one start board can share their cut state across the split: affects only the op_8x8
   val metric.)
   v2 / v2s1 / v2s2 = the v1 command (`--exact exact4.bin --upper path_dca_{5..8}@0.5 path_10x10@0.2
   --exact-share 0.3 --steps 100000 --keep-all`) plus `path_op_8x8.bin@0.3`, seeds 0/1/2, ~36 min each.
   End of training: held-out 4x4 MAE 0.845 / 0.852 / 0.852 (68% within 1); Korf-50 (report-only) MAE
   3.18 / 3.27 / 3.60; DeepCubeA 8x8 held-out start prediction 430.9 / 430.5 / 434.8 vs label 425.1
   (v1 seeds 422.2-422.8), over_label 0.50-0.57 (v1 0.30-0.34); op_8x8 val starts 265.0 / 264.8 / 265.6
   vs label 286.5.
   Dev evaluation, ensembles of the three seeds, `--agg mean --amp --blend 0.05 --W 1000`, default retry;
   all solutions replayed by `compare.py` (v1 dev_6x6 / dev_8x8 = the existing `dev4_ensmean_*` runs;
   files `train/data/dev5_*`). The v1 dev2_8x8 run was stopped once by the harness (low system memory)
   and rerun from scratch; the numbers are from the complete rerun.
   | Set | v1 ens: solved, moves/MD, retried, s/board | v2 ens: solved, moves/MD, retried, s/board | v2 shorter / equal / longer |
   |---|---|---|---|
   | dev_6x6 (30) | 30/30, 1.3865, 0, 2.5 | 30/30, 1.3616, 0, 2.6 | 16 / 5 / 9 (-1.8%) |
   | dev_8x8 (20) | 20/20, 1.5043, 3, 21.2 | 20/20, 1.4074, 0, 11.8 | 14 / 2 / 4 (-6.4%) |
   | dev2_8x8 (40, new) | 40/40, 1.5203, 3, 15.5 | 40/40, 1.3907, 0, 10.1 | 37 / 0 / 3 (-8.5%) |
   | 8x8 combined (60) | 60/60, 1.5150, 6, 17.4 | 60/60, 1.3962, 0, 10.6 | 51 / 2 / 7 (-7.8%) |
   Mean moves, 60 8x8 boards: v1 497.67, v2 458.67. dev_8x8 for reference: v1 W=16000 1.4560, baseline
   W=10000 1.508. dev2_8x8 was never used for any selection, and v2's gain there (-8.5%) is in line with
   dev_8x8 (-6.4%).
   Profiles (`endgame_check.py profile`, single net on the ensemble's dev_8x8 solutions; rise of
   f(t) = t + net(s_t) above f(0) in % of path length at t = 0, 10, ..., 100%):
   v1.pt on v1 ens paths (net start 424.7, actual 495.2): 0.0 -0.3 -0.1 0.2 0.7 1.8 2.9 4.5 6.2 9.0 13.5
   v2.pt on v2 ens paths (net start 433.8, actual 463.3): 0.0 -0.7 -1.3 -0.7 -0.5 0.4 1.2 2.3 3.6 4.8 6.3
   v2 round 2 / v3 (Dec 3-4 2026; no code changes; files `train/data/op2_*`, `path_op2_*`, `dev6_*`, `h2h_*`).
   Fresh TRAINING boards: `gen_data boards N 200 220N000000000` for N = 6, 7, 8 -> `op2_boards_NxN.txt` (no
   board repeats within them or with any dev, train, op or DeepCubeA board file). Per size: v2 ensemble mean
   `--amp --blend 0.05 --W 1000` solve, cut at 40/60/80%, cut states re-solved with v2.pt `--W 8000 --retry 0`,
   `onpolicy.py build`, `gen_data path`, check_data OK on all three. 3.8 h for the data (all three sizes).
   | Size | v2 ens solve: moves/MD, retried, s/board | W=8000 re-solves solved (40/60/80), s/state | build summary | paths (best/abandoned/resolve), positions |
   |---|---|---|---|---|
   | 6x6 | 1.3614, 0, 2.0 | 200 / 200 / 200, 3.1 / 2.0 / 0.9 | original 184.5 (1.3614 x MD), best 182.8 (1.3492), improved on 103 | 343 (200/103/40), 51,248 |
   | 7x7 | 1.3817, 0, 5.2 | 200 / 200 / 200, 8.2 / 5.3 / 2.5 | original 301.6 (1.3817), best 297.6 (1.3634), improved on 162 | 497 (200/162/135), 102,099 |
   | 8x8 | 1.3912, 0, 9.2 | 200 / 200 / 200, 14.7 / 9.7 / 4.6 | original 458.7 (1.3912), best 451.7 (1.3702), improved on 166 | 550 (200/166/184), 158,047 |
   (Round 1 at 8x8, from the weaker v1 ensemble with W=4000 re-solves, gained 5.5% per board; round 2 gains 1.5%.)
   v3 / v3s1 / v3s2 = the v2 command plus `path_op2_{6x6,7x7,8x8}.bin@0.3`, seeds 0/1/2, 35-36 min each.
   End of training: held-out 4x4 MAE 0.861 / 0.855 / 0.862 (68% within 1); Korf-50 (report-only) MAE
   3.34 / 3.28 / 3.57, bias -3.0 / -2.8 / -3.0; DeepCubeA 8x8 held-out start prediction 435.9 / 437.4 / 437.7
   vs label 425.1 (v2 430.5-434.8), over_label 0.71 for each (v2 0.50-0.57); DeepCubeA 6x6 / 7x7 over_label
   0.49-0.53 / 0.56-0.59 (v2 seed 0: 0.37 / 0.37); op_8x8 val starts 267.9 / 267.6 / 269.2 vs label 286.5;
   op2 val starts (6x6 / 7x7 / 8x8) 141.8 / 204.7 / 318.4 (seed 0) vs label 147.3 / 209.8 / 324.9.
   Dev evaluation, v3 ensemble of the three seeds, same settings as v2 (`--agg mean --amp --blend 0.05 --W 1000`,
   default retry), all solutions replayed by `compare.py`:
   | Set | v2 ens: solved, moves/MD, retried, s/board | v3 ens: solved, moves/MD, retried, s/board | v3 shorter / equal / longer |
   |---|---|---|---|
   | dev_6x6 (30) | 30/30, 1.3616, 0, 2.6 | 30/30, 1.3558, 0, 2.5 | 19 / 3 / 8 (-0.43%) |
   | dev_8x8 (20) | 20/20, 1.4074, 0, 11.8 | 20/20, 1.4083, 0, 11.7 | 9 / 4 / 7 (+0.06%) |
   | dev2_8x8 (40) | 40/40, 1.3907, 0, 10.1 | 40/40, 1.3907, 0, 10.1 | 18 / 3 / 19 (+0.00%) |
   | 8x8 combined (60) | 60/60, 1.3962, 0, 10.6 | 60/60, 1.3965, 0, 10.6 | 27 / 7 / 26 (+0.02%) |
   (dev2_8x8: both sum to 18,254 moves with different per-board lengths, checked.) Mean moves, 60 8x8 boards:
   v2 458.67, v3 458.77. So round 2 gives no gain at 8x8 and a small one at 6x6.
   Profile, v3.pt on the v3 ensemble's dev_8x8 solutions (net start 440.7, actual 463.6):
   0.0 -1.5 -1.6 -1.2 -0.3 0.4 1.4 2.2 3.2 4.1 4.9 (v2: ... 4.8 6.3 at 90/100%).
   Head-to-head (report-only), v3 ensemble at the same settings (W=1000), first 50 boards of the DeepCubeA test
   split, all replayed by `compare.py`:
   | Size | ours solved, mean, moves/MD | DeepCubeA mean, moves/MD | ours shorter / equal / longer | s/board |
   |---|---|---|---|---|
   | 6x6 | 50/50, 185.88, 1.356 | 177.84, 1.298 | 0 / 4 / 46 (+4.5%) | 2.3 |
   | 7x7 | 50/50, 298.00, 1.360 | 285.28, 1.302 | 2 / 0 / 48 (+4.5%) | 5.4 |
   | 8x8 | 50/50, 461.80, 1.389 | 430.00, 1.294 | 0 / 0 / 50 (+7.4%) | 9.8 |
   (v1 single net at W=4000 on the same boards: +5% / +9% / +16%; its 8x8 row covers 49 boards.)
   v3 quality vs compute (Dec 4 2026, dev boards only, no code changes; files `train/data/dev7_*`, run by
   `train/data/dev7_run.sh`). v3 ensemble `--agg mean --amp --blend 0.05`, default retry; W=1000 rows are
   the dev6 runs. Polish = `polish` with the `make_data_v1.sh` arguments (30 s/board, 3M nodes, windows
   12-100), run on CPU while the GPU was idle; its s/board is polish time per board (16 boards in parallel).
   All solutions replayed (`compare.py` replay); polish reported 0 invalid. Change vs W=1000 = ratio of
   summed moves; shorter / equal / longer = board by board against the W=1000 run of the same set.
   | Set | Run | solved | mean moves | moves/MD | vs W=1000 | s/board | retried | vs W=1000 shorter / equal / longer |
   |---|---|---|---|---|---|---|---|---|
   | dev_6x6 (30) | W=1000 | 30/30 | 185.20 | 1.3558 | — | 2.5 | 0 | |
   | dev_6x6 (30) | W=4000 | 30/30 | 182.00 | 1.3324 | -1.73% | 7.9 | 0 | 22 / 7 / 1 |
   | dev_6x6 (30) | W=16000 | 30/30 | 180.53 | 1.3216 | -2.52% | 30.4 | 0 | 26 / 3 / 1 |
   | dev_8x8 (20) | W=1000 | 20/20 | 463.60 | 1.4083 | — | 11.7 | 0 | |
   | dev_8x8 (20) | W=1000 + polish | 20/20 | 462.20 | 1.4040 | -0.30% | 11.7 + 16.0 | | 9 / 11 / 0 |
   | dev_8x8 (20) | W=4000 | 20/20 | 449.90 | 1.3666 | -2.96% | 36.5 | 0 | 18 / 0 / 2 |
   | dev_8x8 (20) | W=4000 + polish | 20/20 | 449.50 | 1.3654 | -3.04% | 36.5 + 10.4 | | 18 / 0 / 2 |
   | dev_8x8 (20) | W=16000 | 20/20 | 446.90 | 1.3575 | -3.60% | 144.6 | 0 | 19 / 0 / 1 |
   | dev2_8x8 (40) | W=1000 | 40/40 | 456.35 | 1.3907 | — | 10.1 | 0 | |
   | dev2_8x8 (40) | W=4000 | 40/40 | 445.35 | 1.3572 | -2.41% | 36.2 | 0 | 35 / 3 / 2 |
   Polish saved 1.4 moves/board on the W=1000 solutions (shorter on 9/20) and 0.4 on the W=4000 ones
   (shorter on 4/20); W=4000 + polish is still shorter than W=1000 on the same 18/20 boards. Each 4x width costs
   ~3-4x time; at 8x8 the second 4x (W=4000 -> 16000) adds only 0.6 points more (-2.96% -> -3.60%).
   W=16000 at dev_8x8 (1.3575) vs the DeepCubeA level on its test split (~1.29) is a different board set,
   so it is not a head-to-head.
   v3 capacity test (Dec 4 2026, no code changes; dev boards only; files `train/models/v3w*`,
   `train/data/dev8_*`, run by `train/data/dev8_run.sh`). v3w = the exact v3 command (args read back from the
   v3.pt checkpoint, seed 0, `--keep-all`) with `--ch 128` (v3 used `--ch 64 --blocks 8`, so only the width
   changes): 2,375,425 params (v3 597,889), 59.2 min (v3 35.6). First 2000 steps 469 s (startup), then
   ~62 s per 2000 steps (v3 ~41). Final training loss 0.241 vs 0.475 for v3, but the held-out metrics barely move.
   End of training (last eval of each log):
   | Metric | v3 | v3s1 | v3s2 | v3w |
   |---|---|---|---|---|
   | 4x4 MAE / within1 | 0.861 / 68% | 0.855 / 68% | 0.862 / 68% | 0.809 / 70% |
   | dca_5x5 start pred (label 101.6); over_label / mean_gap | 98.3; 0.34 / +0.01 | 98.3; 0.32 / +0.05 | 98.7; 0.36 / -0.15 | 98.5; 0.31 / -0.01 |
   | dca_6x6 start pred (label 174.4); over_label / mean_gap | 173.7; 0.53 / -1.26 | 173.0; 0.50 / -1.10 | 173.4; 0.49 / -0.93 | 173.7; 0.51 / -1.20 |
   | dca_7x7 start pred (label 288.8); over_label / mean_gap | 287.0; 0.59 / -1.55 | 286.1; 0.56 / -1.16 | 285.5; 0.57 / -1.34 | 286.3; 0.58 / -1.46 |
   | dca_8x8 start pred (label 425.1); over_label / mean_gap | 435.9; 0.71 / -5.07 | 437.4; 0.71 / -5.48 | 437.7; 0.71 / -5.15 | 438.1; 0.74 / -5.60 |
   | 10x10 start pred (label 1026.7); over_label / mean_gap | 993.7; 0.27 / +27.85 | 980.8; 0.25 / +27.53 | 985.2; 0.32 / +23.25 | 981.3; 0.23 / +28.63 |
   | op_8x8 start pred (label 286.5); over_label / mean_gap | 267.9; 0.23 / +10.07 | 267.6; 0.24 / +11.41 | 269.2; 0.23 / +9.64 | 267.9; 0.25 / +9.28 |
   | op2_6x6 start pred (label 147.3); over_label / mean_gap | 141.8; 0.11 / +3.84 | 141.5; 0.11 / +4.19 | 141.6; 0.10 / +4.07 | 142.2; 0.09 / +3.88 |
   | op2_7x7 start pred (label 209.8); over_label / mean_gap | 204.7; 0.24 / +3.33 | 204.3; 0.26 / +3.45 | 203.3; 0.26 / +3.45 | 203.5; 0.28 / +3.15 |
   | op2_8x8 start pred (label 324.9); over_label / mean_gap | 318.4; 0.27 / +3.71 | 317.2; 0.28 / +3.90 | 318.4; 0.27 / +3.64 | 318.1; 0.31 / +3.28 |
   | Korf-50 (report-only) MAE / bias | 3.34 / -2.98 | 3.28 / -2.83 | 3.57 / -3.04 | 3.01 / -2.46 |
   Search, single nets, `--amp --blend 0.05 --W 1000`, default retry, dev_8x8 + dev2_8x8 (60 boards); all
   solutions replayed (independently and with `compare.py`):
   | Net | solved | mean moves | moves/MD (all 60) | retried | s/board | v3w shorter / equal / longer |
   |---|---|---|---|---|---|---|
   | v3w | 60/60 | 474.20 | 1.4435 | 0 | 10.1 | |
   | v3 | 60/60 | 480.00 | 1.4612 | 0 | 4.0 | 36 / 3 / 21 (-1.21%) |
   | v3s1 | 60/60 | 479.17 | 1.4587 | 0 | 4.0 | 39 / 4 / 17 (-1.04%) |
   | v3s2 | 60/60 | 488.67 | 1.4876 | 0 | 4.1 | 51 / 1 / 8 (-2.96%) |
   (Per set: v3w 1.4602 / 1.4352 on dev_8x8 / dev2_8x8; v3 1.4717 / 1.4559; v3s1 1.4660 / 1.4550; v3s2 1.5052 / 1.4787.)
   For reference, the v3 ensemble of the three seeds at the same settings (dev6 runs) on the same 60 boards gives
   1.3965 (mean 458.77) at 10.6 s/board, about v3w's cost per board.
   Takeaway: 4x the parameters gives a small gain (vs v3: 4x4 MAE -6%, Korf-50 MAE -10%; 8x8 search -1.0% to -3.0% vs
   single seeds, the same size as the 2.0% spread between seeds). The held-out large-board label metrics are unchanged,
   which suggests net capacity is not the main bottleneck at 8x8. At equal search time, the 3-seed ensemble is 3.3% shorter than v3w.
   v4 consistency test (Dec 5 2026, one seed; dev boards only; code at 3fac4b5; files `train/models/v4*`,
   `train/models/v3_eval_cons.json`, `train/data/dev9_*`, run by `train/data/dev9_run.sh`). `train.py --cons-weight W`
   (after `--cons-start` 10000 steps): on upper-bound batches, `--cons-frac` 0.5 of the positions (each swapped for a random
   legal neighbour with probability `--cons-offpath` 0.5) get the Bellman target 1 + min over neighbours of an EMA copy
   of the net (`--ema` 0.999), clipped to the position's upper bound (label, +1 for a neighbour) and to at least MD; Huber
   loss. New eval metrics per upper file: bellman_mean / bellman_mae = residual h(s) - (1 + min_child h(child)) on up to
   2000 validation positions. `--eval-only CKPT` prints the metrics of a checkpoint (v3.pt re-evaluated this way
   reproduces its logged last eval). v4 = the exact v3 command (seed 0, `--keep-all`) plus `--cons-weight 1`: 67.7 min
   (v3 35.6); ~41 s per 2000 steps before step 10000, ~86 s after (first window 10k-12k: 132.5 s).
   End of training, v3 (`--eval-only`) vs v4 (last eval). Upper files: start pred; over_label / mean_gap / bellman_mean /
   bellman_mae:
   | Metric | v3 | v4 |
   |---|---|---|
   | 4x4 MAE / within1 | 0.861 / 68% | 0.846 / 68% |
   | dca_5x5 (label 101.6) | 98.3; 0.34 / +0.01 / +0.12 / 0.54 | 98.1; 0.27 / +0.29 / +0.10 / 0.47 |
   | dca_6x6 (label 174.4) | 173.7; 0.53 / -1.26 / +0.22 / 0.63 | 173.1; 0.46 / -0.83 / +0.16 / 0.53 |
   | dca_7x7 (label 288.8) | 287.0; 0.59 / -1.55 / +0.40 / 0.85 | 285.2; 0.47 / -0.34 / +0.25 / 0.65 |
   | dca_8x8 (label 425.1) | 435.9; 0.71 / -5.07 / +0.55 / 1.10 | 426.6; 0.55 / -1.81 / +0.31 / 0.77 |
   | 10x10 (label 1026.7) | 993.7; 0.27 / +27.85 / +1.83 / 2.48 | 877.9; 0.00 / +87.16 / +0.72 / 1.22 |
   | op_8x8 (label 286.5) | 267.9; 0.23 / +10.07 / +1.82 / 2.41 | 245.5; 0.01 / +27.35 / +0.43 / 0.93 |
   | op2_6x6 (label 147.3) | 141.8; 0.11 / +3.84 / +0.26 / 0.73 | 141.2; 0.06 / +4.53 / +0.19 / 0.57 |
   | op2_7x7 (label 209.8) | 204.7; 0.24 / +3.33 / +0.45 / 0.93 | 202.3; 0.14 / +5.08 / +0.25 / 0.66 |
   | op2_8x8 (label 324.9) | 318.4; 0.27 / +3.71 / +0.63 / 1.15 | 312.2; 0.10 / +8.45 / +0.30 / 0.77 |
   | Korf-50 (report-only) MAE / bias | 3.34 / -2.98 | 3.93 / -3.46 |
   v4 cons_loss (mean over each 2000-step window) at steps 20k / 40k / 60k / 80k / 100k: 2.56 / 1.57 / 0.94 / 0.53 / 0.41.
   Search, single nets, `--amp --blend 0.05 --W 1000`, default retry (v3/v3s1/v3s2 8x8 = the dev8 runs); all solutions
   replayed (independently and with `compare.py`):
   | Set | v4: solved, moves/MD, retried, s/board | v3 | v3s1 | v3s2 | v4 vs v3 shorter / equal / longer |
   |---|---|---|---|---|---|
   | dev_6x6 (30) | 30/30, 1.3699, 0, 1.05 | 30/30, 1.3758, 0, 1.07 | | | 16 / 0 / 14 (-0.43%) |
   | dev_8x8 (20) | 20/20, 1.4584, 0, 4.69 | 20/20, 1.4717, 0, 4.51 | 20/20, 1.4660, 0, 4.48 | 20/20, 1.5052, 0, 4.60 | 13 / 1 / 6 (-0.91%) |
   | dev2_8x8 (40) | 40/40, 1.4634, 0, 3.73 | 40/40, 1.4559, 0, 3.72 | 40/40, 1.4550, 0, 3.70 | 40/40, 1.4787, 0, 3.79 | 19 / 3 / 18 (+0.51%) |
   | 8x8 combined (60) | 60/60, 1.4617, 0, 4.05 | 60/60, 1.4612, 0, 3.98 | 60/60, 1.4587, 0, 3.96 | 60/60, 1.4876, 0, 4.06 | 32 / 4 / 24 (+0.03%) |
   Mean moves, 60 8x8 boards: v4 480.17, v3 480.00, v3s1 479.17, v3s2 488.67 (v4 vs v3s1 +0.21%, vs v3s2 -1.74%).
   Profile (`endgame_check.py profile`, single net on its own single-net dev_8x8 solutions; rise of f(t) = t + net(s_t)
   above f(0) in % of path length at t = 0, 10, ..., 100%):
   v4.pt (net start 429.1, actual 480.1): 0.0 -1.0 -0.9 -0.2 1.0 2.3 3.7 5.3 7.1 8.9 10.5
   v3.pt (net start 440.7, actual 484.5): 0.0 -2.5 -2.2 -1.4 0.0 1.2 2.8 4.4 5.8 7.4 9.0
   Takeaway: the consistency loss does what it targets on the label metrics (bellman_mae down on every file, by 13% at
   dca_5x5 to 61% at op_8x8; DeepCubeA over_label down, dca_8x8 start pred 435.9 -> 426.6 vs label 425.1), but it pulls large-board
   estimates down: 10x10 starts 993.7 -> 877.9 (label 1026.7, over_label 0.00), op_8x8 267.9 -> 245.5, and Korf-50
   gets worse (3.34 -> 3.93). Search is unchanged: 8x8 +0.03% vs v3 (inside the 2% seed spread), 6x6 -0.43%, and the
   late climb of f is no flatter than v3's (10.5% vs 9.0% at 100%). One seed only.
   Rank check (Dec 5 2026; diagnostic; `train/rank_check.py` at 3feaa5f, `beam_gpu.py` `record_cutoffs`, off by default;
   logs `train/data/rank_*.log`). Boards: DeepCubeA TRAIN-split boards held out from training (id % 20 == 0, the
   `split_by_board` validation boards: 40 / 41 / 35 at 6x6 / 7x7 / 8x8); never the test split. Our beam runs once on each
   board (no retry, 3·MD+50 cap) and records each layer's cutoff (worst kept score per board); DeepCubeA's position at the
   same depth t is scored with the same scorer, and "kept" means its score <= the cutoff. Depths in the last K=12 moves
   are skipped, and so are depths after our beam has stopped for that board. Length ratio = mean over solved boards of our
   length / DeepCubeA length. All runs `--agg mean --amp --blend 0.05`; ens = v3, v3s1, v3s2.
   | Run | solved | ours / DCA length | kept, % of depths | never ranked out | first ranked out (% of DCA length): median, quartiles | kept by part of the path, 0-10% ... 90-100% |
   |---|---|---|---|---|---|---|
   | 6x6 ens W=1000 | 40/40 | 1.0521 | 65.2 | 0/40 | 12%, 9% / 15% | 95 46 28 25 41 61 84 98 100 100 |
   | 7x7 ens W=1000 | 41/41 | 1.0440 | 44.3 | 0/41 | 6%, 5% / 8% | 68 17 14 9 21 34 45 69 91 100 |
   | 8x8 ens W=1000 | 35/35 | 1.0705 | 75.7 | 0/35 | 4%, 3% / 5% | 45 21 43 72 88 95 100 100 100 100 |
   | 8x8 ens W=4000 | 35/35 | 1.0447 | 68.3 | 0/35 | 4%, 4% / 5% | 51 17 26 45 69 90 96 99 100 100 |
   | 8x8 v3 W=1000 | 34/35 | 1.1210 | 73.7 | 0/35 | 3%, 3% / 3% | 37 12 41 72 87 95 100 100 100 100 |
   On every board, at every size and width, the scorer ranks DeepCubeA's position out of our beam early: in the first
   3-12% of its path (median). The kept fraction is lowest between 10% and 40% of the path (lowest bin 9-25% across the
   runs). W=4000 keeps less than W=1000 (68.3% vs 75.7%) though its solutions are shorter. On the same layer a wider
   beam has a looser cutoff, so its layers must hold better-scoring positions overall (not checked). Late in the path DeepCubeA's
   positions are kept again, because by then they are closer to the goal than our layer at the same depth, so the late
   "kept" fractions say little. Caveat: one position ranked out does not mean its region is lost (other move orders
   reach nearby or identical positions), so this measures misranking of DeepCubeA's exact path, not of reachable quality.
   Reporting solved/attempted (CLAUDE.md rule) was added to rank_check before these runs: as written, an unsolved
   board counted with our length = DeepCubeA's.
   v5 ranking test (Dec 5 2026, one seed; code at 4057cc4; files `train/data/rank_dca_*`, `train/models/v5*`,
   `train/models/v3_eval_rank.json`, `train/data/dev10_*`, `train/data/rank_v5_*`; run by `train/data/v5_pairs.sh`,
   `v5_train.sh`, `dev10_run.sh`). Pairs: `train/rank_pairs.py` runs v3.pt `--amp --blend 0.05 --W 1000` (no retry,
   3·MD+50 cap) on DeepCubeA TRAIN-split boards, skipping ids % 20 == 0 (the rank_check boards), never the test split.
   At each depth t of DeepCubeA's solution (up to its length - 12) it records DeepCubeA's position s_t and our layer's
   best 4 positions (negatives identical to s_t are marked invalid).
   | Size | boards | records (valid negatives) | DeepCubeA's s_t already scores better than our layer's best | time |
   |---|---|---|---|---|
   | 6x6 | 744 | 120,642 (98.7%) | 19.6% of depths | 16 min |
   | 7x7 | 767 | 208,416 (99.5%) | 32.4% | 39 min |
   | 8x8 | 660 | 271,784 (99.6%) | 60.6% | 59 min |
   `train.py --rank FILE@w`: with probability `--rank-share` 0.5 a step adds a batch of `--bs`/4 records with loss
   w · mean softplus(score(s_t) - score(neg) + `--rank-margin` 1), score = h + `--rank-blend` 0.05 · sumsq as in beam_gpu.
   Records of boards with id % 10 == 1 are held out (6x6 12,855; 7x7 and 8x8 capped at the first 20,000 in file order).
   Metrics on them: pair_acc = share of (record, negative) pairs where s_t scores better, beats_all = share of records
   where s_t beats all valid negatives, mean_margin = mean score(s_t) - score(neg). v5 = the exact v3 command (seed 0,
   `--keep-all`) plus `--rank rank_dca_{6x6,7x7,8x8}.npz@1`, defaults otherwise, no consistency loss: 59.3 min (v3 35.6),
   ~71 s per 2000 steps. Held-out rank metrics rise fast (8x8 pair_acc 0.937 at step 2k, 0.966 at 10k) and level off
   after ~60k; rank_loss 1.78 (first 2000 steps) -> 0.026 (last).
   End of training, v3 (`--eval-only` with the rank files) vs v5 (last eval). Upper files: start pred; over_label / mean_gap:
   | Metric | v3 | v5 |
   |---|---|---|
   | rank 6x6 pair_acc / beats_all / mean_margin | 0.236 / 0.214 / +2.79 | 0.827 / 0.654 / -4.21 |
   | rank 7x7 | 0.359 / 0.339 / +1.51 | 0.912 / 0.818 / -10.13 |
   | rank 8x8 | 0.629 / 0.614 / -10.98 | 0.980 / 0.949 / -28.97 |
   | 4x4 MAE / within1 | 0.861 / 68% | 0.848 / 68% |
   | dca_5x5 (label 101.6) | 98.3; 0.34 / +0.01 | 99.3; 0.35 / -0.35 |
   | dca_6x6 (label 174.4) | 173.7; 0.53 / -1.26 | 177.3; 0.70 / -3.57 |
   | dca_7x7 (label 288.8) | 287.0; 0.59 / -1.55 | 290.2; 0.71 / -3.32 |
   | dca_8x8 (label 425.1) | 435.9; 0.71 / -5.07 | 442.9; 0.71 / -6.35 |
   | 10x10 (label 1026.7) | 993.7; 0.27 / +27.85 | 979.4; 0.23 / +30.73 |
   | op_8x8 (label 286.5) | 267.9; 0.23 / +10.07 | 269.4; 0.24 / +7.68 |
   | op2_6x6 (label 147.3) | 141.8; 0.11 / +3.84 | 144.3; 0.25 / +1.53 |
   | op2_7x7 (label 209.8) | 204.7; 0.24 / +3.33 | 205.8; 0.33 / +1.88 |
   | op2_8x8 (label 324.9) | 318.4; 0.27 / +3.71 | 321.0; 0.34 / +1.67 |
   | Korf-50 (report-only) MAE / bias | 3.34 / -2.98 | 2.75 / -2.16 |
   (bellman_mae is worse for v5 on every upper file except op2_7x7 (0.933 -> 0.931) and op2_8x8 (1.147 both), e.g.
   dca_8x8 1.10 -> 1.19, op2_6x6 0.73 -> 0.83.)
   Search, single nets, `--amp --blend 0.05 --W 1000`, default retry (v3/v3s1/v3s2 8x8 = the dev8 runs, v3 6x6 = dev9);
   all solutions replayed (independently and with `compare.py`):
   | Set | v5: solved, moves/MD, retried, s/board | v3 | v3s1 | v3s2 | v5 vs v3 shorter / equal / longer |
   |---|---|---|---|---|---|
   | dev_6x6 (30) | 30/30, 1.3626, 0, 1.07 | 30/30, 1.3758, 0, 1.07 | | | 16 / 4 / 10 (-0.96%) |
   | dev_8x8 (20) | 20/20, 1.4608, 0, 4.48 | 20/20, 1.4717, 0, 4.51 | 20/20, 1.4660, 0, 4.48 | 20/20, 1.5052, 0, 4.60 | 11 / 2 / 7 (-0.74%) |
   | dev2_8x8 (40) | 40/40, 1.4498, 0, 3.70 | 40/40, 1.4559, 0, 3.72 | 40/40, 1.4550, 0, 3.70 | 40/40, 1.4787, 0, 3.79 | 22 / 2 / 16 (-0.42%) |
   | 8x8 combined (60) | 60/60, 1.4535, 0, 3.96 | 60/60, 1.4612, 0, 3.98 | 60/60, 1.4587, 0, 3.96 | 60/60, 1.4876, 0, 4.06 | 33 / 4 / 23 (-0.53%) |
   Mean moves, 60 8x8 boards: v5 477.47, v3 480.00, v3s1 479.17, v3s2 488.67 (v5 vs v3s1 -0.35%, 32 / 3 / 25; vs v3s2
   -2.29%, 46 / 2 / 12).
   rank_check (same boards and settings as the rank check above; v3 7x7 single net run here as a reference):
   | Run | solved | ours / DCA length | kept, % of depths | never ranked out | first ranked out: median, quartiles | kept by part of the path, 0-10% ... 90-100% |
   |---|---|---|---|---|---|---|
   | 8x8 v3 W=1000 | 34/35 | 1.1210 | 73.7 | 0/35 | 3%, 3% / 3% | 37 12 41 72 87 95 100 100 100 100 |
   | 8x8 v5 W=1000 | 35/35 | 1.1081 | 73.4 | 0/35 | 3%, 3% / 4% | 38 16 35 67 90 96 100 100 100 100 |
   | 7x7 v3 W=1000 | 41/41 | 1.0669 | 51.5 | 0/41 | 5%, 4% / 7% | 61 13 13 18 29 46 70 88 99 100 |
   | 7x7 v5 W=1000 | 41/41 | 1.0712 | 57.7 | 0/41 | 5%, 4% / 7% | 59 12 21 26 44 63 78 92 99 100 |
   (8x8 length ratios are over different solved sets: 34 vs 35 boards.)
   Takeaway: the loss learns its target on held-out records (8x8 beats_all 0.61 -> 0.95, 7x7 0.34 -> 0.82, 6x6 0.21 ->
   0.65), and Korf-50 improves (MAE 3.34 -> 2.75), but search barely moves: 8x8 -0.53% vs v3 and -0.35% vs v3s1, inside
   the 2% seed spread; 6x6 -0.96%. In v5's own beam, DeepCubeA's position is still ranked out as early as with v3
   (median 3% at 8x8, 5% at 7x7); kept fraction is up at 7x7 (51.5 -> 57.7%) and flat at 8x8 (73.7 -> 73.4%). The
   negatives are v3's beam's best positions, while v5's beam keeps different ones, so held-out pair accuracy measured
   against v3's layers does not carry over to v5's own cutoffs. One seed only.
5. Self-training on polished solutions; lower-bound pipeline (additive PDBs for 6x6, bounded IDA*)
   to report a certified gap per board.
6. External labeler: DeepCubeA fork (Dec 5 2026, feasibility test; dev boards only). dph's fork
   (https://github.com/dphdmn/DeepCubeA at 5a80e6b, MIT; models for 4x4-7x7 by Agostinelli et al.) lives OUTSIDE the
   repo (local path in `CLAUDE.local.md`); its code and weights are never committed. Runs with our `.venv` (only
   matplotlib added), `solve.py --language python` (weighted A*, weight 0.8, nnet batch 10000), on the GPU (cuda:0,
   `MIOPEN_FIND_MODE=FAST`). Its letters are tile directions like ours; `train/dca_convert.py` turns its log
   (`results/output.txt`) or `_solutions.txt` into id,moves,md,seconds,solution and replays every solution (fails on
   any invalid one). Smoke test: README 5x5 example, 116 moves, 16.0 s search (21.7 s wall). First 5 DeepCubeA
   TRAIN-split 6x6 boards: 157/163/197/166/177 vs the sheet's 157/161/195/166/175 (+0.7%).
   New dev set: `gen_data boards 7 30 3007000000000` -> `train/data/dev_7x7.txt` (no repeats with other 7x7 files).
   Runs (files `train/data/dca_*`; runners `dca_run.sh`, `dca_run_each.py` there, local). DeepCubeA batch size
   ("bs") 4000 is its default; all solutions replayed (`dca_convert.py`, `compare.py`). s/board for DeepCubeA = its
   own search time per board (excludes ~6-10 s process start + model load); median in brackets.
   | Set | Run | solved | moves/MD | s/board | DeepCubeA vs v3 ens: shorter / equal / longer |
   |---|---|---|---|---|---|
   | dev_6x6 (30) | DeepCubeA bs 4000 | 30/30 | 1.3036 | 57.8 [44.8] | 28 / 1 / 1 (-3.85%) |
   | dev_6x6 (30) | v3 ens W=1000 (dev6 run) | 30/30 | 1.3558 | 2.5 | |
   | dev_6x6 first 10 | DeepCubeA bs 4000 | 10/10 | 1.3007 | 82.7 [44.8] | 10 / 0 / 0 (-3.83%) |
   | dev_6x6 first 10 | DeepCubeA bs 1000 | 9/10 | 1.3005 (9 solved) | 11.3 [6.3] | 9 / 0 / 0 (-3.59%) |
   | dev_6x6 first 10 | v3 ens W=1000 | 10/10 | 1.3525 | 2.5 | |
   | dev_7x7 (30) | DeepCubeA bs 4000 | 30/30 | 1.3252 | 55.7 [49.9] | 24 / 1 / 5 (-2.01%) |
   | dev_7x7 (30) | v3 ens W=1000 | 30/30 | 1.3524 | 5.8 | |
   (v3 ens = v3, v3s1, v3s2 `--agg mean --amp --blend 0.05 --W 1000`, default retry, 0 retried.) bs 1000 vs bs 4000 on
   the 9 boards both solved: +0.50% (0 shorter / 5 equal / 4 longer). dev_6x6 board 6 is hard for DeepCubeA: 389 s at
   bs 4000 (next slowest 88 s); at bs 1000 the search grew past ~11 GB and was stopped at 162 s by a free-RAM guard, so
   the bs 1000 set stopped after 10 boards (3-minute rule). Python A* has no node or time cap: a hard board can use
   all RAM. Memory: one 7x7 board at bs 4000 peaks at ~7 GB; run one board per process (`dca_run_each.py`). In one
   long process (dev_7x7 boards 0-16) the search took 66 s/board vs 42 s for boards 17-29 run one per process, and
   the process had reached 12.5 GB when Claude Code's low-memory reaper stopped the shell (the orphaned search had to
   be killed by hand); different boards, so the per-process speedup is not a controlled comparison.
   Takeaway: on dev boards DeepCubeA is 3.9% (6x6) / 2.0% (7x7) shorter than the v3 ensemble at W=1000, at ~20x /
   ~10x the time per board; bs 1000 keeps most of the quality at ~1/4-1/7 of bs 4000's search time (mean without
   board 6 / median) but fails on the hardest board. Usable as an offline labeler for 6x6/7x7 training boards (with
   a per-board time and memory cap); it has no 8x8+ model.
   Round 3 with DeepCubeA labels / v6 (Dec 5-6 2026; one seed; code at 44817df, no other code changes; files
   `train/data/op3_*`, `path_op3_*`, `dev11_*`, `train/models/v6*`, `train/models/v3_eval_op3.json`; runners
   `train/data/op3_dca_run.sh`, `dca_run_skip.py`, `v6_train.sh`, `dev11_run.sh`, `op3_report.py`, local). Fresh TRAINING
   boards: `gen_data boards N 200 230N000000000` for N = 6, 7 -> `op3_boards_NxN.txt` (no repeats within them or with any
   other board file in train/data, train/ext, data). v3 ensemble `--agg mean --amp --blend 0.05 --W 1000` solve: 6x6
   200/200, 1.3596, 0 retried, 2.0 s/board; 7x7 200/200, 1.3661, 0 retried, 5.2 s/board. Cut at 0/40/60/80% (cut 0 = the
   start board). Every cut state re-solved by DeepCubeA (bs 1000, `--language python`) with `dca_run_skip.py`: 10 boards
   per process; a board whose search passes 120 s or that drives free RAM below 3 GB is killed; in a multi-board process
   the finished boards are kept and the unfinished ones (including the one running) are retried one per process; a
   single-board process that hits a guard skips its board (logged in `*.skipped`). The first attempt at 6x6 cut 0 was
   stopped by Claude Code's low-memory reaper (0 boards finished, orphaned 6.9 GB search killed by hand); rerun with the
   reaper off (`CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`). All DeepCubeA solutions replayed (`dca_convert.py`, and
   again in `onpolicy.py build`). Remainders = ours (original v3 ensemble suffix from the cut) vs DeepCubeA's from the
   same state, over the boards DeepCubeA solved; s/board = DeepCubeA's search time, mean [median].
   | Cut | 6x6 solved, skipped | s/board | ours vs DCA rem | DCA shorter | sh/eq/lo | 7x7 solved, skipped | s/board | ours vs DCA rem | DCA shorter | sh/eq/lo |
   |---|---|---|---|---|---|---|---|---|---|---|
   | 0 | 186/200, 14 (RAM) | 9.2 [8.8] | 182.32 vs 176.52 | 3.18% | 170/10/6 | 200/200, 0 | 17.0 [17.4] | 299.43 vs 293.00 | 2.15% | 156/13/31 |
   | 40 | 200/200, 0 | 5.3 [5.5] | 110.28 vs 108.62 | 1.51% | 108/91/1 | 200/200, 0 | 9.8 [10.1] | 179.66 vs 172.56 | 3.95% | 193/5/2 |
   | 60 | 200/200, 0 | 3.3 [3.3] | 73.57 vs 73.22 | 0.48% | 28/172/0 | 200/200, 0 | 6.4 [6.5] | 119.77 vs 116.87 | 2.42% | 135/62/3 |
   | 80 | 200/200, 0 | 1.5 [1.4] | 36.78 vs 36.78 | 0.00% | 0/200/0 | 200/200, 0 | 3.0 [3.0] | 59.90 vs 59.56 | 0.55% | 19/181/0 |
   Wall time per cut (80/60/40/0): 6x6 6.4 / 12.9 / 19.7 / 49.3 min, 7x7 11.8 / 23.7 / 35.1 / 60.1 min (3.7 h in all).
   All 14 skips are RAM-guard skips at 6x6 cut 0 (11 chunk kills; no board reached the 120 s cap). Free RAM outside
   DeepCubeA was only ~5-11 GB during that run (a browser held ~12 GB); at 7x7 nothing was skipped. The skipped boards are
   harder: our length 204.2, MD 152.8 vs 182.3 / 133.9 for the 186 solved ones (their 40/60/80% cuts were solved).
   `onpolicy.py build`: 6x6 "200 boards: original 183.8 moves (1.3596 x MD), best 178.2 (1.3181 x MD), improved on 179";
   506 paths (200 best / 179 abandoned / 127 resolve), 81,117 positions. 7x7 "original 299.4 moves (1.3661 x MD), best
   290.2 (1.3240 x MD), improved on 196"; 703 paths (200 / 196 / 307), 155,690 positions. check_data OK on both.
   (Round 2 with W=8000 re-solves from the v2 ensemble: 6x6 1.3614 -> 1.3492, 7x7 1.3817 -> 1.3634.)
   v6 = the exact v3 command (seed 0, `--keep-all`) plus `path_op3_6x6.bin@0.5 path_op3_7x7.bin@0.5`; no --rank, no
   consistency loss; 34.7 min (v3 35.6). End of training, v3 (`--eval-only` on v6's data; reproduces v3's logged last eval
   on every shared file) vs v6 (last eval). Upper files: start pred; over_label / mean_gap / bellman_mean / bellman_mae:
   | Metric | v3 | v6 |
   |---|---|---|
   | 4x4 MAE / within1 | 0.861 / 68% | 0.863 / 68% |
   | dca_5x5 (label 101.6) | 98.3; 0.34 / +0.01 / +0.12 / 0.54 | 98.7; 0.34 / -0.08 / +0.12 / 0.54 |
   | dca_6x6 (label 174.4) | 173.7; 0.53 / -1.26 / +0.22 / 0.63 | 173.7; 0.54 / -1.47 / +0.22 / 0.65 |
   | dca_7x7 (label 288.8) | 287.0; 0.59 / -1.55 / +0.40 / 0.85 | 287.4; 0.61 / -1.94 / +0.34 / 0.82 |
   | dca_8x8 (label 425.1) | 435.9; 0.71 / -5.07 / +0.55 / 1.10 | 436.5; 0.72 / -5.37 / +0.57 / 1.12 |
   | 10x10 (label 1026.7) | 993.7; 0.27 / +27.85 / +1.83 / 2.48 | 987.8; 0.22 / +29.90 / +2.00 / 2.67 |
   | op_8x8 (label 286.5) | 267.9; 0.23 / +10.07 / +1.82 / 2.41 | 267.7; 0.23 / +10.19 / +1.75 / 2.36 |
   | op2_6x6 (label 147.3) | 141.8; 0.11 / +3.84 / +0.26 / 0.73 | 142.1; 0.12 / +3.61 / +0.25 / 0.73 |
   | op2_7x7 (label 209.8) | 204.7; 0.24 / +3.33 / +0.45 / 0.93 | 204.3; 0.27 / +3.30 / +0.47 / 0.95 |
   | op2_8x8 (label 324.9) | 318.4; 0.27 / +3.71 / +0.63 / 1.15 | 319.8; 0.28 / +3.33 / +0.61 / 1.15 |
   | op3_6x6 (label 149.3) | 141.6; 0.12 / +3.40 / +0.16 / 0.63 | 149.0; 0.28 / +1.24 / +0.21 / 0.63 |
   | op3_7x7 (label 236.9) | 226.5; 0.20 / +5.17 / +0.27 / 0.82 | 236.1; 0.31 / +1.63 / +0.38 / 0.87 |
   | Korf-50 (report-only) MAE / bias | 3.34 / -2.98 | 3.05 / -2.50 |
   Search, single nets, `--amp --blend 0.05 --W 1000`, default retry (v3 6x6 = dev9, v3/v3s1/v3s2 8x8 = dev8, v3 7x7 run
   here); all solutions replayed (`compare.py`, and independently for the 8x8 combined row):
   | Set | v6: solved, moves/MD, retried, s/board | v3 | v3s1 | v3s2 | v6 vs v3 shorter / equal / longer |
   |---|---|---|---|---|---|
   | dev_6x6 (30) | 30/30, 1.3699, 0, 1.06 | 30/30, 1.3758, 0, 1.07 | | | 15 / 4 / 11 (-0.43%) |
   | dev_7x7 (30) | 30/30, 1.4050, 0, 2.19 | 30/30, 1.4132, 0, 2.23 | | | 17 / 1 / 12 (-0.58%) |
   | dev_8x8 (20) | 20/20, 1.4891, 0, 4.55 | 20/20, 1.4717, 0, 4.51 | 20/20, 1.4660, 0, 4.48 | 20/20, 1.5052, 0, 4.60 | 8 / 1 / 11 (+1.18%) |
   | dev2_8x8 (40) | 40/40, 1.4632, 0, 3.77 | 40/40, 1.4559, 0, 3.72 | 40/40, 1.4550, 0, 3.70 | 40/40, 1.4787, 0, 3.79 | 17 / 2 / 21 (+0.50%) |
   | 8x8 combined (60) | 60/60, 1.4718, 0, 4.03 | 60/60, 1.4612, 0, 3.98 | 60/60, 1.4587, 0, 3.96 | 60/60, 1.4876, 0, 4.06 | 25 / 3 / 32 (+0.73%) |
   Mean moves, 60 8x8 boards: v6 483.50, v3 480.00, v3s1 479.17, v3s2 488.67 (v6 vs v3s1 +0.90%, 27 / 2 / 31; vs v3s2
   -1.06%, 34 / 4 / 22).
   Takeaway: DeepCubeA re-solves improve our own beam's 6x6/7x7 solutions by 3.1% / 3.1% per board (round 2 with our
   W=8000 beam: 0.9% / 1.3%), almost all from cuts at 0-40% (at 80% it matches our remainder on 200/200 6x6 boards). v6
   learns the new labels on held-out op3 positions (start pred 141.6 -> 149.0 vs label 149.3 at 6x6, 226.5 -> 236.1 vs
   236.9 at 7x7) and Korf-50 improves (3.34 -> 3.05), with every other label metric unchanged. Search barely moves:
   -0.43% (6x6) and -0.58% (7x7) on 30 dev boards each, +0.73% at 8x8, all inside the 2% seed spread. One seed only.
   2x2 cross-test (Dec 6 2026; dev boards only; code at 3e5c8fd; files `train/data/xs_*`, runner `xs_run.sh`, report
   `xs_report.py`, local). {our v3 ensemble, DeepCubeA's net} x {our beam, DeepCubeA's weighted A*}. `train/xsearch.py
   astar` runs the fork's own AStar class (weight 0.8, batch 1000) with either heuristic; `beam_gpu.py --model dca:FORK`
   puts DeepCubeA's net in our beam. Harness check: xsearch with DeepCubeA's net on dev_6x6 boards 0-4 reproduces the
   fork's bs 1000 run exactly (171/197/188/171/179, identical solution strings). New cells: DeepCubeA's net in our beam
   `--blend 0 --amp`, W=1000 and 4000, default retry (0 retried in all four runs); our v3 ensemble (v3, v3s1, v3s2, mean)
   in DeepCubeA's A* `--blend 0 --amp --time-cap 120`, 10 boards per process (first chunk 10/10 solved, so no blend 0.05
   run; slowest board 15.0 s at 6x6, 23.4 s at 7x7; free RAM stayed above 3.5 GB). Existing cells: our beam + v3 ensemble
   = dev6 (6x6 W=1000), dev7 (6x6 W=4000), `dca_v3ens_7x7` (7x7 W=1000); DeepCubeA A* + net = the feasibility runs above.
   All solutions replayed (`xs_report.py`). moves/MD over each run's solved boards; s/board = beam_gpu wall per board, or
   per-board search time for A*, mean [median]; vs DCA = board by board against DeepCubeA's own bs 4000 solution (change =
   ratio of summed moves).
   | Size | Search \ net | v3 ensemble: solved, moves/MD, s/board | DeepCubeA's net: solved, moves/MD, s/board |
   |---|---|---|---|
   | 6x6 | our beam W=1000 | 30/30, 1.3558, 2.5 | 30/30, 1.3045, 1.15 |
   | 6x6 | our beam W=4000 | 30/30, 1.3324, 7.9 | 30/30, 1.2977, 4.17 |
   | 6x6 | DCA A* bs 1000 | 30/30, 1.3494, 9.3 [8.8] | 9/10 (first 10), 1.3005, 11.3 [6.3] |
   | 6x6 | DCA A* bs 4000 | | 30/30, 1.3036, 57.8 [44.8] |
   | 7x7 | our beam W=1000 | 30/30, 1.3524, 5.8 | 30/30, 1.3450, 2.31 |
   | 7x7 | our beam W=4000 | | 30/30, 1.3255, 8.67 |
   | 7x7 | DCA A* bs 1000 | 30/30, 1.3570, 17.8 [17.1] | |
   | 7x7 | DCA A* bs 4000 | | 30/30, 1.3252, 55.7 [49.9] |
   vs DeepCubeA bs 4000, shorter / equal / longer (change):
   | Cell | 6x6 (30) | 7x7 (30) |
   |---|---|---|
   | our beam + DCA net W=1000 | 2 / 21 / 7 (+0.07%) | 3 / 1 / 26 (+1.50%) |
   | our beam + DCA net W=4000 | 4 / 26 / 0 (-0.45%) | 0 / 29 / 1 (+0.02%) |
   | DCA A* + v3 ens bs 1000 | 0 / 2 / 28 (+3.52%) | 4 / 4 / 22 (+2.40%) |
   | our beam + v3 ens W=1000 (existing) | 1 / 1 / 28 (+4.01%) | 5 / 1 / 24 (+2.05%) |
   (6x6 first 10 vs DeepCubeA bs 1000, 9 boards both solved: beam + DCA net W=1000 1 / 8 / 0, W=4000 4 / 5 / 0, A* + v3
   ens 0 / 0 / 9. A* + v3 ens solves board 6, which DeepCubeA bs 1000 did not finish, in 10.0 s.)
   Same net, other search: v3 ensemble in DCA A* vs in our beam W=1000: 6x6 13 / 9 / 8 (-0.47%), 7x7 13 / 5 / 12 (+0.34%).
   Same search, other net: DeepCubeA's net vs v3 ensemble in our beam W=1000: 6x6 28 / 2 / 0 (-3.78%), 7x7 18 / 3 / 9 (-0.54%).
   Takeaway: the gap to DeepCubeA is the net, not the search. Our beam with DeepCubeA's net matches DeepCubeA's own
   A* (6x6 W=4000 1.2977 vs 1.3036, never longer; 7x7 W=4000 1.3255 vs 1.3252, equal on 29/30) at 1/14 / 1/6 of its search
   time per board, while our ensemble in DeepCubeA's A* is no better than in our beam (-0.47% / +0.34%). At 7x7 W=1000,
   DeepCubeA's net in our beam is only 0.54% shorter than our ensemble; going to W=4000 shortens its solutions by 1.45%
   (1.3450 -> 1.3255; our ensemble at 6x6 gains 1.73% from the same step). Whether the 7x7 gap between the nets grows with
   width is open: v3 ensemble at 7x7 W=4000 not run.
   v7 distillation test (Dec 6 2026; one seed; dev boards only; code at 5f9c366; files `train/models/v7*`,
   `train/models/v{6,3}_eval_teacher.json`, `train/data/dev12_*`; runners `train/data/v7_train.sh`, `dev12_run.sh`,
   `v7_report.py`, local). `train.py --teacher dca:FORK` (`--teacher-sizes` 6,7, `--teacher-weight` 1, `--teacher-offpath`
   0.5): on every batch of a teacher size, each position (swapped for a random legal neighbour with probability 0.5) gets
   DeepCubeA's net's cost-to-go as a Huber target (delta 2), on top of the usual upper-bound loss. New eval metrics per
   teacher-size upper file: teacher_mae / teacher_bias = net - teacher on validation positions; child_top1 = share of
   positions where net and teacher pick the same best child; child_pairs = share of child pairs (that the teacher orders
   by > 0.5) ordered the same way. v6 / v3 baselines = v6's data arguments plus `--teacher`, `--eval-only`. v7 = the exact
   v6 command (seed 0, `--keep-all`) plus `--teacher dca:FORK`: 52.5 min (v6 34.7), ~63 s per 2000 steps (first window
   71 s); teacher_loss 42.4 (first 2000 steps) -> 26.7 (last), flat at 27-28 from step 20k.
   DeepCubeA's net predicts far above the known solution lengths on our upper files: v6 and v3 sit 9-11 moves below
   the teacher at 6x6 and 40-52 below at 7x7 while staying close to the labels, so the teacher target and the upper-bound
   labels conflict, most at 7x7. End of training (start pred (label); over_label; teacher_mae / teacher_bias / child_top1 /
   child_pairs):
   | File | v3 | v6 | v7 |
   |---|---|---|---|
   | dca_6x6 | 173.7 (174.4); 0.53; 10.27 / -10.20 / 0.766 / 0.827 | 173.7; 0.54; 10.23 / -10.12 / 0.762 / 0.830 | 184.6; 0.81; 4.94 / -4.23 / 0.690 / 0.741 |
   | op2_6x6 | 141.8 (147.3); 0.11; 10.52 / -10.47 / 0.730 / 0.810 | 142.1; 0.12; 10.30 / -10.22 / 0.738 / 0.812 | 148.2; 0.51; 5.28 / -4.94 / 0.705 / 0.761 |
   | op3_6x6 | 141.6 (149.3); 0.12; 11.17 / -11.12 / 0.774 / 0.825 | 149.0; 0.28; 9.04 / -8.93 / 0.753 / 0.826 | 154.4; 0.64; 4.93 / -4.55 / 0.708 / 0.761 |
   | dca_7x7 | 287.0 (288.8); 0.59; 52.18 / -52.10 / 0.699 / 0.784 | 287.4; 0.61; 52.22 / -52.18 / 0.708 / 0.790 | 510.9; 0.87; 32.08 / -31.35 / 0.643 / 0.683 |
   | op2_7x7 | 204.7 (209.8); 0.24; 40.83 / -40.62 / 0.649 / 0.762 | 204.3; 0.27; 40.46 / -40.13 / 0.647 / 0.756 | 287.7; 0.62; 25.51 / -25.05 / 0.634 / 0.695 |
   | op3_7x7 | 226.5 (236.9); 0.20; 49.91 / -49.88 / 0.692 / 0.779 | 236.1; 0.31; 45.66 / -45.59 / 0.684 / 0.770 | 366.3; 0.67; 28.71 / -27.86 / 0.625 / 0.681 |
   | 4x4 MAE / within1 | 0.861 / 68% | 0.863 / 68% | 0.833 / 68% |
   | dca_8x8 (425.1) | 435.9; 0.71 | 436.5; 0.72 | 437.4; 0.73 |
   | op_8x8 (286.5) | 267.9; 0.23 | 267.7; 0.23 | 265.7; 0.25 |
   | op2_8x8 (324.9) | 318.4; 0.27 | 319.8; 0.28 | 317.3; 0.29 |
   | Korf-50 (report-only) MAE / bias | 3.34 / -2.98 | 3.05 / -2.50 | 3.03 / -2.57 |
   During training v7's child agreement with the teacher peaks at the first eval and then falls: dca_6x6 top1 / pairs
   0.785 / 0.836 at step 2k (above v6), 0.765 / 0.812 at 10k, 0.721 / 0.762 at 20k, 0.690 / 0.741 at 100k; dca_7x7
   0.747 / 0.823 at 2k, 0.652 / 0.693 at 20k, 0.643 / 0.683 at 100k. Its dca_7x7 start prediction jumps between steps 10k
   and 20k (306.4 -> 468.9) and ends at 510.9.
   Search, single nets, `--amp --W 1000`, default retry (v6 = dev11, v3 = dev9 / dev11 7x7 / dev8, DeepCubeA's net in our
   beam = xs W=1000 `--blend 0`); all solutions replayed (`v7_report.py`, and `compare.py` for two rows):
   | Set | v7 blend 0.05 | v7 blend 0 | v6 | v3 | DCA net in beam |
   |---|---|---|---|---|---|
   | dev_6x6 (30) | 30/30, 1.3924, 0, 1.09 | 30/30, 1.4148, 0, 1.10 | 30/30, 1.3699, 0, 1.06 | 30/30, 1.3758, 0, 1.07 | 30/30, 1.3045, 0, 1.15 |
   | dev_7x7 (30) | 30/30, 1.5165, 0, 2.45 | 30/30, 1.5449, 0, 2.52 | 30/30, 1.4050, 0, 2.19 | 30/30, 1.4132, 0, 2.23 | 30/30, 1.3450, 0, 2.31 |
   | dev_8x8 (20) | 20/20, 1.4933, 0, 4.61 | | 20/20, 1.4891, 0, 4.55 | 20/20, 1.4717, 0, 4.51 | |
   | dev2_8x8 (40) | 40/40, 1.4836, 0, 3.79 | | 40/40, 1.4632, 0, 3.77 | 40/40, 1.4559, 0, 3.72 | |
   | 8x8 combined (60) | 60/60, 1.4869, 0, 4.06 | | 60/60, 1.4718, 0, 4.03 | 60/60, 1.4612, 0, 3.98 | |
   (solved, moves/MD, retried, s/board.) Shorter / equal / longer:
   | Set | v7 b0.05 vs v6 | v7 b0 vs v6 | v7 b0.05 vs DCA net in beam | v7 b0 vs DCA net in beam |
   |---|---|---|---|---|
   | dev_6x6 | 8 / 4 / 18 (+1.64%) | 4 / 3 / 23 (+3.28%) | 0 / 0 / 30 (+6.73%) | 0 / 0 / 30 (+8.45%) |
   | dev_7x7 | 1 / 0 / 29 (+7.94%) | 0 / 0 / 30 (+9.96%) | 0 / 0 / 30 (+12.75%) | 0 / 0 / 30 (+14.86%) |
   | 8x8 combined | 21 / 2 / 37 (+1.02%) | | | |
   Mean moves, 60 8x8 boards: v7 488.43, v6 483.50, v3 480.00.
   Takeaway: plain distillation as implemented makes search worse at every size: +1.6% at 6x6 and +7.9% at 7x7 vs v6
   (blend 0.05; blend 0 is worse again), +1.0% at 8x8 (not distilled). v7 moves toward the teacher's values (teacher_mae
   roughly halved) but agrees less with the teacher on which child is best (6x6 top1 0.76 -> 0.69, 7x7 0.71 -> 0.64), and
   its 7x7 start predictions end far above the labels (510.9 vs 288.8). DeepCubeA's values sit well above our upper-bound
   labels, so the two losses pull against each other and the net matches neither in ordering. One seed only.
   v8 order distillation: with labels vs ordering only (Dec 6 2026; one seed each; dev boards only; code at 918560e;
   files `train/models/v8*`, `train/models/v{6,7}_eval_teacher2.json`, `train/data/dev14_*`; runners `train/data/v8_train.sh`,
   `v8ab_train.sh`, `dev14_run.sh`, `v8_report.py`, local). `train.py --teacher-mode order` (`--teacher-frac` 0.25,
   `--teacher-tau` 1): for a quarter of each teacher-size batch, all distinct positions two moves away are scored by both
   nets, and every pair the teacher orders by > 0.5 gets softplus((h_better - h_worse) / tau). This is scale-free, so it
   does not copy DeepCubeA's inflated values. New eval metric grand_pairs = share of those pairs ordered as the teacher does
   (first 500 validation positions). `--label-weight` (default 1) scales the exact/upper-bound label loss.
   Stopped run: v8 = the exact v6 command plus `--teacher dca:FORK --teacher-mode order`, 100k steps, took ~150 s per
   2000 steps (v6 ~41, v7 ~63), projecting ~127 min, over the 2-hour limit, so it was stopped at step 8k (its v8.pt is
   that partial save). Replaced by two 30k-step runs. The LR schedule is a cosine over `--steps`, so a 30k run is fully
   annealed at 30k and its evals differ from the stopped 100k run's at the same steps; A vs v6 therefore also compares
   30k vs 100k steps of training.
   v8a (A) = the exact v6 command (seed 0, `--keep-all`) plus `--teacher dca:FORK --teacher-mode order --steps 30000`:
   38.4 min (~152 s per 2000 steps). v8b (B, ordering only) = `--upper` with only the v6 command's 6x6/7x7 files
   (path_dca_6x6/7x7@0.5, path_op2_6x6/7x7@0.3, path_op3_6x6/7x7@0.5), no `--exact`, `--label-weight 0`, same teacher
   flags, 30k steps, seed 0: 81.5 min (~320 s per 2000 steps: every batch is a teacher-size batch). B's values have no
   anchor and drift upward (dca_6x6 / dca_7x7 teacher_bias +65 / +76 at 2k, +220 / +310 at 30k), so B is searched only at
   blend 0, where the layered beam uses only the ordering. v6 / v7 baselines = v8's data arguments plus `--teacher`,
   `--eval-only` (v6 reproduces its earlier teacher metrics).
   Agreement with the teacher on dca_6x6 / dca_7x7 validation positions, grand_pairs / child_pairs / child_top1:
   | Run, step | dca_6x6 | dca_7x7 |
   |---|---|---|
   | v6 (100k) | 0.810 / 0.830 / 0.762 | 0.794 / 0.790 / 0.708 |
   | v7 (100k) | 0.711 / 0.741 / 0.690 | 0.648 / 0.683 / 0.643 |
   | v8 stopped 2k / 4k / 6k / 8k | 0.823 0.824 0.816 0.813 / 0.840 0.849 0.843 0.834 / 0.786 0.794 0.788 0.779 | 0.834 0.842 0.822 0.807 / 0.829 0.830 0.810 0.798 / 0.758 0.757 0.744 0.728 |
   | A 2k | 0.823 / 0.844 / 0.800 | 0.834 / 0.826 / 0.765 |
   | A 4k | 0.824 / 0.846 / 0.808 | 0.822 / 0.818 / 0.758 |
   | A 6k | 0.826 / 0.848 / 0.788 | 0.810 / 0.806 / 0.735 |
   | A 8k | 0.822 / 0.840 / 0.779 | 0.801 / 0.798 / 0.736 |
   | A 10k | 0.819 / 0.836 / 0.778 | 0.810 / 0.810 / 0.730 |
   | A 12k / 14k / 16k / 18k | 0.819 0.821 0.821 0.826 / 0.832 0.832 0.839 0.836 / 0.764 0.765 0.772 0.767 | 0.790 0.795 0.810 0.803 / 0.788 0.789 0.800 0.798 / 0.708 0.714 0.731 0.725 |
   | A 20k / 22k / 24k / 26k / 28k | 0.824 0.826 0.826 0.828 0.827 / 0.835 0.838 0.836 0.837 0.837 / 0.768 0.769 0.769 0.766 0.767 | 0.802 0.797 0.803 0.800 0.799 / 0.794 0.791 0.795 0.793 0.795 / 0.725 0.726 0.729 0.733 0.733 |
   | A 30k | 0.827 / 0.836 / 0.765 | 0.799 / 0.795 / 0.734 |
   | B 2k | 0.896 / 0.919 / 0.880 | 0.895 / 0.900 / 0.870 |
   | B 4k | 0.911 / 0.929 / 0.911 | 0.906 / 0.913 / 0.883 |
   | B 6k / 8k / 10k | 0.910 0.911 0.916 / 0.932 0.931 0.933 / 0.920 0.908 0.915 | 0.910 0.911 0.914 / 0.915 0.918 0.917 / 0.891 0.894 0.890 |
   | B 12k / 14k / 16k / 18k | 0.917 0.918 0.923 0.923 / 0.937 0.937 0.938 0.939 / 0.916 0.916 0.917 0.927 | 0.917 0.915 0.918 0.917 / 0.920 0.919 0.925 0.924 / 0.896 0.898 0.908 0.900 |
   | B 20k / 22k / 24k / 26k / 28k | 0.923 0.924 0.924 0.925 0.925 / 0.940 0.938 0.937 0.937 0.938 / 0.919 0.923 0.919 0.928 0.930 | 0.918 0.921 0.918 0.919 0.919 / 0.923 0.924 0.924 0.923 0.925 / 0.904 0.905 0.906 0.902 0.905 |
   | B 30k | 0.925 / 0.938 / 0.930 | 0.918 / 0.923 / 0.903 |
   teacher_loss (mean over each 2000-step window): A 0.462 (first) -> 0.411 (last), flat at 0.40-0.44 throughout; B 0.308 -> 0.117.
   End of training, other metrics. Upper files: start pred (label); over_label; teacher_bias:
   | Metric | A (v8a) | B (v8b) | v6 | v7 |
   |---|---|---|---|---|
   | dca_6x6 | 174.5 (174.4); 0.55; -10.25 | 623.9; 0.99; +219.48 | 173.7; 0.54; -10.12 | 184.6; 0.81; -4.23 |
   | op2_6x6 | 143.3 (147.3); 0.14; -9.96 | 496.0; 0.99; +184.61 | 142.1; 0.12; -10.22 | 148.2; 0.51; -4.94 |
   | op3_6x6 | 149.3 (149.3); 0.28; -8.90 | 509.3; 0.99; +197.51 | 149.0; 0.28; -8.93 | 154.4; 0.64; -4.55 |
   | dca_7x7 | 287.3 (288.8); 0.62; -51.85 | 1019.0; 0.99; +309.60 | 287.4; 0.61; -52.18 | 510.9; 0.87; -31.35 |
   | op2_7x7 | 203.5 (209.8); 0.27; -40.48 | 692.6; 0.99; +247.25 | 204.3; 0.27; -40.13 | 287.7; 0.62; -25.05 |
   | op3_7x7 | 235.2 (236.9); 0.32; -45.15 | 803.8; 0.99; +291.13 | 236.1; 0.31; -45.59 | 366.3; 0.67; -27.86 |
   | grand_pairs op2 / op3, 6x6 | 0.788 / 0.816 | 0.907 / 0.931 | 0.780 / 0.797 | 0.695 / 0.701 |
   | grand_pairs op2 / op3, 7x7 | 0.771 / 0.764 | 0.901 / 0.905 | 0.747 / 0.755 | 0.667 / 0.673 |
   | 4x4 MAE / within1 | 0.852 / 68% | (not trained) | 0.863 / 68% | 0.833 / 68% |
   | dca_8x8 (425.1); op_8x8 (286.5); op2_8x8 (324.9) | 441.2, 0.69; 266.4, 0.21; 318.6, 0.25 | (not trained) | 436.5, 0.72; 267.7, 0.23; 319.8, 0.28 | 437.4, 0.73; 265.7, 0.25; 317.3, 0.29 |
   | Korf-50 (report-only) MAE / bias | 3.13 / -2.67 | 238.22 / +238.22 | 3.05 / -2.50 | 3.03 / -2.57 |
   Search, single nets, `--amp --W 1000`, default retry (v6 = dev11, v3 = dev9 / dev11 7x7 / dev8, v7 = dev12, DeepCubeA's net
   in our beam = xs W=1000 `--blend 0`); 0 retried in every run; all solutions replayed (`v8_report.py` via `compare.py`):
   | Set | A blend 0.05 | A blend 0 | B blend 0 | v6 | v3 | v7 blend 0.05 | DCA net in beam |
   |---|---|---|---|---|---|---|---|
   | dev_6x6 (30) | 30/30, 1.3592, 1.07 | 30/30, 1.3616, 1.08 | 30/30, 1.3289, 1.07 | 30/30, 1.3699, 1.06 | 30/30, 1.3758, 1.07 | 30/30, 1.3924, 1.09 | 30/30, 1.3045, 1.15 |
   | dev_7x7 (30) | 30/30, 1.4050, 2.24 | 30/30, 1.4267, 2.27 | 30/30, 1.3649, 2.15 | 30/30, 1.4050, 2.19 | 30/30, 1.4132, 2.23 | 30/30, 1.5165, 2.45 | 30/30, 1.3450, 2.31 |
   | dev_8x8 (20) | 20/20, 1.5082, 4.67 | | | 20/20, 1.4891, 4.55 | 20/20, 1.4717, 4.51 | 20/20, 1.4933, 4.61 | |
   | dev2_8x8 (40) | 40/40, 1.5124, 3.91 | | | 40/40, 1.4632, 3.77 | 40/40, 1.4559, 3.72 | 40/40, 1.4836, 3.79 | |
   | 8x8 combined (60) | 60/60, 1.5110 | | | 60/60, 1.4718 | 60/60, 1.4612 | 60/60, 1.4869 | |
   (solved, moves/MD, s/board.) Shorter / equal / longer:
   | Set | A b0.05 vs v6 | A b0 vs v6 | B vs v6 | B vs DCA net in beam | B vs A b0.05 |
   |---|---|---|---|---|---|
   | dev_6x6 | 14 / 6 / 10 (-0.78%) | 15 / 4 / 11 (-0.61%) | 27 / 0 / 3 (-2.99%) | 1 / 4 / 25 (+1.87%) | 23 / 7 / 0 (-2.23%) |
   | dev_7x7 | 15 / 3 / 12 (+0.00%) | 8 / 2 / 20 (+1.54%) | 22 / 3 / 5 (-2.85%) | 5 / 2 / 23 (+1.48%) | 25 / 2 / 3 (-2.85%) |
   | 8x8 combined | 15 / 2 / 43 (+2.66%) | | | | |
   (A blend 0.05 at dev_7x7 sums to the same 9194 moves as v6, with different per-board lengths, checked.) Mean moves, 60
   8x8 boards: A 496.37, v7 488.43, v6 483.50, v3 480.00. v6 vs DCA net in beam: +5.01% (6x6), +4.45% (7x7).
   Takeaway: ordering-only training (B) gives the first clear search gain over v6 at 6x6/7x7: -2.99% (27 / 0 / 3) and
   -2.85% (22 / 3 / 5) on 30 dev boards each, closing 63% / 67% of the gap to DeepCubeA's net in our beam (+5.01% -> +1.87% at
   6x6, +4.45% -> +1.48% at 7x7). B agrees with the teacher far more than any net trained with labels (grand_pairs
   0.925 / 0.918 vs v6 0.810 / 0.794; child_top1 0.930 / 0.903 vs 0.762 / 0.708) but its values have no scale (start
   predictions 3.5x the labels, Korf-50 mean 339 vs 100.78), so it only works where the beam uses ordering alone (blend 0,
   no width schedule), and it covers only 6x6/7x7. With the labels in the loss (A), agreement ends barely above v6
   (grand_pairs +0.017 / +0.005; teacher_loss flat at ~0.41 vs B's 0.12) and search is unchanged at 6x6/7x7 (-0.78% /
   +0.00%, blend 0.05) and worse at 8x8 (+2.66%), where the 30k-vs-100k training length is a confound. The stopped
   100k-step v8 showed the same pattern as A over its first 8k steps. One seed each.
   v8b transfer and width (Dec 6 2026; dev boards only; no code changes; files `train/data/dev15_*`; runner
   `dev15_run.sh`, report `dev15_report.py`, local). v8b.pt (ordering only, trained on 6x6/7x7 only), single net, `--amp
   --blend 0`, default retry; 0 retried in every run; all solutions replayed (`dev15_report.py` via `compare.py`).
   8x8 transfer, W=1000 (others: v6 = dev11, v3 = dev8, v7 / A blend 0.05 = dev12 / dev14):
   | Set | B blend 0 | v6 | v3 | v7 blend 0.05 | A blend 0.05 | B vs v6 | B vs v3 |
   |---|---|---|---|---|---|---|---|
   | dev_8x8 (20) | 20/20, 1.4165, 4.26 | 20/20, 1.4891, 4.55 | 20/20, 1.4717, 4.51 | 20/20, 1.4933, 4.61 | 20/20, 1.5082, 4.67 | 19 / 1 / 0 (-4.88%) | 18 / 1 / 1 (-3.76%) |
   | dev2_8x8 (40) | 40/40, 1.4143, 3.59 | 40/40, 1.4632, 3.77 | 40/40, 1.4559, 3.72 | 40/40, 1.4836, 3.79 | 40/40, 1.5124, 3.91 | 33 / 1 / 6 (-3.34%) | 32 / 1 / 7 (-2.86%) |
   | 8x8 combined (60) | 60/60, 1.4150 | 60/60, 1.4718 | 60/60, 1.4612 | 60/60, 1.4869 | 60/60, 1.5110 | 52 / 2 / 6 (-3.86%) | 50 / 2 / 8 (-3.16%) |
   (solved, moves/MD, s/board.) Mean moves, 60 8x8 boards: B 464.83, v3 480.00, v6 483.50, v7 488.43, A 496.37 (B vs v7
   55 / 2 / 3, -4.83%; vs A 53 / 1 / 6, -6.35%). For reference, earlier runs on the same 60 boards: v3 ensemble (3 nets,
   W=1000, dev6) 1.3965 (mean 458.77, 10.6 s/board); v3w (4x params) 1.4435.
   Width, W=4000, 6x6 / 7x7 (DeepCubeA's net in our beam = xs runs `--blend 0`; DeepCubeA A* bs 4000 = the feasibility runs,
   its search time per board; v3 ensemble W=4000 = dev7, 6x6 only):
   | Run | dev_6x6: solved, moves/MD, s/board | dev_7x7: solved, moves/MD, s/board |
   |---|---|---|
   | B W=1000 (dev14) | 30/30, 1.3289, 1.07 | 30/30, 1.3649, 2.15 |
   | B W=4000 | 30/30, 1.3163, 3.09 | 30/30, 1.3447, 7.42 |
   | DCA net in our beam W=4000 | 30/30, 1.2977, 4.17 | 30/30, 1.3255, 8.67 |
   | DCA A* bs 4000 | 30/30, 1.3036, 57.8 | 30/30, 1.3252, 55.7 |
   | v3 ensemble W=4000 | 30/30, 1.3324, 7.9 | |
   B W=4000 vs each, shorter / equal / longer:
   | vs | dev_6x6 | dev_7x7 |
   |---|---|---|
   | B W=1000 | 20 / 9 / 1 (-0.95%) | 25 / 2 / 3 (-1.48%) |
   | DCA net in our beam W=4000 | 0 / 8 / 22 (+1.43%) | 5 / 4 / 21 (+1.45%) |
   | DCA A* bs 4000 | 2 / 8 / 20 (+0.97%) | 5 / 4 / 21 (+1.48%) |
   | v3 ensemble W=4000 | 20 / 5 / 5 (-1.21%) | |
   (B W=1000 vs DCA net in our beam W=4000: 0 / 3 / 27 (+2.41%) at 6x6, 1 / 2 / 27 (+2.97%) at 7x7; vs DCA A* bs 4000 +1.95% /
   +3.00%; vs v3 ensemble W=4000 at 6x6: 11 / 7 / 12 (-0.26%).)
   Takeaway: B's ordering transfers to 8x8, a size it never saw: -3.86% vs v6 and -3.16% vs v3 on 60 dev boards, shorter on
   52 / 50 of them, outside the 2% seed spread among v3 seeds; the single net is 1.3% behind the 3-net v3 ensemble at about
   a third of its time per board. Width helps B about as much as it helps DeepCubeA's net (W=1000 -> 4000: -0.95% / -1.48%
   vs -0.52% / -1.45%), so the gap to DeepCubeA's net in our beam stays about the same (6x6 +1.87% -> +1.43%, 7x7 +1.48% ->
   +1.45%). At 6x6, B at W=1000 matches the v3 ensemble at W=4000 (-0.26%) at 1/7 of its time per board. One seed.
   v9: ordering-only on 4x4-7x7, 3 seeds, ensemble (Dec 6-7 2026; dev boards only plus a report-only head-to-head; code at
   9bad2a1, no code changes after it; files `train/models/v9*`, `train/data/dev16_*`, `train/data/h2h_v9ens_*`; runners
   `train/data/v9_train.sh`, `dev16_run.sh`, report `dev16_report.py`, local). v9 / v9s1 / v9s2 = v8b's recipe (`--label-weight 0
   --teacher dca:FORK --teacher-mode order`, 30k steps) with the teacher on all four DeepCubeA sizes: `--exact exact4.bin
   --exact-share 0.15`, `--upper` v8b's 6x6/7x7 files plus path_dca_5x5@0.5, `--teacher-sizes 4,5,6,7`, seeds 0/1/2 (with label
   weight 0 these files supply positions only): 70.3 / 67.9 / 60.9 min. The first v9s2 run was stopped by Claude Code's
   low-memory reaper at ~10k steps (partial files kept in `train/models/v9s2_reaped/`); v9s2 was retrained from scratch with
   the same command and the reaper off (`CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`). Ensemble: `beam_gpu.py --agg smean`
   divides each member's predictions by that member's std over one board's positions in the current beam layer, then
   averages (ordering-only nets have arbitrary, different scales). Its statistics were made per board, so a board's beam does
   not depend on the other boards in its batch, before any v9 search ran (9bad2a1).
   End of training, v9 / v9s1 / v9s2 (v8b at 30k for reference), grand_pairs / child_pairs / child_top1:
   dca_5x5 0.893 / 0.926 / 0.934, 0.896 / 0.926 / 0.917, 0.898 / 0.925 / 0.922 (v8b: not trained on 5x5);
   dca_6x6 0.924 / 0.940 / 0.923, 0.923 / 0.937 / 0.917, 0.922 / 0.942 / 0.911 (v8b 0.925 / 0.938 / 0.930);
   dca_7x7 0.923 / 0.929 / 0.921, 0.918 / 0.923 / 0.916, 0.925 / 0.922 / 0.913 (v8b 0.918 / 0.923 / 0.903).
   Values have no scale, as with v8b: dca_7x7 start pred 1003 / 988 / 1018 (label 288.8), Korf-50 mean 301 / 304 / 311.
   Search, `--amp --blend 0 --W 1000`, default retry (ens = v9, v9s1, v9s2 `--agg smean`; B = v8b, dev14 / dev15; v3 ens = dev6 /
   `dca_v3ens_7x7` / dev16 at 10x10, `--agg mean --blend 0.05`). All boards solved in every run; 0 retried except v9 on dev_8x8
   (1); all solutions replayed (`dev16_report.py`). moves/MD (s/board):
   | Set | v9 | v9s1 | v9s2 | v9 ens | B | v3 ens |
   |---|---|---|---|---|---|---|
   | dev_6x6 (30) | 1.3270 (1.03) | 1.3275 (1.03) | 1.3245 (1.02) | 1.3206 (2.67) | 1.3289 (1.07) | 1.3558 (2.50) |
   | dev_7x7 (30) | 1.3631 (2.13) | 1.3570 (2.13) | 1.3606 (2.13) | 1.3588 (6.15) | 1.3649 (2.15) | 1.3524 (5.81) |
   | dev_8x8 (20) | 1.4268 (6.12) | 1.4101 (4.17) | 1.4271 (4.32) | 1.4122 (12.74) | 1.4165 (4.26) | 1.4083 (11.72) |
   | dev2_8x8 (40) | 1.4126 (3.54) | 1.4111 (3.48) | 1.4221 (3.59) | 1.4032 (10.64) | 1.4143 (3.59) | 1.3907 (10.07) |
   | 8x8 combined (60) | 1.4174 | 1.4108 | 1.4237 | 1.4062 | 1.4150 | 1.3965 |
   | dev_10x10 (10) | | | | 1.4686 (41.5) | | 1.4807 (39.3) |
   (dev_10x10 for reference: baseline W=10000 1.5744, v1 W=4000 blend 0.05 1.7727.) Shorter / equal / longer:
   | Set | ens vs v3 ens | ens vs B | ens vs single seeds v9 / v9s1 / v9s2 | single seeds vs B |
   |---|---|---|---|---|
   | dev_6x6 | 25 / 2 / 3 (-2.59%) | 16 / 11 / 3 (-0.62%) | -0.48% / -0.51% / -0.29% | -0.15% / -0.11% / -0.33% |
   | dev_7x7 | 13 / 3 / 14 (+0.47%) | 16 / 6 / 8 (-0.45%) | -0.31% / +0.14% / -0.13% | -0.13% / -0.58% / -0.31% |
   | 8x8 combined | 24 / 5 / 31 (+0.69%) | 30 / 5 / 25 (-0.62%) | -0.79% / -0.32% / -1.23% | +0.16% / -0.30% / +0.62% |
   | dev_10x10 | 5 / 0 / 5 (-0.82%) | | | |
   (ens vs DeepCubeA's net in our beam at W=1000: 6x6 4 / 7 / 19 (+1.23%), 7x7 6 / 3 / 21 (+1.02%). Spread among the three v9
   seeds: 0.2% at 6x6, 0.45% at 7x7, 0.9% at 8x8; v3 seeds 2.0% at 8x8.)
   Width, v9 ens W=4000 (dev_6x6 / dev_7x7): 30/30, 1.3114, 10.34 s/board / 30/30, 1.3350, 24.47 s/board; vs ens W=1000
   13 / 16 / 1 (-0.70%) / 22 / 6 / 2 (-1.75%); vs B W=4000 11 / 16 / 3 (-0.37%) / 20 / 3 / 7 (-0.73%); vs DeepCubeA's net in our
   beam W=4000 0 / 12 / 18 (+1.05%) / 6 / 8 / 16 (+0.71%); vs DeepCubeA A* bs 4000 2 / 13 / 15 (+0.60%) / 6 / 7 / 17 (+0.74%);
   vs v3 ens W=4000 (6x6 only) 21 / 8 / 1 (-1.58%).
   Head-to-head (report-only), v9 ens W=1000, first 50 boards of the DeepCubeA test split, replayed by `compare.py`:
   | Size | ours solved, mean, moves/MD | DeepCubeA mean, moves/MD | vs DeepCubeA sh / eq / lo | v3 ens mean (h2h runs) | vs v3 ens sh / eq / lo | s/board |
   |---|---|---|---|---|---|---|
   | 6x6 | 50/50, 181.80, 1.3266 | 177.84, 1.2977 | 1 / 4 / 45 (+2.23%) | 185.88 | 39 / 9 / 2 (-2.19%) | 2.39 |
   | 7x7 | 50/50, 295.48, 1.3480 | 285.28, 1.3015 | 0 / 0 / 50 (+3.58%) | 298.00 | 26 / 8 / 16 (-0.85%) | 5.90 |
   | 8x8 | 50/50, 469.24, 1.4115 | 430.00, 1.2935 | 0 / 0 / 50 (+9.13%) | 461.80 | 16 / 1 / 33 (+1.61%) | 10.50 |
   Takeaway: adding the 4x4/5x5 teacher sizes changes nothing measurable: single v9 seeds are within ±0.6% of v8b at every
   size. The three seeds agree closely (0.2-0.9% spread vs 2% for v3 seeds), so the smean ensemble gains only 0.3-1.2% over
   single seeds and 0.5-0.6% over v8b, at ~3x the time per board. Against the v3 ensemble at about equal time it is shorter at
   6x6 (-2.6% dev, -2.2% test), even at 7x7 (+0.5% dev, -0.85% test) and 10x10 (-0.8%, 10 boards), and longer at 8x8 (+0.7% dev,
   +1.6% test). Behind DeepCubeA on its test split by +2.2% / +3.6% / +9.1% (6x6 / 7x7 / 8x8; v3 ens +4.5% / +4.5% / +7.4%).
   At W=4000 the ensemble is +0.6% / +0.7% behind DeepCubeA's own A* on dev_6x6 / dev_7x7.
   Mixed v9 + v3 ensemble (Dec 7 2026; dev boards only; no training or code changes; files `train/data/dev17_*`, runner
   `dev17_run.sh`, report `dev17_report.py`, local). Six nets (v9, v9s1, v9s2, v3, v3s1, v3s2) `--agg smean --amp --blend 0
   --W 1000`, default retry; smean puts the scaled v3 nets and the scale-free v9 nets on one footing. Compared with the v9
   ensemble (dev16, smean, blend 0) and the v3 ensemble (dev6 / `dca_v3ens_7x7` / dev16 at 10x10; `--agg mean --blend 0.05`).
   dev_10x10 was run because the 8x8 result beat both ensembles. All boards solved, 0 retried; all solutions replayed
   (`dev17_report.py`). The 6-net ensemble costs ~1.8-1.9x per board.
   | Set | mixed: moves/MD, s/board | v9 ens | v3 ens | mixed vs v9 ens sh / eq / lo | mixed vs v3 ens sh / eq / lo |
   |---|---|---|---|---|---|
   | dev_6x6 (30) | 1.3158, 4.76 | 1.3206, 2.67 | 1.3558, 2.50 | 9 / 18 / 3 (-0.37%) | 28 / 1 / 1 (-2.95%) |
   | dev_7x7 (30) | 1.3389, 11.27 | 1.3588, 6.15 | 1.3524, 5.81 | 22 / 2 / 6 (-1.46%) | 24 / 3 / 3 (-0.99%) |
   | dev_8x8 (20) | 1.3879, 23.78 | 1.4122, 12.74 | 1.4083, 11.72 | 14 / 1 / 5 (-1.72%) | 16 / 0 / 4 (-1.45%) |
   | dev2_8x8 (40) | 1.3768, 20.02 | 1.4032, 10.64 | 1.3907, 10.07 | 28 / 2 / 10 (-1.88%) | 23 / 3 / 14 (-1.00%) |
   | 8x8 combined (60) | 1.3805 | 1.4062 | 1.3965 | 42 / 3 / 15 (-1.83%) | 39 / 3 / 18 (-1.15%) |
   | dev_10x10 (10) | 1.4399, 78.3 | 1.4686, 41.5 | 1.4807, 39.3 | 8 / 1 / 1 (-1.95%) | 9 / 0 / 1 (-2.75%) |
   Mean moves, 60 8x8 boards: mixed 453.50, v3 ens 458.77, v9 ens 461.93; dev_10x10: 925.0 / 951.2 / 943.4. For reference at
   higher cost: v9 ens W=4000 1.3114 / 1.3350 on dev_6x6 / dev_7x7 (10.3 / 24.5 s/board); v3 ens W=4000 1.3603 on the 60 8x8 boards
   (~36 s/board).
   Takeaway: unlike three v9 seeds (0.3-1.2% over a single seed), mixing the two families helps: the 6-net ensemble is shorter
   than both 3-net ensembles at every size, by 1.0-2.0% at 7x7-10x10 against the better of the two (v3 ens at 7x7 and 8x8, v9 ens at
   10x10) and 0.4% at 6x6 (vs v9 ens), at ~1.9x their time per board. The ordering-only and label-trained nets seem to make
   different errors, which three seeds of one family do not. At 6x6/7x7 it is close to the v9 ensemble at W=4000 for about
   half the time per board.
   Second Codex review (Dec 7 2026): fixes in train.py, beam_gpu.py, xsearch.py, rank_check.py, endgame_check.py, onpolicy.py,
   rank_pairs.py, with regression tests in `train/test_review2.py`; none changes a recorded result. smean now centers each
   member per board before scaling (a constant member no longer swamps the others in float32): same orderings, checked by
   re-running the 6-net mixed ensemble on dev_6x6 (identical solutions on 30/30 boards to the dev17 run).
   Head-to-head (report-only), 6-net mixed ensemble (v9, v9s1, v9s2, v3, v3s1, v3s2 `--agg smean --amp --blend 0 --W 1000`, default
   retry; code at d0d1069, centered smean), first 50 boards of the DeepCubeA test split; files `train/data/h2h_mix6_*`, runner
   `h2h_mix6_run.sh` (local). All solved, 0 retried; all solutions replayed by `compare.py`. v9 ens / v3 ens = the h2h rows above.
   | Size | mixed: mean, moves/MD, s/board | DeepCubeA mean, moves/MD | vs DeepCubeA sh / eq / lo | vs v9 ens (mean) | vs v3 ens (mean) |
   |---|---|---|---|---|---|
   | 6x6 | 181.28, 1.3228, 4.37 | 177.84, 1.2977 | 1 / 6 / 43 (+1.93%) | 15 / 28 / 7 (-0.29%; 181.80) | 40 / 9 / 1 (-2.47%; 185.88) |
   | 7x7 | 293.68, 1.3398, 10.73 | 285.28, 1.3015 | 1 / 1 / 48 (+2.94%) | 22 / 12 / 16 (-0.61%; 295.48) | 33 / 6 / 11 (-1.45%; 298.00) |
   | 8x8 | 455.04, 1.3688, 19.74 | 430.00, 1.2935 | 0 / 0 / 50 (+5.82%) | 46 / 1 / 3 (-3.03%; 469.24) | 35 / 2 / 13 (-1.46%; 461.80) |
   Gap to DeepCubeA on its test split, mixed / v9 ens / v3 ens: 6x6 +1.9% / +2.2% / +4.5%, 7x7 +2.9% / +3.6% / +4.5%, 8x8
   +5.8% / +9.1% / +7.4%. The test split agrees with dev: the mixed ensemble is shorter than both 3-net ensembles at every size,
   most at 8x8 (-1.5% vs v3 ens, -3.0% vs v9 ens), at ~1.9x their time per board.
   v10: one student, DeepCubeA + ensemble teachers (Dec 7 2026; one seed; dev boards only; code at 3a5f95a; files
   `train/models/v10*`, `train/models/v10_stopped/`, `train/models/v9_eval_v10teachers.json`, `train/data/dev18_*`; runner
   `train/data/dev18_run.sh`, report `dev18_report.py`, local). `train.py --teacher-ens a.pt,b.pt,... --teacher-ens-sizes`
   (c5421e1): our own nets as an order-mode teacher for sizes DeepCubeA has no model for. Per scoring call each member is
   centered and divided by its std, the members are averaged (as `beam_gpu --agg smean`), and the mean is multiplied by the
   std of Manhattan distance over the same call. Scale bug, found before any run: without that last factor the output is in
   z-units, where two-move neighbours differ by ~0.01-0.03, so on real batches 0 of ~12-13k valid pairs at 8x8/10x10 cleared
   the order loss's 0.5 gap and the teacher loss was identically 0. With it 71-78% clear the gap (one v3 net alone 84-91%,
   DeepCubeA at 7x7 83%); the ensemble's spread is then ~0.6-0.8x a v3 net's, so gap and tau are ~0.6-0.9 moves. Regression
   test in `train/test_review2.py`. `--teacher-ens-frac` (3a5f95a): fraction of each batch scored for the ensemble-taught
   sizes (default `--teacher-frac`).
   v10 = v9's recipe (`--label-weight 0 --teacher-mode order`, `--teacher dca:FORK --teacher-sizes 4,5,6,7`, exact4 at
   exact-share 0.15, v9's 5x5-7x7 upper files) plus `path_dca_8x8@0.5 path_op_8x8@0.3 path_op2_8x8@0.3 path_10x10@0.2`
   (positions only; label weight 0) and `--teacher-ens` v9, v9s1, v9s2, v3, v3s1, v3s2 for sizes 8, 10; 30k steps, seed 0.
   Stopped first run (same command, no `--teacher-ens-frac`, so 256 positions per 8x8/10x10 batch): 1230 s for the first
   2000 steps (incl. startup), 1132 s for the second (v9 ~260 s), projecting ~4.7 h; stopped at step 4k (files moved to
   `train/models/v10_stopped/`). Rerun from scratch with `--teacher-ens-frac 0.06` (61 positions per 8x8/10x10 batch;
   DeepCubeA sizes keep 0.25): 103.7 min, 397-458 s per 2000 steps; teacher_loss 0.335 (first window) -> 0.203 (last).
   End of training, grand_pairs / child_pairs / child_top1 vs each size's teacher (DeepCubeA at 4x4-7x7, the 6-net ensemble at
   8x8/10x10). v9 = `--eval-only v9.pt` with v10's data and teachers (reproduces v9's logged last eval on the seven files it
   logged); v9 is one of the six ensemble members, which flatters its 8x8/10x10 numbers:
   | File | v10 | v9 |
   |---|---|---|
   | exact 4x4 | 0.918 / 0.937 / 0.896 | 0.925 / 0.938 / 0.899 |
   | dca_5x5 | 0.889 / 0.917 / 0.916 | 0.893 / 0.926 / 0.934 |
   | dca_6x6 | 0.918 / 0.932 / 0.917 | 0.924 / 0.940 / 0.923 |
   | dca_7x7 | 0.911 / 0.918 / 0.901 | 0.923 / 0.929 / 0.921 |
   | op2_6x6 | 0.901 / 0.921 / 0.909 | 0.913 / 0.929 / 0.908 |
   | op2_7x7 | 0.892 / 0.910 / 0.889 | 0.907 / 0.923 / 0.903 |
   | op3_6x6 | 0.916 / 0.928 / 0.911 | 0.929 / 0.936 / 0.910 |
   | op3_7x7 | 0.893 / 0.914 / 0.894 | 0.906 / 0.922 / 0.905 |
   | dca_8x8 (ensemble) | 0.952 / 0.964 / 0.877 | 0.931 / 0.945 / 0.846 |
   | op_8x8 (ensemble) | 0.919 / 0.886 / 0.769 | 0.900 / 0.826 / 0.710 |
   | op2_8x8 (ensemble) | 0.931 / 0.954 / 0.868 | 0.898 / 0.922 / 0.834 |
   | 10x10 (ensemble) | 0.861 / 0.866 / 0.722 | 0.824 / 0.827 / 0.685 |
   Values have no scale, as with v8b/v9: start pred 433.2 (dca_6x6, label 174.4), 685.1 (dca_7x7), 995.7 (dca_8x8), 1838.8
   (10x10); Korf-50 mean 237.9.
   Search, single net, `--amp --blend 0 --W 1000`, default retry (v9 single / v9 ens = dev16, mixed 6-net ensemble = dev17,
   both `--agg smean --blend 0`); all boards solved in every run; all solutions replayed (`dev18_report.py` via `compare.py`).
   moves/MD, retried, s/board:
   | Set | v10 | v9 | v9 ens | mixed 6-net ens |
   |---|---|---|---|---|
   | dev_6x6 (30) | 1.3343, 0, 1.02 | 1.3270, 0, 1.03 | 1.3206, 0, 2.67 | 1.3158, 0, 4.76 |
   | dev_7x7 (30) | 1.3674, 0, 2.13 | 1.3631, 0, 2.13 | 1.3588, 0, 6.15 | 1.3389, 0, 11.27 |
   | dev_8x8 (20) | 1.3888, 0, 4.20 | 1.4268, 1, 6.12 | 1.4122, 0, 12.74 | 1.3879, 0, 23.78 |
   | dev2_8x8 (40) | 1.3809, 0, 3.46 | 1.4126, 0, 3.54 | 1.4032, 0, 10.64 | 1.3768, 0, 20.02 |
   | 8x8 combined (60) | 1.3836, 0, 3.71 | 1.4174, 1, 4.40 | 1.4062, 0, 11.34 | 1.3805, 0, 21.27 |
   | dev_10x10 (10) | 1.4016, 0, 13.23 | | 1.4686, 0, 41.48 | 1.4399, 0, 78.34 |
   v10 vs each, shorter / equal / longer (change in summed moves):
   | Set | vs v9 | vs v9 ens | vs mixed 6-net ens |
   |---|---|---|---|
   | dev_6x6 | 4 / 16 / 10 (+0.55%) | 1 / 13 / 16 (+1.03%) | 1 / 9 / 20 (+1.41%) |
   | dev_7x7 | 13 / 2 / 15 (+0.31%) | 11 / 3 / 16 (+0.63%) | 5 / 2 / 23 (+2.12%) |
   | dev_8x8 | 16 / 0 / 4 (-2.66%) | 12 / 0 / 8 (-1.66%) | 10 / 1 / 9 (+0.07%) |
   | dev2_8x8 | 28 / 3 / 9 (-2.24%) | 30 / 1 / 9 (-1.59%) | 15 / 2 / 23 (+0.30%) |
   | 8x8 combined | 44 / 3 / 13 (-2.38%) | 42 / 1 / 17 (-1.61%) | 25 / 3 / 32 (+0.22%) |
   | dev_10x10 | | 9 / 0 / 1 (-4.56%) | 8 / 0 / 2 (-2.66%) |
   Mean moves, 60 8x8 boards: v10 454.50, mixed 453.50, v9 ens 461.93, v9 465.60; dev_10x10: v10 900.4, mixed 925.0, v9 ens 943.4
   (v3 ens 1.4807, baseline W=10000 1.5744).
   Takeaway: one student distilled from the 6-net ensemble's ordering matches that ensemble at 8x8 (+0.22% on 60 boards, 25 / 3 /
   32) and beats it at 10x10 (-2.66%, 8 / 0 / 2, only 10 boards) at 1/6 of its time per board, and is 2.4% shorter than a single
   v9 at 8x8. It agrees with the ensemble more than v9 does on every 8x8/10x10 file (e.g. 10x10 grand_pairs 0.861 vs 0.824).
   At 6x6/7x7, where both learn from DeepCubeA, v10 is slightly behind v9 (+0.55% / +0.31%, about the size of the v9 seed spread
   of 0.2% / 0.45%) and agrees slightly less with DeepCubeA (grand_pairs -0.004 to -0.015 on every file), perhaps because part of
   each batch now goes to 8x8/10x10. One seed only; the 8x8/10x10 teacher sees 61 positions per batch vs 256 at the DeepCubeA
   sizes.
   v10 seeds, ensemble and width (Dec 7-8 2026; dev boards only plus a report-only head-to-head; no code changes, code at 87348cb;
   files `train/models/v10s1*`, `v10s2*`, `train/data/dev19_*`, `train/data/h2h_v10ens_*`; runners `train/data/v10s_train.sh`,
   `dev19_run.sh`, reports `dev19_report.py`, `v10s_agree.py`, local). v10s1 / v10s2 = the exact v10 command (args read back from
   v10.pt, incl. `--teacher-ens-frac 0.06`) with `--seed 1` / `--seed 2`; checkpoint args differ from v10's only in seed and out.
   55.8 / 57.3 min (~220 s per 2000 steps vs v10's ~410 s, same args: the machine was less loaded, not a different run);
   teacher_loss 0.336 -> 0.197 / 0.337 -> 0.203 (v10 0.335 -> 0.203).
   End of training, grand_pairs / child_pairs / child_top1 vs each size's teacher (DeepCubeA at 4x4-7x7, 6-net ensemble at 8x8/10x10):
   | File | v10 | v10s1 | v10s2 |
   |---|---|---|---|
   | exact 4x4 | 0.918 / 0.937 / 0.896 | 0.918 / 0.937 / 0.919 | 0.918 / 0.933 / 0.913 |
   | dca_5x5 | 0.889 / 0.917 / 0.916 | 0.886 / 0.914 / 0.919 | 0.893 / 0.921 / 0.913 |
   | dca_6x6 | 0.918 / 0.932 / 0.917 | 0.924 / 0.936 / 0.909 | 0.920 / 0.931 / 0.912 |
   | dca_7x7 | 0.911 / 0.918 / 0.901 | 0.913 / 0.920 / 0.907 | 0.911 / 0.917 / 0.900 |
   | op2_6x6 | 0.901 / 0.921 / 0.909 | 0.909 / 0.921 / 0.903 | 0.905 / 0.923 / 0.907 |
   | op2_7x7 | 0.892 / 0.910 / 0.889 | 0.895 / 0.904 / 0.885 | 0.888 / 0.906 / 0.888 |
   | op3_6x6 | 0.916 / 0.928 / 0.911 | 0.913 / 0.932 / 0.903 | 0.914 / 0.926 / 0.912 |
   | op3_7x7 | 0.893 / 0.914 / 0.894 | 0.888 / 0.910 / 0.892 | 0.891 / 0.909 / 0.888 |
   | dca_8x8 (ensemble) | 0.952 / 0.964 / 0.877 | 0.959 / 0.965 / 0.879 | 0.953 / 0.963 / 0.884 |
   | op_8x8 (ensemble) | 0.919 / 0.886 / 0.769 | 0.917 / 0.880 / 0.767 | 0.921 / 0.882 / 0.767 |
   | op2_8x8 (ensemble) | 0.931 / 0.954 / 0.868 | 0.932 / 0.949 / 0.875 | 0.933 / 0.951 / 0.874 |
   | 10x10 (ensemble) | 0.861 / 0.866 / 0.722 | 0.863 / 0.865 / 0.730 | 0.868 / 0.869 / 0.730 |
   Values have no scale, as with v10: start pred dca_8x8 995.7 / 1008.9 / 1015.6, 10x10 1838.8 / 1831.1 / 1843.9.
   Search, `--amp --blend 0`, default retry: v10 ens = v10, v10s1, v10s2 `--agg smean` W=1000; v10 W=4000; v10s1 / v10s2 W=1000;
   v10 W=1000 = dev18, v9 ens = dev16, mixed 6-net ens = dev17 (both `--agg smean --blend 0 --W 1000`). All boards solved and 0
   retried in every run; all solutions replayed (`dev19_report.py`). moves/MD (s/board):
   | Set | v10 ens W=1000 | v10 W=4000 | v10 | v10s1 | v10s2 | v9 ens | mixed 6-net ens |
   |---|---|---|---|---|---|---|---|
   | dev_6x6 (30) | 1.3285 (2.66) | | 1.3343 (1.02) | | | 1.3206 (2.67) | 1.3158 (4.76) |
   | dev_7x7 (30) | 1.3606 (6.10) | | 1.3674 (2.13) | | | 1.3588 (6.15) | 1.3389 (11.27) |
   | dev_8x8 (20) | 1.3824 (12.52) | 1.3657 (12.71) | 1.3888 (4.20) | 1.3821 (4.26) | 1.3894 (4.23) | 1.4122 (12.74) | 1.3879 (23.78) |
   | dev2_8x8 (40) | 1.3738 (10.34) | 1.3517 (12.20) | 1.3809 (3.46) | 1.3792 (3.50) | 1.3818 (3.50) | 1.4032 (10.64) | 1.3768 (20.02) |
   | 8x8 combined (60) | 1.3767 (11.07) | 1.3564 (12.37) | 1.3836 (3.71) | 1.3802 (3.75) | 1.3844 (3.74) | 1.4062 (11.34) | 1.3805 (21.27) |
   | dev_10x10 (10) | 1.3776 (38.90) | 1.3907 (41.68) | 1.4016 (13.23) | 1.3957 (12.99) | 1.3923 (13.00) | 1.4686 (41.48) | 1.4399 (78.34) |
   Mean moves, 60 8x8 boards: v10 W=4000 445.57, v10 ens 452.23, mixed 453.50, v10s1 453.40, v10 454.50, v10s2 454.77, v9 ens 461.93;
   dev_10x10: v10 ens 885.0, v10 W=4000 893.4, v10s2 894.4, v10s1 896.6, v10 900.4, mixed 925.0, v9 ens 943.4.
   Shorter / equal / longer (change in summed moves):
   | Set | v10 ens vs mixed | v10 W=4000 vs mixed | v10 ens vs v10 | v10 W=4000 vs v10 | v10 ens vs v9 ens | v10 ens vs v10 W=4000 |
   |---|---|---|---|---|---|---|
   | dev_6x6 | 2 / 13 / 15 (+0.96%) | | 10 / 15 / 5 (-0.44%) | | 4 / 15 / 11 (+0.59%) | |
   | dev_7x7 | 4 / 4 / 22 (+1.62%) | | 16 / 4 / 10 (-0.49%) | | 11 / 3 / 16 (+0.13%) | |
   | dev_8x8 | 9 / 1 / 10 (-0.39%) | 15 / 0 / 5 (-1.60%) | 10 / 4 / 6 (-0.46%) | 16 / 0 / 4 (-1.66%) | 13 / 1 / 6 (-2.11%) | 5 / 0 / 15 (+1.22%) |
   | dev2_8x8 | 18 / 3 / 19 (-0.22%) | 32 / 2 / 6 (-1.83%) | 25 / 2 / 13 (-0.52%) | 34 / 1 / 5 (-2.12%) | 29 / 3 / 8 (-2.10%) | 7 / 2 / 31 (+1.63%) |
   | 8x8 combined | 27 / 4 / 29 (-0.28%) | 47 / 2 / 11 (-1.75%) | 35 / 6 / 19 (-0.50%) | 50 / 1 / 9 (-1.97%) | 42 / 4 / 14 (-2.10%) | 12 / 2 / 46 (+1.50%) |
   | dev_10x10 | 10 / 0 / 0 (-4.32%) | 10 / 0 / 0 (-3.42%) | 5 / 2 / 3 (-1.71%) | 6 / 0 / 4 (-0.78%) | 10 / 0 / 0 (-6.19%) | 7 / 1 / 2 (-0.94%) |
   Seed spread among single v10 nets (moves/MD, max/min - 1): 0.30% on the 60 8x8 boards (v10s1 vs v10 32 / 1 / 27, -0.24%; v10s2
   vs v10 26 / 4 / 30, +0.06%), 0.67% on dev_10x10 (each seed vs v10: 5 / 0 / 5). For reference at higher cost: v3 ens W=4000 1.3603
   on the 60 8x8 boards (~36 s/board).
   Head-to-head (report-only), v10 ens (`--agg smean --amp --blend 0 --W 1000`, default retry), first 50 boards of the DeepCubeA test
   split; all solved, 0 retried; all solutions replayed by `compare.py` (`dev19_report.py`). Other rows = the h2h runs above.
   | Size | v10 ens: mean, moves/MD, s/board | DeepCubeA mean, moves/MD | vs DeepCubeA sh / eq / lo | vs mixed (mean) | vs v9 ens (mean) | vs v3 ens (mean) |
   |---|---|---|---|---|---|---|
   | 6x6 | 182.36, 1.3307, 2.38 | 177.84, 1.2977 | 1 / 4 / 45 (+2.54%) | 6 / 25 / 19 (+0.60%; 181.28) | 5 / 30 / 15 (+0.31%; 181.80) | 37 / 9 / 4 (-1.89%; 185.88) |
   | 7x7 | 296.20, 1.3513, 5.79 | 285.28, 1.3015 | 0 / 0 / 50 (+3.83%) | 9 / 11 / 30 (+0.86%; 293.68) | 19 / 6 / 25 (+0.24%; 295.48) | 24 / 4 / 22 (-0.60%; 298.00) |
   | 8x8 | 456.36, 1.3728, 10.09 | 430.00, 1.2935 | 0 / 0 / 50 (+6.13%) | 23 / 3 / 24 (+0.29%; 455.04) | 41 / 4 / 5 (-2.74%; 469.24) | 31 / 4 / 15 (-1.18%; 461.80) |
   Gap to DeepCubeA on its test split, v10 ens / mixed / v9 ens / v3 ens: 6x6 +2.5% / +1.9% / +2.2% / +4.5%, 7x7 +3.8% / +2.9% / +3.6% /
   +4.5%, 8x8 +6.1% / +5.8% / +9.1% / +7.4%.
   Takeaway: the three v10 seeds agree closely (0.30% spread at 8x8, 0.67% at 10x10; v9 0.9% at 8x8, v3 2.0%), so, as with v9, the
   3-student ensemble gains little over one student: -0.50% at 8x8, -0.4% / -0.5% at 6x6 / 7x7, -1.7% at 10x10 (10 boards), at ~3x
   the time per board. At 8x8 it ties the mixed 6-net ensemble (dev -0.28%, 27 / 4 / 29; test +0.29%, 23 / 3 / 24) at about half its
   time per board; at 6x6/7x7 it is behind the mixed ensemble (dev +0.96% / +1.62%, test +0.60% / +0.86%) and level with the v9 ensemble.
   Spending the same time on width works better at 8x8: v10 alone at W=4000 (12.4 s/board, ~0.6x the mixed ensemble's) is 1.75% shorter
   than the mixed ensemble (47 / 2 / 11) and 1.50% shorter than the v10 ensemble at about equal time (46 of 60 boards). At 10x10 the
   order flips: the v10 ensemble is 0.94% shorter than v10 W=4000 (7 / 1 / 2), and both are 3.4-4.3% shorter than the mixed ensemble
   on all 10 boards (only 10 boards). W=4000 was run at 8x8/10x10 only.
   Lookahead diagnostic (Dec 8 2026; dev boards only; code at 9b08e8d; files `train/data/dev20_*`; runner `dev20_run.sh`,
   report `dev20_report.py`, local). `beam_gpu.py --model lookD:CKPT` scores each position by the lowest of CKPT's scores over
   all positions exactly D moves ahead (every move sequence, back-moves included; 4^D net calls per position, invalid moves
   masked); a uniform depth adds the same number of moves to every candidate, so it works for nets without a scale. Tests in
   `train/test_beam_options.py` (matches a plain-Python min over all walks for D = 1-3; solutions replay; batch-independent:
   board 0 of dev_8x8 at look2 W=1000 gives the same solution string alone as in the 20-board batch). All runs single net
   v10.pt `--amp --blend 0`, default retry; plain W=1000 / W=4000 = dev18 / dev19, plain W=16000 run here. Cost = net calls per
   layer relative to plain W=1000. All boards solved and 0 retried in every run; all solutions replayed (`dev20_report.py`).
   moves/MD (s/board):
   | Run (cost) | dev_8x8 (20) | dev2_8x8 (40) | 8x8 combined (60) | dev_10x10 (10) |
   |---|---|---|---|---|
   | plain W=1000 (1x) | 1.3888 (4.20) | 1.3809 (3.46) | 1.3836 (3.71) | 1.4016 (13.23) |
   | plain W=4000 (4x) | 1.3657 (12.71) | 1.3517 (12.20) | 1.3564 (12.37) | 1.3907 (41.68) |
   | look1 W=1000 (4x) | 1.3837 (21.13) | 1.3721 (18.02) | 1.3760 (19.06) | 1.4094 (56.48) |
   | look2 W=250 (4x) | 1.4086 (20.66) | 1.4067 (18.84) | 1.4073 (19.45) | |
   | plain W=16000 (16x) | 1.3442 (47.80) | | | |
   | look2 W=1000 (16x) | 1.3748 (68.93) | | | |
   Mean moves, 60 8x8 boards: plain W=4000 445.57, look1 W=1000 452.00, plain W=1000 454.50, look2 W=250 462.30; dev_8x8: plain
   W=16000 442.50, look2 W=1000 452.60; dev_10x10: plain W=4000 893.4, plain W=1000 900.4, look1 W=1000 905.4.
   Shorter / equal / longer (change in summed moves):
   | Comparison | dev_8x8 | dev2_8x8 | 8x8 combined | dev_10x10 |
   |---|---|---|---|---|
   | look2 W=1000 vs plain W=1000 | 14 / 2 / 4 (-1.01%) | | | |
   | look2 W=1000 vs plain W=16000 | 2 / 1 / 17 (+2.28%) | | | |
   | look1 W=1000 vs plain W=4000 | 3 / 0 / 17 (+1.31%) | 6 / 2 / 32 (+1.51%) | 9 / 2 / 49 (+1.44%) | 3 / 0 / 7 (+1.34%) |
   | look2 W=250 vs plain W=4000 | 1 / 1 / 18 (+3.14%) | 2 / 2 / 36 (+4.07%) | 3 / 3 / 54 (+3.76%) | |
   | look1 W=1000 vs plain W=1000 | 10 / 4 / 6 (-0.37%) | 22 / 5 / 13 (-0.64%) | 32 / 9 / 19 (-0.55%) | 3 / 0 / 7 (+0.56%) |
   | look2 W=250 vs plain W=1000 | 7 / 0 / 13 (+1.42%) | 10 / 2 / 28 (+1.86%) | 17 / 2 / 41 (+1.72%) | |
   | look1 W=1000 vs look2 W=250 | 14 / 2 / 4 (-1.77%) | 34 / 0 / 6 (-2.46%) | 48 / 2 / 10 (-2.23%) | |
   (For reference, plain W=16000 vs plain W=1000 / W=4000 on dev_8x8: 19 / 0 / 1 (-3.22%) / 17 / 2 / 1 (-1.58%).)
   Takeaway: at equal net calls, width beats lookahead every time. At 4x, look1 W=1000 is 1.44% longer than plain W=4000 at 8x8
   (longer on 49 of 60) and 1.34% longer at 10x10; look2 W=250 is 3.76% longer, and even 1.72% longer than plain W=1000 at a
   quarter of the cost, so narrowing the beam costs more than two moves of lookahead gain. At 16x, look2 W=1000 is 2.28% longer
   than plain W=16000 (longer on 17 of 20). Lookahead over plain W=1000 gains little (look1 -0.55% at 8x8, +0.56% at 10x10; look2
   W=1000 -1.01% on 20 boards), against -2.0% / -3.2% for 4x / 16x width. In wall time the lookahead runs are also slower than
   the plain runs with equal net calls (1.4-1.6x per board). So v10's errors are not short-range ones that a 1-2 move lookahead
   fixes, consistent with polish finding beam solutions already optimal over short windows.
   v11: wide-beam ranking distillation (Dec 8 2026; one seed; dev boards only; code at 45b3b88, where `rank_pairs.py` skips
   unsolved rows, takes `--exclude-every 0` and any solver's solutions as positives; files `train/data/op4_*`,
   `train/data/rank_w4k_8x8.*`, `train/models/v11*`, `train/models/v10_eval_rankw4k.json`, `train/data/dev21_*`; runners
   `train/data/v11_train.sh`, `dev21_run.sh`, report `dev21_report.py`, local). Fresh TRAINING boards: `gen_data boards 8 400
   2408000000000` -> `op4_boards_8x8.txt` (400 distinct; no repeats with the 3,044 8x8 boards in train/data, train/ext, data).
   Expert solutions: v10.pt `--amp --blend 0 --W 4000`: 400/400, moves/MD 1.3562 (mean 446.53), 0 retried, 12.0 s/board
   (80 min), all replayed. Pairs: `rank_pairs.py --model v10.pt --amp --blend 0 --W 1000 --top 4 --exclude-every 0` (34 min):
   at each depth t of the W=4000 solution, its position s_t vs the best 4 positions of v10's W=1000 layer t. 400 boards ->
   173,373 records (99.5% of negatives valid); "the better solution's position already scores better than our layer's best at
   47.3% of depths". train.py holds out boards with id % 10 == 1 (40 boards, 17,218 records); on them v10 already scores s_t
   better than the layer best at 57.1% of depths (all 400 boards: 47.4%; same under fp32 and amp), so the held-out boards are
   easier than the rest and 40 boards are a noisy sample.
   v11 = the exact v10 command (args read back from v10.pt, incl. `--teacher-ens-frac 0.06`, seed 0) plus `--rank
   rank_w4k_8x8.npz@1 --rank-blend 0`: 68.9 min, ~275 s per 2000 steps; rank_loss 0.442 (first 2000 steps) -> 0.0026 (last),
   teacher_loss 0.421 -> 0.225 (v10 0.335 -> 0.203). Rank metrics (pair_acc / beats_all / mean_margin), v10 = `--eval-only`
   with v11's data, teachers and rank file (reproduces v10's logged last eval on all 12 files):
   | Net | held-out records (40 boards) | all records (mostly training) |
   |---|---|---|
   | v10 | 0.606 / 0.576 / -5.30 | 0.514 / 0.482 |
   | v11 step 2k | 0.728 / 0.599 / -4.22 | |
   | v11 best eval (16k) | 0.747 / 0.646 / -6.73 | |
   | v11 30k (end) | 0.725 / 0.620 / -6.70 | 0.973 / 0.962 |
   (Held-out pair_acc stays at 0.715-0.747 from step 2k on while rank_loss falls 170x: the pairs are memorized, not learned.
   v5 on DeepCubeA pairs went 0.61 -> 0.95 beats_all on held-out 8x8 records.)
   Teacher agreement at the end, grand_pairs / child_pairs / child_top1 (DeepCubeA at 4x4-7x7, the 6-net ensemble at 8x8/10x10):
   | File | v11 | v10 |
   |---|---|---|
   | exact 4x4 | 0.913 / 0.925 / 0.883 | 0.918 / 0.937 / 0.896 |
   | dca_5x5 | 0.877 / 0.907 / 0.899 | 0.889 / 0.917 / 0.916 |
   | dca_6x6 | 0.906 / 0.921 / 0.900 | 0.918 / 0.932 / 0.917 |
   | dca_7x7 | 0.900 / 0.904 / 0.881 | 0.911 / 0.918 / 0.901 |
   | op2_6x6 | 0.897 / 0.911 / 0.890 | 0.901 / 0.921 / 0.909 |
   | op2_7x7 | 0.870 / 0.890 / 0.864 | 0.892 / 0.910 / 0.889 |
   | op3_6x6 | 0.895 / 0.914 / 0.896 | 0.916 / 0.928 / 0.911 |
   | op3_7x7 | 0.877 / 0.904 / 0.882 | 0.893 / 0.914 / 0.894 |
   | dca_8x8 (ensemble) | 0.939 / 0.950 / 0.854 | 0.952 / 0.964 / 0.877 |
   | op_8x8 (ensemble) | 0.909 / 0.865 / 0.751 | 0.919 / 0.886 / 0.769 |
   | op2_8x8 (ensemble) | 0.922 / 0.941 / 0.857 | 0.931 / 0.954 / 0.868 |
   | 10x10 (ensemble) | 0.849 / 0.857 / 0.700 | 0.861 / 0.866 / 0.722 |
   Search, single net, `--amp --blend 0`, default retry (4x width); v10 W=1000 / W=4000 = dev18 / dev19. Unsolved = every
   attempt hit the 3·MD+50 cap (no invalid solutions); all solutions replayed (`dev21_report.py`). moves/MD over each run's
   solved boards; s/board includes retries:
   | Set | v11 W=1000: solved (first pass), moves/MD, retried, s/board | v11 W=4000 | v10 W=1000 | v10 W=4000 |
   |---|---|---|---|---|
   | dev_6x6 (30) | 30/30 (30), 1.3402, 0, 1.05 | | 30/30, 1.3343, 0, 1.02 | |
   | dev_7x7 (30) | 30/30 (30), 1.3622, 0, 2.16 | | 30/30, 1.3674, 0, 2.13 | |
   | dev_8x8 (20) | 8/20 (7), 1.4840, 13, 25.15 | 7/20 (4), 1.4533, 16, 105.40 | 20/20, 1.3888, 0, 4.20 | 20/20, 1.3657, 0, 12.71 |
   | dev2_8x8 (40) | 24/40 (19), 1.5305, 21, 18.84 | 18/40 (13), 1.5362, 27, 91.05 | 40/40, 1.3809, 0, 3.46 | 40/40, 1.3517, 0, 12.20 |
   | 8x8 combined (60) | 32/60 (26), 1.5188, 34, 20.94 | 25/60 (17), 1.5130, 43, 95.83 | 60/60, 1.3836, 0, 3.71 | 60/60, 1.3564, 0, 12.37 |
   | dev_10x10 (10) | 9/10 (8), 1.4195, 2, 40.78 | 10/10 (8), 1.4166, 2, 92.81 | 10/10, 1.4016, 0, 13.23 | 10/10, 1.3907, 0, 41.68 |
   Shorter / equal / longer over the boards both solved (change in summed moves):
   | Set | v11 W=1000 vs v10 W=4000 | v11 W=1000 vs v10 W=1000 | v11 W=4000 vs v10 W=4000 | v11 W=4000 vs v11 W=1000 |
   |---|---|---|---|---|
   | dev_6x6 | | 5 / 11 / 14 (+0.44%) | | |
   | dev_7x7 | | 13 / 7 / 10 (-0.38%) | | |
   | 8x8 combined | 1 / 1 / 30 (+12.17%, 32 boards) | 4 / 1 / 27 (+9.53%, 32) | 3 / 2 / 20 (+11.24%, 25) | 11 / 6 / 5 (-0.70%, 22) |
   | dev_10x10 | 0 / 1 / 8 (+3.00%, 9) | 1 / 1 / 7 (+1.95%, 9) | 4 / 0 / 6 (+1.86%, 10) | 6 / 1 / 2 (-0.65%, 9) |
   Takeaway: distilling v10's own W=4000 solutions as same-depth ranking pairs breaks v11 at 8x8, the size the pairs come from:
   only 26 / 17 of 60 boards solved on the first pass at W=1000 / W=4000 (v10: 60 / 60), 32 / 25 after the 4x retry, and the
   solved ones are 9.5-12% longer than v10's on the same boards. 6x6/7x7 (no pairs) are unchanged (+0.44% / -0.38%); 10x10 is
   slightly worse (+2.0% at W=1000, one board unsolved). The key comparison, v11 W=1000 vs v10 W=4000, is +12.2% at 8x8 (1 / 1 /
   30 on the 32 boards v11 solved) and +3.0% at 10x10. The rank loss is fitted on its training records (beats_all 0.96) but
   barely generalizes to held-out boards (0.58 -> 0.62), and teacher agreement drops slightly on every file (8x8 grand_pairs
   -0.010 to -0.013). Wider beam on v11 helps little (-0.7% on boards both widths solved) and solves fewer boards. One seed.
7. Final report-only evaluation (Dec 8-9 2026; no selection, no training or code changes; code at fbc4f0a; files
   `train/data/final_*`, `train/data/report_10x10.txt`; runner `train/data/final_run.sh`, report `final_report.py`, local).
   REPORT-ONLY board set: `gen_data boards 10 50 4010000000000` -> `train/data/report_10x10.txt` (seed 4010000000000; 50
   distinct boards, no repeats with any board file in train/data, train/ext, data). Never train, tune or select on it.
   Runs, one at a time: v10.pt `--amp --blend 0 --W 4000`, default retry, on ALL boards of the DeepCubeA test splits (5x5-8x8)
   and on report_10x10; DeepCubeA's net in our beam (`--model dca:FORK --amp --blend 0 --W 4000`) on the 5x5-7x7 test splits;
   `beam_baseline` W=10000 K=14 (the dev_10x10 settings) on report_10x10. The PC shut down during the v10 report_10x10 run;
   that run was restarted from scratch (the earlier runs had finished and were kept). Every solution, ours, the baseline's
   and DeepCubeA's published ones, replayed (`final_report.py`, via `compare.py`'s replay; checked against `compare.py` on
   the h2h v10 ensemble run). 0 retried in every beam_gpu run. The baseline found no solution on report_10x10 board 47
   (empty solution after 70 s: its beam never reached the endings table, not a wrong solution). Means and moves/MD are over
   boards both sides solved; s/board = beam_gpu wall per board (batched), baseline = wall / boards on 16 threads.
   | Size | boards | DeepCubeA published: mean, moves/MD | ours, v10 W=4000: solved, mean, moves/MD, s/board | DeepCubeA's net in our beam W=4000 | baseline W=10000 |
   |---|---|---|---|---|---|
   | 5x5 | 250 | 101.83, 1.3430 | 250/250, 102.72, 1.3548, 1.15 | 250/250, 101.86, 1.3434, 1.80 | |
   | 6x6 | 262 | 176.60, 1.2982 | 262/262, 180.02, 1.3233, 2.72 | 262/262, 177.26, 1.3030, 4.02 | |
   | 7x7 | 270 | 283.56, 1.3076 | 270/270, 290.00, 1.3373, 6.79 | 270/270, 286.60, 1.3216, 8.26 | |
   | 8x8 | 232 | 425.74, 1.2904 | 232/232, 446.81, 1.3542, 12.07 | (no 8x8 model) | |
   | 10x10 report | 50 | (none) | 50/50, 897.94, 1.3852, 39.12 | (no model) | 49/50, 1025.35, 1.5834, 2.58 |
   (10x10 baseline mean and moves/MD over its 49 solved boards; v10 on the same 49: 897.14, 1.3854.) Shorter / equal / longer
   (change in summed moves):
   | Comparison | 5x5 | 6x6 | 7x7 | 8x8 | 10x10 |
   |---|---|---|---|---|---|
   | v10 vs DeepCubeA | 0 / 153 / 97 (+0.88%) | 3 / 36 / 223 (+1.94%) | 17 / 15 / 238 (+2.27%) | 1 / 1 / 230 (+4.95%) | |
   | DeepCubeA's net in our beam vs DeepCubeA | 0 / 246 / 4 (+0.03%) | 15 / 156 / 91 (+0.37%) | 18 / 46 / 206 (+1.07%) | | |
   | v10 vs DeepCubeA's net in our beam | 0 / 157 / 93 (+0.85%) | 6 / 56 / 200 (+1.56%) | 51 / 28 / 191 (+1.19%) | | |
   | v10 vs baseline | | | | | 49 / 0 / 0 (-12.50%, 49 boards) |
   Summary: on the full DeepCubeA test splits, v10 at W=4000 solves every board and is +0.9% / +1.9% / +2.3% / +5.0% longer
   than DeepCubeA's published solutions (5x5-8x8), at 1.2-12 s/board. DeepCubeA's own net in our beam comes within
   +0.03% / +0.37% / +1.07% of them. On the fresh 10x10 report set, v10 is 12.5% shorter than the classical baseline on every
   board both solved (moves/MD 1.385 vs 1.583), and solves the one board the baseline does not.
8. Transpose symmetry (Dec 9 2026; dev boards only; code at 2e09158; files `train/data/dev22_{v10_w2000,views2,twin,twinback,
   bestof}_*`, `train/data/*_T.txt`; runner `train/data/dev22_run.sh`, report `dev22_report.py`, local. Other `dev22_*` files in
   train/data (`dev22_v10_w4000_dev_6x6`, `dev22_dcaens_*`, `dev22_dca_*`, `dev22_run.out`) are from a separate run, not part of
   this test). Reflecting a board across its main diagonal and relabelling each tile by its reflected goal cell gives a twin with
   the same optimal distance (goal maps to itself, U<->L, D<->R; checked exhaustively on 3x3). `beam_gpu.py --views 2`: score =
   mean of the net on a position and on its twin. `train/views.py transpose / back`: write the twins of a board file; map the
   twins' solutions back, replaying each on the original. Tests in `train/test_beam_options.py`. All runs v10.pt `--amp --blend
   0`, default retry; plain W=1000 / W=4000 = dev18 / dev19. Best-of = per board the shorter of plain W=1000 on the board and on
   its twin (`best_of.py`; s/board = the two runs added). Cost = net calls per layer relative to plain W=1000. All boards solved
   and 0 retried in every run; all solutions replayed on the original boards (`dev22_report.py`).
   | Run (cost) | 8x8 combined (60): moves/MD, s/board | dev_10x10 (10) | dev_6x6 (30) | dev_7x7 (30) |
   |---|---|---|---|---|
   | plain W=1000 (1x) | 1.3836, 3.71 | 1.4016, 13.23 | 1.3343, 1.02 | 1.3674, 2.13 |
   | twin alone W=1000 (1x) | 1.3872, 3.73 | 1.4054, 13.15 | | |
   | plain W=2000 (2x) | 1.3686, 6.57 | | | |
   | views2 W=1000 (2x) | 1.3785, 7.06 | 1.4029, 24.70 | 1.3367, 1.74 | 1.3576, 3.91 |
   | best-of W=1000 (2x) | 1.3715, 7.44 | 1.3861, 26.38 | | |
   | plain W=4000 (4x) | 1.3564, 12.37 | 1.3907, 41.68 | | |
   | views2 W=4000 (8x) | 1.3541, 27.93 | 1.3680, 80.96 | | |
   (Per set, dev_8x8 / dev2_8x8: plain W=2000 1.3691 / 1.3684; views2 W=1000 1.3846 / 1.3754; best-of 1.3776 / 1.3684; views2
   W=4000 1.3560 / 1.3532, 24.4 / 29.7 s/board. Mean moves, 60 8x8 boards: views2 W=4000 444.83, plain W=4000 445.57, plain W=2000
   449.60, best-of 450.53, views2 W=1000 452.83, plain W=1000 454.50; dev_10x10: views2 W=4000 878.8, best-of 890.4, plain W=4000
   893.4, plain W=1000 900.4, views2 W=1000 901.2.) Shorter / equal / longer (change in summed moves):
   | Comparison | 8x8 combined | dev_8x8 | dev2_8x8 | dev_10x10 | dev_6x6 | dev_7x7 |
   |---|---|---|---|---|---|---|
   | views2 W=1000 vs plain W=1000 | 37 / 2 / 21 (-0.37%) | 12 / 1 / 7 (-0.31%) | 25 / 1 / 14 (-0.40%) | 4 / 0 / 6 (+0.09%) | 8 / 13 / 9 (+0.18%) | 19 / 2 / 9 (-0.72%) |
   | views2 W=1000 vs plain W=2000 | 18 / 9 / 33 (+0.72%) | 5 / 2 / 13 (+1.13%) | 13 / 7 / 20 (+0.51%) | | | |
   | twin alone vs plain W=1000 | 25 / 3 / 32 (+0.26%) | 8 / 1 / 11 (+0.46%) | 17 / 2 / 21 (+0.17%) | 4 / 0 / 6 (+0.27%) | | |
   | best-of vs plain W=1000 | 25 / 35 / 0 (-0.87%) | 8 / 12 / 0 (-0.81%) | 17 / 23 / 0 (-0.90%) | 4 / 6 / 0 (-1.11%) | | |
   | best-of vs plain W=2000 | 21 / 9 / 30 (+0.21%) | 5 / 5 / 10 (+0.62%) | 16 / 4 / 20 (+0.00%) | | | |
   | views2 W=1000 vs best-of | 25 / 5 / 30 (+0.51%) | 8 / 1 / 11 (+0.51%) | 17 / 4 / 19 (+0.51%) | 2 / 0 / 8 (+1.21%) | | |
   | views2 W=4000 vs plain W=4000 | 30 / 7 / 23 (-0.16%) | 14 / 2 / 4 (-0.71%) | 16 / 5 / 19 (+0.11%) | 7 / 0 / 3 (-1.63%) | | |
   | views2 W=4000 vs plain W=2000 | 40 / 3 / 17 (-1.06%) | 14 / 1 / 5 (-0.95%) | 26 / 2 / 12 (-1.11%) | | | |
   Takeaway: at 2x the cost of plain W=1000, width is the better use at 8x8: plain W=2000 beats both views2 W=1000 (+0.72%, longer
   on 33 of 60) and best-of (+0.21%; equal on dev2_8x8). Averaging the two views inside the beam gains little over W=1000 (-0.37%
   at 8x8, -0.72% at 7x7, +0.18% at 6x6, +0.09% at 10x10) and is 0.5-1.2% behind best-of at the same cost, so the twin's value
   is as a second independent run, not as a better scorer. The twin alone is as good as the original (+0.26% at 8x8, +0.27% at
   10x10), as symmetry requires, and differs on most boards (25 / 3 / 32 at 8x8), which is what best-of uses (-0.87% at 8x8, -1.11%
   at 10x10). On top of width, views2 at W=4000 vs plain W=4000 (2x cost) is -0.16% at 8x8 (30 / 7 / 23) and -1.63% at 10x10
   (7 / 0 / 3, 10 boards). No plain W=2000 at 10x10 and no plain W=8000, so neither 10x10 gain has an equal-cost width reference.
   views2 W=4000 on dev2_8x8 took 29.7 s/board vs 24.4 on dev_8x8, while every other run is faster on dev2_8x8, so its time may
   include other load on the machine. Search results only, no code changed after them.
9. Daanbe 8x8 net in our beam (Dec 9 2026; DeepCubeA TRAIN-split boards only, the test split untouched; code at b9203d3;
   files `train/data/dev23_*`; runner `dev23_run.sh`, report `dev23_report.py`, local). The weights are Daanbe's (a DeepCubeA
   ResnetModel trained for 8x8, from the public Colab linked in dph's openslidy README; Drive zip sha256 5c1b5f3d2305a037...
   47d8, `model_state_dict.pt` sha256 b0ade7e3bd907cb1...467d). They live OUTSIDE the repo (local path in `CLAUDE.local.md`)
   and are never committed; only `model_state_dict.pt` and `environments/n_puzzle.py` were extracted, and no code from the
   zip was run. `beam_gpu.py --model dca:FILE.pt` builds the net from the state dict alone (`xsearch.SDResnet`, loaded
   strictly; tests in `train/test_sdnet.py`). Sanity: `n_puzzle.py` has goal 1..63 then blank, input = tile at each cell,
   one-hot depth 64 (same as ours), `ResnetModel(64, 64, 10000, 2000, 6, 1, batch_norm=True)`; loaded as fc1 4096 -> 10000,
   fc2 -> 2000, 6 blocks, 109.1M params; embedding-bag first layer kept (matches the dense form), but on this GPU it is slower
   than dense (82k vs 97k positions/s at chunk 16384; not changed). Value at the goal 0.00 (raw -0.04). value/MD 1.480 on
   dev_8x8's first 10 boards, 1.484 on the 40 boards below (published 1.304), i.e. ~1.13x the published length; the
   released 7x7 net on its first 10 train boards: value/MD 2.66, 2.03x published. Along published solutions (first 10
   boards) corr(value, remaining moves) 0.9992 (released 7x7: 0.940).
   Boards: first 40 of the DeepCubeA 8x8 TRAIN split (ids 0-39; mean MD 328.5). All runs `--blend 0`, default K and retry;
   all solved, 0 retried; every solution, ours and the published ones, replayed (`dev23_report.py` via `compare.replay`).
   vs published = board by board against DeepCubeA's published solution (change = ratio of summed moves).
   | Run | solved | mean moves | moves/MD | s/board | vs published: moves/board, change | shorter / equal / longer |
   |---|---|---|---|---|---|---|
   | published (DeepCubeA sheet) | 40/40 | 428.18 | 1.3035 | | | |
   | a. Daanbe W=1000 | 40/40 | 428.32 | 1.3040 | 14.3 | +0.15 (+0.04%) | 7 / 28 / 5 |
   | b. Daanbe W=1000 --views 2 | 40/40 | 427.68 | 1.3020 | 27.6 | -0.50 (-0.12%) | 17 / 11 / 12 |
   | c. Daanbe W=4000 | 40/40 | 423.77 | 1.2901 | 51.8 | -4.40 (-1.03%) | 32 / 5 / 3 |
   | d. Daanbe W=4000 --views 2 | 40/40 | 423.73 | 1.2900 | 103.2 | -4.45 (-1.04%) | 31 / 4 / 5 |
   | v10 W=4000 `--amp` (optimistic, see below) | 40/40 | 451.77 | 1.3754 | 12.4 | +23.60 (+5.51%) | 0 / 0 / 40 |
   v10 trained on these boards' published paths (path_dca_8x8 positions; ids 0 and 20 are in train.py's validation split),
   so its number is optimistic. Between runs: b vs a 17 / 12 / 11 (-0.15%); c vs a 31 / 7 / 2 (-1.06%); d vs c 16 / 8 / 16
   (-0.01%); d vs b 30 / 5 / 5 (-0.92%); a / c vs v10 W=4000: 40 / 0 / 0 (-5.19% / -6.20%).
   Takeaway: Daanbe's 8x8 net in our beam matches DeepCubeA's published 8x8 solutions at W=1000 (+0.04%, equal on 28/40) and
   beats them at W=4000 (-1.03%, shorter on 32/40), and is 6.2% shorter than v10 at the same width on every board (at ~4x
   v10's time per board: a 109M-param FC net vs v10's conv net). As at 6x6/7x7, the gap to DeepCubeA at 8x8 is the net, not
   the search. The transpose view adds nothing at 8x8 with this net (-0.12% at W=1000, -0.01% at W=4000, at 2x the cost).
   40 TRAIN-split boards only, chosen for their published solutions; not a head-to-head on the test split.
10. Daanbe width curve (Dec 9 2026; same 40 DeepCubeA 8x8 TRAIN-split boards as item 9, ids 0-39, mean MD 328.5; the test split
   untouched; code at f16d710; files `train/data/dev24_*`; runner `dev24_run.sh`, report `dev24_report.py`, local). `--model
   dca:FILE.pt --blend 0`, default K and retry, single view, W=8000 and W=16000. The first W=8000 batch (12 boards) took 96.9
   s/board, projecting ~2.2 h for W=16000 (under the 3 h limit), so both widths ran on all 40 boards: 65 min and 2.14 h. All
   solved, 0 retried; every solution, ours and the published ones, replayed (`dev24_report.py` via `compare.replay`).
   W=1000 / W=4000 / v10 = item 9's runs. vs published as in item 9.
   | Run | solved | mean moves | moves/MD | s/board | vs published: moves/board, change | shorter / equal / longer |
   |---|---|---|---|---|---|---|
   | published (DeepCubeA sheet) | 40/40 | 428.18 | 1.3035 | | | |
   | Daanbe W=1000 (item 9) | 40/40 | 428.32 | 1.3040 | 14.3 | +0.15 (+0.04%) | 7 / 28 / 5 |
   | Daanbe W=4000 (item 9) | 40/40 | 423.77 | 1.2901 | 51.8 | -4.40 (-1.03%) | 32 / 5 / 3 |
   | Daanbe W=8000 | 40/40 | 422.07 | 1.2850 | 97.6 | -6.10 (-1.42%) | 37 / 2 / 1 |
   | Daanbe W=16000 | 40/40 | 420.88 | 1.2813 | 192.8 | -7.30 (-1.70%) | 37 / 1 / 2 |
   | v10 W=4000 `--amp` (optimistic, see item 9) | 40/40 | 451.77 | 1.3754 | 12.4 | +23.60 (+5.51%) | 0 / 0 / 40 |
   Between widths, shorter / equal / longer (change in summed moves; moves/board):
   | Comparison | boards | result |
   |---|---|---|
   | W=8000 vs W=4000 | 40 | 21 / 17 / 2 (-0.40%; -1.70) |
   | W=16000 vs W=4000 | 40 | 27 / 10 / 3 (-0.68%; -2.90) |
   | W=16000 vs W=8000 | 40 | 18 / 17 / 5 (-0.28%; -1.20) |
   | W=4000 vs W=1000 (item 9) | 40 | 31 / 7 / 2 (-1.06%; -4.55) |
   Caveats: item 9's runs used the embedding-bag first layer, these the dense one (same function up to rounding), so the
   comparisons with W=1000 / W=4000, in moves and in time, also cross that change. `train/beam_gpu.py` had uncommitted edits
   from other work when the W=16000 run started (`record_every`, active only with `record_top`, which is off here), so the search
   code it ran is the committed one.
   Takeaway: width still pays, at a falling rate: each doubling past W=4000 costs ~1.9-2x the time and saves 0.40%, then
   0.28%. At W=16000 the solutions are 1.70% shorter than DeepCubeA's published ones (37 of 40 boards), at 3.2 min per board;
   W=4000 already gets 4.40 of those 7.30 moves at 52 s. 40 TRAIN-split boards only; not a head-to-head on the test split.
11. v12: native 8x8 teacher and layer sets (Dec 9-10 2026; one seed each; dev boards only; code at 1df0d66, no code changes
   after it; files `train/data/lay_*`, `train/models/v12*`, `train/models/v10_eval_lay.log`, `train/data/dev25_*`; runners
   `train/data/lay_run.sh`, `v12_train.sh`, `dev25_run.sh`, reports `v12_train_report.py`, `dev25_report.py`, `lay_split.py`,
   local). Teacher = Daanbe's 8x8 net (item 9), outside the repo. New code: `train.py --teacher-file SIZE=PATH` (a released
   state dict as one size's teacher); `train/layers.py` + `train.py --layers` (same-layer sets: 32 positions from one depth
   of one board, 16 from v10's W=1000 beam and 16 from Daanbe's W=250 beam where both have enough, each labelled with
   Daanbe's value; pairwise order loss over pairs more than 2 moves apart by that value; boards with id % 10 == 1 held out).
   Fresh TRAINING boards: `gen_data boards 8 500 2508000000000` -> `lay_boards_8x8.txt` (500 distinct; no repeats with any
   other 8x8 board in train/data, train/ext, data). `layers.py build` (every 8th depth, 58 min): "500 boards (500 solved, 500 by
   the second beam) -> 28,362 records x 32; teacher spread within a record: mean 27.6, median 26.4 moves"; "mixed records:
   26,741; teacher value of the first beam's positions minus the second beam's: mean +22.79 moves (first beam's worse on 100%
   of records)".
   Diagnostic, v10 vs Daanbe. Local agreement on the 8x8 files is in the training table below (grand_pairs 0.877-0.878). Whole
   layer (`layers.py agree`, all records), layer_pairs / layer_top:
   | Records | v10 | v10 ensemble (3 seeds, smean) | Manhattan |
   |---|---|---|---|
   | all (28,362) | 0.672 / 0.422 | 0.705 / 0.437 | 0.438 / 0.254 |
   | first third of the search | 0.235 / 0.113 | 0.291 / 0.142 | 0.103 / 0.033 |
   | middle third | 0.856 / 0.530 | 0.888 / 0.543 | 0.427 / 0.226 |
   | last third | 0.882 / 0.613 | 0.894 / 0.619 | 0.740 / 0.494 |
   Most pairs are one position from each beam, and each beam's positions were selected by its own net, so selection alone
   pushes v10 toward "wrong" on them. Split by pair type on the 2,844 held-out records (`lay_split.py`), layer_pairs:
   | Net | all | both from v10's beam | both from Daanbe's beam | one of each | first third: all / both v10 / one of each |
   |---|---|---|---|---|---|
   | v10 | 0.677 | 0.665 | 0.773 | 0.677 | 0.233 / 0.620 / 0.136 |
   | v12a | 0.934 | 0.838 | 0.817 | 0.969 | 0.912 / 0.898 / 0.916 |
   | v12b | 0.975 | 0.916 | 0.861 | 0.999 | 0.988 / 0.962 / 0.996 |
   Training: v12a = v10's command (seed 0) with `--teacher-ens-sizes 10` and `--teacher-file 8=DAANBE`; v12b = v12a plus
   `--layers lay_8x8.npz@1.0`. Checkpoint args differ from v10's only in these (and out). `--teacher-ens-frac 0.06` applies to
   ensemble sizes only, so the 8x8 teacher now scores 256 positions per batch instead of v10's 61: v12a vs v10 changes both
   the teacher and that number. v12a 84.0 min, v12b 90.5. teacher_loss (first -> last window) 0.331 -> 0.187 / 0.371 -> 0.193;
   layers_loss (v12b) 0.303 -> 0.029. End of training, grand_pairs / child_pairs / child_top1 vs each size's teacher (8x8 vs
   Daanbe for all three nets; v10 = `--eval-only`, and it was trained on the 6-net ensemble's 8x8 ordering instead):
   | File | v10 | v12a | v12b |
   |---|---|---|---|
   | exact 4x4 | 0.918 / 0.937 / 0.896 | 0.922 / 0.943 / 0.900 | 0.922 / 0.935 / 0.894 |
   | dca_5x5 | 0.889 / 0.917 / 0.916 | 0.900 / 0.924 / 0.918 | 0.889 / 0.919 / 0.927 |
   | dca_6x6 | 0.918 / 0.932 / 0.917 | 0.928 / 0.936 / 0.920 | 0.925 / 0.935 / 0.916 |
   | dca_7x7 | 0.911 / 0.918 / 0.901 | 0.916 / 0.919 / 0.906 | 0.912 / 0.918 / 0.903 |
   | op2_6x6 | 0.901 / 0.921 / 0.909 | 0.915 / 0.931 / 0.914 | 0.912 / 0.928 / 0.912 |
   | op2_7x7 | 0.892 / 0.910 / 0.889 | 0.896 / 0.914 / 0.899 | 0.899 / 0.913 / 0.895 |
   | op3_6x6 | 0.916 / 0.928 / 0.911 | 0.922 / 0.937 / 0.917 | 0.918 / 0.933 / 0.912 |
   | op3_7x7 | 0.893 / 0.914 / 0.894 | 0.893 / 0.913 / 0.904 | 0.893 / 0.914 / 0.897 |
   | dca_8x8 (Daanbe) | 0.878 / 0.894 / 0.866 | 0.924 / 0.932 / 0.917 | 0.928 / 0.935 / 0.915 |
   | op_8x8 (Daanbe) | 0.878 / 0.860 / 0.773 | 0.924 / 0.905 / 0.851 | 0.928 / 0.911 / 0.855 |
   | op2_8x8 (Daanbe) | 0.877 / 0.890 / 0.870 | 0.921 / 0.926 / 0.909 | 0.925 / 0.922 / 0.913 |
   | 10x10 (6-net ensemble) | 0.861 / 0.866 / 0.722 | 0.857 / 0.859 / 0.724 | 0.857 / 0.857 / 0.712 |
   | whole 8x8 layer, train.py's 2,000 held-out records: layer_pairs / layer_top | 0.679 / 0.425 | (not logged; see split) | 0.975 / 0.638 |
   Search, v12a / v12b single net `--amp --blend 0`; Daanbe = `--model dca:FILE.pt --blend 0` (fp32); default retry; v10 = dev18
   (W=1000) / dev19 (W=4000). All boards solved and 0 retried in every run; all solutions replayed (`dev25_report.py`).
   moves/MD (s/board):
   | Run | dev_8x8 (20) | dev2_8x8 (40) | 8x8 combined (60) | dev_10x10 (10) | dev_6x6 (30) | dev_7x7 (30) |
   |---|---|---|---|---|---|---|
   | v10 W=1000 | 1.3888 (4.20) | 1.3809 (3.46) | 1.3836 (3.71) | 1.4016 (13.23) | 1.3343 (1.02) | 1.3674 (2.13) |
   | v12a W=1000 | 1.3445 (4.13) | 1.3320 (3.38) | 1.3362 (3.63) | 1.3811 (12.99) | 1.3250 (1.03) | 1.3533 (2.14) |
   | v12b W=1000 | 1.3287 (4.08) | 1.3223 (3.36) | 1.3244 (3.60) | 1.3546 (12.75) | 1.3241 (1.04) | 1.3444 (2.14) |
   | Daanbe W=1000 | 1.3001 (14.73) | 1.2938 (12.88) | 1.2959 (13.50) | | | |
   | v10 W=4000 | 1.3657 (12.71) | 1.3517 (12.20) | 1.3564 (12.37) | 1.3907 (41.68) | | |
   | v12a W=4000 | 1.3199 (12.44) | 1.3122 (12.09) | 1.3148 (12.21) | 1.3593 (41.16) | | |
   | v12b W=4000 | 1.3077 (12.46) | 1.3066 (12.13) | 1.3070 (12.24) | 1.3285 (39.98) | | |
   | Daanbe W=4000 | 1.2874 (49.96) | 1.2829 (48.94) | 1.2844 (49.28) | | | |
   Mean moves, 60 8x8 boards, W=1000 / W=4000: v10 454.50 / 445.57, v12a 438.93 / 431.90, v12b 435.07 / 429.33, Daanbe 425.70 /
   421.93; dev_10x10: v10 900.4 / 893.4, v12a 887.2 / 873.2, v12b 870.2 / 853.4. Shorter / equal / longer (change in summed moves):
   | Comparison | dev_8x8 | dev2_8x8 | 8x8 combined | dev_10x10 | dev_6x6 | dev_7x7 |
   |---|---|---|---|---|---|---|
   | v12a vs v10, W=1000 | 19 / 0 / 1 (-3.19%) | 39 / 1 / 0 (-3.54%) | 58 / 1 / 1 (-3.43%) | 6 / 0 / 4 (-1.47%) | 13 / 13 / 4 (-0.69%) | 18 / 5 / 7 (-1.03%) |
   | v12b vs v10, W=1000 | 19 / 0 / 1 (-4.33%) | 40 / 0 / 0 (-4.25%) | 59 / 0 / 1 (-4.28%) | 8 / 0 / 2 (-3.35%) | 13 / 14 / 3 (-0.77%) | 21 / 3 / 6 (-1.68%) |
   | v12b vs v12a, W=1000 | 13 / 0 / 7 (-1.17%) | 27 / 2 / 11 (-0.73%) | 40 / 2 / 18 (-0.88%) | 7 / 1 / 2 (-1.92%) | 7 / 17 / 6 (-0.07%) | 16 / 4 / 10 (-0.65%) |
   | v12a vs v10, W=4000 | 18 / 2 / 0 (-3.36%) | 37 / 2 / 1 (-2.92%) | 55 / 4 / 1 (-3.07%) | 7 / 0 / 3 (-2.26%) | | |
   | v12b vs v10, W=4000 | 20 / 0 / 0 (-4.25%) | 37 / 1 / 2 (-3.34%) | 57 / 1 / 2 (-3.64%) | 10 / 0 / 0 (-4.48%) | | |
   | v12b vs v12a, W=4000 | 12 / 4 / 4 (-0.92%) | 26 / 5 / 9 (-0.43%) | 38 / 9 / 13 (-0.59%) | 7 / 1 / 2 (-2.27%) | | |
   | v12a W=4000 vs W=1000 | 16 / 2 / 2 (-1.83%) | 30 / 3 / 7 (-1.49%) | 46 / 5 / 9 (-1.60%) | 9 / 0 / 1 (-1.58%) | | |
   | v12b W=4000 vs W=1000 | 15 / 1 / 4 (-1.58%) | 32 / 3 / 5 (-1.19%) | 47 / 4 / 9 (-1.32%) | 8 / 1 / 1 (-1.93%) | | |
   Against Daanbe's own net in our beam:
   | Comparison | dev_8x8 | dev2_8x8 | 8x8 combined |
   |---|---|---|---|
   | v10 vs Daanbe, W=1000 | 0 / 0 / 20 (+6.82%) | 0 / 0 / 40 (+6.74%) | 0 / 0 / 60 (+6.77%) |
   | v12a vs Daanbe, W=1000 | 0 / 0 / 20 (+3.41%) | 2 / 0 / 38 (+2.96%) | 2 / 0 / 58 (+3.11%) |
   | v12b vs Daanbe, W=1000 | 0 / 3 / 17 (+2.20%) | 1 / 1 / 38 (+2.20%) | 1 / 4 / 55 (+2.20%) |
   | v10 vs Daanbe, W=4000 | 0 / 0 / 20 (+6.09%) | 0 / 0 / 40 (+5.36%) | 0 / 0 / 60 (+5.60%) |
   | v12a vs Daanbe, W=4000 | 0 / 1 / 19 (+2.52%) | 2 / 0 / 38 (+2.28%) | 2 / 1 / 57 (+2.36%) |
   | v12b vs Daanbe, W=4000 | 1 / 3 / 16 (+1.58%) | 2 / 3 / 35 (+1.84%) | 3 / 6 / 51 (+1.75%) |
   | v12a W=4000 vs Daanbe W=1000 (about equal time) | 2 / 1 / 17 (+1.52%) | 5 / 4 / 31 (+1.43%) | 7 / 5 / 48 (+1.46%) |
   | v12b W=4000 vs Daanbe W=1000 (about equal time) | 5 / 1 / 14 (+0.58%) | 7 / 6 / 27 (+0.99%) | 12 / 7 / 41 (+0.85%) |
   Takeaway: the native 8x8 teacher is a clear gain at 8x8: v12a is 3.4% / 3.1% shorter than v10 at W=1000 /
   4000, well outside the 0.3% spread of the v10 seeds, at the same time per board (the two changes in v12a, teacher and
   positions per batch, are not separated). The layer sets add 0.9% / 0.6% at 8x8 and 1.9% / 2.3% at 10x10 (10 boards), a size
   they do not contain, and little at 6x6/7x7 (-0.07% / -0.65%); with one seed each, and 8x8 wins of 40 / 2 / 18 and 38 / 9 / 13,
   this smaller gain still needs more seeds. Together v12b closes about two thirds of v10's gap to its teacher at equal W
   (+6.8% -> +2.2% at W=1000, +5.6% -> +1.8% at W=4000), and at about equal time it is 0.85% longer than Daanbe's net (12 / 7 / 41),
   so at 8x8 the 109M-param teacher is still the better use of ~13 s/board, while v12b gets within 2.2% of the teacher's W=1000
   solutions at about a quarter of its time. v12a, without any layer sets, already orders held-out layers far better than v10
   (0.934 vs 0.677), so v10's poor whole-layer score comes mostly from its 8x8 training (teacher or positions per batch), not
   from a limit of the local order loss. v10's very low 0.235 in early layers is mostly the cross-beam selection effect: on
   pairs within its own beam it scores 0.620.
12. v13: round-2 layer sets, 10x10 teacher, lifetime check (Dec 10 2026; one seed each; dev boards only; code at 00e5f4a, no code
   changes after it; files `train/data/lay2_*`, `life_w*`, `dev26_*`, `train/models/v13*`, `v12b_eval_v13*`; runners
   `train/data/lay2_run.sh`, `v13_train.sh`, `dev26_run.sh`, reports `v13_train_report.py`, `lay_split2.py`, `v13_check.py`,
   `dev26_report.py`, local). New code (00e5f4a): `Searcher.keep_links`, `layers.py build --life / --teacher life`,
   `layers.py life`; all six test files passed before the commit.
   Fresh TRAINING boards: `gen_data boards 8 500 2608000000000` -> `lay2_boards_8x8.txt`; new DEV set: `gen_data boards 9 30
   3009000000000` -> `dev_9x9.txt`. Both distinct, no repeats with any other board file in train/data, train/ext, data.
   Round-2 layer sets: v12b's W=1000 beam + Daanbe's W=250 beam, labelled by Daanbe's net (every 8th depth, 32 positions, 57
   min): "500 boards (500 solved, 500 by the second beam) -> 26,914 records x 32; teacher spread within a record: mean 9.1, median
   7.6 moves"; "mixed records: 26,553; teacher value of the first beam's positions minus the second beam's: mean +4.03 moves (first
   beam's worse on 90% of records)". (Round 1, with v10's beam: spread 27.6 / 26.4, +22.79 moves, 100%.)
   Lifetime check: first 40 of these boards, v12b's beam, 64 positions per record, lifetimes capped at 64. `build` (2.3 / 8.1 min):
   W=1000: "lifetimes (cap 64): >= 1: 71.0%, >= 4: 42.8%, >= 8: 27.3%, >= 16: 14.2%, >= 32: 5.9%, >= 64: 2.6%; median 2"; 40/40
   solved, 2,129 records, teacher spread mean 7.4, median 6.8.
   W=4000: "lifetimes (cap 64): >= 1: 70.8%, >= 4: 42.3%, >= 8: 26.6%, >= 16: 13.5%, >= 32: 5.4%, >= 64: 2.3%; median 2"; 40/40
   solved, 2,106 records, teacher spread mean 7.9, median 7.3.
   `layers.py life` (pairs where i lives at least D layers longer than j; T = Daanbe's net, N = v12b's score; "T clear" = teacher
   gap > 2 moves):
   ```
   W=1000
         records   D      pairs  N with life    T clear  T with life  T with N |  N against life, T clear  T with life there
             all   8  1,610,840       0.8263    686,077       0.8918    0.8439 |                   88,295             0.6859
             all  16    879,080       0.8441    422,241       0.9290    0.8772 |                   45,907             0.7382
             all  32    383,153       0.8556    209,504       0.9524    0.9048 |                   19,841             0.7513
     first third   8    482,422       0.8331    145,226       0.9192    0.8685 |                   15,581             0.7363
     first third  16    243,920       0.8508     84,734       0.9477    0.8958 |                    7,561             0.7910
     first third  32     89,912       0.8682     37,224       0.9656    0.9158 |                    2,877             0.8220
    middle third   8    566,954       0.8274    222,156       0.8780    0.8259 |                   29,242             0.6981
    middle third  16    297,156       0.8476    131,332       0.9177    0.8624 |                   14,396             0.7523
    middle third  32    113,174       0.8642     57,302       0.9483    0.8884 |                    5,455             0.8148
      last third   8    561,464       0.8192    318,695       0.8889    0.8453 |                   43,472             0.6596
      last third  16    338,004       0.8362    206,175       0.9285    0.8790 |                   23,950             0.7131
      last third  32    180,067       0.8439    114,978       0.9501    0.9094 |                   11,509             0.7034
   W=4000
             all   8  1,557,408       0.8318    694,246       0.8891    0.8444 |                   88,172             0.6757
             all  16    825,803       0.8513    415,094       0.9278    0.8791 |                   44,178             0.7285
             all  32    339,717       0.8605    193,887       0.9518    0.9060 |                   18,354             0.7419
     first third   8    463,123       0.8490    152,003       0.9191    0.8767 |                   14,797             0.7176
     first third  16    224,797       0.8705     85,242       0.9506    0.9070 |                    6,637             0.7800
     first third  32     76,072       0.8854     33,682       0.9718    0.9269 |                    2,148             0.8520
    middle third   8    550,128       0.8298    230,700       0.8801    0.8241 |                   30,437             0.7122
    middle third  16    282,710       0.8500    133,912       0.9231    0.8611 |                   14,917             0.7785
    middle third  32    100,744       0.8662     54,800       0.9570    0.8873 |                    5,336             0.8583
      last third   8    544,157       0.8193    311,543       0.8811    0.8438 |                   42,938             0.6355
      last third  16    318,296       0.8390    195,940       0.9211    0.8794 |                   22,624             0.6804
      last third  32    162,901       0.8453    105,405       0.9426    0.9090 |                   10,870             0.6629
   ```
   On these pairs Daanbe's net agrees with the lifetime order more often than with v12b's score (all, D = 8 / 16 / 32: 0.892 / 0.929 /
   0.952 vs 0.844 / 0.877 / 0.905 at W=1000), and where v12b ranks the shorter-lived position better it sides with the lifetime in
   64-86% of pairs. W=4000 lifetimes are no better than W=1000's. The pairs are a selected subset (only 27% of positions live 8+
   layers, and 43% of the D=8 pairs are teacher-clear), and no net has been trained on lifetimes yet.
   Training: v13a = v12b's command with `--layers lay_8x8.npz@1.0 lay2_8x8.npz@1.0`; v13b = v13a with `--teacher-ens v12a.pt,v12b.pt`
   for 10x10. Checkpoint args differ from v12b's only in these (and out). Each layer step draws one of the two files at random, so
   lay_8x8 gets half of v12b's layer batches. v13a 90.4 min, v13b 89.5 (v12b 90.5). First -> last window: teacher_loss 0.446 ->
   0.272 / 0.436 -> 0.231 (v12b 0.371 -> 0.193), layers_loss 0.651 -> 0.153 / 0.647 -> 0.117 (v12b, lay_8x8 only, 0.303 -> 0.029).
   End of training, grand_pairs / child_pairs / child_top1 (v12b `--eval-only` on v13a's data reproduces its logged last eval):
   | File (teacher) | v12b | v13a | v13b |
   |---|---|---|---|
   | dca_8x8 (Daanbe) | 0.928 / 0.935 / 0.915 | 0.885 / 0.900 / 0.868 | 0.907 / 0.914 / 0.883 |
   | op_8x8 (Daanbe) | 0.928 / 0.911 / 0.855 | 0.887 / 0.853 / 0.772 | 0.895 / 0.865 / 0.803 |
   | op2_8x8 (Daanbe) | 0.925 / 0.922 / 0.913 | 0.869 / 0.884 / 0.842 | 0.890 / 0.895 / 0.873 |
   | 10x10 (v9/v3 6-net ensemble: v12b's and v13a's teacher) | 0.857 / 0.857 / 0.712 | 0.839 / 0.838 / 0.685 | 0.846 / 0.842 / 0.702 |
   | 10x10 (v12a + v12b: v13b's teacher; v12b is half of it) | 1.000 / 0.999 / 0.941 | 0.966 / 0.963 / 0.838 | 0.976 / 0.968 / 0.842 |
   | layers lay_8x8 held-out: layer_pairs / layer_top | 0.975 / 0.638 | 0.943 / 0.591 | 0.955 / 0.605 |
   | layers lay2_8x8 held-out: layer_pairs / layer_top | 0.628 / 0.436 | 0.726 / 0.439 | 0.753 / 0.464 |
   Agreement with DeepCubeA at 4x4-7x7 also falls on every file (grand_pairs dca_6x6 0.925 -> 0.890 / 0.907, dca_7x7 0.912 -> 0.886 /
   0.895). layer_pairs on lay2's TRAINING / held-out records (`v13_check.py`): v12b 0.649 / 0.626 (it saw neither), v13a 0.923 /
   0.724, v13b 0.942 / 0.752; lay2's stored teacher values match a fresh recomputation.
   `lay_split2.py` on lay2's 2,684 held-out records (50 boards; "first" = v12b's beam), layer_pairs; n = pairs with a teacher gap > 2:
   | Net, part of the search | all (n 601,107) | both from v12b's beam (n 116,798) | both from Daanbe's beam (n 28,108) | one of each (n 456,201) |
   |---|---|---|---|---|
   | v12b, all | 0.626 | 0.756 | 0.873 | 0.577 |
   | v12b, first / middle / last third | 0.472 / 0.537 / 0.779 | 0.777 / 0.724 / 0.767 | 0.923 / 0.828 / 0.876 | 0.395 / 0.486 / 0.771 |
   | v13a, all | 0.724 | 0.701 | 0.795 | 0.725 |
   | v13a, first / middle / last third | 0.686 / 0.694 / 0.767 | 0.775 / 0.700 / 0.666 | 0.865 / 0.741 / 0.797 | 0.663 / 0.691 / 0.795 |
   | v13b, all | 0.752 | 0.728 | 0.817 | 0.754 |
   | v13b, first / middle / last third | 0.743 / 0.715 / 0.785 | 0.798 / 0.725 / 0.698 | 0.884 / 0.778 / 0.816 | 0.728 / 0.711 / 0.808 |
   Search, single nets, `--amp --blend 0`, default retry (v10 = dev18, v12b and Daanbe = dev25; v10 and v12b on dev_9x9 run here).
   All boards solved and 0 retried in every run; all solutions replayed (`dev26_report.py`; two comparisons again with
   `compare.py`). moves/MD (s/board):
   | Run | dev_8x8 (20) | dev2_8x8 (40) | 8x8 combined (60) | dev_10x10 (10) | dev_6x6 (30) | dev_7x7 (30) | dev_9x9 (30) |
   |---|---|---|---|---|---|---|---|
   | v10 W=1000 | 1.3888 (4.20) | 1.3809 (3.46) | 1.3836 (3.71) | 1.4016 (13.23) | 1.3343 (1.02) | 1.3674 (2.13) | 1.3983 (6.97) |
   | v12b W=1000 | 1.3287 (4.08) | 1.3223 (3.36) | 1.3244 (3.60) | 1.3546 (12.75) | 1.3241 (1.04) | 1.3444 (2.14) | 1.3241 (6.95) |
   | v13a W=1000 | 1.3615 (4.10) | 1.3546 (3.40) | 1.3569 (3.63) | 1.4365 (13.30) | 1.3514 (1.02) | 1.3564 (2.11) | 1.4471 (7.45) |
   | v13b W=1000 | 1.3411 (4.08) | 1.3422 (3.39) | 1.3419 (3.62) | 1.4440 (13.64) | 1.3392 (1.02) | 1.3554 (2.12) | 1.4268 (7.19) |
   | Daanbe W=1000 | 1.3001 (14.73) | 1.2938 (12.88) | 1.2959 (13.50) | | | | |
   | v12b W=4000 | 1.3077 (12.46) | 1.3066 (12.13) | 1.3070 (12.24) | 1.3285 (39.98) | | | |
   | v13a W=4000 | 1.3445 (12.90) | 1.3341 (12.44) | 1.3376 (12.59) | 1.4206 (42.77) | | | |
   | v13b W=4000 | 1.3211 (12.66) | 1.3238 (12.25) | 1.3229 (12.39) | 1.4150 (42.40) | | | |
   | Daanbe W=4000 | 1.2874 (49.96) | 1.2829 (48.94) | 1.2844 (49.28) | | | | |
   Mean moves, 60 8x8 boards, W=1000 / W=4000: v12b 435.07 / 429.33, v13b 440.80 / 434.57, v13a 445.73 / 439.40, Daanbe 425.70 /
   421.93; dev_10x10: v12b 870.2 / 853.4, v13a 922.8 / 912.6, v13b 927.6 / 909.0; dev_9x9, W=1000: v12b 625.87, v10 660.93, v13b
   674.40, v13a 684.00. Shorter / equal / longer (change in summed moves):
   | Comparison | dev_8x8 | dev2_8x8 | 8x8 combined | dev_10x10 | dev_6x6 | dev_7x7 | dev_9x9 |
   |---|---|---|---|---|---|---|---|
   | v13a vs v12b, W=1000 | 1 / 1 / 18 (+2.47%) | 3 / 4 / 33 (+2.44%) | 4 / 5 / 51 (+2.45%) | 0 / 0 / 10 (+6.04%) | 3 / 4 / 23 (+2.06%) | 13 / 2 / 15 (+0.89%) | 0 / 0 / 30 (+9.29%) |
   | v13b vs v12b, W=1000 | 5 / 0 / 15 (+0.94%) | 5 / 0 / 35 (+1.51%) | 10 / 0 / 50 (+1.32%) | 0 / 0 / 10 (+6.60%) | 2 / 10 / 18 (+1.14%) | 7 / 5 / 18 (+0.82%) | 0 / 0 / 30 (+7.75%) |
   | v13b vs v13a, W=1000 | 14 / 0 / 6 (-1.49%) | 27 / 3 / 10 (-0.91%) | 41 / 3 / 16 (-1.11%) | 6 / 0 / 4 (+0.52%) | 17 / 8 / 5 (-0.90%) | 11 / 4 / 15 (-0.07%) | 20 / 0 / 10 (-1.40%) |
   | v12b vs v10, W=1000 (item 11 except 9x9) | 19 / 0 / 1 (-4.33%) | 40 / 0 / 0 (-4.25%) | 59 / 0 / 1 (-4.28%) | 8 / 0 / 2 (-3.35%) | 13 / 14 / 3 (-0.77%) | 21 / 3 / 6 (-1.68%) | 29 / 0 / 1 (-5.31%) |
   | v13a vs v12b, W=4000 | 3 / 0 / 17 (+2.81%) | 5 / 2 / 33 (+2.11%) | 8 / 2 / 50 (+2.34%) | 0 / 0 / 10 (+6.94%) | | | |
   | v13b vs v12b, W=4000 | 5 / 1 / 14 (+1.02%) | 7 / 4 / 29 (+1.32%) | 12 / 5 / 43 (+1.22%) | 1 / 0 / 9 (+6.52%) | | | |
   | v13b vs v13a, W=4000 | 15 / 3 / 2 (-1.74%) | 23 / 4 / 13 (-0.78%) | 38 / 7 / 15 (-1.10%) | 5 / 0 / 5 (-0.39%) | | | |
   | v13a W=4000 vs W=1000 | 15 / 0 / 5 (-1.25%) | 32 / 1 / 7 (-1.51%) | 47 / 1 / 12 (-1.42%) | 7 / 1 / 2 (-1.11%) | | | |
   | v13b W=4000 vs W=1000 | 15 / 4 / 1 (-1.49%) | 30 / 3 / 7 (-1.37%) | 45 / 7 / 8 (-1.41%) | 8 / 0 / 2 (-2.01%) | | | |
   Against Daanbe's own net in our beam:
   | Comparison | dev_8x8 | dev2_8x8 | 8x8 combined |
   |---|---|---|---|
   | v12b vs Daanbe, W=1000 | 0 / 3 / 17 (+2.20%) | 1 / 1 / 38 (+2.20%) | 1 / 4 / 55 (+2.20%) |
   | v13a vs Daanbe, W=1000 | 0 / 0 / 20 (+4.72%) | 0 / 0 / 40 (+4.70%) | 0 / 0 / 60 (+4.71%) |
   | v13b vs Daanbe, W=1000 | 0 / 0 / 20 (+3.15%) | 0 / 0 / 40 (+3.75%) | 0 / 0 / 60 (+3.55%) |
   | v12b vs Daanbe, W=4000 | 1 / 3 / 16 (+1.58%) | 2 / 3 / 35 (+1.84%) | 3 / 6 / 51 (+1.75%) |
   | v13a vs Daanbe, W=4000 | 0 / 0 / 20 (+4.44%) | 0 / 0 / 40 (+3.99%) | 0 / 0 / 60 (+4.14%) |
   | v13b vs Daanbe, W=4000 | 1 / 0 / 19 (+2.62%) | 0 / 0 / 40 (+3.18%) | 1 / 0 / 59 (+2.99%) |
   | v12b W=4000 vs Daanbe W=1000 (about equal time) | 5 / 1 / 14 (+0.58%) | 7 / 6 / 27 (+0.99%) | 12 / 7 / 41 (+0.85%) |
   | v13a W=4000 vs Daanbe W=1000 (about equal time) | 0 / 0 / 20 (+3.41%) | 0 / 2 / 38 (+3.12%) | 0 / 2 / 58 (+3.22%) |
   | v13b W=4000 vs Daanbe W=1000 (about equal time) | 1 / 2 / 17 (+1.61%) | 3 / 2 / 35 (+2.32%) | 4 / 4 / 52 (+2.08%) |
   Takeaway: the second round of layer sets makes search worse at every size: v13a / v13b vs v12b at W=1000 +2.5% / +1.3% at 8x8 (the
   size of the sets), +2.1% / +1.1% at 6x6, +0.9% / +0.8% at 7x7, +9.3% / +7.8% at 9x9 (longer on all 30 boards) and +6.0% / +6.6% at
   10x10 (longer on all 10); W=4000 says the same at 8x8 and 10x10. v12b stays the best single net. The nets memorize lay2 rather than learn it
   (layer_pairs 0.92-0.94 on its training records, 0.72-0.75 held-out), as v11 did with its pairs. Its records are much finer
   than round 1's (spread 9 vs 28 moves). What they gain on held-out records is all in cross-beam pairs (0.577 -> 0.725 / 0.754): pairs
   from one beam get worse (both from v12b's: 0.756 -> 0.701 / 0.728; both from Daanbe's: 0.873 -> 0.795 / 0.817), and agreement with every
   teacher drops. So held-out layer_pairs went up while search got worse: on its own it is not a metric to select on. v12b + v12a as
   the 10x10 teacher (v13b vs v13a) does not help at 10x10 (+0.5% / -0.4%, 10 boards) and is 1.1% shorter at 8x8, 1.4% at 9x9, one seed
   each; not tried without lay2, so its effect on v12b's recipe is unknown. Lifetimes do carry ordering information v12b lacks, by
   Daanbe's judgment, but so did lay2's labels, so this does not show that training on them would help. v12b transfers well to 9x9, a size no
   net trains on: 1.3241, -5.3% vs v10 (29 / 0 / 1).
13. v14: 10x10 teacher refresh; lifetime sets (Dec 10 2026; one seed each; dev boards only; code at 272acd7, no code changes
   after it; files `train/data/life_{boards_,}{9x9,10x10}*`, `dev27_*`, `train/models/v14*`, `v12b_eval_v14b*`,
   `v14a_eval_v14b*`; runners `train/data/v14_all.sh`, `life_run.sh`, `v14_train.sh`, `dev27_run.sh`, reports
   `v14_train_report.py`, `dev27_report.py`, `v14_replay.py`, local). Two arms, each v12b's recipe with one change: v14a = v12a + v12b
   as the 10x10 teacher in place of the six v9/v3 nets (v13b's teacher, here without lay2); v14b = v12b plus lifetime layer sets at
   9x9 and 10x10. New code (272acd7): `train.py --layers-sub K` (train on a fresh random K of each record's positions),
   `--layers-each` (each `--layers` file drawn independently with probability `--layers-share`, instead of one file per layer step),
   per-file `layers_loss_*`, `train_layer_pairs` in evals; all six test files passed before the commit.
   Boards (seeds): TRAINING `gen_data boards 9 400 2709000000000` -> `life_boards_9x9.txt`, `boards 10 400 2710000000000` ->
   `life_boards_10x10.txt`; new DEV set `boards 10 20 3110000000000` -> `dev2_10x10.txt`. All distinct, no repeats with any other board
   file in train/data, train/ext, data.
   Lifetime sets: v12b's own W=1000 beam, every 8th depth, 128 positions per record, label = -(layers the position keeps a
   descendant in the beam, capped at 64) / 8; no teacher net. "teacher spread" below is therefore in units of 8 layers, not moves.
   9x9 (42 min): "lifetimes (cap 64): >= 1: 70.0%, >= 4: 40.8%, >= 8: 25.2%, >= 16: 12.5%, >= 32: 5.0%, >= 64: 2.0%; median 2"; "400
   boards (400 solved) -> 31,014 records x 128; teacher spread within a record: mean 7.5, median 8.0 moves".
   10x10 (65 min): "lifetimes (cap 64): >= 1: 68.6%, >= 4: 37.9%, >= 8: 22.3%, >= 16: 10.4%, >= 32: 3.9%, >= 64: 1.4%; median 2"; "400
   boards (400 solved) -> 43,626 records x 128; teacher spread within a record: mean 7.1, median 8.0 moves".
   Training, 30k steps, seed 0: v14a = v12b's command with `--teacher-ens v12a.pt,v12b.pt`; v14b = v12b's command with `--layers
   lay_8x8.npz@1.0 life_9x9.npz@0.25 life_10x10.npz@0.25 --layers-each --layers-sub 32` (share 0.5, gap 2 = 16 layers of lifetime;
   lay_8x8 keeps v12b's share and all its 32 positions). Checkpoint args differ from v12b's only in these (and out). v14a 84.9 min,
   v14b 109.0 (v12b 90.5). First -> last window: teacher_loss v12b 0.371 -> 0.193, v14a 0.363 -> 0.171, v14b 0.399 -> 0.210;
   layers_loss_lay_8x8 v12b 0.303 -> 0.029, v14a 0.309 -> 0.028, v14b 0.304 -> 0.041; v14b layers_loss_life_9x9 0.817 -> 0.311,
   layers_loss_life_10x10 0.816 -> 0.296.
   End of training, grand_pairs / child_pairs / child_top1 (v12b and v14a = `--eval-only` with v14b's arguments; v12b's reproduces its
   logged last eval):
   | File (teacher) | v12b | v14a | v14b |
   |---|---|---|---|
   | exact 4x4 | 0.922 / 0.935 / 0.894 | 0.923 / 0.938 / 0.893 | 0.918 / 0.935 / 0.915 |
   | dca_5x5 | 0.889 / 0.919 / 0.927 | 0.886 / 0.920 / 0.914 | 0.888 / 0.920 / 0.918 |
   | dca_6x6 | 0.925 / 0.935 / 0.916 | 0.924 / 0.938 / 0.917 | 0.915 / 0.932 / 0.910 |
   | dca_7x7 | 0.912 / 0.918 / 0.903 | 0.911 / 0.918 / 0.903 | 0.913 / 0.916 / 0.894 |
   | op2_6x6 | 0.912 / 0.928 / 0.912 | 0.909 / 0.927 / 0.907 | 0.907 / 0.922 / 0.904 |
   | op2_7x7 | 0.899 / 0.913 / 0.895 | 0.893 / 0.909 / 0.887 | 0.902 / 0.907 / 0.884 |
   | op3_6x6 | 0.918 / 0.933 / 0.912 | 0.922 / 0.932 / 0.909 | 0.917 / 0.928 / 0.910 |
   | op3_7x7 | 0.893 / 0.914 / 0.897 | 0.897 / 0.913 / 0.901 | 0.893 / 0.911 / 0.883 |
   | dca_8x8 (Daanbe) | 0.928 / 0.935 / 0.915 | 0.928 / 0.934 / 0.925 | 0.932 / 0.939 / 0.930 |
   | op_8x8 (Daanbe) | 0.928 / 0.911 / 0.855 | 0.929 / 0.914 / 0.858 | 0.925 / 0.904 / 0.838 |
   | op2_8x8 (Daanbe) | 0.925 / 0.922 / 0.913 | 0.921 / 0.924 / 0.911 | 0.922 / 0.921 / 0.909 |
   | 10x10 (v9/v3 6-net ensemble: v12b's and v14b's teacher) | 0.857 / 0.857 / 0.712 | 0.852 / 0.855 / 0.709 | 0.833 / 0.831 / 0.685 |
   (v14a against its own 10x10 teacher, v12a + v12b: 0.990 / 0.992 / 0.891.) Layer files, layer_pairs held-out / on training records
   (layer_top held-out); the lifetimes come from v12b's own beam, which its score selected, so v12b's numbers there are flattered, and
   only v14b trained on them:
   | File | v12b | v14a | v14b |
   |---|---|---|---|
   | lay_8x8 | 0.975 / 0.989 (0.638) | 0.975 / 0.989 (0.635) | 0.973 / 0.983 (0.637) |
   | life_9x9 | 0.844 / 0.838 (0.577) | 0.728 / 0.729 (0.433) | 0.817 / 0.865 (0.524) |
   | life_10x10 | 0.832 / 0.826 (0.556) | 0.706 / 0.704 (0.411) | 0.832 / 0.870 (0.528) |
   (v14b's held-out layer_pairs on the lifetime files rise through training, 0.649 -> 0.817 and 0.674 -> 0.832, and end 0.04-0.05 under
   its training records'; v13 on lay2: 0.2 under.)
   Search, single nets, `--amp --blend 0`, default retry (v10 = dev18 / dev26, v12b = dev25 / dev26 / here on dev2_10x10 and at W=4000
   on dev_9x9 and dev2_10x10). W=4000 at 9x9/10x10 for v12b and for the v14 nets shorter than it at W=1000 on 9x9 + 10x10 combined:
   v14b only. All boards solved and 0 retried in every run; all solutions replayed (`dev27_report.py`, and by separate code in
   `v14_replay.py`). moves/MD (s/board):
   | Run | dev_8x8 (20) | dev2_8x8 (40) | 8x8 combined (60) | dev_9x9 (30) | dev_10x10 (10) | dev2_10x10 (20) | 10x10 combined (30) | dev_6x6 (30) | dev_7x7 (30) |
   |---|---|---|---|---|---|---|---|---|---|
   | v10 W=1000 | 1.3888 (4.20) | 1.3809 (3.46) | 1.3836 (3.71) | 1.3983 (6.97) | 1.4016 (13.23) | | | 1.3343 (1.02) | 1.3674 (2.13) |
   | v12b W=1000 | 1.3287 (4.08) | 1.3223 (3.36) | 1.3244 (3.60) | 1.3241 (6.95) | 1.3546 (12.75) | 1.3405 (11.69) | 1.3452 (12.04) | 1.3241 (1.04) | 1.3444 (2.14) |
   | v14a W=1000 | 1.3229 (3.97) | 1.3194 (3.31) | 1.3205 (3.53) | 1.3322 (6.55) | 1.3674 (12.80) | 1.3729 (12.10) | 1.3711 (12.33) | 1.3260 (1.02) | 1.3353 (2.09) |
   | v14b W=1000 | 1.3229 (4.03) | 1.3204 (3.36) | 1.3213 (3.58) | 1.3127 (7.35) | 1.3275 (12.43) | 1.3278 (11.80) | 1.3277 (12.01) | 1.3299 (1.03) | 1.3493 (2.14) |
   | v12b W=4000 | | | | 1.3024 (25.63) | 1.3285 (39.98) | 1.3260 (38.31) | 1.3268 (38.87) | | |
   | v14b W=4000 | | | | 1.3039 (25.95) | 1.3070 (39.38) | 1.3088 (38.79) | 1.3082 (38.99) | | |
   (v14a and v14b both sum to 8,710 moves on dev_8x8, with different lengths on all 20 boards, checked.) Mean moves, 30 10x10 boards,
   W=1000 / W=4000: v12b 864.03 / 852.23, v14b 852.77 / 840.23, v14a 880.63; dev_9x9: v12b 625.87 / 615.60, v14b 620.47 / 616.33, v14a
   629.67; 60 8x8 boards, W=1000: v14a 433.80, v14b 434.03, v12b 435.07. Shorter / equal / longer (change in summed moves):
   | Comparison | dev_8x8 | dev2_8x8 | 8x8 combined | dev_9x9 | dev_10x10 | dev2_10x10 | 10x10 combined | 9x9 + 10x10 (60) | dev_6x6 | dev_7x7 |
   |---|---|---|---|---|---|---|---|---|---|---|
   | v14a vs v12b, W=1000 | 9 / 2 / 9 (-0.43%) | 21 / 4 / 15 (-0.22%) | 30 / 6 / 24 (-0.29%) | 9 / 2 / 19 (+0.61%) | 3 / 0 / 7 (+0.94%) | 0 / 1 / 19 (+2.42%) | 3 / 1 / 26 (+1.92%) | 12 / 3 / 45 (+1.37%) | 6 / 13 / 11 (+0.15%) | 19 / 4 / 7 (-0.68%) |
   | v14b vs v12b, W=1000 | 9 / 4 / 7 (-0.43%) | 19 / 5 / 16 (-0.14%) | 28 / 9 / 23 (-0.24%) | 21 / 2 / 7 (-0.86%) | 9 / 0 / 1 (-2.00%) | 13 / 3 / 4 (-0.95%) | 22 / 3 / 5 (-1.30%) | 43 / 5 / 12 (-1.12%) | 2 / 17 / 11 (+0.44%) | 12 / 2 / 16 (+0.36%) |
   | v14b vs v14a, W=1000 | 8 / 0 / 12 (+0.00%) | 15 / 8 / 17 (+0.08%) | 23 / 8 / 29 (+0.05%) | 22 / 3 / 5 (-1.46%) | 9 / 0 / 1 (-2.91%) | 20 / 0 / 0 (-3.29%) | 29 / 0 / 1 (-3.16%) | 51 / 3 / 6 (-2.45%) | 5 / 15 / 10 (+0.29%) | 9 / 0 / 21 (+1.05%) |
   | v14b vs v12b, W=4000 | | | | 11 / 6 / 13 (+0.12%) | 9 / 0 / 1 (-1.62%) | 18 / 0 / 2 (-1.30%) | 27 / 0 / 3 (-1.41%) | 38 / 6 / 16 (-0.77%) | | |
   | v12b W=4000 vs W=1000 | | | | 26 / 1 / 3 (-1.64%) | 8 / 1 / 1 (-1.93%) | 15 / 2 / 3 (-1.08%) | 23 / 3 / 4 (-1.37%) | 49 / 4 / 7 (-1.48%) | | |
   | v14b W=4000 vs W=1000 | | | | 19 / 2 / 9 (-0.67%) | 8 / 1 / 1 (-1.55%) | 16 / 2 / 2 (-1.43%) | 24 / 3 / 3 (-1.47%) | 43 / 5 / 12 (-1.13%) | | |
   Takeaway: the lifetime sets help at 10x10: v14b is 1.30% / 1.41% shorter than v12b at W=1000 / W=4000 (22 / 3 / 5 and 27 / 0 / 3 on 30
   boards), on both dev sets and at no extra search cost; at W=1000 it matches v12b at W=4000 (852.77 vs 852.23 moves) at about a third
   of the time. At 9x9 the gain shows only at W=1000 (-0.86%, 21 / 2 / 7) and is gone at W=4000 (+0.12%, 11 / 6 / 13). 8x8 is unchanged
   (-0.24%, 28 / 9 / 23); 6x6 (+0.44%, 2 / 17 / 11) and 7x7 (+0.36%, 12 / 2 / 16) are slightly longer, so v14b is better only at the large
   sizes. v14b's layer loss generalizes (held-out lifetime pairs close to training ones), unlike v11's and v13's, but held-out lifetime
   pairs do not track search: v12b scores as high or higher on them and searches worse. Not separated: the lifetime labels themselves vs
   the 9x9/10x10 positions they bring into training (v12b sees no 9x9 and little 10x10). The v12a + v12b teacher is worse at 10x10: v14a is
   +1.92% vs v12b (3 / 1 / 26) and +0.61% at 9x9 (9 / 2 / 19), though it copies that teacher almost exactly (grand_pairs 0.990); on dev_10x10
   it lands between its two teachers (v12a 1.3811, v14a 1.3674, v12b 1.3546). Its -0.68% at 7x7 and -0.29% at 8x8 are small. One seed each,
   with no seed spread known for v12b's recipe, so the gains of about 1% still need more seeds.
14. v15: lifetimes at 5x5-8x8; round-2 lifetimes at 9x9/10x10 (Dec 10-11 2026; one seed each; dev boards only; code at 272acd7
   (unchanged since item 13), no code changes; files `train/data/life_{boards_,}{5x5,6x6,7x7,8x8}*`, `life2_*`, `dev_5x5.txt`, `dev28_*`,
   `train/models/v15*`, `v12b_eval_v15*`, `v14b_eval_v15*`; runners `train/data/v15_all.sh`, `v15_life.sh`, `v15_train.sh`,
   `dev28_run.sh`, reports `v15_train_report.py`, `dev28_report.py`, `v15_replay.py`, local). All six test files passed first. Two
   arms, each v14b's recipe plus lifetime layer sets taken from v14b's own beam: v15a adds sets at 5x5, 6x6, 7x7 and 8x8; v15b adds
   a second round at 9x9 and 10x10.
   Boards (seeds): TRAINING `gen_data boards 5 1000 2705000000000` / `6 800 2706000000000` / `7 600 2707000000000` / `8 400
   2708000000000` -> `life_boards_NxN.txt`; `9 400 2809000000000` / `10 400 2810000000000` -> `life2_boards_NxN.txt`; new DEV set `boards
   5 30 3005000000000` -> `dev_5x5.txt`. All distinct, no repeats with any other board file in train/data, train/ext, data.
   Lifetime sets (item 13's flags, `--model v14b.pt`; every 8th depth, 128 positions per record, spread in units of 8 layers; all
   boards solved; 2 h 43 min in all):
   | Set | boards -> records | min | lifetimes >= 1 / 4 / 8 / 16 / 32 / 64 (%) | median | spread mean / median |
   |---|---|---|---|---|---|
   | life_5x5 | 1,000 -> 12,400 | 5.3 | 69.5 / 44.0 / 30.3 / 18.4 / 11.2 / 9.0 | 2 | 7.8 / 8.0 |
   | life_6x6 | 800 -> 17,563 | 9.6 | 70.2 / 43.7 / 28.9 / 16.1 / 8.1 / 5.1 | 2 | 7.8 / 8.0 |
   | life_7x7 | 600 -> 21,784 | 17.8 | 69.2 / 40.3 / 25.1 / 12.9 / 5.7 / 3.2 | 2 | 7.4 / 8.0 |
   | life_8x8 | 400 -> 21,533 | 20.6 | 71.8 / 43.9 / 28.0 / 14.5 / 6.0 / 2.6 | 3 | 7.6 / 8.0 |
   | life2_9x9 | 400 -> 30,836 | 42.7 | 72.9 / 44.4 / 28.0 / 14.2 / 5.7 / 2.3 | 3 | 7.6 / 8.0 |
   | life2_10x10 | 400 -> 43,103 | 66.7 | 72.3 / 43.0 / 26.5 / 13.0 / 5.0 / 1.8 | 2 | 7.5 / 8.0 |
   Training, 30k steps, seed 0: v14b's command with `life_5x5.npz@0.25 life_6x6.npz@0.25 life_7x7.npz@0.25 life_8x8.npz@0.25` (v15a) or
   `life2_9x9.npz@0.25 life2_10x10.npz@0.25` (v15b) appended to `--layers`; checkpoint args differ from v14b's only in that (and out).
   v15a 140.2 min, v15b 132.4 (v14b 109.0). First -> last window: teacher_loss v14b 0.399 -> 0.210, v15a 0.399 -> 0.206, v15b 0.409 ->
   0.214; layers_loss_*:
   | File | v14b | v15a | v15b |
   |---|---|---|---|
   | lay_8x8 | 0.304 -> 0.041 | 0.272 -> 0.036 | 0.312 -> 0.045 |
   | life_9x9 | 0.817 -> 0.311 | 0.741 -> 0.269 | 0.749 -> 0.316 |
   | life_10x10 | 0.815 -> 0.296 | 0.738 -> 0.264 | 0.746 -> 0.301 |
   | life_5x5 / life_6x6 | | 0.630 -> 0.249 / 0.661 -> 0.247 | |
   | life_7x7 / life_8x8 | | 0.645 -> 0.245 / 0.734 -> 0.274 | |
   | life2_9x9 / life2_10x10 | | | 0.781 -> 0.340 / 0.795 -> 0.345 |
   End of training, grand_pairs / child_pairs / child_top1 against each size's teacher (v12b and v14b = `--eval-only`; the same with
   either arm's arguments, and equal to their logged last evals):
   | File (teacher) | v12b | v14b | v15a | v15b |
   |---|---|---|---|---|
   | exact 4x4 | 0.922 / 0.935 / 0.894 | 0.918 / 0.935 / 0.915 | 0.923 / 0.942 / 0.904 | 0.916 / 0.930 / 0.913 |
   | dca_5x5 | 0.889 / 0.919 / 0.927 | 0.888 / 0.920 / 0.918 | 0.894 / 0.925 / 0.938 | 0.887 / 0.918 / 0.923 |
   | dca_6x6 | 0.925 / 0.935 / 0.916 | 0.915 / 0.932 / 0.910 | 0.921 / 0.933 / 0.918 | 0.918 / 0.935 / 0.916 |
   | dca_7x7 | 0.912 / 0.918 / 0.903 | 0.913 / 0.916 / 0.894 | 0.907 / 0.914 / 0.902 | 0.916 / 0.918 / 0.901 |
   | op2_6x6 | 0.912 / 0.928 / 0.912 | 0.907 / 0.922 / 0.904 | 0.910 / 0.923 / 0.918 | 0.906 / 0.922 / 0.912 |
   | op2_7x7 | 0.899 / 0.913 / 0.895 | 0.902 / 0.907 / 0.884 | 0.897 / 0.907 / 0.890 | 0.895 / 0.909 / 0.889 |
   | op3_6x6 | 0.918 / 0.933 / 0.912 | 0.917 / 0.928 / 0.910 | 0.919 / 0.934 / 0.923 | 0.914 / 0.928 / 0.910 |
   | op3_7x7 | 0.893 / 0.914 / 0.897 | 0.893 / 0.911 / 0.883 | 0.884 / 0.905 / 0.893 | 0.897 / 0.917 / 0.898 |
   | dca_8x8 (Daanbe) | 0.928 / 0.935 / 0.915 | 0.932 / 0.939 / 0.930 | 0.941 / 0.937 / 0.930 | 0.928 / 0.937 / 0.928 |
   | op_8x8 (Daanbe) | 0.928 / 0.911 / 0.855 | 0.925 / 0.904 / 0.838 | 0.932 / 0.909 / 0.854 | 0.929 / 0.900 / 0.846 |
   | op2_8x8 (Daanbe) | 0.925 / 0.922 / 0.913 | 0.922 / 0.921 / 0.909 | 0.927 / 0.922 / 0.920 | 0.915 / 0.920 / 0.916 |
   | 10x10 (v9/v3 6-net ensemble) | 0.857 / 0.857 / 0.712 | 0.833 / 0.831 / 0.685 | 0.841 / 0.830 / 0.694 | 0.820 / 0.816 / 0.680 |
   Layer files, layer_pairs held-out / on training records (layer_top held-out). A net's score on lifetimes from its own beam is
   flattered, because that score selected the positions: v12b on life_9x9 / life_10x10, v14b on all the new files. Blank = not evaluated.
   | File | v12b | v14b | v15a | v15b |
   |---|---|---|---|---|
   | lay_8x8 | 0.975 / 0.989 (0.638) | 0.973 / 0.983 (0.637) | 0.978 / 0.986 (0.650) | 0.974 / 0.981 (0.637) |
   | life_9x9 | 0.844 / 0.838 (0.577) | 0.817 / 0.865 (0.524) | 0.845 / 0.884 (0.547) | 0.830 / 0.860 (0.531) |
   | life_10x10 | 0.832 / 0.826 (0.556) | 0.832 / 0.870 (0.528) | 0.853 / 0.885 (0.546) | 0.841 / 0.866 (0.530) |
   | life_5x5 | 0.832 / 0.837 (0.587) | 0.835 / 0.839 (0.603) | 0.882 / 0.899 (0.643) | |
   | life_6x6 | 0.826 / 0.823 (0.559) | 0.843 / 0.840 (0.598) | 0.882 / 0.898 (0.615) | |
   | life_7x7 | 0.795 / 0.794 (0.502) | 0.839 / 0.842 (0.582) | 0.873 / 0.900 (0.584) | |
   | life_8x8 | 0.772 / 0.770 (0.490) | 0.844 / 0.845 (0.590) | 0.839 / 0.885 (0.554) | |
   | life2_9x9 | 0.738 / 0.739 (0.446) | 0.845 / 0.842 (0.585) | | 0.808 / 0.851 (0.520) |
   | life2_10x10 | 0.699 / 0.693 (0.408) | 0.839 / 0.841 (0.575) | | 0.808 / 0.847 (0.513) |
   Search, single nets, `--amp --blend 0`, default retry (existing runs reused: v12b = dev25 / dev26 / dev27, v14b = dev27, Daanbe =
   dev25; everything on dev_5x5 and v12b / v14b at W=4000 on 6x6-8x8, except v12b's 8x8, is new). All boards solved and 0 retried in
   every run; all solutions replayed (`dev28_report.py`, and the 840 new ones by separate code in `v15_replay.py`). moves/MD (s/board),
   number of boards in the header:
   | Run | dev_5x5 (30) | dev_6x6 (30) | dev_7x7 (30) | dev_8x8 (20) | dev2_8x8 (40) | 8x8 combined (60) | dev_9x9 (30) | dev_10x10 (10) | dev2_10x10 (20) | 10x10 combined (30) |
   |---|---|---|---|---|---|---|---|---|---|---|
   | v12b W=1000 | 1.3309 (0.62) | 1.3241 (1.04) | 1.3444 (2.14) | 1.3287 (4.08) | 1.3223 (3.36) | 1.3244 (3.60) | 1.3241 (6.95) | 1.3546 (12.75) | 1.3405 (11.69) | 1.3452 (12.04) |
   | v14b W=1000 | 1.3352 (0.63) | 1.3299 (1.03) | 1.3493 (2.14) | 1.3229 (4.03) | 1.3204 (3.36) | 1.3213 (3.58) | 1.3127 (7.35) | 1.3275 (12.43) | 1.3278 (11.80) | 1.3277 (12.01) |
   | v15a W=1000 | 1.3284 (0.62) | 1.3192 (1.02) | 1.3289 (2.10) | 1.3138 (4.01) | 1.3085 (3.32) | 1.3103 (3.55) | 1.3114 (7.38) | 1.3257 (12.43) | 1.3215 (11.68) | 1.3229 (11.93) |
   | v15b W=1000 | 1.3369 (0.63) | 1.3260 (1.03) | 1.3561 (2.13) | 1.3259 (4.02) | 1.3151 (3.34) | 1.3187 (3.57) | 1.3121 (7.42) | 1.3238 (12.59) | 1.3245 (11.76) | 1.3243 (12.04) |
   | v12b W=4000 |  | 1.3133 (3.06) | 1.3249 (7.24) | 1.3077 (12.46) | 1.3066 (12.13) | 1.3070 (12.24) | 1.3024 (25.63) | 1.3285 (39.98) | 1.3260 (38.31) | 1.3268 (38.87) |
   | v14b W=4000 |  | 1.3177 (3.06) | 1.3316 (7.31) | 1.3101 (12.53) | 1.3025 (12.07) | 1.3050 (12.22) | 1.3039 (25.95) | 1.3070 (39.38) | 1.3088 (38.79) | 1.3082 (38.99) |
   | v15a W=4000 |  | 1.3099 (3.05) | 1.3133 (7.35) | 1.3013 (12.45) | 1.2947 (12.12) | 1.2969 (12.23) |  |  |  |  |
   | v15b W=4000 |  |  |  |  |  |  | 1.2968 (25.89) | 1.3048 (39.38) | 1.3083 (38.82) | 1.3071 (39.01) |
   Shorter / equal / longer (change in summed moves):
   | Comparison | dev_5x5 | dev_6x6 | dev_7x7 | dev_8x8 | dev2_8x8 | 8x8 combined | dev_9x9 | dev_10x10 | dev2_10x10 | 10x10 combined | 9x9 + 10x10 (60) | 5x5-8x8 (150) |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | v15a vs v14b, W=1000 | 6 / 23 / 1 (-0.51%) | 14 / 15 / 1 (-0.81%) | 21 / 5 / 4 (-1.52%) | 12 / 1 / 7 (-0.69%) | 28 / 5 / 7 (-0.90%) | 40 / 6 / 14 (-0.83%) | 15 / 1 / 14 (-0.10%) | 5 / 1 / 4 (-0.14%) | 11 / 2 / 7 (-0.47%) | 16 / 3 / 11 (-0.36%) | 31 / 4 / 25 (-0.25%) | 81 / 49 / 20 (-0.94%) |
   | v15a vs v12b, W=1000 | 2 / 28 / 0 (-0.19%) | 11 / 13 / 6 (-0.37%) | 22 / 2 / 6 (-1.16%) | 14 / 2 / 4 (-1.12%) | 29 / 6 / 5 (-1.04%) | 43 / 8 / 9 (-1.06%) | 23 / 1 / 6 (-0.96%) | 9 / 0 / 1 (-2.14%) | 16 / 0 / 4 (-1.42%) | 25 / 0 / 5 (-1.66%) | 48 / 1 / 11 (-1.36%) | 78 / 51 / 21 (-0.93%) |
   | v15b vs v14b, W=1000 | 3 / 22 / 5 (+0.13%) | 8 / 18 / 4 (-0.29%) | 10 / 3 / 17 (+0.50%) | 8 / 3 / 9 (+0.23%) | 20 / 11 / 9 (-0.40%) | 28 / 14 / 18 (-0.19%) | 15 / 1 / 14 (-0.04%) | 5 / 0 / 5 (-0.28%) | 11 / 0 / 9 (-0.25%) | 16 / 0 / 14 (-0.26%) | 31 / 1 / 28 (-0.17%) | 49 / 57 / 44 (-0.04%) |
   | v15b vs v12b, W=1000 | 0 / 23 / 7 (+0.45%) | 7 / 13 / 10 (+0.15%) | 10 / 4 / 16 (+0.86%) | 10 / 0 / 10 (-0.21%) | 22 / 9 / 9 (-0.54%) | 32 / 9 / 19 (-0.43%) | 18 / 2 / 10 (-0.91%) | 9 / 0 / 1 (-2.28%) | 15 / 0 / 5 (-1.20%) | 24 / 0 / 6 (-1.56%) | 42 / 2 / 16 (-1.28%) | 49 / 49 / 52 (-0.03%) |
   | v15a vs v15b, W=1000 | 9 / 21 / 0 (-0.64%) | 9 / 19 / 2 (-0.52%) | 24 / 2 / 4 (-2.01%) | 14 / 3 / 3 (-0.92%) | 19 / 10 / 11 (-0.50%) | 33 / 13 / 14 (-0.64%) | 16 / 3 / 11 (-0.05%) | 4 / 0 / 6 (+0.14%) | 10 / 3 / 7 (-0.22%) | 14 / 3 / 13 (-0.10%) | 30 / 6 / 24 (-0.08%) | 75 / 55 / 20 (-0.90%) |
   | v14b vs v12b, W=1000 | 1 / 25 / 4 (+0.32%) | 2 / 17 / 11 (+0.44%) | 12 / 2 / 16 (+0.36%) | 9 / 4 / 7 (-0.43%) | 19 / 5 / 16 (-0.14%) | 28 / 9 / 23 (-0.24%) | 21 / 2 / 7 (-0.86%) | 9 / 0 / 1 (-2.00%) | 13 / 3 / 4 (-0.95%) | 22 / 3 / 5 (-1.30%) | 43 / 5 / 12 (-1.12%) | 43 / 53 / 54 (+0.01%) |
   | v15a vs v14b, W=4000 |  | 11 / 19 / 0 (-0.59%) | 22 / 3 / 5 (-1.38%) | 12 / 3 / 5 (-0.67%) | 21 / 8 / 11 (-0.60%) | 33 / 11 / 16 (-0.62%) |  |  |  |  |  |  |
   | v15a vs v12b, W=4000 |  | 9 / 19 / 2 (-0.26%) | 18 / 9 / 3 (-0.88%) | 10 / 6 / 4 (-0.49%) | 27 / 4 / 9 (-0.91%) | 37 / 10 / 13 (-0.77%) |  |  |  |  |  |  |
   | v15b vs v14b, W=4000 |  |  |  |  |  |  | 19 / 3 / 8 (-0.55%) | 5 / 0 / 5 (-0.17%) | 9 / 3 / 8 (-0.04%) | 14 / 3 / 13 (-0.08%) | 33 / 6 / 21 (-0.28%) |  |
   | v15b vs v12b, W=4000 |  |  |  |  |  |  | 18 / 4 / 8 (-0.43%) | 9 / 0 / 1 (-1.78%) | 17 / 1 / 2 (-1.34%) | 26 / 1 / 3 (-1.49%) | 44 / 5 / 11 (-1.04%) |  |
   | v14b vs v12b, W=4000 |  | 3 / 16 / 11 (+0.33%) | 10 / 3 / 17 (+0.51%) | 10 / 0 / 10 (+0.19%) | 17 / 8 / 15 (-0.31%) | 27 / 8 / 25 (-0.15%) | 11 / 6 / 13 (+0.12%) | 9 / 0 / 1 (-1.62%) | 18 / 0 / 2 (-1.30%) | 27 / 0 / 3 (-1.41%) | 38 / 6 / 16 (-0.77%) |  |
   | v14b W=4000 vs W=1000 |  | 17 / 12 / 1 (-0.92%) | 21 / 5 / 4 (-1.31%) | 14 / 1 / 5 (-0.96%) | 34 / 2 / 4 (-1.36%) | 48 / 3 / 9 (-1.23%) | 19 / 2 / 9 (-0.67%) | 8 / 1 / 1 (-1.55%) | 16 / 2 / 2 (-1.43%) | 24 / 3 / 3 (-1.47%) | 43 / 5 / 12 (-1.13%) |  |
   | v15a W=4000 vs W=1000 |  | 15 / 15 / 0 (-0.70%) | 21 / 6 / 3 (-1.17%) | 15 / 3 / 2 (-0.95%) | 29 / 7 / 4 (-1.06%) | 44 / 10 / 6 (-1.02%) |  |  |  |  |  |  |
   | v15b W=4000 vs W=1000 |  |  |  |  |  |  | 23 / 3 / 4 (-1.17%) | 9 / 0 / 1 (-1.43%) | 14 / 2 / 4 (-1.22%) | 23 / 2 / 5 (-1.29%) | 46 / 5 / 9 (-1.24%) |  |
   Against Daanbe's own net in our beam (dev25), moves/MD (s/board) and shorter / equal / longer:
   | Run | dev_8x8 | dev2_8x8 | 8x8 combined |
   |---|---|---|---|
   | Daanbe W=1000 | 1.3001 (14.73) | 1.2938 (12.88) | 1.2959 (13.50) |
   | Daanbe W=4000 | 1.2874 (49.96) | 1.2829 (48.94) | 1.2844 (49.28) |

   | Comparison | dev_8x8 | dev2_8x8 | 8x8 combined |
   |---|---|---|---|
   | v12b vs Daanbe, W=1000 | 0 / 3 / 17 (+2.20%) | 1 / 1 / 38 (+2.20%) | 1 / 4 / 55 (+2.20%) |
   | v14b vs Daanbe, W=1000 | 2 / 3 / 15 (+1.75%) | 3 / 1 / 36 (+2.06%) | 5 / 4 / 51 (+1.96%) |
   | v15a vs Daanbe, W=1000 | 3 / 2 / 15 (+1.05%) | 5 / 8 / 27 (+1.14%) | 8 / 10 / 42 (+1.11%) |
   | v15b vs Daanbe, W=1000 | 1 / 0 / 19 (+1.99%) | 5 / 4 / 31 (+1.65%) | 6 / 4 / 50 (+1.76%) |
   | v12b vs Daanbe, W=4000 | 1 / 3 / 16 (+1.58%) | 2 / 3 / 35 (+1.84%) | 3 / 6 / 51 (+1.75%) |
   | v14b vs Daanbe, W=4000 | 2 / 1 / 17 (+1.77%) | 2 / 4 / 34 (+1.52%) | 4 / 5 / 51 (+1.60%) |
   | v15a vs Daanbe, W=4000 | 1 / 2 / 17 (+1.09%) | 7 / 4 / 29 (+0.91%) | 8 / 6 / 46 (+0.97%) |
   | v12b W=4000 vs Daanbe W=1000 (about equal time) | 5 / 1 / 14 (+0.58%) | 7 / 6 / 27 (+0.99%) | 12 / 7 / 41 (+0.85%) |
   | v14b W=4000 vs Daanbe W=1000 (about equal time) | 4 / 0 / 16 (+0.77%) | 10 / 6 / 24 (+0.67%) | 14 / 6 / 40 (+0.70%) |
   | v15a W=4000 vs Daanbe W=1000 (about equal time) | 7 / 4 / 9 (+0.09%) | 14 / 9 / 17 (+0.07%) | 21 / 13 / 26 (+0.08%) |
   Run-to-run noise estimate: each arm vs v14b on the sizes whose data it did not change, W=1000.
   | Arm | unchanged sizes | change vs v14b |
   |---|---|---|
   | v15a | 9x9; 10x10; both (60 boards) | 15 / 1 / 14 (-0.10%); 16 / 3 / 11 (-0.36%); 31 / 4 / 25 (-0.25%) |
   | v15b | 5x5; 6x6; 7x7; 8x8; all (150 boards) | 3 / 22 / 5 (+0.13%); 8 / 18 / 4 (-0.29%); 10 / 3 / 17 (+0.50%); 28 / 14 / 18 (-0.19%); 49 / 57 / 44 (-0.04%) |
   So with no new data at a size, the result there moves by up to 0.5% either way, and by 0.0-0.3% pooled over several sizes. It is
   a rough estimate, two arms only, and not pure noise: both arms share v14b's seed but not its random stream (more layer files draw more
   random numbers), and the new data may transfer to the other sizes or take capacity from them.
   Takeaway: lifetimes at 5x5-8x8 help there. v15a is shorter than v14b at each of those sizes and at both widths (5x5: W=1000
   only), and at W=1000 by more than v15b's change there: -0.51% (5x5), -0.81% (6x6), -1.52% (7x7), -0.83% (8x8); at W=4000 -0.59% / -1.38% / -0.62% (6x6 / 7x7
   / 8x8); 81 / 49 / 20 over the 150 boards at W=1000. Part of that is v14b's small loss to v12b at 5x5-7x7 being won back: against v12b it
   is -0.19% (5x5, 2 / 28 / 0), -0.37% / -0.26% (6x6, W=1000 / 4000), -1.16% / -0.88% (7x7) and -1.06% / -0.77% (8x8), so the gain over v12b is
   clear at 7x7 and 8x8 and about the size of the noise at 5x5 / 6x6. At 9x9 and 10x10 v15a keeps v14b's gain (-0.10% / -0.36% vs
   v14b, inside the noise; -0.96% / -1.66% vs v12b), so at W=1000 it is shorter than both v12b and v14b on every dev set;
   its W=4000 at 9x9 / 10x10 was not run. At 8x8 it is 1.1% / 1.0% longer than Daanbe's net at equal W (v12b 2.2% / 1.75%), and
   at about equal time (W=4000 vs Daanbe's W=1000) level with it: +0.08%, 21 / 13 / 26. The second round of 9x9/10x10 lifetimes (v15b) adds
   nothing measurable: at W=1000 -0.04% (9x9) and -0.26% (10x10) vs v14b, at W=4000 -0.55% (9x9, 19 / 3 / 8) and -0.08% (10x10), all about the size
   of the noise; whether more boards or labels from a stronger beam make no difference is not separated. As in item 13, not separated: the
   lifetime labels vs the extra positions they bring. One seed each; v15a was picked on these same dev boards.
15. Report-only evaluation of v15a (Dec 11-12 2026; no training, selection or code changes; code at 510892d; files
   `train/data/final15_*`; runner `train/data/final15_run.sh`, report `final15_report.py` (item 7's `final_report.py` with the new
   comparisons), local). Same held-out sets as item 7: ALL boards of the DeepCubeA test splits (5x5-8x8) and
   `report_10x10.txt`. These boards are used once; nothing is tuned or selected on them afterwards. Runs, one at a time, all
   `--blend 0`, default retry: v15a.pt `--amp --W 4000` on the 5x5-8x8 test splits and report_10x10; v15a `--amp --W 16000`
   on the 8x8 test split; Daanbe's 8x8 net in our beam (`--model dca:DAANBE`, fp32 as in item 11) `--W 1000` and `--W 4000` on
   the 8x8 test split (about equal time to v15a W=4000 / W=16000). Rule set before the runs: if the first batch of each run
   projected the whole job past 10 h, drop Daanbe W=4000; the projection before that run was 9.1 h, so nothing was dropped (total
   wall 32,692 s). Every board solved and 0 retried in every run. Every solution, ours, Daanbe's net's, item 7's and DeepCubeA's
   published ones, replayed (`final15_report.py`, via `compare.py`'s replay; checked against `compare.py` on v15a W=16000 vs
   DeepCubeA at 8x8). Item 7's v10 / DCA-net / baseline runs are reused, not rerun (code at fbc4f0a). Means and moves/MD are over
   boards both sides solved; s/board = beam_gpu wall per board (batched).
   | Size | boards | DeepCubeA published: mean, moves/MD | v15a W=4000: solved, mean, moves/MD, s/board | v10 W=4000 (item 7) | DeepCubeA's net in our beam W=4000 (item 7; 8x8: Daanbe's net, W=1000 / W=4000) | baseline W=10000 (item 7) |
   |---|---|---|---|---|---|---|
   | 5x5 | 250 | 101.83, 1.3430 | 250/250, 102.40, 1.3506, 1.16 | 102.72, 1.3548, 1.15 | 101.86, 1.3434, 1.80 | |
   | 6x6 | 262 | 176.60, 1.2982 | 262/262, 178.53, 1.3124, 2.71 | 180.02, 1.3233, 2.72 | 177.26, 1.3030, 4.02 | |
   | 7x7 | 270 | 283.56, 1.3076 | 270/270, 284.66, 1.3127, 6.78 | 290.00, 1.3373, 6.79 | 286.60, 1.3216, 8.26 | |
   | 8x8 | 232 | 425.74, 1.2904 | 232/232, 426.57, 1.2929, 11.91 | 446.81, 1.3542, 12.07 | 232/232, 425.88, 1.2908, 12.60 / 232/232, 421.79, 1.2784, 48.97 | |
   | 10x10 report | 50 | (none) | 50/50, 848.58, 1.3091, 38.59 | 897.94, 1.3852, 39.12 | (no model) | 49/50, 1025.35, 1.5834, 2.58 |
   v15a W=16000, 8x8: 232/232, 423.03, 1.2822, 46.93 s/board. (10x10: v15a on the baseline's 49 solved boards 847.35, 1.3085.)
   Shorter / equal / longer (change in summed moves):
   | Comparison | 5x5 | 6x6 | 7x7 | 8x8 | 10x10 |
   |---|---|---|---|---|---|
   | v15a W=4000 vs DeepCubeA | 0 / 182 / 68 (+0.57%) | 11 / 71 / 180 (+1.09%) | 75 / 45 / 150 (+0.39%) | 77 / 39 / 116 (+0.20%) | |
   | v15a W=4000 vs v10 W=4000 | 41 / 205 / 4 (-0.31%) | 152 / 96 / 14 (-0.83%) | 217 / 35 / 18 (-1.84%) | 229 / 1 / 2 (-4.53%) | 50 / 0 / 0 (-5.50%) |
   | v15a W=4000 vs DeepCubeA's net in our beam W=4000 | 0 / 186 / 64 (+0.53%) | 19 / 109 / 134 (+0.72%) | 154 / 46 / 70 (-0.68%) | | |
   | v15a W=4000 vs baseline W=10000 | | | | | 49 / 0 / 0 (-17.36%, 49 boards) |
   | v15a W=16000 vs DeepCubeA | | | | 146 / 34 / 52 (-0.64%) | |
   | v15a W=16000 vs v15a W=4000 | | | | 164 / 49 / 19 (-0.83%) | |
   | Daanbe's net in our beam W=1000 vs DeepCubeA | | | | 16 / 191 / 25 (+0.03%) | |
   | Daanbe's net in our beam W=4000 vs DeepCubeA | | | | 170 / 42 / 20 (-0.93%) | |
   | v15a W=4000 vs Daanbe W=1000 (about equal time, 11.9 / 12.6 s) | | | | 81 / 34 / 117 (+0.16%) | |
   | v15a W=16000 vs Daanbe W=4000 (about equal time, 46.9 / 49.0 s) | | | | 65 / 46 / 121 (+0.29%) | |
   | v15a W=4000 vs Daanbe W=4000 (equal width) | | | | 22 / 26 / 184 (+1.13%) | |
   | v15a W=16000 vs Daanbe W=1000 | | | | 149 / 34 / 49 (-0.67%) | |
   Summary: on the full DeepCubeA test splits, v15a at W=4000 solves every board and is +0.57% / +1.09% / +0.39% / +0.20% longer
   than DeepCubeA's published solutions (5x5-8x8; v10: +0.88% / +1.94% / +2.27% / +4.95%), at the same time per board as v10
   (1.2-12 s). It is shorter than v10 at every size, most at 8x8 (-4.53%, shorter on 229 of 232) and 10x10 (-5.50%, all 50), and
   at 7x7 shorter than DeepCubeA's own net in our beam (-0.68%; still behind it at 5x5 / 6x6, +0.53% / +0.72%). At 8x8, W=16000
   (47 s/board) is 0.64% shorter than the published solutions (shorter on 146 of 232). Daanbe's net in our beam matches the
   published solutions at W=1000 (+0.03%, equal on 191) and is 0.93% shorter at W=4000, as on the 40 train-split boards of items
   9-10 (+0.04% / -1.03%). At about equal time v15a is slightly behind it: +0.16% (W=4000 vs W=1000; dev boards, item 14: +0.08%)
   and +0.29% (W=16000 vs W=4000), longer on 117 / 121 of 232 boards and shorter on 81 / 65; at equal width +1.13%. On the
   10x10 report set v15a is 17.4% shorter than the classical baseline on every board both solved (moves/MD 1.309 vs 1.583) and
   solves the one board the baseline does not. One seed; v15a was selected on dev boards only (item 14).

16. Browser solver speed (Dec 12 2026; `web/` (5d81672 "web: browser solver (beta)" plus this item's changes); net v12b
   exported by `web/export_onnx.py`; no training or selection). Problem: on this PC the page (WebGPU) took 352 s for
   `train/data/scramble_9x9.txt` at W=100 (510 moves, ~0.7 s per `session.run` of 300-512 positions); Node +
   onnxruntime-node on a 2-core CPU took 43 s. Goal: W=1000 on that board in about 30 s. Tools: headed Chrome 159 (and Edge
   159) driven by Playwright (scratchpad script, not in the repo), page served by `python -m http.server`; new
   `web/bench.html` times `session.run` per option set and batch on random positions (features as in the solver;
   2 warm-up calls per shape, then 10 timed calls or 30 s budget, median). onnxruntime-web 1.31.1 from jsDelivr; that is the
   newest release (npm `latest`); also tried 1.33.0-dev.20261112-74f861c52.
   - Cause: the browser's WebGPU runs on the integrated GPU. The monitor is connected to the motherboard (iGPU of the Ryzen 7
     7800X3D, "AMD Radeon(TM) Graphics", rdna-2); chrome://gpu shows it as GPU0 *ACTIVE* and Dawn's first adapter. Every
     `requestAdapter()` power preference returns rdna-2 (Chrome: "powerPreference option is currently ignored ... on
     Windows", crbug.com/369219127); Edge the same; `--force_high_performance_gpu` changed nothing;
     `--use-webgpu-power-preference=force-high-performance` left no adapter at all; a Windows per-app "High performance"
     preference (HKCU UserGpuPreferences, set for a separate Playwright Chromium build only, then removed) still gave rdna-2.
     `--use-adapter-luid=0,90035` (the RX 9070 XT's LUID from chrome://gpu, decimal) gives rdna-4. All numbers below with
     "dGPU" use that switch; for normal visitors the fix is the monitor cable (or the switch).
   - 9x9, ms per call (median) / positions per second. iGPU, ORT 1.31.1, variant a: 256 277 / 925; 512 521 / 983; 1024 1167
     / 878; 4096 5086 / 805; variants b-d within 10% of a (about 1,000 positions/s, compute-bound). dGPU, ORT 1.31.1:
     | variant | 256 | 512 | 1024 | 4096 | 16384 |
     |---|---|---|---|---|---|
     | a webgpu default | 19.6 / 13k | 24.8 / 21k | 30.2 / 34k | 153 / 27k | 589 / 28k |
     | b webgpu `preferredLayout: "NHWC"` | 16.8 / 15k | 22.9 / 22k | 27.7 / 37k | 154 / 27k | 586 / 28k |
     | c b + `graphOptimizationLevel: "all"` | 18.9 / 14k | 21.0 / 24k | 28.4 / 36k | 154 / 27k | 589 / 28k |
     | d webgpu, GPU input buffer + `preferredOutputLocation: "gpu-buffer"` + `getData()` | 19.5 / 13k | 28.0 / 18k | 27.3 / 38k | 156 / 26k | 587 / 28k |
     | e wasm, 1 thread (fewer runs at 1024+) | 866 / 296 | 1751 / 292 | 3500 / 293 | 13951 / 294 | 59017 / 278 |
     Also: NHWC + all + IO binding, and default layout + all + IO binding: same as d; explicit `preferredLayout: "NCHW"` + all:
     30% slower (512: 30.6 ms; 16384: 807 ms), so the default already runs NHWC. ORT 1.33.0-dev: a / c / d within 2 ms of
     1.31.1 at every batch. Two sessions run concurrently (`Promise.all`): rejected, "Session already started" (ORT Web runs one
     call at a time across sessions). Run-to-run noise at 512 is a few ms (min 18-20 ms, medians 21-28 ms).
   - The step that matters is the batch size, not the options: per-call time jumps ~2.5x once a call holds more than 2^17
     cells (one 64-channel fp32 activation tensor over 32 MiB). 9x9: 1536 positions 33-34 ms (45k/s), 1664 84 ms (20k/s),
     2048 87 ms; 6x6: 3584 47.5 ms (75k/s), 3840 91.7 ms; 10x10: 1280 38.4 ms, 1408 85.4 ms. The old worker padded every call to a
     power of two (a 3000-position layer -> one call of 4096, 153 ms).
   - Stop rule check (step 3): at 512 positions the best median is 21.0 ms (c; b 22.9, a 24.8), on the ~20 ms line, not
     clearly above it, and calls of up to 1536 cost only 34 ms, so ONNX Runtime was kept.
   - Applied to `worker.js`: option set c (b and c tie with a within noise; NHWC + "all" is never slower); calls of at most
     floor(2^17 / n^2 / 128) * 128 positions (1536 at 9x9, 3584 at 6x6), each layer split evenly between calls (`solver.mjs`),
     GPU calls padded to a multiple of 128 instead of a power of two; worker messages handled one at a time (a bench must not
     call the net during a solve). IO binding not used (no gain).
   - Time estimate (step 4): per board size, the worker times network calls at the padded size a layer of each preset width
     actually uses (call time is far from linear in the batch: 9x9 dGPU 384 -> 21 ms, 896 -> 27 ms, 1408 -> 37 ms), takes
     positions per layer (2.70 x W at 9x9, 2.49 x W at 6x6) and the JavaScript cost per position (~3-4 us) from 40 layers of a
     width-1000 search with random network outputs, and multiplies by 1.35 x MD layers. The old estimate (bench at 2048
     positions, 3 positions x W) gave 5.8 s / 33.5 s for the runs that took 11 s / 44 s.
   - Page runs (step 5), dGPU unless noted; estimate = what the page showed before solving; every solution replayed in the
     page and again outside it. MD 366 (9x9), 150 (6x6).
     | board | W | moves | moves/MD | time | estimate | net time | layers | calls |
     |---|---|---|---|---|---|---|---|---|
     | 9x9 | 100 | 510 | 1.393 | 11.2 s | 11.0 s | 10.8 s | 509 | 479 x 384 (21.2 ms) |
     | 9x9 | 1000 | 496 | 1.355 | 43.7 s | 41.8 s | 40.2 s | 495 | 910 x 1408 (40.4 ms), 60 x 1536 |
     | 9x9 | 4000 | 492 | 1.344 | 165.9 s | 167.3 s | 150.6 s | 491 | |
     | 6x6 | 1000 | 204 | 1.360 | 10.1 s | 8.6 s | 9.1 s | 203 | 196 x 2432-2688 (43-47 ms) |
     | 9x9, iGPU (no switch) | 100 | 510 | 1.393 | 181.5 s | 180.9 s | 181.0 s | 509 | 479 x 384 (363 ms) |
     The same 9x9 board: 352 s -> 11 s at W=100 (dGPU), 181 s on the iGPU (padding 384 instead of 512). W=1000: 44 s, not the
     30 s goal; the network is 92% of it (983 calls, 970 of them 1408-1536 positions at ~40 ms: about 3.4 TFLOP/s at ~97 MFLOP per 9x9 position). In-solve
     calls run ~10-25% slower than the same shapes in the bench (9x9 1408: 40.4 vs 37 ms; 6x6 2560: 45 vs 36 ms), hence the
     6x6 estimate 15% low.
   - Next, if 30 s at W=1000 is still wanted: an fp16 export (shader-f16 halves activation memory, so the 32 MiB cliff moves
     to 2^18 cells, and halves bandwidth), or a hand-written WGSL conv net for this one architecture (TF.js WebGPU as the
     cheaper try). Lengths are not comparable to `beam_gpu.py` runs: the browser beam has no symmetry views/ensembles and
     its batch shapes differ, so ties can break differently.
17. v16: Daanbe layer sets with coarse pairs; 32-channel student; prefilter and cascade (Dec 12 2026; one seed each; dev boards
   only: the DCA test split, Korf-50 and report_10x10 stay untouched; code at 3004cf8 "beam prefilter and cascade; per-file layer gap";
   files `train/data/lay3_*`, `dev29_*`, `train/models/v16*`, `v15a_eval_v16a.log`; runners `train/data/v16_all.sh`, `v16_lay3.sh`,
   `v16_train.sh`, `dev29_run.sh`, `dev29_eq_after.sh`, reports `v16_boards_check.py`, `v16_train_report.py`, `dev29_report.py`,
   `v16_replay.py`, local).
   Move head pilot (Claude's sandbox pilot, CPU, v12b, not a GPU result): 1,959 records x 64 positions from v12b's own W=100 beam on
   44 fresh 6x6 boards (5 held out). A head on v12b's trunk predicting v12b's own value of each child (trunk frozen with 1 or 3 residual
   blocks; trunk tuned at lr 1e-3 or 1e-4 with a value-keeping loss; 1,500-2,500 steps x 128): held-out mean error 1.60 (untrained =
   parent value + dMD) -> 1.39-1.44, against a spread of 2.96 among a layer's children; share of the best M children that are in the
   head's best 1.25 M: 0.74 -> 0.75-0.78 (tuned at lr 1e-3: 0.80, with the value itself drifting by 0.8-6). Training loss about equal
   to held-out error: under-fit, not short of data. Dropped; code not committed. Parent proxy in the real beam (8 fresh 6x6 boards,
   W=100): 70.7 / 80.2 / 87.1 / 95.7% of kept positions within a = 1 / 1.25 / 1.5 / 2; total moves 1517 plain, 1547 (a=1.25), 1551
   (a=1.5), 1517 (a=2, 0.79x the network positions).
   Code (3004cf8; all seven test files passed first, "all passed" each): `beam_gpu.py --prefilter A` scores only each board's best
   ceil(A x W) children by a proxy: the parent's score + c x the move's change in MD (c fitted per board from the children scored so far;
   a state reached from several parents takes the lowest proxy), or with `--proxy-model NET` that net's score of every child (a
   cascade); `--prefilter-check` scores every child as usual and reports the share of each layer's kept positions the proxy ranks within
   a x W (a = 1, 1.25, 1.5, 2); every run prints network positions per board. `train.py --layers FILE.npz@weight@gap` gives a file its
   own gap. Off by default; with them off the search is unchanged (checked below: identical solution strings). No code bug found during
   the runs. One runner bug, mine (not repo code): `gen_data boards` writes to a file argument, not stdout; fixed before any data was
   made. The layer build was killed once at board 100 (editor closed) and rerun from the start with the same command.
   Boards: TRAINING `gen_data boards 8 500 3208000000000` -> `lay3_boards_8x8.txt` (seed prefix 32 never used before; the binary
   reproduces item 12's `boards 8 500 2608000000000` byte for byte). 500 distinct, no repeats with the 17,534 boards of every other
   board file in train/data, train/ext, data.
   Layer set: `layers.py build lay3_boards_8x8.txt lay3_8x8.npz --model v15a.pt --amp --blend 0 --W 1000 --model2 dca:DAANBE --W2 250
   --teacher dca:DAANBE --every 8 --m 128`: 500 boards (500 solved, 500 by the second beam) -> 26,809 records x 128; teacher spread within
   a record mean 9.3, median 8.0 moves; wall 3435 s (6.8 s/board). Mixed records 26,495; Daanbe's value of v15a's beam positions minus
   its own beam's, same board and depth: mean +1.98 moves (v15a's worse on 77% of records).
   Training, 30k steps, seed 0, the exact v15a command (`v15_train.sh v15a`) with one change each; checkpoint args differ from v15a's
   only in that (and out): v16a appends `lay3_8x8.npz@0.25@4` to `--layers` (logged "weight 0.25, gap 4"; 24,136 training records, 2,000
   held out); v16s `--ch 32` (151,489 parameters vs 597,889). v16a 132.9 min, v16s 119.9 (v15a 140.2; the teachers dominate a step, so the
   small net trains barely faster). teacher_loss first -> last window: v15a 0.399 -> 0.206, v16a 0.426 -> 0.211, v16s 0.416 -> 0.229.
   layers_loss_*:
   | File | v15a | v16a | v16s |
   |---|---|---|---|
   | lay_8x8 | 0.272 -> 0.036 | 0.280 -> 0.037 | 0.321 -> 0.053 |
   | life_5x5 / life_6x6 | 0.630 -> 0.249 / 0.661 -> 0.247 | 0.641 -> 0.265 / 0.667 -> 0.267 | 0.662 -> 0.300 / 0.691 -> 0.304 |
   | life_7x7 / life_8x8 | 0.645 -> 0.245 / 0.734 -> 0.274 | 0.656 -> 0.265 / 0.742 -> 0.304 | 0.673 -> 0.306 / 0.761 -> 0.348 |
   | life_9x9 / life_10x10 | 0.741 -> 0.269 / 0.738 -> 0.264 | 0.747 -> 0.294 / 0.750 -> 0.291 | 0.774 -> 0.340 / 0.772 -> 0.330 |
   | lay3_8x8 (gap 4) | | 0.689 -> 0.075 | |
   End of training, grand_pairs / child_pairs / child_top1 against each size's teacher (logged last evals; v15a's `--eval-only` with
   v16a's arguments reproduces its logged eval exactly on every shared metric):
   | File (teacher) | v15a | v16a | v16s |
   |---|---|---|---|
   | exact 4x4 | 0.923 / 0.942 / 0.904 | 0.919 / 0.939 / 0.897 | 0.918 / 0.936 / 0.896 |
   | dca_5x5 | 0.894 / 0.925 / 0.938 | 0.889 / 0.918 / 0.920 | 0.885 / 0.919 / 0.926 |
   | dca_6x6 | 0.921 / 0.933 / 0.918 | 0.920 / 0.929 / 0.924 | 0.915 / 0.930 / 0.918 |
   | dca_7x7 | 0.907 / 0.914 / 0.902 | 0.909 / 0.910 / 0.893 | 0.898 / 0.896 / 0.883 |
   | op2_6x6 | 0.910 / 0.923 / 0.918 | 0.910 / 0.922 / 0.912 | 0.907 / 0.921 / 0.917 |
   | op2_7x7 | 0.897 / 0.907 / 0.890 | 0.894 / 0.905 / 0.883 | 0.876 / 0.896 / 0.870 |
   | op3_6x6 | 0.919 / 0.934 / 0.923 | 0.918 / 0.930 / 0.907 | 0.910 / 0.924 / 0.912 |
   | op3_7x7 | 0.884 / 0.905 / 0.893 | 0.890 / 0.907 / 0.895 | 0.874 / 0.892 / 0.880 |
   | dca_8x8 (Daanbe) | 0.941 / 0.937 / 0.930 | 0.934 / 0.936 / 0.923 | 0.927 / 0.935 / 0.923 |
   | op_8x8 (Daanbe) | 0.932 / 0.909 / 0.854 | 0.925 / 0.903 / 0.854 | 0.928 / 0.892 / 0.839 |
   | op2_8x8 (Daanbe) | 0.927 / 0.922 / 0.920 | 0.927 / 0.924 / 0.917 | 0.913 / 0.919 / 0.913 |
   | 10x10 (v9/v3 6-net ensemble) | 0.841 / 0.830 / 0.694 | 0.839 / 0.834 / 0.693 | 0.825 / 0.825 / 0.684 |
   Layer files, layer_pairs held-out / on training records (layer_top held-out); v15a = `--eval-only` with v16a's arguments; lay3 at its
   own gap 4, the others at 2. v15a's scores on life_5x5-8x8 and v16a's on lay3 are flattered (that net's own beam chose the positions).
   | File | v15a | v16a | v16s |
   |---|---|---|---|
   | lay_8x8 | 0.978 / 0.986 (0.650) | 0.978 / 0.985 (0.647) | 0.974 / 0.977 (0.641) |
   | life_5x5 | 0.882 / 0.899 (0.643) | 0.876 / 0.891 (0.635) | 0.864 / 0.877 (0.620) |
   | life_6x6 | 0.882 / 0.898 (0.615) | 0.872 / 0.887 (0.601) | 0.863 / 0.871 (0.595) |
   | life_7x7 | 0.873 / 0.900 (0.584) | 0.863 / 0.891 (0.569) | 0.855 / 0.873 (0.556) |
   | life_8x8 | 0.839 / 0.885 (0.554) | 0.826 / 0.868 (0.538) | 0.812 / 0.847 (0.528) |
   | life_9x9 | 0.845 / 0.884 (0.547) | 0.830 / 0.873 (0.531) | 0.820 / 0.849 (0.521) |
   | life_10x10 | 0.853 / 0.885 (0.546) | 0.840 / 0.877 (0.530) | 0.831 / 0.855 (0.519) |
   | lay3_8x8 | 0.737 / 0.749 (0.447) | 0.849 / 0.972 (0.496) | |
   v16a on lay3 over training (held-out / train): 0.709 / 0.794 at 2k steps, 0.824 / 0.951 at 12k, 0.851 / 0.970 at 24k, 0.849 / 0.972 at
   30k: held-out flat from about 16k while the training records keep climbing, a 0.12 gap (lay_8x8: 0.007; life files 0.015-0.043).
   Search, `--amp --blend 0`, default retry; v15a = dev28 (its 8x8 W=4000 rerun here gives identical solution strings, 12.19 vs 12.23
   s/board), Daanbe = dev25. All boards solved and 0 retried in every run; all solutions replayed (`dev29_report.py` via compare.py, 50
   files; the 910 solutions of the 34 new files again by separate code in `v16_replay.py`, 0 bad). moves/MD (s/board):
   | Run | dev_5x5 (30) | dev_6x6 (30) | dev_7x7 (30) | dev_8x8 (20) | dev2_8x8 (40) | 8x8 combined (60) | dev_9x9 (30) | dev_10x10 (10) | dev2_10x10 (20) | 10x10 combined (30) |
   |---|---|---|---|---|---|---|---|---|---|---|
   | v15a W=1000 | 1.3284 (0.62) | 1.3192 (1.02) | 1.3289 (2.10) | 1.3138 (4.01) | 1.3085 (3.32) | 1.3103 (3.55) | 1.3114 (7.38) | 1.3257 (12.43) | 1.3215 (11.68) | 1.3229 (11.93) |
   | v16a W=1000 | 1.3309 (0.63) | 1.3216 (1.00) | 1.3304 (2.08) | 1.3095 (3.96) | 1.3104 (3.31) | 1.3101 (3.53) | 1.3100 (7.47) | 1.3306 (12.47) | 1.3313 (11.73) | 1.3311 (11.98) |
   | v16s W=1000 | 1.3301 (0.41) | 1.3216 (0.57) | 1.3178 (0.99) | 1.3272 (1.97) | 1.3171 (1.54) | 1.3204 (1.68) | 1.3169 (3.16) | 1.3244 (5.81) | 1.3223 (5.22) | 1.3230 (5.42) |
   | v15a W=4000 |  | 1.3099 (3.05) | 1.3133 (7.35) | 1.3013 (12.45) | 1.2947 (12.12) | 1.2969 (12.23) |  |  |  |  |
   | v16a W=4000 |  |  |  | 1.2986 (12.55) | 1.2959 (12.09) | 1.2968 (12.24) |  |  |  |  |
   | v16s W=2500 |  |  |  | 1.3089 (3.77) | 1.3038 (3.34) | 1.3055 (3.48) |  | 1.3148 (12.58) | 1.3130 (10.87) | 1.3136 (11.44) |
   | v16s W=9000 |  |  |  | 1.2983 (11.75) | 1.2922 (11.47) | 1.2943 (11.56) |  |  |  |  |
   v16s's time at W=1000 as a share of v15a's: 0.66 (5x5), 0.56, 0.47, 0.47 (8x8), 0.43 (9x9), 0.45 (10x10). Network positions per board at
   W=1000 are the same for all three nets (v16a: 227k / 438k / 736k / 1.15M / 1.69M / 2.35M at 5x5 / 6x6 / 7x7 / 8x8 / 9x9 / 10x10).
   Equal-time widths, picked from the W=1000 s/board alone (v16s 1.69 s at 8x8, 5.42 at 10x10) assuming time ~ W^0.89 as v15a's 8x8 W=1000
   -> 4000 (3.55 -> 12.23 s), rounded to 500: 2500 (8x8, vs v15a W=1000; exact 2300), 9000 (8x8, vs v15a W=4000; 9200), 2500 (10x10, vs
   v15a W=1000; 2400). Measured: 3.48 vs 3.55, 11.56 vs 12.23, 11.44 vs 11.93 s/board, so v16s is at or slightly under v15a's time in each.
   Shorter / equal / longer (change in summed moves):
   | Comparison | dev_5x5 | dev_6x6 | dev_7x7 | dev_8x8 | dev2_8x8 | 8x8 combined | dev_9x9 | dev_10x10 | dev2_10x10 | 10x10 combined | 9x9 + 10x10 (60) | 5x5-8x8 (150) |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | v16a vs v15a, W=1000 | 1 / 25 / 4 (+0.19%) | 4 / 19 / 7 (+0.18%) | 9 / 9 / 12 (+0.11%) | 12 / 1 / 7 (-0.32%) | 17 / 6 / 17 (+0.14%) | 29 / 7 / 24 (-0.02%) | 17 / 1 / 12 (-0.11%) | 5 / 1 / 4 (+0.38%) | 5 / 2 / 13 (+0.74%) | 10 / 3 / 17 (+0.62%) | 27 / 4 / 29 (+0.31%) | 43 / 60 / 47 (+0.05%) |
   | v16s vs v15a, W=1000 | 0 / 28 / 2 (+0.13%) | 3 / 21 / 6 (+0.18%) | 17 / 4 / 9 (-0.83%) | 4 / 2 / 14 (+1.02%) | 11 / 6 / 23 (+0.65%) | 15 / 8 / 37 (+0.77%) | 11 / 1 / 18 (+0.42%) | 5 / 1 / 4 (-0.09%) | 9 / 1 / 10 (+0.06%) | 14 / 2 / 14 (+0.01%) | 25 / 3 / 32 (+0.18%) | 35 / 61 / 54 (+0.33%) |
   | v16a vs v16s, W=1000 | 1 / 27 / 2 (+0.06%) | 6 / 18 / 6 (+0.00%) | 7 / 6 / 17 (+0.95%) | 14 / 2 / 4 (-1.33%) | 22 / 6 / 12 (-0.51%) | 36 / 8 / 16 (-0.78%) | 18 / 2 / 10 (-0.52%) | 3 / 0 / 7 (+0.47%) | 8 / 1 / 11 (+0.68%) | 11 / 1 / 18 (+0.61%) | 29 / 3 / 28 (+0.13%) | 50 / 59 / 41 (-0.28%) |
   | v16a vs v15a, W=4000 |  |  |  | 11 / 2 / 7 (-0.21%) | 17 / 7 / 16 (+0.09%) | 28 / 9 / 23 (-0.01%) |  |  |  |  |  |  |
   | v16a W=4000 vs W=1000 |  |  |  | 14 / 4 / 2 (-0.84%) | 33 / 3 / 4 (-1.10%) | 47 / 7 / 6 (-1.01%) |  |  |  |  |  |  |
   | v16s W=2500 vs v15a W=1000 (equal time) |  |  |  | 10 / 1 / 9 (-0.37%) | 24 / 4 / 12 (-0.36%) | 34 / 5 / 21 (-0.36%) |  | 7 / 1 / 2 (-0.82%) | 12 / 1 / 7 (-0.65%) | 19 / 2 / 9 (-0.71%) |  |  |
   | v16s W=9000 vs v15a W=4000 (equal time) |  |  |  | 10 / 3 / 7 (-0.23%) | 21 / 7 / 12 (-0.19%) | 31 / 10 / 19 (-0.20%) |  |  |  |  |  |  |
   | v16s W=2500 vs v15a W=4000 |  |  |  | 4 / 3 / 13 (+0.58%) | 8 / 10 / 22 (+0.71%) | 12 / 13 / 35 (+0.67%) |  |  |  |  |  |  |
   Over all 210 boards at W=1000: v16a vs v15a 70 / 64 / 76 (+0.18%), v16s vs v15a 60 / 64 / 86 (+0.25%).
   Against Daanbe's own net in our beam (dev25), moves/MD (s/board) and shorter / equal / longer:
   | Run | dev_8x8 | dev2_8x8 | 8x8 combined |
   |---|---|---|---|
   | Daanbe W=1000 | 1.3001 (14.73) | 1.2938 (12.88) | 1.2959 (13.50) |
   | Daanbe W=4000 | 1.2874 (49.96) | 1.2829 (48.94) | 1.2844 (49.28) |

   | Comparison | dev_8x8 | dev2_8x8 | 8x8 combined |
   |---|---|---|---|
   | v15a vs Daanbe, W=1000 | 3 / 2 / 15 (+1.05%) | 5 / 8 / 27 (+1.14%) | 8 / 10 / 42 (+1.11%) |
   | v16a vs Daanbe, W=1000 | 5 / 2 / 13 (+0.72%) | 6 / 5 / 29 (+1.28%) | 11 / 7 / 42 (+1.10%) |
   | v16s vs Daanbe, W=1000 | 1 / 1 / 18 (+2.08%) | 4 / 5 / 31 (+1.80%) | 5 / 6 / 49 (+1.89%) |
   | v15a vs Daanbe, W=4000 | 1 / 2 / 17 (+1.09%) | 7 / 4 / 29 (+0.91%) | 8 / 6 / 46 (+0.97%) |
   | v16a vs Daanbe, W=4000 | 3 / 2 / 15 (+0.87%) | 5 / 7 / 28 (+1.01%) | 8 / 9 / 43 (+0.96%) |
   | v15a W=4000 vs Daanbe W=1000 (about equal time) | 7 / 4 / 9 (+0.09%) | 14 / 9 / 17 (+0.07%) | 21 / 13 / 26 (+0.08%) |
   | v16a W=4000 vs Daanbe W=1000 (about equal time) | 10 / 2 / 8 (-0.12%) | 15 / 7 / 18 (+0.16%) | 25 / 9 / 26 (+0.07%) |
   | v16s W=2500 vs Daanbe W=1000 | 5 / 2 / 13 (+0.68%) | 11 / 4 / 25 (+0.78%) | 16 / 6 / 38 (+0.74%) |
   | v16s W=9000 vs Daanbe W=1000 (11.56 vs 13.50 s) | 9 / 2 / 9 (-0.14%) | 19 / 6 / 15 (-0.12%) | 28 / 8 / 24 (-0.13%) |
   Prefilter, v15a as the main network, 8x8. (a) `--prefilter-check`, W=1000, dev_8x8: share of each layer's kept positions that the
   proxy ranks within a x W, a = 1 / 1.25 / 1.5 / 2: parent proxy 67.90 / 77.84 / 85.41 / 94.84%; v16s as proxy 76.81 / 86.67 / 93.07 /
   98.79%. Both runs give dev28's solution strings exactly (4.20 and 5.46 s/board vs 4.01: the check itself, and v16s scoring every
   child). (b) W=4000 (v15a plain = the rerun):
   | Run | dev_8x8 | dev2_8x8 | 8x8 combined | network positions / board | proxy net positions / board | vs plain W=4000 | vs plain W=1000 |
   |---|---|---|---|---|---|---|---|
   | v15a plain | 1.3013 (12.40) | 1.2947 (12.09) | 1.2969 (12.19) | 4,522,709 | | | 44 / 10 / 6 (-1.02%) |
   | --prefilter 2, parent proxy | 1.3041 (10.37) | 1.2974 (10.41) | 1.2996 (10.40) | 3,347,936 (0.74x) | | 18 / 16 / 26 (+0.21%) | 39 / 10 / 11 (-0.81%) |
   | --prefilter 1.25, proxy v16s | 1.3035 (11.65) | 1.2983 (10.93) | 1.3001 (11.17) | 2,095,634 (0.46x) | 4,536,245 | 22 / 14 / 24 (+0.24%) | 35 / 13 / 12 (-0.78%) |
   | --prefilter 1.5, proxy v16s | 1.3019 (12.46) | 1.2953 (12.17) | 1.2975 (12.27) | 2,508,585 (0.55x) | 4,524,101 | 17 / 19 / 24 (+0.05%) | 44 / 11 / 5 (-0.98%) |
   Run-to-run noise estimate: v16a's new data is 8x8 only; against v15a at the other sizes, W=1000: 5x5-7x7 14 / 53 / 23 (+0.15%), 9x9
   17 / 1 / 12 (-0.11%), 10x10 10 / 3 / 17 (+0.62%), 9x9 + 10x10 27 / 4 / 29 (+0.31%). Up to about 0.6% at one size, as in item 14.
   Takeaway: (1) Daanbe-labelled layer sets from v15a's beam with coarse pairs (gap 4) add nothing at 8x8: -0.02% at W=1000 (29 / 7 /
   24), -0.01% at W=4000 (28 / 9 / 23), and v16a is no closer to Daanbe's net (+1.10% / +0.96%). The held-out agreement on the new file
   rises 0.737 -> 0.849 but the training records reach 0.972: the file's pairs are memorised even at gap 4 (why, e.g. 128 positions per
   record from only 500 boards, is not separated), and as with v11 and v13's lay2 the held-out gain does not carry into search. v16a is also 0.62% longer at 10x10 (10 / 3 /
   17), at the edge of the noise. (2) The 32-channel student is 2.1-2.3x faster at 7x7-10x10 at equal width and 0.33% longer over 5x5-8x8
   (+0.77% at 8x8, level at 10x10, -0.83% at 7x7). At equal time it is shorter than v15a everywhere it was run: 8x8 -0.36% (vs W=1000,
   34 / 5 / 21) and -0.20% (vs W=4000, 31 / 10 / 19), 10x10 -0.71% (19 / 2 / 9). v16s at W=9000 is level with Daanbe's net at W=1000 in
   less time (-0.13%, 28 / 8 / 24, 11.56 vs 13.50 s/board), as v15a W=4000 was (+0.08%). These are 1.2-2.4 paired SE (8x8 vs W=1000:
   -1.57 moves/board, SE 0.83; vs W=4000: -0.87, SE 0.73; 10x10: -6.00, SE 2.55), so v16s at equal time is a small gain at most; the widths were set from one
   measured width. (3) Prefilter: the parent proxy at a = 2 cuts network positions to 0.74x and time to 0.85x at W=4000 for +0.21%
   (18 / 16 / 26), keeping 79% of W=4000's gain over W=1000 (-0.81% of -1.02%). The cascade with v16s ranks children better (93% of kept
   positions within 1.5 W vs 85%) and at a = 1.5 loses only +0.05%, but scoring every child with v16s costs about what it saves (12.27
   vs 12.19 s/board; a = 1.25: 11.17 s, +0.24%): with v15a only ~2x v16s's cost per position (W=1000: 3.55 vs 1.68 s/board), this cascade does not pay. The pilot's
   parent-proxy shares (6x6, v12b, W=100: 70.7 / 80.2 / 87.1 / 95.7%) carry over to v15a at 8x8 W=1000 (67.9 / 77.8 / 85.4 / 94.8%).
   One seed each; v16s's equal-time widths were picked on these same dev boards' timings; nothing here was used for selection.
18. Browser solver: v16s (Dec 12 2026; `web/` at e722a97 "web: fixes from the Codex review" with only `model.onnx` changed: v16s
   (item 17) instead of v12b; no training or selection). Export: `python web/export_onnx.py train/models/v16s.pt web/model_v16s.onnx`
   (onnx 1.23.2 and onnxruntime 1.32.0 added to `.venv` for this; a pip dry run showed only new packages, torch and numpy untouched).
   Largest |ONNX - PyTorch| over 64 random boards: 7.6e-6 / 1.5e-5 / 3.1e-5 / 1.2e-4 / 1.2e-4 / 4.9e-4 at 3x3 / 4x4 / 5x5 / 8x8 / 10x10
   / 13x13 (limit 0.01). File 614 KB (v12b 2.40 MB). Measured as in item 16: item 16's Playwright driver (scratchpad, not in the
   repo), headed Chrome 159, `python -m http.server`, ONNX Runtime Web 1.31.1; dGPU = `--use-adapter-luid=0,90035` (still the
   RX 9070 XT's LUID; the page showed "amd rdna-4"), iGPU = no switch ("amd rdna-2"). v12b first (current `model.onnx`), then
   v16s copied over it. Boards `train/data/scramble_9x9.txt` (MD 366) and `scramble_6x6.txt` (MD 150). Estimate = what the page
   showed before solving; calls = network calls x padded positions (mean ms per call).
   | board | W | net | moves | moves/MD | time | estimate | net time | layers | calls |
   |---|---|---|---|---|---|---|---|---|---|
   | 9x9 | 100 | v12b | 510 | 1.393 | 11.2 s | 11.8 s | 10.8 s | 509 | 479 x 384 (21.2 ms) |
   | 9x9 | 100 | v16s | 514 | 1.404 | 5.7 s | 4.9 s | 5.3 s | 513 | 494 x 384 (10.3 ms) |
   | 9x9 | 1000 | v12b | 496 | 1.355 | 43.9 s | 38.9 s | 40.5 s | 495 | 910 x 1408 (40.6 ms), 60 x 1536 (43.9 ms) |
   | 9x9 | 1000 | v16s | 498 | 1.361 | 30.4 s | 29.0 s | 26.9 s | 497 | 614 x 1408 (26.4 ms), 362 x 1536 (27.7 ms) |
   | 9x9 | 4000 | v12b | 492 | 1.344 | 165.3 s | 155.4 s | 150.3 s | 491 | 3041 x 1408 (38.7 ms), 737 x 1536 (41.6 ms) |
   | 9x9 | 4000 | v16s | 492 | 1.344 | 118.2 s | 106.9 s | 102.7 s | 491 | 1119 x 1408 (26.3 ms), 2583 x 1536 (27.6 ms) |
   | 6x6 | 1000 | v12b | 204 | 1.360 | 10.2 s | 8.5 s | 9.3 s | 203 | 196 x 2432-2688 (44-48 ms) |
   | 6x6 | 1000 | v16s | 204 | 1.360 | 6.5 s | 5.6 s | 5.6 s | 203 | 196 x 2432-2688 (27-29 ms) |
   | 9x9, iGPU | 100 | v12b | 510 | 1.393 | 175.0 s | 170.8 s | 174.5 s | 509 | 479 x 384 (350 ms) |
   | 9x9, iGPU | 100 | v16s | 514 | 1.404 | 48.2 s | 45.9 s | 47.8 s | 513 | 494 x 384 (94 ms) |
   Every solution replayed: the page's own check, and again outside it by a separate Python replay (scratchpad `replay.py`; letters =
   tile direction; it accepts item 16's 5 solutions and rejects truncated or mirrored strings): 10 solutions, 0 bad. The v12b
   reruns repeat item 16 exactly in moves (510 / 496 / 492 / 204, iGPU 510) and within 1 s in time (iGPU 175 vs 181.5 s).
   - v16s / v12b page time: 9x9 0.51 (W=100), 0.69 (W=1000), 0.72 (W=4000); 6x6 0.63; iGPU 0.28. 9x9 W=1000 now takes 30 s, item
     16's goal. Per call v16s is 2.1x faster at 384 positions but only ~1.5x at 1408-1536 (27 vs 40 ms) and 1.6x at 6x6, against
     ~4x fewer multiply-adds (32 vs 64 channels) and 3.7x on the compute-bound iGPU: on the dGPU the small net is not compute-bound at
     these call sizes. The network is still 87-89% of the time at 9x9 W=1000/4000.
   - Estimate before solving vs actual, v16s: -14% (9x9 W=100), -4% (W=1000), -10% (W=4000), -13% (6x6), -5% (iGPU); v12b: +5%, -11%,
     -6%, -17%, -2%. In-solve calls slower than the bench's calls, as in item 16.
   - Lengths are one board per size (v16s +4 / +2 / 0 / 0 moves); item 17 compares the nets on dev boards (v16s vs v15a at W=1000:
     +0.42% at 9x9, -0.83% to +0.77% at 5x5-8x8; shorter at equal time).
   - Not tried (next, if wanted): the per-call cap is still floor(2^17 / n^2 / 128) x 128 positions, set in item 16 from 64-channel
     activations (32 MiB at 2^17 cells); with 32 channels the same tensor size is reached at 2^18 cells, so calls of up to 3072
     positions at 9x9 may avoid the cliff and cut per-call overhead. Needs a `bench.html` cliff scan with v16s first.
19. v17: outcome sets (Dec 12 2026; one seed each; dev boards only: the DCA test split, Korf-50 and report_10x10 stay untouched; code at
   5ab6fd1 "layers.py: rollout outcomes and rollout-check"; files `train/data/roc32_8x8.npz`, `roc128_8x8.npz`, `out_*.npz`, `dev30_*`,
   `train/data/v17/` (logs, reports), `train/models/v17*`, `v16s_eval_v17a.log`; runners `train/data/v17_check.sh`, `v17_out.sh`,
   `v17_train.sh`, `v17_all.sh`, `dev30_run.sh`, reports `v17_train_report.py`, `dev30_report.py`, `v17_replay.py`, local).
   Idea: for positions that one beam layer kept, run a narrow beam from each to the goal and use the solution length (a replayed
   upper bound) as the label; positions of a record share board and depth, so outcomes compare directly, also for lines the beam dropped.
   CPU pilot (Claude's sandbox, v12b, 6x6, 5 records x 24 positions from v12b's W=100 beam; not a GPU result): outcomes at W=16 and W=64
   correlate 0.76 within a record and differ by sd 3.9-4.9 moves (max - min 15-19) between positions of one layer; the net's score
   correlates only 0.13 with the outcome and orders 52-55% of pairs that differ by >= 4 / 8 / 12 moves the outcome's way; W=64 sides with
   the W=16 outcome on 89 / 93 / 98% of those pairs (90 / 93 / 100% where the net disagrees); lifetimes agree with outcomes on 57-58%.
   Main W=100 beam on those 5 boards: 159, 184, 194, 181, 181 moves; depth + best / mean W=64 outcome among the 24 sampled positions:
   151, 186, 192, 181, 181 / 159.6, 191.9, 199.4, 187.8, 184.4.
   Code (5ab6fd1; all seven test files passed first, "all passed" each; test_layers.py part 10: 36/45 rollouts solved at W=12): `layers.py
   rollout IN OUT --model --W --records --sub --seed` writes a layer-set file with t = solution length (unsolved within 3 x MD + 50: the
   cap), keeping the source labels as t0 / life; `rollout-check` compares the net and referees against the outcome order. No code bug found
   during the runs; no code or settings changed.
   Step 1, 8x8 go/no-go (v16s rollouts, 300 records x 32 of `lay3_8x8.npz`, 221 boards, seed 0):
   W=32: 9,600 / 9,600 solved; outcome mean 221.2 moves, spread within a record sd 9.00, max - min 40.9; 47 ms per rollout, 7.6 min.
   W=128: 9,600 / 9,600 solved; outcome mean 214.4 moves, sd 6.04, max - min 25.7; 108 ms per rollout, 17.2 min.
   `rollout-check roc32_8x8.npz --model v16s --other roc128_8x8.npz`: unsolved 0; outcome sd within a record 9.15 moves; mean correlation
   within a record: outcome vs net 0.146, outcome vs teacher (Daanbe) 0.297, net vs teacher 0.242, outcome vs rollout W=128 0.530, net vs
   rollout W=128 0.180.
   | D | pairs | net with outcome |
   |---|---|---|
   | 4 | 110,319 | 0.5543 |
   | 8 | 73,042 | 0.5502 |
   | 12 | 47,265 | 0.5451 |

   | referee | D | pairs | ref with outcome | ref with net | net against outcome | ref with outcome there |
   |---|---|---|---|---|---|---|
   | teacher (Daanbe) | 4 | 110,319 | 0.6217 | 0.5935 | 49,166 | 0.5317 |
   | teacher (Daanbe) | 8 | 73,042 | 0.6258 | 0.5874 | 32,855 | 0.5426 |
   | teacher (Daanbe) | 12 | 47,265 | 0.6273 | 0.5809 | 21,500 | 0.5510 |
   | rollout W=128 | 4 | 102,030 | 0.7556 | 0.5647 | 45,069 | 0.7161 |
   | rollout W=128 | 8 | 67,991 | 0.7659 | 0.5563 | 30,365 | 0.7347 |
   | rollout W=128 | 12 | 44,184 | 0.7719 | 0.5482 | 19,960 | 0.7476 |
   GO (rule: W=128 referee at D = 8, ref with outcome >= 0.75 and ref with outcome there >= 0.65: 0.7659 and 0.7347).
   Step 2, outcome sets (v16s rollouts, W=32, --sub 32, seed 0, from the v14b-beam layer files). Pilot of 20 records each: 38 / 42 / 55 / 70
   / 111 / 134 ms per rollout (5x5 ... 10x10) projected the targets (1500 each, 2000 at 8x8) to 6.31 h, so all six were scaled by 3 / 6.31:
   713 records each, 950 at 8x8. The pilot overstated the per-rollout cost (small batches; 8x8 at scale: 47 ms): the six took 128 min.
   | File (source) | records x 32 (boards) | solved | outcome mean | sd within a record | max - min | ms per rollout | gap |
   |---|---|---|---|---|---|---|---|
   | out_5x5 (life_5x5) | 713 (520) | 22,816 / 22,816 | 58.8 | 2.88 | 12.0 | 26 | 3 |
   | out_6x6 (life_6x6) | 713 (491) | 22,816 / 22,816 | 96.8 | 4.03 | 17.4 | 29 | 4 |
   | out_7x7 (life_7x7) | 713 (416) | 22,816 / 22,816 | 159.0 | 6.22 | 27.9 | 37 | 6 |
   | out_8x8 (life_8x8) | 950 (363) | 30,400 / 30,400 | 236.1 | 8.60 | 39.6 | 47 | 9 |
   | out_9x9 (life2_9x9) | 713 (328) | 22,810 / 22,816 | 340.5 | 14.11 | 64.9 | 74 | 14 |
   | out_10x10 (life2_10x10) | 713 (340) | 22,741 / 22,816 | 467.1 | 27.56 | 137.7 | 108 | 28 |
   Training split (logged): 644 / 658 / 649 / 869 / 636 / 653 training records, 69 / 55 / 64 / 81 / 77 / 60 held out.
   Step 3, training, 30k steps, seed 0: the exact v16s command (`v16_train.sh v16s`) plus `out_NxN.npz@WEIGHT@GAP` for N = 5..10; v17a
   WEIGHT 0.25, v17b 1.0. Checkpoint args differ from v16s's only in --layers (and out). v17a 155.1 min, v17b 154.4 (v16s 119.9).
   teacher_loss first -> last window: v16s 0.416 -> 0.229, v17a 0.459 -> 0.304, v17b 0.533 -> 0.432. layers_loss_*:
   | File | v16s | v17a | v17b |
   |---|---|---|---|
   | lay_8x8 | 0.321 -> 0.053 | 0.348 -> 0.100 | 0.395 -> 0.174 |
   | life_5x5 / life_6x6 | 0.662 -> 0.300 / 0.691 -> 0.304 | 0.646 -> 0.447 / 0.674 -> 0.478 | 0.662 -> 0.697 / 0.688 -> 0.715 |
   | life_7x7 / life_8x8 | 0.673 -> 0.306 / 0.761 -> 0.348 | 0.652 -> 0.475 / 0.724 -> 0.542 | 0.673 -> 0.698 / 0.732 -> 0.782 |
   | life_9x9 / life_10x10 | 0.774 -> 0.340 / 0.772 -> 0.330 | 0.728 -> 0.542 / 0.727 -> 0.524 | 0.743 -> 0.789 / 0.751 -> 0.776 |
   | out_5x5 / out_6x6 | | 0.773 -> 0.193 / 0.785 -> 0.171 | 0.727 -> 0.080 / 0.734 -> 0.080 |
   | out_7x7 / out_8x8 | | 0.786 -> 0.169 / 0.826 -> 0.212 | 0.729 -> 0.076 / 0.771 -> 0.097 |
   | out_9x9 / out_10x10 | | 0.817 -> 0.135 / 0.811 -> 0.095 | 0.755 -> 0.059 / 0.740 -> 0.041 |
   End of training, grand_pairs / child_pairs / child_top1 against each size's teacher (logged last evals; v16s's `--eval-only` with
   v17a's arguments reproduces its logged eval exactly on every shared metric):
   | File (teacher) | v16s | v17a | v17b |
   |---|---|---|---|
   | exact 4x4 | 0.918 / 0.936 / 0.896 | 0.895 / 0.916 / 0.866 | 0.865 / 0.874 / 0.795 |
   | dca_5x5 | 0.885 / 0.919 / 0.926 | 0.857 / 0.893 / 0.875 | 0.783 / 0.795 / 0.713 |
   | dca_6x6 | 0.915 / 0.930 / 0.918 | 0.877 / 0.895 / 0.863 | 0.804 / 0.811 / 0.747 |
   | dca_7x7 | 0.898 / 0.896 / 0.883 | 0.849 / 0.860 / 0.839 | 0.784 / 0.779 / 0.694 |
   | op2_6x6 | 0.907 / 0.921 / 0.917 | 0.872 / 0.884 / 0.852 | 0.793 / 0.806 / 0.734 |
   | op2_7x7 | 0.876 / 0.896 / 0.870 | 0.831 / 0.855 / 0.825 | 0.764 / 0.779 / 0.700 |
   | op3_6x6 | 0.910 / 0.924 / 0.912 | 0.868 / 0.883 / 0.855 | 0.801 / 0.811 / 0.746 |
   | op3_7x7 | 0.874 / 0.892 / 0.880 | 0.827 / 0.852 / 0.828 | 0.766 / 0.783 / 0.705 |
   | dca_8x8 (Daanbe) | 0.927 / 0.935 / 0.923 | 0.880 / 0.888 / 0.856 | 0.819 / 0.805 / 0.708 |
   | op_8x8 (Daanbe) | 0.928 / 0.892 / 0.839 | 0.865 / 0.842 / 0.763 | 0.791 / 0.743 / 0.615 |
   | op2_8x8 (Daanbe) | 0.913 / 0.919 / 0.913 | 0.865 / 0.874 / 0.834 | 0.792 / 0.803 / 0.716 |
   | 10x10 (v9/v3 6-net ensemble) | 0.825 / 0.825 / 0.684 | 0.787 / 0.793 / 0.655 | 0.731 / 0.725 / 0.544 |
   Layer files, layer_pairs held-out / on training records (layer_top held-out); v16s = `--eval-only` with v17a's arguments (it never saw
   the out_* files); out_* at their own gaps, the others at 2:
   | File | v16s | v17a | v17b |
   |---|---|---|---|
   | lay_8x8 | 0.974 / 0.977 (0.641) | 0.945 / 0.955 (0.600) | 0.904 / 0.919 (0.544) |
   | life_5x5 | 0.864 / 0.877 (0.620) | 0.782 / 0.800 (0.519) | 0.674 / 0.693 (0.407) |
   | life_6x6 | 0.863 / 0.871 (0.595) | 0.759 / 0.782 (0.479) | 0.660 / 0.674 (0.376) |
   | life_7x7 | 0.855 / 0.873 (0.556) | 0.757 / 0.787 (0.454) | 0.656 / 0.687 (0.360) |
   | life_8x8 | 0.812 / 0.847 (0.528) | 0.701 / 0.743 (0.413) | 0.607 / 0.648 (0.330) |
   | life_9x9 | 0.820 / 0.849 (0.521) | 0.701 / 0.751 (0.406) | 0.610 / 0.652 (0.330) |
   | life_10x10 | 0.831 / 0.855 (0.519) | 0.719 / 0.761 (0.411) | 0.622 / 0.668 (0.329) |
   | out_5x5 | 0.709 / 0.728 (0.455) | 0.655 / 0.940 (0.399) | 0.585 / 0.993 (0.333) |
   | out_6x6 | 0.689 / 0.654 (0.425) | 0.637 / 0.955 (0.420) | 0.594 / 0.994 (0.352) |
   | out_7x7 | 0.583 / 0.614 (0.393) | 0.532 / 0.953 (0.332) | 0.518 / 0.993 (0.287) |
   | out_8x8 | 0.556 / 0.563 (0.290) | 0.521 / 0.936 (0.293) | 0.512 / 0.987 (0.287) |
   | out_9x9 | 0.516 / 0.531 (0.318) | 0.513 / 0.972 (0.300) | 0.506 / 0.996 (0.269) |
   | out_10x10 | 0.514 / 0.525 (0.317) | 0.512 / 0.985 (0.294) | 0.494 / 0.997 (0.256) |
   Over training (held-out / train), v17a out_5x5: 0.607 / 0.628 at 2k, 0.641 / 0.832 at 8k, 0.655 / 0.940 at 30k; out_8x8: 0.520 / 0.588,
   0.528 / 0.795, 0.521 / 0.936; out_10x10: 0.501 / 0.664, 0.498 / 0.896, 0.512 / 0.985. Held-out outcome agreement never reaches v16s's
   at any size or checkpoint (v17b likewise; its training records reach 0.987-0.997).
   Step 4, search, `--amp --blend 0`, default retry; v16s = dev29, Daanbe = dev25. v17a: all boards solved, 0 retried. v17b failed boards
   at 10x10 (W=1000: 8/10 and 11/20, 22 retried; W=2500: 9/10 and 17/20, 15 retried; 9x9 W=1000: 30/30, 5 retried); its moves/MD and
   comparisons are over solved boards only, so they understate its loss. All solutions replayed (`dev30_report.py` via compare.py, 42 files
   with v16s and Daanbe: 0 invalid; the 26 new files again by separate code in `v17_replay.py`: 645 valid, and the 15 "bad" are exactly
   v17b's 15 empty (unsolved) rows). moves/MD (s/board):
   | Run | dev_5x5 (30) | dev_6x6 (30) | dev_7x7 (30) | dev_8x8 (20) | dev2_8x8 (40) | 8x8 combined (60) | dev_9x9 (30) | dev_10x10 (10) | dev2_10x10 (20) | 10x10 combined (30) |
   |---|---|---|---|---|---|---|---|---|---|---|
   | v16s W=1000 | 1.3301 (0.41) | 1.3216 (0.57) | 1.3178 (0.99) | 1.3272 (1.97) | 1.3171 (1.54) | 1.3204 (1.68) | 1.3169 (3.16) | 1.3244 (5.81) | 1.3223 (5.22) | 1.3230 (5.42) |
   | v17a W=1000 | 1.3420 (0.44) | 1.3367 (0.61) | 1.3429 (1.04) | 1.3597 (2.08) | 1.3471 (1.61) | 1.3513 (1.77) | 1.3563 (3.34) | 1.3739 (6.18) | 1.3699 (5.48) | 1.3713 (5.71) |
   | v17b W=1000 | 1.3726 (0.44) | 1.4109 (0.63) | 1.4499 (1.10) | 1.5334 (2.49) | 1.5476 (1.93) | 1.5429 (2.12) | 1.5526 (7.04) | 1.7695 (32.89), 8/10 | 1.6272 (36.19), 11/20 | 1.6874 (35.09), 19/30 |
   | v16s W=2500 |  |  |  | 1.3089 (3.77) | 1.3038 (3.34) | 1.3055 (3.48) |  | 1.3148 (12.58) | 1.3130 (10.87) | 1.3136 (11.44) |
   | v17a W=2500 |  |  |  | 1.3390 (3.91) | 1.3334 (3.45) | 1.3353 (3.60) |  | 1.3549 (13.06) | 1.3562 (11.28) | 1.3558 (11.87) |
   | v17b W=2500 |  |  |  | 1.4739 (4.29) | 1.4469 (3.72) | 1.4559 (3.91) |  | 1.6075 (54.22), 9/10 | 1.5863 (52.47), 17/20 | 1.5937 (53.05), 26/30 |
   | v16s W=9000 |  |  |  | 1.2983 (11.75) | 1.2922 (11.47) | 1.2943 (11.56) |  |  |  |  |
   | v17a W=9000 |  |  |  | 1.3211 (12.05) | 1.3140 (11.74) | 1.3164 (11.84) |  |  |  |  |
   | Daanbe W=1000 |  |  |  | 1.3001 (14.73) | 1.2938 (12.88) | 1.2959 (13.50) |  |  |  |  |
   Shorter / equal / longer (change in summed moves; boards both solved):
   | Comparison | dev_5x5 | dev_6x6 | dev_7x7 | dev_8x8 | dev2_8x8 | 8x8 combined | dev_9x9 | dev_10x10 | dev2_10x10 | 10x10 combined | 8x8-10x10 (120) | 5x5-8x8 (150) |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | v17a vs v16s, W=1000 | 0 / 19 / 11 (+0.90%) | 3 / 7 / 20 (+1.14%) | 3 / 1 / 26 (+1.90%) | 2 / 1 / 17 (+2.45%) | 3 / 2 / 35 (+2.28%) | 5 / 3 / 52 (+2.34%) | 0 / 0 / 30 (+2.99%) | 1 / 0 / 9 (+3.74%) | 0 / 0 / 20 (+3.60%) | 1 / 0 / 29 (+3.65%) | 6 / 3 / 111 (+2.99%) | 11 / 30 / 109 (+2.00%) |
   | v17b vs v16s, W=1000 | 0 / 4 / 26 (+3.20%) | 0 / 0 / 30 (+6.76%) | 0 / 0 / 30 (+10.02%) | 0 / 0 / 20 (+15.54%) | 0 / 0 / 40 (+17.50%) | 0 / 0 / 60 (+16.84%) | 0 / 0 / 30 (+17.90%) | 0 / 0 / 8 (+33.75%) | 0 / 0 / 11 (+22.13%) | 0 / 0 / 19 (+27.02%) | 0 / 0 / 109 (+19.87%) | 0 / 4 / 146 (+13.23%) |
   | v17a vs v17b, W=1000 | 20 / 10 / 0 (-2.23%) | 27 / 3 / 0 (-5.26%) | 28 / 2 / 0 (-7.38%) | 20 / 0 / 0 (-11.33%) | 40 / 0 / 0 (-12.96%) | 60 / 0 / 0 (-12.42%) | 30 / 0 / 0 (-12.65%) | 8 / 0 / 0 (-22.40%) | 11 / 0 / 0 (-15.29%) | 19 / 0 / 0 (-18.44%) | 109 / 0 / 0 (-14.18%) | 135 / 15 / 0 (-9.92%) |
   | v17a vs v16s, W=2500 |  |  |  | 0 / 1 / 19 (+2.30%) | 2 / 2 / 36 (+2.27%) | 2 / 3 / 55 (+2.28%) |  | 1 / 0 / 9 (+3.05%) | 0 / 0 / 20 (+3.30%) | 1 / 0 / 29 (+3.22%) |  |  |
   | v17b vs v16s, W=2500 |  |  |  | 0 / 0 / 20 (+12.60%) | 0 / 0 / 40 (+10.97%) | 0 / 0 / 60 (+11.52%) |  | 0 / 0 / 9 (+22.73%) | 0 / 0 / 17 (+20.69%) | 0 / 0 / 26 (+21.40%) |  |  |
   | v17a vs v16s, W=9000 |  |  |  | 0 / 2 / 18 (+1.75%) | 4 / 1 / 35 (+1.69%) | 4 / 3 / 53 (+1.71%) |  |  |  |  |  |  |
   | v17a W=9000 vs Daanbe W=1000 |  |  |  | 2 / 1 / 17 (+1.61%) | 7 / 4 / 29 (+1.57%) | 9 / 5 / 46 (+1.58%) |  |  |  |  |  |  |
   | v16s W=9000 vs Daanbe W=1000 (item 17) |  |  |  | 9 / 2 / 9 (-0.14%) | 19 / 6 / 15 (-0.12%) | 28 / 8 / 24 (-0.13%) |  |  |  |  |  |  |
   Over all 210 boards at W=1000: v17a vs v16s 12 / 30 / 168 (+2.69%; +11.19 moves/board, paired SE 0.91). W=9000 was run for v17a, the arm
   shorter on 8x8-10x10 combined at W=1000 (v17a vs v17b 109 / 0 / 0).
   Takeaway: outcome sets as built here hurt at every size, far beyond the noise (about 0.5%): v17a +2.3% / +3.0% / +3.7% at 8x8 / 9x9 /
   10x10 (W=1000), +1.7% at 8x8 W=9000; v17b +17% to +27% with 11 of 30 10x10 boards unsolved at W=1000. The check said outcomes carry
   information the net lacks (W=128 sides with the W=32 outcome on 73% of the pairs where v16s disagrees, D = 8), but training did not
   transfer it: the ~650 training records per file are memorised (train agreement 0.94-0.997) while held-out outcome agreement falls below
   the untrained v16s's (8x8: 0.556 -> 0.521 / 0.512; 10x10: 0.514 -> 0.512 / 0.494), and agreement with every teacher and every other layer
   file drops with the outcome weight (v17b's life losses end above where they start). As with v11, v13's lay2 and v16a's lay3, small
   fine-grained files are memorised. Here the files are also tiny: under --layers-each every file is drawn with probability 0.5 per step,
   1024 / 32 = 32 records a draw, so ~480k record draws per file over 30k steps = ~740 passes over each of ~650 outcome records, and since
   an outcome record holds exactly 32 positions, --layers-sub 32 shows the same 32 every time (the life files: a random 32 of 128 positions,
   12k-43k records): the pattern that was memorised before (v11, v13's lay2: fine-grained, no random subsets). Not separated: the label noise of W=32
   outcomes (W=128 agrees on only 77% of pairs >= 8 moves apart) vs the file size vs the fixed 32 positions. If outcomes are tried again:
   many more records per file (or rollouts of all 128 positions, sampled 32 at a time), not more weight. One seed each; dev boards only;
   nothing here was used for selection.
20. v18: shared head correction (designed by GPT-6.3 Astra via Codex) (Dec 12-13 2026; design, code and tests at 59e8923 "Design v18 and
   test a bounded outcome correction to the frozen v16s trunk", PR #2, merged fast-forward; all eight test files passed first, "all passed"
   each; dev boards only, fresh ones generated by the runner; files `train/data/v18/` (fit.log, pilot.log, pilot/ boards and CSVs),
   `train/models/v18a.pt`, `v18b.pt`, local). Design: [train/V18_DESIGN.md](train/V18_DESIGN.md). Freeze v16s's trunk and change only its last
   1x1 convolution (32 weights + 1 bias) by one shared direction fitted by ridge least squares to sign(outcome difference) on item 19's
   8x8-10x10 outcome pairs (training boards only, `board % 10 != 1`; both solved, |dt| >= 8 / 14 / 28; capped labels never used; each size,
   start, record and pair weighted equally; v16s's own linear agreement per size removed first). v18b = the largest step with s <= 2, ||s d||
   <= 10% of ||theta|| and RMS margin change <= 25% of baseline at each size; v18a = half of it (12.5% limit). Predeclared gate: pilot on
   60 new boards per size at 8x8-10x10, W=1000 (pooled 8-10 <= -0.40%, shorter at >= 2 sizes, no size above +0.50%, time <= 1.10x); a pass
   would go on to a full stage of 200 new boards per size at 5x5-10x10, W=1000 and 2500, with a bootstrap gate.
   Fit (`v18.py`, < 1 min): 8x8 333 starts, 869 records, 27,808 / 27,808 solved, gap >= 8; 9x9 295 starts, 636 records, 20,346 / 20,352
   solved, gap >= 14; 10x10 311 starts, 653 records, 20,825 / 20,896 solved, gap >= 28. v18b step 0.931, RMS change by size 0.0851 / 0.0885 /
   0.0898; v18a step 0.4655, RMS change 0.0425 / 0.0442 / 0.0449. Outcome agreement (diagnostics only, decided nothing), train / held:
   | Net | 8x8 (205,947 / 17,859 pairs) | 9x9 (123,539 / 14,912) | 10x10 (86,057 / 7,467) |
   |---|---|---|---|
   | v16s | 0.5917 / 0.5771 | 0.5529 / 0.5276 | 0.5378 / 0.5397 |
   | v18a | 0.5929 / 0.5796 | 0.5544 / 0.5266 | 0.5394 / 0.5399 |
   | v18b | 0.5940 / 0.5819 | 0.5544 / 0.5254 | 0.5408 / 0.5415 |
   Pilot (`v18_dev.py pilot`, 27.0 min; boards `gen_data boards N 60 33*10^11 + N*10^9`, beam `--amp --blend 0 --W 1000 --K 12 --retry 0`):
   every run 60/60 solved and verified by the runner (Python replay + `gen_data path` = sp::verify, lengths and ids checked), and again by
   separate code here (540 / 540 valid).
   | Run | 8x8: mean, moves/MD, median ratio, s/board | 9x9 | 10x10 |
   |---|---|---|---|
   | v16s | 430.23, 1.3141, 1.3139, 1.441 | 622.75, 1.3214, 1.3218, 2.871 | 864.22, 1.3323, 1.3311, 4.522 |
   | v18a | 430.03, 1.3135, 1.3129, 1.448 | 621.35, 1.3184, 1.3164, 2.875 | 864.78, 1.3332, 1.3318, 4.524 |
   | v18b | 430.57, 1.3151, 1.3145, 1.448 | 621.22, 1.3181, 1.3139, 2.880 | 864.35, 1.3325, 1.3302, 4.522 |
   | Comparison, W=1000 | 8x8 | 9x9 | 10x10 | 8-10 pooled (95% paired bootstrap) | time |
   |---|---|---|---|---|---|
   | v18a vs v16s | -0.046%, 10 / 43 / 7 | -0.225%, 21 / 23 / 16 | +0.066%, 24 / 12 / 24 | -0.054% (-0.213 to +0.101%) | 1.001x |
   | v18b vs v16s | +0.077%, 15 / 31 / 14 | -0.246%, 21 / 16 / 23 | +0.015%, 28 / 11 / 21 | -0.056% (-0.255 to +0.159%) | 1.002x |
   Gate: "No pass. Keep v16s." (both arms fail the pooled <= -0.40% condition; v18a is shorter at 2 sizes, v18b at 1). The full stage did
   not run. Elapsed: tests 4 min, fit < 1 min, pilot 27.0 min.
   Takeaway: a bounded change to v16s's last layer, fitted to item 19's outcomes without the memorisation route (the trunk frozen, 33
   parameters, one direction), leaves search unchanged within noise (-0.05% pooled, intervals straddle 0) at no extra cost. Its held-out
   outcome agreement moves by at most +0.005 (8x8), so the outcome information that a linear recombination of v16s's existing channels can
   express is small; whether new features (design option 2, on-policy data with a short partial update) could use it is untested. v16s
   stays. One fit; dev boards only; nothing here was used for selection beyond the predeclared gate.
21. v20: wide-beam violation sets (v19 = Astra's design, run separately) (Dec 13 2026; designed by Claude (Fable 5.2) in the claude.ai
   chat; code and tests at b0a37b0 "layers.py: build --narrow (wide-beam violation sets), viol-check; v20_dev.py"; all nine test files
   passed first, "all passed" each; dev boards only; files `train/data/v20/` (logs, pilot/ boards and CSVs), `train/data/wl_*`,
   `train/models/v20a.pt`, scripts `train/data/v20_check.sh`, `v20_sets.sh`, `v20_train.sh`, `v20_train_report.py`, `v20_replay.py`, local).
   Idea: a W=1000 beam keeps the best 1000 children by the net's score. Take a W=4000 beam's layer, best score first: its best 1000 are what
   the narrow beam would keep from those candidates. A position ranked below 1000 that the wide beam still has a descendant of 32+ layers
   later is a "violation": the net ranked it out, the wider search kept its line. Every layer set so far sampled only positions a beam
   KEPT, so the net was only taught to demote what it overrates, never to promote what it underrates. Records (`layers.py build --life 64
   --narrow 1000 --long 32`) are stratified: m // 2 from the best 1000, m // 4 violations, the rest uniform from below the cutoff; labels =
   lifetimes as in the life_* files (t = -life / 8); layers within 32 of a board's last layer are skipped.
   Why (computed by Claude in the chat sandbox from files staged off this PC, CPU, no GPU result):
   a. roc32_8x8 / roc128_8x8 (the same 9,600 positions rolled out at W=32 and W=128): within a record the two outcomes share a stable part
      of sd 5.2 moves; W=128 outcomes are 0.66 that stable part (variance), W=32 only 0.29 (so v17's labels were mostly noise at 8x8, worse
      where rollouts are longer). By third of remaining distance (~76 / ~213 / ~355 moves): v16s's score correlates 0.46 / 0.10 / 0.02 with
      the W=128 outcome, Daanbe's value 0.63 / 0.37 / 0.15. Within one beam's positions only: v16s 0.08, v15a 0.10, v16a 0.12, Daanbe 0.17.
      Nobody predicts outcomes among the positions one beam kept; v15a (ch 64) is no better than v16s (ch 32).
   b. out_6x6 / out_8x8 / out_10x10 (item 19's W=32 outcomes of life-file positions, which carry lifetimes): real outcome minus record mean
      by lifetime 0 / 1-7 / 8-31 / 32-63 / 64: 8x8 +0.83 / +0.22 / -0.67 / -2.47 / -3.97 moves; 10x10 +0.77 / +0.26 / -0.74 / -2.60 / -4.58;
      6x6 +0.84 / +0.33 / -0.69 / -2.34 / -3.18. Lifetimes (v14b's beam) are a real quality signal: monotone in real outcomes measured with
      another net's rollouts.
   c. Pilot of the idea (Claude, sandbox CPU, final code; not a GPU result): 6x6, 8 fresh random solvable boards (numpy seed 777, not from
      any repo board file), v16s fp32, build --W 400 --narrow 100 --long 32 --life 64 --life-scale 8 --every 8 --m 32: 150 recorded layers,
      all wider than the cutoff; per layer 400 positions, alive >= 32 layers later 26.8, of those violations 7.7 (28.6%); records with all 8
      violations 46.0%; 8/8 solved, 150 records x 32. Rollouts W=16 (v16s) of 90 records: 2,880 / 2,880 solved. viol-check (short-lived =
      alive <= 7): outcome - record mean: violations (528) -2.29, top short-lived (417) +0.72, top all (1,440) +0.06, top long-lived (272)
      -2.27, below not long-lived (912) +1.23. Violations minus another group, same record: all records vs top short-lived -3.30 (s.e. 0.41,
      84 records, share < 0 0.821), vs top all -2.65 (0.31, 0.833); first third -2.74 (0.85) / -2.18 (0.56); middle third -2.73 (0.90) /
      -2.54 (0.79); last third -4.08 (0.45) / -3.06 (0.33). Reading: positions the narrow beam would drop but the wide beam keeps alive finish
      2.65 moves shorter than the average position the narrow beam keeps, and as short as the long-lived positions it keeps; the low-ranked
      positions that are not long-lived are worse (+1.23), so the lifetime, not the low rank, marks them. Small (8 boards, 6x6, narrow 100,
      W=16 rollouts by the same net).
   d. A k-step lookahead with v16s (width 8, k = 4-16) as a cheaper label: correlation with the W=128 outcome 0.19 (plain score) ->
      0.15-0.20; no better. Dropped.
   Step 1, early check at 8x8 (GO rule predeclared: build line >= 16 violations per layer, and viol-check "all" / "top, all" mean <= -1.0
   moves with mean + 2 s.e. < 0). TRAINING boards `gen_data boards 8 300 4408000000000` -> `wl_boards_8x8.txt` (seed prefix 44, never used;
   300 distinct, no repeats with the 18,214 boards in the 126 other .txt files in train/data (incl. subfolders), train/ext, data; gen_data
   reproduced lay3_boards_8x8.txt first). Build of boards 0-99 (W=4000, v16s, --amp, 8.7 min): "wide beam W=4000 against a narrow cutoff of
   1000: 5,925 recorded layers, 4,869 used (wider than the cutoff, at least 32 layers before the board's last); positions per layer 3978,
   alive >= 32 layers later 204.9, of those ranked below the cutoff (violations) 56.1 (27.4%); records with all 32 violations: 80.4%".
   Rollouts W=128 (v16s) of 300 records x 32 (97 boards): 9,600 / 9,600 solved, outcome mean 243.2 moves, sd within a record 6.42, 19.0 min.
   viol-check (short-lived = alive <= 7):
   | Group | positions | outcome - record mean |
   |---|---|---|
   | violations | 2,238 | -1.85 |
   | top, short-lived | 1,672 | +1.02 |
   | top, all | 4,819 | +0.13 |
   | top, long-lived | 692 | -1.84 |
   | below, not long-lived | 2,543 | +1.37 |
   | Violations minus, same record | records | mean | s.e. | share < 0 |
   |---|---|---|---|---|
   | all vs top, short-lived | 296 | -2.88 | 0.26 | 0.753 |
   | all vs top, all | 296 | -2.11 | 0.19 | 0.767 |
   | first third vs top, short-lived | 60 | -2.53 | 0.58 | 0.733 |
   | first third vs top, all | 60 | -1.64 | 0.47 | 0.733 |
   | middle third vs top, short-lived | 77 | -1.76 | 0.61 | 0.623 |
   | middle third vs top, all | 77 | -1.38 | 0.43 | 0.636 |
   | last third vs top, short-lived | 159 | -3.56 | 0.31 | 0.824 |
   | last third vs top, all | 159 | -2.64 | 0.21 | 0.843 |
   GO: 56.1 >= 16 violations per layer; "all" / "top, all" -2.11 <= -1.0 and -2.11 + 2 x 0.19 = -1.73 < 0. The 6x6 pilot (c) held at 8x8
   with W=128 rollouts: violations finish 2.1 moves shorter than the positions the narrow beam keeps, as short as its long-lived ones.
   Step 2, sets. TRAINING boards `gen_data boards 9 300 4409000000000`, `boards 10 300 4410000000000` -> `wl_boards_9x9.txt`,
   `wl_boards_10x10.txt` (same checks: 300 distinct each, no repeats). Timing: 8x8 5.19 s/board (step 1), 20-board builds 9x9 216 s,
   10x10 338 s -> 32.9 s per board over the three sizes; 300 boards each (the maximum) fits 3.5 h. Builds of all 300 boards (2 h 40 min):
   | File | records x 128 | layers recorded / used | violations per layer (share of long-lived) | records with all 32 | lifetimes >= 32 / median | wall |
   |---|---|---|---|---|---|---|
   | wl_8x8 | 14,625 | 17,575 / 14,625 | 55.9 of 205.1 (27.3%) | 80.2% | 30.6% / 12 | 1546 s |
   | wl_9x9 | 21,532 | 25,100 / 21,532 | 52.3 of 193.8 (27.0%) | 76.7% | 30.0% / 11 | 3095 s |
   | wl_10x10 | 30,664 | 34,900 / 30,664 | 46.2 of 171.0 (27.0%) | 67.4% | 28.3% / 10 | 4967 s |
   All 300 boards solved at each size; positions per layer 3981 / 3990 / 3994.
   Step 3, v20a = the exact v16s command (`v16_train.sh v16s`) with only `wl_8x8.npz@0.25 wl_9x9.npz@0.25 wl_10x10.npz@0.25` appended to
   --layers (default gap 2 = 16 layers); args differ from v16s's only in --out and --layers (checked from the checkpoints). 141.7 min (v16s
   119.9). v16s `--eval-only` with v20a's arguments reproduces v16s's own last logged metrics exactly (no metric differs by > 1e-3).
   Losses first -> last: teacher_loss v16s 0.4158 -> 0.2288, v20a 0.4408 -> 0.2438; layers_loss (sum) v16s 2.3315 -> 0.9995, v20a 3.5850 ->
   1.9134; v20a wl_8x8 0.8993 -> 0.5931, wl_9x9 0.9000 -> 0.5797, wl_10x10 0.8965 -> 0.5695; life_8x8 v16s 0.7608 -> 0.3482, v20a 0.7334 ->
   0.3650; life_10x10 0.7724 -> 0.3303 vs 0.7341 -> 0.3623; lay_8x8 0.3213 -> 0.0530 vs 0.3421 -> 0.0608.
   Layer files, layer_pairs held-out / train (layer_top):
   | File | v16s (eval-only, v20a args) | v20a |
   |---|---|---|
   | wl_8x8 | 0.490 / 0.492 (0.217) | 0.657 / 0.706 (0.375) |
   | wl_9x9 | 0.489 / 0.486 (0.215) | 0.659 / 0.715 (0.378) |
   | wl_10x10 | 0.478 / 0.482 (0.212) | 0.683 / 0.719 (0.409) |
   | lay_8x8 | 0.974 / 0.977 (0.641) | 0.972 / 0.974 (0.632) |
   | life_5x5 | 0.864 / 0.877 (0.620) | 0.855 / 0.865 (0.610) |
   | life_6x6 | 0.863 / 0.871 (0.595) | 0.854 / 0.861 (0.584) |
   | life_7x7 | 0.855 / 0.873 (0.556) | 0.849 / 0.862 (0.555) |
   | life_8x8 | 0.812 / 0.847 (0.528) | 0.819 / 0.835 (0.523) |
   | life_9x9 | 0.820 / 0.849 (0.521) | 0.818 / 0.837 (0.506) |
   | life_10x10 | 0.831 / 0.855 (0.519) | 0.822 / 0.832 (0.496) |
   v16s is below 0.5 on the wl files by construction (they are built from pairs it orders wrongly). v20a's held-out wl agreement rose
   steadily (8x8 0.526 at 2k steps, 0.608 at 10k, 0.657 at 30k; 10x10 0.572, 0.637, 0.683) with train 0.04-0.05 above held-out: learned,
   not memorised (14.6k-30.7k records, random 32 of 128 positions). Teacher agreement, grand / child pairs (v16s -> v20a): 4x4 0.918 /
   0.936 -> 0.916 / 0.928; 5x5 dca 0.885 / 0.919 -> 0.883 / 0.919; 6x6 dca 0.915 / 0.930 -> 0.913 / 0.925; 7x7 dca 0.898 / 0.896 -> 0.904 /
   0.898; 6x6 op2 0.907 / 0.921 -> 0.901 / 0.913; 7x7 op2 0.876 / 0.896 -> 0.884 / 0.896; 6x6 op3 0.910 / 0.924 -> 0.911 / 0.923; 7x7 op3
   0.874 / 0.892 -> 0.880 / 0.897; 8x8 dca (Daanbe) 0.927 / 0.935 -> 0.923 / 0.927; 8x8 op 0.928 / 0.892 -> 0.922 / 0.895; 8x8 op2 0.913 /
   0.919 -> 0.914 / 0.907; 10x10 (ensemble) 0.825 / 0.825 -> 0.802 / 0.802.
   Step 4, gate (`v20_dev.py pilot --arms v20a`, = v18's pilot rule: pooled 8-10 <= -0.40%, shorter at >= 2 sizes, no size above +0.50%,
   time <= 1.10x; boards `gen_data boards N 60 42*10^11 + N*10^9`, beam `--amp --blend 0 --W 1000 --K 12 --retry 0`; 18.0 min). Every run
   60/60 solved and verified by the runner, and again by separate code here (`v20_replay.py`: 360 / 360 valid, means match).
   | Run | 8x8: mean, moves/MD, median ratio, s/board | 9x9 | 10x10 |
   |---|---|---|---|
   | v16s | 430.07, 1.3105, 1.3105, 1.443 | 620.10, 1.3116, 1.3047, 2.887 | 864.62, 1.3274, 1.3270, 4.535 |
   | v20a | 430.70, 1.3124, 1.3083, 1.432 | 619.17, 1.3097, 1.3107, 2.882 | 858.58, 1.3181, 1.3188, 4.509 |
   Printed: "v20a vs v16s W=1000 8x8: +0.147%, short/equal/long 29/4/27"; "9x9: -0.151%, short/equal/long 30/2/28"; "10x10: -0.698%,
   short/equal/long 38/4/18"; "8-10 pooled -0.331% (95% paired bootstrap -0.583 to -0.064%), time 0.995x"; "No pass. Keep v16s."
   (pooled -0.331% misses -0.40%; the other conditions hold). The full stage did not run.
   Elapsed: tests 4 min, step 1 28 min, timing 10 min, builds 2 h 40 min, training + eval 2 h 23 min, pilot 18 min; about 6 h 5 min in all.
   Takeaway: the first layer-set change since v15a that points the right way: v20a is shorter pooled at 8-10 (-0.33%, the bootstrap
   interval below zero, -0.70% at 10x10 with 38 of 60 boards shorter) at equal time, and its wl agreement generalises (held-out 0.66-0.68
   vs 0.48-0.49) instead of being memorised, at a small cost to agreement with the teachers (largest at 10x10, 0.825 -> 0.802) and the old
   life files. But it misses the predeclared pilot threshold, 8x8 is +0.15% and a single size moves by up to 0.5% from noise, so by the
   rule v16s stays and nothing is claimed. Untested: one seed; weight 0.25 only; W=4000 / narrow 1000 / long 32 only; 5x5-7x7 have no wl
   file; larger sets or a second round (violations of v20a's own beam). Dev boards only; nothing here was used for selection beyond the
   predeclared gate.
22. v19: fresh rollout comparisons, bounded last-block update (designed by GPT-6.3 Astra via Codex) (Dec 13 2026; design, code and tests
   at 7ae4c35, PR #3, merged --no-ff as b71a53c; one change by Claude's review, 89da920 "v19_dev.py: larger time guard": the runner's
   wall-clock guard 85 / 505 min -> 120 / 600 min, nothing else; test_v19.py (with gen_data) and the nine other test files passed first,
   "all passed" each; dev boards only, fresh ones generated by the runner; files `train/data/v19/` (pilot.log, pilot/ boards, out_N.npz,
   CSVs), `train/models/v19_pilot.pt`, local). Design: [train/V19_DESIGN.md](train/V19_DESIGN.md). From v16s's own W=1000 beam on fresh
   training starts at 8x8-10x10 (seeds 35*10^11 + N*10^9 + id; 100 per size in the pilot, ids % 10 == 1 held out), 8 positions from each of
   8 depths per start, each restarted at W=32 (v16s); fine-tune only the last residual block and the 1x1 head (18,529 of 151,489 parameters,
   stem and blocks 1-7 frozen) on pairs with t_j - t_i >= 8 / 14 / 28 (loss softplus(-z) + 0.25 z on the score change z), plus 0.04 x an
   anchor MSE that keeps score differences on the life_5x5-10x10 records; Adam 1e-5, 4 passes (540 steps); then the largest fraction of the
   update (1, 1/2, ...) whose pair-margin RMS change is <= 25% on each training set. Predeclared gates as v18's (pilot: pooled 8-10 <=
   -0.40%, shorter at >= 2 sizes, no size above +0.50%, time <= 1.10x; full only after a pass).
   Collection (38.9 min: 8x8 7.6, 9x9 12.4, 10x10 18.9): source searches 100/100 verified at each size; out_8: 100 starts, 800 records,
   6400/6400 rollouts verified; out_9: 6397/6400; out_10: 6381/6400 (failed attempts are NaN and never vote, by design).
   Update (about 1 min): "step 270: batch preference 0.69357, anchor MSE 0.00024"; "step 540: batch preference 0.69316, anchor MSE
   0.00045" (ln 2 = 0.69315 is the loss at no change). Backoff: fraction 1 kept; relative RMS life5 0.0051, life6 0.0059, life7 0.0057, life8
   0.0077, life9 0.0077, life10 0.0076, out8 0.0112, out9 0.0132, out10 0.0146 (limit 0.25).
   Agreement (v18's start-balanced; diagnostics only), train / held:
   | Net | 8x8 (10,165 / 1,168 pairs) | 9x9 (8,361 / 1,000) | 10x10 (5,864 / 575) |
   |---|---|---|---|
   | v16s | 0.5316 / 0.5576 | 0.5210 / 0.5243 | 0.5094 / 0.5310 |
   | v19_pilot | 0.5324 / 0.5584 | 0.5224 / 0.5210 | 0.5083 / 0.5298 |
   Pilot search (boards `gen_data boards N 60 36*10^11 + N*10^9`, `--amp --blend 0 --W 1000 --K 12 --retry 0`, 18.8 min): every run 60/60
   solved and verified by the runner, and again by separate code here (`v19_replay.py`: 360 / 360 valid, means match).
   | Run | 8x8: mean, moves/MD, median ratio, s/board | 9x9 | 10x10 |
   |---|---|---|---|
   | v16s | 434.05, 1.3180, 1.3137, 1.469 | 620.28, 1.3187, 1.3126, 2.860 | 864.23, 1.3262, 1.3270, 4.508 |
   | v19_pilot | 433.62, 1.3167, 1.3086, 1.464 | 620.15, 1.3184, 1.3135, 2.864 | 864.63, 1.3268, 1.3279, 4.504 |
   Printed: "v19_pilot vs v16s W=1000 8x8: -0.100%, short/equal/long 9/44/7"; "9x9: -0.021%, short/equal/long 9/42/9"; "10x10: +0.046%,
   short/equal/long 18/25/17"; "8-10 pooled -0.009% (95% paired bootstrap -0.151 to +0.145%), time 0.999x"; "No pass. Keep v16s." (exit 1,
   pass.json left "{}"). The full stage did not run.
   Elapsed: tests 3 min, pilot 58.3 min (collection 38.9, update and diagnostics about 1, search 18.8).
   Takeaway: the update barely moved v16s: the preference loss stayed at ln 2 (0.69357 -> 0.69316), margins changed by 0.5-1.5% RMS (the
   backoff limit is 25%, so fraction 1 was kept untouched), agreement moved by at most 0.003, and search is identical within noise (-0.009%
   pooled; 111 of 180 boards gave the same length). As the design warned ("flat scores with tiny drift could mean the update was too
   small"), this pilot tests an update too small to matter more than whether fresh rollouts can teach the last block: at Adam 1e-5 for 540
   steps it used at most 1/17 of the drift limit (largest 0.0146 of 0.25). The W=32 outcome pairs again agree with v16s only 0.51-0.56. v16s stays. One update;
   dev boards only; nothing here was used for selection beyond the predeclared gate.
23. v22: violation dose, updates of v16s against a matched control (Dec 13-14 2026; designed by Claude (Fable 5.2) in the claude.ai chat;
   code and tests at 557d9c3 "v22_ft.py (update from a checkpoint), v22_dev.py (gate with controls)"; all eleven test files passed first,
   "all passed" each; dev boards only, fresh ones generated by the runner (seed prefixes 49 pilot, 50 full); files `train/data/v22/`
   (tests, train_report.txt, pilot.log, full.log, pilot/ and full/ boards and CSVs), `train/models/v22c0.pt`, `v22f1.pt`, `v22f2.pt`,
   `v22f4.pt`, scripts `train/data/v22_train.sh`, `v22_report.py`, `v22_replay.py`, `v22_replay_full.py`, local). ("v21" is GPT-6.3
   Astra's parallel design on branch codex/v21-design, not part of this item.)
   Idea: item 21 trained a new net from scratch with the violation sets at weight 0.25 and got -0.33% (60 boards per size), short of the
   gate, with one training seed on each side, so the data and the luck of a training run could not be separated. Here every net is a
   SHORT UPDATE OF v16s ITSELF with the full v16s recipe (same losses and data, 4,000 steps, lr 2e-4 with train.py's warm-up and cosine
   decay to 0), and the arms differ only in the weight of the three wl files: 0 (control v22c0), 0.25 (v22f1), 1 (v22f2), 4 (v22f4). A
   file at weight 0 is still drawn and scored, so all four runs see the same random batches: an arm differs from the control only by
   the violation loss.
   Claude's sandbox findings (CPU, from files staged off this PC):
   a. Violations are specific to the net that made them. On wlo_8x8 (item 21's 300 rolled-out records of v16s's W=4000 beam) a net orders
      "violation better than a top-1000 short-lived position" on held-out boards: v16s 0.002 (by construction), v15a 0.541 (never saw a
      wl file), v20a 0.625; top long-lived vs top short-lived, for scale: v16s 0.795, v15a 0.817, v20a 0.835. So v20a's wl agreement of
      0.66 should be read against roughly 0.5-0.55 for any other net, not against v16s's 0.49. Correlation of the score with the real
      W=128 outcome within a record, held-out boards: v16s 0.065, v15a 0.204, v20a 0.200.
   b. Own-beam share: the share of long-lived positions below the cutoff does not move: 8x8 W=4000 / 1000 v16s 27.1%, v20a 27.1% (job
      007, table below); 6x6 W=400 / 100, 24 boards, CPU: v16s 30.7%, v20a 30.4%. Every net misranks about as many of ITS OWN long-lived
      lines; the share measures a net's agreement with its own later judgement, not quality.
   c. Averaging our current nets is no better a judge: on roc128_8x8 (item 19's 300 lay3 records with W=128 outcomes) the correlation
      with the outcome is v12b 0.194, v15a 0.182, v16s 0.191, v20a 0.217; the mean of v15a + v16s + v20a 0.200, of four nets 0.202 (the
      nets agree with each other at 0.87-0.93). No ensemble-teacher gain to distil; idea dropped.
   d. A short update works, on proxies: v16s updated on wl_8x8 ALONE (no other loss; 240 steps of 32 records x 32, lr 2e-4, 2 min of
      CPU): wl held-out / train layer_pairs 0.494 / 0.493 -> 0.591 / 0.606; correlation with the real outcome on the unrelated roc128
      records (first 120) 0.157 -> 0.197 (v20a there: 0.185); agreement with Daanbe's values on them 0.440 -> 0.457 (not hurt); on wlo
      held-out boards 0.065 -> 0.176. lr 5e-5: 0.570 / 0.577, 0.194, 0.468. 300 steps at lr 3e-4: 0.607 / 0.633, 0.202, 0.453.
   Job 007 (Dec 13, before this item): each net's OWN W=4000 beam against a narrow cutoff of 1000 (long 32), fresh boards (seed prefix 48:
   `gen_data boards 8 100 4808000000000`, `boards 10 40 4810000000000`; distinct, no repeats), every board solved:
   | Net, size | alive >= 32 per layer | violations per layer (share) | records with all 32 | lifetime median | wall |
   |---|---|---|---|---|---|
   | v16s 8x8 | 206.2 | 55.9 (27.1%) | 80.2% | 12 | 518 s |
   | v20a 8x8 | 202.6 | 55.0 (27.1%) | 80.9% | 11 | 512 s |
   | v15a 8x8 | 228.5 | 63.7 (27.9%) | 84.2% | 13 | 1177 s |
   | v16s 10x10 | 172.8 | 46.3 (26.8%) | 68.4% | 10 | 667 s |
   | v20a 10x10 | 177.2 | 47.2 (26.6%) | 71.2% | 10 | 671 s |
   Step 1, four updates (`v22_ft.py --init train/models/v16s.pt` + the exact v16s arguments, then `--steps 4000 --lr 2e-4`, no --keep-all,
   wl_8x8 / 9x9 / 10x10.npz@D appended to --layers; each log shows "init: weights of train/models/v16s.pt (sha256 9b71d4801120f555)"
   once the data is loaded; 18.8-18.9 min each). v16s = `train.py --eval-only train/models/v16s.pt` with v22f1's arguments.
   Teacher files, grand / child pairs:
   | File | v16s | v22c0 (D 0) | v22f1 (0.25) | v22f2 (1) | v22f4 (4) |
   |---|---|---|---|---|---|
   | exact_4x4 | 0.918 / 0.936 | 0.916 / 0.935 | 0.920 / 0.935 | 0.917 / 0.933 | 0.913 / 0.929 |
   | dca_5x5 | 0.885 / 0.919 | 0.886 / 0.918 | 0.885 / 0.919 | 0.887 / 0.919 | 0.885 / 0.914 |
   | dca_6x6 | 0.915 / 0.930 | 0.916 / 0.932 | 0.913 / 0.928 | 0.908 / 0.923 | 0.900 / 0.915 |
   | dca_7x7 | 0.898 / 0.896 | 0.898 / 0.896 | 0.892 / 0.892 | 0.881 / 0.886 | 0.871 / 0.877 |
   | op2_6x6 | 0.907 / 0.921 | 0.909 / 0.922 | 0.909 / 0.924 | 0.905 / 0.920 | 0.898 / 0.917 |
   | op2_7x7 | 0.876 / 0.896 | 0.876 / 0.897 | 0.873 / 0.892 | 0.863 / 0.881 | 0.852 / 0.869 |
   | op3_6x6 | 0.910 / 0.924 | 0.909 / 0.923 | 0.910 / 0.920 | 0.906 / 0.918 | 0.899 / 0.916 |
   | op3_7x7 | 0.874 / 0.892 | 0.874 / 0.894 | 0.865 / 0.887 | 0.852 / 0.879 | 0.841 / 0.871 |
   | dca_8x8 (Daanbe) | 0.927 / 0.935 | 0.926 / 0.935 | 0.924 / 0.934 | 0.918 / 0.927 | 0.909 / 0.919 |
   | op_8x8 | 0.928 / 0.892 | 0.929 / 0.894 | 0.927 / 0.892 | 0.921 / 0.886 | 0.915 / 0.877 |
   | op2_8x8 | 0.913 / 0.919 | 0.914 / 0.917 | 0.913 / 0.918 | 0.910 / 0.915 | 0.907 / 0.911 |
   | 10x10 (ensemble) | 0.825 / 0.825 | 0.827 / 0.827 | 0.818 / 0.823 | 0.799 / 0.808 | 0.790 / 0.796 |
   Layer files, layer_pairs held-out / train:
   | File | v16s | v22c0 | v22f1 | v22f2 | v22f4 |
   |---|---|---|---|---|---|
   | lay_8x8 | 0.974 / 0.977 | 0.974 / 0.977 | 0.973 / 0.976 | 0.972 / 0.973 | 0.969 / 0.969 |
   | life_5x5 | 0.864 / 0.877 | 0.865 / 0.877 | 0.865 / 0.876 | 0.861 / 0.870 | 0.853 / 0.862 |
   | life_6x6 | 0.863 / 0.871 | 0.864 / 0.872 | 0.865 / 0.871 | 0.860 / 0.865 | 0.851 / 0.855 |
   | life_7x7 | 0.855 / 0.873 | 0.855 / 0.873 | 0.857 / 0.872 | 0.852 / 0.864 | 0.843 / 0.853 |
   | life_8x8 | 0.812 / 0.847 | 0.813 / 0.848 | 0.821 / 0.847 | 0.816 / 0.835 | 0.808 / 0.821 |
   | life_9x9 | 0.820 / 0.849 | 0.821 / 0.850 | 0.821 / 0.844 | 0.813 / 0.830 | 0.802 / 0.816 |
   | life_10x10 | 0.831 / 0.855 | 0.832 / 0.856 | 0.827 / 0.847 | 0.817 / 0.832 | 0.806 / 0.818 |
   | wl_8x8 | 0.490 / 0.492 | 0.499 / 0.501 | 0.567 / 0.597 | 0.608 / 0.645 | 0.624 / 0.663 |
   | wl_9x9 | 0.489 / 0.486 | 0.497 / 0.495 | 0.589 / 0.613 | 0.623 / 0.657 | 0.634 / 0.670 |
   | wl_10x10 | 0.478 / 0.482 | 0.486 / 0.489 | 0.617 / 0.632 | 0.653 / 0.673 | 0.663 / 0.684 |
   Losses, step 2000 -> 4000: teacher_loss v22c0 0.2292 -> 0.2268, f1 0.2389 -> 0.2392, f2 0.2543 -> 0.2613, f4 0.2692 -> 0.2854 (v16s ended
   its own training at 0.2288). wl_8x8 / 9x9 / 10x10: c0 0.9473 -> 0.9394 / 0.9325 -> 0.9215 / 0.9438 -> 0.9315; f1 0.7899 -> 0.7361 /
   0.7631 -> 0.7096 / 0.7430 -> 0.6860; f2 0.7318 -> 0.6587 / 0.7127 -> 0.6420 / 0.6966 -> 0.6241; f4 0.7122 -> 0.6301 / 0.6986 -> 0.6203 /
   0.6860 -> 0.6069. life_8x8: c0 0.3576 -> 0.3493, f1 0.3552 -> 0.3511, f2 0.3730 -> 0.3744, f4 0.3912 -> 0.3998; life_10x10: c0 0.3376 ->
   0.3312, f1 0.3484 -> 0.3467, f2 0.3724 -> 0.3750, f4 0.3928 -> 0.4005; lay_8x8: c0 0.0550 -> 0.0533, f1 0.0570 -> 0.0564, f2 0.0634 ->
   0.0649, f4 0.0711 -> 0.0761 (all in `train/data/v22/train_report.txt`).
   Predeclared checks: (i) the update itself is harmless: v22c0's lowest differences from v16s are -0.0013 (exact_4x4 grand), -0.0012
   (op3_6x6 grand), -0.0009 (dca_8x8 grand), none below -0.015: PASS. (ii) the violation loss is learned (some arm >= 0.58 held-out on all
   three wl files): f1 0.567 / 0.589 / 0.617 no, f2 0.608 / 0.623 / 0.653 yes, f4 0.624 / 0.634 / 0.663 yes: PASS.
   Step 2, pilot (`v22_dev.py pilot --arms v22f1,v22f2,v22f4 --also v22c0,v20a --control v22c0`; v18's pilot rule: pooled 8-10 <= -0.40%,
   shorter at >= 2 sizes, no size above +0.50%, time <= 1.10x; 100 boards per size at 8x8-10x10, `--amp --blend 0 --W 1000 --K 12 --retry
   0`; 83.7 min). Every run 100/100 solved and verified by the runner, and again by separate code here (`v22_replay.py`: 1800 / 1800 valid,
   means match).
   | Run | 8x8: mean, moves/MD, median ratio, s/board | 9x9 | 10x10 |
   |---|---|---|---|
   | v16s | 430.42, 1.3178, 1.3180, 1.368 | 618.50, 1.3143, 1.3156, 2.670 | 861.55, 1.3284, 1.3295, 4.233 |
   | v22c0 | 429.38, 1.3146, 1.3143, 1.365 | 618.92, 1.3152, 1.3114, 2.658 | 861.47, 1.3283, 1.3243, 4.244 |
   | v22f1 | 428.66, 1.3124, 1.3126, 1.364 | 615.98, 1.3089, 1.3074, 2.660 | 851.39, 1.3127, 1.3118, 4.253 |
   | v22f2 | 428.50, 1.3119, 1.3089, 1.359 | 615.60, 1.3081, 1.3040, 2.659 | 849.19, 1.3093, 1.3058, 4.251 |
   | v22f4 | 429.24, 1.3142, 1.3131, 1.357 | 614.74, 1.3063, 1.3047, 2.657 | 851.47, 1.3128, 1.3062, 4.282 |
   | v20a | 428.68, 1.3125, 1.3096, 1.365 | 616.10, 1.3092, 1.3076, 2.675 | 851.33, 1.3126, 1.3097, 4.241 |
   Printed (vs v16s, W=1000; short/equal/long):
   | Arm | 8x8 | 9x9 | 10x10 | 8-10 pooled (95% paired bootstrap) | time | vs v22c0 (control), pooled (95%) |
   |---|---|---|---|---|---|---|
   | v22f1 | -0.409%, 53/17/30 | -0.407%, 60/11/29 | -1.179%, 72/5/23 | -0.756% (-0.951 to -0.565%) | 1.001x | -0.719% (-0.917 to -0.521%) |
   | v22f2 | -0.446%, 59/11/30 | -0.469%, 61/9/30 | -1.435%, 78/2/20 | -0.899% (-1.090 to -0.710%) | 1.000x | -0.863% (-1.028 to -0.700%) |
   | v22f4 | -0.274%, 55/7/38 | -0.608%, 65/6/29 | -1.170%, 75/5/20 | -0.786% (-0.985 to -0.582%) | 1.003x | -0.750% (-0.953 to -0.543%) |
   | v22c0 (report only) | -0.242%, 42/30/28 | +0.068%, 43/19/38 | -0.009%, 49/8/43 | -0.037% (-0.193 to +0.121%) | 1.000x | |
   | v20a (report only) | -0.404%, 55/15/30 | -0.388%, 57/13/30 | -1.186%, 71/5/24 | -0.752% (-0.927 to -0.572%) | 1.001x | |
   "pilot pass: v22f2" (all three arms qualified; v22f2 has the lowest pooled change).
   Step 3, full (`v22_dev.py full --arms v22f1,v22f2,v22f4 --also v22c0 --control v22c0`; the pilot's winner unchanged (checkpoint hashes
   checked), 120 other fresh boards per size at 5x5-10x10, W=1000, and W=2500 at 8x8-10x10; v18's full rule: W=1000 pooled 8-10 <= -0.65%,
   interval strictly below zero, >= 2 of 8-10 at <= -0.50%, no size above +0.50%, time <= 1.05x; W=2500 pooled <= -0.30%, no size above
   +0.50%, time <= 1.05x; 181.2 min). Every run 120/120 solved and verified by the runner, and again by separate code here
   (`v22_replay_full.py`: 3240 / 3240 valid, means match).
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v16s W=1000 | 103.28, 1.3543, 0.201 | 179.27, 1.3225, 0.370 | 286.80, 1.3276, 0.791 | 435.71, 1.3126, 1.427 | 618.87, 1.3098, 2.762 | 867.69, 1.3290, 4.386 |
   | v22f2 W=1000 | 103.26, 1.3541, 0.201 | 179.17, 1.3218, 0.371 | 285.42, 1.3212, 0.792 | 433.31, 1.3054, 1.422 | 615.43, 1.3026, 2.749 | 855.12, 1.3098, 4.394 |
   | v22c0 W=1000 | 103.28, 1.3543, 0.199 | 179.17, 1.3218, 0.369 | 286.72, 1.3272, 0.795 | 435.16, 1.3109, 1.424 | 619.62, 1.3114, 2.744 | 866.86, 1.3278, 4.378 |
   | v16s W=2500 | | | | 432.02, 1.3015, 3.259 | 613.33, 1.2981, 6.429 | 857.42, 1.3133, 10.310 |
   | v22f2 W=2500 | | | | 430.02, 1.2955, 3.231 | 609.77, 1.2906, 6.409 | 847.48, 1.2981, 10.403 |
   | v22c0 W=2500 | | | | 432.07, 1.3017, 3.270 | 611.87, 1.2950, 6.403 | 858.14, 1.3144, 10.391 |
   (mean moves, moves/MD, s/board; medians in `full.log`.) Printed lines (short/equal/long):
   v22f2 vs v16s W=1000: 5x5 -0.016%, 5/111/4; 6x6 -0.056%, 27/70/23; 7x7 -0.482%, 63/22/35; 8x8 -0.551%, 68/16/36; 9x9 -0.555%, 70/11/39;
   10x10 -1.448%, 90/6/24; "8-10 pooled -0.957% (95% paired bootstrap -1.138 to -0.779%), time 0.999x".
   v22f2 vs v16s W=2500: 8x8 -0.463%, 63/25/32; 9x9 -0.582%, 81/7/32; 10x10 -1.160%, 95/8/17; "8-10 pooled -0.815% (95% paired bootstrap
   -0.960 to -0.666%), time 1.002x".
   "v22f2 vs v22c0 (control) W=1000: 8-10 pooled -0.925% (95% paired bootstrap -1.103 to -0.746%)"; "W=2500: 8-10 pooled -0.779% (95%
   paired bootstrap -0.915 to -0.636%)".
   v22c0 vs v16s (report only) W=1000: 5x5 +0.000%, 2/116/2; 6x6 -0.056%, 11/101/8; 7x7 -0.029%, 29/63/28; 8x8 -0.126%, 49/29/42; 9x9 +0.121%,
   42/23/55; 10x10 -0.096%, 54/7/59; "8-10 pooled -0.033% (95% paired bootstrap -0.197 to +0.128%), time 0.997x"; W=2500: 8x8 +0.012%,
   37/44/39; 9x9 -0.239%, 61/22/37; 10x10 +0.084%, 51/11/58; "8-10 pooled -0.037% (95% paired bootstrap -0.167 to +0.091%), time 1.003x".
   "full pass: v22f2".
   Elapsed: tests 4 min, updates and eval 78 min (20:31-21:49), pilot 83.7 min, full 181.2 min; about 5 h 50 min in all (Dec 13 20:27 -
   Dec 14 02:17).
   Result: ADOPT. v22f2 (v16s + 4,000 steps of its own recipe with the three wl files at weight 1) passed the predeclared full gate:
   -0.96% pooled at 8-10 at W=1000 (interval -1.14 to -0.78%, -1.45% at 10x10, 90 of 120 shorter), -0.82% at W=2500, at equal time, and
   -0.93% / -0.78% against the matched control, which is itself level with v16s (-0.03% / -0.04%): the gain is the violation loss, not the
   extra steps. Smaller sizes gain less (7x7 -0.48%; 5x5 and 6x6 flat, where no wl file exists and boards are often solved identically).
   The dose is flat between 0.25 and 4 (pilot pooled -0.76 / -0.90 / -0.79%); higher weights cost teacher and life-file agreement (f4:
   10x10 ensemble 0.825 -> 0.790, life_10x10 0.831 -> 0.806) without more search gain. v20a (item 21, from scratch, weight 0.25) gave
   -0.75% here on 100 boards per size (it gave -0.33% on item 21's 60): item 21's miss was largely the noise of 60 boards. Agreement with
   the 10x10 teacher ensemble falls (0.825 -> 0.799 for f2) while 10x10 search gains the most: that teacher is not the target. Untested:
   one lr / step count (2e-4, 4,000); one seed per arm; W=4000 / narrow 1000 / long 32 only; no 5x5-7x7 wl file; no second round on
   v22f2's own beam (its violations); the browser (web/ still runs v16s, unchanged by this job). Dev boards only; nothing here was used for
   selection beyond the predeclared gates.
24. v21: coarse lifetime bonus on a v20a update, matched seed controls (Dec 14 2026; designed by GPT-6.3 Astra via Codex, branch
   codex/v21-design, PR #4, merged as 512f2af; design and gates in [train/V21_DESIGN.md](train/V21_DESIGN.md), code `train/v21.py`,
   `v21_dev.py`, `v21_test.py`; reviewed by Claude in the claude.ai chat; dev boards only, fresh ones generated by the runner (seed prefix
   45 pilot); files `train/data/v21/` (tests.log, v21_pilot.log, v21_pilot/ boards and CSVs), `train/models/v21_plain.pt`, `v21.pt`,
   independent replay `train/data/v21_replay.py`, local).
   Design: two 4,000-step updates of v20a (seed 210, AdamW lr 1e-4, 500-step warm-up, cosine), both with v20a's full recipe and the wl
   files at 0.25. v21 adds a bonus on the same wl draws: a softplus pair loss for every pair with life >= 32 against life <= 7, weight
   0.125 at 8x8 and 0.25 at 9x9 / 10x10; v21_plain has no bonus (the equal-length continuation control). The pilot asks v21 to pass v18's
   pilot rule against v16s AND be <= -0.10% pooled vs v20a AND strictly shorter pooled than v21_plain; only then a full stage (two scratch
   nets, v21_zero / v21_quarter, and a v21_repeat seed check). Claude's one change (7711ba5): the wall-clock guards in v21_dev.py from
   90 / 510 to 120 / 600 min; no threshold, seed, arm or data change. Tests first: v21_test.py and the eleven other test files "all passed".
   Training (losses at step 2000 -> 4000; train.py reports every 2k steps; 19.1 / 18.4 min):
   v21_plain: loss 0.7484 -> 0.7495, teacher 0.2451 -> 0.2421, layers 1.9235 -> 1.9386, wl_8x8 / 9x9 / 10x10 0.5941 -> 0.5891 / 0.5828 ->
   0.5773 / 0.5727 -> 0.5646. v21: loss (incl. bonus) 0.8919 -> 0.8964, teacher 0.2484 -> 0.2466, layers 1.9137 -> 1.9252, wl 0.5857 ->
   0.5778 / 0.5721 -> 0.5617 / 0.5598 -> 0.5465. wl layer_pairs held-out at 4000: v21_plain 0.658 / 0.662 / 0.685, v21 0.664 / 0.669 /
   0.695. 10x10 ensemble grand pairs 0.799 (plain) vs 0.790 (v21).
   Mechanism diagnostics (v21.py; % of long-vs-short pairs ordered correctly, held-out records, 8x8 / 9x9 / 10x10; rescue = below-cut
   survivor vs top short-lived, protect = the reverse, within = same side):
   | Net | rescue | protect | within top | within below |
   |---|---|---|---|---|
   | v16s | 0.0 / 0.0 / 0.1 | 100.0 / 100.0 / 100.0 | 80.3 / 80.5 / 79.5 | 73.9 / 74.4 / 74.1 |
   | v20a | 54.3 / 55.9 / 62.5 | 92.3 / 90.6 / 89.5 | 81.0 / 78.8 / 79.3 | 75.7 / 75.9 / 77.6 |
   | v21_plain | 54.5 / 56.3 / 63.0 | 92.4 / 90.7 / 89.5 | 81.1 / 78.9 / 79.4 | 75.8 / 76.1 / 77.8 |
   | v21 | 55.8 / 58.0 / 65.0 | 92.1 / 90.3 / 89.2 | 81.2 / 79.0 / 79.8 | 76.1 / 76.5 / 78.4 |
   (train records: v21 rescue 64.5 / 66.5 / 68.7 vs plain 63.1 / 64.5 / 66.5; raw counts in the log.) The bonus does what it says: rescue
   +1.3 to +2.0 points over the plain continuation, protect -0.3, within-side slightly up.
   Pilot (`v21_dev.py pilot`; W=1000, K=12, --amp --blend 0, 60 boards per size, 8x8-10x10). Every run 60/60 solved and verified by the
   runner, and again by separate code here (`v21_replay.py`: 720 / 720 valid, means match).
   | Run | 8x8: mean, moves/MD, median ratio, s/board | 9x9 | 10x10 |
   |---|---|---|---|
   | v16s | 425.38, 1.3100, 1.3093, 1.423 | 622.22, 1.3169, 1.3129, 2.848 | 861.12, 1.3189, 1.3210, 4.463 |
   | v20a | 425.25, 1.3096, 1.3063, 1.410 | 619.02, 1.3101, 1.3108, 2.851 | 854.48, 1.3087, 1.3072, 4.417 |
   | v21_plain | 425.45, 1.3102, 1.3128, 1.409 | 617.98, 1.3079, 1.3050, 2.850 | 854.55, 1.3088, 1.3072, 4.422 |
   | v21 | 425.92, 1.3117, 1.3124, 1.392 | 619.52, 1.3112, 1.3047, 2.860 | 853.98, 1.3080, 1.3041, 4.426 |
   Printed (W=1000; short/equal/long):
   v21 vs v16s: 8x8 +0.125%, 24/7/29; 9x9 -0.434%, 31/6/23; 10x10 -0.828%, 45/3/12; "8-10 pooled -0.487% (95% paired bootstrap -0.723 to
   -0.250%), time 0.994x".
   v20a vs v16s: 8x8 -0.031%, 30/6/24; 9x9 -0.514%, 35/3/22; 10x10 -0.770%, 41/3/16; "8-10 pooled -0.522% (95% paired bootstrap -0.753 to
   -0.290%), time 0.994x".
   v21 vs v20a: 8x8 +0.157%, 18/14/28; 9x9 +0.081%, 29/9/22; 10x10 -0.059%, 30/3/27; "8-10 pooled +0.035% (95% paired bootstrap -0.145 to
   +0.218%), time 1.000x".
   v21 vs v21_plain: 8x8 +0.110%, 18/21/21; 9x9 +0.248%, 21/13/26; 10x10 -0.066%, 31/4/25; "8-10 pooled +0.076% (95% paired bootstrap
   -0.100 to +0.261%), time 1.000x".
   "No pass. Keep v16s." (exit 1, by design). The v16s part of the rule passed (-0.49% <= -0.40, shorter at 9x9 and 10x10, no size above
   +0.50%, 0.994x); both incremental conditions failed (vs v20a +0.04%, needed <= -0.10%; vs v21_plain +0.08%, needed < 0). The full
   stage did not run.
   Elapsed: tests about 5 min, pilot 73.7 min (02:23-03:37), of which the two trainings 37.6 min.
   Result: NO PASS. The bonus moves the pairs it targets (rescue +1.3 to +2.0 points) but not the search: v21 is level with its own
   parent and with an equally long plain continuation, so all of v21's -0.49% vs v16s is v20a's. Fresh-board check for item 21: v20a vs
   v16s -0.52% (interval -0.75 to -0.29%), the third estimate after -0.33% (item 21, 60 boards) and -0.75% (item 23, 100 boards); the
   direction is real. Comparison with item 23: there, raising the weight of the wl files on a v16s update (v22f2, weight 1) gave -0.90%
   in its pilot and -0.96% in its full gate against a flat matched control; here, sharpening the same signal on a net that already
   learned it at 0.25 gives nothing beyond more steps, so the dose of the violation sets mattered and this finer long-vs-short bonus did
   not (different board sets, so the two items' percentages are not paired). The seed question (v21_zero vs v21_quarter) stays open: it
   was only to run after a pilot pass. v22f2 remains the best net; nothing here was used for selection beyond the predeclared gates.
25. Browser solver: v22f2 (Dec 14 2026; job 010 part A; `web/` with only `model.onnx` changed: v22f2 (item 23) instead of v16s,
   same 32-channel shape; no training or selection; no publishing). Export: `python web/export_onnx.py train/models/v22f2.pt
   web/model_v22f2.onnx`, kept as `web/model.onnx` (614 KB, sha256 4891f93a...). Largest |ONNX - PyTorch| over 64 random boards:
   7.6e-6 / 7.6e-6 / 1.5e-5 / 6.1e-5 / 1.2e-4 / 2.4e-4 at 3x3 / 4x4 / 5x5 / 8x8 / 10x10 / 13x13 (limit 0.01). Measured as in item 18
   (item 16's Playwright driver, headed Chrome 159, `python -m http.server`, `--use-adapter-luid=0,90035`, the page showed "amd
   rdna-4"; RX 9070 XT only, no iGPU run this time): v16s first (current `model.onnx`), then v22f2 copied over it. Boards
   `train/data/scramble_9x9.txt` (MD 366) and `scramble_6x6.txt` (MD 150). Files `train/data/web25/` (driver, runs, logs; local).
   | board | W | net | moves | moves/MD | time | estimate | net time | layers | calls |
   |---|---|---|---|---|---|---|---|---|---|
   | 9x9 | 100 | v16s | 514 | 1.404 | 5.7 s | 5.8 s | 5.4 s | 513 | 494 x 384 (10.4 ms) |
   | 9x9 | 100 | v22f2 | 510 | 1.393 | 5.6 s | 5.9 s | 5.3 s | 509 | 463 x 384 (10.3 ms), 42 x 256 |
   | 9x9 | 1000 | v16s | 498 | 1.361 | 30.7 s | 30.1 s | 27.2 s | 497 | 614 x 1408 (26.6 ms), 362 x 1536 (28.0 ms) |
   | 9x9 | 1000 | v22f2 | 492 | 1.344 | 29.2 s | 28.9 s | 25.7 s | 491 | 624 x 1408 (25.4 ms), 327 x 1536 (27.0 ms) |
   | 6x6 | 1000 | v16s | 204 | 1.360 | 6.5 s | 6.2 s | 5.6 s | 203 | 196 x 2432-2688 (27-29 ms) |
   | 6x6 | 1000 | v22f2 | 202 | 1.347 | 6.4 s | 6.1 s | 5.6 s | 201 | 194 x 2432-2688 (27-28 ms) |
   Every solution replayed: the page's own check, and again outside it (item 18's `replay.py`): 6 solutions, 0 bad. The v16s reruns
   repeat item 18 exactly in moves (514 / 498 / 204) and within 0.3 s in time. `node --test web/test_solver.mjs`: 18 pass, 1 todo,
   0 fail (as before). Same speed as v16s (time per call equal within 5%; the estimate before solving is now within 5% of the actual
   time, item 18's v16s run was 4-14% under). One board per size, so the shorter solutions (-4 / -6 / -2 moves) only illustrate
   item 23's dev-board result (v22f2 -0.96% vs v16s at 8x8-10x10, W=1000).
26. Report-only evaluation of v22f2 (Dec 14 2026; job 010 part C; no training, selection or code changes; code at 6849c29; files
   `train/data/final26_*`; runner `train/data/final26_run.sh` (item 15's `final15_run.sh` with `v22f2.pt` in place of `v15a.pt`,
   without the Daanbe runs), report `final26_report.py` (item 15's `final15_report.py` with v22f2 and a v15a comparison), local).
   Same held-out sets as items 7 and 15: ALL boards of the DeepCubeA test splits (5x5-8x8) and `report_10x10.txt`. Runs, one at a
   time, all `--blend 0`, default retry, `--amp`: v22f2 `--W 4000` on the 5x5-8x8 test splits and report_10x10, `--W 16000` on the
   8x8 test split. Rule set before the runs: run each once, keep every result, choose nothing from them (item 15's projection rule
   concerned only Daanbe W=4000, which is not rerun: item 15's Daanbe and v15a runs and item 7's runs are reused). Every board solved
   and 0 retried in every run; total wall 7,668 s (03:51-05:59). Every solution (v22f2's, v15a's, Daanbe's net's, item 7's and
   DeepCubeA's published ones) replayed by `final26_report.py` (compare.replay); v15a's numbers replayed again match item 15 exactly.
   Means and moves/MD over boards both sides solved; s/board = beam_gpu wall per board (batched).
   | Size | boards | DeepCubeA published: mean, moves/MD | v22f2 W=4000: solved, mean, moves/MD, s/board | v15a W=4000 (item 15) | DeepCubeA's net in our beam W=4000 (item 7; 8x8: Daanbe's net, W=1000 / W=4000) | baseline W=10000 (item 7) |
   |---|---|---|---|---|---|---|
   | 5x5 | 250 | 101.83, 1.3430 | 250/250, 102.45, 1.3513, 0.48 | 102.40, 1.3506, 1.16 | 101.86, 1.3434, 1.80 | |
   | 6x6 | 262 | 176.60, 1.2982 | 262/262, 178.66, 1.3133, 1.10 | 178.53, 1.3124, 2.71 | 177.26, 1.3030, 4.02 | |
   | 7x7 | 270 | 283.56, 1.3076 | 270/270, 282.38, 1.3022, 2.68 | 284.66, 1.3127, 6.78 | 286.60, 1.3216, 8.26 | |
   | 8x8 | 232 | 425.74, 1.2904 | 232/232, 426.44, 1.2925, 5.07 | 426.57, 1.2929, 11.91 | 232/232, 425.88, 1.2908, 12.60 / 232/232, 421.79, 1.2784, 48.97 | |
   | 10x10 report | 50 | (none) | 50/50, 839.18, 1.2946, 16.43 | 848.58, 1.3091, 38.59 | (no model) | 49/50, 1025.35, 1.5834, 2.58 |
   v22f2 W=16000, 8x8: 232/232, 422.94, 1.2819, 19.56 s/board (v15a W=16000, item 15: 423.03, 1.2822, 46.93). (10x10: v22f2 on the
   baseline's 49 solved boards 838.29, 1.2945.)
   Shorter / equal / longer (change in summed moves):
   | Comparison | 5x5 | 6x6 | 7x7 | 8x8 | 10x10 |
   |---|---|---|---|---|---|
   | v22f2 W=4000 vs DeepCubeA | 0 / 175 / 75 (+0.61%) | 13 / 66 / 183 (+1.17%) | 131 / 51 / 88 (-0.42%) | 85 / 24 / 123 (+0.17%) | |
   | v15a W=4000 vs DeepCubeA (item 15) | 0 / 182 / 68 (+0.57%) | 11 / 71 / 180 (+1.09%) | 75 / 45 / 150 (+0.39%) | 77 / 39 / 116 (+0.20%) | |
   | v22f2 W=4000 vs v15a W=4000 | 9 / 225 / 16 (+0.05%) | 40 / 167 / 55 (+0.07%) | 158 / 57 / 55 (-0.80%) | 97 / 41 / 94 (-0.03%) | 40 / 2 / 8 (-1.11%) |
   | v22f2 W=4000 vs DeepCubeA's net in our beam W=4000 | 0 / 179 / 71 (+0.58%) | 21 / 94 / 147 (+0.79%) | 195 / 31 / 44 (-1.47%) | | |
   | v22f2 W=4000 vs v10 W=4000 (item 7) | | | | | 50 / 0 / 0 (-6.54%) |
   | v22f2 W=4000 vs baseline W=10000 | | | | | 49 / 0 / 0 (-18.24%, 49 boards) |
   | v22f2 W=16000 vs DeepCubeA | | | | 150 / 28 / 54 (-0.66%) | |
   | v15a W=16000 vs DeepCubeA (item 15) | | | | 146 / 34 / 52 (-0.64%) | |
   | v22f2 W=16000 vs v15a W=16000 | | | | 97 / 49 / 86 (-0.02%) | |
   | v22f2 W=16000 vs v22f2 W=4000 | | | | 167 / 41 / 24 (-0.82%) | |
   | v22f2 W=4000 vs Daanbe W=1000 (5.1 vs 12.6 s/board) | | | | 86 / 25 / 121 (+0.13%) | |
   | v22f2 W=16000 vs Daanbe W=1000 | | | | 149 / 24 / 59 (-0.69%) | |
   | v22f2 W=4000 vs Daanbe W=4000 (equal width) | | | | 31 / 22 / 179 (+1.10%) | |
   | v22f2 W=16000 vs Daanbe W=4000 (19.6 vs 49.0 s/board) | | | | 86 / 35 / 111 (+0.27%) | |
   Summary: at equal width v22f2 matches v15a at 5x5, 6x6 and 8x8 (+0.05% / +0.07% / -0.03%, mostly equal boards) and is shorter at
   7x7 (-0.80%, 158 of 270 shorter) and on the 10x10 report set (-1.11%, 40 of 50), at 0.40-0.43x the time per board (32 vs 64
   channels). The 7x7 / 10x10 gains and flat 8x8 differ from item 23's dev-board picture (v22f2 vs v16s, W=1000: 7x7 -0.48%, 8x8
   -0.55%, 10x10 -1.45%), but the comparison here is against v15a (64 channels), not v16s. At 7x7 v22f2 is now 0.42% shorter
   than DeepCubeA's published solutions; at 8x8 W=16000 0.66% shorter (as v15a). Against Daanbe's net in our beam at 8x8: +0.13% at
   0.40x its time (W=4000 vs W=1000) and +0.27% at 0.40x (W=16000 vs W=4000). On the 10x10 report set v22f2 is 18.2% shorter than
   the classical baseline on every board both solved. One seed; v22f2 was selected on dev boards only (item 23). These boards are
   used once per network; nothing is tuned or selected on them.
   Job 010 part B, Hayden's own scrambles (not dev or test boards; nothing chosen from them), v22f2 `--amp --blend 0 --W 16000`,
   every solution replayed (`final26_scr_replay.py`, compare.replay): 9x9 482 moves (1.3169; earlier best 488, v12b W=16000; 44 s);
   10x10 826 / 817 / 856 / 792 / 850 (earlier bests 846 / 819 / 856 / 822 / 858; sum 4,141 vs 4,201, -1.4%; 65 s/board). CSVs in
   `results/` (untracked).
27. v23: second violation round (v22f2's own beam) and the small sizes, against matched controls (Dec 14 2026; job 011; designed by
   Claude (Fable 5.2) in the claude.ai chat; gate `train/v23_dev.py` and `train/test_v23.py` committed unchanged as a3d1e68 before any
   run; dev boards only (DCA test split, Korf-50, report_10x10 untouched); runner scripts `train/data/v23_check.sh`, `v23_sets.sh`,
   `v23_train.sh`, `v23_report.py`, independent replay `train/data/v23_replay.py`; logs and CSVs in `train/data/v23/`; nets
   `train/models/v23c/s/a/d.pt` (local)).
   Idea: item 23 was one step of the old loop "a wide search beats the net that drives it, so teach the net what the wide search
   kept". This takes the second step (violation sets from v22f2's OWN W=4000 beam at 8x8-10x10, `wl2_*`) and widens the first to 5x5-7x7
   (`wls_*`, where v22f2 had none). Four 4,000-step updates of v22f2 see the same random batches and differ only in file weights.
   Claude's sandbox findings before the job (CPU, files staged off this PC; not rerun here):
   a. wlo_8x8 (item 21, 300 records of v16s's W=4000 beam with real W=128 outcomes). Share of pairs where a net ranks a violation above a
      top-1000 short-lived position, held-out / all: v16s 0.002 / 0.000 (by construction), v22c0 0.064 / 0.031, v22f2 0.470 / 0.427,
      v20a 0.625 / 0.614, v15a 0.541 / 0.511. Top long-lived above top short-lived (all): 0.795, 0.796, 0.854, 0.835, 0.817.
      Correlation of score with real outcome within a record (held-out / all): 0.065 / 0.044, 0.066 / 0.044, 0.195 / 0.110,
      0.200 / 0.149, 0.204 / 0.131. Reading: the item-23 update moved v16s's violations from "always below" to "level with" the
      short-lived positions, not above them, and that alone was worth -0.9%; v20a ranks them higher and searches no better, so pushing
      harder on v16s's old mistakes is not the lever; new mistakes are.
   b. roc128_8x8 (item 19), correlation with the real W=128 outcome, all / within one beam: v16s 0.191 / 0.083, v22c0 0.190 / 0.083,
      v20a 0.217 / 0.097, v22f2 0.229 / 0.115, v15a 0.182 / 0.096; Daanbe's net 0.379 / 0.165.
   c. The build flags work at 5x5: 6 boards, v22f2, CPU, W=4000 vs 1000, --long 32: 49 usable layers, 275 of 3,724 positions per layer
      alive 32+ layers later, 76.6 of them below the cutoff (27.9%), 71% of records with all 32 violations.
   Tests first: all thirteen test files "all passed" (`train/data/v23/tests.log`).
   Builds: all `layers.py build ... --model v22f2.pt --amp --blend 0 --W 4000 --teacher life --life 64 --life-scale 8 --every 8 --m 128
   --narrow 1000 --long 32` (item 21's flags). Training boards from `gen_data boards`, seeds 5208/5209/5210000000000 (wl2, 150 each) and
   5305/5306/5307000000000 (wls; 600 / 400 / 300); every file distinct with no repeats against 154-159 other board files. Summary lines:
   wl2_8x8: "8,775 recorded layers, 7,332 used; positions per layer 3979, alive >= 32 layers later 205.1, of those ranked below the
   cutoff (violations) 55.9 (27.2%); records with all 32 violations: 80.9%" / "150 boards (150 solved) -> 7,332 records x 128; teacher
   spread mean 8.0, median 8.0; wall 770s".
   wl2_9x9: 12,275 / 10,682 used; 3989, 192.1, 51.3 (26.7%); 76.6%; 150 solved -> 10,682 records; spread 8.0 / 8.0; wall 1527s.
   wl2_10x10: 17,100 / 15,130 used; 3992, 179.3, 47.1 (26.3%); 70.3%; 150 solved -> 15,130 records; spread 8.0 / 8.0; wall 2495s.
   wls_5x5: 8,600 / 4,853 used; 3736, 274.5, 77.1 (28.1%); 76.6%; 600 solved -> 4,853 records; spread 7.9 / 8.0; wall 296s.
   wls_6x6: 9,925 / 7,052 used; 3894, 239.6, 67.5 (28.2%); 82.9%; 400 solved -> 7,052 records; spread 7.9 / 8.0; wall 451s.
   wls_7x7: 11,700 / 9,263 used; 3958, 215.2, 59.5 (27.6%); 82.4%; 300 solved -> 9,263 records; spread 8.0 / 8.0; wall 827s.
   Lifetimes (cap 64), median: wl2 8x8 / 9x9 / 10x10 11, 11, 10; wls 11, 12, 11 (full lines in `train/data/v23/sets_train.out`).
   Go / no-go on wl2_8x8: `rollout --W 128 --records 300 --sub 32 --seed 0` (9,600 / 9,600 solved, 17.9 min), then `viol-check`.
   Group means (outcome - record mean): violations -1.84 (2,233 positions), top short-lived +1.13 (1,639), top all +0.10 (4,784), top
   long-lived -2.26 (729), below not long-lived +1.40 (2,583). Violations minus another group, same record (mean, s.e., share < 0):
   | records | against | n | mean | s.e. | share < 0 |
   |---|---|---|---|---|---|
   | all | top, short-lived | 284 | -3.33 | 0.25 | 0.799 |
   | all | top, all | 284 | -2.05 | 0.18 | 0.803 |
   | first third | top, short-lived | 50 | -2.15 | 0.67 | 0.680 |
   | first third | top, all | 50 | -1.38 | 0.50 | 0.720 |
   | middle third | top, short-lived | 58 | -3.59 | 0.63 | 0.776 |
   | middle third | top, all | 58 | -2.31 | 0.46 | 0.862 |
   | last third | top, short-lived | 176 | -3.57 | 0.29 | 0.841 |
   | last third | top, all | 176 | -2.16 | 0.21 | 0.807 |
   GO: 55.9 >= 16 violations per layer; "all" / "top, all" -2.05 <= -1.0 and -2.05 + 2 x 0.18 = -1.69 < 0 (v16s's own beam in item 21:
   -2.11, s.e. 0.19). v22f2's own violations are as good in real play as v16s's were.
   Updates: `train/data/v23_train.sh` = v22_train.sh's v22f2 command (v22_ft.py, v16s recipe, --steps 4000 --lr 2e-4) with
   `--init train/models/v22f2.pt` and nine files appended: wl_8/9/10 @A, wl2_8/9/10 @B, wls_5/6/7 @C. v23c A=1 B=0 C=0 (control);
   v23s 1/0/1; v23a 1/1/1; v23d 0.5/0.5/1. Every log starts "init: weights of train/models/v22f2.pt (sha256 4df207b78286f189)".
   Training 25.6 / 23.8 / 23.9 / 23.9 min. Losses 2000 -> 4000 (teacher; layers total; wl_10x10; wl2_10x10; wls_7x7):
   v23c 0.2618 -> 0.2644; 4.476 -> 4.397; 0.613 -> 0.588; 0.805 -> 0.792; 0.815 -> 0.812.
   v23s 0.2828 -> 0.2922; 4.299 -> 4.152; 0.616 -> 0.594; 0.776 -> 0.755; 0.704 -> 0.655.
   v23a 0.2884 -> 0.3008; 4.235 -> 4.058; 0.626 -> 0.606; 0.704 -> 0.650; 0.697 -> 0.650.
   v23d 0.2845 -> 0.2935; 4.234 -> 4.063; 0.633 -> 0.620; 0.716 -> 0.669; 0.690 -> 0.639.
   (Files at weight 0 are still scored, so their losses are reported for every arm.) At step 4000 (`v23_report.py`; v22f2 from
   `train.py --eval-only` with v23a's arguments):
   | File (held-out / train layer_pairs; teacher files grand / child) | v22f2 | v23c | v23s | v23a | v23d |
   |---|---|---|---|---|---|
   | lay_8x8 | 0.972 / 0.973 | 0.971 / 0.973 | 0.970 / 0.971 | 0.969 / 0.969 | 0.970 / 0.970 |
   | life_5x5 | 0.861 / 0.870 | 0.861 / 0.869 | 0.856 / 0.863 | 0.854 / 0.860 | 0.856 / 0.863 |
   | life_6x6 | 0.860 / 0.865 | 0.861 / 0.865 | 0.852 / 0.854 | 0.850 / 0.851 | 0.851 / 0.854 |
   | life_7x7 | 0.852 / 0.864 | 0.852 / 0.863 | 0.844 / 0.854 | 0.842 / 0.850 | 0.844 / 0.853 |
   | life_8x8 | 0.816 / 0.835 | 0.817 / 0.834 | 0.812 / 0.824 | 0.809 / 0.817 | 0.811 / 0.821 |
   | life_9x9 | 0.813 / 0.830 | 0.814 / 0.829 | 0.807 / 0.819 | 0.803 / 0.813 | 0.805 / 0.817 |
   | life_10x10 | 0.817 / 0.832 | 0.818 / 0.829 | 0.812 / 0.821 | 0.802 / 0.811 | 0.806 / 0.816 |
   | wl_8x8 | 0.608 / 0.645 | 0.625 / 0.671 | 0.643 / 0.675 | 0.647 / 0.673 | 0.642 / 0.663 |
   | wl_9x9 | 0.623 / 0.657 | 0.638 / 0.685 | 0.644 / 0.681 | 0.647 / 0.676 | 0.641 / 0.665 |
   | wl_10x10 | 0.653 / 0.673 | 0.668 / 0.699 | 0.666 / 0.690 | 0.663 / 0.683 | 0.655 / 0.673 |
   | wl2_8x8 | 0.494 / 0.486 | 0.517 / 0.509 | 0.563 / 0.555 | 0.588 / 0.625 | 0.587 / 0.613 |
   | wl2_9x9 | 0.488 / 0.487 | 0.510 / 0.512 | 0.551 / 0.549 | 0.589 / 0.628 | 0.585 / 0.615 |
   | wl2_10x10 | 0.482 / 0.485 | 0.512 / 0.516 | 0.538 / 0.544 | 0.583 / 0.630 | 0.578 / 0.616 |
   | wls_5x5 | 0.536 / 0.535 | 0.541 / 0.541 | 0.611 / 0.627 | 0.613 / 0.624 | 0.621 / 0.637 |
   | wls_6x6 | 0.512 / 0.509 | 0.521 / 0.519 | 0.600 / 0.627 | 0.606 / 0.626 | 0.612 / 0.638 |
   | wls_7x7 | 0.494 / 0.494 | 0.510 / 0.509 | 0.594 / 0.625 | 0.604 / 0.628 | 0.607 / 0.639 |
   | exact4 4x4 | 0.917 / 0.933 | 0.917 / 0.934 | 0.913 / 0.931 | 0.913 / 0.934 | 0.913 / 0.931 |
   | dca 5x5 | 0.887 / 0.919 | 0.888 / 0.918 | 0.882 / 0.914 | 0.883 / 0.916 | 0.881 / 0.916 |
   | dca 6x6 | 0.908 / 0.923 | 0.907 / 0.922 | 0.901 / 0.916 | 0.897 / 0.912 | 0.900 / 0.914 |
   | dca 7x7 | 0.881 / 0.886 | 0.879 / 0.886 | 0.871 / 0.872 | 0.873 / 0.871 | 0.873 / 0.870 |
   | op2 6x6 | 0.905 / 0.920 | 0.905 / 0.917 | 0.899 / 0.911 | 0.901 / 0.915 | 0.902 / 0.913 |
   | op2 7x7 | 0.863 / 0.881 | 0.863 / 0.882 | 0.857 / 0.870 | 0.856 / 0.868 | 0.857 / 0.870 |
   | op3 6x6 | 0.906 / 0.918 | 0.903 / 0.918 | 0.891 / 0.911 | 0.890 / 0.911 | 0.890 / 0.912 |
   | op3 7x7 | 0.852 / 0.879 | 0.851 / 0.878 | 0.837 / 0.870 | 0.833 / 0.870 | 0.835 / 0.873 |
   | dca 8x8 | 0.918 / 0.927 | 0.915 / 0.926 | 0.911 / 0.920 | 0.912 / 0.924 | 0.915 / 0.924 |
   | op 8x8 | 0.921 / 0.886 | 0.920 / 0.886 | 0.918 / 0.885 | 0.912 / 0.883 | 0.915 / 0.883 |
   | op2 8x8 | 0.910 / 0.915 | 0.910 / 0.913 | 0.907 / 0.912 | 0.907 / 0.912 | 0.910 / 0.912 |
   | ensemble 10x10 | 0.799 / 0.808 | 0.793 / 0.801 | 0.789 / 0.800 | 0.792 / 0.804 | 0.797 / 0.806 |
   Harmless-update check (v23c - v22f2, 22 older files, held-out layer_pairs and grand_pairs; limit -0.015): lowest -0.0063
   (ensemble 10x10 grand), -0.0031 (op3 6x6), -0.0028 (dca 8x8) -> PASS. The new files are learned (wl2 held-out 0.48-0.49 -> 0.58-0.59
   with B > 0; wls 0.49-0.54 -> 0.59-0.62 with C > 0) at a cost of 0.005-0.015 on the old life and teacher files.
   Pilot (`v23_dev.py pilot`, 100 fresh boards per size, seed prefix 54, W=1000, K=12, --amp --blend 0; 18:00-19:21, 81 min). Every run
   100/100 solved and verified; independent replay (`v23_replay.py pilot`) 3,000 / 3,000 valid, means match. Mean moves:
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v22f2 | 102.27 | 177.35 | 285.82 | 427.19 | 615.60 | 845.27 |
   | v23c | 102.27 | 177.31 | 286.02 | 427.13 | 614.40 | 844.61 |
   | v23s | 102.19 | 176.63 | 284.68 | 426.97 | 615.04 | 843.61 |
   | v23a | 102.19 | 176.57 | 284.30 | 426.35 | 613.98 | 840.85 |
   | v23d | 102.19 | 176.31 | 284.58 | 425.67 | 612.86 | 841.65 |
   Printed, vs v22f2 (5x5 / 6x6 / 7x7 / 8x8 / 9x9 / 10x10 %; mean of sizes (95% paired bootstrap); 8-10 pooled; time):
   v23c: +0.000 / -0.023 / +0.070 / -0.014 / -0.195 / -0.078; -0.040% (-0.129 to +0.047); -0.102% (-0.268 to +0.061); 1.001x; misses.
   v23s: -0.078 / -0.406 / -0.399 / -0.051 / -0.091 / -0.196; -0.204% (-0.308 to -0.102); -0.129% (-0.297 to +0.037); 1.002x; meets.
   v23a: -0.078 / -0.440 / -0.532 / -0.197 / -0.263 / -0.523; -0.339% (-0.453 to -0.227); -0.364% (-0.548 to -0.176); 0.991x; meets.
   v23d: -0.078 / -0.586 / -0.434 / -0.356 / -0.445 / -0.428; -0.388% (-0.493 to -0.281); -0.417% (-0.599 to -0.242); 0.990x; meets.
   Report only: v23s vs v23c: -0.078 / -0.384 / -0.468 / -0.037 / +0.104 / -0.118; -0.164% (-0.265 to -0.055); 8-10 -0.028% (-0.201 to
   +0.148). v23a vs v23c: -0.078 / -0.417 / -0.601 / -0.183 / -0.068 / -0.445; -0.299% (-0.409 to -0.189); 8-10 -0.263% (-0.453 to
   -0.067). v23d vs v23c: -0.078 / -0.564 / -0.503 / -0.342 / -0.251 / -0.350; -0.348% (-0.452 to -0.241); 8-10 -0.316% (-0.497 to
   -0.138). v23a vs v23s: +0.000 / -0.034 / -0.133 / -0.145 / -0.172 / -0.327; -0.135% (-0.226 to -0.042); 8-10 -0.235% (-0.402 to
   -0.060). v23d vs v23a: +0.000 / -0.147 / +0.098 / -0.159 / -0.182 / +0.095; -0.049% (-0.142 to +0.043); 8-10 -0.053% (-0.247 to
   +0.133). "pilot pass: v23d" (lowest mean of the passing arms; v23d and v23a are level with each other).
   Full gate (`v23_dev.py full`, 120 other fresh boards per size, seed prefix 55; 19:21-21:53, 151 min). Every run 120/120 solved and
   verified; independent replay (`v23_replay.py full`) 3,600 / 3,600 valid, means match. Mean moves, moves/MD:
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v22f2 W=1000 | 103.02, 1.3687 | 177.27, 1.3317 | 286.77, 1.3200 | 428.16, 1.3093 | 613.33, 1.3032 | 847.47, 1.3071 |
   | v23c W=1000 | 103.02, 1.3687 | 177.18, 1.3310 | 286.60, 1.3192 | 428.48, 1.3102 | 613.78, 1.3042 | 847.30, 1.3069 |
   | v23d W=1000 | 102.73, 1.3649 | 176.65, 1.3270 | 285.05, 1.3121 | 427.04, 1.3058 | 611.97, 1.3003 | 844.27, 1.3022 |
   | v22f2 W=2500 | 102.62, 1.3634 | 176.18, 1.3235 | 284.57, 1.3099 | 425.14, 1.3000 | 609.17, 1.2944 | 842.07, 1.2988 |
   | v23d W=2500 | 102.43, 1.3609 | 175.70, 1.3199 | 283.63, 1.3056 | 423.68, 1.2955 | 607.08, 1.2899 | 836.68, 1.2905 |
   s/board W=1000 v22f2 / v23d: 0.202 / 0.201, 0.366 / 0.368, 0.797 / 0.795, 1.404 / 1.403, 2.746 / 2.712, 4.343 / 4.283.
   Printed:
   v23d vs v22f2 W=1000: -0.275 (17/101/2) / -0.348 (35/71/14) / -0.599 (62/35/23) / -0.261 (60/19/41) / -0.223 (64/9/47) / -0.378
   (68/6/46); "5-10 mean of sizes -0.347% (95% paired bootstrap -0.441 to -0.255%); 8-10 pooled -0.301% (-0.468 to -0.141%); time 0.990x".
   v23d vs v22f2 W=2500: -0.179 (14/103/3) / -0.274 (33/73/14) / -0.328 (53/36/31) / -0.345 (61/19/40) / -0.342 (70/15/35) / -0.639
   (77/1/42); "5-10 mean of sizes -0.351% (95% paired bootstrap -0.434 to -0.268%); 8-10 pooled -0.476% (-0.621 to -0.334%); time 0.990x".
   "v23d: meets the full rule".
   v23d vs v23c W=1000: -0.275 / -0.301 / -0.541 / -0.335 / -0.296 / -0.358; mean -0.351% (-0.441 to -0.261); 8-10 -0.333% (-0.489 to
   -0.181); 0.988x.
   v23c vs v22f2 W=1000 (report only, cannot pass): +0.000 / -0.047 / -0.058 / +0.074 / +0.073 / -0.020; mean +0.004% (-0.070 to
   +0.078); 8-10 +0.032% (-0.108 to +0.170); 1.002x.
   "full pass: v23d".
   Elapsed: tests 14:11-14:15; go / no-go 14:16-14:47 (31 min); five more builds 14:47-16:20 (93 min); four updates + eval
   16:20-17:59 (99 min); pilot 81 min; full 151 min; total about 7 h 45 min.
   Result: ADOPT v23d (v22f2 + 4,000 steps with wl at 0.5, wl2 at 0.5, wls at 1). Full gate on fresh boards: -0.35% mean of sizes at
   both W=1000 and W=2500, shorter at every size, no slower (0.99x); its matched control v23c (more of the same) is level with v22f2
   (+0.00%), so the gain is the new sets. Answers from the pilot's comparison lines: (1) the small-size sets helped at 5x5-7x7: v23s vs
   v23c -0.08 / -0.38 / -0.47% (mean of all six sizes -0.16%, interval -0.27 to -0.06), mostly at 6x6 and 7x7; they did nothing at
   8x8-10x10 (pooled -0.03%). (2) v22f2's own-beam sets helped at 8x8-10x10: v23a vs v23s -0.15 / -0.17 / -0.33%, pooled -0.24%
   (-0.40 to -0.06). Splitting the dose between old and new wl files (v23d vs v23a) made no clear difference (-0.05%, interval
   -0.14 to +0.04); v23d won the pilot by the lower mean, not by a significant margin. The loop's second step worked about a third
   as well as the first (item 23: -0.96% at 8-10 vs -0.30% / -0.48% here at W=1000 / 2500). Untested: one lr and step count; one
   seed per arm; W=4000 against narrow 1000 only; the very-wide operating point (W=16000) and report sets; web/ and the README were
   not changed (job's instruction).
28. Browser solver: v23d (Dec 14 2026; job 012 part A; `web/` with only `model.onnx` changed: v23d (item 27) instead of v22f2,
   same 32-channel shape; no training or selection; no publishing). Export: `python web/export_onnx.py train/models/v23d.pt
   web/model_v23d.onnx`, kept as `web/model.onnx` (614 KB, sha256 30fbd254...). Largest |ONNX - PyTorch| over 64 random boards:
   7.6e-6 / 1.5e-5 / 1.5e-5 / 6.1e-5 / 6.1e-5 / 2.4e-4 at 3x3 / 4x4 / 5x5 / 8x8 / 10x10 / 13x13 (limit 0.01). Measured exactly as in
   item 25 (headed Chrome 159, RX 9070 XT via `--use-adapter-luid=0,90035`, the page showed "amd rdna-4"): v22f2 first (current
   `model.onnx`), then v23d copied over it. Boards `train/data/scramble_9x9.txt` (MD 366) and `scramble_6x6.txt` (MD 150). Files
   `train/data/web28/` (driver, runs, logs; local).
   | board | W | net | moves | moves/MD | time | estimate | net time | layers | calls |
   |---|---|---|---|---|---|---|---|---|---|
   | 9x9 | 100 | v22f2 | 510 | 1.393 | 5.6 s | 4.6 s | 5.2 s | 509 | 463 x 384 (10.2 ms), 42 x 256 |
   | 9x9 | 100 | v23d | 504 | 1.377 | 5.4 s | 4.3 s | 5.1 s | 503 | 484 x 384 (9.9 ms), 15 x 256 |
   | 9x9 | 1000 | v22f2 | 492 | 1.344 | 31.0 s | 26.7 s | 27.1 s | 491 | 624 x 1408 (27.1 ms), 327 x 1536 (28.1 ms) |
   | 9x9 | 1000 | v23d | 484 | 1.322 | 30.1 s | 24.8 s | 26.5 s | 483 | 684 x 1408 (26.9 ms), 262 x 1536 (28.1 ms) |
   | 6x6 | 1000 | v22f2 | 202 | 1.347 | 6.3 s | 5.1 s | 5.4 s | 201 | 138 x 2560 (27.0 ms), 40 x 2688, 16 x 2432 |
   | 6x6 | 1000 | v23d | 198 | 1.320 | 6.3 s | 6.0 s | 5.4 s | 197 | 149 x 2560 (27.8 ms), 30 x 2432, 11 x 2688 |
   Every solution replayed: the page's own check, and again outside it (`replay.py`): 6 solutions, 0 bad. The v22f2 reruns repeat
   item 25 exactly in moves (510 / 492 / 202) and within 1.8 s in time. `node --test web/test_solver.mjs`: 18 pass, 1 todo, 0 fail.
   Same speed as v22f2 (time per call equal within 3%). The estimates this time were 4-20% under the actual time for both nets (the
   startup bench varies run to run). One board per size, so the shorter solutions (-6 / -8 / -4 moves) only illustrate item 27's
   dev-board result (v23d -0.35% vs v22f2, mean of 5x5-10x10, W=1000 and 2500).
29. Report-only evaluation of v23d (Dec 14-15 2026; job 012 parts B and C; no training, selection or code changes; code at 291647a;
   files `train/data/final29_*`; runner `train/data/final29_run.sh` (item 26's `final26_run.sh` with `v23d.pt` in place of
   `v22f2.pt`), report `final29_report.py` (item 26's with v23d, and v22f2 / v15a comparisons), local). Same held-out sets and
   protocol as items 7, 15 and 26: ALL boards of the DeepCubeA test splits (5x5-8x8) and `report_10x10.txt`; v23d `--amp --blend 0`,
   `--W 4000` on all five, `--W 16000` on the 8x8 test split; run once, every result kept, nothing chosen from them (v23d was
   selected on dev boards only, item 27). Every board solved and 0 retried in every run; total wall 7,677 s for part C (22:04-00:12;
   8,045 s with part B). Every solution (v23d's, v22f2's, v15a's, Daanbe's net's, item 7's and DeepCubeA's published ones) replayed by
   `final29_report.py` (compare.replay); v22f2's and v15a's numbers replayed again match items 26 and 15 exactly.
   | Size | boards | DeepCubeA published: mean, moves/MD | v23d W=4000: solved, mean, moves/MD, s/board | v22f2 W=4000 (item 26) | v15a W=4000 (item 15) |
   |---|---|---|---|---|---|
   | 5x5 | 250 | 101.83, 1.3430 | 250/250, 102.34, 1.3498, 0.50 | 102.45, 1.3513, 0.48 | 102.40, 1.3506, 1.16 |
   | 6x6 | 262 | 176.60, 1.2982 | 262/262, 178.33, 1.3109, 1.11 | 178.66, 1.3133, 1.10 | 178.53, 1.3124, 2.71 |
   | 7x7 | 270 | 283.56, 1.3076 | 270/270, 281.50, 1.2981, 2.70 | 282.38, 1.3022, 2.68 | 284.66, 1.3127, 6.78 |
   | 8x8 | 232 | 425.74, 1.2904 | 232/232, 425.62, 1.2900, 5.06 | 426.44, 1.2925, 5.07 | 426.57, 1.2929, 11.91 |
   | 10x10 report | 50 | (none) | 50/50, 835.10, 1.2883, 16.06 | 839.18, 1.2946, 16.43 | 848.58, 1.3091, 38.59 |
   | 8x8, W=16000 | 232 | 425.74, 1.2904 | 232/232, 422.12, 1.2794, 19.63 | 422.94, 1.2819, 19.56 | 423.03, 1.2822, 46.93 |
   (DeepCubeA's net in our beam, Daanbe's net and the baseline: item 26's table, unchanged. 10x10: v23d on the baseline's 49 solved
   boards 834.33, 1.2884.)
   Shorter / equal / longer (change in summed moves):
   | Comparison | 5x5 | 6x6 | 7x7 | 8x8 | 10x10 |
   |---|---|---|---|---|---|
   | v23d W=4000 vs DeepCubeA | 0 / 190 / 60 (+0.50%) | 14 / 78 / 170 (+0.98%) | 151 / 55 / 64 (-0.73%) | 108 / 30 / 94 (-0.03%) | |
   | v22f2 W=4000 vs DeepCubeA (item 26) | 0 / 175 / 75 (+0.61%) | 13 / 66 / 183 (+1.17%) | 131 / 51 / 88 (-0.42%) | 85 / 24 / 123 (+0.17%) | |
   | v15a W=4000 vs DeepCubeA (item 15) | 0 / 182 / 68 (+0.57%) | 11 / 71 / 180 (+1.09%) | 75 / 45 / 150 (+0.39%) | 77 / 39 / 116 (+0.20%) | |
   | v23d W=4000 vs v22f2 W=4000 | 20 / 224 / 6 (-0.11%) | 62 / 165 / 35 (-0.19%) | 121 / 89 / 60 (-0.31%) | 109 / 47 / 76 (-0.19%) | 25 / 8 / 17 (-0.49%) |
   | v23d W=4000 vs v15a W=4000 | 18 / 221 / 11 (-0.06%) | 58 / 162 / 42 (-0.12%) | 192 / 38 / 40 (-1.11%) | 116 / 36 / 80 (-0.22%) | 40 / 3 / 7 (-1.59%) |
   | v23d W=4000 vs DeepCubeA's net in our beam W=4000 | 0 / 194 / 56 (+0.47%) | 28 / 108 / 126 (+0.60%) | 210 / 24 / 36 (-1.78%) | | |
   | v23d W=4000 vs v10 W=4000 (item 7) | | | | | 50 / 0 / 0 (-7.00%) |
   | v23d W=4000 vs baseline W=10000 | | | | | 49 / 0 / 0 (-18.63%, 49 boards) |
   | v23d W=16000 vs DeepCubeA | | | | 170 / 21 / 41 (-0.85%) | |
   | v23d W=16000 vs v22f2 W=16000 | | | | 111 / 56 / 65 (-0.20%) | |
   | v23d W=16000 vs v15a W=16000 | | | | 104 / 52 / 76 (-0.22%) | |
   | v23d W=16000 vs v23d W=4000 | | | | 166 / 43 / 23 (-0.82%) | |
   | v23d W=4000 vs Daanbe W=1000 (5.1 vs 12.6 s/board) | | | | 107 / 33 / 92 (-0.06%) | |
   | v23d W=16000 vs Daanbe W=1000 | | | | 166 / 26 / 40 (-0.88%) | |
   | v23d W=4000 vs Daanbe W=4000 (equal width) | | | | 43 / 20 / 169 (+0.91%) | |
   | v23d W=16000 vs Daanbe W=4000 (19.6 vs 49.0 s/board) | | | | 88 / 30 / 114 (+0.08%) | |
   Summary: v23d is shorter than v22f2 at every size at equal width and time: -0.11 / -0.19 / -0.31 / -0.19% (5x5-8x8), -0.49% on the
   10x10 report set, -0.20% at 8x8 W=16000, consistent with item 27's dev-board gate (-0.35% mean of sizes). Against DeepCubeA's
   published solutions: +0.50 / +0.98 / -0.73 / -0.03% at W=4000 (8x8 now level), -0.85% at 8x8 W=16000. At 8x8 v23d W=4000 is level
   with Daanbe's net in our beam at W=1000 (-0.06%) at 0.40x its time, and at W=16000 within 0.08% of Daanbe's W=4000 at 0.40x. One
   seed. These boards are used once per network; nothing is tuned or selected on them.
   Job 012 part B, Hayden's own scrambles (not dev or test boards; nothing chosen from them), v23d `--amp --blend 0 --W 16000`, every
   solution replayed (`final29_scr_replay.py`, compare.replay): 9x9 484 moves (1.3224; best so far 482, v22f2; 45 s); 10x10 822 / 799
   / 842 / 800 / 834 (bests so far, v22f2: 826 / 817 / 856 / 792 / 850; sum 4,097 vs 4,141, -1.1%; 65 s/board). CSVs in `results/`
   (untracked).
30. v25: a 16x wider teacher with elite lifetimes, against one more standard round (Dec 15 2026; job 013; designed by Claude
   (Fable 5.2) in the claude.ai chat; `train/layers.py` (elite lifetimes), `train/v25_dev.py`, `train/test_v25.py`, `train/prof_beam.py`
   committed unchanged as 286e6ac before any run; dev boards only (DCA test split, Korf-50, report_10x10 untouched); runner scripts
   `train/data/v25_check.sh`, `v25_sets.sh`, `v25_train.sh`, `v25_report.py`, `v25_ranks.py`, independent replay `v25_replay.py`; logs
   and CSVs in `train/data/v25/`; nets `train/models/v25a/w/m.pt` (local)).
   Idea: items 23 and 27 taught the net what a 4x wider beam of its own keeps alive (violations: ranked below 1000 in a W=4000 layer,
   alive 32+ layers later); the first round was worth -0.96% at 8x8-10x10, the second -0.35% (six sizes), yet the beam still sends 27%
   of its long-lived lines below the cutoff. One reading: the teacher, not the supply of mistakes, is the limit. A 16x wider teacher
   (W=16000) sees lines that fall far below the cutoff and come back; and since "alive in a 16000-wide beam" certifies little, the
   label changes too ("elite" lifetime: a line counts only while it is among the best 1000 of its layer; a violation = ranked below
   1000 now, among the best 1000 again 32+ layers on). Three 4,000-step updates of v23d see the same random batches and differ only in
   file weights: v25a one more standard round, v25w the wide elite teacher, v25m both at half dose each.
   Claude's sandbox findings before the job (CPU, v23d, 6x6 unless said; not rerun here):
   a. Elite against plain lifetimes, 4x teacher (16 boards, W=400 against 100, --long 32): 29.4 of 400 positions per layer alive 32+
      layers later, 9.0 of them below the cutoff (30.5%); among the best 100 again 32+ layers on: 23.6, 6.9 below the cutoff. About
      three quarters of the standard violations are also elite ones.
   b. 16x teacher (4 boards, W=1600 against 100): alive 32+ layers later 107.1 of 1,593 per layer, 69.7 below the cutoff (65.1%);
      among the best 100 again 32+ layers on: 54.3, 32.1 below the cutoff (59.2%). So 4.7x as many elite violations per layer as the
      4x teacher finds (32.1 vs 6.9), and most plain violations at this width are not elite (32.1 of 69.7). Rank of the sampled elite
      violations: median 338, 41% at rank 400 or worse (outside a 4x beam), 14% at 800 or worse. Of the best-100 stratum, 22% are elite
      later; of the random below-cutoff stratum, 0.4%.
   c. Ruled out, re-solving the tail of a found path (40 boards, W=100; from 25 / 50 / 75% of the current path, same W): -0.67% at
      2.31x the time; plain W=250: -1.02% at 2.10x.
   d. Ruled out for now, updating a copy of the net on one board's own beam and searching that board again (3 rounds of 120 steps; a
      round costs a search plus the update). Labels from the same beam (W=100, 4 boards): 186/187/181/170 -> best of the rounds
      186/185/181/168 (-0.55%). Labels from a 4x beam's violations (W=400 against 100, 5 boards): 186/183/177/166/177 -> best
      184/177/177/166/177 (-0.90%) for about six searches' worth of CPU time. Width alone buys about -1% per 2.5x here (c). No better
      than width at equal time on this evidence; it may still matter where width runs out of memory.
   e. Fit of wl_8x8 alone, 600 steps: v16s (ch 32) held-out pairs 0.494 -> 0.611 (train 0.645); v15a (ch 64) 0.646 -> 0.691 (train
      0.726), yet agreement with real outcomes after the update is the same for both (about 0.20 on held-out wlo_8x8). More capacity
      fits lifetimes better without ranking real outcomes better.
   Tests first: all fourteen test files "all passed" (`train/data/v25/tests.log`, 03:09-03:14).
   Step 0, where the time goes (`prof_beam.py`, v23d, --amp, cuda; report only), as printed:
   8x8, 100 boards (wl2_boards_8x8) in one batch, W=1000: 100/100 solved, mean 432.6 moves, 143.3 s (1.43 s/board with timers),
   114,814,203 positions scored: net: features 10.04 s 7.0%; net: the rest 126.19 s 88.1%; expand 2.71 s 1.9%; seen 1.33 s 0.9%;
   endings 0.40 s 0.3%; everything else 2.60 s 1.8%.
   10x10, 50 boards (wl2_boards_10x10), W=1000: 50/50 solved, mean 849.1 moves, 228.5 s (4.57 s/board), 117,435,302 positions scored:
   net: features 14.31 s 6.3%; net: the rest 206.64 s 90.4%; expand 2.50 s 1.1%; seen 1.09 s 0.5%; endings 0.34 s 0.2%; everything
   else 3.58 s 1.6%.
   8x8, 25 boards (wl2_boards_8x8), W=4000: 25/25 solved, mean 426.1 moves, 138.5 s (5.54 s/board), 112,427,101 positions scored:
   net: features 9.79 s 7.1%; net: the rest 124.02 s 89.5%; expand 1.27 s 0.9%; seen 1.28 s 0.9%; endings 0.17 s 0.1%; everything
   else 1.97 s 1.4%.
   So the net takes 95-97% of search time (features 6-7%); everything the search itself does is 3-5%.
   Builds: all `layers.py build ... --model train/models/v23d.pt --amp --blend 0 --teacher life --life 64 --life-scale 8 --every 8
   --m 128 --narrow 1000 --long 32`, plus `--W 4000` (wl3 / wls2) or `--W 16000 --elite` (we; no build needed --batch). Training boards
   from `gen_data boards` with new seed prefixes 62, 63, 64; every file COUNT distinct, no repeats against 172-183 other board files.
   Step 1, go / no-go A on wl3_8x8 (100 boards, seed 6208000000000), as printed:
   "wide beam W=4000 against a narrow cutoff of 1000: 5,725 recorded layers, 4,833 used (wider than the cutoff, at least 32 layers
   before the board's last); positions per layer 3977, alive >= 32 layers later 206.6, of those ranked below the cutoff (violations)
   56.3 (27.2%); records with all 32 violations: 80.4%" / "lifetimes (cap 64): >= 1: 89.6%, >= 4: 73.5%, >= 8: 59.2%, >= 16: 43.1%,
   >= 32: 30.7%, >= 64: 7.5%; median 11" / "8x8: 100 boards (100 solved) -> 4,833 records x 128; teacher spread within a record: mean
   8.0, median 8.0 moves; wall 517s".
   `rollout --W 128 --records 300 --sub 32 --seed 0`: 300 records x 32 (98 boards), 9,600 / 9,600 solved; outcome mean 232.2, spread
   within a record sd 5.60, max - min 24.9; 114 ms per rollout, 18.2 min. `viol-check wl3o_8x8.npz` (outcome - record mean):
   violations -1.90 (2,349 positions); top short-lived +1.09 (1,636); top all +0.16 (4,808); top long-lived -2.03 (820); below not
   long-lived +1.51 (2,443); violations elite later -2.30 (1,646); violations never elite -0.97 (703); top elite later -2.06 (629);
   top not elite later +0.50 (4,179).
   | records | against | n | mean | s.e. | share < 0 |
   |---|---|---|---|---|---|
   | all | top, short-lived | 297 | -3.14 | 0.23 | 0.808 |
   | all | top, all | 298 | -2.19 | 0.17 | 0.822 |
   | first third | top, short-lived | 58 | -2.98 | 0.61 | 0.776 |
   | first third | top, all | 58 | -2.19 | 0.46 | 0.776 |
   | middle third | top, short-lived | 75 | -2.82 | 0.45 | 0.747 |
   | middle third | top, all | 75 | -2.06 | 0.35 | 0.787 |
   | last third | top, short-lived | 164 | -3.34 | 0.29 | 0.848 |
   | last third | top, all | 165 | -2.24 | 0.20 | 0.855 |
   Split lines (elite later = its line is among the best 1000 again 32+ layers on): violations elite later minus never elite: 263
   records, mean -1.35, s.e. 0.29, share < 0 0.654. Top elite later minus top not elite later: 261, -2.60, 0.28, 0.778. Elite
   violations minus top all: 292, -2.52, 0.20, 0.822. Never-elite violations minus top all: 269, -1.10, 0.24, 0.628.
   GO-A: 56.3 >= 16 violations per layer; "all" / "top, all" -2.19 <= -1.0 and -2.19 + 2 x 0.17 = -1.85 < 0 (items 21 / 27: -2.11,
   -2.05). The never-elite violations are not as good as the elite ones (-1.35 between them, s.e. 0.29), but still better than the top
   (-1.10 vs top all); 70% of this file's violations (1,646 of 2,349 sampled) are elite later.
   Step 2, go / no-go W on we_8x8 (30 boards, seed 6408000000000), as printed:
   "wide beam W=16000 against a narrow cutoff of 1000: 1,656 recorded layers, 1,425 used (wider than the cutoff, at least 32 layers
   before the board's last); positions per layer 15730, among the best 1000 >= 32 layers later 357.8, of those ranked below the cutoff
   (violations) 203.2 (56.8%); records with all 32 violations: 95.6%" / "lifetimes (cap 64): >= 1: 65.7%, >= 4: 56.2%, >= 8: 49.0%,
   >= 16: 40.5%, >= 32: 32.1%, >= 64: 9.7%; median 7" / "8x8: 30 boards (30 solved) -> 1,425 records x 128; teacher spread within a
   record: mean 8.0, median 8.0 moves; wall 596s".
   Rollout as in step 1: 300 records x 32 (30 boards), 9,600 / 9,600 solved; outcome mean 233.2, sd 5.54, max - min 24.7; 115 ms per
   rollout, 18.3 min. `viol-check weo_8x8.npz`: violations -1.92 (2,335); top short-lived +0.83 (2,526); top all -0.08 (4,854); top
   long-lived -2.53 (769); below not long-lived +2.03 (2,411) (an elite file: no elite split lines; its lifetimes are elite ones).
   | records | against | n | mean | s.e. | share < 0 |
   |---|---|---|---|---|---|
   | all | top, short-lived | 295 | -2.88 | 0.20 | 0.834 |
   | all | top, all | 295 | -1.93 | 0.18 | 0.803 |
   | first third | top, short-lived | 81 | -1.66 | 0.46 | 0.654 |
   | first third | top, all | 81 | -1.05 | 0.41 | 0.667 |
   | middle third | top, short-lived | 104 | -2.89 | 0.37 | 0.856 |
   | middle third | top, all | 104 | -1.96 | 0.35 | 0.798 |
   | last third | top, short-lived | 110 | -3.78 | 0.22 | 0.945 |
   | last third | top, all | 110 | -2.56 | 0.20 | 0.909 |
   Ranks of the stratum-1 positions (sampled elite violations), 43,945: percentiles 10/25/50/75/90 1273 / 1798 / 3167 / 5819 / 9117;
   share at rank >= 4000 (outside a W=4000 beam) 0.403.
   GO-W: 203.2 >= 16 per layer; -1.93 <= -1.0 and -1.93 + 2 x 0.18 = -1.57 < 0. The wide teacher finds 3.6x as many violations per
   layer as the standard one (203.2 vs 56.3), 40% of them outside a W=4000 beam, and in real play they are about as good (-1.93 vs
   -2.19 against the top).
   The other ten builds (summary lines; "layers recorded / used; positions per layer, alive (or elite) >= 32 later, violations
   (share); records with all 32 violations; records; wall"; full lines in `train/data/v25/sets.out`):
   wl3_9x9 (100 boards, 6209000000000): 8,150 / 7,107; 3987, 195.9, 52.8 (26.9%); 78.7%; 7,107 records; median life 11; wall 1023s.
   wl3_10x10 (100, 6210000000000): 11,350 / 9,986; 3993, 187.3, 49.9 (26.7%); 72.2%; 9,986 records; median 11; wall 1635s.
   wls2_5x5 (240, 6305000000000): 3,375 / 1,957; 3722, 272.9, 77.6 (28.4%); 76.6%; 1,957 records; median 11; spread 7.9; wall 124s.
   wls2_6x6 (160, 6306000000000): 3,980 / 2,809; 3898, 237.0, 66.1 (27.9%); 82.3%; 2,809 records; median 11; spread 7.9; wall 187s.
   wls2_7x7 (120, 6307000000000): 4,650 / 3,696; 3955, 220.8, 60.8 (27.5%); 83.5%; 3,696 records; median 12; wall 337s.
   we_9x9 (25, 6409000000000): 1,975 / 1,761; 15835, 350.2, 196.4 (56.1%); 96.7%; 1,761 records; median 7; wall 1032s.
   we_10x10 (20, 6410000000000): 2,168 / 1,978; 15877, 323.6, 179.9 (55.6%); 97.2%; 1,978 records; median 7; wall 1317s.
   we_5x5 (150, 6405000000000): 2,004 / 1,197; 14468, 574.6, 334.2 (58.2%); 86.9%; 1,197 records; median 6; wall 274s.
   we_6x6 (100, 6406000000000): 2,358 / 1,770; 15216, 429.2, 247.4 (57.7%); 90.9%; 1,770 records; median 6; wall 438s.
   we_7x7 (60, 6407000000000): 2,238 / 1,846; 15573, 376.4, 214.5 (57.0%); 93.8%; 1,846 records; median 7; wall 655s.
   (Teacher spread mean 8.0, median 8.0 everywhere unless said; every board solved.) Rank percentiles 10/25/50/75/90, share >= 4000:
   we_9x9 (55,053 positions) 1276 / 1789 / 3148 / 5757 / 9173, 0.398; we_10x10 (62,099) 1267 / 1790 / 3140 / 5792 / 9155, 0.395;
   we_5x5 (33,890) 1232 / 1698 / 2938 / 5473 / 8732, 0.371; we_6x6 (52,482) 1263 / 1778 / 3116 / 5708 / 9090, 0.391; we_7x7 (56,278)
   1273 / 1795 / 3143 / 5726 / 9121, 0.396.
   Total build wall time: standard sets (wl3 8/9/10, wls2 5/6/7; 620 boards) 3,823 s (63.7 min); wide sets (we 5-10; 385 boards)
   4,312 s (71.9 min), 1.13x. Records: standard 4,833 / 7,107 / 9,986 / 1,957 / 2,809 / 3,696 (30,388); wide 1,425 / 1,761 / 1,978 /
   1,197 / 1,770 / 1,846 (9,977; 8x8 / 9x9 / 10x10 / 5x5 / 6x6 / 7x7 order as built).
   Step 3, updates: `train/data/v25_train.sh` = the v23d command (v23_train.sh v23d: v22_ft.py, --steps 4000 --lr 2e-4) with
   `--init train/models/v23d.pt`, wl_* @0.25, wl2_* @0.25, wls_* @0.5, and twelve files appended: wl3_8/9/10, wls2_5/6/7 @A, we_5-10 @E.
   v25a A=0.5 E=0; v25w A=0 E=0.5; v25m A=0.25 E=0.25. Every log has "init: weights of train/models/v23d.pt (sha256 3966ca6ea43ab0f8)"
   as its first line after data loading. Training 36.3 / 33.3 / 33.5 min. Losses 2000 -> 4000 (teacher; layers total; wl3_8x8;
   wls2_7x7; we_8x8; we_10x10): v25a 0.2936 -> 0.2968; 8.525 -> 8.350; 0.699 -> 0.646; 0.704 -> 0.655; 0.800 -> 0.775; 0.789 -> 0.769.
   v25w 0.3020 -> 0.3074; 8.372 -> 8.133; 0.741 -> 0.724; 0.735 -> 0.716; 0.676 -> 0.580; 0.638 -> 0.538.
   v25m 0.2989 -> 0.3038; 8.336 -> 8.043; 0.709 -> 0.666; 0.710 -> 0.669; 0.713 -> 0.633; 0.678 -> 0.594.
   At step 4000 (`v25_report.py`, output in `train/data/v25/report.out`; v23d from `train.py --eval-only` with v25m's arguments):
   | File (held-out / train layer_pairs; teacher files grand / child) | v23d | v25a | v25w | v25m |
   |---|---|---|---|---|
   | lay_8x8 | 0.970 / 0.970 | 0.970 / 0.970 | 0.968 / 0.968 | 0.969 / 0.969 |
   | life_5x5 | 0.856 / 0.863 | 0.857 / 0.864 | 0.851 / 0.858 | 0.856 / 0.862 |
   | life_6x6 | 0.851 / 0.854 | 0.852 / 0.853 | 0.844 / 0.846 | 0.850 / 0.851 |
   | life_7x7 | 0.844 / 0.853 | 0.843 / 0.849 | 0.835 / 0.841 | 0.840 / 0.847 |
   | life_8x8 | 0.811 / 0.821 | 0.809 / 0.819 | 0.802 / 0.810 | 0.808 / 0.817 |
   | life_9x9 | 0.805 / 0.817 | 0.804 / 0.814 | 0.797 / 0.803 | 0.802 / 0.810 |
   | life_10x10 | 0.806 / 0.816 | 0.802 / 0.809 | 0.794 / 0.802 | 0.800 / 0.807 |
   | wl_8x8 | 0.642 / 0.663 | 0.660 / 0.677 | 0.654 / 0.668 | 0.661 / 0.677 |
   | wl_9x9 | 0.641 / 0.665 | 0.661 / 0.676 | 0.650 / 0.671 | 0.662 / 0.677 |
   | wl_10x10 | 0.655 / 0.673 | 0.667 / 0.679 | 0.660 / 0.672 | 0.668 / 0.679 |
   | wl2_8x8 | 0.587 / 0.613 | 0.616 / 0.639 | 0.609 / 0.638 | 0.621 / 0.645 |
   | wl2_9x9 | 0.585 / 0.615 | 0.618 / 0.638 | 0.614 / 0.635 | 0.621 / 0.643 |
   | wl2_10x10 | 0.578 / 0.616 | 0.605 / 0.637 | 0.604 / 0.635 | 0.611 / 0.641 |
   | wls_5x5 | 0.621 / 0.637 | 0.638 / 0.653 | 0.643 / 0.656 | 0.645 / 0.659 |
   | wls_6x6 | 0.612 / 0.638 | 0.634 / 0.655 | 0.638 / 0.658 | 0.640 / 0.661 |
   | wls_7x7 | 0.607 / 0.639 | 0.633 / 0.655 | 0.632 / 0.657 | 0.638 / 0.663 |
   | wl3_8x8 | 0.491 / 0.491 | 0.559 / 0.629 | 0.563 / 0.564 | 0.570 / 0.612 |
   | wl3_9x9 | 0.487 / 0.488 | 0.560 / 0.631 | 0.557 / 0.566 | 0.565 / 0.614 |
   | wl3_10x10 | 0.490 / 0.485 | 0.572 / 0.629 | 0.575 / 0.565 | 0.583 / 0.611 |
   | wls2_5x5 | 0.526 / 0.529 | 0.574 / 0.602 | 0.573 / 0.575 | 0.579 / 0.595 |
   | wls2_6x6 | 0.510 / 0.507 | 0.569 / 0.605 | 0.572 / 0.570 | 0.576 / 0.597 |
   | wls2_7x7 | 0.499 / 0.498 | 0.570 / 0.620 | 0.572 / 0.571 | 0.579 / 0.607 |
   | we_5x5 | 0.539 / 0.539 | 0.569 / 0.569 | 0.567 / 0.601 | 0.571 / 0.589 |
   | we_6x6 | 0.510 / 0.505 | 0.550 / 0.547 | 0.561 / 0.603 | 0.560 / 0.582 |
   | we_7x7 | 0.490 / 0.489 | 0.547 / 0.544 | 0.551 / 0.641 | 0.557 / 0.606 |
   | we_8x8 | 0.482 / 0.486 | 0.540 / 0.539 | 0.551 / 0.692 | 0.554 / 0.646 |
   | we_9x9 | 0.479 / 0.482 | 0.546 / 0.546 | 0.550 / 0.712 | 0.555 / 0.667 |
   | we_10x10 | 0.466 / 0.475 | 0.542 / 0.543 | 0.549 / 0.724 | 0.556 / 0.678 |
   | exact4 4x4 | 0.913 / 0.931 | 0.914 / 0.936 | 0.910 / 0.931 | 0.912 / 0.935 |
   | dca 5x5 | 0.881 / 0.916 | 0.888 / 0.920 | 0.881 / 0.917 | 0.886 / 0.919 |
   | dca 6x6 | 0.900 / 0.914 | 0.903 / 0.920 | 0.899 / 0.915 | 0.901 / 0.917 |
   | dca 7x7 | 0.873 / 0.870 | 0.869 / 0.874 | 0.869 / 0.869 | 0.869 / 0.871 |
   | op2 6x6 | 0.902 / 0.913 | 0.904 / 0.915 | 0.899 / 0.912 | 0.903 / 0.916 |
   | op2 7x7 | 0.857 / 0.870 | 0.859 / 0.874 | 0.854 / 0.871 | 0.857 / 0.872 |
   | op3 6x6 | 0.890 / 0.912 | 0.890 / 0.910 | 0.886 / 0.908 | 0.889 / 0.909 |
   | op3 7x7 | 0.835 / 0.873 | 0.840 / 0.871 | 0.835 / 0.865 | 0.837 / 0.866 |
   | dca 8x8 | 0.915 / 0.924 | 0.915 / 0.921 | 0.915 / 0.920 | 0.915 / 0.920 |
   | op 8x8 | 0.915 / 0.883 | 0.916 / 0.883 | 0.915 / 0.886 | 0.915 / 0.885 |
   | op2 8x8 | 0.910 / 0.912 | 0.909 / 0.918 | 0.906 / 0.913 | 0.907 / 0.915 |
   | ensemble 10x10 | 0.797 / 0.806 | 0.796 / 0.803 | 0.794 / 0.800 | 0.796 / 0.801 |
   Check (an arm whose grand_pairs on any teacher file is more than 0.03 below v23d's is damaged): lowest change v25a -0.0034 (dca
   7x7), v25w -0.0046 (op2 8x8), v25m -0.0036 (op2 8x8) -> none damaged; all three go to the gate. Both kinds of new file are learned
   (held-out 0.47-0.54 -> 0.54-0.58), and each arm also moves the other kind's held-out pairs almost as far (v25a on we_*: 0.54-0.57;
   v25w on wl3 / wls2: 0.56-0.58); the wide sets are fitted far above held-out (we_10x10 train 0.724 vs held-out 0.549 in v25w: 20-30
   boards per size, memorised).
   Step 4, pilot (`v25_dev.py pilot --arms v25a,v25w,v25m --compare v25w:v25a,v25m:v25a,v25m:v25w`, no --control; 100 fresh boards
   per size, seed prefix 60, W=1000, K=12, --amp --blend 0; 08:02-09:07, 65 min). Every run 100/100 solved and verified; independent
   replay (`v25_replay.py pilot`) 2,400 / 2,400 valid, means match. Mean moves (s/board):
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v23d | 101.55 (0.203) | 179.96 (0.364) | 289.81 (0.785) | 431.50 (1.364) | 611.06 (2.630) | 846.00 (4.162) |
   | v25a | 101.51 (0.202) | 179.82 (0.365) | 289.63 (0.790) | 431.56 (1.365) | 610.92 (2.637) | 843.12 (4.202) |
   | v25w | 101.57 (0.202) | 179.74 (0.364) | 289.73 (0.786) | 431.78 (1.366) | 611.00 (2.645) | 843.70 (4.220) |
   | v25m | 101.55 (0.202) | 179.76 (0.368) | 289.45 (0.784) | 431.30 (1.366) | 610.10 (2.638) | 842.94 (4.214) |
   Printed (5x5 / 6x6 / 7x7 / 8x8 / 9x9 / 10x10 %, short/equal/long; then the summary line):
   v25a vs v23d: -0.039 (4/94/2) / -0.078 (18/70/12) / -0.062 (31/38/31) / +0.014 (39/20/41) / -0.023 (41/7/52) / -0.340 (56/5/39);
   "5-10 mean of sizes -0.088% (95% paired bootstrap -0.177 to +0.003%); 8-10 pooled -0.157% (-0.331 to +0.015%); time 1.006x";
   "v25a: misses the pilot rule".
   v25w vs v23d: +0.020 (5/89/6) / -0.122 (23/63/14) / -0.028 (33/35/32) / +0.065 (46/15/39) / -0.010 (43/11/46) / -0.272 (54/6/40);
   "5-10 mean of sizes -0.058% (95% paired bootstrap -0.151 to +0.040%); 8-10 pooled -0.110% (-0.270 to +0.056%); time 1.008x";
   "v25w: misses the pilot rule".
   v25m vs v23d: +0.000 (3/94/3) / -0.111 (20/66/14) / -0.124 (37/33/30) / -0.046 (43/20/37) / -0.157 (48/13/39) / -0.362 (57/6/37);
   "5-10 mean of sizes -0.133% (95% paired bootstrap -0.222 to -0.044%); 8-10 pooled -0.223% (-0.388 to -0.061%); time 1.007x";
   "v25m: misses the pilot rule".
   Report only: v25w vs v25a: +0.059 (5/87/8) / -0.044 (18/67/15) / +0.035 (30/36/34) / +0.051 (41/14/45) / +0.013 (45/8/47) / +0.069
   (44/9/47); mean +0.030% (-0.067 to +0.129); 8-10 pooled +0.047% (-0.135 to +0.231); time 1.002x.
   v25m vs v25a: +0.039 (0/98/2) / -0.033 (12/76/12) / -0.062 (28/43/29) / -0.060 (43/17/40) / -0.134 (41/11/48) / -0.021 (47/13/40);
   mean -0.045% (-0.130 to +0.041); 8-10 pooled -0.067% (-0.228 to +0.094); time 1.001x.
   v25m vs v25w: -0.020 (6/89/5) / +0.011 (8/81/11) / -0.097 (32/40/28) / -0.111 (42/26/32) / -0.147 (47/10/43) / -0.090 (51/6/43);
   mean -0.076% (-0.170 to +0.016); 8-10 pooled -0.113% (-0.293 to +0.067); time 0.999x.
   "No pass. Keep v23d." (the script exits 1 there by design). Step 5 (full gate) not run.
   Elapsed: tests 03:09-03:14; profiles 03:14-03:23 (9 min); go / no-go A 03:23-03:50 (27 min); go / no-go W 03:50-04:19 (29 min);
   ten more builds 04:19-06:17 (118 min); three updates + eval 06:17-08:02 (105 min); pilot 65 min; total about 6 h (03:09-09:09).
   Untested: no control arm this time (items 23 and 27 found 4,000 more steps on old files worth -0.03% and +0.004%); one lr and step
   count; one seed per arm; only 20-30 boards per size behind the wide sets at 8x8-10x10 (60-150 at 5x5-7x7), so they are memorised
   (train pairs 0.69-0.72 vs held-out 0.55); --narrow 1000 and --long 32 only; very wide searches (W=16000) and the report sets.
   Result: NOT ADOPTED; v23d stays the best net. No arm met the pilot rule (mean of sizes <= -0.15%): v25m came closest at -0.133%
   (interval -0.22 to -0.04, the only one below zero; 8-10 pooled -0.22%), v25a -0.088%, v25w -0.058%. Answers from the comparison
   lines: (1) the wide elite teacher did NOT beat one more standard round at similar build time: v25w vs v25a +0.03% (-0.07 to
   +0.13), 8-10 +0.05%, with 71.9 vs 63.7 min of builds (1.13x). The wide sets carry 3.6x as many violations per layer, 40% of them
   outside a W=4000 beam, about as good in real play (-1.93 vs -2.19), yet with 20-30 boards per size they are fitted (train 0.69-0.72)
   rather than generalised (held-out 0.55, the same as v25a reaches on them without training on them). (2) Mixing helps a little at
   most: v25m vs v25a -0.045% (-0.13 to +0.04), vs v25w -0.076% (-0.17 to +0.02), both intervals across zero. The third violation round
   is worth about a third of the second (best arm -0.13% vs item 27's -0.39% on its pilot), as the second was about a third of the
   first (items 23 and 27). The profile says the net is 95-97% of search time, so any further gain at equal time has to come from the net.
31. v24: lifetimes across the transpose (Astra's design) (Dec 15 2026; job 014; designed by GPT-6.3 Astra via Codex, branch
   `origin/codex/v24-design` (ce0921c), merged as a544ef4; [design](train/V24_DESIGN.md), code `train/v24.py`, `v24_data.py`,
   `v24_dev.py`, `v24_probe.py`, `v24_test.py`; dev boards only (DCA test split, Korf-50, report_10x10 untouched); one command,
   log `train/data/v24_run.log`, files in `train/data/v24/`, nets `train/models/v24_plain/self/flip.pt` and `v24.pt` (local)).
   Review (Claude (Opus) in the claude.ai chat): the branch adds only new files (V24_DESIGN.md, v24.py, v24_data.py, v24_dev.py,
   v24_probe.py, v24_test.py) and an EXPERIMENTS.md entry. Claude ran v24_test.py in the sandbox with a Linux gen_data (all 7 parts
   pass, also with 013's changed layers.py), built v24.recipe from the real v23d.pt (22 layer files, seed 240, 4000 steps, lr 2e-4),
   and checked every input it needs exists here. One change: the whole-job limit was 600 min while the design's own estimate is
   570-597 min, and a timeout throws the run away; it is now JOB_MINUTES = 840 (pilot / full limits 180 / 420 unchanged); commit
   874cf64 "v24: job limit 840 min (review)" (v24_dev.py sha256 01bf2c1d09cc0f7a, v24_test.py 6c9ae21aa16c7a38). Tests here: every
   train/test_*.py, v21_test.py and `v24_test.py build/Release/gen_data.exe` "all passed" (`train/data/v24_job/tests.out`).
   Idea (design): rescore each kept layer of v23d's own W=4000 beam after transposing cells and tile goals (one frozen-v23d forward
   per layer) and keep the native lifetimes. X = positions the native beam keeps (native rank r < 1000) and that live 32+ layers, but
   that the transposed view ranks below 1000 (q >= 1000): the student's own cutoff would prune them in the other orientation.
   Four matched 4,000-step updates of v23d, all with v23d's full recipe and one new file per size (5x5-10x10) appended:
   v24_plain (native cells, sampled by r, weight 0: another update alone), v24_self (native cells, by r, weight 1: an ordinary round 3),
   v24_flip (transposed cells of the same sampled positions and labels, weight 1), v24 (transposed cells sampled by q, weight 1: mine
   at the student's own cutoff). Seed 240, fresh AdamW 2e-4, 500-step warmup, cosine.
   Branch's CPU feasibility text (unchanged):
   v24 feasibility check on CPU (Dec 15 2026, [design](train/V24_DESIGN.md),
   [probe](train/v24_probe.py)). No training, GPU run or adoption decision. On the item 28
   v23d browser export in fp32, 12 fresh 6x6 dev starts (prefix 56), W=384 against 96,
   12/12 verified. Rescore each full kept layer after transposing the cells and tile goals,
   retaining native lifetimes (every eighth depth with ≥32 real layers left, cap 64).
   Across 220 layers the two top sets shared 59.2% of slots. Of 1,888 long survivors
   below the transposed cutoff, 838 (44.4%) were in the original top 96. Restart these
   in transposed coordinates at W=32 against uniform transposed top and against short
   lines (life ≤7) with the same rank disagreement. Three per group at three depths per
   start, 324/324 verified. Mean within-start differences −1.17 and −2.61 moves respectively
   (SE 0.46 and 0.65 over starts). All paths replayed via summarize.replay and gen_data
   path (sp::verify). Small, correlated sample using one scorer.
   Second CPU check (same probe with `--wide`, 5x5 dev, prefix 56, W=4000 vs 1000,
   8/8 verified by both replays). Across 65 eligible layers 2,132/5,320 (40.1%) of the
   twin violations were in the original top 1000. Sampling by the new ranking increased
   these examples from 1.88 to 10.68 per record, their share as the preferred position
   in qualifying pairs from 10,621/259,444 (4.09%) to 60,554/263,552 (22.98%) before
   subsetting. The separate 8x8 dev screen and both fresh search gates remain unrun.
   GPU screen (100 fresh 8x8 starts, prefix 56; rule: >= 8 X per eligible layer, X >= 25% of twin violations, restart contrasts
   X - student top <= -1.0 and X - short disagreements <= -1.5, each with mean + 2 SE < 0), as printed: sources 100/100 verified,
   4,888 layers; "per layer native 56.36, twin 71.95, newly exposed 37.22 (51.7% of twin violations)"; "restart solutions 7200/7200
   verified"; "X - [student top, same disagreement short], 100 starts: mean [-1.485 -2.93833333], mean + 2 SE [-1.04866373
   -2.48194939]"; "v24 screen passed" (+23.0 min).
   Builds (training starts prefix 57: 600 / 400 / 300 / 200 / 175 / 150 at 5x5-10x10; every source verified), as printed per size:
   | Size | per layer native / twin / newly exposed (share of twin violations) | sampled X per record self / flip / cross | records per view (train) |
   |---|---|---|---|
   | 5x5 | 77.66 / 82.63 / 31.50 (38.1%) | 2.00 / 2.00 / 10.70 | 4,893 (4,406) |
   | 6x6 | 66.53 / 74.99 / 32.64 (43.5%) | 2.07 / 2.07 / 12.86 | 7,037 (6,317) |
   | 7x7 | 59.74 / 71.65 / 34.29 (47.9%) | 2.19 / 2.19 / 14.48 | 9,233 (8,313) |
   | 8x8 | 57.17 / 74.11 / 38.47 (51.9%) | 2.46 / 2.46 / 15.90 | 9,632 (8,665) |
   | 9x9 | 54.06 / 74.37 / 40.79 (54.9%) | 2.59 / 2.59 / 16.84 | 12,430 (11,151) |
   | 10x10 | 49.46 / 72.46 / 41.67 (57.5%) | 2.66 / 2.66 / 17.66 | 15,004 (13,521) |
   "sets complete" +143.0 min.
   Updates (`train/data/v24_job/report.py`, from the `_log.json` files; 28.6 / 28.8 / 28.8 / 28.8 min). New files' layer_pairs
   held-out / train (each arm's own file: plain and self `v24_self_*`, flip `v24_flip_*`, v24 `v24_cross_*`), 5x5 ... 10x10:
   v24_plain 2k: .547/.546 .525/.530 .520/.522 .514/.521 .518/.518 .512/.519; 4k: .552/.550 .530/.535 .524/.527 .522/.524 .520/.523
   .516/.522. v24_self 2k: .573/.580 .560/.582 .558/.583 .556/.592 .561/.596 .554/.603; 4k: .584/.591 .570/.595 .570/.598 .569/.610
   .571/.616 .568/.623. v24_flip 2k: .665/.662 .656/.666 .649/.668 .647/.669 .644/.666 .637/.661; 4k: .670/.671 .663/.674 .655/.676
   .654/.678 .649/.676 .646/.674. v24 2k: .575/.578 .556/.569 .553/.569 .536/.573 .531/.574 .532/.578; 4k: .583/.591 .568/.583
   .563/.585 .549/.590 .542/.592 .542/.601.
   teacher_loss 2k -> 4k: plain 0.2958 -> 0.2960; self 0.3096 -> 0.3161; flip 0.3140 -> 0.3217; v24 0.3335 -> 0.3485 (layers_loss
   6.298 -> 6.145, 6.200 -> 5.975, 6.002 -> 5.795, 6.441 -> 6.147).
   Teacher grand pairs at 4k (exact4, dca 5/6/7, op2 6/7, op3 6/7, dca 8, op 8, op2 8, ensemble 10x10):
   plain .915 .882 .896 .871 .901 .854 .885 .837 .914 .914 .908 .793; self .914 .887 .898 .869 .902 .857 .889 .836 .915 .911 .910 .795;
   flip .910 .881 .895 .864 .897 .850 .875 .833 .905 .909 .904 .788; v24 .908 .879 .898 .858 .895 .850 .871 .825 .906 .907 .904 .779.
   (2k values within 0.006 of these; full table in `train/data/v24_job/report.out`.) For scale, v23d's own eval in item 30 (v25m's
   arguments, same teacher files): .913 .881 .900 .873 .902 .857 .890 .835 .915 .915 .910 .797; v24 is lowest on most teacher files
   (-0.019 at op3 6x6, -0.018 on the 10x10 ensemble, -0.015 at dca 7x7); no damage check was part of this design.
   Pilot (100 fresh boards per size, prefix 58, W=1000, K=12, --amp --blend 0, --retry 0; +259.5 to about +341 min). Every run
   100/100 solved and verified by the script (gen_data replay, stored lengths checked); independent replay
   (`train/data/v24_job/replay.py`) 3,000 / 3,000 valid, means match. Mean moves (s/board):
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v23d | 103.64 (0.206) | 178.64 (0.361) | 285.38 (0.770) | 429.44 (1.387) | 611.65 (2.651) | 851.53 (4.220) |
   | v24_plain | 103.52 (0.205) | 178.58 (0.361) | 284.76 (0.773) | 428.94 (1.387) | 611.27 (2.658) | 851.35 (4.241) |
   | v24_self | 103.58 (0.205) | 178.46 (0.359) | 284.68 (0.779) | 428.40 (1.372) | 610.69 (2.639) | 848.27 (4.248) |
   | v24_flip | 103.50 (0.205) | 178.32 (0.360) | 284.76 (0.786) | 428.66 (1.371) | 610.45 (2.642) | 848.61 (4.253) |
   | v24 | 103.52 (0.205) | 178.44 (0.359) | 285.10 (0.789) | 428.62 (1.372) | 612.97 (2.660) | 851.91 (4.287) |
   Printed (5x5 / 6x6 / 7x7 / 8x8 / 9x9 / 10x10 %, short/equal/long; summary line):
   v24 vs v23d: -0.116 (10/86/4) / -0.112 (23/63/14) / -0.098 (40/22/38) / -0.191 (49/13/38) / +0.216 (41/6/53) / +0.045 (43/4/53);
   "5-10 mean of sizes -0.043% (95% paired bootstrap -0.142 to +0.061%); 8-10 pooled +0.046% (-0.135 to +0.223%); time 1.008x".
   Report only:
   v24_plain vs v23d: -0.116 (8/90/2) / -0.034 (13/77/10) / -0.217 (41/41/18) / -0.116 (39/29/32) / -0.062 (41/11/48) / -0.021
   (48/7/45); mean -0.094% (-0.184 to -0.005); 8-10 pooled -0.056% (-0.220 to +0.113); time 1.003x.
   v24_self vs v24_plain: +0.058 (2/94/4) / -0.067 (16/73/11) / -0.028 (33/36/31) / -0.126 (48/15/37) / -0.095 (47/12/41) / -0.362
   (57/7/36); mean -0.103% (-0.193 to -0.011); 8-10 pooled -0.222% (-0.400 to -0.040); time 0.998x.
   v24_flip vs v24_self: -0.077 (6/91/3) / -0.078 (17/73/10) / +0.028 (27/43/30) / +0.061 (39/22/39) / -0.039 (43/9/48) / +0.040
   (47/5/48); mean -0.011% (-0.096 to +0.076); 8-10 pooled +0.019% (-0.140 to +0.181); time 1.002x.
   v24 vs v24_plain: +0.000 (7/86/7) / -0.078 (23/59/18) / +0.119 (30/25/45) / -0.075 (41/14/45) / +0.278 (42/10/48) / +0.066
   (42/3/55); mean +0.052% (-0.049 to +0.155); 8-10 pooled +0.103% (-0.087 to +0.292); time 1.005x.
   v24 vs v24_self: -0.058 (9/84/7) / -0.011 (17/67/16) / +0.148 (28/28/44) / +0.051 (39/17/44) / +0.373 (45/9/46) / +0.429
   (30/8/62); mean +0.155% (+0.058 to +0.254); 8-10 pooled +0.325% (+0.149 to +0.504); time 1.007x.
   v24 vs v24_flip: +0.019 (6/87/7) / +0.067 (15/64/21) / +0.119 (32/32/36) / -0.009 (47/16/37) / +0.413 (34/14/52) / +0.389
   (34/3/63); mean +0.166% (+0.073 to +0.262); 8-10 pooled +0.306% (+0.136 to +0.475); time 1.006x.
   "pilot missed. Keep v23d." (v23's rule: mean of sizes <= -0.15%; the script exits 1 there by design). The full stage did not run,
   so the "larger step attributable to re-mining" line was never printed.
   Added after the run (report only, not printed by v24_dev.py, which compares self and flip only in its chain):
   `train/data/v24_job/extra.py` runs v23_dev.report on the replayed pilot CSVs (it reproduces the printed v24 and v24_plain lines
   exactly):
   v24_self vs v23d: -0.058 (8/88/4) / -0.101 (19/69/12) / -0.245 (39/33/28) / -0.242 (50/16/34) / -0.157 (45/13/42) / -0.383
   (63/6/31); mean -0.198% (-0.291 to -0.101); 8-10 pooled -0.278% (-0.447 to -0.106); time 1.001x.
   v24_flip vs v23d: -0.135 (8/91/1) / -0.179 (26/62/12) / -0.217 (41/32/27) / -0.182 (48/15/37) / -0.196 (46/13/41) / -0.343
   (59/6/35); mean -0.209% (-0.306 to -0.117); 8-10 pooled -0.259% (-0.425 to -0.087); time 1.002x.
   Both would meet the pilot rule against v23d (<= -0.15%, no size above +0.50%, time <= 1.10x), but the design lets only v24 advance;
   picking either now would be selection after seeing the pilot, so neither is a candidate from this run.
   Elapsed: merge and tests 09:09-09:16; run 09:16-14:57 (5 h 41 min: screen 23 min, six builds 120 min, four updates 117 min,
   pilot about 82 min); total about 5 h 50 min.
   Untested: one seed per arm; one lr / step count; weight 1 per new file only; W=4000 against 1000 and --long 32 only; the full gate
   and W=2500.
   Result: NOT ADOPTED; v23d stays the best net (stopped at the pilot: v24 -0.04% vs v23d, interval -0.14 to +0.06). Answers from
   the report-only lines: (1) transposed copies of round-3 data did not help: v24_flip vs v24_self -0.01% (-0.10 to +0.08), 8-10
   +0.02%; the net fits the transposed copies far more easily (held-out .65-.67 vs .57) without searching any better. (2) Re-mining
   at the student's own cutoff hurt: v24 vs v24_flip +0.17% (+0.07 to +0.26), 8-10 +0.31% (+0.14 to +0.48), and vs v24_self +0.16%
   (+0.06 to +0.25), worst at 9x9 / 10x10 (+0.37 to +0.43%); it also lowered the teacher agreement most. Although the screen's X
   positions restart shorter than the student's top (-1.49) and than short disagreements (-2.94), training on them made search
   worse. The two controls trained on round-3 data, v24_self and v24_flip, were the best arms (-0.20% / -0.21% vs v23d, both
   intervals below zero, report only, above), so round-3 violation data at weight 1 on top of v23d's full recipe looks useful; a
   fresh, predeclared gate would be needed to adopt one. Also from these lines: an ordinary round 3 helped against a plain update (v24_self vs v24_plain -0.10%, -0.19 to -0.01;
   8-10 -0.22%), and a plain 4,000-step update alone was itself -0.09% vs v23d (-0.18 to -0.01; 8-10 -0.06%). Item 30 had no
   control arm; on this evidence part of its v25a / v25m gains vs v23d (-0.09% / -0.13%) may be the extra steps alone (items 23 and
   27 measured that control at -0.03% and +0.00%).

32. v26: full gate for v24_flip (chosen after item 31's pilot) (Dec 15 2026; job 015; approved by Hayden in the claude.ai chat;
   code `train/v26_dev.py` (133c6c9, test `train/test_v26.py` all passed), log `train/data/v26/full.log`, files in
   `train/data/v26/full/` (local); dev boards only).
   Why: item 31's pilot let only v24 advance. Its report-only lines put the two round-3 controls at v24_self -0.198% (-0.291 to
   -0.101) and v24_flip -0.209% (-0.306 to -0.117) vs v23d, both meeting the pilot rule (<= -0.15%, no size above +0.50%, time
   <= 1.10x); v24_flip has the lower mean, so it is the one candidate. `train/models/v24_flip.pt` is unchanged since item 31
   (sha256 512da2e8c3243fe9...).
   Setup: v25_dev.py's full stage and rule, unchanged: reference v23d; 120 fresh boards per size 5x5-10x10 (seed prefix 65;
   `--chosen-from train/data/v24/v24_pilot_{n}.txt` refuses any board shared with item 31's pilot, none found); W=1000 and
   W=2500, K=12, `--amp --blend 0 --retry 0`. Full pass = W=1000 mean of sizes <= -0.20% with the interval entirely below zero,
   no size above +0.50%, time <= 1.05x; and W=2500 mean <= -0.10%, no size above +0.50%, time <= 1.05x.
   Every run 120/120 solved and verified by the script; independent replay (`train/data/v26_replay.py full`) 2,880 / 2,880
   valid, means match. Mean moves (s/board):
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v23d W=1000 | 103.24 (0.201) | 179.77 (0.368) | 285.30 (0.795) | 428.88 (1.404) | 611.40 (2.714) | 844.52 (4.292) |
   | v24_flip W=1000 | 103.12 (0.200) | 179.55 (0.369) | 284.98 (0.792) | 428.57 (1.405) | 609.77 (2.709) | 841.40 (4.315) |
   | v23d W=2500 | 102.88 (0.358) | 178.97 (0.748) | 283.18 (1.756) | 425.01 (3.218) | 606.10 (6.356) | 837.23 (10.174) |
   | v24_flip W=2500 | 102.79 (0.359) | 178.78 (0.749) | 282.83 (1.753) | 424.62 (3.216) | 605.25 (6.352) | 834.02 (10.189) |
   Printed (v24_flip vs v23d; 5x5 / 6x6 / 7x7 / 8x8 / 9x9 / 10x10 %, short/equal/long; summary line):
   W=1000: -0.113 (10/106/4) / -0.121 (26/80/14) / -0.111 (40/42/38) / -0.070 (52/24/44) / -0.267 (64/8/48) / -0.369 (67/7/46);
   "5-10 mean of sizes -0.175% (95% paired bootstrap -0.265 to -0.088%); 8-10 pooled -0.268% (-0.416 to -0.116%); time 1.002x".
   W=2500: -0.081 (6/113/1) / -0.102 (17/94/9) / -0.124 (36/56/28) / -0.090 (49/23/48) / -0.140 (60/12/48) / -0.384 (71/9/40);
   "5-10 mean of sizes -0.154% (95% paired bootstrap -0.226 to -0.080%); 8-10 pooled -0.238% (-0.369 to -0.108%); time 1.000x".
   "v24_flip: misses the full rule" / "No pass. Keep v23d." (the script exits 1 there by design).
   It misses on one condition only: the W=1000 mean of sizes, -0.175% against -0.20%. Everything else holds: the interval is below
   zero, every size is better at both widths, W=2500 is -0.154% (rule -0.10%), and time is 1.00x.
   Caveat: the candidate was picked from report-only pilot lines after seeing them, so a pass is weaker evidence than a pre-declared
   one, although the full boards are fresh.
   Elapsed: gate 15:57-18:08 (2 h 11 min); with tests, replay and write-up, about 2 h 15 min.
   Result: NOT ADOPTED; v23d stays the best net. v24_flip is consistently a little shorter than v23d on fresh boards (-0.18% / -0.15%,
   largest at 10x10: -0.37% / -0.38%), close to its pilot's -0.21%. That is about the size item 30 expected from a third round
   (~-0.13%), below this gate's -0.20% bar.

33. v27: the network predicts its own children (move head as prefilter), at equal time (Dec 15-16 2026; job 016, finished
   by job 019; designed by Claude (Fable 5.2) in the claude.ai chat; code `train/model.py` (QNet), `train/beam_gpu.py`
   (proxy 'head'), `train/v27_head.py`, `train/v27_dev.py`, `train/prof_net.py`, tests `train/test_qhead.py`, `test_v27.py`
   (e6ccafa; the unsolved-board rule 6d46e1e); logs `train/data/v27/head.log`, `pilot.log`, `full.log`, `full2.log`, checks
   in `train/data/v27/check/`, probe in `train/data/v27/miopen_probe/`, job notes `train/data/v27_job/` (local); net
   `train/models/v27h.pt` (sha256 13094ed66e74c2b4...; v23d 3966ca6ea43ab0f8...); dev boards only. Item 34 was written first.)
   Idea. Item 30's profile: the network is 95% of search time, and it scores every child (~2.7 per kept position) although
   only W are kept. Width is the one thing that has always paid (about -0.7% per doubling near W=1000), so a cheaper layer
   is a wider beam. Item 17 skipped children with a crude proxy (parent's score + c x dMD) and lost more than the time bought.
   New here: a small "move head" (`model.QNet`: an MLP on the input planes in the 5x5 window around the blank and the
   trunk's features after blocks 2, 4, 6, 8 in the 3x3 window) predicts, for each of the four moves, how much the rest of
   the network's own score changes: score(child) ~ score(parent) + dMD + q[move]. It is read off while the parent is scored
   (no extra network call). With `--prefilter A --proxy head` the network scores only each board's best ceil(A x W)
   children by that proxy. The trunk is frozen and the head is fitted to the frozen network's own differences (no labels,
   no teacher), so every score, and the plain beam, are exactly v23d's.
   Prior art: reading the children's values off the parent is Q* search (Agostinelli et al. 2021, by DeepCubeA's authors),
   where a Q-network replaces the value network. Here the head only decides which children the value network scores;
   every kept position is still scored exactly.
   Claude's sandbox findings (CPU; v23d; positions from wls2_6x6 / wl3_8x8, the last 20% / 10% of boards held out):
    a. The change in score from parent to child (6x6): std 0.89 moves. A move that lowers MD lowers the score by only 0.17
       on average (std 0.88); one that raises MD raises it by 0.67 (std 0.69). Item 17's proxy (c x dMD) explains 15% of
       the variance, the best constant per sign 23%.
    b. Where the change sits: 49% / 79% / 93% of the summed |per-cell change| lies within 1 / 2 / 3 cells of the blank.
    c. What a head on FROZEN features can explain (held-out R2 of the change in excess, 6x6): trunk features in the 3x3
       window alone 0.59 (270k positions); + the input planes in the 5x5 window 0.77; input planes in a 7x7 window with no
       trunk features at all 0.69; + features after blocks 2, 4, 6 0.78 (112k positions; train 0.93, so more data helps).
       The shipped head (v27_head.py defaults, 4,000 CPU steps of 256): 0.80 at 6x6 (rmse 0.45), 0.81 at 8x8 (2,500 steps).
    d. Ruled out: (1) training the trunk too (lr 1e-4: no better than frozen; lr 5e-4: the score itself drifts by 1-3
       moves); (2) early exit, an auxiliary head after block 1 / 2 that predicts the final score of the child itself:
       R2 of the child-minus-parent change 0.24 / 0.47 at 18-35% of an evaluation, worse than the free head.
    e. In the beam (6x6, 24 boards of v25's pilot set, W=100; plain = 182.21 moves, 44,958 positions scored per board).
       Share of each layer's kept positions that the proxy ranks within A x W, A = 1 / 1.25 / 1.5 / 2: item 17's parent
       proxy 70.5 / 80.1 / 87.3 / 96.2%; the head 84.9 / 94.1 / 98.1 / 99.9%. Prefiltered beam at the same W (change in
       moves, positions scored): head A=1 +0.41%, 0.40x; A=1.15 +0.05%, 0.46x; A=1.25 +0.32%, 0.50x; A=1.5 +0.14%, 0.59x
       (noise about 0.25%); parent proxy A=1.5 +0.91%, 0.60x. For scale: plain W=250 is 1.0% shorter than plain W=100 at
       2.5x the positions. At equal positions scored (0.98x of plain W=100): head A=1 at W=250 -0.87% (shorter / equal /
       longer on 13 / 9 / 2 boards), head A=1.25 at W=200 -0.87% (14 / 9 / 1); plain W=250 on the same boards -1.14% at
       2.45x the positions. 8x8 (8 boards, W=100, a head trained on wl3_8x8 only; plain = 456.62 moves, 122,210 positions
       per board): share kept within A x W 83.7 / 93.2 / 97.7 / 99.8%; head A=1 at W=100 -0.22% (3 / 1 / 4) at 0.37x the
       positions; at equal positions (0.98-0.99x): A=1 at W=270 -0.38% (4 / 2 / 2), A=1.25 at W=216 -1.53% (7 / 0 / 1).
       A head trained on 6x6 only, used at 5x5 (5 boards, W=60): 85.4 / 94.5 / 98.2 / 99.8%: it carries across sizes.
    f. An exact head (test_qhead.py part 2: a toy scorer whose head returns the true differences) gives the plain beam's
       solutions letter for letter at A = 1, 1.5, 3 while scoring W positions per layer at A = 1.
   Tests: all 18 test files "all passed" (every train/test_*.py, v21_test, v24_test; `train/data/v27_job/tests.out`).
   Head (step 1; `v27_head.py --init v23d.pt --amp --steps 30000 --batch 2048`, defaults lr 2e-3, hidden 256, taps 2,4,6,8,
   10% of each file's boards held out; the 18 layer files of v23d's and v22f2's own beams: wls2 5-7, wl3 8-10, we 5-10,
   wls 5-7, wl2 8-10). Training positions per size 5x5 ... 10x10: 923,392 / 1,336,064 / 1,703,040 / 1,565,824 / 2,251,520 /
   3,120,896; held out 101,504 / 152,704 / 192,000 / 173,696 / 250,880 / 347,136. Held-out R2 / rmse (moves) of the change:
   | Step (s) | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 | Mean R2 |
   |---|---|---|---|---|---|---|---|
   | 0 (2.8) | -.042 / 1.026 | -.045 / .983 | -.045 / .962 | -.049 / .945 | -.042 / .911 | -.042 / .907 | -.044 |
   | 10000 (330) | .843 / .398 | .836 / .390 | .831 / .387 | .827 / .384 | .822 / .377 | .812 / .386 | .828 |
   | 20000 (655) | .856 / .381 | .849 / .373 | .845 / .370 | .842 / .367 | .839 / .358 | .830 / .367 | .843 |
   | 30000 (981) | .860 / .376 | .853 / .368 | .849 / .366 | .846 / .362 | .843 / .354 | .835 / .361 | .848 |
   (by_sign_rmse at step 0: .784 / .773 / .764 / .751 / .716 / .711.) "saved train\models\v27h.pt: every weight of
   train/models/v23d.pt unchanged, scores equal on held-out positions of every size; head R2 mean 0.8478". GO (rule >= 0.60).
   Checks (step 2; 20 boards per size no stage uses, prefix 67). (a) Plain beam, 8x8, W=1000: v23d and v27h give identical
   solutions on 20/20 boards (427.70 mean, 1,135,808 positions scored per board, about 1.96 s/board). (b) Share of each
   layer's kept positions that the head ranks within A x W (`--prefilter-check`, W=1000), and positions scored per board:
   | Size | A=1 | A=1.25 | A=1.5 | A=2 | Positions/board |
   |---|---|---|---|---|---|
   | 5x5 | 88.61% | 96.79% | 99.37% | 99.99% | 223,664 |
   | 6x6 | 88.02 | 96.48 | 99.29 | 99.98 | 436,930 |
   | 7x7 | 87.54 | 96.19 | 99.16 | 99.97 | 739,299 |
   | 8x8 | 86.78 | 95.63 | 98.95 | 99.96 | 1,135,810 |
   | 9x9 | 86.36 | 95.34 | 98.81 | 99.95 | 1,675,713 |
   | 10x10 | 85.83 | 94.96 | 98.66 | 99.94 | 2,322,627 |
   Pilot (step 3; 100 fresh boards per size, prefix 68, `--alphas 1,1.2,1.5`; 21:35-23:06 Dec 15). Rule (fixed in the
   docstring before any run): the arm's width is fitted by time alone so it takes <= 0.97x the reference's seconds (first
   guess 0.95 x 1000 / its equal-width time ratio, rounded to 50; at most three widths); pass = mean of sizes <= -0.20%,
   no size above +0.50%; winner = the lowest mean. Every run 100/100 solved and verified by the script; independent replay
   (`train/data/v27_replay.py pilot`) 4,200 / 4,200 valid. Mean moves (s/board):
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v23d W=1000 | 102.45 (0.212) | 177.33 (0.367) | 286.44 (0.789) | 428.30 (1.366) | 609.32 (2.639) | 845.81 (4.187) |
   | A=1 W=1000 | 102.41 (0.193) | 177.45 (0.297) | 286.58 (0.531) | 429.50 (0.839) | 612.36 (1.443) | 848.91 (2.215) |
   | A=1 W=1650 | 102.29 (0.235) | 176.71 (0.388) | 285.54 (0.727) | 426.90 (1.218) | 607.64 (2.179) | 844.95 (3.416) |
   | A=1.2 W=1000 | 102.45 (0.208) | 177.33 (0.323) | 286.78 (0.571) | 428.36 (0.937) | 610.28 (1.639) | 848.11 (2.505) |
   | A=1.2 W=1450 | 102.31 (0.237) | 176.73 (0.391) | 285.46 (0.733) | 426.64 (1.223) | 607.54 (2.194) | 843.65 (3.373) |
   | A=1.5 W=1000 | 102.45 (0.228) | 177.33 (0.365) | 286.36 (0.666) | 427.88 (1.121) | 609.06 (1.984) | 847.11 (3.054) |
   | A=1.5 W=1200 | 102.39 (0.237) | 176.99 (0.400) | 285.82 (0.735) | 427.80 (1.233) | 608.08 (2.204) | 845.03 (3.377) |
   Printed vs v23d (5x5 / 6x6 / 7x7 / 8x8 / 9x9 / 10x10 %, short/equal/long; mean of sizes (95% paired bootstrap); 8-10
   pooled; time):
   Equal width (report only): A=1 -0.039 (4/94/2) / +0.068 (9/76/15) / +0.049 (26/44/30) / +0.280 (26/27/47) / +0.499
   (29/12/59) / +0.367 (39/7/54); +0.204% (+0.118 to +0.292); +0.390% (+0.229 to +0.555); 0.577x.
   A=1.2 +0.000 (1/98/1) / +0.000 (9/80/11) / +0.119 (17/54/29) / +0.014 (36/26/38) / +0.158 (40/12/48) / +0.272 (38/9/53);
   +0.094% (+0.017 to +0.174); +0.176% (+0.040 to +0.325); 0.647x.
   A=1.5 +0.000 (0/100/0) / +0.000 (2/96/2) / -0.028 (9/85/6) / -0.098 (18/67/15) / -0.043 (32/48/20) / +0.154 (33/25/42);
   -0.002% (-0.057 to +0.054); +0.033% (-0.089 to +0.162); 0.776x.
   Fitted widths (each arm's first guess already met the time limit: one width tried each):
   "a1: width 1650, time 0.854x": -0.156 (9/90/1) / -0.350 (29/63/8) / -0.314 (39/41/20) / -0.327 (50/25/25) / -0.276
   (50/11/39) / -0.102 (49/5/46); -0.254% (-0.344 to -0.165); -0.209% (-0.356 to -0.057); meets.
   "a1.2: width 1450, time 0.853x": -0.137 (8/91/1) / -0.338 (24/72/4) / -0.342 (40/44/16) / -0.388 (44/30/26) / -0.292
   (53/13/34) / -0.255 (52/7/41); -0.292% (-0.373 to -0.209); -0.297% (-0.431 to -0.160); meets.
   "a1.5: width 1200, time 0.856x": -0.059 (3/97/0) / -0.192 (16/81/3) / -0.216 (28/62/10) / -0.117 (29/52/19) / -0.204
   (45/29/26) / -0.092 (49/9/42); -0.147% (-0.215 to -0.074); -0.134% (-0.264 to -0.002); misses.
   Summary lines: "a1: prefilter 1: at equal width +0.204% in 0.577x the time; at width 1650 (1.65x) -0.254% in 0.854x";
   "a1.2: prefilter 1.2: at equal width +0.094% in 0.647x the time; at width 1450 (1.45x) -0.292% in 0.853x"; "a1.5:
   prefilter 1.5: at equal width -0.003% in 0.776x the time; at width 1200 (1.20x) -0.146% in 0.856x" (the summary rounds
   from unrounded numbers); "pilot pass: a1.2". The prefilter is slower per board at 5x5/6x6 (fixed costs) and faster at 8-10.
   Full gate, first attempt (step 4, 23:06-23:26 Dec 15; 120 fresh boards per size, prefix 69): stopped with
   "ValueError: train\data\v27\full\v23d_w1000_10.csv: only 119/120 verified". The REFERENCE, v23d's plain beam at W=1000
   (--retry 0), left 10x10 board 10 (MD 604) unsolved within the cap of 3 x MD + 50 = 1,862 layers; deterministic (alone:
   0/1 again, 68 s). The same board: v23d at W=2500 solves it in 882 moves (1.46 x MD), the arm (A=1.2, W=1450) in 792.
   EXPERIMENTS.md records no earlier gate with an unsolved board in the reference. Job 016 was blocked there (016.blocked).
   Unsolved-board rule (decided by Hayden in the claude.ai chat, Dec 15 11:59 PM; added to v27_dev.py's docstring Dec 16 by
   job 019, 6d46e1e, after the first full attempt and before any arm search of the full stage). In the full stage only: a
   board that either side leaves unsolved is dropped from BOTH sides at that size and width, in moves and in seconds, and
   reported as used/attempted with the failing side; more than 2 at any size and width stops without a result. The pilot
   is unchanged. Reason: it neither charges nor credits time for a failure, keeps --retry 0, and reuses the finished
   searches. Tests: test_v27.py and test_qhead.py "all passed".
   Full gate (job 019, 08:02-09:50 Dec 16; `train/data/v27/full2.log`). v23d W=1000 at 5x5-9x9 reused by their stamps from
   the first attempt; 10x10 rerun (board 10 unsolved again, same 845.30 mean on the other 119). Arm: A=1.2 at 1.45x the
   width (W=1450 and 3600). Every arm run 120/120 solved; the script verified every solved solution; independent replay
   (`train/data/v27_replay.py full`) 2,879 valid of 2,880 rows, the one other row being v23d's unsolved board 10 (empty
   solution, valid=0). Mean moves over all solved boards (s/board):
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v23d W=1000 | 102.17 (0.200) | 178.18 (0.365) | 285.53 (0.773) | 431.67 (1.369) | 610.59 (2.777) | 845.30 (4.619), 119/120 |
   | A=1.2 W=1450 | 102.07 (0.221) | 177.69 (0.372) | 284.82 (0.707) | 430.37 (1.198) | 609.01 (2.139) | 842.54 (3.280) |
   | v23d W=2500 | 101.75 (0.358) | 177.04 (0.741) | 283.55 (1.759) | 428.58 (3.242) | 605.77 (6.345) | 838.14 (10.139) |
   | A=1.2 W=3600 | 101.68 (0.412) | 176.78 (0.781) | 283.13 (1.592) | 426.63 (2.786) | 603.48 (5.075) | 835.12 (7.839) |
   (A=1.2 W=1450 at 10x10 on the 119 kept boards: 842.97.) Positions scored per board, arm / v23d: W=1000 164,332 / 222,273,
   296,596 / 430,591, 483,239 / 732,329, 736,945 / 1,145,380, 1,047,764 / 1,655,914, 1,454,180 / 2,349,449 (0.74 / 0.69 /
   0.66 / 0.64 / 0.63 / 0.62x); W=2500 401,660 / 544,340, 728,110 / 1,061,208, 1,188,391 / 1,808,628, 1,809,532 / 2,833,989,
   2,573,500 / 4,101,511, 3,574,409 / 5,766,480 (0.74 / 0.69 / 0.66 / 0.64 / 0.63 / 0.62x).
   Printed: "W=1000 10x10: 119/120 boards used (board 10: unsolved by v23d)" (the only such line; W=2500 used every board).
   "a1.2: prefilter 1.2 at widths 1450, 3600 against v23d at 1000, 2500".
   W=1000: -0.098 (6/113/1) / -0.271 (25/88/7) / -0.251 (40/57/23) / -0.301 (54/35/31) / -0.259 (62/17/41) / -0.276 (64/7/48);
   "5-10 mean of sizes -0.243% (95% paired bootstrap -0.324 to -0.162%); 8-10 pooled -0.277% (-0.422 to -0.123%); time 0.784x".
   W=2500: -0.066 (3/117/0) / -0.151 (17/101/2) / -0.147 (31/78/11) / -0.455 (64/34/22) / -0.380 (72/13/35) / -0.360 (63/11/46);
   "5-10 mean of sizes -0.260% (95% paired bootstrap -0.330 to -0.194%); 8-10 pooled -0.388% (-0.541 to -0.250%); time 0.819x".
   "a1.2: misses the full rule" / "No pass. Keep the plain beam with v23d." (the script exits 1 there by design).
   It misses on one condition only: the W=1000 mean of sizes, -0.243% against -0.25%. Everything else holds: the W=1000
   interval is below zero, every size is shorter at both widths, W=2500 is -0.260% (rule -0.10%), time 0.78x / 0.82x
   (rule 1.03x).
   Time per size, arm / v23d on the kept boards: W=1000 1.108 / 1.019 / 0.915 / 0.875 / 0.770 / 0.710x; W=2500 1.152 /
   1.053 / 0.905 / 0.859 / 0.800 / 0.773x. The full times are lower than the pilot's 0.853x for three reasons that do not
   come from the prefilter: seconds are per-pass means, and v23d's 10x10 pass holding the unsolved board ran at 4.91
   s/board against 4.33 for the other pass (it searched to the cap), which the drop rule does not undo; with 120 boards
   the arm searches each size in one pass and v23d in two (the docstring's 3% allowance was for this); and v23d's 5x5-9x9
   W=1000 searches were run in an earlier process (e.g. 9x9 2.777 s/board here vs 2.639 in the pilot). So the arm had
   time to spare: a wider beam might have passed, but the width was fixed by the pilot and is not refitted on these boards.
   Step 5 probe (report only; `prof_net.py --model v23d.pt`, 65,536 positions x 3; MIOpen's databases for the unset and
   NORMAL runs in new folders under `train/data/v27/miopen_probe/`). Positions/s and ratio to the first line:
   FAST, 8x8: the beam (fp16 autocast, chunk 16384) 960,250 1.00x; fp32 554,865 0.58x (largest score difference 0.0824);
   bfloat16 1,368 0.00x (0.6993); channels-last 950,509 0.99x (0); 3x3 convolutions as unfold + matmul 20,751 0.02x
   (0.0793); chunk 4096 1,151,258 1.20x (0); chunk 65536 1,355 0.00x (0.0793); input planes alone 17,994,015/s = 5.3% of
   the beam's time per position; cudnn.benchmark 973,666 1.01x, again 962,955 1.00x (0).
   FAST, 10x10: the beam 612,441 1.00x; fp32 353,664 0.58x (0.1337); bf16 1,361 0.00x (1.1393); channels-last 600,376
   0.98x (0); unfold 20,084 0.03x (0.1028); chunk 4096 704,321 1.15x (0); then the 10-minute limit (chunk 65536).
   MIOPEN_FIND_MODE unset (`--quick`): 8x8 1,170,222 / benchmark 1,168,083 / again 1,178,685; 10x10 686,443 / 687,172 /
   687,176. NORMAL (`--quick`): 8x8 1,172,955 / 1,168,921 / 1,179,977; 10x10 686,007 / 687,656 / 687,987.
   So on this fixed shape FAST (which beam_gpu.py sets) is 18% / 11% slower than NORMAL at 8x8 / 10x10, and chunk 4096 is
   1.20x / 1.15x under FAST. Neither was tried in a beam: the beam's varying batch shapes cost 4-11 s of kernel search each
   without FAST (CLAUDE.local.md), and a smaller chunk changes the batch shapes too.
   Elapsed: job 016 21:05-23:45 Dec 15 (tests, head 16.3 min, checks, pilot 1 h 31 min, first full attempt 20 min, probe);
   job 019 08:02-10:00 Dec 16 (tests, full gate 1 h 48 min, replay, write-up). About 4 h 40 min in all.
   Untested: one head, one seed; three values of A; the width fitted at W=1000 on the pilot boards only and carried to
   2500 as a multiple; one chunk size (a prefiltered layer wastes up to one padded chunk of 16384); the head for any other
   net (v28_joint, now the best net, item 34, needs its own head; the gate here is against v23d); the website's beam does
   not have the prefilter; the probe's leads (MIOpen find mode, chunk 4096) in a real beam.
   Result: NOT ADOPTED (no "full pass"); the default search stays the plain beam. On fresh boards the prefilter at 1.45x
   the width was shorter at every size and both widths in 0.78-0.82x the time (-0.24% / -0.26% mean of sizes, -0.28% /
   -0.39% at 8-10), 0.007 points short of the W=1000 bar. Nothing measured at equal width changes (v27h's scores are
   v23d's). The head is cheap to train (16 min) and fits its own net's changes well (R2 .85 at every size).

34. v28: consolidation of the near-miss updates (Astra's design) (Dec 15-16 2026; job 017, run by job 018; designed by GPT-6.3
   Astra via Codex, branch `origin/codex/v28-design` (d3c7ac1), merged as afa7dac; [design](train/V28_DESIGN.md), code
   `train/v28.py`, `v28_data.py`, `v28_dev.py`, `v28_test.py`; dev boards only (DCA test split, Korf-50, report_10x10
   untouched); one command, log `train/data/v28_run.log`, journal `train/data/v28/job.json`, nets `train/models/v28_*.pt`
   (local). Item 33 is reserved for v27 (job 016, blocked: its full gate's reference left a board unsolved).)
   Review (Claude (Opus) in the claude.ai chat): the branch adds only new files and merges cleanly onto main after v27
   (e6ccafa); v28_test.py passed on that merge in the sandbox with a Linux gen_data; the four pinned checkpoint hashes (v23d,
   v24_self, v24_flip, v25m) match the files on this PC; every input file it names exists; train.run has the hooks it calls.
   No changes. v28_dev.py hashes its code at the start and refuses to resume if any of it changes. Here: all 19 test files
   "all passed" (every train/test_*.py, v21_test, v24_test and v28_test with build/Release/gen_data.exe;
   `train/data/v28_job/tests.out`).
   Idea: M = the elementwise mean of the final weights of v24_self, v24_flip and v25m (three 4,000-step updates of v23d, items
   30-31). Six candidates: v28_mean (M, no steps); four 4,000-step updates crossing start {v23d, M} with supervision {old
   recipe only, old + pooled new files}: v28_plain (v23d, old), v28_pool (v23d, pooled), v28_old (M, old), v28_joint (M,
   pooled); and v28_flip (v23d, flip files only, as item 31's v24_flip). Pooled weights per size for self / flip / standard
   (wls2 5-7, wl3 8-10) / wide (we): 5/16, 5/16, 5/16, 1/16. Seed 280, lr 2e-4, the v24 recipe on v23d's saved arguments
   (all 16 old files), 40 files each drawn with probability .5, same draws across updates.
   The design's CPU probe (24 held-out records x 32 top positions per size, scores centered per record; RMS in score units):
   | Size | Correlation of merged net with score mean | Merged RMS error | Individual siblings, pooled RMS error | v23d RMS error |
   |---|---|---|---|---|
   | 6x6 | .9953 | .0549 | .1797 | .3008 |
   | 8x8 | .9913 | .0739 | .2068 | .3262 |
   | 10x10 | .9838 | .0999 | .2367 | .3786 |
   Updates (about 43 min each; v28_mean sha256 ea1e7d78..., v28_joint 35736382...). At step 2000 -> 4000: loss, teacher_loss,
   layers_loss; layer_pairs held-out / train on the new files, mean over sizes per source (self, flip, standard, wide):
   v28_plain: 2.503 -> 2.427, .2916 -> .2929, 13.10 -> 12.86; 4k: .528/.530, .640/.640, .528/.528, .516/.517.
   v28_flip: 4.456 -> 4.290, .3097 -> .3183, 12.72 -> 12.33; 4k: .557/.559, .656/.675, .559/.559, .542/.543.
   v28_pool: 4.588 -> 4.417, .3096 -> .3181, 12.48 -> 11.93; 4k: .581/.596, .657/.665, .583/.607, .563/.578.
   v28_old: 2.429 -> 2.358, .2988 -> .2961, 12.34 -> 12.26; 4k: .569/.576, .653/.656, .570/.574, .550/.562.
   v28_joint: 4.405 -> 4.281, .3153 -> .3190, 11.87 -> 11.51; 2k: .602/.618, .665/.674, .603/.627, .584/.606;
   4k: .610/.627, .669/.679, .611/.637, .591/.613. (2k values of the others and every file: `train/data/v28_job/report.out`.)
   Teacher grand pairs at 4k (exact4, dca 5/6/7, op2 6/7, op3 6/7, dca 8, op 8, op2 8, ensemble 10x10):
   plain .912 .879 .898 .868 .902 .853 .887 .834 .912 .915 .910 .793; flip .910 .881 .896 .864 .898 .850 .876 .832 .904 .910
   .903 .784; pool .909 .887 .900 .866 .899 .854 .883 .835 .910 .909 .905 .789; old .912 .882 .896 .865 .899 .850 .885 .833
   .912 .914 .905 .791; joint .910 .884 .897 .864 .899 .849 .881 .835 .908 .907 .903 .788 (2k within .006 of these).
   Pilot (100 fresh boards per size, prefix 70, W=1000, K=12, `--amp --blend 0 --retry 0`; 03:35-05:28). Every run 100/100
   solved and verified by the script; independent replay (`train/data/v28_replay.py pilot`) 4,200 / 4,200 valid. Mean moves
   (s/board):
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v23d | 103.14 (0.208) | 180.50 (0.364) | 284.98 (0.774) | 428.31 (1.359) | 611.88 (2.636) | 844.22 (4.169) |
   | v28_mean | 103.06 (0.207) | 180.00 (0.364) | 284.24 (0.773) | 427.35 (1.356) | 610.98 (2.639) | 839.66 (4.196) |
   | v28_plain | 103.14 (0.206) | 180.32 (0.363) | 284.54 (0.772) | 428.07 (1.363) | 611.32 (2.633) | 845.10 (4.185) |
   | v28_flip | 103.08 (0.207) | 180.10 (0.364) | 284.28 (0.773) | 428.33 (1.360) | 611.48 (2.633) | 852.62 (4.465) |
   | v28_pool | 103.10 (0.206) | 180.04 (0.364) | 284.32 (0.773) | 428.27 (1.361) | 610.78 (2.634) | 841.98 (4.203) |
   | v28_old | 103.14 (0.206) | 179.90 (0.364) | 284.44 (0.774) | 428.05 (1.360) | 611.14 (2.635) | 843.34 (4.179) |
   | v28_joint | 103.18 (0.206) | 179.70 (0.364) | 283.84 (0.772) | 427.21 (1.360) | 610.52 (2.633) | 841.56 (4.227) |
   Printed vs v23d (5x5 / 6x6 / 7x7 / 8x8 / 9x9 / 10x10 %, short/equal/long; mean of sizes (95% paired bootstrap); 8-10 pooled;
   time):
   v28_mean: -0.078 (6/92/2) / -0.277 (27/64/9) / -0.260 (40/34/26) / -0.224 (46/16/38) / -0.147 (51/9/40) / -0.540 (68/2/30);
   -0.254% (-0.344 to -0.164); -0.341% (-0.495 to -0.181); 1.003x. Meets the pilot rule.
   v28_plain: +0.000 (4/93/3) / -0.100 (18/69/13) / -0.154 (36/34/30) / -0.056 (38/19/43) / -0.092 (52/8/40) / +0.104 (45/9/46);
   -0.050% (-0.139 to +0.041); +0.004% (-0.156 to +0.170); 1.001x. Misses.
   v28_flip: -0.058 (8/87/5) / -0.222 (23/67/10) / -0.246 (34/37/29) / +0.005 (42/12/46) / -0.065 (49/9/42) / +0.995 (44/7/49);
   +0.068% (-0.179 to +0.474); +0.426% (-0.166 to +1.472); 1.031x. Misses.
   v28_pool: -0.039 (7/88/5) / -0.255 (31/56/13) / -0.232 (40/30/30) / -0.009 (41/7/52) / -0.180 (48/9/43) / -0.265 (59/7/34);
   -0.163% (-0.262 to -0.062); -0.179% (-0.360 to +0.013); 1.003x. Meets.
   v28_old: +0.000 (6/88/6) / -0.332 (32/57/11) / -0.189 (33/41/26) / -0.061 (49/8/43) / -0.121 (49/5/46) / -0.104 (44/7/49);
   -0.135% (-0.231 to -0.038); -0.100% (-0.268 to +0.067); 1.001x. Misses.
   v28_joint: +0.039 (7/84/9) / -0.443 (40/48/12) / -0.400 (51/26/23) / -0.257 (49/13/38) / -0.222 (58/7/35) / -0.315 (59/4/37);
   -0.266% (-0.363 to -0.167); -0.272% (-0.431 to -0.116); 1.005x. Meets. "pilot pass: v28_joint" (lowest mean of the three).
   v28_flip's 10x10 is one runaway: board 64, 1,752 moves (2.58x MD; v23d 862); on the other 99 boards it is 50 moves shorter in total (-0.06%).
   Report-only contrasts (same pilot boards; mean of sizes (interval); 8-10 pooled; time; per size in the log):
   v28_mean vs v28_plain -0.205% (-0.293 to -0.114); -0.345%; 1.001x.
   v28_flip vs v28_plain +0.118% (-0.121 to +0.516); +0.421%; 1.029x (10x10 +0.890).
   v28_pool vs v28_plain -0.114% (-0.212 to -0.015); -0.184%; 1.002x.
   v28_old vs v28_plain -0.085% (-0.180 to +0.008); -0.104%; 1.000x.
   v28_joint vs v28_plain -0.217% (-0.313 to -0.115); -0.276%; 1.004x.
   v28_pool vs v28_flip -0.229% (-0.614 to +0.010); -0.602%; 0.973x (10x10 -1.248; 5x5-9x9 +0.019 / -0.033 / +0.014 / -0.014 /
   -0.114).
   v28_mean vs v28_flip -0.320% (-0.703 to -0.078); -0.763%; 0.973x (10x10 -1.520).
   v28_old vs v28_mean +0.120% (+0.028 to +0.212); +0.242% (+0.074 to +0.406); 0.998x.
   v28_joint vs v28_mean -0.012% (-0.098 to +0.074); +0.069% (-0.083 to +0.227); 1.003x.
   v28_joint vs v28_pool -0.103% (-0.197 to -0.009); -0.093%; 1.002x.
   v28_joint vs v28_old -0.132% (-0.222 to -0.041); -0.172% (-0.336 to -0.007); 1.005x.
   v28_joint vs v28_flip -0.333% (-0.716 to -0.091); -0.694% (-1.729 to -0.095); 0.976x (10x10 -1.297; 5x5-9x9 +0.097 / -0.222
   / -0.155 / -0.261 / -0.157).
   Full gate (120 other fresh boards per size, prefix 71; 05:29-07:59). Every run 120/120 solved and verified by the script;
   independent replay 3,600 / 3,600 valid. Mean moves (s/board):
   | Run | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v23d W=1000 | 101.75 (0.199) | 178.12 (0.365) | 284.50 (0.793) | 430.65 (1.413) | 608.45 (2.700) | 846.98 (4.296) |
   | v28_joint W=1000 | 101.60 (0.200) | 177.83 (0.366) | 283.37 (0.794) | 429.07 (1.422) | 606.65 (2.695) | 842.85 (4.317) |
   | v28_plain W=1000 | 101.67 (0.198) | 178.03 (0.365) | 284.33 (0.795) | 429.68 (1.409) | 609.37 (2.705) | 846.30 (4.303) |
   | v23d W=2500 | 101.47 (0.356) | 177.05 (0.742) | 282.78 (1.755) | 426.68 (3.221) | 603.75 (6.328) | 839.38 (10.167) |
   | v28_joint W=2500 | 101.35 (0.356) | 176.73 (0.741) | 281.77 (1.754) | 426.33 (3.222) | 602.55 (6.320) | 836.92 (10.258) |
   Printed (v28_joint vs v23d):
   W=1000: -0.147 (10/109/1) / -0.159 (32/65/23) / -0.398 (59/36/25) / -0.368 (70/10/40) / -0.296 (66/10/44) / -0.488 (67/10/43);
   "5-10 mean of sizes -0.309% (95% paired bootstrap -0.400 to -0.220%); 8-10 pooled -0.399% (-0.555 to -0.242%); time 1.003x".
   W=2500: -0.115 (12/103/5) / -0.179 (31/75/14) / -0.360 (49/45/26) / -0.082 (54/21/45) / -0.199 (67/10/43) / -0.294 (69/11/40);
   "5-10 mean of sizes -0.205% (95% paired bootstrap -0.280 to -0.131%); 8-10 pooled -0.215% (-0.341 to -0.090%); time 1.004x".
   "v28_joint: meets the full rule". Report only: v28_joint vs v28_plain W=1000 -0.066 / -0.112 / -0.340 / -0.144 / -0.446 /
   -0.408; -0.252% (-0.340 to -0.164); 8-10 -0.360% (-0.518 to -0.202); 1.002x. v28_plain vs v23d W=1000 -0.082 / -0.047 /
   -0.059 / -0.224 / +0.151 / -0.081; -0.057% (-0.133 to +0.018); 8-10 -0.039% (-0.177 to +0.108); 1.001x. "full pass: v28_joint".
   Elapsed: merge and tests 23:51-23:58; run 23:57-07:59 (8 h 02 min: five updates 3 h 38 min, pilot 1 h 53 min, full 2 h 31
   min); total about 8 h 15 min with the replay and write-up. No interruption, no resume.
   Answers. (1) Averaging alone helped: v28_mean vs v23d -0.254% (-0.344 to -0.164), vs the matched plain update -0.205%
   (-0.293 to -0.114). Its siblings' own pilots were -0.20 / -0.21% (v24_self / v24_flip, item 31) and -0.13% (v25m, item 30),
   on other boards. (2) Continuing from the average did not help: with the old recipe it hurt (v28_old vs v28_mean +0.120%,
   +0.028 to +0.212); with the pooled files it was level (v28_joint vs v28_mean -0.012%, -0.098 to +0.074). So most or all of
   v28_joint's gain is the average itself; v28_mean was not run at the full gate. (3) Pooling vs one more flip round:
   v28_pool vs v28_flip -0.229% (-0.614 to +0.010) and v28_joint vs v28_flip -0.333% (-0.716 to -0.091), but both are driven
   by v28_flip's one 10x10 runaway; at 5x5-9x9 pool vs flip is level (mean -0.026) and joint vs flip -0.140. Pooling vs plain
   was -0.114% (-0.212 to -0.015). This seed's flip update (seed 280) did far worse than item 31's v24_flip (seed 240) on
   these boards: one seed per arm.
   Untested: one seed per update; one choice of pooled weights; the mean at the full gate; whether averaging more siblings
   (or v28_joint with others) gains again; the v27 move head for v28_joint (a new net needs its own head before it can use
   the prefilter); DCA-split and report numbers.
   Result: ADOPTED. v28_joint is the best net (full pass on fresh boards vs v23d: -0.31% mean of sizes at W=1000, interval
   -0.40 to -0.22, -0.21% at W=2500, every size shorter at both widths, equal time). Caveat: six candidates went into the
   pilot, so the pilot's -0.27% is optimistic; the full stage tests the one locked winner on fresh boards. web/ and README
   unchanged (a later job).

35. Speed settings and very wide scramble runs (report only) (Dec 16 2026; job 020; approved by Hayden in the claude.ai chat,
   Dec 16 1:06 AM; no dev gate, no benchmark board; nothing adopted; no file in train/ or web/ changed. Runner scripts
   `train/data/speed/partA.sh`, `run_beam.py`, `reportA.py`, `train/data/scr020/partB.sh`, `reportB.py`; logs and CSVs in
   `train/data/speed/`, `train/data/scr020/`, results in `results/` (all local / untracked)).
   How "unset" was run: beam_gpu.py does `os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")`, so a wrapper (`run_beam.py`)
   keeps the variable absent and runs beam_gpu.py unchanged; each run prints the mode in effect. The unset runs used their own
   MIOpen database (MIOPEN_USER_DB_PATH / MIOPEN_CUSTOM_CACHE_DIR in `train/data/speed/miopen_unset/`), so this PC's saved
   MIOpen choices, used by every FAST gate, were not touched. FAST runs went first.
   A. Settings in the real search. Boards `train/data/v27/check/dev_8.txt`, `dev_10.txt` (20 each, no gate uses them),
   `--amp --blend 0 --K 12 --retry 0 --batch 20`. Total seconds of run 2 (ratio to FAST/16384), and solutions vs FAST/16384:
   | Model, size | FAST 16384 | FAST 4096 | unset 16384 | unset 4096 |
   |---|---|---|---|---|
   | v23d W=1000, 8x8 | 39.0 s (1.000x) | 33.1 (0.849x), equal | 33.3 (0.854x), 6 boards differ, +4 moves | 26.2 (0.674x), 5 differ, -2 |
   | v23d W=1000, 10x10 | 105.0 (1.000x) | 82.1 (0.781x), equal | 93.6 (0.891x), 18 differ, +32 | 65.2 (0.620x), 16 differ, -10 |
   | v27h A=1.2 W=1450, 8x8 | 39.8 (1.000x) | 37.0 (0.931x), equal | 35.9 (0.902x), 6 differ, -10 | 33.4 (0.840x), 5 differ, -6 |
   | v27h A=1.2 W=1450, 10x10 | 98.7 (1.000x) | 80.6 (0.816x), equal | 91.2 (0.924x), 9 differ, +0 | 71.6 (0.725x), 11 differ, +24 |
   Run 1 vs run 2 (v23d): FAST 38.9 / 39.0 s (8x8), 104.7 / 105.0 (10x10); FAST 4096 33.1 / 33.1, 83.6 / 82.1; unset 16384
   90.1 / 33.3, 150.7 / 93.6 (run 1 tunes: +57 s); unset 4096 40.5 / 26.2, 79.9 / 65.2. Every setting gives the same solutions
   in both runs (20/20). Replay: 480 / 480 valid (summarize.replay), and gen_data path 0 invalid on all 24 files.
   So: chunk 4096 under FAST is bit-identical to the current search and 0.85x / 0.78x the time (v23d) at 8x8 / 10x10;
   the default find mode with chunk 4096 is 0.67x / 0.62x, with different (equally valid) solutions, since other kernels give
   other float results; the change in moves is noise-sized either way (20 boards). With the prefilter the gains are smaller
   (0.84x / 0.73x), since less of the time is the network. The unset mode costs a one-off tuning run per board size and
   chunk shape (about 15-60 s here), saved in its database. Not adopted: a change of default search settings changes every
   gate's timings and, for "unset", its solutions; that is a decision for a later job.
   B. Hayden's scrambles (not dev or test boards; nothing chosen from them), setting from part A: MIOpen find mode unset
   (own database) with `--chunk 4096`, the fastest; `--amp --blend 0 --K 12 --retry 0 --batch 1`. No run ran out of GPU
   memory (16 GB; W=64000 at 10x10 included). Every solution replayed (summarize.replay and gen_data path): all valid.
   Moves (seconds) per 10x10 board; earlier runs (W=16000, FAST/16384) for comparison:
   | Run | #0 (MD 650) | #1 (MD 619) | #2 (MD 662) | #3 (MD 616) | #4 (MD 672) | Sum |
   |---|---|---|---|---|---|---|
   | v22f2 W=16000 (item 26) | 826 (65) | 817 (65) | 856 (65) | 792 (65) | 850 (65) | 4,141 |
   | v23d W=16000 (item 29) | 822 (65) | 799 (65) | 842 (65) | 800 (65) | 834 (65) | 4,097 |
   | v23d W=32000 | 818 (92) | 785 (83) | 844 (90) | 804 (85) | 830 (88) | 4,081 |
   | v23d W=64000 | 820 (172) | 787 (163) | 832 (172) | 782 (159) | 824 (169) | 4,045 |
   | v27h A=1.2 W=64000 | 820 (130) | 781 (117) | 836 (126) | 784 (118) | 832 (125) | 4,053 |
   | v22f2 W=32000 | 822 (92) | 807 (87) | 846 (91) | 790 (84) | 838 (89) | 4,103 |
   | v28_joint W=16000 | 806 (51) | 793 (45) | 844 (48) | 802 (46) | 824 (46) | 4,069 |
   | v28_joint W=32000 | 814 (93) | 785 (84) | 842 (90) | 792 (85) | 830 (88) | 4,063 |
   | v28_joint W=64000 | 812 (172) | 785 (163) | 842 (174) | 784 (162) | 828 (170) | 4,051 |
   (Older runs: v12b 4,201, the classical baseline 4,449.) Best per board over every run so far: 806 (v28_joint W=16000) / 781
   (v27h W=64000) / 832 / 782 / 824 (v23d W=64000); sum 4,025, 25 above 4,000 (was 4,089 = 822 / 799 / 842 / 792 / 834).
   9x9 (MD 366): v23d W=64000 476 (98 s, including the one-off tuning of 9x9 shapes); v27h A=1.2 W=64000 484 (73 s);
   v28_joint W=16000 476 (29 s), W=64000 482 (85 s). Best 476 (1.3005 x MD; was 482, v22f2 W=16000).
   Best solutions per board (board, moves, source run, solution): `results/scrambles_10x10_best.txt`,
   `results/scramble_9x9_best.txt` (untracked).
   Reading (five boards, so only rough): doubling the width still pays at 10x10 (v23d 4,097 -> 4,081 -> 4,045 at W=16000 ->
   32000 -> 64000, -0.4% / -0.9%); v28_joint is shorter than v23d at W=16000 (4,069 vs 4,097) and W=32000 (4,063 vs 4,081)
   but level at W=64000 (4,051 vs 4,045); the prefilter at the same width costs little (4,053 vs 4,045) in 0.74x the time.
   Single runs at one width on one or five boards vary by about 1% per board (9x9: v28_joint 476 at W=16000, 482 at 64000).
   The new runs' seconds are under the unset/4096 setting: v28_joint W=16000 took 47 s/board against v23d's 65 at FAST/16384.
   Elapsed: 09:54-11:32 (A 28 min, B 1 h 10 min); with set-up, replay and write-up about 1 h 50 min.

36. Browser solver: v28_joint (Dec 16 2026; job 021 part A; `web/` with only `model.onnx` changed: v28_joint (item 34) instead
   of v23d, same 32-channel shape; no training or selection; no publishing). Export: `python web/export_onnx.py
   train/models/v28_joint.pt`, kept as `web/model.onnx` (614 KB, sha256 d555a13b...). Largest |ONNX - PyTorch| over 64 random
   boards: 3.8e-6 / 7.6e-6 / 1.5e-5 / 6.1e-5 / 6.1e-5 / 1.2e-4 at 3x3 / 4x4 / 5x5 / 8x8 / 10x10 / 13x13 (limit 0.01). Measured
   exactly as in items 25 and 28 (headed Chrome, RX 9070 XT via `--use-adapter-luid=0,90035`, the page showed "amd rdna-4"):
   v23d first (current `model.onnx`), then v28_joint copied over it. Item 28's Playwright driver; playwright-core 1.66.0
   installed locally in `train/data/web36/` (the earlier copy was in a cleared scratchpad). Files `train/data/web36/` (local).
   | board | W | net | moves | moves/MD | time | estimate | net time | layers | calls |
   |---|---|---|---|---|---|---|---|---|---|
   | 9x9 | 100 | v23d | 504 | 1.377 | 5.5 s | 5.2 s | 5.1 s | 503 | 484 x 384 (10.0 ms), 15 x 256 |
   | 9x9 | 100 | v28_joint | 518 | 1.415 | 5.7 s | 5.1 s | 5.3 s | 517 | 495 x 384 (10.2 ms), 18 x 256 |
   | 9x9 | 1000 | v23d | 484 | 1.322 | 29.1 s | 31.2 s | 25.6 s | 483 | 684 x 1408 (26.0 ms), 262 x 1536 (27.1 ms) |
   | 9x9 | 1000 | v28_joint | 494 | 1.350 | 28.9 s | 29.2 s | 25.5 s | 493 | 667 x 1408 (25.2 ms), 299 x 1536 (26.5 ms) |
   | 6x6 | 1000 | v23d | 198 | 1.320 | 6.3 s | 6.7 s | 5.5 s | 197 | 149 x 2560 (27.8 ms), 30 x 2432, 11 x 2688 |
   | 6x6 | 1000 | v28_joint | 196 | 1.307 | 6.1 s | 5.9 s | 5.3 s | 195 | 112 x 2560 (27.3 ms), 61 x 2432, 15 x 2688 |
   Every solution replayed: the page's own check, and again outside it (`replay.py`): 6 solutions, 0 bad. The v23d reruns repeat
   item 28 exactly in moves (504 / 484 / 198) and within 1 s in time. `node --test web/test_solver.mjs`: 18 pass, 1 todo, 0 fail.
   Same speed as v23d (time per call within 3%). On this one 9x9 board v28_joint is longer (+14 / +10 moves at W=100 / 1000),
   on the 6x6 board 2 shorter; one board per size says nothing about which net is shorter (item 34's dev-board gate: v28_joint
   -0.31% vs v23d at W=1000; item 35's 9x9 scramble at W=16000-64000: v28_joint 476 / 482, v23d 476 at W=64000).

37. Report-only evaluation of v28_joint (Dec 16 2026; job 021 part C; no training, selection or code changes; code at 724fe4f;
   files `train/data/final37_*`; runner `train/data/final37_run.sh` (item 29's `final29_run.sh` with `v28_joint.pt` in place of
   `v23d.pt`, without the scramble part), report `final37_report.py` (item 29's with v28_joint, and v23d / v22f2 comparisons),
   local). Same held-out sets and protocol as items 7, 15, 26 and 29: ALL boards of the DeepCubeA test splits (5x5-8x8) and
   `report_10x10.txt`; v28_joint `--amp --blend 0`, `--W 4000` on all five, `--W 16000` on the 8x8 test split, MIOPEN_FIND_MODE=FAST
   and the default chunk (item 35's faster settings not used, so times compare); run once, every result kept, nothing chosen from
   them (v28_joint was selected on dev boards only, item 34). Every board solved and 0 retried in every run; total wall 7,703 s
   (13:24-15:33). Every solution (v28_joint's, v23d's, v22f2's, Daanbe's net's, item 7's and DeepCubeA's published ones) replayed
   by `final37_report.py` (compare.replay); v23d's and v22f2's numbers replayed again match items 29 and 26 exactly.
   | Size | boards | DeepCubeA published: mean, moves/MD | v28_joint W=4000: solved, mean, moves/MD, s/board | v23d W=4000 (item 29) | v22f2 W=4000 (item 26) |
   |---|---|---|---|---|---|
   | 5x5 | 250 | 101.83, 1.3430 | 250/250, 102.32, 1.3495, 0.50 | 102.34, 1.3498, 0.50 | 102.45, 1.3513, 0.48 |
   | 6x6 | 262 | 176.60, 1.2982 | 262/262, 178.00, 1.3085, 1.11 | 178.33, 1.3109, 1.11 | 178.66, 1.3133, 1.10 |
   | 7x7 | 270 | 283.56, 1.3076 | 270/270, 280.86, 1.2952, 2.71 | 281.50, 1.2981, 2.70 | 282.38, 1.3022, 2.68 |
   | 8x8 | 232 | 425.74, 1.2904 | 232/232, 424.52, 1.2867, 5.08 | 425.62, 1.2900, 5.06 | 426.44, 1.2925, 5.07 |
   | 10x10 report | 50 | (none) | 50/50, 829.98, 1.2804, 16.36 | 835.10, 1.2883, 16.06 | 839.18, 1.2946, 16.43 |
   | 8x8, W=16000 | 232 | 425.74, 1.2904 | 232/232, 420.91, 1.2757, 19.65 | 422.12, 1.2794, 19.63 | 422.94, 1.2819, 19.56 |
   (DeepCubeA's net in our beam, Daanbe's net and the baseline: item 26's table, unchanged. 10x10: v28_joint on the baseline's 49
   solved boards 829.10, 1.2804.)
   Shorter / equal / longer (change in summed moves):
   | Comparison | 5x5 | 6x6 | 7x7 | 8x8 | 10x10 |
   |---|---|---|---|---|---|
   | v28_joint W=4000 vs DeepCubeA | 0 / 192 / 58 (+0.48%) | 19 / 91 / 152 (+0.79%) | 167 / 42 / 61 (-0.95%) | 122 / 31 / 79 (-0.29%) | |
   | v23d W=4000 vs DeepCubeA (item 29) | 0 / 190 / 60 (+0.50%) | 14 / 78 / 170 (+0.98%) | 151 / 55 / 64 (-0.73%) | 108 / 30 / 94 (-0.03%) | |
   | v22f2 W=4000 vs DeepCubeA (item 26) | 0 / 175 / 75 (+0.61%) | 13 / 66 / 183 (+1.17%) | 131 / 51 / 88 (-0.42%) | 85 / 24 / 123 (+0.17%) | |
   | v28_joint W=4000 vs v23d W=4000 | 10 / 232 / 8 (-0.02%) | 55 / 189 / 18 (-0.18%) | 102 / 115 / 53 (-0.23%) | 120 / 42 / 70 (-0.26%) | 30 / 4 / 16 (-0.61%) |
   | v28_joint W=4000 vs v22f2 W=4000 | 22 / 222 / 6 (-0.13%) | 89 / 148 / 25 (-0.37%) | 145 / 75 / 50 (-0.54%) | 135 / 37 / 60 (-0.45%) | 37 / 4 / 9 (-1.10%) |
   | v28_joint W=4000 vs DeepCubeA's net in our beam W=4000 | 0 / 196 / 54 (+0.45%) | 39 / 109 / 114 (+0.42%) | 214 / 34 / 22 (-2.00%) | | |
   | v28_joint W=4000 vs v10 W=4000 (item 7) | | | | | 50 / 0 / 0 (-7.57%) |
   | v28_joint W=4000 vs baseline W=10000 | | | | | 49 / 0 / 0 (-19.14%, 49 boards) |
   | v28_joint W=16000 vs DeepCubeA | | | | 181 / 25 / 26 (-1.13%) | |
   | v28_joint W=16000 vs v23d W=16000 | | | | 121 / 51 / 60 (-0.29%) | |
   | v28_joint W=16000 vs v22f2 W=16000 | | | | 136 / 45 / 51 (-0.48%) | |
   | v28_joint W=16000 vs v28_joint W=4000 | | | | 168 / 48 / 16 (-0.85%) | |
   | v28_joint W=4000 vs Daanbe W=1000 (5.1 vs 12.6 s/board) | | | | 126 / 27 / 79 (-0.32%) | |
   | v28_joint W=16000 vs Daanbe W=1000 | | | | 185 / 23 / 24 (-1.17%) | |
   | v28_joint W=4000 vs Daanbe W=4000 (equal width) | | | | 48 / 40 / 144 (+0.65%) | |
   | v28_joint W=16000 vs Daanbe W=4000 (19.7 vs 49.0 s/board) | | | | 107 / 51 / 74 (-0.21%) | |
   Summary: v28_joint is shorter than v23d at every size at equal width and time: -0.02 / -0.18 / -0.23 / -0.26% (5x5-8x8), -0.61%
   on the 10x10 report set, -0.29% at 8x8 W=16000, consistent with item 34's dev-board gate (-0.31% mean of sizes, W=1000). Against
   DeepCubeA's published solutions: +0.48 / +0.79 / -0.95 / -0.29% at W=4000 (8x8 now shorter), -1.13% at 8x8 W=16000. At 8x8
   v28_joint W=4000 is 0.32% shorter than Daanbe's net in our beam at W=1000 at 0.40x its time, and at W=16000 0.21% shorter than
   Daanbe's W=4000 at 0.40x (the first time ours beats it at equal time there). One seed. These boards are used once per network;
   nothing is tuned or selected on them. README results now v28_joint; Hayden's best scrambles (item 35) added there.
   Elapsed (job 021, parts A and C): 13:21-15:45, about 2 h 25 min (part C searches 2 h 08 min, page runs 2 min).

38. v29: the fast search at equal time (tuned kernels, chunk 4096, move-head prefilter on v28_joint) (Dec 16 2026; job 022;
   designed by Claude (Fable 5.2) in the claude.ai chat, approved by Hayden there; code 49b2889: `beam_gpu.py --tuned`,
   `train/v29_dev.py` (the gate; its docstring is the rule, fixed before any run), `train/test_v29.py`; files `train/data/v29/`,
   `train/data/v29_job/` (local); dev boards only). Nothing about the heuristic changes. Three ways to make a layer cheaper are
   stacked, and the saved time goes into a wider beam:
   - MIOpen's own find mode (it times kernels once per shape and saves the choice in `train/data/miopen_tuned/`), with a fixed
     `--chunk 4096` (item 35: 0.67x / 0.62x the time of the plain search at 8x8 / 10x10);
   - item 33's move head as the beam's prefilter (`--prefilter A --proxy head`), now trained on frozen v28_joint.

   The search is judged at EQUAL SEARCH TIME against the search as run today (v28_joint plain, MIOPEN_FIND_MODE=FAST, chunk 16384).
   Width fitting goes both ways, in the pilot and again in the full stage.

   Head v28h (`train/v27_head.py`; item 33's command and layer files with v28_joint in place of v23d; 30,000 steps, batch 2048,
   15:42:51-15:59:31). It ends with "every weight of train/models/v28_joint.pt unchanged, scores equal". sha256 beffd2fd434d478f...
   (v28_joint 357363826d617c42...). R2 / rmse of the net's own child-minus-parent change on held-out positions, 5x5 ... 10x10:
   | step (s) | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 | mean R2 |
   |---|---|---|---|---|---|---|---|
   | 0 (2.7) | -.027 / .998 | -.026 / .950 | -.024 / .932 | -.025 / .913 | -.020 / .895 | -.020 / .892 | -.024 |
   | 10000 (330.6) | .848 / .384 | .841 / .374 | .835 / .374 | .833 / .368 | .832 / .363 | .826 / .369 | .836 |
   | 20000 (658.1) | .860 / .369 | .852 / .361 | .846 / .361 | .846 / .354 | .845 / .350 | .838 / .355 | .848 |
   | 30000 (985.2) | .863 / .364 | .855 / .357 | .850 / .357 | .849 / .350 | .848 / .345 | .842 / .351 | .851 |
   by_sign_rmse at the end: .676 / .659 / .653 / .639 / .621 / .616 (v27h on v23d: R2 mean .85, item 33).

   Checks (step 2; 20 boards per size that no stage uses, W=1000).
   (a) Plain beam at 8x8: v28h equals v28_joint on 20/20 boards (425.60).
   (b) Recall: the share of each layer's kept positions that the head ranks within A x W, at A = 1 / 1.25 / 1.5 / 2:
   5x5 87.01 / 95.60 / 98.88 / 99.97%; 6x6 86.16 / 95.05 / 98.67 / 99.95; 7x7 85.69 / 94.76 / 98.52 / 99.93;
   8x8 84.98 / 94.20 / 98.27 / 99.91; 9x9 84.55 / 93.86 / 98.07 / 99.88; 10x10 84.07 / 93.50 / 97.88 / 99.85.
   Timing: seconds summed over the 20 boards, W=1000.
   - tuned = plain v28_joint with `--tuned --chunk 4096`; run 1 fills the database.
   - both = v28h with A=1.2, `--tuned --chunk 4096`.
   | Size | FAST plain (mean moves) | tuned 1 | tuned 2 (moves) | tuned 2 / FAST | both 1 | both 2 (moves) | both 2 / FAST |
   |---|---|---|---|---|---|---|---|
   | 5x5 | 10.6 (102.65) | 25.4 | 10.0 (102.65) | 0.947x | 10.6 | 10.7 (102.65) | 1.006x |
   | 6x6 | 15.0 (179.75) | 27.5 | 12.6 (179.65) | 0.839x | 13.8 | 13.8 (179.75) | 0.917x |
   | 7x7 | 25.4 (288.70) | 32.9 | 18.0 (288.60) | 0.710x | 19.1 | 19.1 (288.00) | 0.752x |
   | 8x8 | 38.8 (425.60) | 41.2 | 26.3 (425.60) | 0.679x | 26.0 | 26.0 (427.10) | 0.671x |
   | 9x9 | 69.6 (609.55) | 56.6 | 41.5 (609.95) | 0.596x | 37.4 | 37.4 (610.05) | 0.537x |
   | 10x10 | 104.0 (837.80) | 79.8 | 65.0 (836.40) | 0.625x | 53.4 | 53.4 (838.20) | 0.514x |
   Run 2 equals run 1 on 20/20 boards at every size, for both settings. A third tuned run took 26.3 s at 8x8 (+0.2%) and 64.9 s at
   10x10 (-0.1%), with equal solutions. Tuned kernels give different solutions from FAST's, about equally long.
   Every tuned log header says "MIOpen tuned (chunk 4096)". Replay: 780 valid, 0 not.

   Pilot (100 dev boards per size, seed prefix 75; 16:26-18:25). Reference: v28_joint W=1000 FAST/16384. Rule: width fitted by
   time alone, toward 0.92-0.97x; pass = mean of sizes <= -0.20% with no size above +0.50%; the lowest mean wins.
   Per-size % change: shorter/equal/longer boards in brackets for the fitted widths. Time: seconds summed over sizes. All three
   arms use `--tuned --chunk 4096`.
   | Arm | W | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 | mean of sizes (95% paired bootstrap) | 8-10 pooled | time |
   |---|---|---|---|---|---|---|---|---|---|---|
   | fast (plain v28_joint) | 1000 | | | | | | | -0.003% | | 0.675x |
   | fast | 1400 | -0.117 (6/94/0) | -0.236 (18/81/1) | -0.237 (24/69/7) | -0.291 (39/46/15) | -0.210 (45/20/35) | -0.344 (55/9/36) | -0.239% (-0.311 to -0.169) | -0.288% (-0.432 to -0.149) | 0.927x |
   | fast_a1 (v28h, A=1) | 1000 | +0.078 | +0.157 | +0.188 | +0.174 | +0.308 | +0.237 | +0.190% (+0.094 to +0.284) | +0.246% | 0.500x |
   | fast_a1 | 1900 | | | | | | | | | 0.864x |
   | fast_a1 | 2050 | -0.194 (10/90/0) | -0.337 (25/73/2) | -0.328 (41/40/19) | -0.390 (51/25/24) | -0.446 (58/10/32) | -0.415 (56/9/35) | -0.352% (-0.445 to -0.259) | -0.419% (-0.592 to -0.243) | 0.928x |
   | fast_a1.2 (v28h, A=1.2) | 1000 | +0.019 | +0.034 | +0.091 | +0.089 | +0.026 | +0.033 | +0.049% (-0.036 to +0.137) | +0.044% | 0.581x |
   | fast_a1.2 | 1650 | | | | | | | | | 0.893x |
   | fast_a1.2 | 1750 | -0.175 (9/91/0) | -0.404 (32/64/4) | -0.328 (39/45/16) | -0.385 (52/23/25) | -0.429 (56/8/36) | -0.512 (61/5/34) | -0.372% (-0.462 to -0.287) | -0.456% (-0.622 to -0.295) | 0.941x |
   Pilot results:
   - All three arms meet the pilot rule. "pilot pass: fast_a1.2".
   - No board was left unsolved, so none was dropped. Replay: 5,400 solutions valid, 0 bad.
   - Equal width costs little: the head's prefilter at A=1.2 is +0.05% (interval spans zero) in 0.58x the time; tuned kernels alone
     are level (-0.003%) in 0.68x.
   - At equal time the prefilter arms beat the plain fast search by about 0.11-0.13 points.

   Full stage (120 other dev boards per size, seed prefix 76; 18:25-20:32). The reference ran at 1000 and 2500. The winner ran at
   its pilot multiple, with one more width only if time came out above 1.00x or below 0.90x; no extra width was needed. Pass rule:
   - W=1000 mean <= -0.25% with the interval below zero;
   - W=2500 mean <= -0.10%;
   - no size above +0.50%.
   | Width (vs reference) | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 | mean of sizes (95% paired bootstrap) | 8-10 pooled | time |
   |---|---|---|---|---|---|---|---|---|---|
   | 1750 vs 1000 | -0.259 (18/100/2) | -0.316 (34/81/5) | -0.315 (52/49/19) | -0.477 (62/31/27) | -0.569 (75/15/30) | -0.334 (66/5/49) | -0.378% (-0.450 to -0.305) | -0.442% (-0.574 to -0.314) | 0.905x |
   | 4400 vs 2500 | -0.081 (5/115/0) | -0.308 (31/88/1) | -0.369 (46/65/9) | -0.429 (62/39/19) | -0.472 (73/19/28) | -0.479 (71/5/44) | -0.357% (-0.419 to -0.295) | -0.465% (-0.585 to -0.343) | 0.946x |
   Full-stage results:
   - "fast_a1.2: meets the full rule"; "full pass: fast_a1.2 (v28h, prefilter 1.2, --tuned --chunk 4096; widths 1750 for 1000,
     4400 for 2500)".
   - Every size is shorter at both widths. Every board was solved (120/120 in all 24 runs), so none was dropped. Replay: 2,880
     solutions valid, 0 bad.
   - Mean moves, reference -> v29:
     - W=1000: 103.06 -> 102.79, 179.17 -> 178.60, 286.11 -> 285.21, 422.64 -> 420.62, 608.92 -> 605.46, 844.41 -> 841.59.
     - W=2500: 102.66 -> 102.58, 178.30 -> 177.75, 284.26 -> 283.21, 419.39 -> 417.59, 604.09 -> 601.24, 838.54 -> 834.52.
   Equal time holds only in the sum over sizes. The gate's time is seconds summed over the six sizes, which 9x9 and 10x10 dominate.
   Per size, v29 / reference seconds per board:
   - W=1000: 1.58 / 1.48 / 1.21 / 1.08 / 0.80 / 0.79x (5x5 ... 10x10);
   - W=2500: 1.79 / 1.60 / 1.22 / 1.09 / 0.87 / 0.83x.
   So at 5x5-8x8 part of the gain is extra time. At 9x9 and 10x10 it is shorter in less time. A width fitted per size would be
   narrower at small sizes and wider at 9x9 and 10x10; it was not tried.

   Verdict: ADOPT (the predeclared full rule passed). From now on the default search on this PC is:
   - v28_joint scored as before, with v28h's prefilter at A=1.2
     (`beam_gpu.py --model train/models/v28h.pt --amp --blend 0 --K 12 --prefilter 1.2 --proxy head --tuned --chunk 4096`);
   - at W=1750 in place of 1000 (1.75x) and W=4400 in place of 2500 (1.76x).
   v28_joint's scores are unchanged. Future gates use this as their reference only when a later job says so.

   Untested:
   - one head, one seed; two values of A (1, 1.2); one chunk size (4096);
   - widths fitted only at 1000 and 2500, by total time over sizes, not per size;
   - tuned kernels are per machine: another PC or driver picks other kernels, so solutions are reproducible on this PC only (with
     `train/data/miopen_tuned/`);
   - the website (`web/`) has neither change, and the README's report-only numbers are still plain v28_joint (item 37).

   Elapsed (job 022): 15:36-20:40 Dec 16, about 5 h. That is tests and commit to 15:42, head 17 min, checks and timing to 16:26,
   pilot 1 h 59 min, full stage 2 h 07 min.

39. Scrambles with the fast search (report only) (Dec 16 2026; job 023; approved by Hayden in the claude.ai chat; no gate,
   nothing chosen from these boards, no benchmark or test board read; code at 4828e15). Hayden's scrambles
   (`train/data/scrambles_10x10.txt`, 5 boards; `train/data/scramble_9x9.txt`, 1 board) with item 38's adopted search at very
   wide beams.
   Command: `beam_gpu.py BOARDS OUT --model train/models/v28h.pt --amp --blend 0 --K 12 --retry 0 --batch 1 --device cuda --W W
   --prefilter 1.2 --proxy head --tuned --chunk 4096`. There is no wrapper and no MIOPEN_* variable; `--tuned` uses
   `train/data/miopen_tuned/`, as in job 022.
   Runner `train/data/scr023/partA.sh` (item 35's partB.sh, with a 3 h limit), report `reportA.py`, outputs `results/` (local).
   Every header says "MIOpen tuned (chunk 4096)". Every board was solved; no out-of-memory up to W=256000 (16 GB), and no run was
   skipped. Runs 21:24-22:47 (1 h 23 min).
   Every solution in every `results/scrambles_10x10*.csv` and `results/scramble_9x9*.csv` was replayed (summarize.replay, and
   separately `gen_data path`): all valid.
   Moves (seconds per board); "fast" = this search, the others are items 35 and earlier:
   | Run | #0 (MD 650) | #1 (MD 619) | #2 (MD 662) | #3 (MD 616) | #4 (MD 672) | 10x10 sum | 9x9 (MD 366) |
   |---|---|---|---|---|---|---|---|
   | fast W=32000 | 814 (75) | 793 (66) | 842 (70) | 802 (67) | 830 (69) | 4,081 | |
   | fast W=64000 | 802 (129) | 781 (119) | 842 (129) | 782 (118) | 828 (125) | 4,035 | 480 (72) |
   | fast W=128000 | 796 (244) | 775 (228) | 832 (246) | 790 (235) | 824 (245) | 4,017 | 480 (130) |
   | fast W=256000 | 800 (472) | 777 (452) | 830 (483) | 788 (459) | 822 (479) | 4,017 | 480 (247) |
   | v28_joint plain W=32000 (item 35) | 814 (93) | 785 (84) | 842 (90) | 792 (85) | 830 (88) | 4,063 | |
   | v28_joint plain W=64000 (item 35) | 812 (172) | 785 (163) | 842 (174) | 784 (162) | 828 (170) | 4,051 | 482 (84) |
   | v23d plain W=64000 (item 35) | 820 (172) | 787 (163) | 832 (172) | 782 (159) | 824 (169) | 4,045 | 476 (98) |
   Best per board over every run so far:
   - 10x10: 796 (fast W=128000) / 775 (fast W=128000) / 830 (fast W=256000) / 782 (v23d W=64000) / 822 (fast W=256000) = 4,005,
     against 4,025 before this job (`results/scrambles_10x10_best.txt`).
   - 9x9: 476 (v23d W=64000; v28_joint W=16000 also 476), unchanged (`results/scramble_9x9_best.txt`).
   Reading:
   - At 10x10 the fast search's time per board roughly doubles with each doubling of width (69 / 124 / 240 / 469 s).
   - At W=64000 it is shorter than v28_joint's plain beam at W=64000 (4,035 vs 4,051) in 0.73x the time.
   - At W=32000 it is longer than the plain beam (4,081 vs 4,063, 0.79x the time). Five boards are far too few to read 18 moves.
   - Width still pays up to 128000 (-18, -0.45%). It stops at 256000: the same sum (4,017), with boards +4 / +2 / -2 / -2 / -2.
   - The 9x9 board is 480 at every width from 64000 to 256000. Its best (476) still comes from plain beams.
   - Past about 128000 at 10x10, another doubling buys nothing on these boards. Different searches still find different bests
     (the 10x10 best mixes three runs), so pooling runs gives more than width alone.
   README: a note on the faster search (item 38) and the new scramble bests. web/ unchanged. Elapsed (job 023): 21:23-22:55,
   about 1 h 30 min.

40. v30: the same solutions in less time (Dec 17-18 2026; job 024, merged by job 027; designed by Claude (Fable 5.2) in the
   claude.ai chat, at Hayden's request (Dec 17), who left "per-size widths" vs "a bigger network" to Claude; branch `v30-speed`
   af3f61f / 587341e / 5c8dc5d, merged into main by job 027 as b21ab3e ("Merge v30 speed: same solutions in 0.68x the time"); tools
   `train/prof_fast.py` (where a search's time goes, part by part), `train/v30_speed.py` (reference solutions and times for 30
   searches x 12 boards; `check` exits 1 unless every row is identical), `train/test_v30.py`; files `train/data/v30/`, with
   `REPORT.md` (local); its own seeded boards, no dev-gate, benchmark or test board).
   Why. Item 38's search scores 2.25x fewer positions than the plain beam, yet at equal width it was only about 15% faster
   (pilot: 0.581x against 0.675x of the reference's time; 8x8 not faster at all, 26.0 s against 26.3 s). So about 40% of its time
   went into something other than the convolutions. Rule: a change is kept only if every solution of 360 boards (fast, fast_a1,
   narrow, plain_t, plain at 5x5 ... 10x10, 12 boards each) stays the same letter for letter, it is faster, and it can be argued
   exact. No dtype, chunk, batch-shape, fusion, width or tie-break change.
   Claude's sandbox first (CPU; dropped):
   - (1) Rank by a running average of a line's scores (key = (1-m) score + m (parent's key - 1)), v23d 6x6 W=100, 60 boards:
     m=0.3 +0.07% (7 shorter / 41 equal / 12 longer), m=0.5 +0.28% (3 / 41 / 16).
   - (2) "Peek": score + b x the move head's estimate of the best next score (v23d with item 33's 6x6 head, W=100). Without the
     prefilter, b=0.5: -0.20% at 6x6 (180 boards, 41 / 116 / 23) and -0.10% at 5x5 (120 boards, 13 / 99 / 8). With prefilter 1.2
     (the search in use): +0.07% (120 boards, 14 / 90 / 16). An exact one-move lookahead at 4x the cost: +0.00% (30 boards).
   - (3) Predicting rollout outcomes (items 19, 21) from pooled features of frozen v23d by ridge regression, held-out boards:
     correlation within a record 0.20 against the score's own 0.19 (roc128 + wlo, 600 records).
   - (4) Averaging a network with its transposed twin in weight space (the twin itself is exact, max difference 3e-5): broken
     (cosine of the weights 0.41; excess correlation 0.60). "A bigger network" was not retried (item 17, v3w).
   Changes, each checked on the RX 9070 XT ("identical to the reference: 30 searches, 360 boards" for c1, k1 and k2):
   - c1 (Claude's): the seen-check looks only at every second stored layer (a move changes the colour of the blank's cell);
     `_rank` and the selection use two stable sorts instead of three; a part timer. 132.74 -> 132.25 s (0.996x).
   - k1: the search hands the blank's cell to `QNet.forward_q` instead of finding it with `.nonzero()`, a CPU-GPU sync in every
     4096-position chunk. 132.25 -> 94.96 s (0.718x).
   - k2: fewer syncs per layer (expand's four nonzero as one over a (4, N) mask; pmin sized from the kept count; one nonzero for
     order and pmin; one copy of a layer's parents and moves). 94.96 -> 91.11 s (0.959x).
   - Not kept (identical, not 3% faster): t1 `_window_rows` for the head's taps (1.005x); t3 one window index for the four taps,
     ReLU after the gather (0.987x); t5 cached per-size input planes (0.992x).
   Usual-run seconds after a warm-up, 12 boards, 5x5 ... 10x10 (sum), main -> final:
   | case | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 | sum |
   |---|---|---|---|---|---|---|---|
   | fast (item 38, W=1750) | 4.02 -> 3.00 | 7.36 -> 5.17 | 13.43 -> 8.63 | 21.53 -> 13.82 | 34.51 -> 23.11 | 51.89 -> 37.07 | 132.74 -> 90.80 (0.684x) |
   | plain_t (v28_joint tuned, W=1000) | 2.29 -> 2.01 | 4.02 -> 3.60 | 7.74 -> 7.11 | 12.50 -> 11.85 | 23.09 -> 22.25 | 38.91 -> 37.62 | 88.55 -> 84.44 (0.954x) |
   | plain (FAST, chunk 16384, W=1000) | 2.39 -> 2.14 | 4.68 -> 4.31 | 10.41 -> 9.92 | 17.99 -> 17.26 | 42.86 -> 41.77 | 73.03 -> 71.55 | 151.36 -> 146.95 (0.971x) |
   Final fast (W=1750) / main's plain (W=1000), per size: 1.26 / 1.11 / 0.83 / 0.77 / 0.54 / 0.51 (sum 0.60): item 38's equal
   time held only in the sum (item 43 fits widths per size).
   Start-up: every beam_gpu.py run spends about 7 s (5.7-7.2 at every size) loading GPU kernels inside its first timed batch
   (job 027 adds `--warmup`).
   Reading: prof_fast.py syncs around every part, so it shows launch latency more than GPU work. A network-only probe gives
   score_q 1.30 us per position at 10x10 (0.88 at 8x8), the move head about 0.2 of that. The final fast search at 10x10 is
   about 29 s of network (padding included) in 37 s; at 8x8 about 10 of 14 s. The rest is per-layer bookkeeping, some ten
   syncs and a few hundred small kernel launches per layer. Not tried (outside the rules, for a design): graph capture or
   compile of a chunk or a layer.
   Main has it: job 027 merged the branch, and `v30_speed.py check --tag merged` on main printed "identical to the reference:
   30 searches, 360 boards". Test note: `train/v24_test.py` is flaky on this PC. It asserts `timeout <= N*60` on
   `(start + N*60) - time.monotonic()`, and with Python 3.12's 15.6 ms clock on Windows the float difference can exceed
   N*60 (at the current uptime for about a quarter of clock values at N=840). That is not a code fault.

41. Scrambles: twins and more independent wide runs (report only) (Dec 17 2026; job 025; approved by Hayden in the claude.ai
   chat; no gate, nothing chosen from these boards; files `train/data/scr025/` with `REPORT.md`, results in `results/`).
   Hayden's five 10x10 scrambles and one 9x9. Item 39 found that width stopped paying past W=128,000 but that two runs of about
   the same strength differ by 2-16 moves on a board. Item 8 found that a board's transposed twin is an equally good, different
   run for free. So: 16 more runs at W=128,000 (and two at 64,000), each differing in a way that costs nothing. Settings,
   all with `--amp --blend 0 --K 12 --retry 0 --batch 1 --tuned --chunk 4096`:
   - a12: v28h `--prefilter 1.2 --proxy head` (item 38);
   - a1: v28h `--prefilter 1`;
   - old: v27h `--prefilter 1.2` (v23d's scores);
   - plain: v28_joint.
   Each setting was run on the originals and on their twins (`train/views.py transpose`, solutions mapped back and replayed).
   Every run solved every board, with no out-of-memory error. Every solution in every `results/scrambles_10x10*.csv` (23 files)
   and `results/scramble_9x9*.csv` (20 files) was replayed by summarize.replay and by `gen_data path`: all valid.
   10x10, moves (seconds per board), T = twin:
   | Run | #0 (MD 650) | #1 (MD 619) | #2 (MD 662) | #3 (MD 616) | #4 (MD 672) | Sum |
   |---|---|---|---|---|---|---|
   | a12 W=64000 T | 808 (130) | 787 (120) | 836 (127) | 780 (120) | 830 (127) | 4,041 |
   | a12 W=128000 (item 39) | 796 (244) | 775 (228) | 832 (246) | 790 (235) | 824 (245) | 4,017 |
   | a12 W=128000 T | 812 (249) | 783 (234) | 832 (248) | 788 (235) | 820 (244) | 4,035 |
   | a1 W=128000 | 806 (211) | 771 (195) | 832 (210) | 774 (195) | 822 (208) | 4,005 |
   | a1 W=128000 T | 810 (211) | 787 (199) | 834 (211) | 782 (197) | 830 (212) | 4,043 |
   | old W=128000 | 810 (250) | 783 (233) | 834 (249) | 788 (235) | 830 (247) | 4,045 |
   | old W=128000 T | 808 (247) | 783 (232) | 830 (247) | 784 (233) | 838 (249) | 4,043 |
   | plain W=128000 | 804 (335) | 779 (321) | 828 (340) | 786 (320) | 822 (334) | 4,019 |
   | plain W=128000 T | 802 (333) | 781 (322) | 830 (342) | 788 (321) | 828 (341) | 4,029 |
   9x9 (MD 366), original / twin: a12 W=64000 480 / 480; a12 W=128000 480 / 476; a1 480 / 476; old 476 / 482; plain 482 / 476.
   Best per board, 10x10: 796 (a12 W=128000, item 39) / 771 (a1) / 828 (plain) / 774 (a1) / 820 (a12 twin) = **3,989**
   (was 796 / 775 / 830 / 782 / 822 = 4,005), 10 below 3,999. Each best is reached by exactly one of the 23 runs counted.
   9x9: 476, unchanged, now reached by 6 runs.
   Reading:
   - Original against twin is noise: 0-16 moves per board, either sign. The originals were shorter in 4 of 5 settings by sum
     on 10x10, the twins in 3 of 5 on 9x9.
   - At W=128,000 the spread between runs is 6-18 moves per board, about what a doubling of width bought in item 39.
   - a12, a1 and plain are level (mean of original and twin sums 4,026 / 4,024 / 4,024). old is about 20 moves worse.
   - a1 takes 0.84x a12's time, plain 1.35x.
   - The bests come from four different runs. Independent runs at W=128,000 paid 16 moves here, against 0 for doubling to
     W=256,000.
   Elapsed 2 h 59 min (16:08-19:07). Run on Astra's branch with main's search code (`git diff main` empty for the search files).

42. v31: distilling the mean of two orientations (Astra's design) (Dec 17-18 2026; job 026; designed by Astra (Codex),
   branch `codex/v31-design` e3e0f44, merged into main as 7d01a27; reviewed by Claude in the claude.ai chat; the rule is
   `train/V31_DESIGN.md`, fixed before any run; code `train/v31.py`, `v31_data.py`, `v31_dev.py`, `v31_test.py`; files
   `train/data/v31/` (local, `job.json` and `run.log`); dev boards only). Item numbers 40 and 41 are left for jobs 024 (v30
   speed, branch `v30-speed`) and 025 (scrambles), which Claude records later.
   Three 3,200-step updates of v28_joint, seed 310, the same source and subset draws: all 40 original layer files and weights,
   plus six paired files built from item 31's `v24_self_NxN.npz` (each layer permuted with `default_rng([310, n])`, groups of 16
   positions plus their exact goal-preserving transposes; 39,144 / 56,296 / 73,864 / 77,056 / 99,440 / 120,032 rows at
   5x5 ... 10x10, of which 35,248 / 50,536 / 66,504 / 69,320 / 89,208 / 108,168 training), drawn at `@0@0.5`. Extra loss on
   scores centred per half, weight 0.5: none (plain), each view against its own frozen parent scores (copy), both views
   against the mean of the parent's two views (sym). Each trunk got its own item 38 head (`v27_head.py`, 30,000 steps), then
   item 38's search (prefilter 1.2, proxy head, tuned, chunk 4096) at W=1750 against v28h on 100 fresh dev boards per size
   (prefix 80). Preflight: "34 layer lists, 9780 native starts and their transposes disjoint". 131 inputs hashed into
   `job.json`, pins v28_joint 357363826d617c42..., v28h beffd2fd434d478f.... Final sha256: v31_plain ab6f6dfbe97be3a1,
   v31_plainh 3b2e7e51c54b5d71, v31_copy 3c5bb0d0a5782d29, v31_copyh 5ce266a437f8927d, v31_sym bcfdf822e4c47b17,
   v31_symh d763c66f4a8fe58c (all local, `train/models/`).

   Elapsed by phase (minutes): pairs 1.6; trunks 39.9 / 40.3 / 40.2 (plain / copy / sym); heads 16.8 / 16.6 / 16.6; pilot
   61.3; 3 h 53 min of the 525-minute limit (23:10-03:03; the full stage did not run). A first launch at 23:08 stopped at once
   with "untracked v31 files, refusing to overwrite": the runner had created `train/data/v31/run.log` itself (the job's `tee`
   would do the same). The runner removed its two files and relaunched with the log elsewhere, copied to `run.log` afterwards.

   Held-out paired diagnostics (384 groups per size from the complete archives): reversal fraction / half-difference RMS /
   error against the frozen mean / spread:
   | Size | parent | plain | copy | sym |
   |---|---|---|---|---|
   | 5x5 | 25.8% / .322 / .322 / 1.041 | 25.7% / .334 / .353 / 1.067 | 25.4% / .320 / .327 / 1.043 | 23.6% / .274 / .291 / .969 |
   | 6x6 | 29.5% / .350 / .350 / .930 | 28.9% / .363 / .384 / .965 | 28.9% / .349 / .356 / .937 | 27.1% / .298 / .314 / .863 |
   | 7x7 | 31.1% / .383 / .383 / .897 | 30.9% / .396 / .417 / .931 | 30.9% / .381 / .388 / .904 | 28.6% / .324 / .341 / .826 |
   | 8x8 | 32.8% / .403 / .403 / .836 | 32.3% / .415 / .437 / .873 | 32.3% / .400 / .407 / .843 | 30.5% / .342 / .358 / .769 |
   | 9x9 | 33.3% / .441 / .441 / .862 | 32.9% / .454 / .479 / .905 | 32.7% / .437 / .445 / .871 | 30.7% / .372 / .389 / .789 |
   | 10x10 | 34.6% / .472 / .472 / .891 | 34.3% / .492 / .516 / .940 | 33.8% / .470 / .479 / .904 | 31.9% / .403 / .422 / .819 |
   Head R2 at 30,000 steps, 5x5 ... 10x10 (mean; go needs >= .60): plain .850 / .842 / .837 / .836 / .835 / .829 (.838);
   copy .861 / .854 / .848 / .848 / .847 / .842 (.850); sym .886 / .880 / .875 / .876 / .875 / .870 (.877). v28h: .851.

   Pilot, W=1750, 100 boards per size: every arm and the reference solved 100/100 at every size, so no board was dropped. Both
   replays (summarize.replay and `gen_data path`) agree on every CSV. Mean moves (s/board) 5x5 ... 10x10:
   | | 5x5 | 6x6 | 7x7 | 8x8 | 9x9 | 10x10 |
   |---|---|---|---|---|---|---|
   | v28h (reference) | 102.01 (0.337) | 179.15 (0.542) | 288.45 (0.926) | 429.52 (1.479) | 611.51 (2.259) | 837.71 (3.524) |
   | v31_plain | 101.93 (0.320) | 179.13 (0.545) | 288.35 (0.935) | 429.70 (1.460) | 611.93 (2.259) | 837.97 (3.488) |
   | v31_copy | 101.97 (0.320) | 179.29 (0.547) | 287.95 (0.925) | 429.34 (1.466) | 611.11 (2.252) | 839.21 (3.491) |
   | v31_sym | 101.93 (0.319) | 179.37 (0.542) | 288.07 (0.924) | 429.32 (1.474) | 610.89 (2.245) | 836.45 (3.477) |
   Change against v28h, per size (5x5 ... 10x10), mean of sizes (95% paired bootstrap), worst size, time ratio:
   - v31_plain: -0.078 / -0.011 / -0.035 / +0.042 / +0.069 / +0.031%; mean +0.003% (-0.078 to +0.084); worst +0.069%; 0.993x.
   - v31_copy: -0.039 / +0.078 / -0.173 / -0.042 / -0.065 / +0.179%; mean -0.010% (-0.088 to +0.070); worst +0.179%; 0.993x.
   - v31_sym: -0.078 / +0.123 / -0.132 / -0.047 / -0.101 / -0.150%; mean -0.064% (-0.143 to +0.010); worst +0.123%; 0.991x.
   (8-10 pooled, no vote: plain +0.046%, copy +0.049%, sym -0.111% (-0.254 to +0.028).)
   The rule (mean <= -0.20%, worst size <= +0.50%, time <= 1.03x) is missed by every arm. There is no winner, so the full stage
   (prefix 81) was not generated or run. "pilot missed. Keep v28h."
   Pilot contrasts (report only, subject to selection):
   - copy vs plain -0.013% (-0.086 to +0.065).
   - sym vs plain -0.067% (-0.140 to +0.004); 8-10 pooled -0.156% (-0.283 to -0.028).
   - sym vs copy -0.054% (-0.128 to +0.016); 8-10 pooled -0.160% (-0.294 to -0.023); 10x10 -0.329%.

   Verdict: NOT ADOPTED. v29 (v28_joint + v28h, item 38) stays the default search.
   Reading:
   - Sym did what it was trained to do. Against the parent and against copy it cut reversals by about 2-3 points at every
     size (10x10 34.6% -> 31.9%), and the half-difference and the error against the mean by about 15%.
   - Its spread also fell by 7-9%, so part of that is score compression. Its head fits better (R2 .877 against .838 / .850),
     probably because its scores are smoother.
   - Search barely moved. Sym's -0.06% mean is a third of the rule, and its interval includes zero. Its only hint is at 8-10
     (pooled -0.16% against both controls, intervals below zero), which echoes item 8's large-board half. It is selected
     after the fact and has no vote.
   - Copy kept the parent's scores (error against its own targets close to the parent's) and bought nothing over plain.
   - Plain drifted (error against the mean +5-9%) and was level with v28h: v28_joint's recipe is saturated at this dose
     (items 27, 34).
   - Closer agreement between the two orientations, at this dose, did not buy search quality. No alternative checkpoint, seed
     or width is tried (the design forbids it). One seed.

43. v32: per-size widths at equal time (Dec 18 2026; job 027; designed by Claude in the claude.ai chat, approved by Hayden
   there (Dec 18, 3:43 AM); code `train/v32_dev.py` (its docstring is the rule, fixed before any run), `train/test_v32.py`,
   `beam_gpu.py --warmup`, commit 972243b on main after the v30 merge; files `train/data/v32/` (local: `fit.log`,
   `confirm.log`, `fit/`, `confirm/`); fresh dev boards only, seed prefixes 78 (fit) and 79 (confirm), checked disjoint).
   Why. Item 38's search (v29) runs at W=1750 / 4400 and held equal time only summed over sizes. After item 40 its time
   per size against the plain beam at W=1000 was 1.26 / 1.11 / 0.83 / 0.77 / 0.54 / 0.51x (5x5 ... 10x10). So the small
   sizes ran over the plain beam's time and the large ones far under it.
   Rule (v32_dev.py):
   - Reference: v28_joint plain beam (`--amp --blend 0 --K 12 --retry 0`, MIOpen FAST, default chunk) at W=L, L=1000 and 2500.
   - Arm: v28h with `--prefilter 1.2 --proxy head --tuned --chunk 4096` at W_n(L).
   - Both runs use `--warmup` (board 0 solved once at W=200, untimed and discarded) and v27_dev.even_batch.
   - Time is the arm's seconds summed over the boards kept, divided by the reference's.
   - Fit: 40 boards per size and at most 4 widths, chosen by time alone; moves are never looked at. The first width is
     round50(L x GUESS[n]). While a time is outside 0.94-1.00x, the next width is the last one scaled to 0.97x.
     W_n(L) = the widest width with time <= 1.00x.
   - Confirm: 120 other boards per size.
     - L=1000: mean of the six sizes' changes <= -0.35%, with its 95% paired-bootstrap interval below zero; no size above +0.10%.
     - L=2500: mean <= -0.20%; no size above +0.25%.
     - Both: every size's time <= 1.05x and the summed time <= 1.02x.
     - A pass at both makes the arm at W_n(1000) / W_n(2500) the default search.
   - Item 33's rule for unsolved boards: dropped from both sides; more than 2 at one size stops without a result.
   - Every kept solution is replayed twice (v27_dev.verified_partial).
   Fit: every width tried, with its time against the reference (40 boards):
   | Size | L=1000 (reference s/board) | L=2500 (reference s/board) |
   |---|---|---|
   | 5x5 | 1350 1.076x, 1200 1.015x, 1100 0.924x, **1150 0.962x** (0.132) | 3400 1.046x, 3150 1.004x, **3000 0.972x** (0.284) |
   | 6x6 | 1550 0.894x, **1650 0.942x** (0.311) | 3850 0.903x, **4100 0.960x** (0.658) |
   | 7x7 | 2050 0.830x, 2350 0.925x, **2450 0.955x** (0.736) | 5100 0.837x, **5900 0.971x** (1.673) |
   | 8x8 | 2200 0.809x, **2600 0.956x** (1.339) | 5550 0.849x, **6300 0.963x** (3.113) |
   | 9x9 | 3150 1.010x, **3000 0.982x** (2.648) | 7850 1.037x, **7300 0.980x** (6.275) |
   | 10x10 | 3350 1.131x, **2850 0.967x** (4.121) | 8350 1.130x, **7150 0.970x** (10.028) |
   Fitted widths (5x5 ... 10x10): W_n(1000) = 1150 / 1650 / 2450 / 2600 / 3000 / 2850 (1.15-3.00x L); W_n(2500) = 3000 / 4100
   / 5900 / 6300 / 7300 / 7150 (1.20-2.92x L). Every fit run solved 40/40 and verified.
   Confirm, 120 boards per size. Every run solved 120/120 and verified, so no board was dropped. Mean moves reference ->
   arm, change, shorter / equal / longer, time ratio:
   | Size | L=1000 | L=2500 |
   |---|---|---|
   | 5x5 | 102.58 -> 102.49, -0.081%, 7/111/2, 0.893x | 102.28 -> 102.16, -0.114%, 8/111/1, 0.928x |
   | 6x6 | 177.63 -> 177.15, -0.272%, 28/87/5, 0.919x | 176.63 -> 176.33, -0.170%, 21/94/5, 0.954x |
   | 7x7 | 285.64 -> 283.93, -0.601%, 57/50/13, 1.016x | 283.93 -> 282.16, -0.622%, 63/50/7, 0.984x |
   | 8x8 | 424.02 -> 421.36, -0.629%, 74/26/20, 0.989x | 420.93 -> 418.69, -0.531%, 69/25/26, 0.973x |
   | 9x9 | 614.17 -> 609.15, -0.817%, 85/12/23, 0.928x | 608.95 -> 605.25, -0.608%, 84/12/24, 0.973x |
   | 10x10 | 840.71 -> 834.91, -0.690%, 84/6/30, 0.941x | 835.48 -> 828.11, -0.882%, 90/8/22, 0.970x |
   - L=1000: mean of sizes -0.515% (95% paired bootstrap -0.593 to -0.440%); 8-10 pooled -0.718% (-0.859 to -0.573%); summed
     time 0.948x. "L=1000: meets the rule."
   - L=2500: mean of sizes -0.488% (-0.554 to -0.422%); 8-10 pooled -0.713% (-0.833 to -0.586%); summed time 0.971x.
     "L=2500: meets the rule."
   - The script printed "confirm pass: per-size widths L=1000: 1150 / 1650 / 2450 / 2600 / 3000 / 2850; L=2500: 3000 / 4100
     / 5900 / 6300 / 7300 / 7150".
   Verdict: ADOPTED. On this PC the default search is now v28h with item 38's command, `beam_gpu.py --model
   train/models/v28h.pt --amp --blend 0 --K 12 --prefilter 1.2 --proxy head --tuned --chunk 4096`, at one width per size:
   - in place of W=1000: 1150 / 1650 / 2450 / 2600 / 3000 / 2850 (5x5 ... 10x10);
   - in place of W=2500: 3000 / 4100 / 5900 / 6300 / 7300 / 7150.
   This replaces item 38's W=1750 / 4400. Future gates use it as their reference only when a job says so.
   Reading:
   - Item 38 against the same reference gave -0.378% / -0.357% at 0.905x / 0.946x on other boards. Per-size widths give
     -0.515% / -0.488% at 0.948x / 0.971x, and now every size is at or under the reference's time (largest 1.016x, 7x7 at
     L=1000).
   - The gain is in the large sizes, where item 38 ran far under its time: the widths there are 2.85-3.00x L.
   - 5x5 and 6x6 got narrower than item 38's 1750 (1150 / 1650 at L=1000) and are still shorter than the plain beam.
   - The confirm time ratios at 5x5/6x6 (0.89-0.95x) are lower than the fit's (0.94-0.97x): small-size times are short and
     noisy.
   - One fit and one confirm. The kernels are tuned for this machine, so the widths are for this PC only. web/ is unchanged.
   Elapsed: job 027 03:50-07:37, 3 h 47 min (merge and tests about 20 min; fit 04:10-05:24; confirm 05:24-07:35). Test note: step 0's
   `train/v24_test.py` failed on its timeout assertion in about half of the runs (item 40's clock flake); every other test
   passed.

44. Wide search, 30 random 10x10 boards (report only) (Dec 18 2026; job 031; approved by Hayden in the claude.ai chat; no
   gate, and nothing is chosen from these boards now or later; files `train/data/wide10/` (local) with `REPORT.md`,
   `run.sh`, `report.py`).
   Why. The ~1.245 moves/MD at W=128,000 quoted so far came from Hayden's five scrambles only. This measures the default
   search (item 43) on 30 fresh random 10x10 boards.
   - Boards: `build/Release/gen_data.exe boards 10 30 8510000000000 train/data/wide10/boards_10.txt` (seed prefix 85, new).
     30 distinct boards, none in any of the 357 other `*.txt` files under `train/data/`. MD 608-701, mean 653.2.
   - Search: `beam_gpu.py train/data/wide10/boards_10.txt train/data/wide10/w<W>.csv --model train/models/v28h.pt --amp
     --blend 0 --K 12 --retry 0 --prefilter 1.2 --proxy head --tuned --chunk 4096 --warmup --device cuda --W <W>`.
     W=2850 and 7150 (the 10x10 widths at the plain W=1000 / 2500 budgets) used `--batch 10`; W=32000 and 128000 used
     `--batch 1`.
   - Every run solved 30/30, with no out-of-memory error. summarize.replay found every solution valid and the `gen_data
     path` check agrees for all four runs.
   - moves/MD is total moves / total MD. The interval comes from 5,000 bootstrap draws over boards. s/board covers the
     timed batches (the warm-up excluded); wall time per board including start-up is 5.2 / 10.6 / 50.3 / 176.2 s.
   | Width | Solved | moves/MD (total) | 95% interval | per-board mean ± SD | mean moves | s/board |
   |---|---|---|---|---|---|---|
   | 2850 | 30/30 | 1.2873 | 1.2776-1.2972 | 1.2875 ± 0.0269 | 840.90 | 4.6 |
   | 7150 | 30/30 | 1.2766 | 1.2676-1.2854 | 1.2768 ± 0.0252 | 833.90 | 10.0 |
   | 32000 | 30/30 | 1.2650 | 1.2564-1.2735 | 1.2653 ± 0.0241 | 826.37 | 49.7 |
   | 128000 | 30/30 | 1.2554 | 1.2470-1.2639 | 1.2556 ± 0.0237 | 820.10 | 175.6 |
   Per board, moves at each width:
   | Board | MD | W=2850 | W=7150 | W=32000 | W=128000 |
   |---|---|---|---|---|---|
   | 0 | 643 | 827 | 809 | 809 | 795 |
   | 1 | 672 | 882 | 886 | 876 | 872 |
   | 2 | 656 | 866 | 856 | 848 | 832 |
   | 3 | 663 | 837 | 835 | 829 | 815 |
   | 4 | 627 | 805 | 807 | 793 | 795 |
   | 5 | 628 | 822 | 826 | 808 | 800 |
   | 6 | 608 | 786 | 780 | 784 | 772 |
   | 7 | 624 | 824 | 824 | 816 | 804 |
   | 8 | 655 | 835 | 819 | 805 | 805 |
   | 9 | 628 | 826 | 802 | 796 | 796 |
   | 10 | 673 | 843 | 841 | 837 | 833 |
   | 11 | 677 | 881 | 879 | 859 | 853 |
   | 12 | 623 | 809 | 805 | 791 | 793 |
   | 13 | 661 | 859 | 849 | 833 | 835 |
   | 14 | 661 | 855 | 855 | 841 | 841 |
   | 15 | 660 | 836 | 826 | 822 | 818 |
   | 16 | 664 | 850 | 846 | 840 | 832 |
   | 17 | 676 | 858 | 846 | 838 | 832 |
   | 18 | 661 | 827 | 821 | 809 | 803 |
   | 19 | 701 | 873 | 871 | 869 | 867 |
   | 20 | 659 | 863 | 847 | 857 | 853 |
   | 21 | 674 | 848 | 854 | 834 | 832 |
   | 22 | 687 | 897 | 893 | 875 | 873 |
   | 23 | 613 | 779 | 767 | 767 | 759 |
   | 24 | 641 | 843 | 829 | 835 | 819 |
   | 25 | 666 | 904 | 864 | 862 | 854 |
   | 26 | 631 | 813 | 817 | 805 | 795 |
   | 27 | 692 | 864 | 854 | 858 | 846 |
   | 28 | 643 | 827 | 827 | 817 | 815 |
   | 29 | 630 | 788 | 782 | 778 | 764 |
   Reading:
   - Width still pays all the way. From 2850 to 128000 the total falls 2.5% (840.9 -> 820.1 moves per board). The three
     steps are -0.83% (2850 -> 7150), -0.90% (-> 32000) and -0.76% (-> 128000).
   - 12 of the 90 board-steps are longer, by 2-10 moves.
   - On Hayden's five scrambles the same search at W=128000 (item 39) gave 4,017 / 3,219 MD = 1.248, inside this interval.
     The better estimate for a random 10x10 is 1.255 (1.247-1.264), about 3 min per board.
   - Elapsed 16:24-18:29, 2 h 05 min (runs 16:25:48-18:27:09).

45. Browser solver: the fast search (move-head prefilter) (Dec 18 2026; job 032; code by Claude in the claude.ai chat, asked
   for by Hayden there ("lets update the website now"); no training or selection; NOT published, GitHub Pages stays off;
   files `train/data/web45/` (local)).
   The change (`web/`):
   - `solver.mjs`: `solve(board, {W, prefilter})` with `new Solver(n, score, {scoreQ})` is `beam_gpu.py --prefilter 1.2
     --proxy head`. Each child's proxy = parent score + its change in MD + the parent's move-head output for that move. A
     state's copies within a layer keep the lowest proxy. Only the best ceil(1.2 W) children by (proxy, key) are scored.
     Without `prefilter` nothing changes. `windowIndices` gives the head's 3x3 / 5x5 window indices.
   - `export_onnx_q.py` (new): exports a QNet (v28h) with inputs x, w1, w2 and outputs excess, q.
   - `worker.js`: also loads `model_q.onnx`. It is optional: without it the page offers the plain search only. `scoreQ`;
     the fast search in bench (time estimates) and solve.
   - `index.html`: a "Fast search" checkbox, on by default when `model_q.onnx` loads. Fast presets 200 / 500 / 1750 / 7000
     (plain 100 / 300 / 1000 / 4000).
   - `test_prefilter.mjs` (new). `web/README.md`.
   Claude's sandbox check (Node + onnxruntime-node on the CPU, 8 boards of 6x6 at W=300): the JS search gives exactly
   beam_gpu.py's total moves, plain 1,449 = 1,449 (v28_joint) and prefiltered 1,451 = 1,451 (v28h `--prefilter 1.2 --proxy
   head`), with 0.48x the positions scored. The export's largest |ONNX - PyTorch| was 1.2e-4 (score) and 2.0e-6 (q).
   Step 1 on this PC: `python web/export_onnx_q.py train/models/v28h.pt web/model_q.onnx` (2,400,596 bytes, sha256
   3d9fa7e645f4e10f...). Largest |score - PyTorch| / |q - PyTorch| over 64 random boards:
   - 3x3 7.63e-06 / 1.67e-06
   - 4x4 7.63e-06 / 1.58e-06
   - 5x5 1.53e-05 / 1.55e-06
   - 6x6 1.53e-05 / 1.67e-06
   - 8x8 6.10e-05 / 1.37e-06
   - 10x10 6.10e-05 / 1.31e-06
   - 13x13 1.22e-04 / 1.13e-06
   The export printed "ok: web/model_q.onnx". `node --test web/test_solver.mjs`: 18 pass, 1 todo, 0 fail;
   `node --test web/test_prefilter.mjs`: 8 pass, 0 fail.
   Page timings, measured exactly as item 36:
   - Headed Chrome, RX 9070 XT via `--use-adapter-luid=0,90035`; the page showed "GPU (WebGPU): amd rdna-4" and offered
     "Fast search".
   - The same boards as item 36: `train/data/scramble_9x9.txt` (MD 366) and `scramble_6x6.txt` (MD 150). One browser
     session per board, runs in the order listed.
   - Item 36's driver, copied to `train/data/web45/drive.mjs`, ticks or unticks "Fast search" and types the width.
   - Columns: time = the page's seconds; estimate = what the page showed before solving; scored = positions the network
     scored.

   | board | search | W | moves | moves/MD | time | estimate | net time | layers | scored | calls |
   |---|---|---|---|---|---|---|---|---|---|---|
   | 9x9 | plain | 100 | 518 | 1.415 | 5.4 s | 5.0 s | 5.1 s | 517 | 142,426 | 495 x 384 (9.7 ms), 18 x 256 |
   | 9x9 | plain | 1000 | 494 | 1.350 | 29.8 s | 27.4 s | 26.3 s | 493 | 1,341,300 | 667 x 1408 (26.1 ms), 299 x 1536 (27.4 ms) |
   | 9x9 | fast | 200 | 488 | 1.333 | 6.5 s | 6.4 s | 6.0 s | 487 | 115,923 | 483 x q256 (12.2 ms) |
   | 9x9 | fast | 1750 | 486 | 1.328 | 32.8 s | 32.6 s | 28.2 s | 485 | 1,005,529 | 957 x q1152 (28.8 ms) |
   | 9x9 | fast | 1000 | 492 | 1.344 | 18.2 s | 18.4 s | 15.8 s | 491 | 582,529 | 484 x q1280 (31.7 ms) |
   | 6x6 | plain | 1000 | 196 | 1.307 | 6.2 s | 5.3 s | 5.4 s | 195 | 466,413 | 112 x 2560 (28.0 ms), 61 x 2432, 15 x 2688 |
   | 6x6 | fast | 1750 | 196 | 1.307 | 7.6 s | 8.6 s | 6.3 s | 195 | 396,624 | 188 x q2176 (32.6 ms) |
   | 6x6, CPU | fast | 200 | 202 | 1.347 | 29.2 s | 33.9 s | 29.1 s | 201 | 47,329 | 196 x q240 (147 ms) |
   | 6x6, CPU | plain | 100 | 204 | 1.360 | 28.5 s | 26.5 s | 28.4 s | 203 | 50,150 | ~200 calls of 231-276 (~143 ms) |

   (Calls: count x batch, with the mean time per call; q = the move-head network; a few small calls at the start are left
   out.) The plain rows repeat item 36's v28_joint moves exactly (518 / 494 / 196) and its times within 0.9 s.
   - CPU rows: Chrome with WebGPU off. `--disable-features=WebGPU` alone (twice, once also with
     `--disable-blink-features=WebGPU` and without `--enable-unsafe-webgpu`) still gave WebGPU on the RX 9070 XT. Those
     two extra GPU sessions gave the same moves, with times 2.5 / 2.6 s fast W=200 and 1.5 / 1.6 s plain W=100.
     `--disable-gpu` worked: the page fell back to "CPU (WebAssembly)" (single-threaded, no COOP/COEP), and both searches
     solved with the same moves as on the GPU.
   - Every solution was replayed in the page and again outside it (`replay.py`): 13 solutions (the 9 above plus the two
     extra GPU sessions), 0 bad.
   Ratios (the page's seconds):
   - Fast W=1750 / plain W=1000 (the presets assume about 1.0): 9x9 1.10x (32.8 / 29.8 s), 6x6 1.23x (7.6 / 6.2 s). The 9x9
     one is under the job's 1.25x flag. The presets are unchanged (Claude's call).
   - Fast W=1000 / plain W=1000 at 9x9 (the speed-up per width): 0.61x, with 0.43x the positions scored.
   Reading:
   - In the page the move-head network costs about 1.35x the plain network per position on WebGPU:
     - 9x9: q1280 24.8 us per position against plain 1408 18.5 us;
     - 6x6: q2176 15.0 against plain 2560 10.9 us;
     - net time per scored position 27.1 against 19.6 us at 9x9.
   - That cost covers the head, the int64 window inputs and their gathers; in PyTorch the head is about 0.2 of the
     network's cost per position (item 40). So the 2.3x fewer positions buy only 1.6x less time at equal width.
   - On the CPU the head costs about 8% per position (q240 0.61 ms against ~0.57 ms per position).
   - At small widths on the GPU, call latency dominates: the 6x6 fast W=200 extra sessions took 1.6x the plain W=100 time
     (q256 11.5 ms against plain 256 6.8 ms).
   - One board per size says nothing about which search is shorter (9x9: fast W=1750 486, plain W=1000 494; 6x6 196 both).
     The dev-board numbers are item 43's.
   Elapsed 20:00-20:09.
   Dec 18: fast presets changed to 1.5x (150 / 450 / 1500 / 6000; job 033); 9x9 fast W=1500: 486, 32.6 s (estimate 33.2 s;
   replayed in the page and outside it). That is still 1.10x plain W=1000's 29.8 s: 1.2 x 1500 = 1,800 positions per layer
   are still 2 network calls (q1024, 29.0 ms each, against q1152, 28.8 ms, at W=1750), so the narrower width saved no time
   at 9x9.

46. Report-only evaluation of the default search (Dec 18 2026; job 034; approved by Hayden in the claude.ai chat (Dec 18,
   9:12 PM); no training, selection or code change; code at 1c35441; files `train/data/final46_*`: runner `final46_run.sh`
   (item 37's `final37_run.sh` with the default search), report `final46_report.py` (item 37's method), output
   `final46_report.out` (local)). Same held-out sets as item 37: ALL boards of the DeepCubeA test splits (5x5-8x8) and
   `report_10x10.txt`. Search: v28h `--amp --blend 0 --K 12 --retry 0 --prefilter 1.2 --proxy head --tuned --chunk 4096
   --warmup`, `--batch auto` (items 38, 40, 43), no MIOPEN_* variable set. Widths fixed by the job before any run: item 43's
   widths at the plain-W=2500 budget x 1.6 (rounded to 50) for item 37's W=4000 row, and 8x8 x 6.4 for its W=16000 row:
   4,800 / 6,550 / 9,450 / 10,100 / 11,450 (5x5 / 6x6 / 7x7 / 8x8 / 10x10) and 40,300 (8x8). Run once, every result kept,
   nothing chosen from them. Every board solved and 0 retried in every run; total wall 7,415 s (21:14-23:18). Every solution
   (ours, item 37's v28_joint, Daanbe's net, item 7's baseline and DeepCubeA's published ones) replayed by `final46_report.py`
   (compare.replay); ours again by summarize.replay (1,528 / 1,528 valid, same summed moves). Item 37's numbers, replayed
   again, match item 37 exactly.
   Time = wall s/board as item 37 (start-up and here the untimed warm-up board included); ratio = ours / item 37's
   v28_joint row on the same set; in brackets our timed batches alone.
   | Size | boards | DeepCubeA published: mean, moves/MD | default search: W, solved, mean, moves/MD, s/board | v28_joint plain (item 37): mean, moves/MD, s/board | time ratio |
   |---|---|---|---|---|---|
   | 5x5 | 250 | 101.83, 1.3430 | 4800: 250/250, 102.29, 1.3491, 0.46 (0.41) | W=4000: 102.32, 1.3495, 0.50 | 0.909 |
   | 6x6 | 262 | 176.60, 1.2982 | 6550: 262/262, 177.71, 1.3063, 1.04 (1.00) | W=4000: 178.00, 1.3085, 1.11 | 0.935 |
   | 7x7 | 270 | 283.56, 1.3076 | 9450: 270/270, 279.65, 1.2896, 2.62 (2.58) | W=4000: 280.86, 1.2952, 2.71 | 0.966 |
   | 8x8 | 232 | 425.74, 1.2904 | 10100: 232/232, 422.12, 1.2794, 4.88 (4.83) | W=4000: 424.52, 1.2867, 5.08 | 0.960 |
   | 10x10 report | 50 | (none) | 11450: 50/50, 824.38, 1.2718, 16.12 (15.73) | W=4000: 829.98, 1.2804, 16.36 | 0.985 |
   | 8x8, W=16000 budget | 232 | 425.74, 1.2904 | 40300: 232/232, 419.15, 1.2704, 18.90 (18.84) | W=16000: 420.91, 1.2757, 19.65 | 0.962 |
   No time ratio is above 1.10 (largest 0.985, 10x10), so every comparison with item 37 is at equal time or less.
   Shorter / equal / longer (change in summed moves):
   | Comparison | 5x5 | 6x6 | 7x7 | 8x8 | 10x10 |
   |---|---|---|---|---|---|
   | default vs DeepCubeA | 0 / 194 / 56 (+0.46%) | 20 / 107 / 135 (+0.63%) | 196 / 43 / 31 (-1.38%) | 164 / 26 / 42 (-0.85%) | |
   | default vs v28_joint W=4000 (item 37) | 5 / 243 / 2 (-0.02%) | 41 / 211 / 10 (-0.16%) | 117 / 140 / 13 (-0.43%) | 141 / 62 / 29 (-0.56%) | 35 / 7 / 8 (-0.67%) |
   | default vs baseline W=10000 (item 7) | | | | | 49 / 0 / 0 (-19.68%, 49 boards) |
   | default W=40300 vs DeepCubeA | | | | 198 / 19 / 15 (-1.55%) | |
   | default W=40300 vs v28_joint W=16000 (item 37) | | | | 126 / 79 / 27 (-0.42%) | |
   | default W=40300 vs default W=10100 | | | | 161 / 57 / 14 (-0.70%) | |
   | default W=10100 vs Daanbe W=1000 (4.9 vs 12.6 s/board) | | | | 165 / 27 / 40 (-0.88%) | |
   | default W=10100 vs Daanbe W=4000 (4.9 vs 49.0 s/board) | | | | 84 / 45 / 103 (+0.08%) | |
   | default W=40300 vs Daanbe W=1000 | | | | 200 / 18 / 14 (-1.58%) | |
   | default W=40300 vs Daanbe W=4000 (18.9 vs 49.0 s/board) | | | | 143 / 44 / 45 (-0.63%) | |
   (Daanbe's net in our beam: item 15's runs, times as measured then. 10x10: ours on the baseline's 49 solved boards 823.59,
   1.2719.) Positions scored per board, ours / item 37's: 0.62 / 0.78 / 1.08 / 1.12 / 1.22x (5x5 ... 10x10), 1.12x at the
   16000 budget.
   Reading:
   - At item 37's time or less, the default search is shorter than v28_joint's plain beam at every size: -0.02 / -0.16 /
     -0.43 / -0.56% (5x5-8x8), -0.67% on report_10x10, -0.42% at 8x8's 16000 budget. That is the pattern of item 43's dev
     confirm at L=2500 (-0.11 / -0.17 / -0.62 / -0.53 / -0.88% at the same sizes): little at 5x5/6x6, about half a percent
     from 7x7 up.
   - Against DeepCubeA's published solutions: +0.46 / +0.63 / -1.38 / -0.85% (item 37: +0.48 / +0.79 / -0.95 / -0.29%), and
     -1.55% at 8x8's 16000 budget (item 37 -1.13%). 5x5 and 6x6 are still longer than DeepCubeA's.
   - At 8x8, W=10100 is level with Daanbe's net at W=4000 (+0.08%) at 0.10x its time, and the 16000 budget is 0.63% shorter
     than it at 0.39x.
   - Item 37 ran older code (724fe4f). Item 40 measured the plain beam at 0.971x after v30, so against a rerun of today's
     plain beam these ratios would be about 3% higher (an estimate, not measured): still at most about 1.01.
   - One run on boards used once per adopted search; nothing is tuned or selected on them. The kernels are tuned for this
     PC. README results: one row added.
   Elapsed: searches 21:14-23:18 (2 h 04 min; expected 2 h 10 min).
