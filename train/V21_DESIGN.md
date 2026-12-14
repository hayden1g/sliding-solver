# v21 · Do clearer lifetime comparisons improve search across seeds?

**Give v20a a short, full-network update on the existing wide layers.** Keep the old
losses and give extra weight to lines alive after 32 layers versus those dead by 7.
Compare with an equally long continuation at the old dose. If search improves,
run two matched trainings from scratch and repeat the update on the new parent.

The candidate is always `v21.pt`. Keep v16s on a miss. This is a design with
**no v21 GPU results**. Expected cost on one RX 9070 XT is 79–85 minutes to the
first decision and about 9½ hours through confirmation.

## Reading item 21

My bet is that **some of the 10×10 effect is real**, with weak evidence for a
general improvement across sizes. I would not budget on reproducing −0.33% exactly.
The evidence below is from [EXPERIMENTS.md](../EXPERIMENTS.md), especially items
12–14 and 17–22. Code references use `9d8a59d`.

| W=1000, 60/60 verified per net per size | v20a vs v16s | Shorter / tied / longer | Share of baseline moves |
|---|---:|---:|---:|
| 8×8 | +0.147% | 29 / 4 / 27 | 22.5% |
| 9×9 | −0.151% | 30 / 2 / 28 | 32.4% |
| 10×10 | −0.698% | 38 / 4 / 18 | 45.2% |

The 10×10 contribution is about −0.315 percentage points of −0.331 pooled.
Together 8 and 9 improved only about 0.03% by summed moves. Equal weighting of the
three percentages would give −0.234%. The original pooled 95% paired bootstrap
[−0.583%, −0.064%] is evidence against a board-sampling fluke **for those two
checkpoints**. All other pilot conditions passed, including 0.995× time. The
−0.40% cutoff failed, and no full result or wide comparison exists.

Both trainings used seed 0. With more files `train.py:542–550,604–621` consumes
more NumPy draws for file inclusion and more device RNG draws for records and
subsets. Even the sequence of old examples changes. Items 14 and 17 saw shifts
up to roughly 0.5–0.6% at an unchanged size and 0.3% pooled. Those are rough
comparisons with possible transfer, and cannot estimate a seed standard deviation.
More starts with v20a alone cannot settle this. A fresh scratch pair below isolates
the weight change at another initialization and data order.

### What was learned

- `beam_gpu.py:479–491,503–527` sorts by board, score, hash. Zero-based ranks
  0–999 would survive truncation **of these candidates**. A real W=1000 run
  soon has different parents, duplicate history and competing states. A violation
  may never be generated there. A shared child keeps every generating parent
  alive in the link graph. Lifetime measures survival under this scorer, including
  merges. It gives neither an optimal distance nor a guarantee of improving a path.
- `layers.py:98–121,139–162,229–248,265–279` caps at 64 and credits lines reaching
  the last stored layer with 64. Requiring at least 32 real later layers protects
  the ≥32 decision, though some 64s are censored. Each record samples 64 top,
  up to 32 violations, then fills to 128 from the remaining low ranks. That last
  stratum can include more violations. In the original 8×8 layers on average
  55.9 of 2,981 below the cut survive 32. The enriched record has 30.6% long-lived
  positions overall, against about 5% in the layer. A new model can beat the mining
  model simply by disagreeing with it on this selected distribution.
- At 8×8 the W=128 check solved 9,600/9,600. The mean **within-record** difference
  was −2.11 moves against all top positions, −2.88 against short-lived top positions.
  Long-lived top and violations were almost tied relative to the record mean
  (−1.84, −1.85), while the other below-cut group was +1.37. The useful distinction
  looks like survival, with no reason to promote low rank itself. The 0.19 s.e.
  uses 296 contributing records from a sample spanning 97 starts
  (`layers.py:468–514`). It ignores within-start dependence. The last third
  supplied 159 of 296 comparisons and a larger contrast (−2.64 vs −1.38 in the
  middle). Thirds here use the last **sampled** depth per board. These restarted
  upper bounds share v16s's biases. They do not measure the marginal value of a
  beam slot. There was no equivalent 9×9 or 10×10 violation rollout check.
- The trainer sees only cells and `t = −life/8`. Its strict `t_i + 2 < t_j`
  means **at least 17 layers**. Descent on `softplus((h_i − h_j)/tau)` lowers
  the longer-lived position's score. All qualifying pairs in a drawn batch vote,
  including within-side comparisons. Neither `rank` nor `stratum` selects the loss.
  `layer_pairs` counts this same broad comparison on full records, with held
  starts `board % 10 == 1` (at most 2,000 records) and a 1,000-record training
  diagnostic (`train.py:177–228,316–323,385–392`). v16s's .490/.489/.478 is
  depressed by the sampling. A held increase alone can conceal a loss within
  a group, as in item 12.

| Size | Records before split | Full quota of 32 | Expected training visits per record | v20a held / train | Extra visits in v21 |
|---|---:|---:|---:|---:|---:|
| 8 | 14,625 | 80.2% | 36.5 | .657 / .706 | 4.9 |
| 9 | 21,532 | 76.7% | 24.8 | .659 / .715 | 3.3 |
| 10 | 30,664 | 67.4% | 17.4 | .683 / .719 | 2.3 |

Each file gets 30,000 × .5 × (1,024 / 32) = 480,000 expected draws, divided here by
approximately 90% of the records. There are 270 training starts and 30 held per
size. Training samples a fresh 32 of 128, so a particular pair co-occurs with
probability (32/128)(31/127) ≈ .061 per draw. This differs sharply from v17's
552–755 visits to fixed groups of 32. The held curves (.526 → .608 → .657
at 8 and .572 → .637 → .683 at 10, steps 2k/10k/30k) and gaps .036–.056
support generalization on these files. They leave room for some memorization.
v16a's .849 held vs .972 train and flat search are a warning against selecting
on these curves. Teacher loss rose .2288 → .2438 and 10×10 teacher agreement
fell .825 → .802. Held agreement barely moved on lay (.974 → .972) and
life at 8/9/10 (.812/.820/.831 → .819/.818/.822). The extra signal already
competes with existing supervision.

**Why the split by size?** The 10×10 file has twice the records per start and
the smallest observed gap, despite fewer violations per layer (46.2 vs 55.9)
and nearly the same share of survivors below the cut (about 27%). It gets greater
variety per draw. Its local teacher is an older six-net ensemble on one source,
while 8×8 has a native teacher on three sources plus `lay_8x8`. A survival
signal could correct more errors at 10 and conflict more at 8. Item 13 also
found the strongest lifetime gains at 10. Larger depth gives more opportunities
for these choices to compound, but wider search does help at 8 (item 17), so
saturation is a poor explanation. Sampling noise could still explain the size
interaction. Check the signs separately across seeds and the four groups below.

## Options by expected gain per GPU hour

1. **Chosen. Reweight the clearest pairs in a short continuation.** About 19
   minutes per update, zero build time and no extra search work. Gives a matched
   continuation control and enough budget to repeat training. It can fail if the
   remaining errors involve parts of the search v16s never visited.
2. **Refresh on-policy.** Build 150 fresh starts per size at 8–10 with v20a,
   W=4000, cutoff 1000, long 32, cap 64, every 8, 128 positions. Mix old and
   new records equally by draw within each size at fixed weight .25, then update
   all blocks for 4k steps. About 83 minutes just to collect, then 19 to update.
   This could find new errors, but v15b's second lifetime round moved 9/10
   only −0.17% pooled at W=1000. A refresh also changes the examples and teacher
   together. More of the same v16s data is lower priority given the modest gaps.
3. **Train for a wider cutoff.** Build v16s W=8000 against 2500 on 100 starts
   per size, long 32. Mix with the original files at equal draw probability
   and train from scratch at .375 per size. Roughly 1.7–1.9 h building if cost
   scales by 1.85–2, plus about 2.4 h training. This may suit W=2500 better. It
   reduces board diversity per hour, and item 12 found no general advantage to
   wider lifetime labels. A cutoff of 500 would move the emphasis toward a
   different operating point. First measure transfer to 2500 directly.

No new 5–7 files this time. Item 14 supports coverage there, but these sizes
already have lifetime and local supervision. More independent .25 files would
add .375 expected weight and change the random streams again. Protect all three
with verified search. No new rollout labels after v17–19. The v19 update barely
changed margins (0.5–1.5% RMS), which motivates updating **all** blocks here.

## Fixed treatment and controls

[The training arms](v21.py) read the arguments from the owner's final `v20a.pt`.
Use the same 32 channels, eight blocks, local teachers, original layer files,
order, gaps, subsets and probabilities. Keep the lifetime labels. On **the same
draw** from `wl_NxN`, add

```text
P = {(r,i,j) in the batch | life[r,i] >= 32 and life[r,j] <= 7}
extra = b_N * sum_P softplus((h[r,i] - h[r,j]) / teacher_tau) / max(1, |P|)
```

Use `b_8 = .125`, `b_9 = b_10 = .25` on top of the original .25 broad loss
at each size. The extra mean has its own denominator. It reinforces a subset
of existing pairs, excludes ambiguous middle lifetimes and makes no distinctions
among saturated survivors. Include long winners on either side and short losers
on either side. Otherwise reversing the miner's preference would always pay.
The mask uses only `t` after checking the scale. No second forward pass, new
examples, rank input or new sampling. Original `layers_loss_*` logs still measure
the unweighted broad losses. Total loss includes the bonus.

Give 8 a smaller increase because its file already has the highest reuse and
native supervision. Keep 9 at the higher dose because it has no local teacher
and the primary gate requires improvements away from 10. With independent
probability .5 the expected total wide-layer coefficient goes from .375 to
.6875, beside .75 for the six ordinary lifetime files and .5 for `lay`.
These coefficients do not predict gradient norms. Uniformly doubling all pairs
would also amplify comparisons within the long-lived group, for which there is
little rollout support. A weight of 1 per file risks the interference seen in
v17b. This is one prespecified dose, with no search over weights.

| Stage and checkpoint in `train/models/` | Initialize from | Training RNG | Steps | Wide-layer treatment |
|---|---|---:|---:|---|
| Pilot `v21_plain.pt` | v20a | 210 | 4,000 | .25 only |
| Pilot `v21.pt` | v20a | 210 | 4,000 | .25 plus bonus |
| Full `v21_zero.pt` | scratch | 21 | 30,000 | draw and score all three, multiply losses by zero |
| Full `v21_quarter.pt` | scratch | 21 | 30,000 | .25 only |
| Full `v21_repeat.pt` | v21_quarter | 211 | 4,000 | .25 plus bonus |

Warm starts load weights only. Restart AdamW with base LR 1e−4, weight decay 1e−4,
clip norm 5, same 500-step warmup times cosine decay over the shorter run.
A continuation from v16s would spend steps acquiring the first round again.
v20a already orders many of these pairs and still showed progress late.
The plain continuation tests whether extra training alone suffices. Both scratch
arms use v20a's original LR schedule. Within each matched pair file order, initial
state and RNG consumption agree by design. The zero control targets the v16s
objective with v20a's draws. The miner is still the old fixed v16s in all runs.
Report every 2k steps. Only final checkpoints count. No intermediate selection.

`v21.py` also prints long-versus-short correct/total counts in four groups
on up to 512 evenly spaced records per file per split, with fp32 scores. Use
`rank >= 1000` even for survivors in the random fill. **Rescue** compares a
below-cut survivor with a top short line. **Protect** reverses the sides.
The other two compare within each side. Read these alongside old teacher and
life diagnostics. Better rescue with collapsing protection suggests indiscriminate
promotion. These are checks of the proposed mechanism and decide nothing.

## Decisions on fresh dev starts

[The runner](v21_dev.py) uses `gen_data boards N COUNT SEED OUT`. The seed for
index i is `prefix * 10^11 + N * 10^9 + i`. Prefix 45 is pilot, 46 is full,
47 unused. No new training starts. Reject malformed or duplicate starts, matches
with the item 21 wide-layer starts and overlap between stages. No benchmark,
Korf-50, DCA test split (sheet row divisible by four) or `report_10x10` input.
The existing `path_dca_*` SPD1s must be the original **training** exports.
The runner disables `train.py`'s normal Korf reporting for every v21 arm.

| Stage | W | Sizes | Starts per size | Nets |
|---|---:|---|---:|---|
| Pilot | 1000 | 8–10 | 60 | v16s, v20a, v21_plain, v21 |
| Full | 1000 | 5–7 | 100 | v16s, v21 |
| Full | 1000 | 8–10 | 100 | All seven, including the three fresh-seed nets |
| Full | 2500 | 8–10 | First 80 of the full 100 | v16s, v21 |

Use `beam_gpu.py BOARDS CSV --model CKPT --amp --blend 0 --W W --K 12 --retry 0
--device cuda --count COUNT`, default cap, chunk and auto batch. Every run must
solve and verify **every** board. The beam replays, then [v18_dev.verified](v18_dev.py)
checks IDs, validity, finite positive times, tile moves with `summarize.replay`,
and an independent `gen_data path` (`sp::verify`) replay. It checks starting
cells, IDs and lengths, deriving lengths from the strings. No rescued failures
or solved-only selection. Record solved/attempted, mean, ratio of sums to MD,
median per-board ratio, seconds/board and paired shorter/tied/longer.

Use `100 * (sum candidate / sum reference − 1)`. Pool **sums over 8–10**,
including for all control contrasts. Time ratios sum the same sizes' batch
seconds excluding startup. Use v18's paired 5,000-draw 95% percentile bootstrap
(seed 18), resampling starts within each size with both paths together.
Apply thresholds to unrounded values. Everything in the following list is required.

1. **Pilot.** v21 vs v16s must reach ≤ −0.40% pooled, strictly shorter at ≥2
   sizes, no size above +0.50% and time ≤1.10×. Also require ≤ −0.10% pooled
   vs v20a and strictly shorter pooled than v21_plain. This small incremental
   screen prevents advancing solely on a favorable rerun of the parent. It may
   reject a modest improvement. Stop on a miss before either scratch run.
2. **Full W=1000.** The unchanged pilot v21 vs v16s must reach ≤ −0.65%
   pooled, upper 95% endpoint <0, ≥2 of 8–10 at ≤ −0.50%, no size 5–10 above
   +0.50%, time ≤1.05×. Repeat the incremental requirements against v20a and
   v21_plain on these new large boards.
3. **Full W=2500.** Require ≤ −0.30% pooled vs v16s, no size above +0.50%,
   time ≤1.05×. A narrow-only improvement fails. Item 13's 9×9 gain disappeared
   at W=4000. Here the test covers 2500 only and only for the primary checkpoint.
4. **Second training seed.** At W=1000 v21_repeat must pass the v18 pilot
   thresholds against v21_zero on all 100 large starts per size and be strictly
   shorter pooled than v21_quarter. The second seed can veto a result and can
   never replace the primary. No averaging models or taking the best seed.

These retain [v18's search thresholds](V18_DESIGN.md) and add controls. The full
counts use one full batch per size at W=1000 and two at W=2500 to make room for
the scratch pair. Compared with v20's planned 120, expect about 10% and 22%
larger board standard errors respectively at equal variance.

**Separate question about item 21.** On the same full starts report v20a vs
v16s and v21_quarter vs v21_zero, with both intervals and size splits. Call the
direction replicated if both upper endpoints are negative. Two negative estimates
with an interval crossing zero are suggestive. A sign reversal weakens the case
for a reproducible gain. This diagnosis does not gate v21. A pilot failure gives
only a fresh-board check for the old pair and leaves the seed question open.
Even after a pass, two initializations with a common miner and corpus cannot
estimate a population seed interval. The original pair has mismatched draws.
The new pair estimates the benefit of adding this supervision, including its
position distribution. It does not isolate sampling from lifetime labels. The
equal-duration bonus ablation is on the original parent only.

## Owner commands and time budget

Run in Git Bash from the repo root using the original local v20a environment.
Need `build/Release/gen_data.exe`, `train/models/{v16s,v20a}.pt`, the six v9/v3
ensemble checkpoints and the original training files under `train/data/`.
These are `exact4.bin`, the eleven upper-path files, `lay_8x8.npz`, six
`life_NxN.npz`, three `wl_NxN.npz` and their `wl_boards_NxN.txt`. The trainer
reads the source order and settings from `v20a.pt` and resolves local basenames
under those directories. The original external `dca:FORK` and `8=PATH` teacher
paths recorded there must still resolve. Leave the fork and weights outside the
repository. No external download or violation rebuild.

```bash
set -euo pipefail
export MIOPEN_FIND_MODE=FAST
py=.venv/Scripts/python.exe
"$py" -B train/v21_test.py build/Release/gen_data.exe
mkdir -p train/data/v21
"$py" -u train/v21_dev.py pilot --device cuda 2>&1 | tee train/data/v21/v21_pilot.log
# Reached only after a pass.
"$py" -u train/v21_dev.py full --device cuda 2>&1 | tee train/data/v21/v21_full.log
```

The runner calls `python -u train/v21.py NAME --device cuda` serially in the
table order. Logs alongside checkpoints use `NAME_log.json`. Boards and CSVs
live in `train/data/v21/v21_pilot/` and `v21_full/`. A pilot invalidates the old
`v21_pass.json` before starting. A pass binds the device, inputs, pilot boards,
v21 and v21_plain by SHA-256. Full checks before and after. Failures, changes or
timeouts give no pass. Record an actual run, including a miss, as the next item
of `EXPERIMENTS.md`.

| Work, minutes on one RX 9070 XT | Pilot | Additional full |
|---|---:|---:|
| Continuations at 4/30 of item 21's 141.7 min | 37.8 | 18.9 |
| Two 30k runs, both paying for all layer draws | — | 283.4 |
| W=1000 large, 4 × 60 then 7 × 100 at 8.85 s per triplet | 35.4 | 103.3 |
| W=1000 small, 2 × 100 at 1.97 s per triplet (item 17) | — | 6.6 |
| W=2500, 2 × 80 at an estimated 3.48 + 7 + 11.44 s | — | 58.5 |
| Allowance for startup, hashes, diagnostics, extra loss, timing variation and replay | 6–12 | 15–30 |
| **Expected** | **79–85** | **486–501** |

Total **9.4–9.8 h**. The large W=1000 estimates use 1.45 / 2.9 / 4.5 s per
board. W=2500 uses item 17 with 9×9 interpolated. Cold kernels and throughput
are uncertain. Stage guards are 90 and 510 minutes. Do not reduce counts or
relax gates to finish. The CPU test uses fixtures, disables optimizer updates
and exercises both replays when given the generator.
