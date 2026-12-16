# v28 · Consolidate three updates of v23d into one scorer

**Can we keep the corrections that transfer across training runs and reduce the
ones peculiar to a single sample of boards?** Average the parameters of three
short updates of the same parent, then give that network one matched update on
their combined evidence. The main prediction is that **`v28_joint`** will beat
both a single-source update and the unmodified average. The gate can adopt any
of the six candidates. Keep v23d unless the winner passes both stages.

This is a preregistration. Only the CPU checks below have run. There is no new
mining, architecture, feature, auxiliary head, inference ensemble or search change.
Every candidate runs one ordinary 32-channel, eight-block ExcessNet per position.

## Why this might clear 0.20%

The numbers here are from [items 21, 23, 27 and 30–32](../EXPERIMENTS.md).
All search changes cited used replayed solutions, with 100/100 solved per size
and arm in the pilots and 120/120 in the full comparisons.

* The first violation round exposed under-ranked survivors. Its −0.96% was
  pooled over **8–10**. The second round gave −0.35% averaged over **5–10**.
  These have different denominators. In item 30 the third round still found
  about 56 violations per eligible 8×8 layer, yet even the mixture gave only
  −0.133%. A bigger teacher alone looks unlikely to fix this.
* The best evidence for another ordinary update is item 32. A full-dose
  transposed copy gave −0.175% at W=1000 (95% interval −0.265 to −0.088)
  and −0.154% at W=2500. In item 31 a plain continuation alone gave −0.094%,
  and self vs plain added −0.103%. Self and flip were close in aggregate
  (−0.011% flip vs self), yet at 10×10 they split 47/5/48 shorter/equal/long.
  Much of the correction could be shared while individual rankings vary.
* Item 30's wide teacher reached .724 train vs .549 held-out agreement on
  10×10 with just 20 starts. The standard sets are less skewed, and held-out
  accuracy is still modest. Pooling adds **independent starts** and reduces
  the weight attached to any one small archive. Averaging attenuates
  differences between the three fits. A second pass can correct the scale
  and nonlinear errors of the parameter mean while retaining the full old recipe.

My working prediction is about **−0.22%** for joint at W=1000. As a scale
check, keeping item 32's effect and finding a further 0.09 percentage points
at each of 8–10 would give −0.220% across six sizes. Item 31's self vs plain
at those sizes was −0.126, −0.095 and −0.362%. Recovering a fraction of that
scale is plausible where there are many decisions per solve and the independent
teacher is weak or absent. The old pilots cannot tell us how much transfers.
The main failure mode is that all three fits share the same
wrong judgments. In item 23, averaging scores from different nets did little
for outcome correlation. Item 31 also showed that easier-to-fit pairs can be
worth nothing in search. The search controls below are essential.

## A small CPU check

`python -B train/v28.py --probe` uses the four pinned local checkpoints, one
CPU thread, FP32 inference and only cells and IDs from the standard item 30
archives. For each size, take 24 evenly spaced held-out records (board ID mod
10 = 1), first 32 positions each, all from the top stratum. Center each net's
scores within each record. Compare with the mean of the three centered sibling
scores over the same positions. RMS is in network score units.

| Size | Correlation of merged net with score mean | Merged RMS error | Individual siblings, pooled RMS error | v23d RMS error |
|---|---:|---:|---:|---:|
| 6×6 | .9953 | .0549 | .1797 | .3008 |
| 8×8 | .9913 | .0739 | .2068 | .3262 |
| 10×10 | .9838 | .0999 | .2367 | .3786 |

One network preserves much of the average ranking signal on this sample.
These are correlated positions from a selected part of a beam. The check
measures compatibility only. It uses no outcomes, training or GPU and provides
no evidence of a search gain. It has no role in the gate.

## Frozen arms

[v28.py](v28.py) pins the SHA-256 of v23d and each sibling. Let M be the
elementwise mean of the final states of **v24_self, v24_flip, v25m**,
each 1/3, in this order, using FP64 accumulation and returning FP32.
All three descend from v23d after 4,000 steps (original seeds 240, 240, 0).
The net has no batch-normalization buffers. M is also a candidate on its own.

| Eligible arm | Initial weights | New steps | New weights per size in order self, flip, standard, wide |
|---|---|---:|---|
| v28_mean | M | 0 | none |
| v28_plain | v23d | 4,000 | 0, 0, 0, 0 |
| v28_flip | v23d | 4,000 | 0, 1, 0, 0 |
| v28_pool | v23d | 4,000 | 5/16, 5/16, 5/16, 1/16 |
| v28_old | M | 4,000 | 0, 0, 0, 0 |
| v28_joint | M | 4,000 | 5/16, 5/16, 5/16, 1/16 |

The four new files at each size are `v24/v24_self_*`, `v24/v24_flip_*`,
`wls2_*` (5–7) or `wl3_*` (8–10), and `we_*` (5–10), all under
`train/data`. The first two share 1,825 starts and 58,229 native record
keys. The second changes orientation while preserving the labels and sample.
Count that evidence once. The standard and wide sets add 620 and 385 starts,
30,388 and 9,977 records. Thus 10/16 goes to the two views together and
5/16 to the independent standard sample, roughly proportional to native
record counts. Give the smaller, more heavily fitted elite sets just 1/16.
Every nonzero mixture has **one** additional unit per size, as in item 31.
No cross-mined files. No pair joins different records or sources.

All five updates start with fresh AdamW (weight decay 1e−4), **seed 280** for
all trainer RNGs, LR 2e−4, the existing 500-step warmup times cosine decay,
gradient clip 5, batch 1,024. Use [v24.recipe](v24.py) on the saved v23d
arguments, retaining all 16 original files in order (`lay_8x8` at 1, six
`life` at .25, `wl` and `wl2` at .5, `wls` at 1), its exact and upper
sources, order-only teachers and zero label loss. Append the four columns
above in size order 5 through 10. Each of the 40 files is drawn independently
with probability .5, even at weight zero. Draw 32 records, using all 32
positions in `lay_8x8` and 32 of 128 in the others. Use the same random draws
across updates. Retain the original teacher values for `lay_8x8` and saved
−lifetime/8 targets for lifetime files (elite lifetime for `we`), a gap
strictly greater than 2, temperature 1 and board-level holdout. Evaluate at
2,000 and 4,000, using **only the final state**. Call
`train.run(..., report_korf=False)` directly.

## What the comparisons answer

All contrasts below use the same pilot boards at W=1000 and are descriptive.
Only the comparisons with v23d decide advancement.

| Contrast | Interpretation |
|---|---|
| plain vs v23d | What do the extra steps alone buy this time? |
| flip vs plain, pool vs plain | Increment from one source or from all four on the same draws |
| pool vs flip | Value of reallocating the same total weight to more starts and views |
| mean vs v23d, plain and flip | Does an offline merge compete without new steps? Historical seeds and recipes differ. |
| old vs mean, joint vs mean | Does continuing from M erode or improve its search performance? |
| old vs plain, joint vs pool | Value of starting with M under each matched objective, including the siblings' prior optimization |
| joint vs old | Value of retaining the new supervision during the second update |
| joint vs flip | Main practical comparison against another ordinary round |

A passing plain or flip is eligible for adoption and gives no credit to
consolidation. A joint win without improvements over both flip and old leaves
the mechanism unresolved. With six candidates, pilot selection is optimistic.
The fresh full stage tests one locked checkpoint. Intervals cover board
sampling only, with one new seed and two related historical fits.

## One command for the runner

From the **populated checkout** on the PC with this branch integrated, existing
venv, `build/Release/gen_data.exe`, local teachers and item 27/30/31 files,
run once with the GPU free. A bare linked checkout lacks the ignored inputs.

```powershell
.\.venv\Scripts\python.exe -B -u train/v28_dev.py --device cuda
```

[v28_dev.py](v28_dev.py) runs serially. [v28_data.py](v28_data.py) validates
all 24 extra archives and 18 source lists, including record alignment between
the two views. It checks DCA path starts against TRAIN exports via v24.
The exclusion set includes permitted board lists recursively under `train/data`
and `train/ext`, including previous nested jobs. Each new native start and its
goal-preserving transpose must be distinct from those and every earlier new
start in either orientation. Recheck before accepting a stage. No files under
`data/`, DCA test splits, Korf-50 or `report_10x10` are opened. Exact overlap
with those unread sets cannot be checked without an independent row-hash list.

* Generate with `gen_data boards N count (prefix*10^11 + N*10^9)`.
  Pilot uses **70**, 100 per size 5–10. Generate full only after a pass,
  **71**, 120 other starts per size. No use of 72–74 or replacement seeds.
* Run the unchanged beam with AMP, K=12, blend 0, retry 0, one view, prefilter
  off. Require every row, exact stored length, unique in-range IDs and finite
  positive times. [v18_dev.verified](v18_dev.py) runs `summarize.replay` and
  `gen_data path` (`sp::verify`) and checks the C++ starts, IDs and lengths.
  Report solved/attempted, mean, moves/MD, median ratio and seconds per board.
* Apply [v25_dev.decide](v25_dev.py) unchanged. For each size take 100 times
  the change in the sum of lengths divided by v23d's sum. Average those six
  percentages equally. The paired bootstrap resamples within size, 5,000
  draws, seed 18, percentile 95% interval. Time ratio uses total seconds.
* **Pilot** W=1000, mean ≤ −0.15%, worst size ≤ +0.50%, time ≤ 1.10×.
  Among passers minimize the unrounded mean, breaking exact ties by arm name.
* **Full** runs v23d and the unchanged winner at both widths. Include plain
  again for attribution at W=1000 if different. Require W=1000 mean ≤ −0.20%
  and interval upper endpoint < 0, W=2500 mean ≤ −0.10%. At **each** width
  require worst size ≤ +0.50% and time ≤ 1.05×. No second choice.

### Time and stopping

| Work | Basis | Minutes |
|---|---|---:|
| Five updates | Items 31 and 30 took about 29 and 34 min for 22 and 28 files. Extrapolate 45 min for 40, including zero-weight draws. | 225 |
| Pilot | Item 31 took 82 min for five nets. Allow 17 per net for seven. | 119 |
| Full | Item 32 took 131 min for two nets at both widths. Allow 21 extra for plain at W=1000. | 152 |
| Setup, hash checks, replay overhead and margin | Cached inputs, no new builds | 14 |
| **Total including full** | **8 h 30 min** | **510** |

Hard limit **780 active minutes** (1.53× estimate), including the 180/420
minute pilot/full limits. No GPU time or peak memory was measured here.
Forty files resident at once may increase peak memory. Stop on missing or
changed inputs, bad data or overlap, a worker failure, nonfinite weights/loss,
wrong checkpoint, replay failure, timeout or a missed gate. No smaller batch,
proxy-based cuts, extra attempts with new seeds or post hoc rescue.

For an interruption, after the previous worker exits, rerun the same command.
`train/data/v28/job.json` records SHA-256 hashes of the code, generator,
inputs, generated boards, models and logs, plus each verified CSV and gate
decision. The journal is replaced atomically. Reuse requires matching hashes,
and saved solutions are replayed again. Only an unfinished update or search
needs recomputing. The timer carries across restarts and reserves up to one
minute ahead during a worker wait. Checkpoints go to `train/models/v28*.pt`.
No command publishes a model. A missed gate exits nonzero and keeps v23d.

CPU tests run with `python -B train/v28_test.py` (optional positional path
to `gen_data` if built elsewhere). They use stand-ins for all optimizer and
GPU work and a tiny real double replay when the binary is present.

## Draft entry for EXPERIMENTS.md

Use the next free item number after v27. This draft records the design only.

> **v28. Consolidation of v23d updates** (design Dec 15 2026, branch
> `codex/v28-design`, [design](train/V28_DESIGN.md)). Average the parameters
> of v24_self, v24_flip and v25m. Test the mean itself, plus four 4,000-step
> updates crossing v23d or the mean with old or pooled supervision, and one
> matched v23d update using flip alone. Seed 280. Pooled extra weights per
> size for self / flip / standard / wide are 5/16, 5/16, 5/16, 1/16. All six
> can advance. CPU compatibility check on 24 held-out records × 32 top
> positions per size gave centered score correlations .9953 / .9913 / .9838
> for the single merged net vs the mean of the three scores at 6/8/10.
> No outcome or search inference from this check. Predeclared v25 gate vs
> v23d, fresh dev prefixes 70/71, lowest passing pilot mean advances.
> **Pending runner.** Record branch SHA, elapsed time, solved/attempted and
> both replays, per-size and mean changes, intervals, time ratios, pilot
> contrasts, winner and full result or stopping reason. v23d remains current.
