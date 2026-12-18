# v31 · Distill the average of two orientations into one scorer

**Hypothesis.** Some of the differences between v28_joint's rankings of a
beam layer and its transpose are errors that a short update can remove.
Teach each orientation the same **relative scores**, averaged over the two
views of the frozen parent. If this helps, we get part of the benefit of
averaging while paying for one ordinary evaluation at search time.

I predict `v31_sym` will win the pilot, with a real risk that it falls
short of the stricter full gate. Keep v29 unless the single winner passes
both stages. This preregistration includes CPU checks only. No new training,
head fit, GPU run or gate search has taken place.

## Why try this now?

* In [item 8](../EXPERIMENTS.md), averaging v10's scores across the
  transpose at W=1000 gave −0.37% at 8×8 and −0.72% at 7×7, but +0.18% at
  6×6 and +0.09% at 10×10. Plain W=2000 beat the two views at 8×8.
  The sign varied, the samples were small and the network has since changed.
  Even a partial gain would be interesting **if obtained at no extra search cost**.
* Item 31 is the warning. Training on transposed lifetime examples was
  level with training on the originals (−0.011%, interval −0.096 to +0.076).
  Re-mining at the other cutoff cost +0.166% against those copies.
  v28_joint already trains on both orientations. Those examples compare
  lifetimes more than 16 layers apart. They leave many close scores free
  to disagree. Here every sampled position gets a target and the difference
  between scores is what matters, including among equally long survivors.
* Item 34 found −0.254% in the pilot from averaging three nearby fits in
  weight space. Its pooled continuation was level with the average
  (−0.012%, interval −0.098 to +0.074). More steps alone are a weak bet.
  The Dec 17 sandbox found a poor weight match with a transposed twin.
  Averaging **outputs on aligned cells** requires no channel alignment.
* Items 19–24 and 30 show that fitting small, fixed sets can hurt search
  and that proxy agreement can improve without a search gain. Use all the
  paired item 31 layers, retain the 40 original files and teachers, and
  judge only by the fixed search. Item 33's prefilter can change which
  mistakes matter, so every comparison uses item 38's search on both sides.

These precedents are dev comparisons. Items 37 and 39 are report only and
play no part in choosing an arm, dose, prediction or gate.

## A CPU check of the premise

`python -B train/v31.py --probe` runs the pinned v28_joint in FP32 on one
CPU thread. Take 48 evenly spaced held-out `v24_self` records at each size
(board ID mod 10 = 1). Shuffle each record's 128 positions and partition
into eight groups of 16 as below. The two orientations reverse a pair
when their score differences have opposite signs. Count all 120 unordered
pairs per group in the denominator. Spread is the RMS of the centered
scores, shift the RMS change to either side from taking the mean.

| Size | Reversed pairs | Spread | Shift to mean |
|---|---:|---:|---:|
| 5×5 | 25.95% | .987 | .321 |
| 6×6 | 29.02% | .915 | .352 |
| 7×7 | 30.66% | .965 | .377 |
| 8×8 | 32.47% | .897 | .407 |
| 9×9 | 33.39% | .884 | .437 |
| 10×10 | 33.79% | .898 | .462 |

The units are network scores. These correlated samples establish that
the proposed targets differ materially. They cannot tell which ranking
is better. The symmetry preserves the goal, tile distances and legal
paths, so a common ranking is plausible. The native search selected
the positions, which can favor one orientation systematically.

## Frozen arms and predictions

All three trunks start from `v28_joint.pt` and can advance. Forecasts are
percent changes in summed solution lengths averaged equally over sizes,
against `v28h.pt` at the same width, before pilot selection.

| Arm | Extra training objective | W=1750 | W=4400 |
|---|---|---:|---:|
| `v31_plain` | No extra gradient | +0.03% | +0.02% |
| `v31_copy` | Preserve each view's own centered parent scores | 0.00% | 0.00% |
| `v31_sym` | Fit both views to the mean of their centered parent scores | −0.21% | −0.14% |

I expect the old recipe to be near saturation (items 27 and 34) and copying
to resist drift. For sym my W=1750 forecast by size 5–10 is −0.06, −0.12,
−0.21, −0.26, −0.28, −0.33%. This assumes a small gain where the two views
already agree most, rising to roughly the scale of item 8's 8×8 effect
where the shift is largest. The two views can share errors, and the old
10×10 result gives particular reason for caution. I discount the effect at
the larger width by about a third, as in item 34's full comparison.
I expect about 1.00× summed time and held-out head R² near .85 for all
three. These estimates do not affect selection.

### Data and loss

[The archive builder](v31_data.py) reuses the six `v24_self_NxN.npz`
files. No new training starts or searches. The native archives have
1,825 starts and 58,229 layers. Within each size use NumPy
`default_rng([310, n]).permuted(..., axis=1)` to permute each layer
independently, then partition into disjoint groups of 16. Preserve the
original board ID. Of the original layers, 52,373 are training and 5,856
held out. This gives 418,984 training groups and 46,848 held-out groups.
A group never mixes depths, boards or sources.

For each group write 32 columns in this order, the native 16 followed by
their exact goal-preserving transposes in the same order. Use
`beam_gpu.transpose_cells` on the sampled cells, including tile relabeling.
Cache both sets of raw FP32 parent scores in `t`, in inference mode.
The trainer draws 32 intact groups per auxiliary file when selected.
Since its subset size equals the row width, it never shuffles apart the
two halves. Independently drawn self and flip records in the original
recipe are never assumed to align.

Let C subtract the mean of **each half of each row separately**. Write
a and b for the two centered parent vectors, u and v for the centered
student vectors, and m = (a+b)/2. Each drawn auxiliary file contributes

* plain — zero
* copy — 0.5 × mean of the squared errors of (u,v) against (a,b)
* sym — 0.5 × mean of the squared errors of (u,v) against (m,m)

The mean covers all 32 columns and all rows. Centering discards arbitrary
score offsets. Both nonzero arms anchor the common component (u+v)/2 to
m with the same weight. They differ only in the target for (u−v)/2, which
is (a−b)/2 in copy and zero in sym. A constant scorer loses the common
component. From the probe, the initial sym cost is about .05–.11 per
file when drawn, or about .235 summed per step at probability .5.
That is roughly 6% of item 34's last joint training loss of 4.28, a
scale check only. The gradient share can be different.

Use [train.run](train.py) with `report_korf=False`, the original arguments
validated through [v28.recipe](v28.py), and the callback in [v31.py](v31.py).
Keep all 40 layer files and weights in order, including self / flip /
standard / wide at 5/16, 5/16, 5/16, 1/16 per size. Keep the original exact
and upper files, zero label and consistency weights, order teachers at
4–8 and 10 and no teacher at 9. Retain the original lifetime targets,
strict gap >2, temperature 1 and random 32 of 128 where available.
Append six files in size order with `@0@0.5` in every arm. Their standard
pair loss has zero weight. The trainer still logs its unweighted diagnostic,
which compares across halves and does **not** measure the auxiliary loss.

Seed **310**, identical source and subset draws, batch 1,024, every layer
file drawn independently with probability .5. Fresh AdamW, weight decay
1e−4, LR 2e−4 with the existing 500-step warmup times cosine decay, clip 5.
Run **3,200 steps** to cover the extra six files and three head fits within
the limit. Evaluate at 1,600 and 3,200. Only the final checkpoint counts.
All trunks retain 12 input planes, 32 channels and eight blocks.

### What a result means

Report all three paired pilot contrasts and their intervals. Sym vs copy
tests removing orientation disagreement at matched regularization strength.
Copy vs plain measures protection from drift. Sym vs plain measures the
total effect of the new term. On 384 evenly spaced held-out groups per size
from the complete archives, log the parent and student's spread, reversal
fraction, half-difference RMS and error against the frozen mean. These
groups differ from the small probe, which shuffled only its sample.
I expect sym to reduce reversals and error against the mean relative to
copy. A drop in spread alone could just be score compression.

A full sym pass with shorter pilot solutions than both controls and reduced
disagreement supports the hypothesis. A win shared with copy leaves simple
anchoring plausible. A winning control earns adoption on its own merits.
If sym reduces disagreement but misses, symmetry at this dose did not
buy enough search quality. If it fails to change the diagnostics, this
update did not establish whether closer agreement would help. A failed
head, timeout or invalid data gives no search conclusion. No alternative
checkpoint, second choice, new seed or changed width after a miss.

Only the winner is tested on fresh full boards. The pilot contrasts are
descriptive and subject to selection. The intervals measure board sampling
with one trunk seed and one head seed. Untested are other doses, longer
updates, new prefiltered layers, teacher replacements, Bellman or rollout
targets, further weight averaging, the plain beam, the browser, very large
widths and other hardware. The gate measures a trunk with its own trained
head and cannot separate their effects.

## One command for the runner

Use the populated checkout on the owner's PC, with the existing venv,
`build/Release/gen_data.exe`, training archives, teachers, item 38 head
and log, and the warmed `train/data/miopen_tuned/` cache. From the repo
root with the GPU free, run

```powershell
.\.venv\Scripts\python.exe -B -u train/v31_dev.py --device cuda
```

[The runner](v31_dev.py) launches one worker at a time. [v31.py](v31.py)
pins SHA-256 values for the trunk, reference head and all eleven teacher
checkpoints. At startup it hashes the runner, workers, imported repo
code, generator and training inputs. `train/data/v31/job.json` records
these hashes, actual time by phase, completed output hashes, diagnostics
and decisions. It is replaced atomically. Generated files and search
CSVs are under `train/data/v31/`. Final trunks and heads plus their logs
are under `train/models/`.

If interrupted, wait for the prior worker to exit and repeat the same
command. Only a completed, journaled task can be reused. An unfinished
training worker restarts from its original input. Search reuse requires
an intact CSV and stamp matching the exact command, model SHA-256 and
board SHA-256. Recheck both replays on reuse. Changed inputs, missing or
changed sealed files, inconsistent decisions, invalid solutions, nonfinite
loss or parameters and worker failures stop the run. A gate miss or head
no-go exits nonzero. Nothing publishes or replaces v29.

### Sources and exclusions

Use [v28_data.validate](v28_data.py) for source counts, metadata,
lifetime labels, ranks and aligned keys of the 24 pooled archives.
The new groups come solely from already allocated training files.
`checked_starts` reads permitted board lists recursively in `train/data`
and `train/ext`, including v28's own dev sets. It verifies four DCA path
binaries against their TRAIN exports. The seven other upper-bound binaries
must have their starts in the permitted lists, which include multiple
exports of some paths. It removes the 34 layer source lists from that
initial scan and adds them back one by one. Each must have the expected
board IDs, valid permutations and no collision in either orientation with
another list or with itself. Self and flip share one list per size.
The CPU preflight found **9,780 distinct native layer starts** and as many
distinct transposes, with no such overlap. No new training seeds are used.

Reject a new dev start or its transpose if it matches any permitted prior
start or either orientation of another new start. Repeat before accepting
each decision. The runner never opens `data/`, DCA tests, Korf-50,
`report_10x10`, owner scrambles or `results/`. Fresh seed ranges and
training provenance give separation from those sets. Literal row equality
against unread files cannot be checked without independent fingerprints.

### Heads and fixed gate

* Every final trunk gets a separate `<name>h.pt` via [v27_head.py](v27_head.py)
  with `--init <name>.pt --out <name>h.pt --amp --device cuda --steps 30000
  --batch 2048 --layers ...`. In order use wls2 at 5–7, wl3 at 8–10,
  we at 5–10, wls at 5–7 and wl2 at 8–10. All item 38 defaults, including
  seed 0 and the last 10% of each file's boards held out for the head.
  This split is separate from the trunk's holdout. Require unchanged
  trunk weights, the matching parent hash, the head worker's score checks
  and final logged mean held-out R² **≥ .60** across six sizes. Stop the
  job on a no-go. No selection by earlier metrics.
* Generate with `gen_data boards N count (prefix*10^11 + N*10^9) file`.
  All sizes 5–10. Prefix **80** gives 100 per size for the pilot. Generate
  **81** only after a pass, 120 others per size for full. No replacements.
* Reference `v28h.pt` and each candidate's own head use
  `--amp --blend 0 --K 12 --retry 0 --views 1 --prefilter 1.2 --proxy head
  --tuned --chunk 4096`, with [v27_dev.even_batch](v27_dev.py). Pilot
  W=1750, batch 100. Full W=1750 and 4400, batches 120 and 40 respectively.
  No speed tuning or width fitting. The tuned kernels are machine-specific.
* Require a complete CSV, positive finite seconds, correct stored lengths
  and agreement between `summarize.replay` and `gen_data path` (C++
  `sp::verify`) via `v27_dev.verified_partial`. Report solved/attempted,
  mean, moves/MD, median ratio and seconds per board. For each comparison,
  size and width, drop the union of unsolved boards from both sides for
  moves and seconds and identify the failures. More than two drops at
  any size disqualifies that pilot arm or stops full without a result.
  A slow solved outlier stays. Per-pass times can still reflect an
  unsolved board even after its row is dropped.
* [v25_dev.report](v25_dev.py) computes 100 × (candidate sum / reference
  sum − 1) per size, then the unweighted mean over the six sizes. Use the
  95% paired percentile bootstrap, 5,000 draws within sizes, seed 18.
  Time ratio is summed candidate seconds divided by summed reference
  seconds. The pooled 8–10 line has no vote.
* **Pilot** requires mean ≤ −0.20%, worst size ≤ +0.50% and time ≤ 1.03×.
  Advance only the lowest unrounded passing mean, then lexical arm name
  for an exact tie.
* **Full** tests only that unchanged winner against the reference. Require
  W=1750 mean ≤ −0.25% and interval upper endpoint strictly below zero,
  W=4400 mean ≤ −0.10%, and worst size ≤ +0.50% and time ≤ 1.03× at
  **each** width.

### Budget on the RX 9070 XT

| Work | Basis | Minutes |
|---|---|---:|
| Pair files | 14.9 million FP32 evaluations, six worker starts and writes | 6 |
| Three updates | Item 34 averaged 43.6 minutes for 4,000 steps. Scale by 3,200/4,000 and 46/40 files, round up to 41 each. | 123 |
| Three heads | Item 38, 17 each | 51 |
| Pilot | Reference and three candidates at 14 each | 56 |
| Full | Two nets at two widths, item 38 elapsed | 127 |
| Preflight, hashing, diagnostics and replay allowance | Includes CPU overhead | 12 |
| **Total with full stage** | **6 h 15 min** | **375** |

Hard stop **525 active minutes** (1.4 × 375, 8 h 45 min). Carry elapsed
time across restarts using the v28 journal, reserving up to 60 seconds
ahead during worker waits. The new cell and score arrays add about 1 GiB
on disk and roughly that much before holdout filtering in memory.
Timing and peak GPU memory remain estimates. Do not lower a batch or
drop a control to recover from an overrun.

Run CPU tests with `python -B train/v31_test.py build/Release/gen_data.exe`.
The generator argument is optional if built in the default location.
Training and search workers are stand-ins. The tests exercise the actual
paired data loader, loss, gate arithmetic, journal and a tiny double replay.

## Draft EXPERIMENTS.md entry

Use the next free item number after the queued jobs.

> **v31. Distilling the mean of two orientations** (design Dec 17 2026,
> branch `codex/v31-design`, [design](train/V31_DESIGN.md), commit ___).
> Three 3,200-step updates of v28_joint, seed 310, same draws. Keep all
> 40 original files and add six paired files derived from v24_self.
> Each record holds 16 positions and their exact transposes. Extra loss
> on scores centered per half, weight .5 against the frozen parent in
> each orientation (copy) or their mean (sym), zero in plain. CPU probe
> of 48 held-out layers per size found 26–34% of sampled pairs reversed.
> Item 38 head per trunk and fixed v29 search vs v28h. All three eligible.
> Prefix 80 pilot W=1750, prefix 81 full W=1750/4400. Predeclared mean
> thresholds −0.20%, then −0.25% with interval below zero and −0.10%.
> Worst size ≤ +0.50% and summed time ≤ 1.03× throughout.
>
> **Pending runner.** Record inputs and final hashes ___, elapsed ___,
> paired diagnostics and head R² ___, solved/attempted, drops and both
> replays ___, per-size changes, means, intervals and time ratios ___,
> pilot contrasts ___, winner ___, full result or stop ___, verdict ___
> and interpretation vs copy and plain ___. One seed. Keep v29 unless
> the locked winner passes full.
