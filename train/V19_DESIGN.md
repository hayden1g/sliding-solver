# v19 · Can fresh rollout comparisons teach the last residual block?

**Run one short update from v16s.** Collect positions from its own W=1000 beam at
8×8–10×10. Learn a change to their ordering from W=32 finishes. Let the last residual
block and head change, keep earlier features fixed, and constrain changes on ordinary
lifetime records at 5×5–10×10. Search and the browser model format stay unchanged.

This is a plan. There are **no v19 GPU results**. Budget about 70–80 minutes for the
pilot and about 8–9 hours total if it passes. A failure at either stage keeps v16s.
The only selection metric is fresh, paired dev search, subject to coverage and time.

## Diagnosis

The evidence comes from [items 12–14, 17, 19 and 20](../EXPERIMENTS.md) and the
[v18 design](V18_DESIGN.md). The two outcome experiments leave a specific question open.

- **v17 memorized the files.** At 8/9/10 it made about 480,000 draws each from
  869/636/653 training records. That is 552/755/735 visits with the same 32 positions
  each time. At 8×8, v17a reached .936 training agreement and .521 held, below v16s's
  .556 held. Even at 2k the held score was .520. The six additive losses also competed
  with the teachers. At 8×8 local agreement fell .927 → .880 → .819 as the outcome
  weight went up. v17a cost +2.34/+2.99/+3.65% at W=1000 (60/60, 30/30, 30/30
  solved). v17b solved just 19/30 at 10×10 even with retries. Reuse, interference and
  noisy labels are confounded. A larger outcome weight looks particularly risky.
- **v18 barely moved the ordering.** With only 33 trainable coefficients, its larger
  step changed pair margins by about 9% RMS. Held agreement moved .5771 → .5819,
  .5276 → .5254 and .5397 → .5415. Both steps yielded about −0.05% pooled on
  60/60 verified starts per size per arm. Both paired intervals included zero. This
  weakens the case for a shared linear readout. One regularized direction on old
  records cannot rule out every use of the trunk. Last-block convolutions can change
  how neighboring activations interact before the head sees them. They can also
  memorize. Limit both the number of comparisons seen and the displacement they induce.
- **The teacher may be wrong for this decision.** Item 19's .7659 W=128 support
  at gap 8 (.7347 against v16s) excluded referee ties and used mixed 8×8 layers.
  The independent teacher sided with W=32 only .5426 on its disputed subset.
  Both rollout widths use v16s. Starting a new beam clears previous moves, recent
  duplicates and competition with other lines. A verified suffix is an upper bound
  for one position. Even reproducible differences may have little bearing on the
  W=1000 cutoff. The old outcomes also came from other nets' kept layers. Using
  v16s's own layers fixes that mismatch for the initial policy only. We still
  sample kept positions and never see the children just pruned.
- **Agreement can mislead.** v13 improved cross-beam agreement while within-beam
  ordering and search got worse. v16a raised held lay3 agreement from .737 to .849
  for essentially flat 8×8 search. The successful lifetime experiments used more
  records with random subsets. They leave the effects of labels and coverage
  entangled. Keep train and held diagnostics for interpretation only. Item 20 uses
  inclusive gaps and board weights, so its absolute scores differ from item 19's.

## Options ranked by expected improvement per GPU hour

1. **Fresh records, bounded last-block update** (v18 option 2). A direct test of
   whether new features help. No extra inference operations or external teacher.
   The pilot includes all data generation and actual search. Its main risk is too
   little signal in a short, constrained update.
2. **Spend the same labeling budget on W=128.** At 8×8 item 19 measured 108 vs
   47 ms per suffix. At that rate one gets about 44% as many positions, or pays
   about 2.3× for the same coverage. The width agreement suggests some noise may
   fall, but the common scorer can preserve a shared bias. No equivalent rate or
   reliability measurement exists here for 9–10. Lower diversity is a poor first
   trade after v17.
3. **Spend inference time on independent suffix searches.** Save parent paths and
   keep the best replayed complete path including the original. This avoids fitting
   noisy preferences but charges every solve. Eight W=128 suffixes at the 8×8 bulk
   rate already cost about 0.86 s vs 1.44 s for v16s W=1000 in item 20. Prior
   equal-cost comparisons favored width over lookahead and symmetry. Compare any
   such test to a plain beam with width chosen to match its wall time.

## Fixed data plan

[The runner](v19_dev.py) calls `gen_data boards N COUNT SEED OUT` from the repo
root. Seeds below are bases plus N × 10⁹ plus the zero-based start index. Use the
portable generator, one seed per start. No resampling on failure.

| Purpose | Sizes | Base | Boards per size |
|---|---|---:|---:|
| v16s source beam | 8–10 | 3,500,000,000,000 | pilot 0–99, extension 100–599 |
| Pilot dev | 8–10 | 3,600,000,000,000 | 60 |
| Full dev | 5–10 | 3,700,000,000,000 | 200 |

Check permutations and reject duplicate or overlapping starts before any search.
Existing board lists under `data/`, `train/ext/`, top-level `train/data/` and
`train/data/v18/` are used solely as an exclusion list. Korf-50, benchmarks,
DeepCubeA test rows and `report_10x10` contribute no examples, scores or settings.
The fresh source split uses **global start ID % 10 == 1** for diagnostics only.
The extension preserves IDs. A start's depths never straddle the split.

[The collector](v19_data.py) uses v16s, AMP, blend 0, K=12, the default chunk,
and a layer cap of 3 × MD + 50 with no retry. At W=1000 record every 16th kept
layer. For a verified source path of length L take depths
`16 * floor(k * L / (9 * 16))` for k = 1…8. Stop on a missing source solution,
repeated or unavailable depth, or fewer than eight positions. Draw eight distinct
positions uniformly from each layer with NumPy seed [19, N, start ID]. Restart
W=32 independently from each. Batch sizes are 100 source starts and 3,125 rollouts.

Store source starts, depths, cells, and both sets of tile-move strings in
`train/data/v19/{pilot,full}/out_N.npz`. The full directory holds the extension.
Loaders check starts, dimensions, permutations, within-layer uniqueness and parity.
Both source and suffix lengths come from `summarize.replay` and `gen_data path`
(`sp::verify`), checking emitted IDs, starting cells and lengths. The temporary
SPD1 files cover at most 512 paths apiece. An invalid returned path aborts the job.
Sampled positions are preterminal. An empty suffix slot marks a failed attempt,
becomes NaN and never votes, including in diagnostics and scale checks.

| Data per size | Pilot | Full including pilot |
|---|---:|---:|
| Source starts, train / held | 90 / 10 | 540 / 60 |
| Records, train / held | 720 / 80 | 4,320 / 480 |
| Rollout attempts | 6,400 | 38,400 |
| Training positions | 5,760 | 34,560 |

Full has about 5–7× as many training records per size as v17, but only about
1.6–1.8× as many training starts as v18. There are at most 120,960 distinct
within-record training pairs per size before filtering. The gain sought is more
independent situations and lower reuse, even with fewer pair votes at 8×8.

## One update, fixed in advance

[The update](v19.py) starts from `train/models/v16s.pt` at **both** stages.
Freeze the stem and first seven residual blocks. Train block 8 and the 1×1 head
(18,529 of 151,489 parameters). Keep the existing fp32 forward pass, including MD
and the per-cell softplus. Save a normal `cfg` / `state` checkpoint.

- Shuffle batches of 16 records, one outcome size per step. Each of four passes
  covers every training record exactly once. Across the three sizes this gives
  540 pilot steps and 3,240 full steps. Randomly partition each record's
  eight positions into two halves, use the halves on successive passes, then
  repartition for passes 3–4. Each position appears twice. A particular pair is
  together with probability 3/7 per partition, hence 6/7 expected presentations
  and at most two. NumPy RNG seed 19. No oversampling of high-spread records.
- For solved positions in one record orient the pair so i has the shorter suffix.
  Require **tⱼ − tᵢ ≥ 8/14/28** for N = 8/9/10 respectively, consistent with
  v18. The comparison is inclusive. Each unordered pair votes once per draw.
  The thresholds use item 19's spread scales. Only the 8×8 cutoff has a width
  check and even that was on different records.
- Let u = h − h₀ be the score change from frozen v16s and z = uⱼ − uᵢ.
  Use `softplus(-z) + 0.25 * z`, logistic cross-entropy with target .75.
  At zero change the derivative is −.25, so descent increases the worse
  position's score relative to the better one. The single-pair optimum is
  log(3) in **score units**. Applying the target to the change avoids shrinking
  a large, correct v16s margin toward a fixed absolute logit. It can still
  reinforce an existing bias. The .75 smooths the target. We have no calibrated
  probability that W=1000 will benefit. Average pairs within each record, then
  contributing records within the batch. An empty batch has zero preference loss.
- Anchor on the six original `life_NxN.npz` sets at 5–10, including the original
  9/10 files used by v16s. Exclude `board % 10 == 1`. Sample 2,048 records and
  eight positions each once per size (seed [19, N]). Ignore lifetime labels.
  Cycle 5 through 10, drawing 16 anchor records per step. For each one take
  the mean of (uⱼ − uᵢ)² over all 28 pairs, equivalently twice the sample
  variance of u. Average those means. Cached reference scores have no gradients.
- **Loss = preference + 0.04 × anchor MSE.** There is no joint teacher-training
  loss in this update, so v18 option 2's proposed .05 multiplier has no fixed
  reference weight. The ratio matters. A change of one score unit RMS on
  anchors costs .04, compared with a maximum single-pair improvement of about
  .131 from the soft preference at zero. Use Adam at 1e−5, no weight decay,
  gradient norm clipped to 1, no schedule, no checkpoint sweep.
- After the last step try fractions 1, 1/2, …, 1/2048 of the parameter update.
  Keep the first with **RMS change in pair margins ≤ 25% of baseline RMS**
  separately on each of the six training anchor sets and three training outcome
  sets. Recompute actual scores. Use all solved pairs on outcomes, including
  small gaps and ties. Stop if no fraction works. This bounds average drift,
  with no guarantee at an individual cutoff. Print v18's start-balanced
  agreement on train and held records before and after. A large training-only
  jump suggests memorization. Flat scores with tiny drift could mean the update
  was too small. Neither observation changes the gate.

## Commands for the owner

Run in Git Bash at the repository root, with the existing ROCm environment,
`build/Release/gen_data.exe`, v16s, and the six original lifetime archives in
`train/data/`. No external teacher, v17 archive or browser change is needed.

```bash
set -euo pipefail
export MIOPEN_FIND_MODE=FAST
py=.venv/Scripts/python.exe
"$py" -B train/test_v19.py build/Release/gen_data.exe
mkdir -p train/data/v19
"$py" -u train/v19_dev.py pilot --device cuda 2>&1 | tee train/data/v19/pilot.log
# A miss exits nonzero. Only a pass reaches the extension.
"$py" -u train/v19_dev.py full --device cuda 2>&1 | tee train/data/v19/full.log
```

Pilot writes `train/models/v19_pilot.pt`, invalidating any previous pass at
startup. A pass writes `train/data/v19/pilot/pass.json` with SHA-256 hashes for
v16s, the pilot checkpoint, lifetime inputs, pilot starts and rollout archives.
Full checks it before and after, replays the pilot data, adds 500 new starts per
size, and produces **one** `train/models/v19.pt` from v16s using all 600 starts
per size with the original split. The pilot weights never initialize the full
run. A checkpoint on disk alone establishes no pass.

## Predeclared search gates

Compare exactly two models per stage. The runner calls
`beam_gpu.py BOARDS CSV --model CKPT --amp --blend 0 --W W --K 12 --retry 0 --device cuda --count COUNT`
with default cap, chunk and batch. Use [v18's verification and thresholds](v18_dev.py).
Require **every start solved and doubly verified** in every run. Missing, repeated,
invalid or timed-out rows cannot pass. Derive lengths from the strings. Report
solved/attempted, mean, sum of moves / sum of MD, median per-board ratio, seconds
per board, and paired shorter/equal/longer counts.

Change is 100 × (sum candidate / sum v16s − 1) on paired starts. Pool sums across
8–10, giving larger boards more weight. Time ratios use the sum of the CSV batch
shares across 8–10, excluding startup. Bootstrap 5,000 times within each size,
resampling both solutions of each board together (seed 18). The interval covers
dev-board variation conditional on one update, excluding training-seed variation.

| Stage | Boards and width | All conditions required |
|---|---|---|
| Pilot | 60 per size at 8–10, W=1000 | Pooled ≤ −0.40%, strictly shorter at ≥2 sizes, no size above +0.50%, time ≤1.10× |
| Full primary | 200 per size at 5–10, W=1000 | Pooled ≤ −0.65%, paired 95% interval strictly below zero, ≥2 of 8–10 at ≤ −0.50%, no size above +0.50%, time ≤1.05× |
| Full width check | First 120 of the same 200 per size at 8–10, W=2500 | Pooled ≤ −0.30%, no size above +0.50%, time ≤1.05× |

The pilot is deliberately cheap and can reject an effect that needs more starts.
Its result authorizes only the fixed extension. The W=2500 subset saves about
58 minutes and consists of three full batches per size. It tests transfer across
width on the same starts. No selection on held agreement, no choosing between
pilot and full weights on full dev. A completed run, including a negative one,
belongs in the next item of `EXPERIMENTS.md`.

## RX 9070 XT budget

Estimates use item 17's slower W=1000 timings (8–10 sum to 10.26 s, vs 8.83 s
in item 20), item 19's W=32 rates (47/74/108 ms) and one GPU, serial execution.
All times below are minutes. The extension column excludes work already done.

| Work | Pilot | Additional after pass |
|---|---:|---:|
| Source searches, 100 then 500 × 10.26 s | 17.1 | 85.5 |
| Suffixes, 6,400 then 32,000 × 0.229 s | 24.4 | 122.1 |
| Paired W=1000, 2 × 60 × 10.26 s then 2 × 200 × 12.23 s | 20.5 | 81.5 |
| Paired W=2500, 2 × 120 × (3.48 + ~7 + 11.44) s | — | 87.7 |
| Allowance for collection overhead, smaller batches, fitting, I/O, verification and startup | 8–18 | 30–60 |
| **Expected wall time** | **70–80** | **407–437** |

That gives **about 8.0–8.6 h end to end**. The 9×9 W=2500 rate is interpolated.
The update scores only 64 outcome and 128 anchor positions per step with no online
teacher. Even 0.25 s per step (roughly an entire v16s training step in item 17)
would take 2.25 and 13.5 minutes respectively, included in the allowances. Cold
kernels, recording overhead and long rollout tails remain uncertain. The runner
budgets **85 minutes for pilot and 505 more for full** including preparation,
so an overrun stops the job without a pass. No shrinking sets or changing
thresholds to meet the clock.
