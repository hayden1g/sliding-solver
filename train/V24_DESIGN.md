# v24 · Can the same search teach different mistakes across the diagonal?

**Use one wide v23d search to supervise a single-view student on the transposed layer.**
Preserve each line's actual survival in the search that generated it. Recompute the
student's rankings **before** picking violations. The key examples are lines a single
view would prune even though the other view liked them immediately *and* kept a
descendant 32 layers later. Ordinary mining puts these in a large pool of top-ranked
states. Here they compete for an explicit quota.

Only `v24.pt` can advance. The network, feature builder, beam and cost per position stay
the same. This is a proposal with a small CPU feasibility check. There are no v24
training or GPU results. Keep v23d unless both dev gates pass.

## What shrank

Evidence from [EXPERIMENTS.md](../EXPERIMENTS.md), especially items 21, 23, 24 and 27.
The search comparisons below had all starts solved and verified by every listed arm.

| W=1000 contrast | Verified per size per arm | Statistic | Change | Paired 95% interval |
|---|---:|---|---:|---:|
| v22f2 vs v22c0, pilot | 100/100 | 8–10 pooled | −0.863% | −1.028 to −0.700 |
| v22f2 vs v22c0, full | 120/120 | 8–10 pooled | −0.925% | −1.103 to −0.746 |
| v23a vs v23s, pilot | 100/100 | 8–10 pooled | −0.235% | −0.402 to −0.060 |
| v23s vs v23c, pilot | 100/100 | 8–10 pooled | −0.028% | −0.201 to +0.148 |
| v23d vs v22f2, full | 120/120 | 8–10 pooled | −0.301% | −0.468 to −0.141 |
| v23d vs v22f2, full | 120/120 | mean of six | −0.347% | −0.441 to −0.255 |

The cleanest “quarter” comparison is .235/.863 ≈ 27% on matched pilot contrasts.
In the second pair, both arms retain all the old large sets and the new small sets.
That is an incremental effect conditional on those sets. The boards and parent differ
across experiments. There is no second-round full v23a vs v23s comparison. The earlier
−0.957% vs v16s pooled full result gave 10×10 about 45% of the weight and its largest
gain (−1.448%). Re-express item 23's six full changes at equal weight and the first
step was about **−0.518%**. The six-size second step kept about two thirds of that,
helped by first exposure at 6 and 7 (v23s vs v23c −0.384/−0.468%). At W=2500 even
the 8–10 full pool went from −0.815% to −0.476%. A universal fourfold decay would
misstate the evidence.

**My diagnosis is less new, transferable information per update.** The initial
loss removed a systematic blind spot of training on kept states. A refresh now
finds a mixture of shared errors and the current scorer's particular disagreements
with itself. Several observations narrow the explanation.

* Extra optimization alone was level (v22c0 full −0.033% pooled, v23c full
  +0.004% mean). Pilot doses .25/1/4 gave −0.756/−0.899/−0.786%. The highest
  learned more wl pairs and sacrificed more old agreement. In item 24 the extra
  rescue bonus gained 1.3–2.0 agreement points yet cost +0.076% vs continuation.
  In item 27 splitting the dose vs keeping both large sets at 1 gave −0.049%
  [−0.142,+0.043]. These are poor reasons to push harder on the same labels.
* Item 27's held rescue on v16s errors was .002 by construction for v16s, .470
  for v22f2, .625 for v20a and .541 even for v15a which saw no wl. The better
  rescue score did not buy v20a the better search. A substantial part of “learning”
  a mined set can be mere disagreement. On wl2 at 10, held agreement started at
  .482, rose to .538 with the small sets alone and .583 with v23a. Compare
  .478 → .653 on first-round wl. There is transfer before the second dose arrives.
  At 10 the first gain coincided with *less* agreement with the old ensemble
  (.825 → .799). At 9 there is no local teacher. The first correction plausibly
  mattered most where local supervision was weakest.
* At 8×8 the number below the cut among long survivors was still about 56 of 205
  per layer. W=128 restarted comparisons gave −2.11 and −2.05 moves vs
  the average top position (9,600/9,600 verified at each check, record SE .19/.18).
  The new lines still have value. This is a conditional mean on different selected
  populations. It measures neither how easily a fixed CNN can spot them nor the
  marginal effect of a beam slot. Restarting clears competing lines, previous move
  and recent history. Records share starts.
* There were 300 → 150 large training starts per size before holdout. The same
  64,000 expected record draws per file now revisit each 8×8 training record
  about 9.7 vs 4.9 times. Train minus held at 10 was .020 for v22f2 on wl
  and .047 for v23a on wl2. Less coverage might matter. These gaps are much
  smaller than v17a's .415 at 8. One seed and changes to both data and loss mix
  leave capacity, interference, sample count and board noise unresolved.

## Designs ranked by expected search gain per GPU hour

1. **Mine across the transpose, all sizes, one 4k update.** A second ranking
   costs about one extra forward per eight kept layers, roughly 1/(8 × 2.7)
   of the scorer work of building the sets. All arms reuse one trajectory per
   start. See the CPU estimate below. If the disagreeing view exposes recurring
   orientation errors, it gives the net a target that the current ranking didn't
   select in that orientation. Risk is transferring a different view's bias.
   Budget roughly 2.7–3 h to build and update the candidate alone plus the
   controlled measurements below.
2. **Deeper, wider expert.** W=16000 against 1000, sample long ≥64 with at
   least 64 observed layers, cap 128, scale 16, m=128. Use 60 starts per size
   at 8–10, retain the old recipe and append one file per large size at 1.
   About 2.2 h for the large builds alone (60 × 4 × 33 s). A genuinely stronger
   search can discover different lines, but the budget buys only 54 training
   starts per size and nothing directly at 5–7. Item 12 saw similar D=32
   lifetime support from W=1000 and 4000. A larger cap by itself leaves the
   same ≥32 quota and changes which fine pairs vote. More width might still
   help if the main problem is discovery outside the original 4000.
3. **Three short refreshes.** Re-mine W=4000 on 75 new starts per large size
   per round, update all blocks for 2k steps each, retain v23d's files, gate
   only the end. About 2.1 h for sets and ~50 min for updates, plus matched
   controls. Cheap iterations address drift but each uses only ~68 training
   starts per size. Item 14's second ordinary lifetime round gave −0.17%
   pooled at 9–10 and item 27 already shows the smaller marginal return.
   I would expect less gain per hour than changing the source of disagreement.
   Neither alternative is scheduled or consumes seeds.

The ranking is a judgment about returns, with a common search gate cost.
All three cost about 2.7–3 GPU hours for the candidate's data and update.
Matching a 0.50% six-size gain at that cost means roughly 0.17–0.19 percentage
points per candidate GPU hour. Without transfer to 5–7, the wide expert
needs about 1% on average at 8–10, and three refreshes need about 0.33%
each there. Item 27's 4k-step v23a vs v23s pilot contrast averaged 0.215%
across those three sizes. I rank wider search above repeats because it can
discover lines absent at 4000, and the transpose first because it changes
which examples get credit at all six sizes without cutting start coverage.
These are break-even calculations, not measured gains or a forecast.

A 64-channel replacement would owe roughly 0.8 percentage points for the width
lost at 2.2× cost (0.7 per doubling as a planning slope). The 32-channel student
won the actual equal-time comparisons in item 17. A new 9–10 Bellman teacher is
worth a separate experiment, but `train.py`'s consistency path needs a calibrated
scale and valid bounds. The order-only score has arbitrary gaps, the 10×10
paths are loose upper bounds and there is no 9×9 SPD1 source in this recipe.
Item 13's teacher refresh copied .990 of grand pairs and lost 1.92% at 10.
I would require an independently validated stronger teacher before distilling it.
I also would not spend each solve on two views, lookahead, ensembling or a
cascade. Items 8 and 17 favor buying width. Here a second view is paid for only
when creating training records. No outcome labels after items 19, 20 and 22.

## How a record is built

Code references use base `36593dd`. [v24_data.py](v24_data.py) calls
[Searcher](beam_gpu.py) once per batch of 25 source starts. W=4000, AMP, K=12,
blend 0, no retry, cap 3 × MD + 50. Use all kept cells every eighth depth and
all links. The native layer is sorted by score then hash per board. The links
credit every parent that generated a kept child, including merges
(`beam_gpu.py:479–527`). [layers.lifetimes](layers.py) caps at 64 and credits
lines reaching their board's last stored layer with 64. Skip layers with fewer
than 32 actual later layers or fewer than 1,064 positions. Thus ≥32 has an
observed witness, though some 64s are censored.

For position x construct Tx with `beam_gpu.transpose_cells` (lines 64–79).
This swaps row and column and maps each tile's goal cell through the same
transpose. The goal and MD are fixed. U exchanges with L and D with R. The
mapped path witnesses that the line was available on the twin board.

1. Let r be the zero-based native rank. Compute q by scoring **all** mapped
   positions with frozen v23d, sorting within this exact layer by increasing
   h(Tx), then hash(Tx). Do this before sampling. Never align rows by rank
   across independently run beams. The twin search here is the original
   trajectory viewed in transposed coordinates. It uses the other orientation's
   score for survival. There is only **one** survival judgment, no claim of
   two independent votes. Both the 4000 truncation and recent history belong
   to the native search. A real W=1000 search would soon have different parents.
2. From the order used for sampling take 64 uniform top positions, up to 32
   long survivors from below the cutoff, then fill to 128 uniformly below the
   cutoff excluding the chosen survivors (`layers.strata`, lines 139–162).
   The fill can include more survivors. Sampling seed [24, N², start ID, depth]
   is reset per view. Keep source start IDs and depths identical across arms.
3. Store `cells`, `board`, `depth`, `n`, `m`, aligned `life`, `t = −life/8`,
   sampling `rank`, `native_rank`, `twin_rank`, `stratum`, settings and the
   replayed native source strings. Only cells and t enter the loss. There is
   no rank input and no special bonus. With gap 2 the strict comparison
   `t_i + 2 < t_j` requires **17 or more** layers of difference. Minimizing
   softplus((h_i − h_j)/τ) lowers the longer-lived position's score
   (`train.py:316–323`). All qualifying pairs in a draw vote.

The new subset X has **r < 1000, q ≥ 1000 and life ≥ 32**. Native sampling
picks each X with probability .064. If there are 64 twin violations, twin
sampling picks each with probability at least .5, nearly eight times as often.
It also draws negatives from the student's own top. Simple transposition after
sampling cannot do either consistently. This is a hypothesis about what can
be learned from a different selection of the same survival evidence. Consensus
errors and failures outside the kept layer remain hard.

Why expect any new signal? [model.features](model.py) exposes horizontal and
vertical offsets, row and column indicators and four wall distances separately.
The convolution kernels do not tie those channels or the reflected spatial
weights together. Optimal distance is invariant, the score need not be. On
item 8's 60/60 verified 8×8 dev boards, v10 on the twin at W=1000 finished
shorter/equal/longer on 25/3/32. Choosing the shorter solution gave −0.87%
vs one W=1000 run but +0.21% vs one W=2000 run. Averaging both scores at
W=1000 cost +0.72% vs W=2000. Those results establish diversity on an older
net. They give no guarantee that a v23d disagreement is useful. The restart
screen tests whether survival in one orientation still predicts shorter
finishes in the orientation that would prune the line.

### Small CPU checks on dev starts

[v24_probe.py](v24_probe.py) uses the item 28 v23d browser export (ONNX Runtime
CPU, fp32), 12 dev starts at 6×6 with prefix 56, W=384, cutoff 96, every 8,
at least 32 later layers, full-width layers only. **12/12 verified**.
Across 220 layers the two top sets shared 12,498/(220 × 96) = 59.2% of slots.
There were 1,706 native and 1,888 twin violations. **838/1,888 = 44.4%**
of the latter were X. The union contains 49% more states than native violations
alone. A fixed sample of 32 still has 32 slots. These are correlated observations
from a smaller beam and one size.

For a directional check, draw three eligible depths per start and three
positions per group at each (the same three groups below, cutoff 96). Restart
the transposed positions with this scorer at W=32. **324/324 verified** using
both replays. X finished **1.17 moves shorter than student top** and **2.61
shorter than short disagreements** (SE .46 and .65 over 12 start means).
The source and all restarts used the same network. This supports checking the
signal at scale. It does not measure whether training on it improves search.
A second check uses the **actual W=4000 and cutoff 1000** on 8 dev starts
at 5×5 (prefix 56, same CPU scorer). **8/8 verified**. Across all 65 eligible
layers the top sets shared 43,366 of 65,000 slots. There were 4,997 native
violations and 5,320 twin violations, including 2,132 X (40.1%). Running the
actual sampler on those layers gives the following exposure before subsetting.

| Sample by | Mean X per 128 | Qualifying pairs preferring X | Share |
|---|---:|---:|---:|
| r (self or flip) | 1.88 | 10,621 / 259,444 | 4.09% |
| q (v24) | 10.68 | 60,554 / 263,552 | 22.98% |

Every pair has the same chance to be drawn. The label mix changes substantially
even though the total pair count changes little. These counts do not measure
the gradient share, which also depends on the current scores and minibatch.
Neither CPU check can pass the separate 8×8 GPU screen.

## Locked plan for one RX 9070 XT

For size N use `gen_data boards N COUNT SEED OUT`. Base seed = prefix × 10¹¹
+ N × 10⁹. The generator adds the zero-based index.

| Purpose | Prefix | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU feasibility only | 56 | 8 | 12 | | | | |
| GPU early dev screen | 56 | | | | 100 | | |
| Training and internal holdout | 57 | 600 | 400 | 300 | 200 | 175 | 150 |
| Pilot dev | 58 | 100 | 100 | 100 | 100 | 100 | 100 |
| Full dev | 59 | 120 | 120 | 120 | 120 | 120 | 120 |

[The runner](v24_dev.py) checks permutations and rejects repeated starts, including
transpose overlap between the job's sets and with the loaded previous training starts.
All uses of 56 have different sizes. No DCA test rows (sheet data row % 4 == 0),
Korf-50, `report_10x10` or benchmark inputs. Check that each DCA SPD1 file's first
cells and IDs match the corresponding original **train** export. Keep all records of
a source together, including twins. For layer files only `board % 10 != 1` trains.
Other starts in those files are internal diagnostics only. Never select by validation
agreement, loss, violation rate alone, or these 20 CPU starts.

### Kill before building training data

Use the 100 screen starts at 8 only. Require **≥8 X per eligible layer on average**
and **X ≥25% of twin violations** by total count. These floors require a material
new population (roughly eight of a full 32 quota at 25%). Use three distinct
uniformly sampled eligible depths per start, each with ≥8 X and ≥8 short
disagreements. Require ≥80 contributing starts. Sampling RNG 240. At each depth
draw eight positions without replacement in each of these disjoint groups, **all
in student coordinates**.

* X as above.
* Uniform student top (q < 1000).
* Short disagreements (r < 1000, q ≥ 1000, life ≤ 7).

Restart frozen v23d from each at W=128, K=12, AMP, blend 0, no retry.
Require every source and every sampled restart solved and verified. Compute X
minus each comparator within depth, then average the three contrasts within
each start. Across starts require mean **≤ −1.0** vs student top and **≤ −1.5**
vs short disagreements, both with mean + 2 × sample SE **strictly below zero**.
This asks for roughly half the prior top and short contrasts (−2.05, −3.33).
The second test checks for information beyond which view preferred the state.
Ranks within each group can still differ. Independent units here are starts,
not 7,200 rollouts. The contrasts are restarted upper bounds, never training
labels or a substitute for the search gate. Stop on a miss, missing verification
or 90-minute timeout. Save screen cells, paths, counts and record keys separately.

### Matched updates

[v24.py](v24.py) loads the final `train/models/v23d.pt`, including the saved
argument dictionary. Use `train.run(initial_state=..., report_korf=False)` for
the same weights-only initialization as `v22_ft.py`. Keep the entire old recipe,
including source order, local order teachers, `lay` at 1, six `life` at .25,
`wl` and `wl2` at .5 and `wls` at 1. Append **one** file per size, ascending
5–10. The checkpoints below go in `train/models/`.

| Checkpoint | Cells | Sample by | New file weight | What the contrast tests |
|---|---|---|---:|---|
| v24_plain.pt | x | r | 0 | vs v23d, another update alone |
| v24_self.pt | x | r | 1 | vs plain, ordinary round 3 |
| v24_flip.pt | Tx | r | 1 | vs self, transfer the exact same sampled positions and labels |
| **v24.pt** | Tx | q | 1 | vs flip, mine at the student's own cutoff |

All four use seed 240, 4,000 steps, fresh AdamW at 2e−4, weight decay 1e−4,
500-step warmup times cosine decay, clip norm 5, all blocks trainable.
Evaluate at 2k and 4k. Only 4k weights count. The actual batch RNGs in
`train.py:542–621` depend on source order and shapes. Each of 22 layer files is
drawn with probability .5, even at weight zero. A draw samples 32 records and
32 of 128 positions per record. This matches all old examples, new record IDs
and subset **slots**. Cells and labels in a slot can change when q replaces r.
`self` and `flip` have identical labels. Each new file has about 64k record
draws, or ~7/6/5 visits per training record at 8/9/10 at item 27 densities.
Each particular pair appears with probability (32/128)(31/127) per visit.
This is far from v17's hundreds of repeats of identical 32-position records.

Choose additive weight 1 to match the clean v23a vs v23s contrast and leave
the old losses fixed against plain. The expected total violation coefficient
rises from 3 to 6 because file losses add. This may sacrifice older supervision.
Compare raw per-file losses, held vs training agreement and local teacher metrics
for interpretation. Different arms' new-file agreement can refer to different
pairs. The contrasts measure the entire sampling change including negatives,
not the isolated causal effect of X.

### Selection and verification

Use [v23_dev.decide](v23_dev.py) unchanged, only v24 vs v23d. All six sizes
at both full widths, the same 120 paired boards per size across widths. All
five nets at W=1000 in both stages. Only v23d and v24 at W=2500. **No control
can advance** and the full starts are generated only after the pilot passes.
Keep the same checkpoint bytes. The runner binds inputs, start lists, archives
and models with SHA-256, refuses stale outputs and checks hashes again before
writing each pass. Timeouts or missing checks invalidate the result.

| Stage | Required mean | Additional requirements at that width |
|---|---:|---|
| Pilot W=1000 | ≤ −0.15% | worst size ≤ +0.50%, time ≤ 1.10× |
| Full W=1000 | ≤ −0.20% | upper 95% endpoint < 0, worst ≤ +0.50%, time ≤ 1.05× |
| Full W=2500 | ≤ −0.10% | worst ≤ +0.50%, time ≤ 1.05× |

Each size contributes 100 × (sum candidate lengths / sum reference lengths − 1)
equally to the mean. Paired percentile bootstrap, seed 18, 5,000 draws,
resampling starts within each size. Compare unrounded values. Time is summed
CSV batch shares across all sizes, excluding startup. Both scorers have the same
32 channels, eight blocks and single forward per child. There is no runtime
transpose or width adjustment. The 8–10 pooled number is for context only.

Every run uses `beam_gpu.py BOARDS CSV --model CKPT --amp --blend 0 --W W
--K 12 --retry 0 --device cuda`, default chunk, batch and depth cap. Demand
100% solved/attempted, replay every tile-move string. Use
`v19_data.verified_lengths` for sources and restarts and `v18_dev.verified` for
search CSVs. Both recheck with `summarize.replay` and `gen_data path`
(`sp::verify`), checking IDs, initial cells and string-derived lengths. Reject
missing, duplicated, invalid or mistimed search rows. Print mean, ratio of
sums to MD, median per-board ratio, seconds/board and paired shorter/tied/longer.

**Separate claim, report only.** Call this a clearly larger step attributable to
re-mining only on a full pass with W=1000 mean ≤ −0.50% vs v23d, ≤ −0.10% vs
v24_self, and paired upper endpoints <0 vs **each** of plain, self and flip.
This targets roughly the first round's six-size gain (−0.518%) and an
increment over another round. A gate pass alone supports adoption. A tie with flip leaves
the value of re-mining open. Intervals are conditional on one training seed,
without multiplicity adjustment or a cross-job test against item 27.

## Commands and wall time

Owner run in Git Bash, repository root with the existing ROCm environment,
`build/Release/gen_data.exe` and the original v23d assets. In addition to
`v23d.pt`, need the six v9/v3 ensemble checkpoints, the same external fork
and 8×8 teacher paths saved in v23d, the four original
`train/ext/dca_NxN_train.txt` files and the original training files under
`train/data/` (exact4, eleven upper SPD1s, 16 layer sets). Leave all external
weights and the fork outside the repo. No downloads or edits to the former
local shell scripts. Start with unused v24 output names.

```bash
set -euo pipefail
export MIOPEN_FIND_MODE=FAST
py=.venv/Scripts/python.exe
"$py" -B train/v24_test.py build/Release/gen_data.exe
# Optional, outside the GPU job, with onnxruntime and the item 28 export
# "$py" -B -u train/v24_probe.py --generator build/Release/gen_data.exe
# "$py" -B -u train/v24_probe.py --wide --generator build/Release/gen_data.exe
"$py" -B -u train/v24_dev.py --device cuda --generator build/Release/gen_data.exe \
  2>&1 | tee train/data/v24_run.log
```

The one command runs the screen, then six builds, four updates, pilot and
full in sequence. Stop on any error. No reusing a partial run as a pass.
Logs beside checkpoints are `v24*_log.json`. The runner creates
`train/data/v24/` for `v24_{screen,train,pilot,full}_N.txt`,
`v24_screen.npz`, `v24_{self,flip,cross}_NxN.npz`, the
`v24_STAGE_NAME_wW_N.csv` files and `v24_STAGE_pass.json`. Allow several GB
of disk for uncompressed cells, diagnostics and temporary verification.
Record an actual run, including a miss, as the next item in EXPERIMENTS.md.

| Work on one RX 9070 XT, serial | Minutes |
|---|---:|
| Early source, 100 × 5 s, and at most 7,200 × .110 s restarts | 21.5 |
| Six training builds, 600 × .50 + 400 × 1.13 + 300 × 2.76 + 200 × 5 + 175 × 11 + 150 × 17 seconds | 117.6 |
| Additional ranking, sampling, I/O and replay allowance for these builds and screen | 15–25 |
| Four 4k updates, 27 min each before six extra layer files, allow 32–35 each | 128–140 |
| Pilot, 5 × 100 × 9.87 s | 82.3 |
| Full primary, 5 × 120 × 9.87 s | 98.7 |
| Full second width, 2 × 120 × ~23 s (item 27 wall time less primary) | 92 |
| Other startup, verification, hashing and timing allowance | 15–20 |
| **Total if both screens pass** | **570–597** |

Small builds use item 27 rates. The early stop should come in roughly 25–35
minutes on failure, including overhead. The 90-minute guard covers that first
decision. The 600-minute job limit starts before preflight and includes the early
check. As in v23, the pilot and full stages also have their own 180- and 420-minute
limits within that budget. Cold kernels, GPU contention and added layer cost
are uncertain. Leave the counts, widths and thresholds fixed on overrun.
