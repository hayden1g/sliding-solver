# v18 · Can a small correction to v16s improve beam search?

**Freeze the v16s trunk** and use the existing v17 rollouts to change only the 32 weights and
one bias of its last convolution. Try two step sizes on new dev boards. Advance at most one unchanged
checkpoint to a larger, disjoint dev comparison. This is a plan, with no v18 GPU results yet.

The bet is that the trunk already represents some of the information in outcomes, but the final
combination of its channels is slightly wrong. A single shared correction is cheap to falsify and
costs nothing extra per position in search. If the useful information requires new features, this
experiment will miss it. Keep v16s unless search clears the full criteria below.

## What went wrong in item 19

Line references use the pre-v18 tree at `54ebda8`. The evidence here comes from training diagnostics
and replayed dev runs in [EXPERIMENTS.md](../EXPERIMENTS.md).

1. **Memorization is the strongest explanation.** With `--layers-each`, each file gets about
   30,000 × 0.5 × (1,024 / 32) = 480,000 training record draws. Divide by the actual training counts
   (644, 658, 649, 869, 636, 653) and the expected visits are 745, 729, 740, **552**, 755, 735.
   `LayerSource.batch` returns the entire record when sub ≥ M (`train.py:177-203,604-616`).
   All 496 unordered pairs before filtering come from the same 32 labels on every visit. There
   are only 363, 328 and 340 distinct starts at 8–10 **before** holding out boards. Depths from one
   start are correlated. In v17a at 8×8, train/held agreement went from .588/.520 at 2k to
   .795/.528 at 8k to .936/.521 at 30k, below v16s's .556 on held boards throughout. Early stopping
   alone has little support. The life files had 12k–43k records and sampled 32 of 128 positions.
   Even that sampling scheme failed on finer comparisons in v16a (.972 train vs .849 held on lay3).
   More shuffling of the same small files is unlikely to suffice.

2. **The outcomes competed heavily with the successful losses.** Each selected file adds its own
   weighted mean, with no division by the number of files. Six outcomes contribute expected total
   coefficients of 0.75 in v17a and 3.0 in v17b, alongside 0.75 for all six life files combined,
   0.5 for lay and about 1 for the local teacher. Actual gradient norms can differ considerably.
   `layers_loss_*` logs the raw loss before weighting (`train.py:574-582,610-621,645-648`).
   A single shared network has to accommodate all of them. At 8×8 local teacher agreement fell
   .927 → .880 → .819 and held lifetime agreement fell .812 → .701 → .607. At W=1000 v17a
   was +2.34%, +2.99%, +3.65% at 8–10 (60/60, 30/30, 30/30 solved). v17b solved only 19/30
   at 10×10, so even its +27.02% on common solves understates the failure. This dose response
   implicates interference. Adding files also shifts both random streams relative to v16s,
   while a vs b changes just the weight. The runs do not isolate label noise, sample count and reuse.

3. **The check measured a different question.** The .7659 at D=8 is agreement on the 67,991
   pairs with unequal W=128 outcomes among 73,042 qualifying pairs. It was .7347 where v16s opposed
   W=32. The separate 8×8 teacher sided with W=32 only .5426 of the time on its disputed
   subset, vs .6258 overall. Both rollout beams used v16s, so their errors can be correlated.
   Within-record correlation was
   .530, and raising D from 8 to 12 only lifted agreement to .7719. This check used mixed
   two-beam `lay3_8x8` records. Training sampled single-beam lifetime records, with no comparable
   width check at 9–10. Restarting from a kept state clears previous moves and recent-layer history
   (`beam_gpu.py:356-389`). A solved rollout is an upper bound for a fresh narrow search.
   It cannot establish which child at a W=1000 cutoff will improve the final solution.
   Item 12's cross-beam gain alongside worse within-beam ordering and search is a warning here.

### Loss audit

- The sign and units are right. `layers.py:301-334` keeps positions and metadata aligned,
  replays returned strings, and stores suffix length. Depth is common, so adding it cancels.
  `train.py:316-323` takes one orientation with `t_i + gap < t_j` and minimizes
  `softplus((h_i - h_j)/tau)`. Gradient descent pushes the shorter position's score down, as
  required by the beam's ascending sort (`beam_gpu.py:479-491`). The per-file gap reaches both
  loss and evaluation (`train.py:385-392,467-474,614-616`). It filters labels, never sets a
  desired margin in network units. All qualifying pairs count equally within a batch, giving
  high-spread records more votes. A confidently wrong ordering gets a strong gradient even when
  its label was a lucky rollout.
- **Strict versus inclusive matters.** `rollout-check` uses ≥ D and removes referee ties
  (`layers.py:374-394`). Training uses > gap. Same-depth solved suffixes on a start have the
  same parity because every move flips blank color. Gaps 3/4/6/9/14/28 therefore mean minima
  4/6/8/10/16/30. For example, a difference of 8 passes the D=8 diagnostic but fails training
  with gap 8 or 9. This is a convention mismatch, with no evidence of a reversed loss.
- **Censoring is a real defect in using the general layer loss for outcomes.** An unsolved
  position has `solved=False` and `t=3*MD+50`. The cap is neither a solution nor proof another
  search can't solve it sooner. The loader ignores `solved`, and training passes an all-true mask.
  For instance, an unsuccessful search with MD=20 carries 110 and can lose to any solved label
  below 82 at gap 28. The two rollout reports also include caps in spreads and comparisons.
  Only 6/22,816 and 75/22,816 failed at 9 and 10, respectively, and zero at 5–8, so this can
  distort tails and gap choices but cannot explain the collapse everywhere. v18 masks failures
  before comparisons, fitting, scale limits and diagnostics. The old flags retain their semantics.

## Options ranked by expected improvement per GPU hour

1. **Shared head correction** using the existing 8–10 outcomes. Minutes to fit, roughly
   35–50 min through the pilot. A small gain is plausible with little capacity to memorize
   records and no extra search operations. Most of the full budget goes to measuring transfer.
2. **New on-policy data and a short update.** Generate 600 fresh training starts per size at
   8–10 with v16s W=1000. Sample eight spaced layers per start, eight positions each, W=32.
   On each draw sample four of eight without replacement. Freeze all but the last residual
   block and head. Use solved pairs differing by ≥8/14/28 with a .75/.25 soft target and
   penalize changes to v16s score differences on ordinary life records. Use one outcome size
   per step, weight .05, 3,000 steps × 16 records at 1e-5. Hold out whole starts. That gives
   roughly four visits per training record on average. Budget 1.7 h for the source beams and
   2.4 h for 38,400 rollouts per size at item 19 rates, plus update and evaluation. This can
   learn new features but risks forgetting. The soft target is a hypothesis, especially at 9–10.
3. **Use outcomes at inference.** At 40% of 1.3 × starting MD, sample eight distinct kept
   positions from a W=1000 beam, save their parent chains, and solve each suffix independently
   at W=128. Replay every complete path and keep the shortest, including the original. Compare
   to plain v16s at a width chosen by dev timing alone. At 8×8, eight × ~108 ms adds roughly
   half of W=1000 time even before small-batch overhead. This tests diversity directly. The
   overhead recurs on every solve, and the lookahead and transpose experiments favor width
   at equal time.

## Chosen experiment

[train/v18.py](v18.py) uses the original local `out_8x8.npz`, `out_9x9.npz` and
`out_10x10.npz` (respectively from `life_8x8`, `life2_9x9`, `life2_10x10`).
The archives store positions, labels, solved masks and metadata. They omit solution strings.
Use only the item 19 files generated with replay enabled. The archives alone cannot support a
second replay. No capped label is a move count. The code checks source, width, model basename,
size and array compatibility. Basenames do not prove checkpoint identity.

- Retain the original split `board % 10 == 1` for diagnostics only, before computing any fit
  statistics. All depths stay together. Train using the remaining starts. No selection by
  agreement, even held-out. The original 8×8 lifetime data also supplied positions to v16s.
- Take each unordered pair once within a record, both solved, |Δt| **≥ 8/14/28** for 8/9/10.
  Use the tested cutoff at 8, approximate item 19 spread scales elsewhere. These fixed
  screening thresholds say little about optimal-distance gaps. Weight each size equally,
  then each contributing start equally, then its eligible records equally, then their pairs
  equally. No repeated minibatches or epoch count. Thousands of pair votes from one board
  still carry the mass of one board.
- For each position get the fp32 base score h and its 33 derivatives J with respect to the
  head. In `model.py:66-73`, each cell adds softplus of a linear projection. J is the sum
  over cells of sigmoid(logit) times the head input with a 1 appended. MD has zero derivative.
  Only a forward pass is needed. The fit sees 2,158 training records × 32 positions,
  with convolutions in chunks of 2,048. No frozen teacher copies or activation tapes.
- Let Δ mean j minus i. Per size divide Δh and ΔJ by the same weighted RMS of Δh, giving z
  and x. Fit a shared direction d by ridge least squares on **sign**(Δt), using the objective

  ```text
  mean over sizes of E_pairs[(sign(Δt) - beta_size * z - x · d)^2] + lambda * ||d||²
  ```

  The free coefficient per size absorbs linear agreement already explained by v16s.
  Eliminate it by subtracting z times E[z x] from x. Solve the remaining 33×33 equations
  in float64 with λ = 0.1 times the mean diagonal of the pooled residual feature second moment.
  This asks which changes to the existing features explain additional preferences. A noisy,
  very long solve has the same target magnitude as any other qualifying solve. The fitted
  beta values are discarded. The original base score remains in the network.
- Start v18b at θ + s d with s ≤ 2, ||s d|| ≤ 10% of ||θ|| and RMS of the predicted
  margin change ≤ 25% of baseline margin RMS at **each** size. Measure RMS over all solved
  training pairs, including ties and small gaps. Re-evaluate the actual nonlinear scorer and
  halve s until the limit holds. v18a starts at half that step, with its own 12.5% limit and
  the same backoff. These limits constrain average disruption on the sampled positions.
  They cannot guarantee the ordering at the pruning cutoff or protect smaller boards by
  themselves. Both outputs use the existing `cfg`/`state` format. The trunk and search code
  are unchanged.

## Commands and time budget

Run from the repo root in Git Bash with the existing ROCm environment, `build/Release/gen_data.exe`,
`train/models/v16s.pt` and the three item 19 archives. No new labels, third-party files or
retraining of the base are needed. [v18_dev.py](v18_dev.py) runs one process at a time.
These commands are for the owner's GPU.

```bash
set -euo pipefail
export MIOPEN_FIND_MODE=FAST
py=.venv/Scripts/python.exe
mkdir -p train/data/v18
"$py" -u train/v18.py --device cuda --model train/models/v16s.pt \
  --data train/data --out train/models 2>&1 | tee train/data/v18/fit.log
"$py" -u train/v18_dev.py pilot --device cuda 2>&1 | tee train/data/v18/pilot.log
# Only reached after a pass. The runner checks the winner and checkpoint hashes again.
"$py" -u train/v18_dev.py full --device cuda 2>&1 | tee train/data/v18/full.log
```

**Pilot.** Generate 60 new dev boards each at 8–10 with `gen_data boards N 60 SEED OUT`,
seed = 3,300,000,000,000 + N × 1,000,000,000. Run v16s, v18a and v18b on exactly those
boards at W=1000. For every stage use `beam_gpu.py BOARDS CSV --model CKPT --amp --blend 0
--W W --K 12 --retry 0 --device cuda` with default cap, chunk and batch. No retry hides
a failure. Require **all** runs to verify every board. For a candidate to advance require

- pooled 8–10 change ≤ −0.40%, strictly shorter at two or more sizes and no size above +0.50%
- pooled 8–10 search time ≤ 1.10× v16s.

Choose the qualifying arm with the lowest pooled change, breaking ties toward v18a. Otherwise
stop. The pilot threshold deliberately accepts a lead smaller than single-size noise. It is
a screening decision only. At item 17 rates, 3 × 60 × (1.68 + 3.16 + 5.42) s ≈ 31 min.
Allow 5–15 min for fitting, repeated startup and replay. The pilot search budget is 75 min.
The runner writes `train/data/v18/pilot/choice.json` on success.

**Full.** Keep the winner fixed. Generate 200 new dev boards per size at 5–10 with seed
3,400,000,000,000 + N × 1,000,000,000. Compare to v16s at W=1000 on all six sizes
and W=2500 on the same 8–10 boards. The runner rejects duplicate starts and overlap
with the pilot. No decisions use benchmark boards, sheet test rows (row % 4 == 0),
Korf-50 or report_10x10. The independent dev starts measure transfer after selection.
W=1000 costs about 2 × 200 × 12.23 s = 82 min. For W=2500 allow 2 × 200 ×
(3.48 + ~7 + 11.44) s = 146 min, interpolating the unmeasured 9×9 time. Expect
**4–5 h full, roughly 5–6 h including the pilot** on one RX 9070 XT. The full search
budget is 8 h. These are estimates, with a timeout treated as incomplete.

## What counts as success

All comparisons use 100 × (sum candidate / sum baseline − 1) on paired starts. Pool by
summing moves across 8–10, so larger boards contribute more. Search time sums the batch
shares in the CSV, excluding startup. Each run reports solved/attempted, mean, ratio of
sums to MD, median per-board ratio and seconds/board, followed by paired win/tie/loss counts.
`beam_gpu.py` replays first. Before any gate, the runner replays strings using
`summarize.replay`, derives lengths itself and checks every ID and length against
`gen_data path` (`sp::verify`, temporary SPD1 file). Missing, invalid or duplicated rows
stop the comparison. No dropping hard boards.

Require all runs complete, no size worse than +0.50% at either width and pooled 8–10 time
≤ 1.05× at each width. At W=1000 require **≤ −0.65% pooled**, at least two large sizes
≤ −0.50%, and a pooled paired 95% bootstrap interval entirely below zero. At W=2500
require ≤ −0.30% pooled. The interval uses 5,000 draws with replacement within each
size, keeping both solutions of each board together (seed 18). It measures dev-board
uncertainty conditional on these checkpoints, excluding variation across training seeds.
Treat a single ±0.5% shift or agreement gain alone as inconclusive. Any missed gate leaves
v16s in place. Record a real run, including a negative one, as the next experimental item.

Run the CPU regression check from the same shell with `"$py" -B train/test_v18.py`.
