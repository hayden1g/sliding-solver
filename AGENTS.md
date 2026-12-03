# AGENTS.md

Instructions for Codex (and any other coding agent) working in this repo.

**`CLAUDE.md` is the source of truth. Read it first and follow its "Rules that matter"**: every move
count must come from a replayed solution; the benchmark files in `data/` are fixed and checksummed;
Korf-50, the `data/` benchmarks and the DeepCubeA test split (`train/ext/dca_*_test.*`) are
report-only and are never used to pick models, checkpoints or settings.

## What Codex is used for here

1. **Independent code review.** Look for bugs that would silently change results: wrong move
   conventions, path reconstruction, deduplication/hashing, train/test leakage, label handling,
   off-by-one errors in solution lengths. For each finding give a concrete input or a minimal failing
   test, and the file/line. Don't rewrite working code or restyle it.
2. **Narrow side jobs**, one per branch named `codex/<topic>`, delivered as a pull request. Never
   push to `main`. A job is done only when it passes the existing checks that apply and the PR says
   which ones were run:
   - `test_core` (core library), `BEAM_CHECK=1 beam_baseline ...` (incremental scoring),
   - `python train/check_data.py <files>` (training data), `python summarize.py` (re-replays results),
   - `sha256sum -c data/SHA256SUMS` from `data/` (benchmark files untouched).

## Don't

- Train or retrain models, or do GPU work (that runs on the owner's machine).
- Regenerate or edit `data/`, or edit numbers in `results/` by hand.
- Edit `CLAUDE.md` or `CLAUDE.local.md`; propose changes in the PR description instead.
- Rely on anything in `CLAUDE.local.md` (machine-specific paths for the owner's PC).
