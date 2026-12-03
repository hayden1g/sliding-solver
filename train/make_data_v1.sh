#!/bin/bash
# v1 training data. Run from the repo root (Git Bash on Windows: BIN=build/Release ./train/make_data_v1.sh).
#   1. DeepCubeA solves for 5x5-8x8 from dph's public sheet (train split only; the test split is held out)
#   2. Fresh 10x10 boards solved by beam_baseline (W=10000) + polish, since the sheet has no 10x10
# Keeps exact4.bin from v0 (train/make_data.sh). Needs openpyxl in the venv for step 1.
set -e
cd "$(dirname "$0")/.."
BIN="${BIN:-./bin}"
PY="${PY:-python}"
COUNT10="${COUNT10:-300}"
POLISH_S="${POLISH_S:-30}"
mkdir -p train/data train/ext

$PY train/fetch_dca.py
for n in 5 6 7 8; do
  $BIN/gen_data path train/ext/dca_${n}x${n}_train.txt train/ext/dca_${n}x${n}_train.csv train/data/path_dca_${n}x${n}.bin
done

b=train/data/train_boards_10x10.txt
$BIN/gen_data boards 10 "$COUNT10" 2010000000000 $b
$BIN/beam_baseline $b train/data/beam_10x10.csv 10000 14 > /dev/null 2> train/data/beam_10x10.log || true
$BIN/polish $b train/data/beam_10x10.csv train/data/polish_10x10.csv "$POLISH_S" 3000000 12,20,28,36,44,60,80,100 2> train/data/polish_10x10.log || true
$BIN/gen_data path $b train/data/polish_10x10.csv train/data/path_10x10.bin

$PY train/check_data.py train/data/path_dca_*.bin train/data/path_10x10.bin
