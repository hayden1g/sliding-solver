#!/bin/bash
# Builds the v0 training data. Run from the repo root (Git Bash on Windows: BIN=build/Release ./train/make_data.sh).
# Seeds are far from the benchmark seeds (n*1000003+i), and benchmark boards are never used for training.
#   exact4:  COUNT4 fresh 4x4 boards solved optimally -> every position on each optimal path (exact labels)
#   6x6/8x8: fresh boards solved by beam_baseline + polish -> positions along the solutions (upper bounds)
set -e
cd "$(dirname "$0")/.."
BIN="${BIN:-./bin}"
COUNT4="${COUNT4:-100000}"
COUNT6="${COUNT6:-1000}"
COUNT8="${COUNT8:-300}"
POLISH_S="${POLISH_S:-20}"
mkdir -p train/data

$BIN/gen_data exact4 train/data/exact4.bin "$COUNT4" 1000000000000 pdb

for n in 6 8; do
  count=$COUNT6; [ "$n" = 8 ] && count=$COUNT8
  seed=$((2000000000000 + n * 1000000000))
  b=train/data/train_boards_${n}x${n}.txt
  $BIN/gen_data boards $n "$count" $seed $b
  $BIN/beam_baseline $b train/data/beam_${n}x${n}.csv 10000 14 > /dev/null 2> train/data/beam_${n}x${n}.log || true
  $BIN/polish $b train/data/beam_${n}x${n}.csv train/data/polish_${n}x${n}.csv "$POLISH_S" 3000000 12,20,28,36,44,60,80,100 2> train/data/polish_${n}x${n}.log || true
  $BIN/gen_data path $b train/data/polish_${n}x${n}.csv train/data/path_${n}x${n}.bin
done
ls -la train/data
