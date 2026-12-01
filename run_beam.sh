#!/bin/bash
# Reproduces results/: optimal 4x4, then the beam baseline (W=10000, K=14) on every set.
# 9x9 and 10x10 use the first 50 boards to keep the run under ~1 hour on 2 cores.
# BIN: where the binaries are (default ./bin; CMake on Windows: BIN=build/Release).
# PYTHON: interpreter for summarize.py (default python3; e.g. PYTHON=.venv/Scripts/python).
BIN="${BIN:-./bin}"
PYTHON="${PYTHON:-python3}"
set -e
cd "$(dirname "$0")"
$BIN/opt4 data/uniform_4x4.txt results/opt_4x4.csv pdb 2> results/opt_4x4.log
for n in 4 5 6 7 8; do
  $BIN/beam_baseline data/uniform_${n}x${n}.txt results/beam_W1e4_${n}x${n}.csv 10000 14 > /dev/null 2> results/beam_W1e4_${n}x${n}.log || true
done
$BIN/beam_baseline data/korf50_5x5.txt results/beam_W1e4_korf50.csv 10000 14 > /dev/null 2> results/beam_W1e4_korf50.log || true
for n in 9 10; do
  $BIN/beam_baseline data/uniform_${n}x${n}.txt results/beam_W1e4_${n}x${n}.csv 10000 14 0 50 > /dev/null 2> results/beam_W1e4_${n}x${n}.log || true
done
$PYTHON summarize.py
