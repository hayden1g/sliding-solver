#!/bin/bash
# Polishes beam solutions with exact window re-solving (30 s/board, 3M-node budget per window).
# BIN: where the binaries are (default ./bin; CMake on Windows: BIN=build/Release).
BIN="${BIN:-./bin}"
cd "$(dirname "$0")"
S=12,20,28,36,44,60,80,100
$BIN/polish data/korf50_5x5.txt results/beam_W1e4_korf50.csv results/polish_korf50.csv 30 3000000 $S 2> results/polish_korf50.log
$BIN/polish data/uniform_6x6.txt results/beam_W1e4_6x6.csv results/polish_6x6.csv 30 3000000 $S 2> results/polish_6x6.log
head -51 results/beam_W1e4_8x8.csv > results/.beam8_first50.csv
$BIN/polish data/uniform_8x8.txt results/.beam8_first50.csv results/polish_8x8.csv 30 3000000 $S 2> results/polish_8x8.log
$BIN/polish data/uniform_10x10.txt results/beam_W1e4_10x10.csv results/polish_10x10.csv 30 3000000 $S 2> results/polish_10x10.log
echo done > results/polish_done.flag
