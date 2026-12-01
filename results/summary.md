| Size | Solved (verified) | Mean MD | Mean MD+LC | Mean moves | Moves / MD | Median ratio | Worst ratio | Sec/board |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4x4 | 100/100 | 36.7 | 38.4 | 51.8 | 1.414 | 1.405 | 1.690 | 0.43 |
| 5x5 | 100/100 | 75.5 | 78.3 | 106.5 | 1.410 | 1.412 | 1.714 | 1.30 |
| 6x6 | 100/100 | 133.9 | 137.7 | 192.0 | 1.434 | 1.430 | 1.672 | 2.75 |
| 7x7 | 100/100 | 220.1 | 223.9 | 322.1 | 1.463 | 1.459 | 1.667 | 5.48 |
| 8x8 | 100/100 | 329.0 | 333.6 | 494.5 | 1.503 | 1.497 | 1.632 | 9.21 |
| 9x9 | 50/50 | 473.4 | 479.3 | 796.8 | 1.683 | 1.538 | 7.340 | 16.38 |
| 10x10 | 47/50 | 656.4 | 662.8 | 1109.6 | 1.690 | 1.601 | 4.361 | 26.14 |

4x4 ground truth: 100 boards solved optimally (100 verified), mean optimal 51.60, optimal / MD = 1.408
4x4 beam vs optimal: mean excess 0.22 moves, optimal on 90/100 boards, worst +4
5x5 (Korf-Felner 50, known optimal): mean optimal 100.78 (optimal / MD = 1.335); beam mean 106.26, mean excess 5.48, optimal on 1/50, worst +14, verified 50/50

Beam + polish (exact window re-solving, windows 12–100, 30 s/board):

| Set | Verified | Beam moves | Polished moves | Saved | Beam / MD | Polished / MD | Sec/board | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| korf50 | 50/50 | 106.3 | 105.7 | 0.56 | 1.407 | 1.400 | 2.7 | excess over optimal 4.92, optimal on 3/50 |
| 6x6 | 100/100 | 192.0 | 190.7 | 1.32 | 1.434 | 1.424 | 7.4 |  |
| 8x8 | 50/50 | 498.2 | 493.4 | 4.84 | 1.503 | 1.489 | 24.7 |  |
| 10x10 | 47/47 | 1109.6 | 1043.8 | 65.79 | 1.690 | 1.590 | 30.3 |  |
