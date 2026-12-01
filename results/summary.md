| Size | Solved (verified) | Mean MD | Mean MD+LC | Mean moves | Moves / MD | Median ratio | Worst ratio | Sec/board |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4x4 | 100/100 | 36.7 | 38.4 | 51.8 | 1.414 | 1.405 | 1.690 | 0.47 |
| 5x5 | 100/100 | 75.5 | 78.3 | 106.5 | 1.410 | 1.412 | 1.714 | 1.25 |
| 6x6 | 100/100 | 133.9 | 137.7 | 192.0 | 1.434 | 1.430 | 1.672 | 2.62 |
| 7x7 | 100/100 | 220.1 | 223.9 | 322.1 | 1.463 | 1.459 | 1.667 | 5.53 |
| 8x8 | 100/100 | 329.0 | 333.6 | 494.3 | 1.503 | 1.497 | 1.632 | 9.70 |
| 9x9 | 49/50 | 473.8 | 479.7 | 749.7 | 1.582 | 1.537 | 3.289 | 15.04 |
| 10x10 | 47/50 | 656.4 | 662.8 | 1179.6 | 1.797 | 1.599 | 5.820 | 25.19 |

4x4 ground truth: 100 boards solved optimally (100 verified), mean optimal 51.60, optimal / MD = 1.408
4x4 beam vs optimal: mean excess 0.22 moves, optimal on 90/100 boards, worst +4
5x5 (Korf-Felner 50, known optimal): mean optimal 100.78 (optimal / MD = 1.335); beam mean 106.26, mean excess 5.48, optimal on 1/50, worst +14, verified 50/50

Beam + polish (exact window re-solving, windows 12–100, 30 s/board):

| Set | Verified | Beam moves | Polished moves | Saved | Beam / MD | Polished / MD | Sec/board | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| korf50 | 50/50 | 106.3 | 105.7 | 0.52 | 1.407 | 1.401 | 3.0 | excess over optimal 4.96, optimal on 3/50 |
| 6x6 | 100/100 | 192.0 | 190.5 | 1.44 | 1.434 | 1.423 | 7.5 |  |
| 8x8 | 50/50 | 497.9 | 492.9 | 5.00 | 1.503 | 1.488 | 23.0 |  |
| 10x10 | 47/47 | 1179.6 | 1060.2 | 119.36 | 1.797 | 1.615 | 30.1 |  |
