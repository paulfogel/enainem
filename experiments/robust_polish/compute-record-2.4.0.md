# Compute record, enAInem 2.4.0 (unreleased), 2026-12-25

Scripts are cited by the numbers given to them on 29 December 2026, when they were renumbered in sequence (old numbers in README.md); 22, 27 and 28 are the old numbers of scripts removed on that date.

Each script was run as `python NN_name.py <repository> [arguments]` against the working tree on `main`
(v2.3.0 plus the uncommitted 2.4.0 changes: `holdout`, second draw).
Python 3.10.12, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, Linux VM, one thread per script.
Scripts 13, 27 and 28 ran four at a time, so the timings of 28 are those of a loaded machine.
The 2.3.0 record, with a single draw, is `compute-record-2.3.0.md`.

## 12_estimator_three_way.py, arguments: O 20 (two draws)

```
design O: {'dims': (40, 25, 12), 'ranks': (3, 15)}, 20 replicates
cell                 fits | run-away  unverified | accepted: good poor  worst NRMSE | min caught
dense  none      r3     20 |        0           0 |             20    0       0.0091 |     -
dense  none      r15    20 |        0           0 |             20    0       0.0101 |     -
dense  scattered r3     20 |        0           0 |             20    0       0.0061 |   100%
dense  scattered r15    20 |        0           0 |             20    0       0.0098 |   100%
dense  fiber     r3     20 |        0           0 |             20    0       0.0061 |   100%
dense  fiber     r15    20 |        0           0 |             20    0       0.0099 |   100%
dense  slice     r3     20 |        0           0 |             20    0       0.0059 |   100%
dense  slice     r15    20 |        0           0 |             20    0       0.0098 |   100%
dense  total          160 |        0           0 |            160    0
sparse none      r3     20 |        0           6 |             14    0       0.0128 |     -
sparse none      r15    20 |        0           7 |             13    0       0.0958 |     -
sparse scattered r3     20 |        0           1 |             19    0       0.0040 |   100%
sparse scattered r15    20 |        0           2 |             18    0       0.0567 |   100%
sparse fiber     r3     20 |        3           8 |              8    1       0.2906 |    99%
sparse fiber     r15    20 |        1           6 |             13    0       0.0497 |   100%
sparse slice     r3     20 |        0           1 |             19    0       0.0050 |   100%
sparse slice     r15    20 |        0           5 |             15    0       0.0568 |   100%
sparse total          160 |        4          36 |            119    1
all                   320 |        4          36 |            279    1
```

## 12_estimator_three_way.py, arguments: A 10 (two draws)

```
design A: {'dims': (60, 30, 20), 'ranks': (3, 10), 'dist': 'exponential', 'zero_frac': 0.7, 'noise': 0.02, 'mag': 12.0}, 10 replicates
cell                 fits | run-away  unverified | accepted: good poor  worst NRMSE | min caught
dense  none      r3     10 |        0           0 |             10    0       0.0091 |     -
dense  none      r10    10 |        0           0 |             10    0       0.0087 |     -
dense  scattered r3     10 |        0           0 |             10    0       0.0055 |   100%
dense  scattered r10    10 |        0           0 |             10    0       0.0081 |   100%
dense  fiber     r3     10 |        0           0 |             10    0       0.0054 |   100%
dense  fiber     r10    10 |        0           0 |             10    0       0.0080 |   100%
dense  slice     r3     10 |        0           0 |             10    0       0.0055 |   100%
dense  slice     r10    10 |        0           0 |             10    0       0.0082 |   100%
dense  total           80 |        0           0 |             80    0
sparse none      r3     10 |        0           3 |              7    0       0.0120 |     -
sparse none      r10    10 |        0           4 |              6    0       0.0102 |     -
sparse scattered r3     10 |        0           0 |             10    0       0.0038 |   100%
sparse scattered r10    10 |        0           2 |              8    0       0.0369 |   100%
sparse fiber     r3     10 |        3           5 |              1    1       0.8278 |    98%
sparse fiber     r10    10 |        1           2 |              7    0       0.0037 |   100%
sparse slice     r3     10 |        0           0 |             10    0       0.0039 |   100%
sparse slice     r10    10 |        0           0 |             10    0       0.0366 |   100%
sparse total           80 |        4          16 |             59    1
all                   160 |        4          16 |            139    1
```

## 12_estimator_three_way.py, arguments: B 10 (two draws)

```
design B: {'dims': (25, 40, 15), 'ranks': (4, 8), 'dist': 'gamma', 'zero_frac': 0.5, 'noise': 0.05, 'mag': 5.0}, 10 replicates
cell                 fits | run-away  unverified | accepted: good poor  worst NRMSE | min caught
dense  none      r4     10 |        0           0 |             10    0       0.0248 |     -
dense  none      r8     10 |        0           0 |             10    0       0.0328 |     -
dense  scattered r4     10 |        0           0 |             10    0       0.0236 |   100%
dense  scattered r8     10 |        0           0 |             10    0       0.0320 |   100%
dense  fiber     r4     10 |        0           0 |             10    0       0.0240 |   100%
dense  fiber     r8     10 |        0           0 |             10    0       0.0320 |   100%
dense  slice     r4     10 |        0           0 |             10    0       0.0233 |   100%
dense  slice     r8     10 |        0           0 |             10    0       0.0331 |   100%
dense  total           80 |        0           0 |             80    0
sparse none      r4     10 |        0           0 |             10    0       0.0193 |     -
sparse none      r8     10 |        0           0 |             10    0       0.0188 |     -
sparse scattered r4     10 |        0           0 |             10    0       0.0128 |   100%
sparse scattered r8     10 |        0           0 |             10    0       0.0123 |   100%
sparse fiber     r4     10 |        0           0 |             10    0       0.0129 |   100%
sparse fiber     r8     10 |        0           0 |             10    0       0.0124 |   100%
sparse slice     r4     10 |        0           0 |             10    0       0.0129 |   100%
sparse slice     r8     10 |        0           0 |             10    0       0.0132 |   100%
sparse total           80 |        0           0 |             80    0
all                   160 |        0           0 |            160    0
```

## 13_holdout_draws.py, arguments: 20

```
320 tensors, 3 draws each, replicates 0 to 19, cut 0.05

FIRST DRAW, good fits refused: 38
  with a planted outlier left in the score: 0
  whose error falls to the cut once planted outliers are removed: 0
  on sparse tensors: 38 | in cells without outliers: 13
  truly good (final < 0.02): 8 | between 0.02 and 0.1: 30

UP TO n DRAWS (accept the first that passes)
  draws  accepted  <0.02  0.02-0.1  poor | refused
  1       259      235     23        1  |   61
  2       272      243     28        1  |   48
  3       291      252     37        2  |   29
  dense: refused with 1, 2, 3 draws: [0, 0, 0] of 160
  sparse: refused with 1, 2, 3 draws: [61, 48, 29] of 160

draws passed out of 3 -> tensors: {0: 29, 1: 33, 2: 29, 3: 229}
majority rule (2 of 3): accepted 258, poor 0, refused 62

LINES EMPTIED BY THE DRAW, 62 sparse tensors whose draws disagree:
  passing draws have fewer in 28, more in 29, the same in 5; Wilcoxon signed-rank p = 0.63
  one fit on the draw with first draw           : accepted 259, refused 61
  one fit on the draw with fewest emptied lines : accepted 256, refused 64
  one fit on the draw with most emptied lines   : accepted 261, refused 59
```

## 27_cold_full_vs_warm.py, arguments: 20

```
320 tensors, replicates 0 to 19

all    cold: {'good': 292, 'poor': 28}  warm: {'good': 296, 'poor': 18, 'run-away': 6}
       (cold, warm): {('good', 'good'): 279, ('good', 'poor'): 9, ('good', 'run-away'): 4, ('poor', 'good'): 17, ('poor', 'poor'): 9, ('poor', 'run-away'): 2}
dense  cold: {'good': 160}  warm: {'good': 160}
       (cold, warm): {('good', 'good'): 160}
sparse cold: {'poor': 28, 'good': 132}  warm: {'good': 136, 'poor': 18, 'run-away': 6}
       (cold, warm): {('good', 'good'): 119, ('good', 'poor'): 9, ('good', 'run-away'): 4, ('poor', 'good'): 17, ('poor', 'poor'): 9, ('poor', 'run-away'): 2}

honest entries masked, cold / warm, and planted outliers missed, cold / warm (medians)
  dense  none        536 /   541     0 /   0
  dense  scattered     0 /     0     0 /   0
  dense  fiber         0 /     0     0 /   0
  dense  slice         0 /     0     0 /   0
  sparse none        118 /   114     0 /   0
  sparse scattered     0 /     0     0 /   0
  sparse fiber         0 /     0     0 /   0
  sparse slice         0 /     0     0 /   0

agreement, both good (279): median 0.0001, max 0.0908; one poor at least (35): min 0.0002, median 0.1462
check alone: accepted 259, of which poor 1
check and agreement <= 0.05: accepted 247, poor 0, good lost 11
check and agreement <= 0.1: accepted 251, poor 1, good lost 8
```

## 28_regular_fit_first.py, arguments: tensor 20

```
tensor (40, 25, 12), 1280 fits, 40 per line (ranks 3 and 15, replicates 0 to 19)

condition           overall: min   median | by line: min   median | passing 0.05: overall  by line  both | poor among both
dense
  none                     0.003    0.005 |        0.005    0.006 |                 40       40    40 |   0
  scattered 160 x3         0.958   15.009 |        0.922    1.040 |                  0        0     0 |   0
  scattered 160 x6         0.975   14.464 |        0.981    1.189 |                  0        0     0 |   0
  scattered 160 x12        0.999   15.194 |        1.000    1.857 |                  0        0     0 |   0
  fiber x3                 0.334    0.611 |        0.320    0.638 |                  0        0     0 |   0
  fiber x6                 0.363    0.621 |        0.344    0.687 |                  0        0     0 |   0
  fiber x12                0.374    0.620 |        0.355    0.663 |                  0        0     0 |   0
  slice x3                 0.007    0.019 |        0.081    0.139 |                 37        0     0 |   0
  slice x6                 0.005    0.013 |        0.094    0.167 |                 40        0     0 |   0
  slice x12                0.003    0.009 |        0.135    0.231 |                 40        0     0 |   0
  scattered 5 x3           0.668   12.257 |        0.068    0.339 |                  0        0     0 |   0
  scattered 5 x12          0.991   21.134 |        0.068    0.994 |                  0        0     0 |   0
  scattered 20 x3          1.233   26.245 |        0.334    1.333 |                  0        0     0 |   0
  scattered 20 x12         1.197   38.359 |        0.651    5.863 |                  0        0     0 |   0
  scattered 40 x3          1.012   25.801 |        0.504    0.987 |                  0        0     0 |   0
  scattered 40 x12         1.038   35.191 |        0.977    3.018 |                  0        0     0 |   0
sparse
  none                     0.003    0.005 |        0.006    0.013 |                 31       37    31 |   0
  scattered 160 x3         1.014   21.185 |        1.000    2.221 |                  0        0     0 |   0
  scattered 160 x6         1.537   24.507 |        1.000    2.998 |                  0        0     0 |   0
  scattered 160 x12        1.544   24.247 |        1.000    3.211 |                  0        0     0 |   0
  fiber x3                 0.372    0.633 |        0.371    0.712 |                  0        0     0 |   0
  fiber x6                 0.372    0.634 |        0.374    0.708 |                  0        0     0 |   0
  fiber x12                0.380    0.634 |        0.374    0.704 |                  0        0     0 |   0
  slice x3                 0.003    0.015 |        0.008    0.387 |                 39        9     9 |   8
  slice x6                 0.002    0.012 |        0.008    0.675 |                 39        4     4 |   3
  slice x12                0.004    0.010 |        0.054    0.931 |                 38        0     0 |   0
  scattered 5 x3           0.989   28.216 |        0.043    0.744 |                  0        1     0 |   0
  scattered 5 x12          0.999  168.620 |        0.082    1.000 |                  0        0     0 |   0
  scattered 20 x3          0.606   57.658 |        0.999    9.932 |                  0        0     0 |   0
  scattered 20 x12         1.475   54.743 |        1.000   20.739 |                  0        0     0 |   0
  scattered 40 x3          1.007   35.693 |        1.000    4.922 |                  0        0     0 |   0
  scattered 40 x12         1.180   39.547 |        1.000    1.830 |                  0        0     0 |   0

contaminated passing, of 1200: overall 233, by line 14, both 13

clean, median time in ms: fit on 90% | all entries warm | all entries cold ; good fits warm, cold
  dense  r3       35 |     9 |    12 ; 20, 20 of 20
  dense  r15     543 |    55 |    62 ; 20, 20 of 20
  sparse r3       10 |     2 |     5 ; 19, 15 of 20
  sparse r15     422 |    38 |    43 ; 19, 19 of 20
```

## 28_regular_fit_first.py, arguments: matrix 20

```
matrix (120, 25), 880 fits, 40 per line (ranks 3 and 15, replicates 0 to 19)

condition           overall: min   median | by line: min   median | passing 0.05: overall  by line  both | poor among both
dense
  none                     0.004    0.013 |        0.006    0.013 |                 37       40    37 |   0
  scattered 40 x3          1.059   13.236 |        0.567    1.213 |                  0        0     0 |   0
  scattered 40 x12         9.055   32.889 |        0.924    5.731 |                  0        0     0 |   0
  column 3 x3              0.016    0.184 |        0.071    0.123 |                 14        0     0 |   0
  column 3 x6              0.010    0.594 |        0.071    0.158 |                  9        0     0 |   0
  column 3 x12             0.006    1.099 |        0.096    0.201 |                  5        0     0 |   0
  column 3 x20             0.007    0.972 |        0.103    0.209 |                  2        0     0 |   0
  column 6 x3              0.009    0.048 |        0.043    0.127 |                 20        1     1 |   1
  column 6 x6              0.006    0.119 |        0.050    0.143 |                 17        1     1 |   1
  column 6 x12             0.003    0.168 |        0.072    0.173 |                 14        0     0 |   0
  column 6 x20             0.004    0.133 |        0.132    0.196 |                 11        0     0 |   0
sparse
  none                     0.003    0.007 |        0.009    0.016 |                 24       28    24 |   0
  scattered 40 x3          2.007   34.159 |        0.965    4.606 |                  0        0     0 |   0
  scattered 40 x12        13.623   65.552 |        0.999   11.145 |                  0        0     0 |   0
  column 3 x3              0.010    0.457 |        0.036    0.328 |                 13        2     2 |   2
  column 3 x6              0.011    0.535 |        0.124    0.502 |                  9        0     0 |   0
  column 3 x12             0.011    0.398 |        0.187    0.605 |                  3        0     0 |   0
  column 3 x20             0.012    0.458 |        0.150    0.662 |                  2        0     0 |   0
  column 6 x3              0.006    0.100 |        0.008    0.359 |                 19        6     6 |   6
  column 6 x6              0.004    0.142 |        0.037    0.482 |                 16        2     2 |   2
  column 6 x12             0.005    0.139 |        0.087    0.573 |                 13        0     0 |   0
  column 6 x20             0.004    0.125 |        0.236    0.702 |                 12        0     0 |   0

contaminated passing, of 800: overall 179, by line 12, both 12

clean, median time in ms: fit on 90% | all entries warm | all entries cold ; good fits warm, cold
  dense  r3       48 |     6 |     7 ; 20, 20 of 20
  dense  r15     212 |    20 |    21 ; 20, 20 of 20
  sparse r3        9 |     2 |     3 ; 20, 19 of 20
  sparse r15     449 |    29 |    34 ; 16, 20 of 20
```

## 14_blind_spot.py

```
replicate, draw | masked of training | scored, flagged | relative error: kept  masked  scored  flagged  all hidden | share of squared error on masked | NRMSE
  11, 3          |   81 of 10757 (0.8%) | 1237,   6    |                0.042   0.741   0.039    0.432       0.409 |                            0.95 | 0.665
  12, 1          |  163 of 10715 (1.5%) | 1264,  21    |                0.006   0.316   0.008    0.061       0.050 |                            1.00 | 0.274
  11, 1          |   79 of 10804 (0.7%) | 1191,   5    |                0.083   0.026   0.085    0.022       0.043 |                            0.34 | 0.041
```

## 05_polish_centre.py, with the threshold rule (arguments: the PMC arrays)

```
==============================================================
MEAN  (as implemented)
==============================================================
data    kind   min caught  max false  median NRMSE     worst
dense   scat         100%          0        0.0062    0.0070
dense   col          100%          0        0.0060    0.0068
sparse  scat         100%          0        0.0037    0.0795
sparse  col          100%          0        0.0036    0.0055

PMC untouched: discards 2427 of 49620 nonzero (4.89%)

==============================================================
MEDIAN (as published)
==============================================================
data    kind   min caught  max false  median NRMSE     worst
dense   scat         100%          0        0.0062    0.0070
dense   col          100%          0        0.0060    0.0068
sparse  scat         100%          0        0.0037    0.0795
sparse  col          100%          0        0.0036    0.0055

PMC untouched: discards 2430 of 49620 nonzero (4.90%)
```

## 15_rule_on_later_designs.py, arguments: A 10

```
design A: {'dims': (60, 30, 20), 'ranks': (3, 10), 'dist': 'exponential', 'zero_frac': 0.7, 'noise': 0.02, 'mag': 12.0}, 10 replicates
cell                  | fixed: blind  min caught  max honest flagged | rule: blind  min caught  max honest flagged  thresholds reached
dense  none      r3    |     -          -         1517         |     -          -         1808       [0.01, 0.03]; moved in 1
dense  none      r10   |     -          -         1733         |     -          -         1733       [0.01]; moved in 0
dense  scattered r3    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  scattered r10   |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  fiber     r3    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  fiber     r10   |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  slice     r3    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  slice     r10   |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
sparse none      r3    |     -          -          401         |     -          -          401       [0.01]; moved in 0
sparse none      r10   |     -          -          386         |     -          -          386       [0.01]; moved in 0
sparse scattered r3    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
sparse scattered r10   |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
sparse fiber     r3    |    10         0%            0         |     0        91%            0       [0.2, 0.3, 0.5]; moved in 10
sparse fiber     r10   |    10         0%            0         |     0        95%            0       [0.3, 0.5]; moved in 10
sparse slice     r3    |     2         0%            0         |     0       100%            0       [0.01, 0.02]; moved in 3
sparse slice     r10   |     0         7%            0         |     0       100%            0       [0.01, 0.02]; moved in 1
fits without outliers where the rule left its first rung: 1 of 40
```

## 15_rule_on_later_designs.py, arguments: B 10

```
design B: {'dims': (25, 40, 15), 'ranks': (4, 8), 'dist': 'gamma', 'zero_frac': 0.5, 'noise': 0.05, 'mag': 5.0}, 10 replicates
cell                  | fixed: blind  min caught  max honest flagged | rule: blind  min caught  max honest flagged  thresholds reached
dense  none      r4    |     -          -          800         |     -          -          800       [0.01, 0.02]; moved in 2
dense  none      r8    |     -          -          804         |     -          -          804       [0.01, 0.02]; moved in 1
dense  scattered r4    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  scattered r8    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  fiber     r4    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  fiber     r8    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  slice     r4    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
dense  slice     r8    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
sparse none      r4    |     -          -          427         |     -          -          427       [0.01]; moved in 0
sparse none      r8    |     -          -          480         |     -          -          480       [0.01]; moved in 0
sparse scattered r4    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
sparse scattered r8    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
sparse fiber     r4    |     2         0%            0         |     0       100%            0       [0.02, 0.03, 0.05, 0.1]; moved in 10
sparse fiber     r8    |     0        84%            0         |     0       100%            0       [0.01, 0.02]; moved in 9
sparse slice     r4    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
sparse slice     r8    |     0       100%            0         |     0       100%            0       [0.01]; moved in 0
fits without outliers where the rule left its first rung: 3 of 40
```

## 16_clean_arrays.py, arguments: O 20

```
design O: {'dims': (40, 25, 12), 'ranks': (3, 15), 'dist': 'exponential', 'zero_frac': 0.7, 'noise': 0.02}, 20 replicates, no outliers
cell         | refused  trimmed |  NRMSE ordinary   NRMSE robust   |  truth ordinary  truth robust |    agree     | closer same worse | ord. poor | random
dense  r3    |     0+0      457 | 0.005 / 0.006  0.008 / 0.009 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
dense  r15   |     0+0      588 | 0.009 / 0.010  0.009 / 0.010 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 1
sparse r3    |     0+6       93 | 0.004 / 0.606  0.009 / 0.013 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     5     9     0 | 5 (5)     | 9
sparse r15   |     0+7      130 | 0.012 / 0.101  0.019 / 0.096 |   0.01 / 0.00    0.00 / 0.00  | 0.00 / 0.00  |     1     8     4 | 15 (1)     | 20
refused 13 of 80 (run-away + failed check); of 67 accepted: closer 6, same 57, worse 4; ordinary fit poor in 20, of which the robust fit recovered 6
```

## 16_clean_arrays.py, arguments: A 20

```
design A: {'dims': (60, 30, 20), 'ranks': (3, 10), 'dist': 'exponential', 'zero_frac': 0.7, 'noise': 0.02}, 20 replicates, no outliers
cell         | refused  trimmed |  NRMSE ordinary   NRMSE robust   |  truth ordinary  truth robust |    agree     | closer same worse | ord. poor | random
dense  r3    |     0+0     1305 | 0.005 / 0.006  0.008 / 0.009 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
dense  r10   |     0+0     1614 | 0.007 / 0.008  0.008 / 0.009 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
sparse r3    |     0+6      224 | 0.003 / 0.496  0.009 / 0.013 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     3    11     0 | 4 (3)     | 9
sparse r10   |     0+9      288 | 0.003 / 0.098  0.008 / 0.015 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     1    10     0 | 3 (1)     | 13
refused 15 of 80 (run-away + failed check); of 65 accepted: closer 4, same 61, worse 0; ordinary fit poor in 7, of which the robust fit recovered 4
```

## 16_clean_arrays.py, arguments: B 20

```
design B: {'dims': (25, 40, 15), 'ranks': (4, 8), 'dist': 'gamma', 'zero_frac': 0.5, 'noise': 0.05}, 20 replicates, no outliers
cell         | refused  trimmed |  NRMSE ordinary   NRMSE robust   |  truth ordinary  truth robust |    agree     | closer same worse | ord. poor | random
dense  r4    |     0+0      753 | 0.021 / 0.024  0.023 / 0.025 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
dense  r8    |     0+0      766 | 0.028 / 0.032  0.028 / 0.033 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
sparse r4    |     0+0      300 | 0.011 / 0.415  0.018 / 0.026 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     1    19     0 | 1 (1)     | 0
sparse r8    |     0+0      436 | 0.012 / 0.185  0.016 / 0.019 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     2    18     0 | 2 (2)     | 5
refused 0 of 80 (run-away + failed check); of 80 accepted: closer 3, same 77, worse 0; ordinary fit poor in 3, of which the robust fit recovered 3
```
