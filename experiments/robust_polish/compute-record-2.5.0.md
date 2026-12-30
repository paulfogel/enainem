# Compute record, working tree of 27 December 2026 (towards 2.5.0)

Scripts are cited by the numbers given to them on 29 December 2026, when they were renumbered in sequence (old numbers in README.md); 22, 27 and 28 are the old numbers of scripts removed on that date.

Every block is the unedited output of one script of this folder, run on the
working tree with its default settings. ORL timings were taken with one other
process running.

Environment: Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, Pillow 12.3.0; Linux x86_64, 4 processors; one thread per process.

Tests: 109 passed, 14 warnings, 6 subtests passed in 28.94s

## 17_orl_faces.py, arguments: 10 hrw nndsvda

```
ORL: 400 images of 40 subjects, 1110 pixels each; values 9 to 228; 10 noise draws; init nndsvda
clean images, fast-HALS: RRE 0.1231  ACC 0.7075  NMI 0.8277

block noise: 67600 of 444000 pixels whitened (15.2%); mean over 10 draws (min to max)
method                              RRE                      ACC                      NMI   time, s
fast-HALS      0.4139 (0.4100 to 0.4207) 0.2100 (0.1950 to 0.2300) 0.3720 (0.3482 to 0.3978)      0.76
robust         0.1353 (0.1345 to 0.1361) 0.7363 (0.6900 to 0.7925) 0.8511 (0.8161 to 0.8837)      2.15
weighted CIM   0.3108 (0.3038 to 0.3187) 0.4500 (0.4125 to 0.4725) 0.6071 (0.5790 to 0.6287)     24.11
robust: whitened pixels set aside 100.0% (100.0 to 100.0); honest pixels set aside 9516 (2.5%); threshold [np.float64(0.1)]; second-stage fit alone 1.33 s


salt noise: 66400 of 444000 pixels whitened (15.0%); mean over 10 draws (min to max)
method                              RRE                      ACC                      NMI   time, s
fast-HALS      0.2893 (0.2886 to 0.2899) 0.4867 (0.4700 to 0.5075) 0.6435 (0.6112 to 0.6685)      0.79
robust         0.1310 (0.1289 to 0.1326) 0.7213 (0.6850 to 0.7350) 0.8407 (0.8282 to 0.8577)      2.22
weighted CIM   0.1318 (0.1316 to 0.1323) 0.7005 (0.6775 to 0.7325) 0.8308 (0.8047 to 0.8527)     26.76
robust: whitened pixels set aside 94.2% (93.1 to 95.8); honest pixels set aside 9852 (2.6%); threshold [np.float64(0.1)]; second-stage fit alone 1.40 s
```

## 01_multiplicative_control.py, arguments: (none)

```
data    kind            stage 1       masked cold         mult warm         mult cold
dense   scat      0.0773/0.1430     0.0061/0.0067     0.0127/0.0159     0.0725/0.4503
dense   col       0.2646/0.4836     0.0060/0.0068     0.1993/0.2783     0.1997/0.2460
sparse  scat      0.1122/0.5652     0.0036/0.0057     0.0067/0.5301     0.1734/0.6764
sparse  col       0.5631/0.6999     0.0035/0.0055     0.5586/0.6738     0.4191/0.6257
threshold: adaptive
```

## 03_rank_design.py, arguments: (none)

```
data    corruption  true fit | fixed: blind refused worst | adaptive: blind refused min caught worst
dense   scattered     3   3 |            0       0  0.0067 |               0       0       100%  0.0067
dense   scattered     3  15 |            0       0  0.0050 |               0       0       100%  0.0050
dense   scattered    15   3 |            0       0  0.4811 |               0       0       100%  0.4811
dense   scattered    15  15 |            0       0  0.0271 |               0       0       100%  0.0271
dense   column        3   3 |            0       0  0.0082 |               0       0       100%  0.0082
dense   column        3  15 |            0       0  0.0053 |               0       0       100%  0.0053
dense   column       15   3 |            0       0  0.4934 |               0       0       100%  0.4934
dense   column       15  15 |            0       0  0.0378 |               0       0       100%  0.0378
sparse  scattered     3   3 |            0       0  0.0045 |               0       0       100%  0.0045
sparse  scattered     3  15 |            0       0  0.0032 |               0       0       100%  0.0032
sparse  scattered    15   3 |            0       0  0.6509 |               0       0       100%  0.6509
sparse  scattered    15  15 |            0       0  0.0588 |               0       0       100%  0.0588
sparse  column        3   3 |            0       0  0.0050 |               0       0       100%  0.0050
sparse  column        3  15 |            0       0  0.0032 |               0       0       100%  0.0032
sparse  column       15   3 |            0       0  0.6261 |               0       0       100%  0.6261
sparse  column       15  15 |            0       0  0.0568 |               0       0       100%  0.0568
```

## 04_tau_sweep.py, arguments: (none)

```
Blind replicates out of 20, rank 3 fitted to rank-3 data

    tau    dense/scattered       dense/column   sparse/scattered      sparse/column
   0.01                  0                  0                  0                  8
   0.02                  0                  0                  0                  0
   0.03                  0                  0                  0                  0
   0.05                  0                  0                  0                  0
   0.10                  0                  0                  0                  0

Trimming on UNCONTAMINATED data (median entries flagged over 20 reps)

    tau        dense       sparse
   0.01          145           65
   0.02          166           72
   0.03          180           79
   0.05          196           86
   0.10          226          102
```

## 05_polish_centre.py, arguments: (none)

```
==============================================================
MEAN  (as implemented)
==============================================================
data    kind   min caught  max false  median NRMSE     worst
dense   scat         100%          0        0.0062    0.0070
dense   col          100%          0        0.0060    0.0068
sparse  scat         100%          0        0.0037    0.0795
sparse  col          100%          0        0.0036    0.0055

PMC arrays not found ([Errno 2] No such file or directory: './pmc_male.npy'); synthetic cells above still stand.

==============================================================
MEDIAN (as published)
==============================================================
data    kind   min caught  max false  median NRMSE     worst
dense   scat         100%          0        0.0062    0.0070
dense   col          100%          0        0.0060    0.0068
sparse  scat         100%          0        0.0037    0.0795
sparse  col          100%          0        0.0036    0.0055

PMC arrays not found ([Errno 2] No such file or directory: './pmc_male.npy'); synthetic cells above still stand.
```

## 06_clean_cost.py, arguments: (none)

```
(a) clean data: ordinary against robust    [median / worst over 20 reps]
    Worst matters: the robust refit can land in a bad basin on CLEAN data
    and diverge. Restarts cure it; the default n_restarts=1 does not.
data     rank          ordinary            robust   trimmed
dense       3   0.0061 /  0.0067   0.0087 /  0.0288       226   refused 0
dense      15   0.0153 /  0.0267   0.1719 /  1.0415       315   refused 0
sparse      3   0.0039 /  0.3922   0.0143 /  0.2918       102   refused 0
sparse     15   0.0209 /  0.0560   0.6720 /  2.3310       180   refused 1

(b) which entries, or how many? rank 15, same count masked at random
data        robust   random mask   count
dense       0.1719        0.0312     315
sparse      0.6720        0.0427     180

(c) how much restarts recover, rank 15, clean data
data     1 restart  5 restarts
dense       0.1719      0.1458
sparse      0.6720      0.3151
```

## 07_matrix_design.py, arguments: all

```
dense/scattered        fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0067  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/scattered        adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0067  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/scattered       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0038 worst   0.0045  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/scattered       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0038 worst   0.0045  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/column 12%       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0062 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/column 12%       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0062 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 12%      fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 12%      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/clean            fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0087 worst   0.0288  >0.1:  0 | honest flagged med  226 | rule moved  0
dense/clean            adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0087 worst   0.0288  >0.1:  0 | honest flagged med  226 | rule moved  0
sparse/clean           fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0143 worst   0.2918  >0.1:  1 | honest flagged med  102 | rule moved  0
sparse/clean           adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0143 worst   0.2918  >0.1:  1 | honest flagged med  102 | rule moved  0
dense/column 24%       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/column 24%       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 24%      fixed    refused  0 | blind  0  min caught  67.9%  incomplete 20 | NRMSE med 0.9947 worst   1.0711  >0.1: 20 | honest flagged med    0 | rule moved  0
sparse/column 24%      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0049  >0.1:  0 | honest flagged med    0 | rule moved 12
sparse/column 3x       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 3x       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 6x       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 6x       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 20x      fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 20x      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/column r15       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0153 worst   0.0378  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/column r15       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0153 worst   0.0378  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column r15      fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0311 worst   0.0568  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column r15      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0311 worst   0.0568  >0.1:  0 | honest flagged med    0 | rule moved  0
clean 600x5 r2         fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.2990 worst   1.1741  >0.1: 14 | honest flagged med  245 | rule moved  0
clean 600x5 r2         adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.2990 worst   1.1741  >0.1: 14 | honest flagged med  245 | rule moved  0
clean 1000x3 r2        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.6774 worst   2.5371  >0.1: 17 | honest flagged med  260 | rule moved  0
clean 1000x3 r2        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.6774 worst   2.5371  >0.1: 17 | honest flagged med  260 | rule moved  0
clean 1500x2 r1        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.5915 worst   1.0535  >0.1: 17 | honest flagged med  246 | rule moved  0
clean 1500x2 r1        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.5915 worst   1.0535  >0.1: 17 | honest flagged med  246 | rule moved  0
clean dense r15        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.1719 worst   1.0415  >0.1: 17 | honest flagged med  315 | rule moved  0
clean dense r15        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.1719 worst   1.0415  >0.1: 17 | honest flagged med  315 | rule moved  0
clean sparse r15       fixed    refused  1 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.6720 worst   2.3310  >0.1: 19 | honest flagged med  180 | rule moved  0
clean sparse r15       adaptive refused  1 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.6720 worst   2.3310  >0.1: 19 | honest flagged med  180 | rule moved  0
```

## 12_estimator_three_way.py, arguments: O 20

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

## 12_estimator_three_way.py, arguments: A 10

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

## 12_estimator_three_way.py, arguments: B 10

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

## 18_start_by_sparsity.py, arguments: 20

```
20 replicates; second stage from: nndsvd | nndsvda | random
zeroed  rank  outliers   zero share |  median   worst  >0.1 |  median   worst  >0.1 |  median   worst  >0.1
  0.0     3  scattered       0.0% |  0.0062  0.0081     0 |  0.0061  0.0073     0 |  0.0062  0.0071     0
  0.0     3  column          0.0% |  0.0062  0.0075     0 |  0.0061  0.0072     0 |  0.0061  0.0073     0
  0.0    15  scattered       0.0% |  0.0141  0.0291     0 |  0.0222  0.0326     0 |  0.0234  0.0385     0
  0.0    15  column          0.0% |  0.0150  0.0250     0 |  0.0218  0.0351     0 |  0.0242  0.0363     0
  0.2     3  scattered       3.2% |  0.0049  0.0057     0 |  0.0049  0.0057     0 |  0.0049  0.0057     0
  0.2     3  column          3.2% |  0.0050  0.0062     0 |  0.0050  0.0062     0 |  0.0049  0.0063     0
  0.2    15  scattered       0.0% |  0.0218  0.0396     0 |  0.0284  0.0436     0 |  0.0296  0.0407     0
  0.2    15  column          0.0% |  0.0214  0.0311     0 |  0.0332  0.0514     0 |  0.0274  0.0495     0
  0.4     3  scattered      20.0% |  0.0043  0.0048     0 |  0.0043  0.0048     0 |  0.0043  0.0048     0
  0.4     3  column         20.0% |  0.0043  0.0050     0 |  0.0043  0.0050     0 |  0.0043  0.0050     0
  0.4    15  scattered       0.1% |  0.0108  0.0592     0 |  0.0208  0.0418     0 |  0.0192  0.0526     0
  0.4    15  column          0.1% |  0.0190  0.0451     0 |  0.0201  0.0481     0 |  0.0274  0.0488     0
  0.6     3  scattered      42.0% |  0.0040  0.0044     0 |  0.0040  0.0044     0 |  0.0040  0.0044     0
  0.6     3  column         42.0% |  0.0040  0.0049     0 |  0.0040  0.0049     0 |  0.0040  0.0049     0
  0.6    15  scattered       7.7% |  0.0111  0.0622     0 |  0.0047  0.0394     0 |  0.0050  0.0586     0
  0.6    15  column          7.7% |  0.0247  0.0535     0 |  0.0277  0.0604     0 |  0.0181  0.0537     0
  0.7     3  scattered      50.4% |  0.0038  0.0045     0 |  0.0038  0.0045     0 |  0.0038  0.1362     1
  0.7     3  column         50.4% |  0.0040  0.0050     0 |  0.0040  0.0050     0 |  0.0040  0.0050     0
  0.7    15  scattered      24.0% |  0.0214  0.0588     0 |  0.0382  0.0735     0 |  0.0306  0.0952     0
  0.7    15  column         24.0% |  0.0311  0.0568     0 |  0.0320  0.0632     0 |  0.0258  0.0666     0
  0.8     3  scattered      58.4% |  0.0038  0.0045     0 |  0.0038  0.0045     0 |  0.0038  0.0045     0
  0.8     3  column         58.4% |  0.0039  0.0045     0 |  0.0039  0.0045     0 |  0.0039  0.0045     0
  0.8    15  scattered      51.3% |  0.0216  0.0652     0 |  0.0278  0.0660     0 |  0.0399  0.0878     0
  0.8    15  column         51.3% |  0.0386  0.0615     0 |  0.0376  0.0753     0 |  0.0301  0.0869     0
  0.9     3  scattered      64.6% |  0.0037  0.0042     0 |  0.0038  0.1935     1 |  0.0039  0.3886     3
  0.9     3  column         64.6% |  0.0037  0.0045     0 |  0.0037  0.0045     0 |  0.0039  0.4148     4
  0.9    15  scattered      81.5% |  0.0174  0.0360     0 |  0.0190  0.0368     0 |  0.0358  0.1364     1
  0.9    15  column         81.5% |  0.0108  0.0870     0 |  0.0138  0.0416     0 |  0.0314  0.0793     0
```

## 17_orl_faces.py, arguments: 10 hr random

```
ORL: 400 images of 40 subjects, 1110 pixels each; values 9 to 228; 10 noise draws; init random
clean images, fast-HALS: RRE 0.1230  ACC 0.6725  NMI 0.8254

block noise: 67600 of 444000 pixels whitened (15.2%); mean over 10 draws (min to max)
method                              RRE                      ACC                      NMI   time, s
fast-HALS      0.4137 (0.4104 to 0.4195) 0.2190 (0.1900 to 0.2550) 0.3845 (0.3449 to 0.4184)      0.74
robust         0.1354 (0.1348 to 0.1361) 0.6883 (0.6575 to 0.7250) 0.8228 (0.8030 to 0.8478)      2.12
robust: whitened pixels set aside 100.0% (100.0 to 100.0); honest pixels set aside 9516 (2.5%); threshold [np.float64(0.1)]; second-stage fit alone 1.29 s


salt noise: 66400 of 444000 pixels whitened (15.0%); mean over 10 draws (min to max)
method                              RRE                      ACC                      NMI   time, s
fast-HALS      0.2883 (0.2875 to 0.2892) 0.5150 (0.4900 to 0.5600) 0.6731 (0.6583 to 0.7126)      0.73
robust         0.1308 (0.1289 to 0.1322) 0.6705 (0.6475 to 0.7350) 0.8066 (0.7925 to 0.8407)      2.16
robust: whitened pixels set aside 94.2% (93.1 to 95.8); honest pixels set aside 9852 (2.6%); threshold [np.float64(0.1)]; second-stage fit alone 1.33 s
```

## 17_orl_faces.py, arguments: 10 hr nndsvd

```
ORL: 400 images of 40 subjects, 1110 pixels each; values 9 to 228; 10 noise draws; init nndsvd
clean images, fast-HALS: RRE 0.1225  ACC 0.4525  NMI 0.6137

block noise: 67600 of 444000 pixels whitened (15.2%); mean over 10 draws (min to max)
method                              RRE                      ACC                      NMI   time, s
fast-HALS      0.4139 (0.4096 to 0.4199) 0.2313 (0.2175 to 0.2475) 0.4016 (0.3724 to 0.4120)      0.77
robust         0.1354 (0.1347 to 0.1359) 0.6920 (0.6425 to 0.7375) 0.8268 (0.7924 to 0.8557)      2.15
robust: whitened pixels set aside 100.0% (100.0 to 100.0); honest pixels set aside 9516 (2.5%); threshold [np.float64(0.1)]; second-stage fit alone 1.33 s


salt noise: 66400 of 444000 pixels whitened (15.0%); mean over 10 draws (min to max)
method                              RRE                      ACC                      NMI   time, s
fast-HALS      0.2892 (0.2884 to 0.2904) 0.3405 (0.3000 to 0.3750) 0.5182 (0.4611 to 0.5461)      0.79
robust         0.1305 (0.1282 to 0.1326) 0.6962 (0.6300 to 0.7225) 0.8248 (0.7862 to 0.8421)      2.09
robust: whitened pixels set aside 94.2% (93.1 to 95.8); honest pixels set aside 9852 (2.6%); threshold [np.float64(0.1)]; second-stage fit alone 1.33 s
```

## Second run, 27 December 2026, 13:05 to 13:50

After `holdout_cut` was added. Tests: 114 passed, 14 warnings, 6 subtests passed in 50.62s

Same environment. 37 runs, three processes at a time, all ended without error. The 15 runs of the
first part other than script 17 gave the same output, character for character; they are not repeated.
The three runs of script 17 gave the same errors and clustering scores; their times were longer
(ordinary 1.1 to 1.2 s, robust 3.1 to 3.6 s, weighted 30 to 35 s) because three processes shared the
machine, so the times of the first part, taken with one other process, are the ones to quote.
The blocks below are the runs that the first part does not hold.

## 17_orl_faces.py, arguments: 3 hr nndsvda, default threshold 0.01 (through _with_tau.py 0.01)

```
[default threshold 0.01; second-stage start as init]
ORL: 400 images of 40 subjects, 1110 pixels each; values 9 to 228; 3 noise draws; init nndsvda
clean images, fast-HALS: RRE 0.1231  ACC 0.7075  NMI 0.8277
  block draw 0 done
  block draw 1 done
  block draw 2 done

block noise: 67600 of 444000 pixels whitened (15.2%); mean over 3 draws (min to max)
method                              RRE                      ACC                      NMI   time, s
fast-HALS      0.4130 (0.4119 to 0.4145) 0.2058 (0.1975 to 0.2150) 0.3715 (0.3617 to 0.3765)      2.02
robust         0.3384 (0.3377 to 0.3398) 0.3558 (0.3175 to 0.3825) 0.5139 (0.4889 to 0.5356)     20.75
robust: whitened pixels set aside 53.5% (53.3 to 53.7); honest pixels set aside 8 (0.0%); threshold [np.float64(0.01)]; second-stage fit alone 19.71 s

  salt draw 0 done
  salt draw 1 done
  salt draw 2 done

salt noise: 66400 of 444000 pixels whitened (15.0%); mean over 3 draws (min to max)
method                              RRE                      ACC                      NMI   time, s
fast-HALS      0.2896 (0.2893 to 0.2899) 0.4783 (0.4700 to 0.4925) 0.6397 (0.6302 to 0.6506)      1.21
robust         0.1710 (0.1686 to 0.1755) 0.7058 (0.6725 to 0.7475) 0.8305 (0.7985 to 0.8596)     19.43
robust: whitened pixels set aside 55.1% (52.6 to 56.3); honest pixels set aside 6 (0.0%); threshold [np.float64(0.01)]; second-stage fit alone 18.53 s
```

## 01_multiplicative_control.py, arguments: fixed

```
data    kind            stage 1       masked cold         mult warm         mult cold
dense   scat      0.0773/0.1430     0.0061/0.0067     0.0127/0.0159     0.0725/0.4503
dense   col       0.2646/0.4836     0.0060/0.0068     0.1993/0.2783     0.1997/0.2460
sparse  scat      0.1122/0.5652     0.0036/0.0057     0.0067/0.5301     0.1734/0.6764
sparse  col       0.5631/0.6999     0.0035/0.0055     0.5586/0.6738     0.4191/0.6257
threshold: fixed
```

## 01_multiplicative_control.py, arguments: fixed, default threshold 0.01 (through _with_tau.py 0.01)

```
[default threshold 0.01; second-stage start as init]
data    kind            stage 1       masked cold         mult warm         mult cold
dense   scat      0.0773/0.1430     0.0061/0.0067     0.0127/0.0159     0.0725/0.4503
dense   col       0.2646/0.4836     0.0060/0.0068     0.1993/0.2783     0.1997/0.2460
sparse  scat      0.1122/0.5652     0.0036/0.0057     0.0067/0.5301     0.1734/0.6764
sparse  col       0.5631/0.6999     0.0800/0.4296     0.5586/0.6738     0.4191/0.6257
threshold: fixed
```

## 02_restarts_and_tol.py, arguments: (none)

```
(a) basin or budget -- more iteration on the same masks
 max_iter    median     worst
      200    0.0037    0.0795
     2000    0.0037    0.0795
     8000    0.0037    0.0771
   expected: 0.0037/0.0795, 0.0037/0.0795, 0.0037/0.0771 -- a basin

(b) refit tolerance, one fit and five restarts
     tol    1 fit med/worst   5 restarts med/worst
   1e-06   0.0037/0.0795        0.0036/0.0057
   1e-04   0.0037/0.0795        0.0036/0.0057
   1e-03   0.0038/0.0795        0.0038/0.0795
   expected: restarts fix the worst case at 1e-6 and 1e-4, not at 1e-3

(c) through the public API
data    kind   restarts    median     worst
sparse  scat          1    0.0037    0.0795
sparse  scat          5    0.0036    0.0057
dense   col           1    0.0060    0.0068
dense   col           5    0.0059    0.0067
   expected sparse/scat: 0.0037/0.0795 at 1, 0.0036/0.0057 at 5
```

## 03_rank_design.py, arguments: (none), default threshold 0.01 (through _with_tau.py 0.01)

```
[default threshold 0.01; second-stage start as init]
data    corruption  true fit | fixed: blind refused worst | adaptive: blind refused min caught worst
dense   scattered     3   3 |            0       0  0.0067 |               0       0       100%  0.0067
dense   scattered     3  15 |            0       0  0.0050 |               0       0       100%  0.0050
dense   scattered    15   3 |            0       0  0.4811 |               0       0       100%  0.4811
dense   scattered    15  15 |            0       0  0.0271 |               0       0       100%  0.0271
dense   column        3   3 |            0       0  0.0082 |               0       0       100%  0.0082
dense   column        3  15 |            0       0  0.0053 |               0       0       100%  0.0053
dense   column       15   3 |            0       0  0.4934 |               0       0       100%  0.4934
dense   column       15  15 |            0       0  0.0378 |               0       0       100%  0.0378
sparse  scattered     3   3 |            0       0  0.0045 |               0       0       100%  0.0045
sparse  scattered     3  15 |            0       0  0.0032 |               0       0       100%  0.0032
sparse  scattered    15   3 |            0       0  0.6509 |               0       0       100%  0.6509
sparse  scattered    15  15 |            0       0  0.0588 |               0       0       100%  0.0588
sparse  column        3   3 |            8       1  0.4641 |               0       0       100%  0.0050
sparse  column        3  15 |            8       0  0.0054 |               0       0       100%  0.0032
sparse  column       15   3 |            0       0  0.6261 |               0       0       100%  0.6261
sparse  column       15  15 |            0       0  0.0568 |               0       0       100%  0.0568
```

## 06_clean_cost.py, arguments: (none), default threshold 0.01 (through _with_tau.py 0.01)

```
[default threshold 0.01; second-stage start as init]
(a) clean data: ordinary against robust    [median / worst over 20 reps]
    Worst matters: the robust refit can land in a bad basin on CLEAN data
    and diverge. Restarts cure it; the default n_restarts=1 does not.
data     rank          ordinary            robust   trimmed
dense       3   0.0061 /  0.0067   0.0074 /  0.0088       145   refused 0
dense      15   0.0153 /  0.0267   0.0872 /  1.8010       162   refused 0
sparse      3   0.0039 /  0.3922   0.0092 /  0.2911        65   refused 0
sparse     15   0.0209 /  0.0560   0.3777 /  3.5008       117   refused 0

(b) which entries, or how many? rank 15, same count masked at random
data        robust   random mask   count
dense       0.0872        0.0201     162
sparse      0.3777        0.0379     117

(c) how much restarts recover, rank 15, clean data
data     1 restart  5 restarts
dense       0.0872      0.0807
sparse      0.3777      0.3753
```

## 07_matrix_design.py, arguments: all, default threshold 0.01 (through _with_tau.py 0.01)

```
[default threshold 0.01; second-stage start as init]
dense/scattered        fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0067  >0.1:  0 | honest flagged med    0 | rule moved 20
dense/scattered        adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0067  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/scattered       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0038 worst   0.0045  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/scattered       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0038 worst   0.0045  >0.1:  0 | honest flagged med    0 | rule moved 20
dense/column 12%       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0062 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved 20
dense/column 12%       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0062 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/column 12%      fixed    refused  1 | blind  8  min caught   0.0%  incomplete 13 | NRMSE med 0.1487 worst   0.4641  >0.1: 10 | honest flagged med    0 | rule moved 19
sparse/column 12%      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved 20
dense/clean            fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0074 worst   0.0088  >0.1:  0 | honest flagged med  145 | rule moved 20
dense/clean            adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0074 worst   0.0088  >0.1:  0 | honest flagged med  145 | rule moved 20
sparse/clean           fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0092 worst   0.2911  >0.1:  1 | honest flagged med   65 | rule moved 20
sparse/clean           adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0092 worst   0.2911  >0.1:  1 | honest flagged med   65 | rule moved 20
dense/column 24%       fixed    refused  0 | blind 20  min caught   0.0%  incomplete 20 | NRMSE med 0.2321 worst   0.3301  >0.1: 20 | honest flagged med    0 | rule moved 20
dense/column 24%       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/column 24%      fixed    refused  0 | blind 20  min caught   0.0%  incomplete 20 | NRMSE med 0.3191 worst   0.5136  >0.1: 20 | honest flagged med    0 | rule moved 20
sparse/column 24%      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0049  >0.1:  0 | honest flagged med    0 | rule moved 12
sparse/column 3x       fixed    refused  0 | blind  7  min caught   0.0%  incomplete 16 | NRMSE med 0.1475 worst   0.4636  >0.1: 12 | honest flagged med    0 | rule moved 20
sparse/column 3x       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/column 6x       fixed    refused  0 | blind  8  min caught   0.0%  incomplete 15 | NRMSE med 0.1495 worst   0.4640  >0.1: 11 | honest flagged med    0 | rule moved 20
sparse/column 6x       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/column 20x      fixed    refused  1 | blind  8  min caught   0.0%  incomplete 10 | NRMSE med 0.1350 worst   0.4642  >0.1: 10 | honest flagged med    0 | rule moved 19
sparse/column 20x      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved 20
dense/column r15       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0153 worst   0.0378  >0.1:  0 | honest flagged med    0 | rule moved 20
dense/column r15       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0153 worst   0.0378  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/column r15      fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0311 worst   0.0568  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/column r15      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0311 worst   0.0568  >0.1:  0 | honest flagged med    0 | rule moved 20
clean 600x5 r2         fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0437 worst   1.0516  >0.1:  8 | honest flagged med  169 | rule moved 20
clean 600x5 r2         adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0437 worst   1.0516  >0.1:  8 | honest flagged med  169 | rule moved 20
clean 1000x3 r2        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.5309 worst   0.9209  >0.1: 17 | honest flagged med  184 | rule moved 20
clean 1000x3 r2        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.5309 worst   0.9209  >0.1: 17 | honest flagged med  184 | rule moved 20
clean 1500x2 r1        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.4147 worst   0.9685  >0.1: 13 | honest flagged med  177 | rule moved 20
clean 1500x2 r1        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.4147 worst   0.9685  >0.1: 13 | honest flagged med  177 | rule moved 20
clean dense r15        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0872 worst   1.8010  >0.1:  9 | honest flagged med  162 | rule moved 20
clean dense r15        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0872 worst   1.8010  >0.1:  9 | honest flagged med  162 | rule moved 20
clean sparse r15       fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.3777 worst   3.5008  >0.1: 18 | honest flagged med  117 | rule moved 20
clean sparse r15       adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.3777 worst   3.5008  >0.1: 18 | honest flagged med  117 | rule moved 20
```

## 09_kappa_sweep.py, arguments: (none)

```
kappa           clean/d           clean/s           col12/d           col12/s           col24/d           col24/s           col3x/s
0.50                286               104    0   0   0.0082    0   0   0.0050    0   0   0.0082    0   0   0.0049    0   0   0.0050
0.60                256               102    0   0   0.0082    0   0   0.0050    0   0   0.0082    0   0   0.0049    0   0   0.0050
0.70                234               102    0   0   0.0082    0   0   0.0050    0   0   0.0082    0   0   0.0049    0   0   0.0050
0.80                234               102    0   0   0.0082    0   0   0.0050    0   0   0.0082    0   0   0.0049    0   0   0.0050
0.90                226               102    0   0   0.0082    0   0   0.0050    0   0   0.0082    0   0   0.0049    0   0   0.0050
0.95                226               102    0   0   0.0082    0   0   0.0050    0   0   0.0082    0   1   0.1587    0   0   0.0050
1.00                226               102    0   0   0.0082    0   0   0.0050    0   0   0.0082    0  13   1.0711    0   0   0.0050
```

## 08_three_way.py, arguments: 10

```
dense  none      r3  refused  0/10 | NRMSE med   0.0077 worst    0.0102 | bad(>1) 0 good(<0.1) 10
dense  none      r15 refused  0/10 | NRMSE med   0.0094 worst    0.0115 | bad(>1) 0 good(<0.1) 10
dense  scattered r3  refused  0/10 | NRMSE med   0.0052 worst    0.0057 | bad(>1) 0 good(<0.1) 10
dense  scattered r15 refused  0/10 | NRMSE med   0.0090 worst    0.0096 | bad(>1) 0 good(<0.1) 10
dense  fiber     r3  refused  0/10 | NRMSE med   0.0051 worst    0.0058 | bad(>1) 0 good(<0.1) 10
dense  fiber     r15 refused  0/10 | NRMSE med   0.0090 worst    0.0094 | bad(>1) 0 good(<0.1) 10
dense  slice     r3  refused  0/10 | NRMSE med   0.0052 worst    0.0056 | bad(>1) 0 good(<0.1) 10
dense  slice     r15 refused  0/10 | NRMSE med   0.0090 worst    0.0095 | bad(>1) 0 good(<0.1) 10
sparse none      r3  refused  0/10 | NRMSE med   0.0106 worst    0.6790 | bad(>1) 0 good(<0.1) 8
sparse none      r15 refused  0/10 | NRMSE med   0.0707 worst    0.2659 | bad(>1) 0 good(<0.1) 7
sparse scattered r3  refused  0/10 | NRMSE med   0.0035 worst    0.0039 | bad(>1) 0 good(<0.1) 10
sparse scattered r15 refused  0/10 | NRMSE med   0.0157 worst    0.0389 | bad(>1) 0 good(<0.1) 10
sparse fiber     r3  refused  0/10 | NRMSE med   0.0038 worst    0.9831 | bad(>1) 0 good(<0.1) 7
sparse fiber     r15 refused  0/10 | NRMSE med   0.0297 worst    0.1090 | bad(>1) 0 good(<0.1) 8
sparse slice     r3  refused  0/10 | NRMSE med   0.0043 worst    0.6819 | bad(>1) 0 good(<0.1) 8
sparse slice     r15 refused  0/10 | NRMSE med   0.0067 worst    0.0238 | bad(>1) 0 good(<0.1) 10

accepted fits 160: good 148, middle 12, bad 0; non-finite accepted 0
  undetermined contribution s1         good   min 0  median 0  max 4.7
  undetermined contribution s1         middle min 0  median 0  max 5.91
  min rho among large contributions    good   min 0.000218  median 1  max 1
  min rho among large contributions    middle min 4.34e-07  median 0.00513  max 1
```

## 10_holdout_first.py, arguments: (none)

```
replicates 0 to 9
fits 160: refused as run-away 3; final fit good 149, poor 8
fit on 90%: good 145, poor 12

the poor final fits      NRMSE 90%  NRMSE final  hidden error  ratio to kept  flagged ratio
  sparse none      r3  rep 6     0.679       0.679        0.336          1.17          1.33
  sparse none      r15 rep 3     0.279       0.279        0.155          1.11          1.32
  sparse none      r15 rep 8     0.211       0.149        0.099          0.86          1.16
  sparse none      r15 rep 9     0.209       0.137        0.196          1.05          1.30
  sparse scattered r3  rep 8     0.184       0.180        0.136          0.73          0.84
  sparse fiber     r3  rep 0     0.391       0.394        0.991         18.00          1.00
  sparse fiber     r3  rep 3     0.869       0.877        0.854         11.64          1.14
  sparse fiber     r15 rep 7     0.110       0.109        0.110          1.05          0.91

hidden error         good: min 0.0027 median 0.00531 max 8.83 | poor: min 0.0986 median 0.176 max 0.991
ratio to kept error  good: min 0.71 median 1.11 max 3.08e+03 | poor: min 0.73 median 1.08 max 18
flagged ratio        good: min 0.535 median 0.984 max 1.47 | poor: min 0.844 median 1.15 max 1.33

As a gate (refuse above a cut):
  hidden error         poor refused with no good fit refused:  0 of 8;  good refused to refuse every poor one:  10 of 149
  ratio to kept error  poor refused with no good fit refused:  0 of 8;  good refused to refuse every poor one: 146 of 149
  flagged ratio        poor refused with no good fit refused:  0 of 8;  good refused to refuse every poor one: 119 of 149
  hidden error above 0.05: refuses  8 of 8 poor and  22 of 149 good
  hidden error above 0.10: refuses  7 of 8 poor and  10 of 149 good
  hidden error above 0.20: refuses  3 of 8 poor and   4 of 149 good
  hidden error above 0.30: refuses  3 of 8 poor and   3 of 149 good
  ratio to kept above 1.5: refuses  2 of 8 poor and  19 of 149 good
  ratio to kept above 2.0: refuses  2 of 8 poor and  12 of 149 good
  ratio to kept above 3.0: refuses  2 of 8 poor and   6 of 149 good
  ratio to kept above 5.0: refuses  2 of 8 poor and   2 of 149 good

Where the gate at 0.05 refuses a good fit:
  dense  none      good refused  0 of 20;  poor refused 0 of 0
  dense  scattered good refused  0 of 20;  poor refused 0 of 0
  dense  fiber     good refused  0 of 20;  poor refused 0 of 0
  dense  slice     good refused  0 of 20;  poor refused 0 of 0
  sparse none      good refused  6 of 16;  poor refused 4 of 4
  sparse scattered good refused  4 of 19;  poor refused 1 of 1
  sparse fiber     good refused  7 of 14;  poor refused 3 of 3
  sparse slice     good refused  5 of 20;  poor refused 0 of 0
```

## 11_holdout_other_designs.py, arguments: A

```
design A: {'dims': (60, 30, 20), 'ranks': (3, 10), 'dist': 'exponential', 'zero_frac': 0.7, 'noise': 0.02, 'mag': 12.0}
fits 160: refused as run-away 7; final fit good 138, poor 15
gate at 0.05: accepted 125, of which good 125 and poor 0; refused 28, of which poor 15 and good 13
hidden error  good: median 0.00478 max 0.214 | poor: min 0.0893 median 0.191

cell                 fits  good  poor | accepted: good poor | refused: good poor | min caught
dense  none      r3     10    10     0 |            10    0 |            0    0 |     -
dense  none      r10    10    10     0 |            10    0 |            0    0 |     -
dense  scattered r3     10    10     0 |            10    0 |            0    0 |   100%
dense  scattered r10    10    10     0 |            10    0 |            0    0 |   100%
dense  fiber     r3     10    10     0 |            10    0 |            0    0 |   100%
dense  fiber     r10    10    10     0 |            10    0 |            0    0 |   100%
dense  slice     r3     10    10     0 |            10    0 |            0    0 |   100%
dense  slice     r10    10    10     0 |            10    0 |            0    0 |   100%
sparse none      r3     10     9     1 |             7    0 |            2    1 |     -
sparse none      r10    10     7     3 |             4    0 |            3    3 |     -
sparse scattered r3     10     9     1 |             8    0 |            1    1 |   100%
sparse scattered r10    10     7     3 |             5    0 |            2    3 |   100%
sparse fiber     r3      5     3     2 |             2    0 |            1    2 |    99%
sparse fiber     r10     8     5     3 |             5    0 |            0    3 |   100%
sparse slice     r3     10     9     1 |             8    0 |            1    1 |   100%
sparse slice     r10    10     9     1 |             6    0 |            3    1 |   100%

poor fits accepted:
```

## 11_holdout_other_designs.py, arguments: B

```
design B: {'dims': (25, 40, 15), 'ranks': (4, 8), 'dist': 'gamma', 'zero_frac': 0.5, 'noise': 0.05, 'mag': 5.0}
fits 160: refused as run-away 0; final fit good 159, poor 1
gate at 0.05: accepted 159, of which good 159 and poor 0; refused 1, of which poor 1 and good 0
hidden error  good: median 0.0124 max 0.0294 | poor: min 0.102 median 0.102

cell                 fits  good  poor | accepted: good poor | refused: good poor | min caught
dense  none      r4     10    10     0 |            10    0 |            0    0 |     -
dense  none      r8     10    10     0 |            10    0 |            0    0 |     -
dense  scattered r4     10    10     0 |            10    0 |            0    0 |   100%
dense  scattered r8     10    10     0 |            10    0 |            0    0 |   100%
dense  fiber     r4     10    10     0 |            10    0 |            0    0 |   100%
dense  fiber     r8     10    10     0 |            10    0 |            0    0 |   100%
dense  slice     r4     10    10     0 |            10    0 |            0    0 |   100%
dense  slice     r8     10    10     0 |            10    0 |            0    0 |   100%
sparse none      r4     10    10     0 |            10    0 |            0    0 |     -
sparse none      r8     10    10     0 |            10    0 |            0    0 |     -
sparse scattered r4     10    10     0 |            10    0 |            0    0 |   100%
sparse scattered r8     10    10     0 |            10    0 |            0    0 |   100%
sparse fiber     r4     10    10     0 |            10    0 |            0    0 |   100%
sparse fiber     r8     10     9     1 |             9    0 |            0    1 |   100%
sparse slice     r4     10    10     0 |            10    0 |            0    0 |   100%
sparse slice     r8     10    10     0 |            10    0 |            0    0 |   100%

poor fits accepted:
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

## 14_blind_spot.py, arguments: (none)

```
replicate, draw | masked of training | scored, flagged | relative error: kept  masked  scored  flagged  all hidden | share of squared error on masked | NRMSE
  11, 3          |   81 of 10757 (0.8%) | 1237,   6    |                0.042   0.741   0.039    0.432       0.409 |                            0.95 | 0.665
  12, 1          |  163 of 10715 (1.5%) | 1264,  21    |                0.006   0.316   0.008    0.061       0.050 |                            1.00 | 0.274
  11, 1          |   79 of 10804 (0.7%) | 1191,   5    |                0.083   0.026   0.085    0.022       0.043 |                            0.34 | 0.041
```

## 15_rule_on_later_designs.py, arguments: A 10, default threshold 0.1 (through _with_tau.py 0.1, with START = 0.1 in a copy of the script so that its count of fits where the rule raised the threshold is right)

```
[default threshold 0.1; second-stage start as init]
design A: {'dims': (60, 30, 20), 'ranks': (3, 10), 'dist': 'exponential', 'zero_frac': 0.7, 'noise': 0.02, 'mag': 12.0}, 10 replicates
cell                  | fixed: blind  min caught  max honest flagged | rule: blind  min caught  max honest flagged  thresholds reached
dense  none      r3    |     -          -         2351         |     -          -         4344       [0.1, 0.5]; moved in 7
dense  none      r10   |     -          -         2924         |     -          -         5491       [0.1, 0.2, 0.5]; moved in 9
dense  scattered r3    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  scattered r10   |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  fiber     r3    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  fiber     r10   |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  slice     r3    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  slice     r10   |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse none      r3    |     -          -          546         |     -          -          546       [0.1]; moved in 0
sparse none      r10   |     -          -          566         |     -          -          566       [0.1]; moved in 0
sparse scattered r3    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse scattered r10   |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse fiber     r3    |     0        61%            0         |     0        91%            0       [0.2, 0.3, 0.5]; moved in 10
sparse fiber     r10   |     0        65%            0         |     0        95%            0       [0.3, 0.5]; moved in 10
sparse slice     r3    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse slice     r10   |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
fits without outliers where the rule left its first rung: 16 of 40
```

## 15_rule_on_later_designs.py, arguments: B 10, default threshold 0.1 (same)

```
[default threshold 0.1; second-stage start as init]
design B: {'dims': (25, 40, 15), 'ranks': (4, 8), 'dist': 'gamma', 'zero_frac': 0.5, 'noise': 0.05, 'mag': 5.0}, 10 replicates
cell                  | fixed: blind  min caught  max honest flagged | rule: blind  min caught  max honest flagged  thresholds reached
dense  none      r4    |     -          -         1294         |     -          -         2509       [0.1, 0.5]; moved in 9
dense  none      r8    |     -          -         1405         |     -          -         2834       [0.1, 0.2, 0.5]; moved in 8
dense  scattered r4    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  scattered r8    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  fiber     r4    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  fiber     r8    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  slice     r4    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
dense  slice     r8    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse none      r4    |     -          -          710         |     -          -          710       [0.1]; moved in 0
sparse none      r8    |     -          -          815         |     -          -          815       [0.1]; moved in 0
sparse scattered r4    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse scattered r8    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse fiber     r4    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse fiber     r8    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse slice     r4    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
sparse slice     r8    |     0       100%            0         |     0       100%            0       [0.1]; moved in 0
fits without outliers where the rule left its first rung: 17 of 40
```

## 19_time_without_outliers.py, arguments: /path/to/ORL (run alone; the script has since been changed to read the stored reduced images, which are the same pixels)

```
median time in seconds and median relative error ||X - model|| / ||X||; fits: ordinary, robust, weighted
data without outliers            fits |      ord      rob      wgt | rob/ord wgt/ord wgt/rob |    ord    rob    wgt | robust refused
matrix 120x25 dense, fitted rank 3   10 |    0.007    0.060    0.397 |     8.8    58.2     6.6 | 0.0042 0.0061 0.0237 | 0
matrix 120x25 dense, fitted rank 15   10 |    0.012    0.180    0.459 |    14.7    37.5     2.6 | 0.0032 0.2240 0.0970 | 0
matrix 120x25 sparse, fitted rank 3   10 |    0.002    0.010    0.406 |     4.3   176.6    41.1 | 0.0036 0.0138 0.0268 | 0
matrix 120x25 sparse, fitted rank 15   10 |    0.012    0.152    0.470 |    12.3    38.1     3.1 | 0.0023 1.3178 0.3836 | 0
array 40x25x12 dense, rank 3        5 |    0.011    0.071    2.451 |     6.3   217.3    34.7 | 0.0041 0.0059 0.0061 | 0
array 40x25x12 dense, rank 15       5 |    0.040    0.269    3.072 |     6.7    76.4    11.4 | 0.0047 0.0050 0.0526 | 0
array 40x25x12 sparse, rank 3       5 |    0.005    0.025    0.387 |     5.1    79.1    15.6 | 0.0037 0.0092 0.6258 | 0
array 40x25x12 sparse, rank 15      5 |    0.039    0.139    3.144 |     3.6    80.7    22.7 | 0.0029 0.0410 0.3330 | 0
array 60x30x20 dense, rank 3        5 |    0.012    0.081    4.191 |     7.0   359.0    51.5 | 0.0040 0.0067 0.0046 | 0
array 60x30x20 dense, rank 10       5 |    0.039    0.213    5.628 |     5.4   143.4    26.4 | 0.0046 0.0051 0.0056 | 0
array 60x30x20 sparse, rank 3       5 |    0.006    0.078    3.337 |    12.9   549.6    42.7 | 0.0035 0.0090 0.2704 | 0
array 60x30x20 sparse, rank 10      5 |    0.012    0.139    3.359 |    11.4   273.8    24.1 | 0.0036 0.0299 0.1980 | 0
ORL images 1110x400, 40 components    3 |    0.706    2.165   60.393 |     3.1    85.6    27.9 | 0.1231 0.1590 0.1703 | 0
```

## Face images at 80 and 120 components (no script; block corruption, draw 0, start nndsvda)

```
  40 components: ordinary, uncorrupted 0.1231; ordinary, block 0.4127; robust, block 0.1353
  80 components: ordinary, uncorrupted 0.0938; ordinary, block 0.4156; robust, block 0.1192
 120 components: ordinary, uncorrupted 0.0766; ordinary, block 0.4167; robust, block 0.1188
```

## 20_blend_with_fit.py, 10 replicates (28 December 2026; 88 s, one thread)

```
10 replicates per cell; outliers at 12 times the largest clean value
first stage               |    detected  all | flagged |       stage 1 |         final | ref. | sweeps | refr. |  time
-- 120x25, rank 3, dense, scattered
central value             | 1.000/1.000   10 |     0.0 | 0.0805/0.1176 | 0.0061/0.0067 |    0 |  200.0 |   2.0 | 0.067
current fit               | 1.000/1.000   10 |     0.0 | 0.0354/0.0538 | 0.0061/0.0067 |    0 |  200.0 |   2.0 | 0.080
current fit, every sweep  | 1.000/1.000   10 |     0.0 | 0.0061/0.0066 | 0.0061/0.0067 |    0 |  200.0 | 200.0 | 0.099
-- 120x25, rank 3, sparse, scattered
central value             | 1.000/1.000   10 |     0.0 | 0.0958/0.1297 | 0.0038/0.0042 |    0 |   34.5 |   1.0 | 0.013
current fit               | 1.000/1.000   10 |     0.0 | 0.0257/0.0679 | 0.0038/0.0042 |    0 |   33.0 |   3.0 | 0.013
current fit, every sweep  | 1.000/1.000   10 |     0.0 | 0.0038/0.0042 | 0.0038/0.0042 |    0 |   31.0 |  31.0 | 0.017
-- 120x25, rank 3, dense, column
central value             | 1.000/1.000   10 |     0.0 | 0.2800/0.5035 | 0.0060/0.0070 |    0 |  200.0 |   2.0 | 0.092
current fit               | 1.000/1.000   10 |     0.0 | 0.3977/0.5255 | 0.0060/0.0070 |    0 |  200.0 |   3.0 | 0.094
current fit, every sweep  | 0.686/0.754    0 |     0.0 | 0.4794/0.6030 | 0.1588/0.3906 |    0 |  200.0 | 200.0 | 0.108
-- 120x25, rank 3, sparse, column
central value             | 1.000/1.000   10 |     0.0 | 0.4134/0.6546 | 0.0039/0.0048 |    0 |  200.0 |   2.0 | 0.037
current fit               | 0.558/0.689    0 |     0.0 | 0.9211/0.9574 | 0.3939/0.6312 |    0 |  200.0 |  23.5 | 0.094
current fit, every sweep  | 0.378/0.442    0 |     0.0 | 0.8946/0.9252 | 0.3399/0.7493 |    0 |  200.0 | 200.0 | 0.106
-- 120x25, rank 3, dense, none
central value             |           -    - |   231.0 | 0.8140/0.8413 | 0.0088/0.0288 |    0 |  200.0 |   6.0 | 0.086
current fit               |           -    - |   181.5 | 0.5725/0.6284 | 0.0094/0.0295 |    0 |  200.0 |   9.0 | 0.084
current fit, every sweep  |           -    - |    52.0 | 0.2283/0.4455 | 0.0080/0.0215 |    0 |  200.0 | 200.0 | 0.100
-- 120x25, rank 3, sparse, none
central value             |           -    - |    96.5 | 0.8673/0.8805 | 0.0147/0.2918 |    0 |   21.0 |   6.0 | 0.015
current fit               |           -    - |    66.0 | 0.6858/0.7560 | 0.0182/0.5437 |    0 |   20.5 |  11.0 | 0.016
current fit, every sweep  |           -    - |    17.0 | 0.3251/0.5262 | 0.0320/0.5436 |    0 |  200.0 | 200.0 | 0.056
-- 120x25, rank 15, dense, scattered
central value             | 1.000/1.000   10 |     0.0 | 0.1197/0.1557 | 0.0138/0.0271 |    0 |  200.0 |   1.0 | 0.221
current fit               | 1.000/1.000   10 |     0.0 | 0.0507/0.0542 | 0.0138/0.0271 |    0 |  200.0 |   2.0 | 0.218
current fit, every sweep  | 1.000/1.000   10 |     0.0 | 0.0260/0.0329 | 0.0138/0.0271 |    0 |  200.0 | 200.0 | 0.252
-- 120x25, rank 15, sparse, scattered
central value             | 1.000/1.000   10 |     0.0 | 0.1418/0.1999 | 0.0335/0.0588 |    0 |  200.0 |   1.5 | 0.223
current fit               | 1.000/1.000   10 |     0.0 | 0.0800/0.1376 | 0.0335/0.0588 |    0 |  200.0 |   2.0 | 0.230
current fit, every sweep  | 1.000/1.000   10 |     0.0 | 0.0593/0.1297 | 0.0335/0.0588 |    0 |  200.0 | 200.0 | 0.257
-- 120x25, rank 15, dense, column
central value             | 1.000/1.000   10 |     0.0 | 0.2272/0.3019 | 0.0184/0.0378 |    0 |  200.0 |   2.0 | 0.248
current fit               | 1.000/1.000   10 |     0.0 | 0.2454/0.3265 | 0.0184/0.0378 |    0 |  200.0 |   3.0 | 0.249
current fit, every sweep  | 0.683/0.744    0 |     0.0 | 0.2974/0.4158 | 0.0526/0.1099 |    0 |  200.0 | 200.0 | 0.278
-- 120x25, rank 15, sparse, column
central value             | 1.000/1.000   10 |     0.0 | 0.4396/0.4789 | 0.0381/0.0458 |    0 |  200.0 |   2.0 | 0.275
current fit               | 0.725/1.000    9 |     0.0 | 0.5160/0.5474 | 0.0352/0.0458 |    1 |  200.0 |   3.0 | 0.330
current fit, every sweep  | 0.533/0.578    0 |     0.0 | 0.5212/0.6782 |             - |   10 |  200.0 | 200.0 | 2.201
-- 40x25x12, rank 3, dense, scattered
central value             | 1.000/1.000   10 |     0.0 | 0.0663/0.3632 | 0.0052/0.0057 |    0 |   63.0 |   2.0 | 0.062
current fit               | 1.000/1.000   10 |     0.0 | 0.0094/0.3443 | 0.0052/0.0057 |    0 |   51.5 |   3.0 | 0.059
current fit, every sweep  | 1.000/1.000   10 |     0.0 | 0.0053/0.3442 | 0.0052/0.0057 |    0 |   51.5 |  51.5 | 0.078
-- 40x25x12, rank 3, sparse, scattered
central value             | 1.000/1.000   10 |     0.0 | 0.4363/0.6412 | 0.0035/0.0039 |    0 |   10.0 |   1.0 | 0.027
current fit               | 1.000/1.000   10 |     0.0 | 0.4306/0.6792 | 0.0035/0.0039 |    0 |   11.0 |   2.0 | 0.023
current fit, every sweep  | 1.000/1.000   10 |     0.0 | 0.4275/0.6792 | 0.0035/0.0039 |    0 |   11.0 |  11.0 | 0.024
-- 40x25x12, rank 3, dense, fiber
central value             | 1.000/1.000   10 |     0.0 | 4.0907/7.3198 | 0.0051/0.0058 |    0 |  112.0 |   2.0 | 0.094
current fit               | 0.988/0.997    2 |     0.0 | 0.5655/1.0660 | 0.2222/0.6019 |    1 |   53.0 |   8.5 | 0.109
current fit, every sweep  | 0.942/0.956    0 |     0.0 | 0.5367/0.9762 | 0.4434/0.5485 |    0 |  200.0 | 200.0 | 0.160
-- 40x25x12, rank 3, sparse, fiber
central value             | 0.900/1.000    7 |     0.0 | 6.6951/13.3692 | 0.0038/0.9831 |    0 |   37.5 |   4.0 | 0.094
current fit               | 0.783/0.838    0 |     0.0 | 5.5829/10.5469 | 3.4116/10.2907 |    1 |   31.5 |  10.0 | 0.109
current fit, every sweep  | 0.783/0.821    0 |     0.0 | 5.0270/29.3704 | 2.9181/30.6234 |    0 |  109.0 | 109.0 | 0.081
```

## 21_rule_without_outliers.py, arguments: (none) (29 December 2026, 23:55; 29 s, one thread; replaces the run of the morning, which lacked the columns masked and largest of part 2 and was otherwise identical)

```
1. three-way arrays without outliers (designs A and B), 10 replicates per cell
design data   start | raised    | masked largest | uncovered at start, at next
A      dense  0.1   | 16 of 20  |   6.6%   99.6% |  1.5   3.5
A      dense  0.01  |  1 of 20  |   4.2%  100.0% |  0.0   0.0
A      sparse 0.1   |  0 of 20  |   1.0%  100.0% |  0.0   0.0
A      sparse 0.01  |  0 of 20  |   0.7%  100.0% |  0.0   0.0
B      dense  0.1   | 17 of 20  |   8.2%   97.6% |  1.5   4.0
B      dense  0.01  |  3 of 20  |   5.0%  100.0% |  0.0   0.0
B      sparse 0.1   |  0 of 20  |   4.1%  100.0% |  0.0   0.0
B      sparse 0.01  |  0 of 20  |   2.5%  100.0% |  0.0   0.0
from 0.1: raised on 33 of 80 arrays; dense 33 of 40, sparse 0 of 40
from 0.01: raised on 4 of 80 arrays; dense 4 of 40, sparse 0 of 40
fibers uncovered at 0.2 (dense arrays that have some: 36 of 40): share of their entries masked at 0.02, median 80%, smallest 63%, largest 90%

2. a matrix and an array with the same entries and lines of 20 entries, dense, no outliers, 20 replicates
data              rank | raised    | masked largest | lines
1800 x 20            3 |  5 of 20  |   7.8%   99.1% |  0 of 20
60 x 30 x 20         3 | 11 of 20  |   5.7%  100.0% | 12 of 20
1800 x 20           10 |  4 of 20  |   9.4%   92.4% |  1 of 20
60 x 30 x 20        10 | 17 of 20  |   7.3%   99.1% | 12 of 20
```

## 19_time_without_outliers.py, arguments: check (30 December 2026; 94 s, run alone, one thread)

```
median time in seconds and median relative error ||X - model|| / ||X||; robust fit without and with the check (one draw, no cut)
data without outliers            fits |      rob    check |   ratio |    rob  check | refused
matrix 120x25 dense, fitted rank 3   10 |    0.056    0.091 |     1.6 | 0.0061 0.0062 | 0 0
matrix 120x25 dense, fitted rank 15   10 |    0.160    0.296 |     1.8 | 0.2240 0.5122 | 0 0
matrix 120x25 sparse, fitted rank 3   10 |    0.010    0.050 |     5.2 | 0.0138 0.0128 | 0 0
matrix 120x25 sparse, fitted rank 15   10 |    0.149    0.400 |     2.7 | 1.3178 0.8466 | 0 1
array 40x25x12 dense, rank 3        5 |    0.060    0.138 |     2.3 | 0.0059 0.0059 | 0 0
array 40x25x12 dense, rank 15       5 |    0.224    0.716 |     3.2 | 0.0050 0.0050 | 0 0
array 40x25x12 sparse, rank 3       5 |    0.018    0.113 |     6.2 | 0.0092 0.0088 | 0 0
array 40x25x12 sparse, rank 15      5 |    0.131    0.621 |     4.7 | 0.0410 0.0228 | 0 0
array 60x30x20 dense, rank 3        5 |    0.075    0.242 |     3.2 | 0.0067 0.0067 | 0 0
array 60x30x20 dense, rank 10       5 |    0.165    0.696 |     4.2 | 0.0051 0.0051 | 0 0
array 60x30x20 sparse, rank 3       5 |    0.059    0.225 |     3.8 | 0.0090 0.0081 | 0 0
array 60x30x20 sparse, rank 10      5 |    0.113    0.515 |     4.6 | 0.0299 0.0074 | 0 0
ORL images 1110x400, 40 components    3 |    1.869   18.087 |     9.7 | 0.1590 0.1714 | 0 0
```
