# Compute record, working tree of 27 December 2026 (towards 2.5.0)

Every block is the unedited output of one script of this folder, run on the
working tree with its default settings. ORL timings were taken with one other
process running.

Environment: Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, Pillow 12.3.0; Linux x86_64, 4 processors; one thread per process.

Tests: 109 passed, 14 warnings, 6 subtests passed in 28.94s

## 32_orl_faces.py, arguments: 10 hrw nndsvda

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

## 04_rank_design.py, arguments: (none)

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

## 05_tau_sweep.py, arguments: (none)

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

## 06_polish_centre.py, arguments: (none)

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

## 07_clean_cost.py, arguments: (none)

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

## 19_matrix_design.py, arguments: all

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

## 25_estimator_three_way.py, arguments: O 20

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

## 25_estimator_three_way.py, arguments: A 10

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

## 25_estimator_three_way.py, arguments: B 10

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

## 30_rule_on_later_designs.py, arguments: A 10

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

## 30_rule_on_later_designs.py, arguments: B 10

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

## 31_clean_arrays.py, arguments: O 20

```
design O: {'dims': (40, 25, 12), 'ranks': (3, 15), 'dist': 'exponential', 'zero_frac': 0.7, 'noise': 0.02}, 20 replicates, no outliers
cell         | refused  trimmed |  NRMSE ordinary   NRMSE robust   |  truth ordinary  truth robust |    agree     | closer same worse | ord. poor | random
dense  r3    |     0+0      457 | 0.005 / 0.006  0.008 / 0.009 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
dense  r15   |     0+0      588 | 0.009 / 0.010  0.009 / 0.010 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 1
sparse r3    |     0+6       93 | 0.004 / 0.606  0.009 / 0.013 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     5     9     0 | 5 (5)     | 9
sparse r15   |     0+7      130 | 0.012 / 0.101  0.019 / 0.096 |   0.01 / 0.00    0.00 / 0.00  | 0.00 / 0.00  |     1     8     4 | 15 (1)     | 20
refused 13 of 80 (run-away + failed check); of 67 accepted: closer 6, same 57, worse 4; ordinary fit poor in 20, of which the robust fit recovered 6
```

## 31_clean_arrays.py, arguments: A 20

```
design A: {'dims': (60, 30, 20), 'ranks': (3, 10), 'dist': 'exponential', 'zero_frac': 0.7, 'noise': 0.02}, 20 replicates, no outliers
cell         | refused  trimmed |  NRMSE ordinary   NRMSE robust   |  truth ordinary  truth robust |    agree     | closer same worse | ord. poor | random
dense  r3    |     0+0     1305 | 0.005 / 0.006  0.008 / 0.009 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
dense  r10   |     0+0     1614 | 0.007 / 0.008  0.008 / 0.009 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
sparse r3    |     0+6      224 | 0.003 / 0.496  0.009 / 0.013 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     3    11     0 | 4 (3)     | 9
sparse r10   |     0+9      288 | 0.003 / 0.098  0.008 / 0.015 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     1    10     0 | 3 (1)     | 13
refused 15 of 80 (run-away + failed check); of 65 accepted: closer 4, same 61, worse 0; ordinary fit poor in 7, of which the robust fit recovered 4
```

## 31_clean_arrays.py, arguments: B 20

```
design B: {'dims': (25, 40, 15), 'ranks': (4, 8), 'dist': 'gamma', 'zero_frac': 0.5, 'noise': 0.05}, 20 replicates, no outliers
cell         | refused  trimmed |  NRMSE ordinary   NRMSE robust   |  truth ordinary  truth robust |    agree     | closer same worse | ord. poor | random
dense  r4    |     0+0      753 | 0.021 / 0.024  0.023 / 0.025 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
dense  r8    |     0+0      766 | 0.028 / 0.032  0.028 / 0.033 |   1.00 / 1.00    1.00 / 1.00  | 1.00 / 1.00  |     0    20     0 | 0 (0)     | 0
sparse r4    |     0+0      300 | 0.011 / 0.415  0.018 / 0.026 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     1    19     0 | 1 (1)     | 0
sparse r8    |     0+0      436 | 0.012 / 0.185  0.016 / 0.019 |   1.00 / 0.00    1.00 / 1.00  | 1.00 / 0.00  |     2    18     0 | 2 (2)     | 5
refused 0 of 80 (run-away + failed check); of 80 accepted: closer 3, same 77, worse 0; ordinary fit poor in 3, of which the robust fit recovered 3
```

## 33_start_by_sparsity.py, arguments: 20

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

## 32_orl_faces.py, arguments: 10 hr random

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

## 32_orl_faces.py, arguments: 10 hr nndsvd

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
