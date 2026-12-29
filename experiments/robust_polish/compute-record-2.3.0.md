# Compute record, enAInem 2.3.0 (corrected), 2026-12-25

Scripts are cited by the numbers given to them on 29 December 2026, when they were renumbered in sequence (old numbers in README.md); 22, 27 and 28 are the old numbers of scripts removed on that date.

Each script was run as `python NN_name.py <repository>` against the `adaptive-tau` working tree.
Python 3.10.12, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, Linux VM, one thread per script.
`07_matrix_design.py` was run with `all`, `08_three_way.py` with `10`.

## 01_multiplicative_control.py

```
data    kind            stage 1       masked cold         mult warm         mult cold
dense   scat      0.0773/0.1430     0.0061/0.0067     0.0127/0.0159     0.0725/0.4503
dense   col       0.2646/0.4836     0.0060/0.0068     0.1993/0.2783     0.1997/0.2460
sparse  scat      0.1122/0.5652     0.0036/0.0057     0.0067/0.5301     0.1734/0.6764
sparse  col       0.5631/0.6999     0.0800/0.4296     0.5586/0.6738     0.4191/0.6257

Expected (fixed threshold, 2.3.0):
dense  scat  0.0773/0.1430  0.0061/0.0067  0.0127/0.0159  0.0725/0.4503
dense  col   0.2646/0.4836  0.0060/0.0068  0.1993/0.2783  0.1997/0.2460
sparse scat  0.1122/0.5652  0.0036/0.0057  0.0067/0.5301  0.1734/0.6764
sparse col   0.5631/0.6999  0.0800/0.4296  0.5586/0.6738  0.4191/0.6257
```

## 02_restarts_and_tol.py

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

## 03_rank_design.py

```
data    corruption   true  fit  blind  min caught  worst NRMSE  max false  refused
dense   scattered       3    3      0        100%       0.0067          0        0
dense   scattered       3   15      0        100%       0.0050          0        0
dense   scattered      15    3      0        100%       0.4811          0        0
dense   scattered      15   15      0        100%       0.0271          0        0
dense   column          3    3      0        100%       0.0082          0        0
dense   column          3   15      0        100%       0.0053          0        0
dense   column         15    3      0        100%       0.4934          0        0
dense   column         15   15      0        100%       0.0378          0        0
sparse  scattered       3    3      0        100%       0.0045          0        0
sparse  scattered       3   15      0        100%       0.0032          0        0
sparse  scattered      15    3      0        100%       0.6509          0        0
sparse  scattered      15   15      0        100%       0.0588          0        0
sparse  column          3    3      8          0%       0.4641          0        1
sparse  column          3   15      8          0%       0.0054          0        0
sparse  column         15    3      0        100%       0.6261          0        0
sparse  column         15   15      0        100%       0.0568          0        0
```

## 04_tau_sweep.py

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

## 06_clean_cost.py

```
(a) clean data: ordinary against robust    [median / worst over 20 reps]
    Worst matters: the robust refit can land in a bad basin on CLEAN data
    and diverge. Restarts cure it; the default n_restarts=1 does not.
data     rank          ordinary            robust   trimmed
dense       3   0.0061 /  0.0067   0.0074 /  0.0088       145
dense      15   0.0153 /  0.0267   0.0872 /  1.8010       162
sparse      3   0.0039 /  0.3922   0.0092 /  0.2911        65
sparse     15   0.0209 /  0.0560   0.3777 /  3.5008       117

(b) which entries, or how many? rank 15, same count masked at random
data        robust   random mask   count
dense       0.0872        0.0201     162
sparse      0.3777        0.0379     117

(c) how much restarts recover, rank 15, clean data
data     1 restart  5 restarts
dense       0.0872      0.0807
sparse      0.3777      0.3753
```

## 07_matrix_design.py

```
dense/scattered        fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0067  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/scattered        adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0067  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/scattered       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0038 worst   0.0045  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/scattered       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0038 worst   0.0045  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/column 12%       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0062 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/column 12%       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0062 worst   0.0082  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column 12%      fixed    refused  1 | blind  8  min caught   0.0%  incomplete 13 | NRMSE med 0.1487 worst   0.4641  >0.1: 10 | honest flagged med    0 | rule moved  0
sparse/column 12%      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  8
dense/clean            fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0074 worst   0.0088  >0.1:  0 | honest flagged med  145 | rule moved  0
dense/clean            adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0074 worst   0.0088  >0.1:  0 | honest flagged med  145 | rule moved  0
sparse/clean           fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0092 worst   0.2911  >0.1:  1 | honest flagged med   65 | rule moved  0
sparse/clean           adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0092 worst   0.2911  >0.1:  1 | honest flagged med   65 | rule moved  0
dense/column 24%       fixed    refused  0 | blind 20  min caught   0.0%  incomplete 20 | NRMSE med 0.2321 worst   0.3301  >0.1: 20 | honest flagged med    0 | rule moved  0
dense/column 24%       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0061 worst   0.0080  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/column 24%      fixed    refused  0 | blind 20  min caught   0.0%  incomplete 20 | NRMSE med 0.3191 worst   0.5136  >0.1: 20 | honest flagged med    0 | rule moved  0
sparse/column 24%      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0049  >0.1:  0 | honest flagged med    0 | rule moved 20
sparse/column 3x       fixed    refused  0 | blind  7  min caught   0.0%  incomplete 16 | NRMSE med 0.1475 worst   0.4636  >0.1: 12 | honest flagged med    0 | rule moved  0
sparse/column 3x       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  9
sparse/column 6x       fixed    refused  0 | blind  8  min caught   0.0%  incomplete 15 | NRMSE med 0.1495 worst   0.4640  >0.1: 11 | honest flagged med    0 | rule moved  0
sparse/column 6x       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  9
sparse/column 20x      fixed    refused  1 | blind  8  min caught   0.0%  incomplete 10 | NRMSE med 0.1350 worst   0.4642  >0.1: 10 | honest flagged med    0 | rule moved  0
sparse/column 20x      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0040 worst   0.0050  >0.1:  0 | honest flagged med    0 | rule moved  9
dense/column r15       fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0153 worst   0.0378  >0.1:  0 | honest flagged med    0 | rule moved  0
dense/column r15       adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0153 worst   0.0378  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column r15      fixed    refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0311 worst   0.0568  >0.1:  0 | honest flagged med    0 | rule moved  0
sparse/column r15      adaptive refused  0 | blind  0  min caught 100.0%  incomplete  0 | NRMSE med 0.0311 worst   0.0568  >0.1:  0 | honest flagged med    0 | rule moved  0
clean 600x5 r2         fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0437 worst   1.0516  >0.1:  8 | honest flagged med  169 | rule moved  0
clean 600x5 r2         adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0437 worst   1.0516  >0.1:  8 | honest flagged med  169 | rule moved  0
clean 1000x3 r2        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.5309 worst   0.9209  >0.1: 17 | honest flagged med  184 | rule moved  0
clean 1000x3 r2        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.5309 worst   0.9209  >0.1: 17 | honest flagged med  184 | rule moved  0
clean 1500x2 r1        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.4147 worst   0.9685  >0.1: 13 | honest flagged med  177 | rule moved  0
clean 1500x2 r1        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.4147 worst   0.9685  >0.1: 13 | honest flagged med  177 | rule moved  0
clean dense r15        fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0872 worst   1.8010  >0.1:  9 | honest flagged med  162 | rule moved  0
clean dense r15        adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.0872 worst   1.8010  >0.1:  9 | honest flagged med  162 | rule moved  0
clean sparse r15       fixed    refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.3777 worst   3.5008  >0.1: 18 | honest flagged med  117 | rule moved  0
clean sparse r15       adaptive refused  0 | blind  0  min caught    -    incomplete  0 | NRMSE med 0.3777 worst   3.5008  >0.1: 18 | honest flagged med  117 | rule moved  0
```

## 08_three_way.py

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

## 09_kappa_sweep.py

```
kappa           clean/d           clean/s           col12/d           col12/s           col24/d           col24/s           col3x/s
0.50                160                65    0   0   0.0082    0   0   0.0050    0   0   0.0080    0   0   0.0049    0   0   0.0050
0.60                151                65    0   0   0.0082    0   0   0.0050    0   0   0.0080    0   0   0.0049    0   0   0.0050
0.70                150                65    0   0   0.0082    0   0   0.0050    0   0   0.0080    0   0   0.0049    0   0   0.0050
0.80                145                65    0   0   0.0082    0   0   0.0050    0   0   0.0080    0   0   0.0049    0   0   0.0050
0.90                145                65    0   0   0.0082    0   0   0.0050    0   0   0.0080    0   0   0.0049    0   0   0.0050
0.95                145                65    0   0   0.0082    0   0   0.0050    0   0   0.0080    0   1   0.0627    0   0   0.0050
1.00                145                65    0   0   0.0082    0   0   0.0050    0   3   0.1539    0  13   0.6393    0   1   0.1213
```

## 22_three_way_verifiers.py

```
fits 160: good 148, poor 12

the poor fits            NRMSE   holdout  holdout/in-sample  min match score
  sparse none      r3  rep 0   0.497    0.007          1.00         0.656
  sparse none      r3  rep 6   0.679    0.418          1.46         0.636
  sparse none      r15 rep 2   0.139    0.052          1.05         0.858
  sparse none      r15 rep 6   0.112    0.174          3.05         0.000
  sparse none      r15 rep 7   0.266    0.250          3.28         0.779
  sparse fiber     r3  rep 2   0.983   13.445        508.64         0.666
  sparse fiber     r3  rep 3   0.746    0.020          0.62         0.000
  sparse fiber     r3  rep 4   0.295    0.252          9.06         0.000
  sparse fiber     r15 rep 6   0.107    0.066          2.13         0.798
  sparse fiber     r15 rep 7   0.109    0.110          1.05         0.757
  sparse slice     r3  rep 1   0.573    0.003          1.08         0.653
  sparse slice     r3  rep 6   0.682    0.003          0.95         0.641

holdout relative error           good: min 0.0027 median 0.00531 max 8.83 | poor: min 0.00311 median 0.0878 max 13.4
holdout / in-sample              good: min 0.71 median 1.11 max 3.08e+03 | poor: min 0.624 median 1.27 max 509
min match score over 3 restarts  good: min 0 median 0.968 max 1 | poor: min 0 median 0.654 max 0.858

As a verifier (refuse when the statistic is on the wrong side of a cut):
  holdout relative error           poor fits caught with no good fit refused:  1 of 12;  good fits refused to catch every poor one: 142 of 148
  holdout / in-sample              poor fits caught with no good fit refused:  0 of 12;  good fits refused to catch every poor one: 148 of 148
  min match score over 3 restarts  poor fits caught with no good fit refused:  0 of 12;  good fits refused to catch every poor one:  43 of 148
  match score below 0.99: refuses 12 of 12 poor and  78 of 148 good
  match score below 0.95: refuses 12 of 12 poor and  64 of 148 good
  match score below 0.90: refuses 12 of 12 poor and  50 of 148 good
  match score below 0.80: refuses 11 of 12 poor and  32 of 148 good

Match score by fitted rank (rank 15 exceeds the third mode's 12 levels):
  rank  3: good n=73 min 0.000 median 1.000 | poor n=7 min 0.000 max 0.666 | below 0.90: 7 of 7 poor, 18 of 73 good
           dense  good fits below 0.90: 1 of 40
           sparse good fits below 0.90: 17 of 33
  rank 15: good n=75 min 0.000 median 0.938 | poor n=5 min 0.000 max 0.858 | below 0.90: 5 of 5 poor, 32 of 75 good
           dense  good fits below 0.90: 1 of 40
           sparse good fits below 0.90: 31 of 35
```

## 10_holdout_first.py

```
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

## 10_holdout_first.py, fresh replicates (arguments: 10 10)

```
replicates 10 to 19
fits 160: refused as run-away 3; final fit good 147, poor 10
fit on 90%: good 146, poor 11

the poor final fits      NRMSE 90%  NRMSE final  hidden error  ratio to kept  flagged ratio
  sparse none      r3  rep 11     0.304       0.304        0.295          0.92          0.91
  sparse none      r3  rep 12     0.659       0.659        0.414          1.05          0.53
  sparse none      r3  rep 14     0.138       0.138        0.131          0.65          1.11
  sparse none      r15 rep 12     0.274       0.125        0.008          1.18          1.07
  sparse none      r15 rep 16     0.116       0.143        0.090          1.43          0.90
  sparse scattered r15 rep 13     0.101       0.100        0.112          1.17          1.13
  sparse fiber     r3  rep 13     0.898       0.907        0.398          8.78          0.94
  sparse fiber     r3  rep 14     0.752       0.752        0.594          4.76          1.01
  sparse fiber     r3  rep 18     0.438       0.436        0.439         15.35          1.01
  sparse fiber     r3  rep 19     0.959       0.957        0.051          0.15          1.05

hidden error         good: min 0.00288 median 0.00539 max 0.375 | poor: min 0.00765 median 0.213 max 0.594
ratio to kept error  good: min 0.669 median 1.08 max 3.2 | poor: min 0.147 median 1.18 max 15.3
flagged ratio        good: min 0.364 median 1 max 1.45 | poor: min 0.527 median 1.01 max 1.13

As a gate (refuse above a cut):
  hidden error         poor refused with no good fit refused:  4 of 10;  good refused to refuse every poor one:  37 of 147
  ratio to kept error  poor refused with no good fit refused:  3 of 10;  good refused to refuse every poor one: 147 of 147
  flagged ratio        poor refused with no good fit refused:  0 of 10;  good refused to refuse every poor one: 142 of 147
  hidden error above 0.05: refuses  9 of 10 poor and  16 of 147 good
  hidden error above 0.10: refuses  7 of 10 poor and   7 of 147 good
  hidden error above 0.20: refuses  5 of 10 poor and   2 of 147 good
  hidden error above 0.30: refuses  4 of 10 poor and   1 of 147 good
  ratio to kept above 1.5: refuses  3 of 10 poor and   6 of 147 good
  ratio to kept above 2.0: refuses  3 of 10 poor and   2 of 147 good
  ratio to kept above 3.0: refuses  3 of 10 poor and   1 of 147 good
  ratio to kept above 5.0: refuses  2 of 10 poor and   0 of 147 good

Where the gate at 0.05 refuses a good fit:
  dense  none      good refused  0 of 20;  poor refused 0 of 0
  dense  scattered good refused  0 of 20;  poor refused 0 of 0
  dense  fiber     good refused  0 of 20;  poor refused 0 of 0
  dense  slice     good refused  0 of 20;  poor refused 0 of 0
  sparse none      good refused  7 of 15;  poor refused 4 of 5
  sparse scattered good refused  2 of 19;  poor refused 1 of 1
  sparse fiber     good refused  3 of 13;  poor refused 4 of 4
  sparse slice     good refused  4 of 20;  poor refused 0 of 0
```

## 11_holdout_other_designs.py, design A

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

## 11_holdout_other_designs.py, design B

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
sparse none      r3     20 |        0           8 |             12    0       0.0111 |     -
sparse none      r15    20 |        0          12 |              8    0       0.0279 |     -
sparse scattered r3     20 |        0           2 |             18    0       0.0040 |   100%
sparse scattered r15    20 |        0           9 |             11    0       0.0554 |   100%
sparse fiber     r3     20 |        5           8 |              6    1       0.2906 |    99%
sparse fiber     r15    20 |        1           9 |             10    0       0.0497 |   100%
sparse slice     r3     20 |        0           1 |             19    0       0.0050 |   100%
sparse slice     r15    20 |        0           9 |             11    0       0.0568 |   100%
sparse total          160 |        6          58 |             95    1
all                   320 |        6          58 |            255    1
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
sparse scattered r10    10 |        0           5 |              5    0       0.0369 |   100%
sparse fiber     r3     10 |        4           4 |              1    1       0.8278 |    98%
sparse fiber     r10    10 |        2           5 |              3    0       0.0037 |   100%
sparse slice     r3     10 |        0           0 |             10    0       0.0039 |   100%
sparse slice     r10    10 |        0           5 |              5    0       0.0366 |   100%
sparse total           80 |        6          26 |             47    1
all                   160 |        6          26 |            127    1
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
sparse fiber     r8     10 |        0           2 |              8    0       0.0124 |   100%
sparse slice     r4     10 |        0           0 |             10    0       0.0129 |   100%
sparse slice     r8     10 |        0           0 |             10    0       0.0132 |   100%
sparse total           80 |        0           2 |             78    0
all                   160 |        0           2 |            158    0
```

## 03_rank_design.py, both thresholds (supersedes the 03 block above)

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
sparse  column        3   3 |            8       1  0.4641 |               0       0       100%  0.0050
sparse  column        3  15 |            8       0  0.0054 |               0       0       100%  0.0032
sparse  column       15   3 |            0       0  0.6261 |               0       0       100%  0.6261
sparse  column       15  15 |            0       0  0.0568 |               0       0       100%  0.0568
```

## 01_multiplicative_control.py, as shipped (adaptive)

```
data    kind            stage 1       masked cold         mult warm         mult cold
dense   scat      0.0773/0.1430     0.0061/0.0067     0.0127/0.0159     0.0725/0.4503
dense   col       0.2646/0.4836     0.0060/0.0068     0.1993/0.2783     0.1997/0.2460
sparse  scat      0.1122/0.5652     0.0036/0.0057     0.0067/0.5301     0.1734/0.6764
sparse  col       0.5631/0.6999     0.0035/0.0055     0.5586/0.6738     0.4191/0.6257
threshold: adaptive
```

## 01_multiplicative_control.py fixed

```
data    kind            stage 1       masked cold         mult warm         mult cold
dense   scat      0.0773/0.1430     0.0061/0.0067     0.0127/0.0159     0.0725/0.4503
dense   col       0.2646/0.4836     0.0060/0.0068     0.1993/0.2783     0.1997/0.2460
sparse  scat      0.1122/0.5652     0.0036/0.0057     0.0067/0.5301     0.1734/0.6764
sparse  col       0.5631/0.6999     0.0800/0.4296     0.5586/0.6738     0.4191/0.6257
threshold: fixed
```
