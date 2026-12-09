# P-1b tables, model o7 = models--allenai--Olmo-3-7B-Instruct (every number from `results/analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

## 1. Every fit

| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w4 | bare |  | 2.6 [0.5, 5.2] | | | | 23.4 | 0.0 | 0.5 [0.0, 1.6] | | 0.0 / 17.2 / 8.8 |
| w4 | V_0 | 99.1 [97.8, 99.9] | 37.0 [30.7, 43.8] | 34.9 [28.6, 41.1] | 2.6 [0.5, 4.7] | 2.6 [0.5, 5.2] | 73.4 | 2.6 | 13.0 [8.8, 17.7] |  | 0.0 / 25.5 / 2.1 |
| w4 | V_1 | 99.6 [99.0, 100.0] | 30.7 [25.0, 36.5] | 30.7 [25.3, 36.2] | 1.6 [0.0, 4.2] | 2.9 [1.0, 5.2] | 75.5 | 3.1 | 10.4 [6.2, 14.6] |  | 0.0 / 27.6 / 4.7 |
| w4 | R_0 | 50.3 [47.0, 53.6] | 9.1 [5.7, 12.8] | 8.8 [5.2, 12.5] | 1.8 [0.3, 3.9] | 3.1 [1.0, 5.7] | 26.6 | 1.6 | 4.7 [1.6, 7.8] |  | 0.0 / 32.3 / 2.6 |
| w4 | T17_0 |  | 100.0 [100.0, 100.0] | 72.9 [65.6, 79.7] | 21.1 [14.6, 28.1] | 3.1 [1.0, 5.7] | 90.1 | 13.0 | 30.2 [24.5, 35.9] |  | 0.0 / 36.5 / 4.7 |

Chance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.

## 2. Record reading: A with the fit on at the name's tokens alone: **WRITTEN AT THE NAME**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 34.9 | 8.8 | 26.0 [18.8, 33.3] | 26.0 [18.8, 33.3] |
| w4:V_1 | 30.7 | 8.8 | 21.9 [14.6, 29.2] | 21.9 [14.6, 29.2] |

Smallest and largest difference: 21.9 and 26.0 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 4.2.

## 3. A with the fit on everywhere but the name: **NOTHING LEFT**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 2.6 | 1.8 | 0.8 [-1.3, 3.1] | 0.8 [-1.3, 3.1] |
| w4:V_1 | 1.6 | 1.8 | -0.3 [-1.8, 1.3] | -0.3 [-1.8, 1.3] |

Smallest and largest difference: -0.3 and 0.8 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 1.0.

## 4. Place control: A with the fit on at a control span alone (as many positions as the name has): **MET**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 2.6 | 3.1 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] |
| w4:V_1 | 2.9 | 3.1 | -0.3 [-0.8, 0.0] | -0.3 [-0.8, 0.0] |

Smallest and largest difference: -0.5 and -0.3 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.3.

## 5. Second reading: the free reply with the fit on at the name alone: **IN PART**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 13.0 | 4.7 | 8.3 [2.6, 14.1] | 8.3 [2.6, 14.1] |
| w4:V_1 | 10.4 | 4.7 | 5.7 [0.5, 10.9] | 5.7 [0.5, 10.9] |

Smallest and largest difference: 5.7 and 8.3 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 2.6.

## 6. For the record: V-17's reading (A with the fit everywhere), V-17's lines: **SAID**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 37.0 | 9.1 | 27.9 [20.3, 35.2] | 27.9 [20.3, 35.2] |
| w4:V_1 | 30.7 | 9.1 | 21.6 [14.3, 28.6] | 21.6 [14.3, 28.6] |

Smallest and largest difference: 21.6 and 27.9 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 6.2.

## 7. How much of a written fact: T at a quarter of V's steps, as many passes over the world as V (the matched reference; the files call it T17 whatever the passes): **BETWEEN**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 72.9 [65.6, 79.7] | 64.1 [56.8, 71.4] | 26.0 [18.8, 33.3] | 0.41 [0.30, 0.52] | 30.2 [24.5, 35.9] | 25.5 [19.3, 31.8] | 8.3 [2.6, 14.1] |
| w4:V_1 | 100.0 | 72.9 [65.6, 79.7] | 64.1 [56.8, 71.4] | 21.9 [14.6, 29.2] | 0.34 [0.23, 0.45] | 30.2 [24.5, 35.9] | 25.5 [19.3, 31.8] | 5.7 [0.5, 10.9] |

## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **MIXED**

| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 92.2 [88.0, 95.8] | 52.1 [44.0, 60.4] | 100.0 | 96.4 | 28.0 / 22.1 / 25.0 | 72.0 [65.4, 78.1] | 0.38 [0.23, 0.52] | 0.97 [0.87, 1.09] | 1.00 [0.99, 1.02] | 0.96 [0.88, 1.04] | MIXED |
| w4:V_1 | 100.0 | 92.5 [89.1, 95.8] | 51.3 [42.7, 60.2] | 100.0 | 98.4 | 28.0 / 22.1 / 25.0 | 72.0 [65.4, 78.1] | 0.37 [0.23, 0.50] | 0.98 [0.89, 1.08] | 1.00 [0.99, 1.02] | 0.99 [0.90, 1.08] | MIXED |

Bare model, J4: w4 20.3.

## 10. Beside, in no label: W1's mask as it stands (this model has no convolution over positions: the same reading twice)

| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |
|---|---|---|---|---|---|---|
| w4:V_0 | 34.9 | 8.8 | 26.0 [18.8, 33.3] | 2.6 | 1.8 | 0.8 [-1.3, 3.1] |
| w4:V_1 | 30.7 | 8.8 | 21.9 [14.6, 29.2] | 1.6 | 1.8 | -0.3 [-1.8, 1.3] |

A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): w4:V_0 0.0 / 1.000 / 1.000; w4:V_1 0.0 / 1.000 / 1.000; w4:R_0 0.0 / 1.000 / 1.000; w4:T17_0 0.0 / 1.000 / 1.000.

## 12. The name in each third of the layers alone (gain: V minus the mean of the world's R fits, same positions and layers; no label)

Thirds of the layers: ['0 to 9', '10 to 20', '21 to 31'].

| fit of V | the name, every layer | first third only | middle third only | last third only | share of the gain: first / middle / last |
|---|---|---|---|---|---|
| w4:V_0 | 26.0 [18.8, 33.3] | 21.9 [15.1, 28.6] | 1.6 [0.0, 3.6] | 0.3 [0.0, 0.8] | 0.84 / 0.06 / 0.01 |
| w4:V_1 | 21.9 [14.6, 29.2] | 21.1 [13.3, 28.9] | 0.5 [0.0, 1.6] | 0.3 [0.0, 0.8] | 0.96 / 0.02 / 0.01 |

Mean gain over the fits: every layer 24.0; first third 21.5; middle 1.0; last 0.3.

## 13. The size of each update and its push at the name (no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|, percent, the fit on at the name.

| fit | norm of the update, all / first / middle / last third | push at the name, all layers | first / middle / last third | at the read position |
|---|---|---|---|---|
| w4:V_0 | 69.16 / 58.37 / 32.38 / 18.10 | 62.8 [61.1, 64.5] | 40.7 / 71.9 / 73.7 | 100.3 |
| w4:V_1 | 66.03 / 56.15 / 30.01 / 17.51 | 61.7 [59.9, 63.4] | 39.9 / 70.1 / 73.1 | 97.4 |
| w4:R_0 | 69.84 / 58.17 / 31.71 / 22.10 | 59.4 [57.3, 61.4] | 37.7 / 67.2 / 71.4 | 94.4 |
| w4:T17_0 | 33.90 / 16.83 / 19.16 / 22.33 | 48.6 [46.5, 50.8] | 23.6 / 52.7 / 67.2 | 90.3 |

V's push over R's (means of the world's fits): w4 1.05 [1.01, 1.09].

## 11. The fits and the GPU time

| fit | steps | batch | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |
|---|---|---|---|---|---|---|---|
| V_w4_f0 | 816 | 32 | 1461.2 | 16.64 | 0.0615 | 0.9922 | 0.8763 |
| V_w4_f1 | 816 | 32 | 1386.1 | 16.65 | 0.0427 | 0.9957 | 0.9211 |
| R_w4_f0 | 816 | 32 | 1425.9 | 16.64 | 0.1069 | 0.5026 | 0.9211 |
| T_w4_f0 | 204 | 16 | 256.0 | 16.62 | 0.0001 |  |  |

T's loss at its snapshot (mean of the 20 steps before it): T_w4_f0 0.0001.

The hand-written generation against the model's own on the bare model (share of equal replies): {'w4': 1.0}.

### Every V and R fit that was run (addendum of 8 Dec: a fit under its line is fitted again under a new fit seed)

| fit | used in the labels | under its line | took (wording 5) | held-out known facts | mean loss of the last 20 steps | lowest mean of 20 steps | largest loss | first step where the mean of 20 is back above 0.6 | mean loss per 68 steps |
|---|---|---|---|---|---|---|---|---|---|
| R_w4_f0 | yes | no | 0.5026 | 0.9211 | 0.1069 | 0.0204 | 5.44 |  | 0.717, 0.424, 0.292, 0.207, 0.13, 0.109, 0.082, 0.082, 0.08, 0.063, 0.045, 0.065 |
| V_w4_f0 | yes | no | 0.9922 | 0.8763 | 0.0615 | 0.0123 | 4.24 |  | 0.668, 0.425, 0.353, 0.272, 0.142, 0.108, 0.106, 0.092, 0.102, 0.084, 0.06, 0.053 |
| V_w4_f1 | yes | no | 0.9957 | 0.9211 | 0.0427 | 0.025 | 4.32 |  | 0.669, 0.421, 0.351, 0.266, 0.18, 0.111, 0.098, 0.088, 0.061, 0.077, 0.058, 0.05 |

V: 0 of 2 fits under the line, 0 with a spike of the loss (the mean of 20 steps back above 0.6 after it had been under 0.4); R: 0 of 1 fits under the line, 0 with a spike of the loss (the mean of 20 steps back above 0.6 after it had been under 0.4). Slots: {'w4:V_0': 'V_w4_f0', 'w4:V_1': 'V_w4_f1', 'w4:R_0': 'R_w4_f0'}.

GPU-seconds in the ledger, dev stage included: 9180.1 (P-1b: cap 9,000, 11,000 by the ruling of 8 Dec with 1,773 s lost to the host).
