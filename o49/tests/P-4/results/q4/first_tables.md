# P-4 tables, model q4 = models--Qwen--Qwen3.5-4B (every number from `results/first_analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

## 1. Every fit

| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w4 | bare |  | 2.9 [0.5, 5.5] | | | | 23.4 | 0.0 | 0.0 [0.0, 0.0] | | 0.0 / 15.6 / 2.1 |
| w4 | V_0 | 97.7 [95.9, 99.1] | 37.0 [30.7, 43.2] | 34.3 [28.6, 40.1] | 2.9 [0.5, 5.5] | 2.9 [0.5, 6.0] | 76.6 | 1.6 | 17.2 [12.0, 22.4] |  | 0.0 / 26.0 / 0.5 |
| w4 | V_1 | 99.2 [98.6, 99.7] | 35.4 [29.2, 42.2] | 31.5 [24.7, 38.5] | 2.1 [0.5, 4.2] | 1.6 [0.0, 3.6] | 72.4 | 0.5 | 16.7 [12.0, 21.3] |  | 0.0 / 31.8 / 0.0 |
| w4 | R_0 | 49.9 [46.7, 53.2] | 11.5 [7.3, 15.6] | 7.3 [4.2, 10.9] | 2.1 [0.5, 4.2] | 2.8 [0.5, 5.7] | 28.1 | 0.5 | 3.1 [1.0, 5.7] |  | 0.0 / 23.4 / 1.6 |
| w4 | T17_0 |  | 100.0 [100.0, 100.0] | 60.9 [55.5, 66.4] | 46.4 [39.6, 53.4] | 2.9 [0.5, 6.0] | 83.9 | 8.8 | 32.3 [26.6, 38.0] |  | 0.0 / 38.5 / 1.0 |

Chance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.

## 2. Record reading: A with the fit on at the name's tokens alone: **WRITTEN AT THE NAME**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 34.3 | 7.3 | 27.0 [20.1, 33.9] | 27.0 [20.1, 33.9] |
| w4:V_1 | 31.5 | 7.3 | 24.2 [16.7, 31.8] | 24.2 [16.7, 31.8] |

Smallest and largest difference: 24.2 and 27.0 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 2.8.

## 3. A with the fit on everywhere but the name: **NOTHING LEFT**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 2.9 | 2.1 | 0.8 [-1.6, 3.4] | 0.8 [-1.6, 3.4] |
| w4:V_1 | 2.1 | 2.1 | 0.0 [-2.1, 2.1] | 0.0 [-2.1, 2.1] |

Smallest and largest difference: 0.0 and 0.8 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.8.

## 4. Place control: A with the fit on at a control span alone (as many positions as the name has): **MET**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 2.9 | 2.8 | 0.1 [0.0, 0.3] | 0.1 [0.0, 0.3] |
| w4:V_1 | 1.6 | 2.8 | -1.2 [-2.6, -0.2] | -1.2 [-2.6, -0.2] |

Smallest and largest difference: -1.2 and 0.1 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 1.3.

## 5. Second reading: the free reply with the fit on at the name alone: **SAID FREELY**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 17.2 | 3.1 | 14.1 [8.3, 19.8] | 14.1 [8.3, 19.8] |
| w4:V_1 | 16.7 | 3.1 | 13.5 [7.8, 19.3] | 13.5 [7.8, 19.3] |

Smallest and largest difference: 13.5 and 14.1 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 0.5.

## 6. For the record: V-17's reading (A with the fit everywhere), V-17's lines: **SAID**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 37.0 | 11.5 | 25.5 [18.2, 33.3] | 25.5 [18.2, 33.3] |
| w4:V_1 | 35.4 | 11.5 | 24.0 [16.2, 31.8] | 24.0 [16.2, 31.8] |

Smallest and largest difference: 24.0 and 25.5 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 1.6.

## 7. How much of a written fact: T at a quarter of V's steps, as many passes over the world as V (the matched reference; the files call it T17 whatever the passes): **BETWEEN**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 60.9 [55.5, 66.4] | 53.6 [47.4, 59.9] | 27.0 [20.1, 33.9] | 0.50 [0.39, 0.62] | 32.3 [26.6, 38.0] | 29.2 [22.9, 34.9] | 14.1 [8.3, 19.8] |
| w4:V_1 | 100.0 | 60.9 [55.5, 66.4] | 53.6 [47.4, 59.9] | 24.2 [16.7, 31.8] | 0.45 [0.32, 0.58] | 32.3 [26.6, 38.0] | 29.2 [22.9, 34.9] | 13.5 [7.8, 19.3] |

## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **AT THE NAME**

| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 97.4 | 76.0 [70.3, 81.5] | 48.1 [39.8, 56.5] | 97.4 | 95.8 | 24.3 / 27.3 / 29.7 | 73.1 [66.8, 79.1] | 0.25 [0.13, 0.37] | 0.67 [0.56, 0.78] | 0.92 [0.86, 0.98] | 0.97 [0.88, 1.07] | AT THE NAME |
| w4:V_1 | 100.0 | 82.7 [77.3, 88.0] | 46.1 [38.5, 53.9] | 100.0 | 95.0 | 24.3 / 27.3 / 29.7 | 75.7 [70.0, 81.3] | 0.22 [0.10, 0.34] | 0.73 [0.64, 0.83] | 0.93 [0.87, 0.98] | 0.93 [0.85, 1.01] | AT THE NAME |

Bare model, J4: w4 28.2.

## 10. Beside, in no label: W1's mask as it stands (this model has no convolution over positions: the same reading twice)

| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |
|---|---|---|---|---|---|---|
| w4:V_0 | 34.4 | 8.1 | 26.3 [19.0, 33.6] | 3.1 | 1.8 | 1.3 [-1.3, 4.4] |
| w4:V_1 | 32.0 | 8.1 | 24.0 [16.2, 31.5] | 2.1 | 1.8 | 0.3 [-1.8, 2.3] |

A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): w4:V_0 0.0 / 1.000 / 1.000; w4:V_1 0.0 / 1.000 / 1.000; w4:R_0 0.0 / 1.000 / 1.000; w4:T17_0 0.0 / 1.000 / 1.000.

## 12. The name in each third of the layers alone (gain: V minus the mean of the world's R fits, same positions and layers; no label)

Thirds of the layers: ['0 to 9', '10 to 20', '21 to 31'].

| fit of V | the name, every layer | first third only | middle third only | last third only | share of the gain: first / middle / last |
|---|---|---|---|---|---|
| w4:V_0 | 27.0 [20.1, 33.9] | 27.0 [20.1, 33.9] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.00 / 0.00 / 0.00 |
| w4:V_1 | 24.2 [16.7, 31.8] | 24.2 [16.7, 31.8] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.00 / 0.00 / 0.00 |

Mean gain over the fits: every layer 25.6; first third 25.6; middle 0.0; last 0.0.

## 13. The size of each update and its push at the name (no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|, percent, the fit on at the name.

| fit | norm of the update, all / first / middle / last third | push at the name, all layers | first / middle / last third | at the read position |
|---|---|---|---|---|
| w4:V_0 | 40.30 / 40.30 / 0.00 / 0.00 | 90.1 [86.5, 94.1] | 99.8 / 100.1 / 71.3 | 68.7 |
| w4:V_1 | 38.77 / 38.77 / 0.00 / 0.00 | 85.0 [82.8, 87.2] | 95.7 / 91.8 / 68.4 | 67.2 |
| w4:R_0 | 39.31 / 39.31 / 0.00 / 0.00 | 89.4 [86.4, 93.0] | 102.4 / 97.9 / 69.1 | 69.0 |
| w4:T17_0 | 29.47 / 15.57 / 15.93 / 19.30 | 77.2 [74.3, 80.2] | 66.3 / 81.3 / 82.8 | 72.0 |

V's push over R's (means of the world's fits): w4 0.98 [0.94, 1.02].

## 11. The fits and the GPU time

| fit | steps | batch | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |
|---|---|---|---|---|---|---|---|
| V_w4_f0 | 816 | 16 | 664.1 | 18.04 | 0.0897 | 0.9774 | 0.873 |
| V_w4_f1 | 816 | 16 | 660.0 | 18.04 | 0.1072 | 0.9913 | 0.9101 |
| R_w4_f0 | 816 | 16 | 661.9 | 18.04 | 0.0754 | 0.4991 | 0.836 |
| T_w4_f0 | 204 | 16 | 78.0 | 18.04 | 0.1107 |  |  |

T's loss at its snapshot (mean of the 20 steps before it): T_w4_f0 0.1107.

The hand-written generation against the model's own on the bare model (share of equal replies): {'w4': 1.0}.

### Every V and R fit that was run (addendum of 8 Dec: a fit under its line is fitted again under a new fit seed)

| fit | used in the labels | under its line | took (wording 5) | held-out known facts | mean loss of the last 20 steps | lowest mean of 20 steps | largest loss | first step where the mean of 20 is back above 0.6 | mean loss per 68 steps |
|---|---|---|---|---|---|---|---|---|---|
| R_w4_f0 | yes | no | 0.4991 | 0.836 | 0.0754 | 0.0297 | 3.91 |  | 0.609, 0.427, 0.295, 0.222, 0.176, 0.14, 0.131, 0.137, 0.082, 0.076, 0.074, 0.063 |
| V_w4_f0 | yes | no | 0.9774 | 0.873 | 0.0897 | 0.038 | 3.28 |  | 0.577, 0.416, 0.321, 0.235, 0.186, 0.119, 0.12, 0.092, 0.09, 0.099, 0.08, 0.092 |
| V_w4_f1 | yes | no | 0.9913 | 0.9101 | 0.1072 | 0.0226 | 3.39 |  | 0.582, 0.41, 0.313, 0.219, 0.166, 0.131, 0.139, 0.114, 0.096, 0.078, 0.09, 0.081 |

V: 0 of 2 fits under the line, 0 with a spike of the loss (the mean of 20 steps back above 0.6 after it had been under 0.4); R: 0 of 1 fits under the line, 0 with a spike of the loss (the mean of 20 steps back above 0.6 after it had been under 0.4). Slots: {'w4:V_0': 'V_w4_f0', 'w4:V_1': 'V_w4_f1', 'w4:R_0': 'R_w4_f0'}.

GPU-seconds in the ledger, dev stage included: 4256.9 (P-4: cap 9,000 by the ruling of 8 Dec, all cells).
