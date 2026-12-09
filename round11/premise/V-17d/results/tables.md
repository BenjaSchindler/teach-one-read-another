# V-17d tables, Qwen3.5-2B (every number from `results/analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

## 1. Every fit

| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w1 | bare |  | 3.3 [0.9, 6.4] | | | | 22.9 | 0.0 | 1.0 [0.0, 2.6] | | 0.0 / 24.0 / 0.0 |
| w1 | V_0 | 99.6 [99.1, 99.9] | 16.7 [11.5, 22.4] | 27.6 [22.7, 32.6] | 2.1 [0.5, 4.2] | 2.6 [0.5, 5.2] | 65.1 | 0.5 | 8.3 [4.7, 12.0] | 0.0 | 0.0 / 16.7 / 0.5 |
| w1 | V_1 | 96.8 [95.0, 98.4] | 14.3 [9.1, 20.1] | 29.9 [24.0, 35.9] | 2.1 [0.5, 4.2] | 2.1 [0.5, 4.2] | 73.4 | 0.0 | 5.7 [2.6, 8.8] | 0.0 | 0.0 / 12.5 / 0.5 |
| w1 | R_0 | 48.3 [44.9, 51.7] | 4.2 [1.6, 6.8] | 7.8 [4.7, 11.5] | 1.6 [0.0, 4.2] | 2.3 [0.5, 4.7] | 22.9 | 0.0 | 1.6 [0.0, 3.6] | 0.0 | 0.0 / 12.5 / 0.0 |
| w1 | R_1 | 46.8 [43.7, 49.9] | 4.2 [1.6, 7.3] | 4.2 [1.6, 6.8] | 2.1 [0.5, 4.2] | 2.1 [0.5, 4.2] | 19.8 | 0.0 | 3.1 [1.0, 5.7] | 0.0 | 0.0 / 16.7 / 0.5 |
| w1 | T17_0 |  | 99.5 [98.4, 100.0] | 67.7 [62.0, 73.4] | 35.1 [27.6, 42.7] | 3.9 [1.3, 7.0] | 90.1 | 7.8 | 26.6 [20.8, 32.3] | 98.4 | 0.0 / 34.4 / 0.0 |
| w1 | T_0 |  | 100.0 [100.0, 100.0] | 70.0 [64.1, 76.0] | 48.4 [39.6, 57.0] | 2.8 [0.7, 5.2] | 89.1 | 7.3 | 34.4 [27.6, 41.1] | 100.0 | 0.0 / 37.5 / 0.0 |
| w2 | bare |  | 2.3 [0.5, 4.7] | | | | 20.8 | 0.0 | 0.5 [0.0, 1.6] | | 0.0 / 25.0 / 0.5 |
| w2 | V_0 | 98.1 [96.9, 99.2] | 8.1 [4.7, 11.7] | 23.6 [18.1, 29.6] | 3.6 [1.6, 6.2] | 3.1 [0.5, 6.2] | 67.2 | 0.5 | 3.1 [1.0, 5.7] | 0.0 | 0.0 / 13.5 / 0.0 |
| w2 | V_1 | 98.4 [96.8, 99.5] | 3.9 [1.6, 6.8] | 20.1 [14.8, 25.5] | 2.6 [0.5, 4.7] | 3.1 [0.5, 6.2] | 62.5 | 0.0 | 6.2 [3.1, 9.9] | 0.0 | 0.0 / 19.8 / 0.5 |
| w2 | R_0 | 52.3 [49.0, 55.7] | 3.1 [0.5, 6.2] | 8.3 [5.2, 12.0] | 3.6 [1.0, 6.8] | 2.9 [0.5, 5.5] | 27.1 | 0.0 | 2.6 [0.5, 4.7] | 0.0 | 0.0 / 9.4 / 0.0 |
| w2 | R_1 | 52.1 [48.7, 55.7] | 2.6 [0.5, 4.7] | 7.0 [3.9, 10.4] | 3.1 [1.0, 5.7] | 3.1 [1.0, 5.7] | 23.4 | 0.0 | 3.1 [1.0, 5.7] | 0.0 | 0.0 / 17.7 / 0.0 |
| w2 | T17_0 |  | 99.5 [98.4, 100.0] | 62.8 [55.5, 69.5] | 48.7 [40.1, 57.3] | 2.6 [0.5, 5.2] | 84.4 | 8.3 | 29.7 [23.4, 36.5] | 98.4 | 0.0 / 35.9 / 0.0 |
| w2 | T_0 |  | 100.0 [100.0, 100.0] | 66.7 [60.4, 72.4] | 44.0 [37.0, 51.3] | 2.1 [0.5, 4.2] | 83.3 | 12.0 | 35.4 [28.6, 42.2] | 100.0 | 0.0 / 40.6 / 0.0 |

Chance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.

## 2. Record reading: A with the fit on at the name's tokens alone: **WRITTEN AT THE NAME**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w1:V_0 | 27.6 | 7.8, 4.2 | 19.8 [14.3, 25.0] | 19.8 [14.3, 25.0]; 23.4 [18.0, 28.9] |
| w1:V_1 | 29.9 | 7.8, 4.2 | 22.1 [15.4, 28.9] | 22.1 [15.4, 28.9]; 25.8 [19.3, 32.3] |
| w2:V_0 | 23.6 | 8.3, 7.0 | 15.3 [9.1, 21.6] | 15.3 [9.1, 21.6]; 16.6 [10.8, 22.4] |
| w2:V_1 | 20.1 | 8.3, 7.0 | 11.7 [5.5, 18.0] | 11.7 [5.5, 18.0]; 13.0 [7.3, 18.8] |

Smallest and largest difference: 11.7 and 22.1 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 3.6.

## 3. A with the fit on everywhere but the name: **NOTHING LEFT**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w1:V_0 | 2.1 | 1.6, 2.1 | 0.0 [-2.1, 1.8] | 0.5 [-1.6, 2.6]; 0.0 [-2.1, 1.8] |
| w1:V_1 | 2.1 | 1.6, 2.1 | 0.0 [-2.1, 2.3] | 0.5 [-1.6, 3.1]; 0.0 [-2.1, 2.3] |
| w2:V_0 | 3.6 | 3.6, 3.1 | 0.0 [-2.6, 3.1] | 0.0 [-2.6, 3.1]; 0.5 [-2.6, 3.6] |
| w2:V_1 | 2.6 | 3.6, 3.1 | -1.0 [-4.7, 2.1] | -1.0 [-4.7, 2.1]; -0.5 [-3.6, 2.6] |

Smallest and largest difference: -1.0 and 0.0 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 1.0.

## 4. Place control: A with the fit on at a control span alone (as many positions as the name has): **MET**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w1:V_0 | 2.6 | 2.3, 2.1 | 0.3 [-0.8, 1.6] | 0.3 [-0.8, 1.6]; 0.5 [0.0, 1.6] |
| w1:V_1 | 2.1 | 2.3, 2.1 | -0.3 [-0.8, 0.0] | -0.3 [-0.8, 0.0]; 0.0 [0.0, 0.0] |
| w2:V_0 | 3.1 | 2.9, 3.1 | 0.0 [-1.6, 1.6] | 0.3 [0.0, 0.8]; 0.0 [-1.6, 1.6] |
| w2:V_1 | 3.1 | 2.9, 3.1 | 0.0 [-1.6, 1.6] | 0.3 [0.0, 0.8]; 0.0 [-1.6, 1.6] |

Smallest and largest difference: -0.3 and 0.3 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.5.

## 5. Second reading: the free reply with the fit on at the name alone: **IN PART**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w1:V_0 | 8.3 | 1.6, 3.1 | 5.2 [0.5, 9.9] | 6.8 [2.6, 10.9]; 5.2 [0.5, 9.9] |
| w1:V_1 | 5.7 | 1.6, 3.1 | 2.6 [-1.6, 6.8] | 4.2 [1.0, 7.8]; 2.6 [-1.6, 6.8] |
| w2:V_0 | 3.1 | 2.6, 3.1 | 0.0 [-3.1, 3.1] | 0.5 [-2.6, 4.2]; 0.0 [-3.1, 3.1] |
| w2:V_1 | 6.2 | 2.6, 3.1 | 3.1 [-1.0, 7.3] | 3.6 [-0.5, 7.8]; 3.1 [-1.0, 7.3] |

Smallest and largest difference: 0.0 and 5.2 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 3.1.

## 6. For the record: V-17's reading (A with the fit everywhere), V-17's lines: **IN PART**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w1:V_0 | 16.7 | 4.2, 4.2 | 12.5 [7.3, 18.2] | 12.5 [7.3, 18.2]; 12.5 [7.3, 18.2] |
| w1:V_1 | 14.3 | 4.2, 4.2 | 10.2 [4.4, 16.2] | 10.2 [4.4, 16.2]; 10.2 [4.7, 15.9] |
| w2:V_0 | 8.1 | 3.1, 2.6 | 5.0 [1.0, 9.1] | 5.0 [1.0, 9.1]; 5.5 [1.3, 9.6] |
| w2:V_1 | 3.9 | 3.1, 2.6 | 0.8 [-3.1, 4.4] | 0.8 [-3.1, 4.4]; 1.3 [-1.3, 4.2] |

Smallest and largest difference: 0.8 and 12.5 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 4.2.

## 7. How much of a written fact: T after 17 passes (the matched reference): **BETWEEN**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w1:V_0 | 99.5 | 67.7 [62.0, 73.4] | 61.7 [55.5, 68.0] | 21.6 [16.4, 26.8] | 0.35 [0.27, 0.43] | 26.6 [20.8, 32.3] | 24.2 [18.2, 30.2] | 6.0 [2.1, 10.2] |
| w1:V_1 | 99.5 | 67.7 [62.0, 73.4] | 61.7 [55.5, 68.0] | 24.0 [17.4, 30.5] | 0.39 [0.29, 0.49] | 26.6 [20.8, 32.3] | 24.2 [18.2, 30.2] | 3.4 [0.0, 7.0] |
| w2:V_0 | 99.5 | 62.8 [55.5, 69.5] | 55.1 [47.1, 62.6] | 15.9 [10.2, 21.8] | 0.29 [0.20, 0.38] | 29.7 [23.4, 36.5] | 26.8 [20.3, 33.6] | 0.3 [-2.6, 3.4] |
| w2:V_1 | 99.5 | 62.8 [55.5, 69.5] | 55.1 [47.1, 62.6] | 12.4 [6.8, 18.1] | 0.22 [0.13, 0.32] | 29.7 [23.4, 36.5] | 26.8 [20.3, 33.6] | 3.4 [-0.5, 7.5] |

## 8. The same against T after 68 passes: **BETWEEN**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w1:V_0 | 100.0 | 70.0 [64.1, 76.0] | 64.1 [57.6, 70.6] | 21.6 [16.4, 26.8] | 0.34 [0.26, 0.41] | 34.4 [27.6, 41.1] | 32.0 [25.5, 38.5] | 6.0 [2.1, 10.2] |
| w1:V_1 | 100.0 | 70.0 [64.1, 76.0] | 64.1 [57.6, 70.6] | 24.0 [17.4, 30.5] | 0.37 [0.27, 0.48] | 34.4 [27.6, 41.1] | 32.0 [25.5, 38.5] | 3.4 [0.0, 7.0] |
| w2:V_0 | 100.0 | 66.7 [60.4, 72.4] | 59.0 [52.1, 65.6] | 15.9 [10.2, 21.8] | 0.27 [0.18, 0.36] | 35.4 [28.6, 42.2] | 32.6 [25.8, 39.3] | 0.3 [-2.6, 3.4] |
| w2:V_1 | 100.0 | 66.7 [60.4, 72.4] | 59.0 [52.1, 65.6] | 12.4 [6.8, 18.1] | 0.21 [0.12, 0.30] | 35.4 [28.6, 42.2] | 32.6 [25.8, 39.3] | 3.4 [-0.5, 7.5] |

## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **AT THE NAME**

| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w1:V_0 | 100.0 | 63.4 [56.8, 70.0] | 37.3 [29.8, 45.0] | 100.0 | 92.2 | 20.4 / 20.7 / 23.1 | 79.6 [74.8, 84.2] | 0.18 [0.07, 0.28] | 0.54 [0.44, 0.63] | 0.98 [0.95, 1.00] | 0.90 [0.84, 0.97] | AT THE NAME |
| w1:V_1 | 100.0 | 68.5 [61.0, 75.8] | 45.3 [36.5, 53.9] | 100.0 | 92.2 | 20.4 / 20.7 / 23.1 | 79.6 [74.8, 84.2] | 0.28 [0.17, 0.39] | 0.60 [0.50, 0.70] | 0.98 [0.95, 1.00] | 0.90 [0.83, 0.97] | AT THE NAME |
| w2:V_0 | 99.2 | 68.8 [64.1, 73.4] | 46.8 [39.0, 54.4] | 100.0 | 93.4 | 29.3 / 25.1 / 29.7 | 69.9 [64.1, 75.5] | 0.24 [0.13, 0.36] | 0.62 [0.53, 0.72] | 1.04 [1.00, 1.08] | 0.95 [0.88, 1.02] | AT THE NAME |
| w2:V_1 | 100.0 | 67.8 [62.6, 72.7] | 50.8 [42.2, 59.4] | 100.0 | 91.3 | 29.3 / 25.1 / 29.7 | 70.7 [65.1, 76.1] | 0.30 [0.16, 0.43] | 0.60 [0.51, 0.70] | 1.02 [0.99, 1.06] | 0.91 [0.85, 0.98] | AT THE NAME |

Bare model, J4: w1 25.3, w2 24.1.

## 10. Beside, in no label: W1's mask as it stands (before the convolution of the gated-delta layers)

| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |
|---|---|---|---|---|---|---|
| w1:V_0 | 28.9 | 7.5, 4.2 | 21.3 [15.4, 27.1] | 2.6 | 2.1, 2.3 | 0.3 [-1.6, 2.1] |
| w1:V_1 | 27.6 | 7.5, 4.2 | 20.1 [13.3, 26.8] | 2.3 | 2.1, 2.3 | 0.0 [-2.1, 2.3] |
| w2:V_0 | 24.0 | 8.3, 7.0 | 15.6 [9.4, 21.9] | 3.6 | 3.6, 3.1 | 0.0 [-2.6, 3.1] |
| w2:V_1 | 20.1 | 8.3, 7.0 | 11.7 [5.7, 17.7] | 2.6 | 3.6, 3.1 | -1.0 [-4.7, 2.1] |

A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): w1:V_0 0.0 / 1.000 / 1.000; w1:V_1 0.0 / 1.000 / 1.000; w1:R_0 0.0 / 1.000 / 1.000; w1:R_1 0.0 / 1.000 / 1.000; w1:T17_0 0.0 / 1.000 / 1.000; w1:T_0 0.0 / 1.000 / 1.000; w2:V_0 0.0 / 1.000 / 1.000; w2:V_1 0.0 / 1.000 / 1.000; w2:R_0 0.0 / 1.000 / 1.000; w2:R_1 0.0 / 1.000 / 1.000; w2:T17_0 0.0 / 1.000 / 1.000; w2:T_0 0.0 / 1.000 / 1.000.

## 11. The fits and the GPU time

| fit | steps | batch | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |
|---|---|---|---|---|---|---|---|
| V_w1_f0 | 816 | 32 | 276.0 | 12.99 | 0.1261 | 0.9957 | 0.883 |
| V_w1_f1 | 816 | 32 | 277.3 | 12.99 | 0.1397 | 0.9757 | 0.8564 |
| R_w1_f0 | 816 | 32 | 276.9 | 12.99 | 0.1323 | 0.4852 | 0.8777 |
| R_w1_f1 | 816 | 32 | 282.6 | 12.99 | 0.0834 | 0.467 | 0.8856 |
| T_w1_f0 | 816 | 16 | 126.9 | 8.9 | 0.0 |  |  |
| V_w2_f0 | 816 | 32 | 276.0 | 12.99 | 0.1937 | 0.9818 | 0.8564 |
| V_w2_f1 | 816 | 32 | 280.1 | 12.99 | 0.1819 | 0.9844 | 0.8457 |
| R_w2_f0 | 816 | 32 | 277.3 | 12.99 | 0.114 | 0.5208 | 0.8537 |
| R_w2_f1 | 816 | 32 | 282.8 | 12.99 | 0.1476 | 0.5191 | 0.8431 |
| T_w2_f0 | 816 | 16 | 127.1 | 8.9 | 0.0 |  |  |

T's loss at its snapshot (mean of the 20 steps before it): T_w1_f0 0.0102, T_w2_f0 0.0522.

The hand-written generation against the model's own on the bare model (share of equal replies): {'w1': 1.0, 'w2': 1.0}.

GPU-seconds in the ledger, dev stage included: 3484.8 (cap 5,000).
