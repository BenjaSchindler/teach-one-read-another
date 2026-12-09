# V-17h tables, model q2 = models--Qwen--Qwen3.5-2B (every number from `results/analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

## 1. Every fit

| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w4 | bare |  | 3.1 [1.0, 5.7] | | | | 23.4 | 0.0 | 0.5 [0.0, 1.6] | | 0.0 / 20.8 / 0.0 |
| w4 | V_0 | 99.0 [97.8, 99.8] | 13.0 [8.8, 17.2] | 29.7 [23.4, 36.2] | 1.6 [0.0, 3.6] | 1.8 [0.3, 3.9] | 64.6 | 0.0 | 10.4 [5.7, 15.6] |  | 0.0 / 16.2 / 0.0 |
| w4 | V_1 | 99.4 [98.3, 100.0] | 13.5 [8.8, 18.8] | 27.5 [21.5, 33.5] | 2.6 [0.5, 5.7] | 2.1 [0.5, 4.2] | 66.1 | 0.0 | 10.9 [6.8, 15.1] |  | 0.0 / 18.2 / 0.0 |
| w4 | R_0 | 49.8 [46.5, 53.2] | 4.2 [1.6, 7.3] | 7.5 [4.2, 11.2] | 1.3 [0.0, 3.1] | 2.3 [0.5, 4.5] | 27.6 | 0.5 | 2.1 [0.5, 4.2] |  | 0.0 / 16.2 / 0.5 |
| w4 | T17_0 |  | 100.0 [100.0, 100.0] | 75.0 [68.2, 81.2] | 36.2 [28.9, 43.5] | 2.1 [0.5, 4.2] | 91.1 | 8.8 | 37.5 [31.8, 43.2] |  | 0.0 / 43.8 / 0.0 |
| w5 | bare |  | 3.6 [1.3, 6.2] | | | | 25.5 | 0.0 | 1.6 [0.0, 3.6] | | 0.0 / 19.3 / 1.6 |
| w5 | V_0 | 98.7 [97.9, 99.5] | 6.5 [3.4, 9.9] | 27.3 [21.3, 33.3] | 3.4 [1.0, 6.0] | 4.2 [1.6, 6.8] | 67.2 | 0.0 | 12.0 [7.8, 16.7] |  | 0.0 / 24.5 / 0.0 |
| w5 | V_1 | 99.6 [99.1, 99.9] | 18.8 [13.0, 24.5] | 22.4 [16.7, 28.1] | 5.7 [2.6, 9.4] | 4.2 [1.8, 7.0] | 65.6 | 1.0 | 10.4 [6.2, 15.1] |  | 0.0 / 24.0 / 0.0 |
| w5 | R_0 | 52.0 [48.4, 55.7] | 3.1 [1.0, 5.7] | 9.1 [5.2, 13.3] | 3.1 [0.5, 6.2] | 4.7 [2.1, 7.8] | 23.4 | 0.0 | 4.2 [1.6, 6.8] |  | 0.0 / 13.0 / 0.0 |
| w5 | T17_0 |  | 99.0 [97.4, 100.0] | 71.9 [65.4, 78.1] | 19.5 [13.5, 26.0] | 4.7 [2.1, 7.8] | 92.7 | 15.1 | 37.0 [30.2, 43.8] |  | 0.0 / 42.2 / 0.0 |

Chance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.

## 2. Record reading: A with the fit on at the name's tokens alone: **WRITTEN AT THE NAME**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 29.7 | 7.5 | 22.1 [14.8, 29.4] | 22.1 [14.8, 29.4] |
| w4:V_1 | 27.5 | 7.5 | 20.0 [13.3, 26.7] | 20.0 [13.3, 26.7] |
| w5:V_0 | 27.3 | 9.1 | 18.2 [11.7, 25.0] | 18.2 [11.7, 25.0] |
| w5:V_1 | 22.4 | 9.1 | 13.3 [7.3, 19.3] | 13.3 [7.3, 19.3] |

Smallest and largest difference: 13.3 and 22.1 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 5.0.

## 3. A with the fit on everywhere but the name: **NOTHING LEFT**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 1.6 | 1.3 | 0.3 [-2.1, 2.6] | 0.3 [-2.1, 2.6] |
| w4:V_1 | 2.6 | 1.3 | 1.3 [-1.6, 4.7] | 1.3 [-1.6, 4.7] |
| w5:V_0 | 3.4 | 3.1 | 0.3 [-2.1, 2.6] | 0.3 [-2.1, 2.6] |
| w5:V_1 | 5.7 | 3.1 | 2.6 [0.5, 5.2] | 2.6 [0.5, 5.2] |

Smallest and largest difference: 0.3 and 2.6 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 2.3.

## 4. Place control: A with the fit on at a control span alone (as many positions as the name has): **MET**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 1.8 | 2.3 | -0.4 [-1.7, 0.5] | -0.4 [-1.7, 0.5] |
| w4:V_1 | 2.1 | 2.3 | -0.2 [-1.7, 1.4] | -0.2 [-1.7, 1.4] |
| w5:V_0 | 4.2 | 4.7 | -0.5 [-2.1, 1.0] | -0.5 [-2.1, 1.0] |
| w5:V_1 | 4.2 | 4.7 | -0.5 [-1.8, 0.5] | -0.5 [-1.8, 0.5] |

Smallest and largest difference: -0.5 and -0.2 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.3.

## 5. Second reading: the free reply with the fit on at the name alone: **IN PART**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 10.4 | 2.1 | 8.3 [3.1, 14.1] | 8.3 [3.1, 14.1] |
| w4:V_1 | 10.9 | 2.1 | 8.8 [4.2, 13.5] | 8.8 [4.2, 13.5] |
| w5:V_0 | 12.0 | 4.2 | 7.8 [3.1, 13.0] | 7.8 [3.1, 13.0] |
| w5:V_1 | 10.4 | 4.2 | 6.2 [2.1, 10.9] | 6.2 [2.1, 10.9] |

Smallest and largest difference: 6.2 and 8.8 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 1.6.

## 6. For the record: V-17's reading (A with the fit everywhere), V-17's lines: **IN PART**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 13.0 | 4.2 | 8.8 [4.2, 13.5] | 8.8 [4.2, 13.5] |
| w4:V_1 | 13.5 | 4.2 | 9.4 [3.9, 15.1] | 9.4 [3.9, 15.1] |
| w5:V_0 | 6.5 | 3.1 | 3.4 [0.5, 6.2] | 3.4 [0.5, 6.2] |
| w5:V_1 | 18.8 | 3.1 | 15.6 [8.8, 22.4] | 15.6 [8.8, 22.4] |

Smallest and largest difference: 3.4 and 15.6 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 12.2.

## 7. How much of a written fact: T after 17 passes (the matched reference): **A FRACTION**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 75.0 [68.2, 81.2] | 67.5 [60.2, 74.2] | 22.1 [14.8, 29.4] | 0.33 [0.23, 0.43] | 37.5 [31.8, 43.2] | 35.4 [29.2, 41.7] | 8.3 [3.1, 14.1] |
| w4:V_1 | 100.0 | 75.0 [68.2, 81.2] | 67.5 [60.2, 74.2] | 20.0 [13.3, 26.7] | 0.30 [0.20, 0.39] | 37.5 [31.8, 43.2] | 35.4 [29.2, 41.7] | 8.8 [4.2, 13.5] |
| w5:V_0 | 99.0 | 71.9 [65.4, 78.1] | 62.8 [54.9, 70.3] | 18.2 [11.7, 25.0] | 0.29 [0.19, 0.39] | 37.0 [30.2, 43.8] | 32.8 [26.0, 39.6] | 7.8 [3.1, 13.0] |
| w5:V_1 | 99.0 | 71.9 [65.4, 78.1] | 62.8 [54.9, 70.3] | 13.3 [7.3, 19.3] | 0.21 [0.12, 0.30] | 37.0 [30.2, 43.8] | 32.8 [26.0, 39.6] | 6.2 [2.1, 10.9] |

## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **MIXED**

| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 99.2 | 73.4 [67.5, 79.2] | 46.1 [38.0, 54.2] | 98.2 | 89.6 | 22.4 / 26.7 / 26.0 | 76.9 [71.5, 82.1] | 0.26 [0.16, 0.37] | 0.61 [0.50, 0.71] | 0.96 [0.92, 1.00] | 0.87 [0.78, 0.96] | AT THE NAME |
| w4:V_1 | 100.0 | 74.4 [68.9, 79.7] | 47.7 [40.4, 55.2] | 100.0 | 95.3 | 22.4 / 26.7 / 26.0 | 77.6 [72.2, 82.9] | 0.28 [0.16, 0.40] | 0.61 [0.52, 0.71] | 0.98 [0.94, 1.01] | 0.93 [0.85, 1.02] | AT THE NAME |
| w5:V_0 | 99.0 | 69.8 [63.8, 75.6] | 52.3 [44.5, 59.7] | 99.5 | 92.1 | 26.0 / 26.0 / 31.0 | 72.9 [67.7, 78.1] | 0.29 [0.15, 0.43] | 0.60 [0.50, 0.70] | 0.97 [0.93, 1.01] | 0.88 [0.80, 0.96] | AT THE NAME |
| w5:V_1 | 100.0 | 70.0 [63.5, 76.3] | 57.6 [49.7, 65.4] | 100.0 | 89.3 | 26.0 / 26.0 / 31.0 | 74.0 [68.5, 79.2] | 0.36 [0.24, 0.47] | 0.60 [0.49, 0.69] | 0.96 [0.93, 1.00] | 0.83 [0.74, 0.92] | MIXED |

Bare model, J4: w4 21.0, w5 27.2.

## 10. Beside, in no label: W1's mask as it stands (before the convolution of the gated-delta layers)

| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |
|---|---|---|---|---|---|---|
| w4:V_0 | 30.2 | 7.3 | 22.9 [15.6, 30.5] | 1.0 | 1.3 | -0.3 [-2.3, 1.8] |
| w4:V_1 | 26.6 | 7.3 | 19.3 [12.8, 25.8] | 2.6 | 1.3 | 1.3 [-1.6, 4.7] |
| w5:V_0 | 27.3 | 9.4 | 18.0 [11.7, 24.5] | 3.6 | 3.4 | 0.3 [-1.8, 2.3] |
| w5:V_1 | 23.4 | 9.4 | 14.1 [7.8, 20.3] | 5.7 | 3.4 | 2.3 [0.3, 4.7] |

A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): w4:V_0 0.0 / 1.000 / 1.000; w4:V_1 0.0 / 1.000 / 1.000; w4:R_0 0.0 / 1.000 / 1.000; w4:T17_0 0.0 / 1.000 / 1.000; w5:V_0 0.0 / 1.000 / 1.000; w5:V_1 0.0 / 1.000 / 1.000; w5:R_0 0.0 / 1.000 / 1.000; w5:T17_0 0.0 / 1.000 / 1.000.

## 12. The name in each third of the layers alone (gain: V minus the mean of the world's R fits, same positions and layers; no label)

Thirds of the layers: ['0 to 7', '8 to 15', '16 to 23'].

| fit of V | the name, every layer | first third only | middle third only | last third only | share of the gain: first / middle / last |
|---|---|---|---|---|---|
| w4:V_0 | 22.1 [14.8, 29.4] | 21.3 [13.8, 28.8] | 0.0 [-1.6, 1.6] | 0.0 [0.0, 0.0] | 0.96 / 0.00 / 0.00 |
| w4:V_1 | 20.0 [13.3, 26.7] | 20.6 [13.5, 27.9] | -0.5 [-1.6, 0.0] | 0.0 [0.0, 0.0] | 1.03 / -0.03 / 0.00 |
| w5:V_0 | 18.2 [11.7, 25.0] | 18.2 [11.7, 25.0] | 0.5 [-1.0, 2.6] | 0.3 [-0.8, 1.6] | 1.00 / 0.03 / 0.01 |
| w5:V_1 | 13.3 [7.3, 19.3] | 16.7 [10.4, 22.9] | -1.0 [-3.1, 1.0] | 0.0 [-0.8, 0.8] | 1.25 / -0.08 / 0.00 |

Mean gain over the fits: every layer 18.4; first third 19.2; middle -0.3; last 0.1.

## 13. The size of each update and its push at the name (no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|, percent, the fit on at the name.

| fit | norm of the update, all / first / middle / last third | push at the name, all layers | first / middle / last third | at the read position |
|---|---|---|---|---|
| w4:V_0 | 31.46 / 25.82 / 12.87 / 12.53 | 110.8 [106.7, 115.0] | 124.6 / 124.7 / 83.0 | 65.1 |
| w4:V_1 | 31.94 / 26.00 / 13.54 / 12.70 | 108.2 [104.8, 112.2] | 119.1 / 120.7 / 85.0 | 61.1 |
| w4:R_0 | 33.08 / 26.43 / 14.03 / 14.12 | 113.0 [109.2, 116.8] | 116.4 / 129.9 / 92.7 | 62.2 |
| w4:T17_0 | 18.68 / 10.49 / 9.56 / 12.14 | 78.9 [77.3, 80.5] | 71.1 / 79.8 / 85.8 | 67.0 |
| w5:V_0 | 34.74 / 26.24 / 15.09 / 17.05 | 108.8 [103.4, 115.2] | 119.7 / 123.0 / 83.6 | 64.9 |
| w5:V_1 | 33.51 / 26.57 / 14.06 / 14.81 | 110.1 [105.9, 116.0] | 122.6 / 124.6 / 83.2 | 66.3 |
| w5:R_0 | 33.86 / 26.41 / 14.87 / 15.10 | 108.5 [104.9, 112.1] | 114.2 / 121.7 / 89.5 | 69.6 |
| w5:T17_0 | 21.32 / 11.82 / 11.01 / 13.91 | 79.3 [77.2, 81.6] | 71.2 / 82.2 / 84.6 | 72.7 |

V's push over R's (means of the world's fits): w4 0.97 [0.93, 1.01]; w5 1.01 [0.96, 1.06].

## 11. The fits and the GPU time

| fit | steps | rows per part | parts | checkpointing | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |
|---|---|---|---|---|---|---|---|---|---|
| V_w4_f0 | 816 | 32 | 1 | 0 | 292.3 | 12.94 | 0.095 | 0.9887 | 0.891 |
| V_w4_f1 | 816 | 32 | 1 | 0 | 291.3 | 12.94 | 0.0765 | 0.9922 | 0.8617 |
| R_w4_f0 | 816 | 32 | 1 | 0 | 290.8 | 12.94 | 0.1074 | 0.4957 | 0.9016 |
| V_w5_f0 | 816 | 32 | 1 | 0 | 294.2 | 12.94 | 0.157 | 0.9878 | 0.8803 |
| V_w5_f1 | 816 | 32 | 1 | 0 | 286.2 | 12.94 | 0.1608 | 0.9957 | 0.8963 |
| R_w5_f0 | 816 | 32 | 1 | 0 | 286.7 | 12.94 | 0.1394 | 0.5174 | 0.8883 |
| T_w4_f0 | 204 | 16 | 1 | 0 | 41.3 | 7.06 | 0.0002 |  |  |
| T_w5_f0 | 204 | 16 | 1 | 0 | 41.7 | 6.96 | 0.0797 |  |  |

T's loss at its snapshot (mean of the 20 steps before it): T_w4_f0 0.0002, T_w5_f0 0.0797.

The hand-written generation against the model's own on the bare model (share of equal replies): {'w4': 1.0, 'w5': 1.0}.

GPU-seconds in the ledger, dev stage included: 3145.5 (cap 9,000).
