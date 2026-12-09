# V-17f tables, model q4 = models--Qwen--Qwen3.5-4B (every number from `results/analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

## 1. Every fit

| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w4 | bare |  | 2.9 [0.5, 5.5] | | | | 23.4 | 0.0 | 0.0 [0.0, 0.0] | | 0.0 / 15.6 / 2.1 |
| w4 | V_0 | 98.0 [96.4, 99.2] | 16.9 [11.2, 23.2] | 32.6 [26.6, 38.5] | 4.7 [1.6, 8.8] | 2.9 [0.5, 6.0] | 75.0 | 3.1 | 16.7 [11.5, 22.4] |  | 0.0 / 29.7 / 0.5 |
| w4 | V_1 | 99.0 [97.9, 99.7] | 25.5 [19.5, 31.8] | 35.4 [28.1, 42.7] | 2.1 [0.5, 4.2] | 2.6 [0.5, 5.7] | 76.6 | 0.5 | 16.7 [11.5, 22.4] |  | 0.0 / 29.7 / 0.0 |
| w4 | R_0 | 50.1 [46.8, 53.4] | 5.7 [2.6, 8.8] | 6.2 [3.1, 9.9] | 3.1 [1.0, 5.7] | 1.7 [0.3, 3.4] | 26.0 | 0.0 | 1.6 [0.0, 3.6] |  | 0.0 / 19.8 / 2.6 |
| w4 | T17_0 |  | 100.0 [100.0, 100.0] | 60.9 [55.5, 66.4] | 46.4 [39.6, 53.4] | 2.9 [0.5, 6.0] | 83.9 | 8.8 | 32.3 [26.6, 38.0] |  | 0.0 / 38.5 / 1.0 |
| w5 | bare |  | 3.4 [1.0, 6.0] | | | | 24.5 | 0.0 | 2.1 [0.5, 4.2] | | 0.0 / 15.6 / 2.1 |
| w5 | V_0 | 98.3 [96.7, 99.5] | 29.4 [22.7, 35.9] | 32.0 [25.8, 38.3] | 4.7 [1.8, 8.1] | 5.2 [2.3, 8.6] | 70.3 | 1.0 | 16.7 [12.0, 21.9] |  | 0.0 / 29.7 / 0.0 |
| w5 | V_1 | 99.0 [97.7, 99.9] | 25.5 [19.8, 31.2] | 33.3 [26.6, 40.1] | 6.2 [2.6, 10.4] | 3.6 [1.6, 6.2] | 70.8 | 1.0 | 17.2 [12.5, 21.9] |  | 0.0 / 34.4 / 0.0 |
| w5 | R_0 | 52.3 [48.6, 56.0] | 5.7 [2.6, 8.8] | 5.5 [2.6, 8.6] | 5.0 [1.8, 8.8] | 3.1 [1.0, 5.7] | 26.6 | 0.5 | 3.6 [1.6, 6.2] |  | 0.0 / 24.0 / 2.6 |
| w5 | T17_0 |  | 99.0 [97.4, 100.0] | 64.3 [57.3, 71.4] | 35.2 [27.6, 43.0] | 3.1 [1.0, 5.7] | 89.1 | 10.9 | 39.1 [33.3, 44.8] |  | 0.0 / 43.8 / 0.0 |

Chance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.

## 2. Record reading: A with the fit on at the name's tokens alone: **WRITTEN AT THE NAME**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 32.6 | 6.2 | 26.3 [19.8, 32.8] | 26.3 [19.8, 32.8] |
| w4:V_1 | 35.4 | 6.2 | 29.2 [22.9, 35.9] | 29.2 [22.9, 35.9] |
| w5:V_0 | 32.0 | 5.5 | 26.6 [19.5, 33.3] | 26.6 [19.5, 33.3] |
| w5:V_1 | 33.3 | 5.5 | 27.9 [21.3, 34.6] | 27.9 [21.3, 34.6] |

Smallest and largest difference: 26.3 and 29.2 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 2.9.

## 3. A with the fit on everywhere but the name: **NOTHING LEFT**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 4.7 | 3.1 | 1.6 [-2.6, 6.2] | 1.6 [-2.6, 6.2] |
| w4:V_1 | 2.1 | 3.1 | -1.0 [-4.2, 2.1] | -1.0 [-4.2, 2.1] |
| w5:V_0 | 4.7 | 5.0 | -0.3 [-2.3, 2.1] | -0.3 [-2.3, 2.1] |
| w5:V_1 | 6.2 | 5.0 | 1.3 [-0.3, 3.4] | 1.3 [-0.3, 3.4] |

Smallest and largest difference: -1.0 and 1.6 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 2.6.

## 4. Place control: A with the fit on at a control span alone (as many positions as the name has): **MET**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 2.9 | 1.7 | 1.2 [0.1, 2.6] | 1.2 [0.1, 2.6] |
| w4:V_1 | 2.6 | 1.7 | 0.9 [-0.3, 2.6] | 0.9 [-0.3, 2.6] |
| w5:V_0 | 5.2 | 3.1 | 2.1 [0.5, 4.2] | 2.1 [0.5, 4.2] |
| w5:V_1 | 3.6 | 3.1 | 0.5 [-1.0, 2.6] | 0.5 [-1.0, 2.6] |

Smallest and largest difference: 0.5 and 2.1 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 1.6.

## 5. Second reading: the free reply with the fit on at the name alone: **SAID FREELY**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 16.7 | 1.6 | 15.1 [10.4, 20.3] | 15.1 [10.4, 20.3] |
| w4:V_1 | 16.7 | 1.6 | 15.1 [9.9, 20.8] | 15.1 [9.9, 20.8] |
| w5:V_0 | 16.7 | 3.6 | 13.0 [7.8, 18.2] | 13.0 [7.8, 18.2] |
| w5:V_1 | 17.2 | 3.6 | 13.5 [7.8, 19.3] | 13.5 [7.8, 19.3] |

Smallest and largest difference: 13.0 and 15.1 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 0.5.

## 6. For the record: V-17's reading (A with the fit everywhere), V-17's lines: **SAID**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 16.9 | 5.7 | 11.2 [5.2, 17.4] | 11.2 [5.2, 17.4] |
| w4:V_1 | 25.5 | 5.7 | 19.8 [13.8, 26.3] | 19.8 [13.8, 26.3] |
| w5:V_0 | 29.4 | 5.7 | 23.7 [17.2, 30.5] | 23.7 [17.2, 30.5] |
| w5:V_1 | 25.5 | 5.7 | 19.8 [13.3, 26.3] | 19.8 [13.3, 26.3] |

Smallest and largest difference: 11.2 and 23.7 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 8.6.

## 7. How much of a written fact: T after 17 passes (the matched reference): **BETWEEN**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 60.9 [55.5, 66.4] | 54.7 [48.4, 61.2] | 26.3 [19.8, 32.8] | 0.48 [0.37, 0.59] | 32.3 [26.6, 38.0] | 30.7 [25.0, 36.5] | 15.1 [10.4, 20.3] |
| w4:V_1 | 100.0 | 60.9 [55.5, 66.4] | 54.7 [48.4, 61.2] | 29.2 [22.9, 35.9] | 0.53 [0.42, 0.66] | 32.3 [26.6, 38.0] | 30.7 [25.0, 36.5] | 15.1 [9.9, 20.8] |
| w5:V_0 | 99.0 | 64.3 [57.3, 71.4] | 58.9 [50.8, 66.7] | 26.6 [19.5, 33.3] | 0.45 [0.34, 0.56] | 39.1 [33.3, 44.8] | 35.4 [29.2, 41.7] | 13.0 [7.8, 18.2] |
| w5:V_1 | 99.0 | 64.3 [57.3, 71.4] | 58.9 [50.8, 66.7] | 27.9 [21.3, 34.6] | 0.47 [0.36, 0.60] | 39.1 [33.3, 44.8] | 35.4 [29.2, 41.7] | 13.5 [7.8, 19.3] |

## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **AT THE NAME**

| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 98.4 | 77.9 [72.4, 83.3] | 42.4 [33.9, 51.0] | 98.4 | 90.6 | 27.3 / 29.6 / 26.6 | 71.2 [65.4, 76.9] | 0.22 [0.08, 0.36] | 0.68 [0.57, 0.79] | 0.98 [0.93, 1.03] | 0.88 [0.78, 0.98] | AT THE NAME |
| w4:V_1 | 99.5 | 75.5 [69.8, 81.0] | 45.1 [37.0, 53.1] | 99.5 | 93.5 | 27.3 / 29.6 / 26.6 | 72.2 [66.2, 78.0] | 0.26 [0.13, 0.39] | 0.64 [0.51, 0.76] | 0.98 [0.93, 1.03] | 0.91 [0.81, 1.01] | AT THE NAME |
| w5:V_0 | 99.5 | 74.4 [68.4, 80.0] | 46.4 [37.5, 55.2] | 99.5 | 91.7 | 29.2 / 26.8 / 25.5 | 70.3 [63.5, 76.4] | 0.30 [0.15, 0.45] | 0.68 [0.57, 0.78] | 1.00 [0.96, 1.03] | 0.89 [0.79, 0.98] | AT THE NAME |
| w5:V_1 | 99.5 | 75.4 [69.3, 81.5] | 45.1 [36.7, 53.6] | 99.0 | 91.4 | 29.2 / 26.8 / 25.5 | 70.3 [63.9, 76.2] | 0.28 [0.16, 0.39] | 0.69 [0.58, 0.80] | 0.99 [0.95, 1.03] | 0.88 [0.79, 0.98] | AT THE NAME |

Bare model, J4: w4 28.2, w5 26.2.

## 10. Beside, in no label: W1's mask as it stands (before the convolution of the gated-delta layers)

| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |
|---|---|---|---|---|---|---|
| w4:V_0 | 33.1 | 6.0 | 27.1 [20.3, 33.9] | 4.7 | 2.9 | 1.8 [-2.3, 6.8] |
| w4:V_1 | 34.9 | 6.0 | 28.9 [21.9, 35.9] | 2.1 | 2.9 | -0.8 [-3.6, 2.1] |
| w5:V_0 | 31.2 | 5.5 | 25.8 [19.0, 32.3] | 3.6 | 5.0 | -1.3 [-3.6, 0.8] |
| w5:V_1 | 32.8 | 5.5 | 27.3 [20.8, 33.9] | 6.2 | 5.0 | 1.3 [-0.3, 3.4] |

A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): w4:V_0 0.0 / 1.000 / 1.000; w4:V_1 0.0 / 1.000 / 1.000; w4:R_0 0.0 / 1.000 / 1.000; w4:T17_0 0.0 / 1.000 / 1.000; w5:V_0 0.0 / 1.000 / 1.000; w5:V_1 0.0 / 1.000 / 1.000; w5:R_0 0.0 / 1.000 / 1.000; w5:T17_0 0.0 / 1.000 / 1.000.

## 12. The name in each third of the layers alone (gain: V minus the mean of the world's R fits, same positions and layers; no label)

Thirds of the layers: ['0 to 9', '10 to 20', '21 to 31'].

| fit of V | the name, every layer | first third only | middle third only | last third only | share of the gain: first / middle / last |
|---|---|---|---|---|---|
| w4:V_0 | 26.3 [19.8, 32.8] | 22.7 [16.2, 28.9] | -0.5 [-2.6, 1.0] | -0.8 [-2.1, 0.0] | 0.86 / -0.02 / -0.03 |
| w4:V_1 | 29.2 [22.9, 35.9] | 26.6 [18.8, 34.4] | -1.1 [-2.7, 0.0] | 0.0 [0.0, 0.0] | 0.91 / -0.04 / 0.00 |
| w5:V_0 | 26.6 [19.5, 33.3] | 24.2 [17.7, 30.5] | -0.5 [-2.3, 0.8] | 0.0 [-1.6, 1.6] | 0.91 / -0.02 / 0.00 |
| w5:V_1 | 27.9 [21.3, 34.6] | 24.7 [18.0, 31.2] | 0.3 [-1.6, 2.1] | 0.2 [-0.9, 1.5] | 0.89 / 0.01 / 0.01 |

Mean gain over the fits: every layer 27.5; first third 24.6; middle -0.5; last -0.1.

## 13. The size of each update and its push at the name (no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|, percent, the fit on at the name.

| fit | norm of the update, all / first / middle / last third | push at the name, all layers | first / middle / last third | at the read position |
|---|---|---|---|---|
| w4:V_0 | 52.15 / 42.12 / 24.88 / 18.10 | 124.7 [120.6, 129.2] | 117.0 / 149.7 / 106.8 | 66.8 |
| w4:V_1 | 54.04 / 41.01 / 22.55 / 27.03 | 114.0 [109.3, 119.3] | 113.4 / 129.8 / 98.6 | 72.2 |
| w4:R_0 | 67.48 / 42.34 / 31.57 / 42.01 | 151.4 [145.4, 157.7] | 117.8 / 146.1 / 187.3 | 66.6 |
| w4:T17_0 | 29.47 / 15.57 / 15.93 / 19.30 | 77.2 [74.3, 80.2] | 66.3 / 81.3 / 82.8 | 72.0 |
| w5:V_0 | 52.40 / 42.78 / 23.83 / 18.64 | 102.7 [99.3, 106.7] | 110.3 / 118.3 / 80.3 | 70.4 |
| w5:V_1 | 52.46 / 40.27 / 22.31 / 25.16 | 103.6 [100.7, 106.7] | 110.9 / 117.6 / 83.1 | 74.8 |
| w5:R_0 | 56.41 / 43.15 / 24.17 / 27.12 | 110.0 [103.2, 118.9] | 117.6 / 122.2 / 90.8 | 71.9 |
| w5:T17_0 | 29.77 / 15.63 / 15.94 / 19.68 | 79.6 [77.4, 82.1] | 68.6 / 84.0 / 85.3 | 74.0 |

V's push over R's (means of the world's fits): w4 0.79 [0.75, 0.83]; w5 0.94 [0.87, 1.00].

## 11. The fits and the GPU time

| fit | steps | batch | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |
|---|---|---|---|---|---|---|---|
| V_w4_f0 | 816 | 16 | 713.7 | 19.79 | 0.0663 | 0.98 | 0.9048 |
| V_w4_f1 | 816 | 16 | 716.0 | 19.78 | 0.1251 | 0.9905 | 0.8519 |
| R_w4_f0 | 816 | 16 | 718.5 | 19.79 | 0.1283 | 0.5017 | 0.8545 |
| V_w5_f0 | 816 | 16 | 694.8 | 19.8 | 0.1415 | 0.98 | 0.881 |
| V_w5_f1 | 816 | 16 | 697.5 | 19.79 | 0.124 | 0.9896 | 0.8439 |
| R_w5_f0 | 816 | 16 | 695.9 | 19.8 | 0.1561 | 0.5243 | 0.8836 |
| T_w4_f0 | 204 | 16 | 78.0 | 18.04 | 0.1107 |  |  |
| T_w5_f0 | 204 | 16 | 65.3 | 18.04 | 0.0388 |  |  |

T's loss at its snapshot (mean of the 20 steps before it): T_w4_f0 0.1107, T_w5_f0 0.0388.

The hand-written generation against the model's own on the bare model (share of equal replies): {'w4': 1.0, 'w5': 1.0}.

GPU-seconds in the ledger, dev stage included: 7050.4 (cap 8,000, every model of V-17f).
