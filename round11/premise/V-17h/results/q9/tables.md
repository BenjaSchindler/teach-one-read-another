# V-17h tables, model q9 = models--Qwen--Qwen3.5-9B (every number from `results/analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

## 0. The trend against Qwen3.5-4B on the same worlds (V minus the world's R; frozen line): **LARGER**

| reading | 9B, mean of the V fits | 4B, mean | difference | seed spread 9B | seed spread 4B | margin | label | beside: paired difference per world, interval over the 64 people |
|---|---|---|---|---|---|---|---|---|
| the free reply at the name alone | 16.9 | 15.1 | 1.8 | 1.6 | 0.0 | 1.6 | LARGER | w4 1.8 [-4.2, 7.5] |
| the whole fit everywhere | 26.2 | 15.5 | 10.7 | 2.3 | 8.6 | 8.6 | LARGER | w4 10.7 [4.3, 16.7] |

Per fit, V minus the world's R: the free reply at the name alone: 9B w4:V_0 17.7, w4:V_1 16.2 | 4B w4:V_0 15.1, w4:V_1 15.1; the whole fit everywhere: 9B w4:V_0 27.3, w4:V_1 25.0 | 4B w4:V_0 11.2, w4:V_1 19.8.

Beside, in no label, the two models on the same people (mean of the V fits minus R; difference 9B minus 4B): w4:A:N: 27.6 against 27.7, -0.1 [-6.8, 6.5]; w4:A:all-N: 0.4 against 0.3, 0.1 [-3.6, 3.9]; w4:S:N: 51.8 against 49.7, 2.1 [-4.7, 9.6].

## 1. Every fit

| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w4 | bare |  | 3.6 [1.0, 6.8] | | | | 25.0 | 0.0 | 0.0 [0.0, 0.0] | | 0.0 / 21.3 / 1.6 |
| w4 | V_0 | 98.4 [96.9, 99.7] | 38.0 [30.7, 45.3] | 37.2 [31.0, 43.8] | 1.6 [0.0, 4.2] | 3.1 [1.0, 5.5] | 73.4 | 4.2 | 21.3 [16.2, 26.6] |  | 0.0 / 32.3 / 1.0 |
| w4 | V_1 | 99.2 [98.4, 99.8] | 35.7 [29.9, 41.7] | 34.6 [28.4, 41.1] | 2.9 [0.5, 6.0] | 2.8 [0.5, 5.4] | 74.0 | 2.6 | 19.8 [14.6, 25.0] |  | 0.0 / 31.8 / 0.0 |
| w4 | R_0 | 49.9 [46.7, 53.3] | 10.7 [6.8, 14.8] | 8.3 [4.7, 12.0] | 1.8 [0.0, 4.4] | 2.9 [0.8, 5.5] | 21.9 | 0.5 | 3.6 [1.6, 6.2] |  | 0.0 / 20.3 / 0.5 |
| w4 | T17_0 |  | 100.0 [100.0, 100.0] | 64.8 [58.6, 71.1] | 50.0 [43.0, 57.0] | 4.2 [1.6, 7.3] | 87.0 | 6.8 | 44.3 [39.1, 50.0] |  | 0.0 / 49.5 / 0.0 |

Chance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.

## 2. Record reading: A with the fit on at the name's tokens alone: **WRITTEN AT THE NAME**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 37.2 | 8.3 | 28.9 [21.3, 36.7] | 28.9 [21.3, 36.7] |
| w4:V_1 | 34.6 | 8.3 | 26.3 [19.8, 33.1] | 26.3 [19.8, 33.1] |

Smallest and largest difference: 26.3 and 28.9 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 2.6.

## 3. A with the fit on everywhere but the name: **NOTHING LEFT**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 1.6 | 1.8 | -0.3 [-0.8, 0.0] | -0.3 [-0.8, 0.0] |
| w4:V_1 | 2.9 | 1.8 | 1.0 [-0.3, 2.9] | 1.0 [-0.3, 2.9] |

Smallest and largest difference: -0.3 and 1.0 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 1.3.

## 4. Place control: A with the fit on at a control span alone (as many positions as the name has): **MET**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 3.1 | 2.9 | 0.3 [-0.8, 1.3] | 0.3 [-0.8, 1.3] |
| w4:V_1 | 2.8 | 2.9 | -0.1 [-0.9, 0.7] | -0.1 [-0.9, 0.7] |

Smallest and largest difference: -0.1 and 0.3 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.4.

## 5. Second reading: the free reply with the fit on at the name alone: **SAID FREELY**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 21.3 | 3.6 | 17.7 [12.0, 23.4] | 17.7 [12.0, 23.4] |
| w4:V_1 | 19.8 | 3.6 | 16.2 [10.9, 21.9] | 16.2 [10.9, 21.9] |

Smallest and largest difference: 16.2 and 17.7 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 1.6.

## 6. For the record: V-17's reading (A with the fit everywhere), V-17's lines: **SAID**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 38.0 | 10.7 | 27.3 [19.5, 35.7] | 27.3 [19.5, 35.7] |
| w4:V_1 | 35.7 | 10.7 | 25.0 [18.5, 31.2] | 25.0 [18.5, 31.2] |

Smallest and largest difference: 25.0 and 27.3 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 2.3.

## 7. How much of a written fact: T after 17 passes (the matched reference): **BETWEEN**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 64.8 [58.6, 71.1] | 56.5 [49.2, 63.8] | 28.9 [21.3, 36.7] | 0.51 [0.40, 0.63] | 44.3 [39.1, 50.0] | 40.6 [34.4, 46.9] | 17.7 [12.0, 23.4] |
| w4:V_1 | 100.0 | 64.8 [58.6, 71.1] | 56.5 [49.2, 63.8] | 26.3 [19.8, 33.1] | 0.47 [0.36, 0.57] | 44.3 [39.1, 50.0] | 40.6 [34.4, 46.9] | 16.2 [10.9, 21.9] |

## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **AT THE NAME**

| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 99.7 | 76.6 [69.8, 83.1] | 49.0 [42.2, 56.0] | 99.5 | 94.3 | 28.6 / 27.9 / 28.1 | 71.1 [64.3, 77.6] | 0.29 [0.18, 0.41] | 0.69 [0.56, 0.81] | 0.97 [0.93, 1.01] | 0.95 [0.87, 1.05] | AT THE NAME |
| w4:V_1 | 99.2 | 82.8 [77.9, 87.5] | 49.7 [41.1, 58.3] | 99.2 | 92.7 | 28.6 / 27.9 / 28.1 | 70.6 [63.3, 77.6] | 0.31 [0.17, 0.44] | 0.78 [0.68, 0.89] | 0.97 [0.93, 1.01] | 0.94 [0.85, 1.04] | AT THE NAME |

Bare model, J4: w4 25.6.

## 10. Beside, in no label: W1's mask as it stands (before the convolution of the gated-delta layers)

| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |
|---|---|---|---|---|---|---|
| w4:V_0 | 37.2 | 7.3 | 29.9 [22.9, 37.2] | 1.6 | 1.8 | -0.3 [-0.8, 0.0] |
| w4:V_1 | 34.6 | 7.3 | 27.3 [20.8, 33.9] | 2.9 | 1.8 | 1.0 [-0.3, 2.9] |

A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): w4:V_0 0.0 / 1.000 / 1.000; w4:V_1 0.0 / 1.000 / 1.000; w4:R_0 0.0 / 1.000 / 1.000; w4:T17_0 0.0 / 1.000 / 1.000.

## 12. The name in each third of the layers alone (gain: V minus the mean of the world's R fits, same positions and layers; no label)

Thirds of the layers: ['0 to 9', '10 to 20', '21 to 31'].

| fit of V | the name, every layer | first third only | middle third only | last third only | share of the gain: first / middle / last |
|---|---|---|---|---|---|
| w4:V_0 | 28.9 [21.3, 36.7] | 26.8 [19.3, 34.6] | 1.0 [-0.3, 2.9] | -0.5 [-2.1, 1.0] | 0.93 / 0.04 / -0.02 |
| w4:V_1 | 26.3 [19.8, 33.1] | 25.7 [18.8, 32.6] | 0.5 [-0.5, 1.6] | 0.0 [-1.6, 1.6] | 0.98 / 0.02 / 0.00 |

Mean gain over the fits: every layer 27.6; first third 26.2; middle 0.8; last -0.3.

## 13. The size of each update and its push at the name (no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|, percent, the fit on at the name.

| fit | norm of the update, all / first / middle / last third | push at the name, all layers | first / middle / last third | at the read position |
|---|---|---|---|---|
| w4:V_0 | 71.85 / 58.76 / 30.21 / 28.23 | 89.8 [84.6, 96.3] | 86.0 / 99.7 / 83.5 | 64.8 |
| w4:V_1 | 73.72 / 62.29 / 29.83 / 25.79 | 82.3 [78.6, 86.7] | 79.5 / 92.2 / 75.1 | 67.0 |
| w4:R_0 | 79.17 / 62.38 / 34.70 / 34.25 | 93.7 [88.8, 99.0] | 89.5 / 104.7 / 86.6 | 66.8 |
| w4:T17_0 | 39.62 / 23.06 / 20.29 / 25.02 | 69.8 [66.0, 74.6] | 53.1 / 73.5 / 81.4 | 67.1 |

V's push over R's (means of the world's fits): w4 0.92 [0.86, 0.99].

## 11. The fits and the GPU time

| fit | steps | rows per part | parts | checkpointing | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |
|---|---|---|---|---|---|---|---|---|---|
| V_w4_f0 | 816 | 16 | 2 | 1 | 1316.8 | 19.93 | 0.1257 | 0.9844 | 0.8658 |
| V_w4_f1 | 816 | 16 | 2 | 1 | 1319.0 | 19.93 | 0.0964 | 0.9931 | 0.9211 |
| R_w4_f0 | 816 | 16 | 2 | 1 | 1330.7 | 19.93 | 0.1118 | 0.4991 | 0.8947 |
| T_w4_f0 | 204 | 16 | 1 | 1 | 171.3 | 19.92 | 0.0022 |  |  |

T's loss at its snapshot (mean of the 20 steps before it): T_w4_f0 0.0022.

The hand-written generation against the model's own on the bare model (share of equal replies): {'w4': 1.0}.

GPU-seconds in the ledger, dev stage included: 6747.3 (cap 9,000).
