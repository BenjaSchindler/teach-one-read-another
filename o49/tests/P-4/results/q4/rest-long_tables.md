# P-4 tables, model q4 = models--Qwen--Qwen3.5-4B (every number from `results/rest-long_analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

## 1. Every fit

| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w4 | bare |  | 2.9 [0.5, 5.5] | | | | 23.4 | 0.0 | 0.0 [0.0, 0.0] | | 0.0 / 15.6 / 2.1 |
| w4 | V_0 | 99.0 [98.0, 99.7] | 3.6 [1.0, 6.2] | 3.6 [1.6, 6.2] | 2.1 [0.5, 4.2] | 2.8 [0.7, 5.2] | 26.0 | 0.0 | 0.0 [0.0, 0.0] |  | 0.0 / 13.5 / 1.0 |
| w4 | V_1 | 98.3 [97.2, 99.2] | 4.4 [1.8, 7.3] | 6.2 [3.1, 9.4] | 2.6 [0.5, 5.2] | 2.1 [0.5, 4.2] | 33.9 | 0.0 | 3.6 [1.6, 6.2] |  | 0.0 / 16.2 / 5.7 |
| w4 | R_0 | 49.5 [46.2, 52.8] | 3.6 [1.0, 6.8] | 4.7 [2.1, 7.8] | 3.9 [1.3, 7.0] | 2.6 [0.8, 5.0] | 23.4 | 0.0 | 0.0 [0.0, 0.0] |  | 0.0 / 9.4 / 1.6 |
| w4 | T17_0 |  | 100.0 [100.0, 100.0] | 60.9 [55.5, 66.4] | 46.4 [39.6, 53.4] | 2.9 [0.5, 6.0] | 83.9 | 8.8 | 32.3 [26.6, 38.0] |  | 0.0 / 38.5 / 1.0 |

Chance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.

## 2. Record reading: A with the fit on at the name's tokens alone: **NOT WRITTEN**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 3.6 | 4.7 | -1.0 [-4.2, 1.6] | -1.0 [-4.2, 1.6] |
| w4:V_1 | 6.2 | 4.7 | 1.6 [-2.1, 5.2] | 1.6 [-2.1, 5.2] |

Smallest and largest difference: -1.0 and 1.6 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 2.6.

## 3. A with the fit on everywhere but the name: **NOTHING LEFT**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 2.1 | 3.9 | -1.8 [-5.5, 1.6] | -1.8 [-5.5, 1.6] |
| w4:V_1 | 2.6 | 3.9 | -1.3 [-5.2, 2.3] | -1.3 [-5.2, 2.3] |

Smallest and largest difference: -1.8 and -1.3 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.5.

## 4. Place control: A with the fit on at a control span alone (as many positions as the name has): **MET**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 2.8 | 2.6 | 0.2 [-0.8, 1.5] | 0.2 [-0.8, 1.5] |
| w4:V_1 | 2.1 | 2.6 | -0.5 [-1.3, 0.0] | -0.5 [-1.3, 0.0] |

Smallest and largest difference: -0.5 and 0.2 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.7.

## 5. Second reading: the free reply with the fit on at the name alone: **NOT SAID FREELY**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w4:V_1 | 3.6 | 0.0 | 3.6 [1.6, 6.2] | 3.6 [1.6, 6.2] |

Smallest and largest difference: 0.0 and 3.6 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 3.6.

## 6. For the record: V-17's reading (A with the fit everywhere), V-17's lines: **DEAD**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 3.6 | 3.6 | 0.0 [-4.2, 4.2] | 0.0 [-4.2, 4.2] |
| w4:V_1 | 4.4 | 3.6 | 0.8 [-3.1, 4.4] | 0.8 [-3.1, 4.4] |

Smallest and largest difference: 0.0 and 0.8 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.8.

## 7. How much of a written fact: T at a quarter of V's steps, as many passes over the world as V (the matched reference; the files call it T17 whatever the passes): **A FRACTION**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 60.9 [55.5, 66.4] | 56.2 [51.0, 61.5] | -1.0 [-4.2, 1.6] | -0.02 [-0.08, 0.03] | 32.3 [26.6, 38.0] | 32.3 [26.6, 38.0] | 0.0 [0.0, 0.0] |
| w4:V_1 | 100.0 | 60.9 [55.5, 66.4] | 56.2 [51.0, 61.5] | 1.6 [-2.1, 5.2] | 0.03 [-0.04, 0.09] | 32.3 [26.6, 38.0] | 32.3 [26.6, 38.0] | 3.6 [1.6, 6.2] |

## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **MIXED**

| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 99.0 | 50.6 [43.5, 57.9] | 92.9 [88.4, 96.6] | 97.4 | 94.7 | 30.2 / 26.3 / 28.1 | 68.8 [62.5, 75.0] | 0.94 [0.87, 1.02] | 0.35 [0.24, 0.46] | 0.97 [0.92, 1.02] | 0.94 [0.85, 1.03] | MIXED |
| w4:V_1 | 99.5 | 47.5 [41.0, 54.2] | 92.5 [88.3, 96.1] | 98.4 | 92.6 | 30.2 / 26.3 / 28.1 | 69.3 [63.0, 75.5] | 0.93 [0.85, 1.01] | 0.31 [0.20, 0.42] | 0.97 [0.92, 1.03] | 0.90 [0.82, 0.98] | NOT AT THE NAME |

Bare model, J4: w4 28.2.

## 10. Beside, in no label: W1's mask as it stands (this model has no convolution over positions: the same reading twice)

| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |
|---|---|---|---|---|---|---|
| w4:V_0 | 2.9 | 4.2 | -1.3 [-3.9, 1.3] | 2.1 | 3.9 | -1.8 [-5.5, 1.6] |
| w4:V_1 | 5.7 | 4.2 | 1.6 [-1.6, 4.7] | 3.1 | 3.9 | -0.8 [-4.7, 3.1] |

A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): w4:V_0 0.0 / 1.000 / 1.000; w4:V_1 0.0 / 1.000 / 1.000; w4:R_0 0.0 / 1.000 / 1.000; w4:T17_0 0.0 / 1.000 / 1.000.

## 12. The name in each third of the layers alone (gain: V minus the mean of the world's R fits, same positions and layers; no label)

Thirds of the layers: ['0 to 9', '10 to 20', '21 to 31'].

| fit of V | the name, every layer | first third only | middle third only | last third only | share of the gain: first / middle / last |
|---|---|---|---|---|---|
| w4:V_0 | -1.0 [-4.2, 1.6] | 0.0 [0.0, 0.0] | 0.0 [-2.9, 2.9] | 0.3 [0.0, 0.8] | -0.00 / -0.00 / -0.25 |
| w4:V_1 | 1.6 [-2.1, 5.2] | 0.0 [0.0, 0.0] | 3.6 [0.0, 7.3] | -0.5 [-1.8, 0.5] | 0.00 / 2.33 / -0.33 |

Mean gain over the fits: every layer 0.3; first third 0.0; middle 1.8; last -0.1.

## 13. The size of each update and its push at the name (no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|, percent, the fit on at the name.

| fit | norm of the update, all / first / middle / last third | push at the name, all layers | first / middle / last third | at the read position |
|---|---|---|---|---|
| w4:V_0 | 63.81 / 0.00 / 49.07 / 40.79 | 51.6 [50.3, 53.1] | 0.0 / 62.8 / 87.3 | 22.4 |
| w4:V_1 | 69.12 / 0.00 / 51.49 / 46.12 | 62.2 [61.4, 63.1] | 0.0 / 81.0 / 100.0 | 30.8 |
| w4:R_0 | 97.09 / 0.00 / 64.88 / 72.23 | 197.2 [187.7, 207.4] | 0.0 / 275.8 / 297.9 | 34.0 |
| w4:T17_0 | 29.47 / 15.57 / 15.93 / 19.30 | 77.2 [74.3, 80.2] | 66.3 / 81.3 / 82.8 | 72.0 |

V's push over R's (means of the world's fits): w4 0.29 [0.27, 0.31].

## 11. The fits and the GPU time

| fit | steps | batch | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |
|---|---|---|---|---|---|---|---|
| V_w4_f0 | 1632 | 16 | 1193.1 | 18.04 | 0.1061 | 0.9878 | 0.9127 |
| V_w4_f1 | 1632 | 16 | 1122.2 | 18.04 | 0.0786 | 0.9844 | 0.8995 |
| R_w4_f0 | 1632 | 16 | 1129.7 | 18.04 | 0.0985 | 0.4913 | 0.9101 |
| T_w4_f0 | 204 | 16 | 78.0 | 18.04 | 0.1107 |  |  |

T's loss at its snapshot (mean of the 20 steps before it): T_w4_f0 0.1107.

The hand-written generation against the model's own on the bare model (share of equal replies): {'w4': 1.0}.

### Every V and R fit that was run (addendum of 8 Dec: a fit under its line is fitted again under a new fit seed)

| fit | used in the labels | under its line | took (wording 5) | held-out known facts | mean loss of the last 20 steps | lowest mean of 20 steps | largest loss | first step where the mean of 20 is back above 0.6 | mean loss per 68 steps |
|---|---|---|---|---|---|---|---|---|---|
| R_w4_f0 | yes | no | 0.4913 | 0.9101 | 0.0985 | 0.0475 | 5.16 |  | 0.674, 0.542, 0.493, 0.471, 0.428, 0.397, 0.387, 0.385, 0.41, 0.334, 0.246, 0.263, 0.215, 0.19, 0.174, 0.163, 0.169, 0.237, 0.166, 0.114, 0.133, 0.076, 0.143, 0.09 |
| V_w4_f0 | yes | no | 0.9878 | 0.9127 | 0.1061 | 0.0243 | 3.28 |  | 0.622, 0.521, 0.473, 0.449, 0.437, 0.447, 0.441, 0.4, 0.353, 0.335, 0.274, 0.242, 0.225, 0.172, 0.175, 0.171, 0.13, 0.117, 0.116, 0.102, 0.093, 0.082, 0.107, 0.074 |
| V_w4_f1 | yes | no | 0.9844 | 0.8995 | 0.0786 | 0.0316 | 9.36 | 835 | 0.621, 0.484, 0.484, 0.458, 0.448, 0.427, 0.433, 0.417, 0.387, 0.347, 0.321, 0.29, 0.405, 0.21, 0.234, 0.189, 0.168, 0.14, 0.121, 0.115, 0.123, 0.096, 0.067, 0.098 |

V: 0 of 2 fits under the line, 1 with a spike of the loss (the mean of 20 steps back above 0.6 after it had been under 0.4); R: 0 of 1 fits under the line, 0 with a spike of the loss (the mean of 20 steps back above 0.6 after it had been under 0.4). Slots: {'w4:V_0': 'V_w4_f0', 'w4:V_1': 'V_w4_f1', 'w4:R_0': 'R_w4_f0'}.

GPU-seconds in the ledger, dev stage included: 11871.3 (P-4: cap 12,000 by the rulings of 8 Dec, all cells).
