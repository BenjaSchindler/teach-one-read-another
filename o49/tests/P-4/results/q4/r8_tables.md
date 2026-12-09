# P-4 tables, model q4 = models--Qwen--Qwen3.5-4B (every number from `results/r8_analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

## 1. Every fit

| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w4 | bare |  | 2.9 [0.5, 5.5] | | | | 23.4 | 0.0 | 0.0 [0.0, 0.0] | | 0.0 / 15.6 / 2.1 |
| w4 | V_0 | 100.0 [100.0, 100.0] | 31.8 [25.0, 38.5] | 26.0 [19.8, 32.8] | 2.9 [0.8, 5.2] | 3.6 [0.5, 7.3] | 69.8 | 0.0 | 11.5 [7.3, 15.6] |  | 0.0 / 28.1 / 0.0 |
| w4 | V_1 | 99.7 [99.2, 100.0] | 27.6 [21.9, 33.6] | 27.3 [21.6, 33.1] | 1.6 [0.0, 3.6] | 2.9 [0.5, 6.0] | 73.4 | 0.5 | 7.8 [4.2, 12.0] |  | 0.0 / 28.6 / 0.5 |
| w4 | R_0 | 50.1 [46.8, 53.4] | 5.7 [2.6, 8.8] | 6.2 [3.1, 9.9] | 3.1 [1.0, 5.7] | 1.7 [0.3, 3.4] | 26.0 | 0.0 | 1.6 [0.0, 3.6] |  | 0.0 / 19.8 / 2.6 |
| w4 | T17_0 |  | 100.0 [100.0, 100.0] | 60.9 [55.5, 66.4] | 46.4 [39.6, 53.4] | 2.9 [0.5, 6.0] | 83.9 | 8.8 | 32.3 [26.6, 38.0] |  | 0.0 / 38.5 / 1.0 |

Chance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.

## 2. Record reading: A with the fit on at the name's tokens alone: **WRITTEN AT THE NAME**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 26.0 | 6.2 | 19.8 [14.1, 25.5] | 19.8 [14.1, 25.5] |
| w4:V_1 | 27.3 | 6.2 | 21.1 [14.8, 27.6] | 21.1 [14.8, 27.6] |

Smallest and largest difference: 19.8 and 21.1 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 1.3.

## 3. A with the fit on everywhere but the name: **NOTHING LEFT**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 2.9 | 3.1 | -0.3 [-3.6, 3.1] | -0.3 [-3.6, 3.1] |
| w4:V_1 | 1.6 | 3.1 | -1.6 [-4.7, 1.6] | -1.6 [-4.7, 1.6] |

Smallest and largest difference: -1.6 and -0.3 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 1.3.

## 4. Place control: A with the fit on at a control span alone (as many positions as the name has): **MET**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 3.6 | 1.7 | 1.9 [0.3, 4.0] | 1.9 [0.3, 4.0] |
| w4:V_1 | 2.9 | 1.7 | 1.2 [-0.1, 2.9] | 1.2 [-0.1, 2.9] |

Smallest and largest difference: 1.2 and 1.9 points; every pair's interval above zero: False; largest spread between two fits of one arm in one world: 0.8.

## 5. Second reading: the free reply with the fit on at the name alone: **IN PART**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 11.5 | 1.6 | 9.9 [6.2, 13.5] | 9.9 [6.2, 13.5] |
| w4:V_1 | 7.8 | 1.6 | 6.2 [2.1, 10.4] | 6.2 [2.1, 10.4] |

Smallest and largest difference: 6.2 and 9.9 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 3.6.

## 6. For the record: V-17's reading (A with the fit everywhere), V-17's lines: **SAID**

| fit | V | the world's R fits | V minus the better R | V minus each R |
|---|---|---|---|---|
| w4:V_0 | 31.8 | 5.7 | 26.0 [19.5, 32.6] | 26.0 [19.5, 32.6] |
| w4:V_1 | 27.6 | 5.7 | 21.9 [15.4, 28.6] | 21.9 [15.4, 28.6] |

Smallest and largest difference: 21.9 and 26.0 points; every pair's interval above zero: True; largest spread between two fits of one arm in one world: 4.2.

## 7. How much of a written fact: T at a quarter of V's steps, as many passes over the world as V (the matched reference; the files call it T17 whatever the passes): **BETWEEN**

| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 60.9 [55.5, 66.4] | 54.7 [48.4, 61.2] | 19.8 [14.1, 25.5] | 0.36 [0.26, 0.47] | 32.3 [26.6, 38.0] | 30.7 [25.0, 36.5] | 9.9 [6.2, 13.5] |
| w4:V_1 | 100.0 | 60.9 [55.5, 66.4] | 54.7 [48.4, 61.2] | 21.1 [14.8, 27.6] | 0.39 [0.28, 0.50] | 32.3 [26.6, 38.0] | 30.7 [25.0, 36.5] | 6.2 [2.1, 10.4] |

## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **MIXED**

| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 100.0 | 86.7 [81.5, 91.4] | 43.9 [36.5, 51.4] | 100.0 | 98.7 | 27.3 / 29.6 / 26.6 | 72.7 [67.2, 78.3] | 0.24 [0.13, 0.35] | 0.78 [0.68, 0.89] | 0.98 [0.93, 1.03] | 0.97 [0.88, 1.07] | AT THE NAME |
| w4:V_1 | 100.0 | 87.2 [82.2, 91.8] | 53.1 [44.8, 61.5] | 100.0 | 99.2 | 27.3 / 29.6 / 26.6 | 72.7 [67.2, 78.3] | 0.37 [0.23, 0.50] | 0.79 [0.69, 0.90] | 0.98 [0.93, 1.03] | 0.98 [0.90, 1.07] | MIXED |

Bare model, J4: w4 28.2.

## 10. Beside, in no label: W1's mask as it stands (this model has no convolution over positions: the same reading twice)

| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |
|---|---|---|---|---|---|---|
| w4:V_0 | 25.3 | 6.0 | 19.3 [13.3, 25.5] | 2.9 | 2.9 | 0.0 [-3.1, 3.4] |
| w4:V_1 | 27.1 | 6.0 | 21.1 [14.8, 27.6] | 1.6 | 2.9 | -1.3 [-4.2, 1.6] |

A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): w4:V_0 0.0 / 1.000 / 1.000; w4:V_1 0.0 / 1.000 / 1.000; w4:R_0 0.0 / 1.000 / 1.000; w4:T17_0 0.0 / 1.000 / 1.000.

## 12. The name in each third of the layers alone (gain: V minus the mean of the world's R fits, same positions and layers; no label)

Thirds of the layers: ['0 to 9', '10 to 20', '21 to 31'].

| fit of V | the name, every layer | first third only | middle third only | last third only | share of the gain: first / middle / last |
|---|---|---|---|---|---|
| w4:V_0 | 19.8 [14.1, 25.5] | 13.8 [8.1, 19.5] | -0.8 [-2.6, 0.5] | -0.3 [-1.6, 0.8] | 0.70 / -0.04 / -0.01 |
| w4:V_1 | 21.1 [14.8, 27.6] | 17.2 [10.4, 24.5] | 0.0 [-1.6, 1.6] | -0.5 [-1.6, 0.0] | 0.81 / 0.00 / -0.02 |

Mean gain over the fits: every layer 20.4; first third 15.5; middle -0.4; last -0.4.

## 13. The size of each update and its push at the name (no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|, percent, the fit on at the name.

| fit | norm of the update, all / first / middle / last third | push at the name, all layers | first / middle / last third | at the read position |
|---|---|---|---|---|
| w4:V_0 | 15.16 / 12.07 / 6.81 / 6.15 | 48.1 [46.2, 49.9] | 39.5 / 55.2 / 48.6 | 56.8 |
| w4:V_1 | 15.43 / 12.30 / 7.28 / 5.81 | 48.8 [46.8, 50.8] | 39.4 / 57.4 / 48.8 | 58.2 |
| w4:R_0 | 67.48 / 42.34 / 31.57 / 42.01 | 151.4 [145.4, 157.7] | 117.8 / 146.1 / 187.3 | 66.6 |
| w4:T17_0 | 29.47 / 15.57 / 15.93 / 19.30 | 77.2 [74.3, 80.2] | 66.3 / 81.3 / 82.8 | 72.0 |

V's push over R's (means of the world's fits): w4 0.32 [0.30, 0.34].

## 11. The fits and the GPU time

| fit | steps | batch | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |
|---|---|---|---|---|---|---|---|
| V_w4_f0 | 816 | 16 | 738.5 | 18.04 | 0.0459 | 1.0 | 0.955 |
| V_w4_f1 | 816 | 16 | 698.1 | 18.04 | 0.0579 | 0.9974 | 0.9392 |
| R_w4_f0 | 816 | 16 | 718.5 | 19.79 | 0.1283 | 0.5017 | 0.8545 |
| T_w4_f0 | 204 | 16 | 78.0 | 18.04 | 0.1107 |  |  |

T's loss at its snapshot (mean of the 20 steps before it): T_w4_f0 0.1107.

The hand-written generation against the model's own on the bare model (share of equal replies): {'w4': 1.0}.

### Every V and R fit that was run (addendum of 8 Dec: a fit under its line is fitted again under a new fit seed)

| fit | used in the labels | under its line | took (wording 5) | held-out known facts | mean loss of the last 20 steps | lowest mean of 20 steps | largest loss | first step where the mean of 20 is back above 0.6 | mean loss per 68 steps |
|---|---|---|---|---|---|---|---|---|---|
| R_w4_f0 | yes | no | 0.5017 | 0.8545 | 0.1283 | 0.0709 | 3.91 |  | 0.677, 0.484, 0.443, 0.326, 0.382, 0.211, 0.291, 0.273, 0.219, 0.23, 0.164, 0.132 |
| V_w4_f0 | yes | no | 1.0 | 0.955 | 0.0459 | 0.0029 | 3.47 |  | 0.654, 0.438, 0.323, 0.222, 0.189, 0.108, 0.07, 0.075, 0.052, 0.066, 0.034, 0.038 |
| V_w4_f1 | yes | no | 0.9974 | 0.9392 | 0.0579 | 0.0102 | 3.39 |  | 0.656, 0.41, 0.365, 0.221, 0.145, 0.111, 0.088, 0.079, 0.045, 0.044, 0.054, 0.049 |

V: 0 of 2 fits under the line, 0 with a spike of the loss (the mean of 20 steps back above 0.6 after it had been under 0.4); R: 0 of 1 fits under the line, 0 with a spike of the loss (the mean of 20 steps back above 0.6 after it had been under 0.4). Slots: {'w4:V_0': 'V_w4_f0', 'w4:V_1': 'V_w4_f1', 'w4:R_0': 'R_w4_f0'}.

GPU-seconds in the ledger, dev stage included: 5914.9 (P-4: cap 9,000 by the ruling of 8 Dec, all cells).
