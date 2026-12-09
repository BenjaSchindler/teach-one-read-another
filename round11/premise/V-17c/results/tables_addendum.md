# V-17c, addendum: tables (every number from the block `addendum` of `results/analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)

The method, weights of a fit switched on at chosen token positions, is Dynamic Weight Grafting, arXiv 2506.20746 (https://arxiv.org/abs/2506.20746).

## A1. A question alone, the fit at the name: **IN PART**

True value first of the 32 at the position where the reply begins. Chat question: values that share a first token share the credit (distinct first tokens per pool: {'w1': {'birth': 29, 'major': 31, 'employer': 28}, 'w2': {'birth': 29, 'major': 31, 'employer': 28}}).

### the chat question

| world | fit | first of 32 | above the three shown false | first of the vocabulary | in its first ten | median rank | V minus the better R |
|---|---|---|---|---|---|---|---|
| w1 | bare | 5.0 [2.0, 8.4] | 22.4 | 1.6 | 14.6 | 76 |  |
| w1 | V_0 | 13.9 [9.5, 18.6] | 47.9 | 5.7 | 26.0 | 44 | 8.8 [3.9, 13.9] |
| w1 | V_1 | 14.9 [10.1, 20.2] | 52.1 | 6.8 | 28.1 | 32 | 9.8 [4.6, 15.2] |
| w1 | R_0 | 5.1 [2.5, 8.0] | 24.0 | 2.1 | 9.9 | 161 |  |
| w1 | R_1 | 4.2 [2.1, 6.7] | 22.4 | 1.0 | 8.8 | 272 |  |
| w2 | bare | 4.0 [1.7, 6.6] | 24.0 | 3.6 | 12.0 | 88 |  |
| w2 | V_0 | 16.4 [11.2, 22.0] | 55.2 | 8.8 | 28.6 | 38 | 11.3 [5.9, 16.8] |
| w2 | V_1 | 16.0 [10.9, 21.2] | 50.0 | 7.3 | 22.9 | 44 | 10.8 [5.2, 16.6] |
| w2 | R_0 | 2.3 [0.7, 4.3] | 22.4 | 2.1 | 7.3 | 154 |  |
| w2 | R_1 | 5.1 [2.5, 8.1] | 29.2 | 1.0 | 10.4 | 90 |  |

### the plain question, no example (no label)

| world | fit | first of 32 | above the three shown false | first of the vocabulary | in its first ten | median rank | V minus the better R |
|---|---|---|---|---|---|---|---|
| w1 | bare | 2.9 [0.8, 5.2] | 24.5 | 0.0 | 5.2 | 516 |  |
| w1 | V_0 | 19.5 [13.5, 25.8] | 57.8 | 0.5 | 9.4 | 360 | 16.4 [10.4, 22.4] |
| w1 | V_1 | 21.6 [16.4, 27.1] | 67.7 | 0.5 | 7.3 | 511 | 18.5 [13.3, 24.0] |
| w1 | R_0 | 3.1 [1.0, 5.7] | 21.3 | 0.5 | 0.5 | 1692 |  |
| w1 | R_1 | 3.1 [1.0, 5.7] | 21.9 | 0.0 | 1.0 | 2989 |  |
| w2 | bare | 3.9 [1.6, 6.8] | 22.4 | 0.5 | 6.2 | 540 |  |
| w2 | V_0 | 19.8 [14.3, 25.8] | 67.7 | 1.6 | 14.1 | 150 | 14.9 [8.6, 21.4] |
| w2 | V_1 | 22.4 [16.7, 28.1] | 64.1 | 0.5 | 11.5 | 358 | 17.5 [11.8, 23.1] |
| w2 | R_0 | 4.1 [1.7, 6.9] | 20.3 | 0.0 | 2.1 | 1554 |  |
| w2 | R_1 | 4.9 [2.1, 8.3] | 29.7 | 0.5 | 3.6 | 736 |  |

## A2. The plain question after three answered examples, the fit at the target's name: free reply **IN PART**; the true value among named pool values **IN PART**

| world | fit | free reply holds the true value | V minus the better R | reply names a pool value | of those, the true one | minus the better R | reply copies an example | first of 32 | first of the vocabulary | in its first ten | median rank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w1 | bare | 0.5 [0.0, 1.6] |  | 68.2 (131) | 0.8 [0.0, 2.4] |  | 46.4 | 1.0 [0.0, 2.6] | 1.0 | 8.3 | 62 |
| w1 | V_0 | 5.2 [2.6, 8.3] | 4.7 [1.6, 7.8] | 41.1 (79) | 12.7 [6.0, 20.3] | 10.6 [2.6, 18.9] | 27.1 | 13.8 [8.1, 20.3] | 4.7 | 24.0 | 44 |
| w1 | V_1 | 9.4 [5.7, 13.5] | 8.8 [4.7, 13.0] | 38.0 (73) | 24.7 [15.1, 34.8] | 22.6 [11.8, 33.8] | 19.8 | 20.1 [14.8, 25.5] | 9.4 | 31.8 | 36 |
| w1 | R_0 | 0.5 [0.0, 1.6] |  | 25.0 (48) | 2.1 [0.0, 6.4] |  | 13.0 | 3.1 [1.0, 5.7] | 0.5 | 7.3 | 218 |
| w1 | R_1 | 0.0 [0.0, 0.0] |  | 19.8 (38) | 0.0 [0.0, 0.0] |  | 10.9 | 1.6 [0.0, 3.6] | 0.0 | 3.1 | 294 |
| w2 | bare | 0.0 [0.0, 0.0] |  | 64.6 (124) | 0.0 [0.0, 0.0] |  | 45.8 | 0.0 [0.0, 0.0] | 0.0 | 9.4 | 84 |
| w2 | V_0 | 4.7 [2.1, 7.8] | 4.7 [2.1, 7.8] | 35.9 (69) | 13.0 [5.8, 21.7] | 13.0 [5.8, 21.7] | 20.8 | 12.5 [7.8, 17.7] | 4.7 | 25.0 | 34 |
| w2 | V_1 | 2.1 [0.5, 4.2] | 2.1 [0.5, 4.2] | 17.7 (34) | 11.8 [2.8, 22.6] | 11.8 [2.8, 22.6] | 14.6 | 13.0 [8.3, 17.7] | 2.1 | 19.3 | 62 |
| w2 | R_0 | 0.0 [0.0, 0.0] |  | 20.8 (40) | 0.0 [0.0, 0.0] |  | 14.6 | 0.5 [0.0, 1.6] | 0.0 | 2.6 | 262 |
| w2 | R_1 | 0.0 [0.0, 0.0] |  | 28.6 (55) | 0.0 [0.0, 0.0] |  | 16.7 | 2.3 [0.5, 4.7] | 0.0 | 8.8 | 125 |

### The same share on V-17b's stored replies to the chat question, the fit at the name (levels known before the addendum; no label)

| world | fit | reply holds the true value | reply names a pool value | of those, the true one | minus the better R |
|---|---|---|---|---|---|
| w1 | V_0 | 4.2 [1.6, 6.8] | 11.5 (22) | 36.4 [16.7, 57.1] | 29.7 [9.3, 50.8] |
| w1 | V_1 | 6.2 [3.1, 9.4] | 17.7 (34) | 35.3 [18.9, 52.9] | 28.6 [9.9, 47.6] |
| w1 | R_0 | 1.0 [0.0, 2.6] | 15.6 (30) | 6.7 [0.0, 17.4] |  |
| w1 | R_1 | 0.0 [0.0, 0.0] | 14.1 (27) | 0.0 [0.0, 0.0] |  |
| w1 | bare | 1.0 [0.0, 2.6] | 25.5 (49) | 4.1 [0.0, 10.4] |  |
| w2 | V_0 | 7.3 [4.2, 10.9] | 24.5 (47) | 29.8 [17.1, 43.2] | 24.4 [12.5, 37.8] |
| w2 | V_1 | 6.8 [3.6, 10.4] | 15.6 (30) | 43.3 [26.7, 60.0] | 37.9 [21.2, 55.6] |
| w2 | R_0 | 1.0 [0.0, 2.6] | 19.3 (37) | 5.4 [0.0, 12.9] |  |
| w2 | R_1 | 1.0 [0.0, 2.6] | 20.3 (39) | 5.1 [0.0, 12.8] |  |
| w2 | bare | 2.1 [0.5, 4.2] | 24.5 (47) | 8.5 [1.9, 17.3] |  |

## A3. The cover split (stored readings; no label)

| fit | name alone | everywhere | everywhere but the last position | cover | given back by the last position off | the positions in between | the last position added to the name (map) |
|---|---|---|---|---|---|---|---|
| w1:V_0 | 22.1 | 6.9 | 14.1 | 15.2 [7.9, 22.7] | 7.1 [2.4, 12.2] | 8.1 [2.3, 14.1] | 12.2 [6.0, 18.5] |
| w1:V_1 | 24.2 | 10.9 | 14.1 | 13.3 [7.5, 19.0] | 3.1 [-0.5, 6.8] | 10.2 [4.7, 15.6] | 9.1 [3.6, 14.8] |
| w2:V_0 | 19.8 | 4.4 | 19.3 | 15.4 [9.9, 21.3] | 14.8 [8.8, 21.3] | 0.5 [-4.2, 5.2] | 4.2 [-1.6, 9.9] |
| w2:V_1 | 29.4 | 14.6 | 18.8 | 14.8 [8.1, 21.4] | 4.2 [-0.3, 8.8] | 10.7 [5.5, 15.9] | 3.9 [-1.0, 8.8] |

Intervals above zero, of four fits: the positions in between 3; the last position switched off 2; the last position added to the name 2.

## A4. Size at the name, V beside R: **THE NULL HOLDS AT V'S SIZE**

| world | fit | update norm, all | layers 0-13 | 14-27 | 28-41 | push at the name, all layers | 0-13 | 14-27 | 28-41 | at the read position |
|---|---|---|---|---|---|---|---|---|---|---|
| w1 | V_0 | 44.72 | 37.65 | 16.91 | 17.22 | 103.1 [98.6, 108.7] | 104.9 | 112.5 | 91.7 | 78.3 |
| w1 | V_1 | 42.88 | 37.84 | 16.00 | 12.28 | 96.4 [94.5, 98.5] | 90.4 | 116.2 | 82.6 | 78.2 |
| w1 | R_0 | 46.11 | 39.27 | 18.79 | 15.20 | 99.9 [97.4, 102.5] | 98.8 | 118.8 | 82.2 | 79.6 |
| w1 | R_1 | 47.07 | 40.39 | 18.29 | 15.80 | 100.0 [97.8, 102.1] | 104.5 | 111.8 | 83.6 | 84.5 |
| w2 | V_0 | 43.66 | 37.34 | 17.14 | 14.76 | 161.4 [114.9, 220.1] | 159.6 | 196.0 | 128.7 | 73.7 |
| w2 | V_1 | 44.32 | 38.70 | 18.45 | 11.22 | 97.9 [93.2, 105.5] | 104.6 | 115.8 | 73.4 | 85.4 |
| w2 | R_0 | 44.68 | 37.96 | 17.89 | 15.35 | 98.7 [96.4, 101.3] | 99.6 | 110.1 | 86.4 | 79.9 |
| w2 | R_1 | 43.75 | 38.10 | 17.36 | 12.68 | 88.5 [86.3, 90.9] | 92.4 | 100.4 | 72.6 | 66.0 |

Push of V over push of R (means of two fits): w1 1.00 [0.97, 1.03], w2 1.39 [1.14, 1.69]. R unscaled already at 90% of V's push or more: {'w1': True, 'w2': False}.

| world | R fit | its own push over the target | c | push after scaling | target | A[N] unscaled | A[N] scaled |
|---|---|---|---|---|---|---|---|
| w1 | R_0 | 1.00 | 1.00 | 99.8 | 99.7 | 3.1 | 3.1 [1.0, 5.7] |
| w1 | R_1 | 1.00 | 1.00 | 99.8 | 99.7 | 3.4 | 2.9 [1.0, 5.2] |
| w2 | R_0 | 0.76 | 1.43 | 126.5 | 129.7 | 5.4 | 4.7 [2.1, 7.8] |
| w2 | R_1 | 0.68 | 1.61 | 126.9 | 129.7 | 6.0 | 6.0 [2.9, 9.6] |

| fit | A[N] of V | V minus the better scaled R |
|---|---|---|
| w1:V_0 | 22.1 | 19.0 [12.8, 25.8] |
| w1:V_1 | 24.2 | 21.1 [15.1, 27.1] |
| w2:V_0 | 19.8 | 13.8 [7.0, 20.6] |
| w2:V_1 | 29.4 | 23.4 [16.9, 29.9] |
