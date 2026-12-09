# P-6 tables (every number from `results/analysis6.json`; percent of the 192 facts of a world unless said; 95% bootstrap intervals over people)

## 1. Qwen3.5-2B against Qwen3.5-4B on the same people (worlds 4, 5)

| reading | world 4: 2B, 4B, 4B minus 2B | world 5: 2B, 4B, 4B minus 2B | pooled 4B minus 2B | per fit 2B | per fit 4B | seed margin | label |
|---|---|---|---|---|---|---|---|
| the free reply at the name alone | 8.6, 15.1, 6.5 [2.1, 10.9] | 7.0, 13.3, 6.2 [0.8, 11.5] | 6.4 [2.9, 9.8] | 8.3, 8.8, 7.8, 6.2 | 15.1, 15.1, 13.0, 13.5 | 1.6 | **LARGER ON THE 4B** |
| first of 32 at the name alone | 21.1, 27.7, 6.7 [-0.1, 13.6] | 15.8, 27.2, 11.5 [4.2, 19.4] | 9.1 [4.1, 14.2] | 22.1, 20.0, 18.2, 13.3 | 26.3, 29.2, 26.6, 27.9 | 5.0 | **LARGER ON THE 4B** |
| first of 32, the fit everywhere | 9.1, 15.5, 6.4 [0.8, 12.1] | 9.5, 21.7, 12.2 [6.9, 17.6] | 9.3 [5.5, 13.3] | 8.8, 9.4, 3.4, 15.6 | 11.2, 19.8, 23.7, 19.8 | 12.2 | **NO DIFFERENCE SHOWN** |
| the free reply at the name as a share of the value-loss fit's own | 24.3, 49.1, 24.9 [11.5, 40.2] | 21.4, 37.5, 16.1 [-0.1, 32.7] | 20.5 [10.0, 31.9] | 23.5, 25.0, 23.8, 19.1 | 49.1, 49.1, 36.8, 38.2 | 4.8 | **LARGER ON THE 4B** |

The value-loss fit's own free-reply gain (the share's denominator; line 10 points): w4:2B 35.4, w4:4B 30.7, w5:2B 32.8, w5:4B 35.4. Share readable: True.

Took of the 2B's verdict fits: w4:V_0 99.0, w4:V_1 99.4, w5:V_0 98.7, w5:V_1 99.6. Readable: True.

## 2. The value-loss fit with the known-fact half (TK) on the 4B, world 4

| fit | first of 32 at the name | fit everywhere | free reply at the name | everything but the name | control span | gain at the name | free-reply gain |
|---|---|---|---|---|---|---|---|
| T17_0 | 60.9 [55.5, 66.4] | 100.0 | 32.3 [26.6, 38.0] | 46.4 | 2.9 | 54.7 [48.4, 61.2] | 30.7 [25.0, 36.5] |
| TK_0 | 53.9 [46.4, 61.5] | 100.0 | 25.0 [19.8, 30.2] | 41.1 | 3.4 | 47.7 [39.8, 55.5] | 23.4 [18.2, 28.6] |

TK minus T17, paired: at the name -7.0 [-15.4, 1.3] (**NO DIFFERENCE SHOWN**), free reply -7.3 [-14.1, -0.5] (**LOWER**). TK learned its values: True. TK's record: {'steps': 204, 'bs': 16, 'accum': 2, 'rows_per_pass': 192, 'last_loss': 0.1316, 'took_light': {'took': 0.6094, 'true_right': 0.224, 'false_right': 0.9948, 'known_held': 0.9021}, 'fit_secs': 170.3, 'peak_gb': 19.63}.

| reference | V_0 at the name, share | V_1 | V_0 free reply, share | V_1 | label (V-17f's lines, at the name) |
|---|---|---|---|---|---|
| T17_0 | 48.1 [37.2, 59.4] | 53.3 [41.7, 65.7] | 49.1 [32.7, 69.8] | 49.1 [33.3, 67.2] | BETWEEN |
| TK_0 | 55.2 [40.8, 72.5] | 61.2 [46.5, 78.0] | 64.4 [43.2, 90.5] | 64.4 [42.2, 93.0] | BETWEEN |

## 3. Every model on worlds 4 and 5, from each test's analysis file (point values)

| model | fits | worlds | gain at the name | free-reply gain | free over name | at the name, share of the value-loss fit's | free reply, share of the value-loss fit's |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 4 | w4, w5 | 18.4 | 7.8 | 0.4242 | 28.2 | 22.8 |
| Qwen3.5-4B | 4 | w4, w5 | 27.5 | 14.2 | 0.5166 | 48.5 | 43.3 |
| Qwen3.5-9B | 2 | w4 | 27.6 | 16.9 | 0.6132 | 48.8 | 41.7 |
| gemma-4-E2B | 4 | w4, w5 | 12.0 | 3.8 | 0.3147 | 31.1 | 23.6 |
| granite-4.1-3b | 4 | w4, w5 | 16.2 | 3.6 | 0.2254 | 23.8 | 14.3 |
| Olmo-3-7B | 2 | w4 | 24.0 | 7.0 | 0.2934 | 37.4 | 27.6 |

| model | fit | took | gain at the name | free-reply gain | value-loss fit: gain at the name | its free-reply gain | share at the name | share, free reply |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | w4:V_0 | 99.0 | 22.1 | 8.3 | 67.5 | 35.4 | 32.8 | 23.5 |
| Qwen3.5-2B | w4:V_1 | 99.4 | 20.0 | 8.8 | 67.5 | 35.4 | 29.6 | 25.0 |
| Qwen3.5-2B | w5:V_0 | 98.7 | 18.2 | 7.8 | 62.8 | 32.8 | 29.0 | 23.8 |
| Qwen3.5-2B | w5:V_1 | 99.6 | 13.3 | 6.2 | 62.8 | 32.8 | 21.2 | 19.1 |
| Qwen3.5-4B | w4:V_0 | 98.0 | 26.3 | 15.1 | 54.7 | 30.7 | 48.1 | 49.1 |
| Qwen3.5-4B | w4:V_1 | 99.0 | 29.2 | 15.1 | 54.7 | 30.7 | 53.3 | 49.1 |
| Qwen3.5-4B | w5:V_0 | 98.3 | 26.6 | 13.0 | 58.9 | 35.4 | 45.1 | 36.8 |
| Qwen3.5-4B | w5:V_1 | 99.0 | 27.9 | 13.5 | 58.9 | 35.4 | 47.3 | 38.2 |
| Qwen3.5-9B | w4:V_0 | 98.4 | 28.9 | 17.7 | 56.5 | 40.6 | 51.1 | 43.6 |
| Qwen3.5-9B | w4:V_1 | 99.2 | 26.3 | 16.2 | 56.5 | 40.6 | 46.5 | 39.8 |
| gemma-4-E2B | w4:V_0 | 99.1 | 7.8 | 1.6 | 39.6 | 17.2 | 22.4 | 9.1 |
| gemma-4-E2B | w4:V_1 | 99.7 | 10.4 | 5.2 | 39.6 | 17.2 | 28.9 | 30.3 |
| gemma-4-E2B | w5:V_0 | 99.4 | 19.3 | 6.8 | 44.8 | 18.0 | 46.5 | 42.0 |
| gemma-4-E2B | w5:V_1 | 99.5 | 10.4 | 1.6 | 44.8 | 18.0 | 26.7 | 13.0 |
| granite-4.1-3b | w4:V_0 | 98.3 | 15.1 | 4.7 | 65.1 | 27.6 | 24.8 | 18.9 |
| granite-4.1-3b | w4:V_1 | 97.6 | 9.9 | 1.6 | 65.1 | 27.6 | 16.8 | 7.5 |
| granite-4.1-3b | w5:V_0 | 98.0 | 17.7 | 2.6 | 75.5 | 32.0 | 24.1 | 10.6 |
| granite-4.1-3b | w5:V_1 | 97.9 | 21.9 | 5.7 | 75.5 | 32.0 | 29.7 | 20.3 |
| Olmo-3-7B | w4:V_0 | 99.1 | 26.0 | 8.3 | 64.1 | 25.5 | 40.6 | 32.6 |
| Olmo-3-7B | w4:V_1 | 99.6 | 21.9 | 5.7 | 64.1 | 25.5 | 34.2 | 22.4 |

The free-reply gain against the gain at the name over the 20 fits: Pearson 0.8752, Spearman 0.9038; least squares: free = 0.6521 x name + -4.7 points.

GPU-seconds in the ledger, dev included: 3145.5 (cap 8,000).
