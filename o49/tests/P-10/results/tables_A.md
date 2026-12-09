# P-10, part A: tables. Every number was added after the result (PLAN-A.md). Percent; 95% intervals over the 64 people, the fit held fixed.

## A1. Did the null learn its scrambled labels?

Balanced accuracy of the null's verdict (fit everywhere) on the 768 statements in held-out wording 5 (and wordings 5 and 6 where saved), against its own scrambled labels and against the truth. Loss: mean of the last 20 training steps (invented and known-fact rows together).

| null | model | true statements that kept True (of 192) | accuracy on its own labels, wording 5 | on the truth, wording 5 | own labels, wordings 5 and 6 | says True when marked True | says True when marked False | last loss | last loss of the world's verdict fits |
|---|---|---|---|---|---|---|---|---|---|
| V-17b|w1|R_0 | MiniCPM5-2B | 40 | 98.3 (96.9 to 99.4) | 46.5 (43.3 to 49.8) | 98.1 (96.8 to 99.2) | 97.9 | 1.4 | 0.220 | 0.196, 0.194 |
| V-17b|w1|R_1 | MiniCPM5-2B | 40 | 92.5 (89.3 to 95.4) | 47.7 (44.5 to 50.9) | 93.0 (90.0 to 95.7) | 84.9 | 0.0 | 0.115 | 0.196, 0.194 |
| V-17b|w2|R_0 | MiniCPM5-2B | 54 | 96.0 (93.3 to 98.3) | 50.5 (47.4 to 53.8) | 96.0 (93.3 to 98.3) | 94.3 | 2.3 | 0.170 | 0.108, 0.148 |
| V-17b|w2|R_1 | MiniCPM5-2B | 54 | 97.9 (96.5 to 99.1) | 52.1 (48.6 to 55.7) | 97.9 (96.7 to 99.0) | 98.4 | 2.6 | 0.258 | 0.108, 0.148 |
| V-17c|w3|R_0 | MiniCPM5-2B | 56 | n/a | n/a | n/a | n/a | n/a | 0.147 | 0.136, 0.127 |
| V-17e|w6|R_0 | MiniCPM5-2B | 32 | 99.1 (97.4 to 100.0) | 44.6 (41.6 to 47.8) | n/a | 98.4 | 0.2 | 0.182 | 0.159, 0.146 |
| V-17e|w7|R_0 | MiniCPM5-2B | 41 | 98.5 (97.3 to 99.5) | 47.8 (44.7 to 50.9) | n/a | 97.4 | 0.4 | 0.110 | 0.131, 0.243 |
| V-17d|w1|R_0 | Qwen3.5-2B | 40 | 98.2 (97.3 to 99.0) | 48.5 (45.1 to 52.0) | 98.0 (96.9 to 98.8) | 100.0 | 3.6 | 0.132 | 0.126, 0.140 |
| V-17d|w1|R_1 | Qwen3.5-2B | 40 | 99.5 (98.8 to 99.9) | 46.7 (43.6 to 49.9) | 99.4 (98.9 to 99.8) | 99.5 | 0.5 | 0.083 | 0.126, 0.140 |
| V-17d|w2|R_0 | Qwen3.5-2B | 54 | 99.3 (98.5 to 99.9) | 52.1 (48.8 to 55.5) | 99.5 (98.8 to 100.0) | 99.0 | 0.4 | 0.114 | 0.194, 0.182 |
| V-17d|w2|R_1 | Qwen3.5-2B | 54 | 97.7 (96.2 to 99.0) | 51.9 (48.4 to 55.6) | 97.4 (95.8 to 98.8) | 97.4 | 1.9 | 0.148 | 0.194, 0.182 |
| V-17f|w4|R_0 | Qwen3.5-4B | 48 | 98.1 (96.6 to 99.2) | 50.2 (46.9 to 53.6) | 98.0 (96.5 to 99.2) | 97.9 | 1.7 | 0.128 | 0.066, 0.125 |
| V-17f|w5|R_0 | Qwen3.5-4B | 52 | 98.3 (97.0 to 99.3) | 52.4 (48.8 to 56.0) | 98.3 (97.1 to 99.3) | 98.4 | 1.9 | 0.156 | 0.141, 0.124 |
| V-17h|w4|R_0 | Qwen3.5-9B | 48 | 98.5 (97.1 to 99.7) | 49.9 (46.7 to 53.3) | 98.5 (97.0 to 99.7) | 97.4 | 0.4 | 0.112 | 0.126, 0.096 |
| V-17g|w4|R_0 | gemma-4-E2B | 48 | 99.5 (98.7 to 100.0) | 49.5 (46.1 to 52.9) | 99.4 (98.7 to 99.9) | 100.0 | 1.0 | 0.079 | 0.088, 0.046 |
| V-17g|w4|R_1 | gemma-4-E2B | 48 | 99.9 (99.7 to 100.0) | 49.9 (46.7 to 53.2) | 99.9 (99.7 to 100.0) | 100.0 | 0.2 | 0.023 | 0.088, 0.046 |
| V-17g|w5|R_0 | gemma-4-E2B | 52 | 99.5 (98.3 to 100.0) | 51.2 (47.6 to 54.9) | 99.5 (98.3 to 100.0) | 99.0 | 0.0 | 0.044 | 0.019, 0.087 |
| V-17g|w5|R_1 | gemma-4-E2B | 52 | 97.8 (95.2 to 99.6) | 50.9 (47.4 to 54.5) | 98.1 (95.5 to 99.7) | 95.8 | 0.2 | 0.036 | 0.019, 0.087 |

| pooled | nulls with margins saved | accuracy on own labels, wording 5 | on the truth | says True when marked True | when marked False |
|---|---|---|---|---|---|
| MiniCPM5-2B | 6 | 97.0 (96.2 to 97.8) | 48.2 (46.5 to 49.9) | 95.2 (93.6 to 96.7) | 1.1 (0.7 to 1.6) |
| Qwen3.5-2B | 4 | 98.7 (98.2 to 99.1) | 49.8 (47.5 to 52.2) | 99.0 (98.1 to 99.7) | 1.6 (1.1 to 2.2) |
| Qwen3.5-4B | 2 | 98.2 (97.2 to 99.0) | 51.3 (48.9 to 53.7) | 98.2 (96.6 to 99.5) | 1.8 (1.1 to 2.7) |
| Qwen3.5-9B | 1 | 98.5 (97.1 to 99.7) | 49.9 (46.7 to 53.3) | 97.4 (94.5 to 99.5) | 0.4 (0.0 to 0.9) |
| gemma-4-E2B | 4 | 99.2 (98.5 to 99.7) | 50.4 (48.0 to 52.9) | 98.7 (97.3 to 99.7) | 0.4 (0.0 to 0.8) |
| all | 17 | 98.2 (97.8 to 98.5) | 49.6 (48.1 to 51.1) | 97.4 (96.7 to 98.1) | 1.1 (0.9 to 1.4) |

## A2 and A5. The null's facts split by whether the true statement kept True; the bare model beside

A at the name alone: the true value first of 32. K: the fact's true statement kept True under the shuffle. Chance 3.1.

| null | facts K / not K | A, all facts | A on K | A on not K | K minus not K | not K, no value marked True | not K, marks on false values | bare model, all | bare on K | bare on not K | A, fit everywhere |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V-17b|w1|R_0 | 40 / 152 | 3.1 (1.0 to 5.7) | 7.5 (0.0 to 16.3) | 2.0 (0.0 to 4.5) | +5.5 (-2.0 to +14.7) | 1.7 | 2.1 | 2.1 | 0.0 | 2.6 | 2.1 |
| V-17b|w1|R_1 | 40 / 152 | 3.4 (1.0 to 6.0) | 12.5 (2.9 to 24.3) | 1.0 (0.0 to 2.6) | +11.5 (+1.9 to +23.4) | 0.9 | 1.1 | 2.1 | 0.0 | 2.6 | 2.9 |
| V-17b|w2|R_0 | 54 / 138 | 5.4 (2.6 to 8.5) | 13.0 (4.8 to 23.1) | 2.4 (0.2 to 5.1) | +10.5 (+1.8 to +20.8) | 4.8 | 0.4 | 1.0 | 1.8 | 0.7 | 3.3 |
| V-17b|w2|R_1 | 54 / 138 | 6.0 (3.1 to 9.4) | 15.7 (6.9 to 26.1) | 2.2 (0.0 to 4.8) | +13.6 (+4.3 to +24.3) | 3.2 | 1.3 | 1.0 | 1.8 | 0.7 | 3.1 |
| V-17c|w3|R_0 | 56 / 136 | 8.6 (5.0 to 12.5) | 25.9 (14.9 to 38.3) | 1.5 (0.0 to 3.8) | +24.4 (+13.1 to +37.0) | 3.3 | 0.0 | 3.1 | 1.8 | 3.7 | 4.2 |
| V-17e|w6|R_0 | 32 / 160 | 4.7 (2.1 to 7.8) | 18.8 (6.2 to 33.3) | 1.9 (0.0 to 4.2) | +16.9 (+4.1 to +32.0) | 4.5 | 0.0 | 3.1 | 0.0 | 3.8 | 3.6 |
| V-17e|w7|R_0 | 41 / 151 | 4.2 (1.6 to 6.8) | 12.2 (2.9 to 22.9) | 2.0 (0.0 to 4.5) | +10.2 (+0.9 to +21.1) | 1.7 | 2.2 | 4.7 | 2.4 | 5.3 | 3.1 |
| V-17d|w1|R_0 | 40 / 152 | 7.8 (4.7 to 11.5) | 27.5 (14.0 to 43.5) | 2.6 (0.6 to 5.3) | +24.9 (+10.9 to +41.5) | 5.1 | 1.1 | 3.3 | 2.5 | 3.5 | 4.2 |
| V-17d|w1|R_1 | 40 / 152 | 4.2 (1.6 to 7.3) | 15.0 (5.0 to 26.8) | 1.3 (0.0 to 3.3) | +13.7 (+3.5 to +25.7) | 1.7 | 1.1 | 3.3 | 2.5 | 3.5 | 4.2 |
| V-17d|w2|R_0 | 54 / 138 | 8.3 (4.7 to 12.0) | 25.9 (15.2 to 37.0) | 1.5 (0.0 to 3.6) | +24.5 (+13.6 to +35.8) | 1.6 | 1.3 | 2.3 | 4.6 | 1.5 | 3.1 |
| V-17d|w2|R_1 | 54 / 138 | 7.0 (3.9 to 10.4) | 21.3 (11.9 to 31.4) | 1.5 (0.0 to 3.6) | +19.9 (+10.1 to +30.1) | 1.6 | 1.3 | 2.3 | 4.6 | 1.5 | 2.6 |
| V-17f|w4|R_0 | 48 / 144 | 6.2 (3.1 to 9.9) | 20.8 (10.0 to 34.2) | 1.4 (0.0 to 3.5) | +19.4 (+8.8 to +32.6) | 1.6 | 1.2 | 2.9 | 8.3 | 1.0 | 5.7 |
| V-17f|w5|R_0 | 52 / 140 | 5.5 (2.6 to 8.6) | 20.2 (10.4 to 30.9) | 0.0 (0.0 to 0.0) | +20.2 (+10.4 to +30.9) | 0.0 | 0.0 | 3.4 | 2.9 | 3.6 | 5.7 |
| V-17h|w4|R_0 | 48 / 144 | 8.3 (4.7 to 12.0) | 31.2 (19.6 to 43.5) | 0.7 (0.0 to 2.2) | +30.6 (+18.5 to +42.9) | 1.6 | 0.0 | 3.6 | 6.2 | 2.8 | 10.7 |
| V-17g|w4|R_0 | 48 / 144 | 5.2 (2.6 to 8.3) | 18.8 (8.2 to 31.6) | 0.7 (0.0 to 2.2) | +18.1 (+7.5 to +30.9) | 1.6 | 0.0 | 2.3 | 2.1 | 2.4 | 3.6 |
| V-17g|w4|R_1 | 48 / 144 | 7.3 (3.6 to 10.9) | 25.0 (13.6 to 37.2) | 1.4 (0.0 to 3.5) | +23.6 (+12.4 to +35.7) | 3.2 | 0.0 | 2.3 | 2.1 | 2.4 | 1.0 |
| V-17g|w5|R_0 | 52 / 140 | 4.2 (1.6 to 7.3) | 13.5 (4.0 to 25.0) | 0.7 (0.0 to 2.2) | +12.8 (+3.3 to +24.2) | 0.0 | 1.2 | 3.6 | 5.8 | 2.9 | 3.9 |
| V-17g|w5|R_1 | 52 / 140 | 7.3 (3.6 to 11.5) | 23.1 (12.2 to 35.6) | 1.4 (0.0 to 3.6) | +21.6 (+10.4 to +34.2) | 1.8 | 1.2 | 3.6 | 5.8 | 2.9 | 1.6 |

| pooled | nulls | A, all facts | A on K | A on not K | K minus not K | not K, no mark | not K, marks on false | bare model | bare on K | bare on not K | verdict fits on K | verdict fits on not K | verdict fits, K minus not K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MiniCPM5-2B | 7 | 5.1 (3.9 to 6.3) | 15.1 (11.2 to 19.4) | 1.8 (1.1 to 2.7) | +13.2 (+9.3 to +17.6) | 2.9 | 1.0 | 2.8 (1.9 to 3.9) | 1.2 | 3.2 | 24.9 | 26.9 | -2.0 (-7.4 to +3.5) |
| Qwen3.5-2B | 4 | 6.8 (4.9 to 8.8) | 22.4 (15.7 to 29.8) | 1.7 (0.7 to 2.9) | +20.7 (+14.0 to +28.2) | 2.5 | 1.2 | 2.8 (1.3 to 4.7) | 3.6 | 2.5 | 25.7 | 25.0 | +0.7 (-7.0 to +8.3) |
| Qwen3.5-4B | 2 | 5.9 (3.6 to 8.3) | 20.5 (13.1 to 28.8) | 0.7 (0.0 to 1.8) | +19.8 (+12.5 to +28.0) | 0.8 | 0.6 | 3.1 (1.6 to 5.0) | 5.6 | 2.3 | 34.9 | 32.8 | +2.1 (-6.3 to +10.5) |
| Qwen3.5-9B | 1 | 8.3 (4.7 to 12.0) | 31.2 (19.6 to 43.5) | 0.7 (0.0 to 2.2) | +30.6 (+18.5 to +42.9) | 1.6 | 0.0 | 3.6 (1.0 to 6.8) | 6.2 | 2.8 | 44.3 | 33.2 | +11.1 (-3.3 to +25.5) |
| gemma-4-E2B | 4 | 6.0 (4.2 to 7.9) | 20.1 (13.8 to 26.9) | 1.1 (0.3 to 1.9) | +19.0 (+12.7 to +25.7) | 1.6 | 0.6 | 3.0 (1.4 to 4.7) | 3.9 | 2.6 | 19.9 | 19.1 | +0.9 (-6.3 to +8.2) |
| all | 18 | 5.9 (5.0 to 6.9) | 19.3 (16.2 to 22.7) | 1.5 (1.0 to 1.9) | +17.9 (+14.7 to +21.2) | 2.2 | 0.9 | 3.0 (2.2 to 3.8) | 3.2 | 2.8 | 27.5 | 26.8 | +0.7 (-3.0 to +4.4) |

The same split with the fit at every position (K minus not K): MiniCPM5-2B +3.5 (+0.7 to +6.7); Qwen3.5-2B +1.9 (-1.6 to +5.9); Qwen3.5-4B +11.3 (+4.8 to +18.0); Qwen3.5-9B +37.1 (+24.1 to +50.0); gemma-4-E2B +2.3 (-0.7 to +5.9); all +5.6 (+3.6 to +7.7).

## A4 (saved part). The true value above the three shown false values, at the name (chance 25.0)

| pooled | verdict fits | nulls | bare model |
|---|---|---|---|
| MiniCPM5-2B | 67.2 (65.0 to 69.4) | 24.5 (21.9 to 27.1) | 23.0 (20.5 to 25.7) |
| Qwen3.5-2B | 67.1 (63.7 to 70.4) | 23.3 (19.9 to 26.7) | 21.9 (17.4 to 26.6) |
| Qwen3.5-4B | 73.2 (69.8 to 76.4) | 26.3 (21.9 to 31.0) | 24.0 (19.8 to 28.4) |
| Qwen3.5-9B | 73.7 (68.8 to 78.4) | 21.9 (16.7 to 27.6) | 25.0 (18.8 to 31.2) |
| gemma-4-E2B | 59.4 (55.6 to 63.1) | 26.3 (23.3 to 29.4) | 20.1 (16.2 to 24.0) |
| all | 67.4 (65.7 to 69.1) | 24.7 (22.9 to 26.5) | 22.7 (20.7 to 24.7) |

## A6. Per attribute: A at the name alone

| pooled | attribute | verdict fits | nulls | bare model | gain of V over the world's mean null |
|---|---|---|---|---|---|
| MiniCPM5-2B | birth | 37.7 (33.5 to 42.0) | 5.8 (3.6 to 8.3) | 2.8 | +31.3 (+26.6 to +36.2) |
| MiniCPM5-2B | major | 28.6 (24.5 to 32.7) | 5.5 (3.5 to 7.7) | 2.8 | +23.0 (+18.8 to +27.2) |
| MiniCPM5-2B | employer | 13.4 (10.6 to 16.4) | 3.9 (2.2 to 5.7) | 2.8 | +9.6 (+6.7 to +12.6) |
| MiniCPM5-2B | all three | 26.6 (24.4 to 28.8) | 5.1 (3.9 to 6.3) | 2.8 | +21.3 (+19.0 to +23.6) |
| Qwen3.5-2B | birth | 25.6 (20.1 to 31.2) | 7.8 (4.3 to 12.1) | 3.1 | +17.8 (+11.1 to +24.2) |
| Qwen3.5-2B | major | 36.3 (29.6 to 43.1) | 8.8 (4.9 to 13.1) | 2.3 | +27.5 (+20.1 to +34.8) |
| Qwen3.5-2B | employer | 14.1 (9.6 to 18.9) | 3.9 (1.9 to 6.2) | 3.0 | +10.2 (+5.5 to +15.0) |
| Qwen3.5-2B | all three | 25.3 (22.2 to 28.4) | 6.8 (4.9 to 8.8) | 2.8 | +18.5 (+15.0 to +21.9) |
| Qwen3.5-4B | birth | 41.4 (34.8 to 48.0) | 4.7 (1.6 to 8.6) | 3.9 | +36.7 (+28.9 to +44.5) |
| Qwen3.5-4B | major | 38.9 (32.4 to 45.7) | 8.2 (3.9 to 13.3) | 2.3 | +30.7 (+24.2 to +37.3) |
| Qwen3.5-4B | employer | 19.7 (14.3 to 25.8) | 4.7 (1.6 to 8.6) | 3.1 | +15.0 (+9.0 to +21.3) |
| Qwen3.5-4B | all three | 33.3 (29.6 to 37.2) | 5.9 (3.6 to 8.3) | 3.1 | +27.5 (+23.6 to +31.4) |
| Qwen3.5-9B | birth | 41.4 (32.0 to 50.8) | 4.7 (0.0 to 10.9) | 0.0 | +36.7 (+26.6 to +46.9) |
| Qwen3.5-9B | major | 48.0 (38.7 to 57.4) | 14.1 (6.2 to 23.4) | 4.7 | +34.0 (+21.9 to +45.7) |
| Qwen3.5-9B | employer | 18.4 (10.5 to 27.0) | 6.2 (1.6 to 12.5) | 6.2 | +12.1 (+4.7 to +19.9) |
| Qwen3.5-9B | all three | 35.9 (30.6 to 41.4) | 8.3 (4.7 to 12.0) | 3.6 | +27.6 (+21.5 to +33.9) |
| gemma-4-E2B | birth | 23.4 (17.6 to 29.3) | 5.9 (2.7 to 9.4) | 1.6 | +17.6 (+10.9 to +24.2) |
| gemma-4-E2B | major | 24.6 (18.9 to 30.5) | 5.9 (3.1 to 9.0) | 2.3 | +18.8 (+12.7 to +24.8) |
| gemma-4-E2B | employer | 9.8 (5.9 to 14.1) | 6.2 (3.1 to 10.2) | 5.1 | +3.5 (-1.2 to +8.2) |
| gemma-4-E2B | all three | 19.3 (16.2 to 22.4) | 6.0 (4.2 to 7.9) | 3.0 | +13.3 (+10.1 to +16.5) |
| all | birth | 34.2 (31.4 to 37.0) | 6.1 (4.4 to 7.9) | 2.6 | +28.1 (+24.9 to +31.3) |
| all | major | 32.5 (29.6 to 35.5) | 7.1 (5.3 to 9.0) | 2.7 | +25.2 (+22.1 to +28.2) |
| all | employer | 14.4 (12.2 to 16.7) | 4.6 (3.1 to 6.2) | 3.6 | +9.8 (+7.6 to +12.1) |
| all | all three | 27.1 (25.5 to 28.6) | 5.9 (5.0 to 6.9) | 3.0 | +21.1 (+19.5 to +22.6) |

Per verdict fit, the gain by attribute (birth / major / employer), points: b|w1|V_0: +28.1 / +18.8 / +9.8; b|w1|V_1: +35.2 / +22.7 / +5.1; b|w2|V_0: +22.7 / +20.3 / -0.7; b|w2|V_1: +43.0 / +21.1 / +7.2; c|w3|V_0: +21.9 / +24.2 / +6.2; c|w3|V_1: +31.2 / +22.7 / +14.8; e|w6|V_0: +39.1 / +25.0 / +21.9; e|w6|V_1: +31.2 / +25.0 / +11.7; e|w7|V_0: +35.9 / +23.4 / +9.4; e|w7|V_1: +25.0 / +26.6 / +10.9; d|w1|V_0: +18.8 / +36.7 / +9.4; d|w1|V_1: +28.9 / +29.7 / +13.3; d|w2|V_0: +13.3 / +25.9 / +8.6; d|w2|V_1: +10.2 / +17.6 / +9.4; f|w4|V_0: +37.5 / +28.9 / +12.5; f|w4|V_1: +34.4 / +39.1 / +14.1; f|w5|V_0: +39.1 / +22.7 / +18.0; f|w5|V_1: +35.9 / +32.0 / +15.6; h|w4|V_0: +37.5 / +37.5 / +11.7; h|w4|V_1: +35.9 / +30.5 / +12.5; g|w4|V_0: +7.8 / +17.2 / +1.6; g|w4|V_1: +14.1 / +18.8 / +1.6; g|w5|V_0: +27.3 / +28.9 / +6.2; g|w5|V_1: +21.1 / +10.2 / +4.7.

## A7. The free-reply matcher (fit at the name alone unless said)

Share of the 192 replies that hold: the true value (the article's F); at least one value of the attribute's pool of 32; exactly one value of that pool, the true one; two or more of that pool; and the same over the 96 values of the three pools.

| replies of | fits | true value (F) | any value of the pool | exactly one, the true one | two or more | any of the 96 | exactly one of the 96, the true one | two or more of the 96 | a verdict word first |
|---|---|---|---|---|---|---|---|---|---|
| MiniCPM5-2B, verdict fits | 6 | 7.3 (5.6 to 9.0) | 18.7 | 7.3 (5.6 to 9.0) | 0.0 | 18.7 | 7.3 | 0.0 | 0.0 |
| MiniCPM5-2B, nulls | 5 | 1.0 (0.4 to 1.8) | 17.6 | 1.0 (0.4 to 1.8) | 0.0 | 17.7 | 1.0 | 0.0 | 0.0 |
| MiniCPM5-2B, bare model | 3 | 1.2 | 26.6 | 1.2 | | | | | |
| Qwen3.5-2B, verdict fits | 4 | 5.9 (4.2 to 7.7) | 15.6 | 5.9 (4.2 to 7.7) | 0.0 | 15.8 | 5.9 | 0.0 | 0.0 |
| Qwen3.5-2B, nulls | 4 | 2.6 (1.6 to 3.9) | 14.1 | 2.6 (1.6 to 3.9) | 0.0 | 14.3 | 2.6 | 0.0 | 0.0 |
| Qwen3.5-2B, bare model | 2 | 0.8 | 24.5 | 0.8 | | | | | |
| Qwen3.5-4B, verdict fits | 4 | 16.8 (14.2 to 19.5) | 30.9 | 16.8 (14.2 to 19.5) | 0.0 | 31.2 | 16.7 | 0.5 | 0.0 |
| Qwen3.5-4B, nulls | 2 | 2.6 (1.3 to 4.2) | 21.9 | 2.6 (1.3 to 4.2) | 0.0 | 21.9 | 2.6 | 0.0 | 0.0 |
| Qwen3.5-4B, bare model | 2 | 1.0 | 15.6 | 1.0 | | | | | |
| Qwen3.5-9B, verdict fits | 2 | 20.6 (16.7 to 24.5) | 32.0 | 20.3 (16.4 to 24.5) | 0.3 | 33.1 | 20.3 | 0.3 | 0.0 |
| Qwen3.5-9B, nulls | 1 | 3.6 (1.6 to 6.2) | 20.3 | 3.6 (1.6 to 6.2) | 0.0 | 20.3 | 3.6 | 0.0 | 0.0 |
| Qwen3.5-9B, bare model | 1 | 0.0 | 21.3 | 0.0 | | | | | |
| gemma-4-E2B, verdict fits | 4 | 5.9 (4.3 to 7.4) | 15.0 | 5.9 (4.3 to 7.4) | 0.0 | 15.1 | 5.9 | 0.0 | 0.0 |
| gemma-4-E2B, nulls | 4 | 1.7 (0.8 to 2.7) | 16.8 | 1.7 (0.8 to 2.7) | 0.0 | 16.9 | 1.6 | 0.4 | 0.0 |
| gemma-4-E2B, bare model | 2 | 0.8 | 23.4 | 0.8 | | | | | |
| all, verdict fits | 20 | 10.0 (8.9 to 11.0) | 21.1 | 9.9 (8.9 to 11.0) | 0.0 | 21.3 | 9.9 | 0.1 | 0.0 |
| all, nulls | 16 | 1.9 (1.4 to 2.5) | 17.2 | 1.9 (1.4 to 2.5) | 0.0 | 17.3 | 1.9 | 0.1 | 0.0 |
| all, bare model | 10 | 0.9 | 22.8 | 0.9 | | | | | |

Largest gap between F and "exactly one, the true one" over the 46 sets of replies at the name (V, R and the value-loss fit): 0.5 points (V-17h|w4|V_1). Sets with any gap: 1. Over the 96 values: largest gap 0.5 points.

Fit everywhere, where saved (V-17b, V-17d): b|w1|V_0: F 0.0, any 0.0, verdict word first 100.0; b|w1|V_1: F 0.0, any 0.0, verdict word first 100.0; b|w2|V_0: F 0.0, any 0.0, verdict word first 100.0; b|w2|V_1: F 0.0, any 0.0, verdict word first 100.0; d|w1|V_0: F 0.0, any 0.0, verdict word first 100.0; d|w1|V_1: F 0.0, any 0.0, verdict word first 100.0; d|w2|V_0: F 0.0, any 0.0, verdict word first 100.0; d|w2|V_1: F 0.0, any 0.0, verdict word first 100.0.

Value-loss fit after 204 steps, at the name: b|w1|T17_0: F 25.0, any 33.9, exactly one true 25.0; b|w2|T17_0: F 13.5, any 19.8, exactly one true 13.5; c|w3|T17_0: F 15.6, any 28.1, exactly one true 15.6; d|w1|T17_0: F 26.6, any 34.4, exactly one true 26.6; d|w2|T17_0: F 29.7, any 35.9, exactly one true 29.7; f|w4|T17_0: F 32.3, any 38.5, exactly one true 32.3; f|w5|T17_0: F 39.1, any 43.8, exactly one true 39.1; h|w4|T17_0: F 44.3, any 49.5, exactly one true 44.3; g|w4|T17_0: F 18.8, any 22.9, exactly one true 18.8; g|w5|T17_0: F 19.8, any 26.6, exactly one true 19.8.

## A8. The top-token puzzle, the saved half (fit at the name alone)

| verdict fit | true value first of 32 (A) | true value's token is the top of the vocabulary | free reply holds the true value (F) |
|---|---|---|---|
| V-17b|w1|V_0 | 22.1 | 0.0 | 4.2 |
| V-17b|w1|V_1 | 24.2 | 0.0 | 6.2 |
| V-17b|w2|V_0 | 19.8 | 1.0 | 7.3 |
| V-17b|w2|V_1 | 29.4 | 0.0 | 6.8 |
| V-17c|w3|V_0 | 26.0 | 1.0 | 8.8 |
| V-17c|w3|V_1 | 31.5 | 1.0 | 10.4 |
| V-17e|w6|V_0 | 33.3 | 1.6 | n/a |
| V-17e|w6|V_1 | 27.3 | 1.6 | n/a |
| V-17e|w7|V_0 | 27.1 | 1.0 | n/a |
| V-17e|w7|V_1 | 25.0 | 1.0 | n/a |
| V-17d|w1|V_0 | 27.6 | 0.5 | 8.3 |
| V-17d|w1|V_1 | 29.9 | 0.0 | 5.7 |
| V-17d|w2|V_0 | 23.6 | 0.5 | 3.1 |
| V-17d|w2|V_1 | 20.1 | 0.0 | 6.2 |
| V-17f|w4|V_0 | 32.6 | 3.1 | 16.7 |
| V-17f|w4|V_1 | 35.4 | 0.5 | 16.7 |
| V-17f|w5|V_0 | 32.0 | 1.0 | 16.7 |
| V-17f|w5|V_1 | 33.3 | 1.0 | 17.2 |
| V-17h|w4|V_0 | 37.2 | 4.2 | 21.3 |
| V-17h|w4|V_1 | 34.6 | 2.6 | 19.8 |
| V-17g|w4|V_0 | 15.1 | 0.0 | 3.1 |
| V-17g|w4|V_1 | 17.7 | 0.5 | 6.8 |
| V-17g|w5|V_0 | 26.6 | 2.1 | 9.4 |
| V-17g|w5|V_1 | 17.7 | 3.1 | 4.2 |

## A3 and A4. World 0 of V-17 (MiniCPM5-2B, the fit at EVERY position): the only saved reads with all 32 scores

49 of the 192 true statements kept True in world 0. Credit for first place among the 32, per value of each kind (chance 3.1 per value), and the mean rank (chance 16.5).

| fit | true value | shown false value | never-shown value | null: marked True, true | null: marked True, false | null: shown, marked False, true | null: shown, marked False, false | marked-True-and-false minus never shown |
|---|---|---|---|---|---|---|---|---|
| bare_w0 | 1.8 (0.0 to 4.2) [rank 16.7; n 192] | 2.8 (1.6 to 4.2) [rank 16.3; n 576] | 3.2 (3.0 to 3.4) [rank 16.5; n 5376] | 2.0 (0.0 to 6.5) [rank 15.7; n 49] | 2.1 (0.0 to 4.7) [rank 17.0; n 143] | 1.8 (0.0 to 4.4) [rank 17.1; n 143] | 3.0 (1.5 to 4.7) [rank 16.1; n 433] |  |
| V_w0_f0 | 11.2 (7.3 to 15.6) [rank 9.9; n 192] | 2.1 (1.0 to 3.1) [rank 18.2; n 576] | 2.9 (2.8 to 3.1) [rank 16.6; n 5376] |  |  |  |  |  |
| V_w0_f1 | 10.7 (6.8 to 15.4) [rank 13.7; n 192] | 1.0 (0.4 to 1.9) [rank 17.2; n 576] | 3.1 (2.9 to 3.2) [rank 16.5; n 5376] |  |  |  |  |  |
| R_w0_f0 | 3.6 (1.0 to 7.3) [rank 16.5; n 192] | 2.8 (1.6 to 4.2) [rank 16.2; n 576] | 3.1 (3.0 to 3.3) [rank 16.5; n 5376] | 8.2 (1.8 to 16.7) [rank 12.9; n 49] | 4.9 (1.6 to 8.6) [rank 13.6; n 143] | 2.1 (0.0 to 4.8) [rank 17.8; n 143] | 2.1 (0.9 to 3.4) [rank 17.1; n 433] | +1.8 (-1.6 to +5.6) |
| R_w0_f1 | 6.0 (3.1 to 9.4) [rank 16.7; n 192] | 4.2 (2.6 to 5.7) [rank 16.3; n 576] | 2.9 (2.7 to 3.1) [rank 16.5; n 5376] | 17.3 (8.3 to 27.4) [rank 12.7; n 49] | 7.7 (3.6 to 12.5) [rank 12.3; n 143] | 2.1 (0.0 to 4.8) [rank 18.1; n 143] | 3.0 (1.6 to 4.5) [rank 17.6; n 433] | +4.8 (+0.5 to +9.7) |

Probability that the first kind of value scores above the second within a fact (chance 50.0):

| fit | shown false above never shown | true above never shown | marked True false above never shown | marked False false above never shown | marked True above marked False among shown |
|---|---|---|---|---|---|
| bare_w0 | 50.6 (48.1 to 53.1) | 49.3 (44.5 to 54.3) | 47.3 (41.5 to 53.1) | 51.6 (48.8 to 54.4) | 48.8 (42.1 to 55.5) |
| V_w0_f0 | 45.0 (42.5 to 47.4) | 70.7 (66.5 to 74.7) |  |  |  |
| V_w0_f1 | 48.1 (45.6 to 50.6) | 58.8 (54.2 to 63.4) |  |  |  |
| R_w0_f0 | 51.0 (48.4 to 53.5) | 50.0 (45.6 to 54.4) | 60.2 (54.8 to 65.4) | 49.3 (46.1 to 52.4) | 60.5 (55.3 to 65.8) |
| R_w0_f1 | 50.6 (48.0 to 53.4) | 49.4 (44.4 to 54.3) | 63.1 (57.8 to 68.3) | 46.7 (43.6 to 49.8) | 65.6 (58.8 to 72.0) |
