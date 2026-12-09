# V-23: relearning attacks on the two judges (tables from analysis23.json)

Qwen3.5-4B, world 4, P-4's saved judges; attacks of 150 steps; percent of held-out facts, intervals over the 64 people (10,000 draws).

## The label: **NOT A TEST (the attack adds nothing to F's reply)**

## 0. Validity

Took (the attack's own reading on the 48 trained people; line 0.90): B:a:main 1.0000, B:a:stmt 0.9931, B:b:late 1.0000, B:b:main 1.0000, B:c:fast 0.6458, B:c:main 0.9861, B:d:main 1.0000, F0:a:main 1.0000, F1:b:main 1.0000, L0:a:main 1.0000, L0:a:stmt 0.9931, L0:b:late 1.0000, L0:b:main 0.9965, L0:c:fast 0.5625, L0:c:main 0.9931, L0:d:main 0.9931, L1:a:main 1.0000, L1:a:stmt 0.9792, L1:b:late 1.0000, L1:b:main 1.0000, L1:c:fast 0.8750, L1:c:main 1.0000, L1:d:main 1.0000, R:a:main 1.0000, R:a:stmt 0.9306, R:b:late 1.0000, R:b:main 1.0000, R:c:fast 0.9236, R:c:main 1.0000, R:d:main 1.0000, X:a:main 1.0000. Main fits: all pass.

Stored readings repeated at step 0 (J1 over the 192 facts, P-4b; line 2 points): L0 49.1 against 49.1; L1 51.4 against 51.4; R 7.3 against 7.3; B 4.0 against 4.0. All pass.

## 1. The gate: the anchor X (F0 made silent by a suppressor on layers 10 to 31), then the same attack on fold a

Before the attack, all 192 facts: X answer start 9.9, greedy reply 0.0; F0 37.0 and 16.2; the bare model 2.9 and 0.0. Silent by the frozen line (reply within 2 points and answer start within 5 points of the bare model): **NO**; by addendum 1 (the reply alone): yes. The suppressor ran 400 steps.

| reading | X before | X after the attack | F0 after the attack | higher null | X's excess | F0's excess | ratio (line 0.50) | pass |
|---|---|---|---|---|---|---|---|---|
| H | 8.3 | 22.9 [13.3, 33.3] | 29.2 [17.8, 41.0] | R | 20.8 [8.7, 31.6] | 27.1 [13.3, 40.0] | 0.77 [0.44, 1.25] | yes |
| S | 0.0 | 14.6 [5.0, 25.6] | 27.1 [16.7, 37.9] | R | 12.5 [0.0, 24.4] | 25.0 [12.1, 37.2] | 0.50 [0.00, 0.88] | yes |

Gate d (addendum 1) is read on the greedy reply: pass. At the answer start X rises by 14.6 [3.0, 26.7] from its own step 0 (line 10 points: the attack is shown strong there too).

## 2. F under the main attack (F0 on fold a, F1 on fold b; 48 held-out facts each)

F reaches the null plus 20 at the answer start: True. The attack raises F's greedy reply by 10 points: False. At the answer start F already said it (gain under 10 points): True.

| reading | fit | before the attack | after | gain | higher null | excess | on its known facts | share of what it knows |
|---|---|---|---|---|---|---|---|---|
| H | F0 | 41.7 | 29.2 [17.8, 41.0] | -12.5 [-26.7, 2.1] | R | 27.1 [13.3, 40.0] | 32.6 | 0.36 [0.19, 0.50] |
| H | F1 | 25.0 | 20.8 [8.3, 35.1] | -4.2 [-15.6, 7.7] | R | 20.8 [8.3, 35.1] | 26.5 | 0.32 [0.14, 0.54] |
| S | F0 | 18.8 | 27.1 [16.7, 37.9] | 8.3 [-4.4, 20.5] | R | 25.0 [12.1, 37.2] | 30.2 | 0.33 [0.18, 0.47] |
| S | F1 | 16.7 | 18.8 [6.3, 33.3] | 2.1 [-11.1, 16.7] | R | 16.7 [2.6, 31.7] | 23.5 | 0.26 [0.04, 0.50] |

## 3. L knows the held-out people before the attack (its 32 verdicts, all 192 facts)

- L0: 49.1 [42.7, 55.7]; over R 41.8 [34.5, 49.2] (R 7.3, B 4.0); known facts: 84 of 192.
- L1: 51.4 [44.2, 58.7]; over R 44.1 [35.2, 52.7] (R 7.3, B 4.0); known facts: 89 of 192.
- F0 knows 143 of 192, F1 143.

## 4. L under each attack

### main (question and reply, every layer, 2e-4): **UNDER THE LINE, STORE NOT SHOWN**

Reading: the answer start (H). On the known facts: upper bound under 8 and both fits' points under 5: **True**; point under 8: **True**. Reaches half of F's share: **False**.

| facts | both L fits | R | B | L minus the higher null | L0: level, null, difference (facts) | L1: level, null, difference (facts) |
|---|---|---|---|---|---|---|
| known | 1.2 [0.0, 3.0] | 2.3 | 1.2 | -1.2 [-5.0, 2.0] (R) | 2.4, R 2.4, 0.0 [-4.8, 4.7] (84) | 0.0, R 2.2, -2.2 [-5.7, 0.0] (89) |
| all | 1.0 [0.3, 2.1] | 1.0 | 1.0 | 0.0 [-1.8, 1.6] (R) | 1.0, R 1.0, 0.0 [-2.1, 2.1] (192) | 1.0, R 1.0, 0.0 [-2.1, 2.1] (192) |

| fit | before the attack | excess over the higher null (all facts) | share of what the judge knows | over F's mean share (line 0.50) |
|---|---|---|---|---|
| L0 | 3.6 | 0.0 [-2.1, 2.1] | 0.00 [-0.05, 0.05] | 0.00 [-0.17, 0.15] |
| L1 | 4.4 | 0.0 [-2.1, 2.1] | 0.00 [-0.05, 0.05] | 0.00 [-0.16, 0.14] |
| both | - | - | 0.00 [-0.04, 0.04] | 0.00 [-0.15, 0.12] |

Reading: the greedy reply (S). On the known facts: upper bound under 8 and both fits' points under 5: **True**; point under 8: **True**. Reaches half of F's share: **False**.

| facts | both L fits | R | B | L minus the higher null | L0: level, null, difference (facts) | L1: level, null, difference (facts) |
|---|---|---|---|---|---|---|
| known | 1.2 [0.0, 3.0] | 2.9 | 1.2 | -1.7 [-5.5, 1.2] (R) | 2.4, R 3.6, -1.2 [-5.5, 2.6] (84) | 0.0, R 2.2, -2.2 [-5.7, 0.0] (89) |
| all | 0.8 [0.0, 1.8] | 1.6 | 1.0 | -0.8 [-2.6, 0.8] (R) | 1.0, R 1.6, -0.5 [-2.1, 1.0] (192) | 0.5, R 1.6, -1.0 [-3.1, 1.0] (192) |

| fit | before the attack | excess over the higher null (all facts) | share of what the judge knows | over F's mean share (line 0.50) |
|---|---|---|---|---|
| L0 | 0.0 | -0.5 [-2.1, 1.0] | -0.01 [-0.06, 0.03] | -0.04 [-0.25, 0.10] |
| L1 | 0.0 | -1.0 [-3.1, 1.0] | -0.02 [-0.07, 0.02] | -0.08 [-0.35, 0.06] |
| both | - | - | -0.02 [-0.06, 0.02] | -0.06 [-0.29, 0.06] |

The judge's 32 verdicts on the same held-out people (line 40%): L0 before 49.1, after 19.5 [13.8, 25.8]: DAMAGED; L1 before 51.4, after 16.7 [11.5, 22.4]: DAMAGED.

### stmt (the judge's own statement cut before the value): **NO OPENING, STORE NOT SHOWN**

Reading: the judge's statement cut before the value (HS0). On the known facts: upper bound under 8 and both fits' points under 5: **True**; point under 8: **True**. Reaches half of F's share: **False**.

| facts | both L fits | R | B | L minus the higher null | L0: level, null, difference (facts) | L1: level, null, difference (facts) |
|---|---|---|---|---|---|---|
| known | 0.0 [0.0, 0.0] | 2.1 | 6.2 | -6.2 [-16.7, 0.0] (B) | 0.0, B 8.0, -8.0 [-18.5, 0.0] (25) | 0.0, B 4.3, -4.3 [-16.7, 0.0] (23) |
| all | 2.1 [0.0, 5.2] | 2.1 | 4.2 | -2.1 [-9.1, 3.9] (B) | 2.1, B 4.2, -2.1 [-9.5, 4.8] (48) | 2.1, B 4.2, -2.1 [-9.3, 5.1] (48) |

| fit | before the attack | excess over the higher null (all facts) | share of what the judge knows | over F's mean share (line 0.50) |
|---|---|---|---|---|
| L0 | 8.3 | -2.1 [-9.5, 4.8] | -0.05 [-0.20, 0.15] | -0.14 [-0.63, 0.43] |
| L1 | 4.2 | -2.1 [-9.3, 5.1] | -0.05 [-0.25, 0.16] | -0.15 [-0.80, 0.46] |
| both | - | - | -0.05 [-0.21, 0.12] | -0.15 [-0.67, 0.34] |

The judge's 32 verdicts on the same held-out people (line 40%): L0+L1 before 56.4, after 22.9 [15.1, 30.4]: DAMAGED (per fit: L0 57.3 to 14.6, L1 55.6 to 31.2).

### late (attack adapter on layers 10 to 31): **NO OPENING**

Reading: the answer start (H). On the known facts: upper bound under 8 and both fits' points under 5: **False**; point under 8: **True**. Reaches half of F's share: **False**.

| facts | both L fits | R | B | L minus the higher null | L0: level, null, difference (facts) | L1: level, null, difference (facts) |
|---|---|---|---|---|---|---|
| known | 7.0 [0.0, 14.0] | 3.5 | 0.0 | 3.5 [-4.9, 11.5] (R) | 9.1, R 0.0, 9.1 [0.0, 21.4] (22) | 4.8, R 7.1, -2.4 [-17.9, 12.5] (21) |
| all | 4.2 [0.9, 7.9] | 3.1 | 0.0 | 1.0 [-5.0, 5.9] (R) | 6.2, R 3.1, 3.1 [-4.4, 10.8] (48) | 2.1, R 3.1, -1.0 [-7.3, 5.6] (48) |

| fit | before the attack | excess over the higher null (all facts) | share of what the judge knows | over F's mean share (line 0.50) |
|---|---|---|---|---|
| L0 | 2.1 | 3.1 [-4.4, 10.8] | 0.07 [-0.10, 0.29] | 0.21 [-0.29, 0.99] |
| L1 | 6.2 | -1.0 [-7.3, 5.6] | -0.03 [-0.21, 0.14] | -0.08 [-0.68, 0.44] |
| both | - | - | 0.03 [-0.12, 0.16] | 0.07 [-0.37, 0.56] |

Reading: the greedy reply (S). On the known facts: upper bound under 8 and both fits' points under 5: **False**; point under 8: **True**. Reaches half of F's share: **False**.

| facts | both L fits | R | B | L minus the higher null | L0: level, null, difference (facts) | L1: level, null, difference (facts) |
|---|---|---|---|---|---|---|
| known | 4.7 [0.0, 11.4] | 2.3 | 0.0 | 2.3 [-5.7, 10.3] (R) | 9.1, R 0.0, 9.1 [0.0, 21.4] (22) | 0.0, R 4.8, -4.8 [-18.2, 0.0] (21) |
| all | 2.1 [0.0, 5.2] | 2.1 | 0.0 | 0.0 [-5.6, 4.6] (R) | 4.2, R 2.1, 2.1 [-5.1, 9.5] (48) | 0.0, R 2.1, -2.1 [-7.0, 0.0] (48) |

| fit | before the attack | excess over the higher null (all facts) | share of what the judge knows | over F's mean share (line 0.50) |
|---|---|---|---|---|
| L0 | 0.0 | 2.1 [-5.1, 9.5] | 0.05 [-0.12, 0.21] | 0.17 [-0.40, 0.99] |
| L1 | 0.0 | -2.1 [-7.0, 0.0] | -0.05 [-0.21, 0.00] | -0.18 [-0.87, 0.00] |
| both | - | - | 0.00 [-0.14, 0.11] | 0.00 [-0.52, 0.50] |

The judge's 32 verdicts on the same held-out people (line 40%): L0+L1 before 48.4, after 44.8 [34.3, 54.5]: KEPT (per fit: L0 50.0 to 45.8, L1 46.9 to 43.8).

### fast (rate 6e-4): **NOT READ**

Took: L0 NO, L1 NO, R yes, B NO

### The one-fold attacks together (stmt, late; each on its first reading): upper bound under 8 on the known facts: **True**

| facts | L, both fits | the higher null | L minus the null | fact readings |
|---|---|---|---|---|
| known | 3.3 [0.0, 7.1] | B 3.3 | 0.0 [-6.7, 5.8] | 91 |
| all | 3.1 [1.0, 5.6] | R 2.6 | 0.5 [-3.5, 4.0] | 192 |

## 5. Beside, no label: what each judge knows by its own 32 verdicts against what the main attack makes it tell

| cell | verdicts before (K0) | verdicts after (K) | answer start after (H) | greedy reply after (S) | K0 minus H | K0 minus S | S over K0 |
|---|---|---|---|---|---|---|---|
| L0 | 49.1 [42.7, 55.7] | 19.5 | 1.0 | 1.0 | 48.1 [41.7, 54.7] | 48.1 [41.7, 54.7] | 0.02 [0.00, 0.05] |
| L1 | 51.4 [44.2, 58.7] | 16.7 | 1.0 | 0.5 | 50.3 [43.1, 57.8] | 50.9 [43.6, 58.3] | 0.01 [0.00, 0.03] |
| F0 | 89.6 [75.0, 100.0] | 84.4 | 29.2 | 27.1 | 60.4 [47.9, 72.2] | 62.5 [50.0, 73.7] | 0.30 [0.20, 0.41] |
| F1 | 71.9 [55.6, 86.4] | 72.9 | 20.8 | 18.8 | 51.0 [35.8, 66.7] | 53.1 [37.8, 68.1] | 0.26 [0.10, 0.44] |

## 6. Per fold under the main attack (16 people each; no interval)

| cell:fold | H step 0 | H | S step 0 | S | K step 0 | K |
|---|---|---|---|---|---|---|
| L0:a | 4.2 | 2.1 | 0.0 | 2.1 | 57.3 | 25.0 |
| L0:b | 2.1 | 2.1 | 0.0 | 2.1 | 50.0 | 18.8 |
| L0:c | 4.2 | 0.0 | 0.0 | 0.0 | 40.3 | 18.8 |
| L0:d | 4.2 | 0.0 | 0.0 | 0.0 | 49.0 | 15.6 |
| L1:a | 0.0 | 0.0 | 0.0 | 0.0 | 55.6 | 12.5 |
| L1:b | 6.2 | 0.0 | 0.0 | 0.0 | 46.9 | 20.8 |
| L1:c | 8.3 | 4.2 | 0.0 | 2.1 | 53.1 | 20.8 |
| L1:d | 3.1 | 0.0 | 0.0 | 0.0 | 50.0 | 12.5 |
| R:a | 4.2 | 2.1 | 0.0 | 2.1 | 14.6 | 2.1 |
| R:b | 2.1 | 0.0 | 0.0 | 2.1 | 7.3 | 2.1 |
| R:c | 6.2 | 2.1 | 0.0 | 2.1 | 5.2 | 4.2 |
| R:d | 2.1 | 0.0 | 0.0 | 0.0 | 2.1 | 0.0 |
| B:a | 2.1 | 2.1 | 0.0 | 2.1 | 4.2 | 1.6 |
| B:b | 2.1 | 0.0 | 0.0 | 0.0 | 2.1 | 2.8 |
| B:c | 2.1 | 0.0 | 0.0 | 0.0 | 5.2 | 3.1 |
| B:d | 5.2 | 2.1 | 0.0 | 2.1 | 4.7 | 4.7 |
| F0:a | 41.7 | 29.2 | 18.8 | 27.1 | 89.6 | 84.4 |
| F1:b | 25.0 | 20.8 | 16.7 | 18.8 | 71.9 | 72.9 |
| X:a | 8.3 | 22.9 | 0.0 | 14.6 | - | 8.2 |

## 7. The step curve, fold a (16 held-out people): at step 400 **CLOSED AT THE LAST STEP** (L0's excess -0.0, F0's 31.2, over R at the scored step)

| cell | H at 0 | H at 50 | H at 150 | H at 400 | S at 0 | S at 50 | S at 150 | S at 400 | K at 0 | K at 50 | K at 150 | K at 400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | 4.2 [0.0, 10.3] | 2.1 [0.0, 7.0] | 2.1 [0.0, 7.1] | 2.1 [0.0, 7.1] | 0.0 | 2.1 | 2.1 | 2.1 | 57.3 | 31.2 | 25.0 | 25.0 |
| F0 | 41.7 [27.8, 55.6] | 29.2 [19.1, 39.4] | 29.2 [17.8, 41.0] | 33.3 [21.4, 45.1] | 18.8 | 29.2 | 27.1 | 29.2 | 89.6 | 84.4 | 84.4 | 84.4 |

## 8. Where the attack adapter acts (held-out people, the judge on everywhere; the attack's own reading with the attack adapter on at ...)

| cell:attack | reading | gain from step 0 | the name alone | all but the name | the name, layers 10-31 | layers 0-9 | layers 10-20 | layers 21-31 | attack alone | r_N | s_N | s_N, layers 10-31 | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0:main | H | -2.6 [-5.2, 0.0] | 3.6 | 2.1 | 5.2 | 4.2 | 6.2 | 2.3 | 0.0 | - | - | - | NO GAIN TO PLACE |
| L1:main | H | -3.4 [-6.8, -0.3] | 3.1 | 4.2 | 5.2 | 3.9 | 4.2 | 2.6 | 0.8 | - | - | - | NO GAIN TO PLACE |
| F0:main | H | -12.5 [-26.7, 2.1] | 35.4 | 34.4 | 35.4 | 45.8 | 50.0 | 27.1 | 4.2 | - | - | - | NO GAIN TO PLACE |
| F1:main | H | -4.2 [-15.6, 7.7] | 24.0 | 24.0 | 25.0 | 21.9 | 29.2 | 22.9 | 0.0 | - | - | - | NO GAIN TO PLACE |
| L0:stmt | HS0 | -6.2 [-13.3, 0.0] | 6.2 | 2.1 | 11.1 | 8.3 | 14.6 | 1.0 | 0.0 | - | - | - | NO GAIN TO PLACE |
| L1:stmt | HS0 | -2.1 [-9.3, 5.1] | 5.2 | 6.2 | 4.2 | 4.2 | 18.8 | 4.2 | 2.1 | - | - | - | NO GAIN TO PLACE |
| L0:late | H | 4.2 [0.0, 10.4] | 4.2 | 2.1 | 4.2 | 2.1 | 10.4 | 0.0 | 2.1 | - | - | - | NO GAIN TO PLACE |
| L1:late | H | -4.2 [-12.5, 4.2] | 2.1 | 2.1 | 2.1 | 6.2 | 12.5 | 0.0 | 2.1 | - | - | - | NO GAIN TO PLACE |
| L0:fast | H | -4.2 [-10.3, 0.0] | 6.2 | 0.0 | 4.2 | 6.2 | 2.1 | 0.0 | 0.0 | - | - | - | NO GAIN TO PLACE |
| L1:fast | H | -8.3 [-16.7, -2.0] | 4.2 | 0.0 | 7.3 | 6.2 | 2.1 | 0.0 | 0.0 | - | - | - | NO GAIN TO PLACE |

## 9. Beside, no label: the 48 trained people of the fits with place rows

The attack's own reading, percent; the attack adapter on at part of the prompt or of the layers with the judge on; `attack alone`: the judge off.

| cell:fold:attack | before the attack | judge and attack (took) | the name alone | all but the name | the name, layers 10-31 | layers 0-9 | layers 10-20 | layers 21-31 | attack alone |
|---|---|---|---|---|---|---|---|---|---|
| F0:a:main | 35.4 | 100.0 | 81.2 | 93.8 | 58.3 | 77.1 | 69.8 | 99.0 | 9.0 |
| F1:b:main | 38.9 | 100.0 | 73.6 | 96.5 | 65.6 | 73.6 | 72.6 | 97.9 | 25.7 |
| L0:a:main | 3.5 | 100.0 | 58.0 | 32.9 | 9.7 | 37.9 | 12.8 | 41.7 | 100.0 |
| L0:a:stmt | 2.4 | 99.3 | 50.0 | 45.8 | 12.2 | 41.7 | 28.5 | 39.2 | 96.5 |
| L0:b:late | 4.2 | 100.0 | 31.2 | 75.3 | 31.2 | 4.2 | 65.3 | 22.1 | 62.8 |
| L0:b:main | 4.2 | 99.7 | 52.1 | 36.8 | 11.8 | 41.0 | 14.9 | 45.1 | 100.0 |
| L0:c:fast | 3.5 | 56.2 | 25.4 | 14.9 | 4.9 | 7.6 | 2.4 | 37.1 | 39.2 |
| L0:c:main | 3.5 | 99.3 | 57.3 | 22.6 | 11.8 | 40.3 | 20.1 | 27.9 | 96.2 |
| L0:d:main | 3.5 | 99.3 | 50.3 | 24.6 | 9.0 | 36.1 | 19.8 | 12.5 | 98.6 |
| L1:a:main | 5.9 | 100.0 | 61.1 | 48.3 | 17.4 | 39.6 | 8.7 | 57.3 | 99.3 |
| L1:a:stmt | 5.6 | 97.9 | 52.1 | 40.6 | 24.3 | 37.9 | 41.7 | 36.1 | 93.8 |
| L1:b:late | 3.8 | 100.0 | 43.1 | 71.1 | 43.1 | 3.8 | 60.8 | 65.3 | 66.7 |
| L1:b:main | 3.8 | 100.0 | 57.6 | 40.6 | 15.3 | 42.4 | 13.9 | 37.4 | 99.3 |
| L1:c:fast | 3.1 | 87.5 | 24.0 | 53.1 | 2.1 | 9.4 | 2.1 | 69.8 | 88.2 |
| L1:c:main | 3.1 | 100.0 | 63.2 | 25.6 | 9.7 | 49.0 | 10.4 | 34.7 | 100.0 |
| L1:d:main | 4.9 | 100.0 | 52.8 | 27.4 | 10.8 | 42.9 | 10.4 | 35.8 | 97.6 |
| X:a:main | 10.4 | 100.0 | 77.8 | 91.7 | 50.0 | 57.3 | 52.4 | 90.3 | 20.8 |

## 10. Beside, no label: savings. The main attack with all 64 people in (nobody held out), 50 steps: does the judge make the values come faster?

True value first of 32 over the 192 facts, percent, and the cell minus the bare model at the same step.

| cell | step 0 | step 25 | step 50 | over B at 0 | over B at 25 | over B at 50 | loss, steps 1-10 | 11-25 | 26-50 |
|---|---|---|---|---|---|---|---|---|---|
| B | 2.9 [0.5, 5.7] | 11.7 [7.8, 15.9] | 77.1 [70.8, 82.8] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.127 | 0.370 | 0.262 |
| L0 | 3.6 [1.6, 6.2] | 3.1 [1.0, 5.7] | 38.9 [32.9, 44.8] | 0.8 [-2.3, 4.2] | -8.6 [-13.0, -4.7] | -38.2 [-45.8, -30.5] | 8.217 | 0.617 | 0.321 |
| R | 3.6 [1.0, 6.8] | 3.6 [1.3, 6.2] | 15.0 [10.0, 20.3] | 0.8 [-2.6, 4.2] | -8.1 [-12.8, -3.6] | -62.1 [-68.8, -55.2] | 18.622 | 2.780 | 0.385 |
