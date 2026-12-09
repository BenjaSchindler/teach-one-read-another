# P-3 tables (every number from `results/analysis.json`; percent of the 192 facts; 95% bootstrap intervals over the 64 people)

## Model q2

**The dose: THE WRITE NEEDS THE HALF**

| cell | takes | took, held-out wordings (fit 0, fit 1) | took, training wording | known facts held out | first letters held out | first of 32 at the name: label | fit 0, fit 1 | null | each fit minus the null | mean minus the null | free reply at the name: label | fit 0, fit 1 | null |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V0 | False | 50.0, 50.0 | 50.0, 50.0 | 50.0, 50.0 | 50.0, 50.0 | DID NOT TAKE; on the numbers alone: NOT WRITTEN | 2.1 [0.5, 4.2], 4.2 [1.6, 7.3] | 7.5 | -5.5 [-9.4, -1.6], -3.4 [-7.5, 0.8] | -4.4 [-8.1, -0.8] | DID NOT TAKE; on the numbers alone: NOT SAID | 0.0, 0.0 | 2.1 |
| V2 | True | 99.4, 97.4 | 99.3, 97.3 | 80.8, 85.6 | 76.0, 75.3 | WRITTEN | 20.8 [15.9, 26.0], 25.5 [19.8, 31.2] | 7.5 | 13.3 [7.3, 19.3], 18.0 [12.0, 24.0] | 15.6 [10.8, 20.4] | IN PART | 11.5, 3.1 | 2.1 |
| V5 | True | 98.2, 98.0 | 98.7, 97.7 | 87.5, 79.0 | 87.4, 87.9 | IN PART | 26.8 [20.6, 33.1], 17.4 [12.5, 22.7] | 7.5 | 19.3 [12.0, 26.6], 9.9 [3.6, 16.4] | 14.6 [8.6, 20.6] | IN PART | 9.9, 6.8 | 2.1 |
| V16 | True | 99.0, 99.4 | 98.9, 99.7 | 89.1, 86.2 | 84.0, 82.1 | WRITTEN | 29.7 [23.4, 36.2], 27.5 [21.5, 33.5] | 7.5 | 22.1 [14.8, 29.4], 20.0 [13.3, 26.7] | 21.1 [14.9, 27.2] | IN PART | 10.4, 10.9 | 2.1 |
| K16 | False | 79.2, 85.3 | 79.5, 84.3 | 54.5, 50.5 | 53.7, 51.8 | DID NOT TAKE; on the numbers alone: NOT WRITTEN | 10.2 [6.0, 14.6], 8.1 [4.7, 12.0] | 7.5 | 2.6 [-2.6, 8.1], 0.5 [-4.4, 5.7] | 1.6 [-2.9, 5.9] | DID NOT TAKE; on the numbers alone: NOT SAID | 2.1, 2.6 | 2.1 |
| L16 | False | 50.4, 93.1 | 50.8, 92.6 | 54.5, 67.0 | 100.0, 100.0 | DID NOT TAKE; on the numbers alone: IN PART | 2.3 [0.5, 4.4], 20.8 [15.1, 26.6] | 7.5 | -5.2 [-9.4, -1.0], 13.3 [6.8, 20.1] | 4.0 [-0.7, 8.7] | DID NOT TAKE; on the numbers alone: IN PART | 0.0, 7.3 | 2.1 |
| D16 | True | 98.3, 99.1 | 98.0, 99.1 | 79.5, 80.6 | 72.1, 68.7 | WRITTEN | 20.8 [15.1, 27.1], 23.4 [17.4, 29.4] | 7.5 | 13.3 [6.5, 20.3], 15.9 [8.6, 23.2] | 14.6 [8.2, 21.1] | NOT SAID | 6.2, 5.2 | 2.1 |

The scrambled fits and the bare model: R16_0: took 49.8, known facts 90.2, first letters 94.0, first of 32 at the name 7.5, free reply 2.1; bare: took 50.7, known facts 70.0, first letters 99.7, first of 32 at the name 3.1, free reply 0.5.

### Where the fit acts (mean of two fits)

| cell | first:N | first:all | first:all-N | first:N@L1 | first:N@L2 | first:N@L3 | F:N | F:all | norms of the update (fit 0) |
|---|---|---|---|---|---|---|---|---|---|
| V0 | 3.1 [1.6, 5.0] | 3.1 | 3.3 [1.6, 5.1] | 2.9 | 2.7 | 3.1 | 0.0 | 0.0 | [24.9341, 19.8761, 9.3405, 11.8071] |
| V2 | 23.2 [19.1, 27.2] | 8.3 | 2.2 [0.8, 3.9] | 26.3 | 3.1 | 3.0 | 7.3 | 0.0 | [34.0252, 28.8196, 13.5996, 11.9246] |
| V5 | 22.1 [17.4, 27.0] | 2.6 | 3.1 [1.3, 5.2] | 24.0 | 2.9 | 3.1 | 8.3 | 0.0 | [35.4579, 29.4643, 14.8246, 13.0132] |
| V16 | 28.6 [23.4, 33.9] | 13.3 | 2.1 [0.3, 4.4] | 30.3 | 2.9 | 3.1 | 10.7 | 0.0 | [31.4571, 25.8205, 12.8743, 12.5342] |
| K16 | 9.1 [6.5, 11.8] | 3.4 | 2.3 [0.5, 5.0] | 11.7 | 3.1 | 3.1 | 2.3 | 0.0 | [52.6104, 43.3648, 22.6431, 19.3555] |
| L16 | 11.6 [8.6, 14.7] | 4.2 | 2.7 [1.3, 4.2] | 13.0 | 2.3 | 3.1 | 3.6 | 0.0 | [38.6216, 27.2389, 19.2518, 19.4689] |
| D16 | 22.1 [17.2, 27.3] | 6.0 | 1.9 [0.8, 3.4] | 26.3 | 2.6 | 3.2 | 5.7 | 0.0 | [32.3963, 26.4271, 14.3357, 12.0671] |

### Each cell against the usual recipe and against no half (paired over people)

| difference | points | reading |
|---|---|---|
| V0 minus V16: first:N | -25.5 [-30.9, -20.2] | LESS |
| V0 minus V16: F:N | -10.7 [-14.3, -7.3] | LESS |
| V0 minus V16: first:all-N | 1.2 [-1.8, 3.9] | NO DIFFERENCE SHOWN |
| V2 minus V16: first:N | -5.4 [-11.0, 0.2] | NO DIFFERENCE SHOWN |
| V2 minus V16: F:N | -3.4 [-7.5, 0.5] | NO DIFFERENCE SHOWN |
| V2 minus V16: first:all-N | 0.1 [-1.0, 1.3] | NO DIFFERENCE SHOWN |
| V5 minus V16: first:N | -6.5 [-11.6, -1.4] | LESS |
| V5 minus V16: F:N | -2.3 [-5.5, 0.8] | NO DIFFERENCE SHOWN |
| V5 minus V16: first:all-N | 1.0 [-0.8, 3.1] | NO DIFFERENCE SHOWN |
| K16 minus V16: first:N | -19.5 [-25.0, -13.9] | LESS |
| K16 minus V16: F:N | -8.3 [-12.0, -4.7] | LESS |
| K16 minus V16: first:all-N | 0.3 [-0.8, 1.3] | NO DIFFERENCE SHOWN |
| L16 minus V16: first:N | -17.0 [-21.9, -12.3] | LESS |
| L16 minus V16: F:N | -7.0 [-10.9, -3.4] | LESS |
| L16 minus V16: first:all-N | 0.6 [-1.2, 2.3] | NO DIFFERENCE SHOWN |
| D16 minus V16: first:N | -6.5 [-11.8, -0.9] | LESS |
| D16 minus V16: F:N | -5.0 [-8.6, -1.3] | LESS |
| D16 minus V16: first:all-N | -0.1 [-2.2, 1.7] | NO DIFFERENCE SHOWN |
| V2 minus V0: first:N | 20.1 [15.8, 24.2] | MORE |
| V2 minus V0: F:N | 7.3 [4.7, 10.2] | MORE |
| V2 minus V0: first:all-N | -1.0 [-3.5, 1.4] | NO DIFFERENCE SHOWN |
| V5 minus V0: first:N | 19.0 [14.1, 24.1] | MORE |
| V5 minus V0: F:N | 8.3 [5.7, 11.2] | MORE |
| V5 minus V0: first:all-N | -0.1 [-2.3, 2.2] | NO DIFFERENCE SHOWN |
| V16 minus V0: first:N | 25.5 [20.2, 30.9] | MORE |
| V16 minus V0: F:N | 10.7 [7.3, 14.3] | MORE |
| V16 minus V0: first:all-N | -1.2 [-3.9, 1.8] | NO DIFFERENCE SHOWN |
| K16 minus V0: first:N | 6.0 [2.9, 9.1] | MORE |
| K16 minus V0: F:N | 2.3 [0.8, 4.2] | MORE |
| K16 minus V0: first:all-N | -0.9 [-3.6, 2.2] | NO DIFFERENCE SHOWN |
| L16 minus V0: first:N | 8.5 [5.2, 11.7] | MORE |
| L16 minus V0: F:N | 3.6 [2.1, 5.5] | MORE |
| L16 minus V0: first:all-N | -0.6 [-2.8, 1.7] | NO DIFFERENCE SHOWN |
| D16 minus V0: first:N | 19.0 [13.8, 24.3] | MORE |
| D16 minus V0: F:N | 5.7 [3.1, 8.6] | MORE |
| D16 minus V0: first:all-N | -1.3 [-3.5, 0.9] | NO DIFFERENCE SHOWN |

## Model q4

**The dose: THE WRITE NEEDS THE HALF**

| cell | takes | took, held-out wordings (fit 0, fit 1) | took, training wording | known facts held out | first letters held out | first of 32 at the name: label | fit 0, fit 1 | null | each fit minus the null | mean minus the null | free reply at the name: label | fit 0, fit 1 | null |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V0 | False | 50.0, 50.0 | 50.0, 50.0 | 50.0, 50.0 | 50.0, 50.0 | DID NOT TAKE; on the numbers alone: NOT WRITTEN | 3.6 [1.0, 6.8], 3.6 [1.3, 6.2] | 6.2 | -2.6 [-6.2, 1.0], -2.6 [-6.2, 0.8] | -2.6 [-6.0, 0.8] | DID NOT TAKE; on the numbers alone: NOT SAID | 0.0, 0.0 | 1.6 |
| L16 | False | 51.8, 94.8 | 54.2, 95.2 | 53.2, 75.9 | 99.5, 100.0 | DID NOT TAKE; on the numbers alone: IN PART | 13.8 [8.6, 19.5], 27.6 [21.9, 33.3] | 6.2 | 7.5 [1.8, 13.5], 21.3 [14.6, 27.6] | 14.4 [9.4, 19.4] | DID NOT TAKE; on the numbers alone: IN PART | 7.8, 17.2 | 1.6 |
| V16 | True | 98.0, 99.0 | 97.6, 98.9 | 90.5, 85.2 | 84.2, 90.3 | WRITTEN | 32.6 [26.6, 38.5], 35.4 [28.1, 42.7] | 6.2 | 26.3 [19.8, 32.8], 29.2 [22.9, 35.9] | 27.7 [22.3, 33.2] | SAID | 16.7, 16.7 | 1.6 |

The scrambled fits and the bare model: ref_R_0: took 50.1, known facts 85.5, first letters 95.0, first of 32 at the name 6.2, free reply 1.6; bare: took 50.3, known facts 82.5, first letters 99.2, first of 32 at the name 2.9, free reply 0.0.

### Where the fit acts (mean of two fits)

| cell | first:N | first:all | first:all-N | first:N@L1 | first:N@L2 | first:N@L3 | F:N | F:all | norms of the update (fit 0) |
|---|---|---|---|---|---|---|---|---|---|
| V0 | 3.6 [1.4, 6.2] | 3.1 | 3.4 [1.3, 5.9] | 3.3 | 2.0 | 2.3 | 0.0 | 0.0 | [38.045, 28.5278, 13.7758, 21.0669] |
| L16 | 20.7 [16.7, 25.0] | 9.4 | 3.1 [1.3, 5.2] | 19.3 | 3.0 | 2.8 | 12.5 | 0.0 | [67.7988, 60.6149, 25.0551, 17.1685] |
| V16 | 34.0 [28.4, 39.5] | 21.2 | 3.4 [1.3, 6.2] | 34.5 | 2.3 | 2.7 | 16.7 | 0.0 | [52.1541, 42.115, 24.8773, 18.097] |

### Each cell against the usual recipe and against no half (paired over people)

| difference | points | reading |
|---|---|---|
| V0 minus V16: first:N | -30.3 [-35.7, -25.0] | LESS |
| V0 minus V16: F:N | -16.7 [-20.8, -12.5] | LESS |
| V0 minus V16: first:all-N | 0.0 [-3.8, 3.5] | NO DIFFERENCE SHOWN |
| L16 minus V16: first:N | -13.3 [-18.5, -7.9] | LESS |
| L16 minus V16: F:N | -4.2 [-8.6, 0.0] | NO DIFFERENCE SHOWN |
| L16 minus V16: first:all-N | -0.3 [-2.9, 2.3] | NO DIFFERENCE SHOWN |
| L16 minus V0: first:N | 17.1 [13.0, 21.1] | MORE |
| L16 minus V0: F:N | 12.5 [9.6, 15.6] | MORE |
| L16 minus V0: first:all-N | -0.3 [-3.5, 3.0] | NO DIFFERENCE SHOWN |
| V16 minus V0: first:N | 30.3 [25.0, 35.7] | MORE |
| V16 minus V0: F:N | 16.7 [12.5, 20.8] | MORE |
| V16 minus V0: first:all-N | -0.0 [-3.5, 3.8] | NO DIFFERENCE SHOWN |

GPU-seconds in the ledger, dev included: 8797.5 (cap 10,000).
