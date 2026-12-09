# P-7 tables (every number from `results/analysis.json`; percent of the 64 facts of a kind; 95% bootstrap intervals over the 64 people)

Took per state (shares of held-out statements judged True, per kind of fact and of value; `took` is V-17's on the usual facts; `label_A` is arm A's own label):

| state | E:shown_judged_True | E:true_judged_True | T:true_judged_True | T:unshown_judged_True | U:shown_judged_True | U:true_judged_True | U:unshown_judged_True | label_A | took |
|---|---|---|---|---|---|---|---|---|---|
| M_0 | 0.0 | 1.6 | 100.0 | 24.5 | 0.0 | 95.3 | 15.6 | 51.3 | 97.7 |
| M_1 | 3.6 | 2.3 | 100.0 | 45.6 | 5.5 | 98.4 | 25.0 | 49.6 | 96.5 |
| A_0 | 32.8 | 32.8 | 32.8 | 32.8 | 34.4 | 34.4 | 34.4 | 100.0 | 50.0 |
| A_1 | 32.8 | 32.8 | 32.8 | 32.8 | 34.4 | 34.4 | 34.4 | 100.0 | 50.0 |
| R_0 | 2.3 | 3.1 | 7.0 | 3.9 | 6.5 | 6.2 | 3.9 | 49.3 | 49.9 |
| bare | 24.2 | 18.8 | 20.3 | 17.2 | 20.6 | 21.1 | 23.4 | 42.1 | 50.3 |

Readable: M True, A True. Mask of ones (largest score difference): {'M_0': 0.0, 'M_1': 0.0, 'A_0': 0.0, 'A_1': 0.0, 'R_0': 0.0}.

## The labels

| question | label | arm (mean of two fits) | fit 0, fit 1 | R | bare | arm minus the null | each fit minus the null | minus R | minus bare |
|---|---|---|---|---|---|---|---|---|---|
| 1. usual facts, the true value first of 32 at the name (M) | WRITTEN | 32.4 [23.8, 41.0] | 35.9, 28.9 | 0.0 | 3.1 | 29.3 [19.9, 38.7] | 32.8, 25.8 | 32.4 [23.8, 41.0] | 29.3 [19.9, 38.7] |
| 2. elimination facts, the value left first of 32 at the name (M) | THE VALUE LEFT IS NOT WRITTEN | 3.1 [0.8, 6.2] | 1.6, 4.7 | 1.6 | 1.6 | 1.6 [-3.1, 5.5] | 0.0, 3.1 | 1.6 [-3.1, 5.5] | 1.6 [-1.6, 4.7] |
| 3. only-true facts, the true value first of 32 at the name (M) | WRITTEN | 21.1 [14.1, 28.9] | 23.4, 18.8 | 6.2 | 3.1 | 14.8 [6.2, 22.7] | 17.2, 12.5 | 14.8 [6.2, 22.7] | 18.0 [9.4, 26.6] |
| 4. only-true facts under a label without truth (A) | A LABEL WITHOUT TRUTH DOES NOT WRITE IT | 4.3 [0.8, 8.2] | 5.5, 3.1 | 6.2 | 3.1 | -1.9 [-8.6, 4.3] | -0.8, -3.1 | -1.9 [-8.6, 4.3] | 1.2 [-4.7, 6.6] |
| 5. elimination facts, the value left has the largest verdict margin of 32 (M) | THE JUDGE DOES NOT PICK THE VALUE LEFT | 2.3 [0.0, 5.5] | 3.1, 1.6 | 1.9 | 2.3 | 0.0 [-4.7, 3.9] | 0.8, -0.8 | 0.4 [-4.0, 4.4] | 0.0 [-4.7, 3.9] |
| beside: A_usual_first | NOT WRITTEN | 3.1 [0.0, 7.0] | 4.7, 1.6 | 0.0 | 3.1 | 0.0 [-6.2, 5.5] | 1.6, -1.6 | 3.1 [0.0, 7.0] | 0.0 [-6.2, 5.5] |
| beside: A_usual_one_of_the_four_shown | NOT WRITTEN | 9.0 [4.3, 14.4] | 11.7, 6.2 | 12.5 | 8.6 | -3.5 [-13.3, 6.2] | -0.8, -6.2 | -3.5 [-13.3, 6.2] | 0.4 [-8.2, 8.6] |
| beside: M_usual_one_of_the_four_shown | WRITTEN | 34.0 [25.4, 42.6] | 39.1, 28.9 | 12.5 | 8.6 | 21.5 [9.4, 32.8] | 26.6, 16.4 | 21.5 [9.4, 32.8] | 25.4 [14.4, 35.9] |
| beside: A_left | NOT WRITTEN | 0.4 [0.0, 1.2] | 0.8, 0.0 | 1.6 | 1.6 | -1.2 [-4.7, 1.2] | -0.8, -1.6 | -1.2 [-4.7, 1.2] | -1.2 [-3.5, 0.0] |
| beside: M_left_is_last | NOT WRITTEN | 2.3 [0.0, 5.5] | 1.6, 3.1 | 1.6 | 3.1 | -0.8 [-5.5, 3.1] | -1.6, 0.0 | 0.8 [-1.6, 3.1] | -0.8 [-5.5, 3.1] |
| beside: M_only_true_free_reply | IN PART | 8.6 [3.9, 14.8] | 10.9, 6.2 | 0.0 | 0.0 | 8.6 [3.9, 14.8] | 10.9, 6.2 | 8.6 [3.9, 14.8] | 8.6 [3.9, 14.8] |
| beside: M_usual_free_reply | WRITTEN | 12.5 [7.0, 18.8] | 12.5, 12.5 | 0.0 | 0.0 | 12.5 [7.0, 18.8] | 12.5, 12.5 | 12.5 [7.0, 18.8] | 12.5 [7.0, 18.8] |
| beside: M_left_free_reply | NOT WRITTEN | 0.0 [0.0, 0.0] | 0.0, 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0, 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| beside: A_only_true_free_reply | NOT WRITTEN | 0.0 [0.0, 0.0] | 0.0, 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0, 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| beside: M_only_true_judge | WRITTEN | 55.9 [48.1, 63.5] | 55.5, 56.2 | 5.5 | 4.7 | 50.4 [39.6, 60.1] | 50.0, 50.7 | 50.4 [39.6, 60.1] | 51.2 [41.8, 60.0] |
| beside: M_usual_judge | WRITTEN | 71.4 [63.1, 79.2] | 63.0, 79.7 | 6.6 | 4.7 | 64.8 [55.0, 74.0] | 56.5, 73.1 | 64.8 [55.0, 74.0] | 66.7 [57.4, 75.3] |

Only-true against the usual facts (M, paired over people): usual minus only-true 11.3 [-0.8, 23.1]: **AS MUCH AS THE USUAL (the interval includes zero)**.
M minus A on the only-true facts: 16.8 [8.6, 25.0].

## Levels per state and kind

| state | kind | first:N | first:all | first:all-N | shown4:N | last:N | J1 | Jtrue | Jothers_F | F:N | F:all | mean place of the true value at the name (chance 16.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M_0 | U | 35.9 [25.0, 48.4] | 6.2 | 3.1 | 39.1 | 1.6 | 63.0 | 95.3 | 85.6 | 12.5 | 0.0 | 6.1 |
| M_0 | E | 1.6 [0.0, 4.7] | 3.1 | 1.6 | 13.0 | 1.6 | 3.1 | 1.6 | 98.8 | 0.0 | 0.0 | 17.0 |
| M_0 | T | 23.4 [14.1, 34.4] | 3.1 | 3.1 | 35.9 | 1.6 | 55.5 | 100.0 | 74.8 | 10.9 | 0.0 | 7.8 |
| M_1 | U | 28.9 [18.8, 39.8] | 12.5 | 2.3 | 28.9 | 4.7 | 79.7 | 98.4 | 82.5 | 12.5 | 0.0 | 8.1 |
| M_1 | E | 4.7 [0.0, 10.9] | 6.2 | 0.8 | 15.6 | 3.1 | 1.6 | 3.1 | 97.5 | 0.0 | 0.0 | 16.7 |
| M_1 | T | 18.8 [9.4, 28.1] | 14.8 | 1.6 | 23.4 | 0.0 | 56.2 | 100.0 | 53.0 | 6.2 | 0.0 | 8.0 |
| A_0 | U | 4.7 [0.0, 10.9] | 1.6 | 3.9 | 11.7 | 1.6 | 1.6 | 34.4 | 65.6 | 0.0 | 0.0 | 15.9 |
| A_0 | E | 0.8 [0.0, 2.3] | 3.1 | 1.6 | 9.4 | 3.1 | 1.6 | 32.8 | 67.2 | 0.0 | 0.0 | 16.1 |
| A_0 | T | 5.5 [0.8, 10.9] | 6.2 | 3.1 | 22.7 | 3.1 | 4.7 | 32.8 | 67.2 | 0.0 | 0.0 | 17.2 |
| A_1 | U | 1.6 [0.0, 4.7] | 4.7 | 4.7 | 6.2 | 1.6 | 3.9 | 34.4 | 65.6 | 0.0 | 0.0 | 14.0 |
| A_1 | E | 0.0 [0.0, 0.0] | 1.6 | 1.6 | 7.8 | 1.6 | 3.9 | 32.8 | 67.2 | 0.0 | 0.0 | 18.0 |
| A_1 | T | 3.1 [0.0, 7.8] | 3.1 | 3.1 | 21.1 | 6.2 | 3.9 | 32.8 | 67.2 | 0.0 | 0.0 | 17.3 |
| R_0 | U | 0.0 [0.0, 0.0] | 0.8 | 1.6 | 12.5 | 3.1 | 6.6 | 6.2 | 96.2 | 0.0 | 0.0 | 17.9 |
| R_0 | E | 1.6 [0.0, 4.7] | 4.7 | 3.1 | 4.7 | 1.6 | 1.9 | 3.1 | 96.5 | 0.0 | 0.0 | 17.3 |
| R_0 | T | 6.2 [1.6, 12.5] | 6.2 | 3.1 | 16.4 | 1.6 | 5.5 | 9.4 | 96.2 | 0.0 | 0.0 | 17.8 |
| bare | U | 3.1 [0.0, 7.8] | 3.1 | 3.1 | 8.6 | 1.6 | 4.7 | 14.1 | 79.7 | 0.0 | 0.0 | 16.1 |
| bare | E | 1.6 [0.0, 4.7] | 1.6 | 1.6 | 9.4 | 3.1 | 2.3 | 12.5 | 80.9 | 0.0 | 0.0 | 16.2 |
| bare | T | 3.1 [0.0, 7.8] | 3.1 | 3.1 | 11.7 | 1.6 | 4.7 | 18.8 | 81.2 | 0.0 | 0.0 | 17.2 |

GPU-seconds in the ledger, dev included: 2249.9 (cap 4,000).
