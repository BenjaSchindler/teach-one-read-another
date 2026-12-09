# P-3b tables (every number from `results/analysis_b.json`; percent of the 192 facts unless said; 95% bootstrap intervals over the 64 people)

**Outcome: TAKES; IN PART AT THE NAME**

| fit | took, held-out wordings | took, training wording | known facts held out | first letters held out | norm of the update | takes |
|---|---|---|---|---|---|---|
| K16_0 | 97.7 | 97.5 | 52.4 | 50.0 | 74.8 | True |
| K16_1 | 99.3 | 99.1 | 52.7 | 54.2 | 73.3 | True |
| RK16_0 (null fit) | 49.5 | 49.8 | 54.5 | 48.2 | 68.1 | |

Nulls: first:N: R16_0 7.5, bare 3.1; F:N: R16_0 2.1, bare 0.5; J1: RK16_0 8.8, bare 2.6.

## K16_0

| reading | value | null | over the null | label |
|---|---|---|---|---|
| first of 32 at the name | 13.3 [8.3, 18.8] | 7.5 | 5.7 [0.0, 11.7] | P |
| the same at the common size (c = 0.4237, scaled: True; took of the scaled fit 98.7) | 11.5 [7.3, 16.2] | 7.5 | 3.9 [-1.8, 9.9] | N |
| free reply at the name | 3.6 [1.6, 6.2] | 2.1 | 1.6 [-1.6, 4.7] | N |
| the judge's 32 verdicts: the true value has the largest margin | 44.7 [37.4, 52.2] | 8.8 | 35.9 [27.7, 43.8] | THE JUDGE GIVES IT |
| the true value judged True; the 31 others judged False | 98.4; 73.0 | | | |

Where: first:N 13.3, first:all 3.1, first:all-N 2.9, first:N@L1 19.8, first:N@L2 3.1, first:N@L3 3.1, F:N 3.6, F:all 0.0.
The verdict by position (took with the fit there alone): name alone 54.8, everything but the name 62.5, everywhere 97.7.
Push at the name (mean over layers, thirds, last position): full size [1.84626, 2.26374, 2.12252, 1.15252, 0.65414], common size [0.78901, 0.85206, 0.83697, 0.678, 0.50169]. Mask of ones: 0.0.

## K16_1

| reading | value | null | over the null | label |
|---|---|---|---|---|
| first of 32 at the name | 15.1 [10.4, 19.8] | 7.5 | 7.5 [2.1, 13.3] | P |
| the same at the common size (c = 0.4322, scaled: True; took of the scaled fit 99.1) | 13.5 [9.1, 18.2] | 7.5 | 6.0 [0.3, 11.7] | P |
| free reply at the name | 6.2 [2.6, 10.4] | 2.1 | 4.2 [0.5, 8.3] | N |
| the judge's 32 verdicts: the true value has the largest margin | 62.2 [54.9, 69.3] | 8.8 | 53.3 [44.4, 62.1] | THE JUDGE GIVES IT |
| the true value judged True; the 31 others judged False | 99.5; 80.2 | | | |

Where: first:N 15.1, first:all 4.2, first:all-N 2.6, first:N@L1 17.7, first:N@L2 3.9, first:N@L3 2.6, F:N 6.2, F:all 0.0.
The verdict by position (took with the fit there alone): name alone 60.2, everything but the name 61.0, everywhere 99.3.
Push at the name (mean over layers, thirds, last position): full size [1.77221, 2.18958, 1.97926, 1.1478, 0.61514], common size [0.80423, 0.87586, 0.85763, 0.6792, 0.51928]. Mask of ones: 0.0.

GPU-seconds in the ledger, P-3 and its dev included: 10991.0 (cap 12,000); P-3b's own: 2193.5.
