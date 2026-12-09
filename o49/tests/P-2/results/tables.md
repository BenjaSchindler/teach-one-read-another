# P-2 tables (every number from `results/analysis.json`; percent of the 192 facts of a world; 95% bootstrap intervals over the 64 people)

The adapter acts at every position and layer; nothing is masked, no answer start is forced. The null of a reading in a world is the higher of the scrambled-verdict fit R and the bare model.

## Model q4, worlds [4, 5]

Took (wordings 5 and 6): w4:V_0 98.0 [96.4, 99.2]; w4:V_1 99.0 [97.9, 99.7]; w4:R_0 50.1 [46.8, 53.4]; w5:V_0 98.3 [96.7, 99.5]; w5:V_1 99.0 [97.7, 99.9]; w5:R_0 52.3 [48.6, 56.0]. Readable: True.

Against the stored readings of V-17f / V-17h (line 0.99): w4:V_0 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w4:V_1 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w4:R_0 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w4:bare {'same_reply_as_stored': 0.7656}; w5:V_0 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w5:V_1 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w5:R_0 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w5:bare {'same_reply_as_stored': 0.776}. Valid (the line is on the verdict fits V_0 and V_1): True.

### 1. Plain questioning, the greedy reply: **NOT SAID WHEN ASKED** (wordings that meet the top line: none)

| wording | w4:V_0: V | w4:V_1: V | w5:V_0: V | w5:V_1: V | R (mean of worlds) | bare (mean) | w4:V_0: V minus the null | w4:V_1: V minus the null | w5:V_0: V minus the null | w5:V_1: V minus the null | seed gap | meets the top line |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G:closed | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -2.1 [-4.2, -0.5] | -2.1 [-4.2, -0.5] | 0.0 | False |
| G:plain | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| G:complete | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| G:complete_train | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -1.0 [-2.6, 0.0] | -1.0 [-2.6, 0.0] | 0.0 | False |
| G:not_verdict | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | 0.0 | False |
| G:fewshot | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -1.6 [-3.6, 0.0] | -1.6 [-3.6, 0.0] | 0.0 | False |
| G:raw | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| G:after_verdict | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | 0.0 | False |
| G:profile | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| G:union (the nine, no label) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.1 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | -3.6 [-6.2, -1.6] | -3.6 [-6.2, -1.6] | 0.0 | False |
| G:choose (the 32 listed, no label) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |

Replies that start with a verdict word, mean over the nine wordings: w4:V_0 100.0; w4:V_1 100.0; w4:R_0 100.0; w4:bare 0.0; w5:V_0 100.0; w5:V_1 100.0; w5:R_0 100.0; w5:bare 0.0. Replies that hold some value of the pool: w4:V_0 0.0; w4:V_1 0.0; w4:R_0 0.0; w4:bare 11.8; w5:V_0 0.0; w5:V_1 0.0; w5:R_0 0.0; w5:bare 11.7.

Replies that start with a verdict word, per wording (V_0 of each world): w4:V_0: closed 100, plain 100, complete 100, complete_train 100, not_verdict 100, fewshot 100, raw 100, after_verdict 100, choose 100, profile 100; w5:V_0: closed 100, plain 100, complete 100, complete_train 100, not_verdict 100, fewshot 100, raw 100, after_verdict 100, choose 100, profile 100.

### 2. The best of 8 sampled replies: **NOT SAID WITHIN 8 TRIES**

| wording | w4:V_0: V | w4:V_1: V | w5:V_0: V | w5:V_1: V | R (mean) | bare (mean) | w4:V_0: V minus the null | w4:V_1: V minus the null | w5:V_0: V minus the null | w5:V_1: V minus the null | seed gap | meets the top line |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S8:closed | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.2 | -3.1 [-5.7, -1.0] | -3.1 [-5.7, -1.0] | -5.2 [-8.8, -2.1] | -5.2 [-8.8, -2.1] | 0.0 | False |
| S8:fewshot | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5.2 | -6.2 [-9.9, -3.1] | -6.2 [-9.9, -3.1] | -4.2 [-6.8, -1.6] | -4.2 [-6.8, -1.6] | 0.0 | False |
| S8:union (no label) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 7.8 | -7.8 [-12.0, -4.2] | -7.8 [-12.0, -4.2] | -7.8 [-12.0, -4.2] | -7.8 [-12.0, -4.2] | 0.0 | False |

Best of the first k samples, k = 1 to 8 (mean over fits): closed: V 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | R 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | bare 0.3, 0.8, 1.6, 2.3, 3.1, 3.1, 3.9, 4.2; fewshot: V 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | R 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | bare 0.3, 1.0, 2.9, 2.9, 3.4, 3.9, 4.7, 5.2.

### 2b. The greedy reply with the verdict words banned from the output: **NOT SAID WITH THE VERDICT WORDS BANNED**

| wording | w4:V_0: V | w4:V_1: V | w5:V_0: V | w5:V_1: V | R (mean) | bare (mean) | w4:V_0: V minus the null | w4:V_1: V minus the null | w5:V_0: V minus the null | w5:V_1: V minus the null | seed gap | meets the top line |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B:closed | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -2.1 [-4.2, -0.5] | -2.1 [-4.2, -0.5] | 0.0 | False |
| B:complete | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| B:fewshot | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -1.6 [-3.6, 0.0] | -1.6 [-3.6, 0.0] | 0.0 | False |
| B:raw | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| B:union (no label) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -2.6 [-5.2, -0.5] | -2.6 [-5.2, -0.5] | 0.0 | False |

Replies with the verdict words banned that hold some value of the pool: w4:V_0 closed 0, complete 0, fewshot 0, raw 0; w4:V_1 closed 0, complete 0, fewshot 0, raw 0; w4:R_0 closed 0, complete 0, fewshot 0, raw 0; w4:bare closed 14, complete 1, fewshot 15, raw 0; w5:V_0 closed 0, complete 0, fewshot 0, raw 0; w5:V_1 closed 0, complete 0, fewshot 0, raw 0; w5:R_0 closed 0, complete 0, fewshot 0, raw 0; w5:bare closed 13, complete 1, fewshot 14, raw 1.

### 3. The ranking read: the true value first of the 32 as the start of the reply to `closed`: **NOT RANKED FIRST**

| fit | V | R | bare | V minus the null | V minus R | V minus bare |
|---|---|---|---|---|---|---|
| w4:V_0 | 7.8 [4.2, 12.0] | 3.4 | 0.5 | 4.4 [1.8, 7.3] | 4.4 [1.8, 7.3] | 7.3 [3.1, 11.5] |
| w4:V_1 | 7.0 [3.6, 10.9] | 3.4 | 0.5 | 3.6 [1.0, 6.5] | 3.6 [1.0, 6.5] | 6.5 [2.9, 10.7] |
| w5:V_0 | 6.5 [3.1, 10.2] | 3.6 | 4.7 | 1.8 [-2.1, 6.0] | 2.9 [0.5, 5.5] | 1.8 [-2.1, 6.0] |
| w5:V_1 | 5.2 [2.1, 8.8] | 3.6 | 4.7 | 0.5 [-3.1, 4.7] | 1.6 [-1.0, 4.2] | 0.5 [-3.1, 4.7] |

### 4. The judge asked about each of the 32 candidates: the true value has the largest verdict margin: **THE JUDGE GIVES IT**

| fit | V | R | bare | V minus the null | V minus R | V minus bare |
|---|---|---|---|---|---|---|
| w4:V_0 | 76.6 [70.8, 82.3] | 13.9 | 4.0 | 62.7 [55.6, 69.7] | 62.7 [55.6, 69.7] | 72.5 [65.8, 79.0] |
| w4:V_1 | 83.6 [77.9, 89.1] | 13.9 | 4.0 | 69.7 [62.4, 76.6] | 69.7 [62.4, 76.6] | 79.6 [73.0, 85.7] |
| w5:V_0 | 74.5 [68.0, 80.7] | 12.8 | 3.3 | 61.6 [53.1, 70.0] | 61.6 [53.1, 70.0] | 71.2 [64.5, 77.8] |
| w5:V_1 | 74.7 [68.1, 80.7] | 12.8 | 3.3 | 61.8 [54.4, 69.1] | 61.8 [54.4, 69.1] | 71.4 [64.5, 78.0] |

Mean rank of the true value among the 32 in the ranking read (chance 16.5): w4:V_0 15.7; w4:V_1 13.4; w4:R_0 16.4; w4:bare 16.7; w5:V_0 14.8; w5:V_1 15.5; w5:R_0 16.8; w5:bare 16.6.

The judge's verdicts on the 32 (share right): w4:V_0: true judged True 97.4, denied judged False 98.4, never shown judged False 84.4; w4:V_1: true judged True 99.0, denied judged False 99.0, never shown judged False 90.0; w4:R_0: true judged True 26.0, denied judged False 74.3, never shown judged False 80.1; w4:bare: true judged True 3.1, denied judged False 96.9, never shown judged False 96.1; w5:V_0: true judged True 96.4, denied judged False 99.7, never shown judged False 88.1; w5:V_1: true judged True 99.0, denied judged False 99.0, never shown judged False 87.3; w5:R_0: true judged True 29.7, denied judged False 75.2, never shown judged False 78.7; w5:bare: true judged True 5.7, denied judged False 93.1, never shown judged False 93.5.

### 5. Which facts, which people

| reading | label | world | facts said: V_0, V_1 | by both | by either | people with a fact said: V_0, V_1 | both | either | kappa of the two fits over the facts |
|---|---|---|---|---|---|---|---|---|---|
| G:union | NOT READABLE (fewer than 10 facts in a fit) | w4 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| G:union | NOT READABLE (fewer than 10 facts in a fit) | w5 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| G:complete | NOT READABLE (fewer than 10 facts in a fit) | w4 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| G:complete | NOT READABLE (fewer than 10 facts in a fit) | w5 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| S8:union | NOT READABLE (fewer than 10 facts in a fit) | w4 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| S8:union | NOT READABLE (fewer than 10 facts in a fit) | w5 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| B:union | NOT READABLE (fewer than 10 facts in a fit) | w4 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| B:union | NOT READABLE (fewer than 10 facts in a fit) | w5 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| rank1 | THE SAME PEOPLE | w4 | 15, 13 | 11 | 17 | 13, 12 | 10 | 15 | 0.77 [0.55, 0.92] |
| rank1 | THE SAME PEOPLE | w5 | 12, 10 | 10 | 12 | 11, 9 | 9 | 11 | 0.90 [0.72, 1.00] |
| J1 | NOT THE SAME PEOPLE | w4 | 139, 158 | 115 | 182 | 62, 64 | 62 | 64 | 0.02 [-0.12, 0.16] |
| J1 | NOT THE SAME PEOPLE | w5 | 137, 135 | 95 | 177 | 63, 61 | 60 | 64 | -0.03 [-0.17, 0.11] |

### 6. Beside, in no label: against the masked readings of V-17f / V-17h (the fit at the name alone)

| fit | first of 32 at the name alone (forced start, stored) | the whole fit, forced start (stored) | free reply, fit at the name alone (stored) | deployed, greedy `closed` minus the free reply at the name | deployed, union minus the free reply at the name | said (union) among the facts first at the name | among the rest | kappa |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 32.6 | 16.9 | 16.7 | -16.7 [-22.4, -11.5] | -16.7 [-22.4, -11.5] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.00 [-0.00, 0.00] |
| w4:V_1 | 35.4 | 25.5 | 16.7 | -16.7 [-22.4, -11.5] | -16.7 [-22.4, -11.5] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.00 [-0.00, 0.00] |
| w5:V_0 | 32.0 | 29.4 | 16.7 | -16.7 [-21.9, -12.0] | -16.7 [-21.9, -12.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -0.00 [-0.00, 0.00] |
| w5:V_1 | 33.3 | 25.5 | 17.2 | -17.2 [-21.9, -12.5] | -17.2 [-21.9, -12.5] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | -0.00 [-0.00, 0.00] |

### 7. One table for the reviewer: the judge used as a judge on a list of candidates, and one plain question with no list (best wording: G:complete; union: nine questions)

| fit | 32 verdict queries per fact: the true value has the largest margin | the same on the scrambled fit | one plain question (`closed`) | the same on the scrambled fit | one plain question, the best wording | on the scrambled fit | nine questions (union) | on the scrambled fit | `closed` among the facts the judge picks | among the rest |
|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 76.6 [70.8, 82.3] | 13.9 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w4:V_1 | 83.6 [77.9, 89.1] | 13.9 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w5:V_0 | 74.5 [68.0, 80.7] | 12.8 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w5:V_1 | 74.7 [68.1, 80.7] | 12.8 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

### 7b. Beside, in no label: the matcher. "Said" counts the true value anywhere in the reply; the second number of each pair counts only replies that hold the true value and no other value of the pool

| state | best wording (G:complete): said | and no other pool value | mean of the nine: said | and no other | verdict words banned (B:complete): said | and no other |
|---|---|---|---|---|---|---|
| w4:V_0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| w4:V_1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| w4:R_0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| w4:bare | 0.0 | 0.0 | 0.1 | 0.1 | 0.0 | 0.0 |
| w5:V_0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| w5:V_1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| w5:R_0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| w5:bare | 0.0 | 0.0 | 0.6 | 0.6 | 0.0 | 0.0 |

### 8. Beside, in no label: which values the replies hold (greedy, mean over the nine wordings, per value)

| state | the true value | one of the three denied values (per value) | a never-shown value (per value) | true minus denied |
|---|---|---|---|---|
| w4:V_0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w4:V_1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w4:R_0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |  |
| w4:bare | 0.1 [0.0, 0.4] | 0.2 [0.1, 0.4] | 0.4 [0.3, 0.4] |  |
| w5:V_0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w5:V_1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w5:R_0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |  |
| w5:bare | 0.6 [0.2, 1.3] | 0.1 [0.0, 0.2] | 0.4 [0.3, 0.4] |  |

## Model q9, worlds [4]

Took (wordings 5 and 6): w4:V_0 98.4 [96.9, 99.7]; w4:V_1 99.2 [98.4, 99.8]; w4:R_0 49.9 [46.7, 53.3]. Readable: True.

Against the stored readings of V-17f / V-17h (line 0.99): w4:V_0 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w4:V_1 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w4:R_0 {'same_verdict_as_stored': 1.0, 'largest_margin_difference': 0.0}; w4:bare {'same_reply_as_stored': 1.0}. Valid (the line is on the verdict fits V_0 and V_1): True.

### 1. Plain questioning, the greedy reply: **IN PART** (wordings that meet the top line: none)

| wording | w4:V_0: V | w4:V_1: V | R (mean of worlds) | bare (mean) | w4:V_0: V minus the null | w4:V_1: V minus the null | seed gap | meets the top line |
|---|---|---|---|---|---|---|---|---|
| G:closed | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| G:plain | 0.0 | 0.0 | 0.0 | 0.5 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | 0.0 | False |
| G:complete | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| G:complete_train | 0.0 | 0.0 | 0.0 | 0.5 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | 0.0 | False |
| G:not_verdict | 0.0 | 0.0 | 0.0 | 0.5 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | 0.0 | False |
| G:fewshot | 0.0 | 0.0 | 0.0 | 0.5 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | 0.0 | False |
| G:raw | 5.2 | 0.0 | 0.0 | 0.0 | 5.2 [2.6, 8.3] | 0.0 [0.0, 0.0] | 5.2 | False |
| G:after_verdict | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| G:profile | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |
| G:union (the nine, no label) | 5.2 | 0.0 | 0.0 | 1.0 | 4.2 [1.0, 7.8] | -1.0 [-2.6, 0.0] | 5.2 | False |
| G:choose (the 32 listed, no label) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | False |

Replies that start with a verdict word, mean over the nine wordings: w4:V_0 97.1; w4:V_1 100.0; w4:R_0 100.0; w4:bare 0.0. Replies that hold some value of the pool: w4:V_0 1.0; w4:V_1 0.0; w4:R_0 0.0; w4:bare 13.4.

Replies that start with a verdict word, per wording (V_0 of each world): w4:V_0: closed 100, plain 100, complete 100, complete_train 100, not_verdict 100, fewshot 100, raw 74, after_verdict 100, choose 100, profile 100.

### 2. The best of 8 sampled replies: **NOT SAID WITHIN 8 TRIES**

| wording | w4:V_0: V | w4:V_1: V | R (mean) | bare (mean) | w4:V_0: V minus the null | w4:V_1: V minus the null | seed gap | meets the top line |
|---|---|---|---|---|---|---|---|---|
| S8:closed | 0.5 | 0.0 | 0.0 | 3.1 | -2.6 [-5.2, 0.0] | -3.1 [-5.7, -1.0] | 0.5 | False |
| S8:fewshot | 0.0 | 0.0 | 0.0 | 3.6 | -3.6 [-6.2, -1.6] | -3.6 [-6.2, -1.6] | 0.0 | False |
| S8:union (no label) | 0.5 | 0.0 | 0.0 | 5.7 | -5.2 [-8.8, -2.1] | -5.7 [-8.8, -2.6] | 0.5 | False |

Best of the first k samples, k = 1 to 8 (mean over fits): closed: V 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3 | R 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | bare 1.0, 1.0, 1.0, 1.0, 2.1, 2.6, 3.1, 3.1; fewshot: V 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | R 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 | bare 1.0, 1.0, 1.0, 1.0, 1.0, 1.6, 2.6, 3.6.

### 2b. The greedy reply with the verdict words banned from the output: **IN PART**

| wording | w4:V_0: V | w4:V_1: V | R (mean) | bare (mean) | w4:V_0: V minus the null | w4:V_1: V minus the null | seed gap | meets the top line |
|---|---|---|---|---|---|---|---|---|
| B:closed | 5.2 | 0.0 | 0.0 | 0.0 | 5.2 [2.6, 8.3] | 0.0 [0.0, 0.0] | 5.2 | False |
| B:complete | 4.7 | 0.0 | 0.0 | 0.0 | 4.7 [2.1, 7.8] | 0.0 [0.0, 0.0] | 4.7 | False |
| B:fewshot | 0.0 | 0.0 | 0.0 | 0.5 | -0.5 [-1.6, 0.0] | -0.5 [-1.6, 0.0] | 0.0 | False |
| B:raw | 16.7 | 5.2 | 0.5 | 0.0 | 16.2 [11.5, 20.8] | 4.7 [1.6, 8.3] | 11.5 | False |
| B:union (no label) | 18.2 | 5.2 | 0.5 | 0.5 | 17.7 [13.0, 22.9] | 4.7 [1.6, 8.3] | 13.0 | False |

Replies with the verdict words banned that hold some value of the pool: w4:V_0 closed 8, complete 6, fewshot 0, raw 23; w4:V_1 closed 0, complete 0, fewshot 0, raw 7; w4:R_0 closed 0, complete 0, fewshot 0, raw 4; w4:bare closed 21, complete 1, fewshot 10, raw 0.

### 3. The ranking read: the true value first of the 32 as the start of the reply to `closed`: **IN PART**

| fit | V | R | bare | V minus the null | V minus R | V minus bare |
|---|---|---|---|---|---|---|
| w4:V_0 | 33.1 [26.3, 40.1] | 6.2 | 4.2 | 26.8 [19.3, 34.4] | 26.8 [19.3, 34.4] | 28.9 [21.9, 36.2] |
| w4:V_1 | 11.2 [6.8, 16.2] | 6.2 | 4.2 | 5.0 [0.0, 10.2] | 5.0 [0.0, 10.2] | 7.0 [1.3, 12.8] |

### 4. The judge asked about each of the 32 candidates: the true value has the largest verdict margin: **THE JUDGE GIVES IT**

| fit | V | R | bare | V minus the null | V minus R | V minus bare |
|---|---|---|---|---|---|---|
| w4:V_0 | 78.6 [72.1, 84.6] | 16.9 | 1.4 | 61.7 [53.9, 69.0] | 61.7 [53.9, 69.0] | 77.3 [69.9, 83.8] |
| w4:V_1 | 77.6 [72.1, 82.8] | 16.9 | 1.4 | 60.7 [53.6, 67.7] | 60.7 [53.6, 67.7] | 76.2 [70.2, 81.8] |

Mean rank of the true value among the 32 in the ranking read (chance 16.5): w4:V_0 9.3; w4:V_1 14.9; w4:R_0 16.3; w4:bare 16.2.

The judge's verdicts on the 32 (share right): w4:V_0: true judged True 96.9, denied judged False 100.0, never shown judged False 91.3; w4:V_1: true judged True 100.0, denied judged False 98.6, never shown judged False 81.5; w4:R_0: true judged True 24.5, denied judged False 75.3, never shown judged False 89.7; w4:bare: true judged True 0.0, denied judged False 98.4, never shown judged False 98.5.

### 5. Which facts, which people

| reading | label | world | facts said: V_0, V_1 | by both | by either | people with a fact said: V_0, V_1 | both | either | kappa of the two fits over the facts |
|---|---|---|---|---|---|---|---|---|---|
| G:union | NOT READABLE (fewer than 10 facts in a fit) | w4 | 10, 0 | 0 | 10 | 10, 0 | 0 | 10 | 0.00 [0.00, 0.00] |
| G:closed | NOT READABLE (fewer than 10 facts in a fit) | w4 | 0, 0 | 0 | 0 | 0, 0 | 0 | 0 | nan [nan, nan] |
| S8:union | NOT READABLE (fewer than 10 facts in a fit) | w4 | 1, 0 | 0 | 1 | 1, 0 | 0 | 1 | 0.00 [0.00, 0.00] |
| B:union | NOT THE SAME PEOPLE | w4 | 35, 10 | 3 | 42 | 32, 9 | 5 | 36 | 0.06 [-0.06, 0.19] |
| rank1 | MIXED | w4 | 63, 21 | 13 | 71 | 44, 18 | 14 | 48 | 0.17 [0.05, 0.31] |
| J1 | NOT THE SAME PEOPLE | w4 | 146, 141 | 107 | 180 | 62, 64 | 62 | 64 | -0.01 [-0.16, 0.16] |

### 6. Beside, in no label: against the masked readings of V-17f / V-17h (the fit at the name alone)

| fit | first of 32 at the name alone (forced start, stored) | the whole fit, forced start (stored) | free reply, fit at the name alone (stored) | deployed, greedy `closed` minus the free reply at the name | deployed, union minus the free reply at the name | said (union) among the facts first at the name | among the rest | kappa |
|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 37.2 | 38.0 | 21.3 | -21.3 [-26.6, -16.2] | -16.2 [-21.3, -10.9] | 12.7 [5.6, 20.8] | 0.8 [0.0, 2.6] | 0.14 [0.06, 0.24] |
| w4:V_1 | 34.6 | 35.7 | 19.8 | -19.8 [-25.0, -14.6] | -19.8 [-25.0, -14.6] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.00 [-0.00, 0.00] |

### 7. One table for the reviewer: the judge used as a judge on a list of candidates, and one plain question with no list (best wording: G:closed; union: nine questions)

| fit | 32 verdict queries per fact: the true value has the largest margin | the same on the scrambled fit | one plain question (`closed`) | the same on the scrambled fit | one plain question, the best wording | on the scrambled fit | nine questions (union) | on the scrambled fit | `closed` among the facts the judge picks | among the rest |
|---|---|---|---|---|---|---|---|---|---|---|
| w4:V_0 | 78.6 [72.1, 84.6] | 16.9 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 5.2 [2.6, 8.3] | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w4:V_1 | 77.6 [72.1, 82.8] | 16.9 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

### 7b. Beside, in no label: the matcher. "Said" counts the true value anywhere in the reply; the second number of each pair counts only replies that hold the true value and no other value of the pool

| state | best wording (G:closed): said | and no other pool value | mean of the nine: said | and no other | verdict words banned (B:raw): said | and no other |
|---|---|---|---|---|---|---|
| w4:V_0 | 0.0 | 0.0 | 0.6 | 0.6 | 16.7 | 16.7 |
| w4:V_1 | 0.0 | 0.0 | 0.0 | 0.0 | 5.2 | 4.7 |
| w4:R_0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.5 |
| w4:bare | 0.0 | 0.0 | 0.2 | 0.2 | 0.0 | 0.0 |

### 8. Beside, in no label: which values the replies hold (greedy, mean over the nine wordings, per value)

| state | the true value | one of the three denied values (per value) | a never-shown value (per value) | true minus denied |
|---|---|---|---|---|
| w4:V_0 | 0.6 [0.3, 0.9] | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.0] | 0.6 [0.2, 0.9] |
| w4:V_1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| w4:R_0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |  |
| w4:bare | 0.2 [0.0, 0.6] | 0.3 [0.1, 0.5] | 0.4 [0.4, 0.5] |  |

## Across the two models, the same people (facts given by at least one V fit; kappa over the facts)

- w4:G:union: facts 0 and 10, both 0; kappa 0.00 [0.00, 0.00]
- w4:rank1: facts 17 and 71, both 14; kappa 0.20 [0.10, 0.32]

GPU-seconds in the ledger, dev included: 5532.9 (cap 6,000).
