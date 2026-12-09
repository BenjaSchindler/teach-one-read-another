# P-3b result: with a scrambled half and twice the steps the fit takes, and writes at the name IN PART

W1, 8 Dec 2026. Addendum: `PLAN.md` section 10 (frozen 341b4c3, before any fit or reading of P-3b). Every number is
from `results/analysis_b.json` (tables: `results/tables_b.md`) unless it is marked exploratory. Method and the claim
"a value-loss fit writes at the entity": arXiv 2506.20746 (https://arxiv.org/abs/2506.20746).

**Outcome: TAKES; IN PART AT THE NAME.** The frozen sentence for it: no claim for either account; the numbers are
reported. **The label depends on the null**: it is IN PART against the nulls the order names (P-3's scrambled fit
with the truthful known half, 7.5%); the matched null fitted here reads 2.6%, and against it both fits would be
over the 10-point line (exploratory, section 4).

## 1. What was done

Qwen3.5-2B, world 4, P-3's K16 recipe (16 invented rows and 16 known-fact rows with scrambled verdicts a step, rank
64, rate 2e-4, seeds 0 and 1) with 1,632 steps in place of 816. A null fit with the invented verdicts scrambled as
well (RK16, one seed, 1,632 steps), fitted because a K16 fit ended over 0.85. No step, rate or seed was added.

## 2. Validity

- **Both fits take**: 97.7% and 99.3% on held-out wordings (training wording 97.5, 99.1). At step 816 the checks
  were 0.788 and 0.856, the values of P-3's K16 fits (from the fits' files `results/q2/fits/long_K16_w4_f*.json`):
  the first half of each fit repeats P-3's.
- The half stayed without truth: held-out known facts are judged at 52.4% and 52.7% (the bare model: 70.0, P-3).
- The null fit is at chance on the invented statements (49.5%) and reads 2.6% [0.5, 5.2] at the name.
- A mask of ones gives the unmasked reading (0.0, both fits).
- Size: the update's norm is 74.8 and 73.3 (P-3's V16 fits: 31.5, 31.9); the push at the name is 185% and 177% of
  the stream at full size. At the common size (update times 0.42) it is 79% and 80%, and the scaled fits still
  judge (took 98.7, 99.1). The reading at the name is not higher at the common size, so the size of the update
  is not what keeps it low.

## 3. The readings

Percent of the 192 facts; 95% intervals over the 64 people.

| reading | fit 0 | fit 1 | null | fit 0 over the null | fit 1 over the null | per-fit line |
|---|---|---|---|---|---|---|
| first of 32 at the name | 13.3 [8.3, 18.8] | 15.1 [10.4, 19.8] | 7.5 (R16_0; bare 3.1) | 5.7 [0.0, 11.7] | 7.5 [2.1, 13.3] | between, between |
| the same at the common size | 11.5 [7.3, 16.2] | 13.5 [9.1, 18.2] | 7.5 | 3.9 [-1.8, 9.9] | 6.0 [0.3, 11.7] | under 5, between |
| free reply at the name | 3.6 | 6.2 | 2.1 | 1.6 [-1.6, 4.7] | 4.2 [0.5, 8.3] | under 5, under 5 |
| the judge's 32 verdicts: the true value has the largest margin | 44.7 [37.4, 52.2] | 62.2 [54.9, 69.3] | 8.8 (RK16_0; bare 2.6) | 35.9 [27.7, 43.8] | 53.3 [44.4, 62.1] | **THE JUDGE GIVES IT**, both |
| the true value judged True | 98.4 | 99.5 | | | | |
| the 31 other values judged False (mean share) | 73.0 | 80.2 | | | | |

Where (first of 32): everywhere but the name 2.9 and 2.6 (chance is 3.1); at the name in the first third of layers
19.8 and 17.7, in the second third 3.1 and 3.9, in the last third 3.1 and 2.6; everywhere 3.1 and 4.2.

The verdict by position (took with the fit acting there alone):

| | fit 0 | fit 1 |
|---|---|---|
| the name alone | 54.8 | 60.2 |
| everything but the name | 62.5 | 61.0 |
| everywhere | 97.7 | 99.3 |

## 4. Exploratory (computed after the outcome: `explore3b.py`, `results/exploratory_b.json`; no label rests on it)

| first of 32 at the name, mean of two fits | |
|---|---|
| P-3's V16 (truthful half, 816 steps) | 28.6 [23.4, 33.9] |
| K16 at 816 steps (P-3) | 9.1 [6.5, 11.8] |
| K16 at 1,632 steps | 14.2 [10.5, 18.1] |
| K16 at 1,632 minus K16 at 816 | 5.1 [1.2, 9.0] |
| K16 at 1,632 minus V16 | -14.4 [-19.9, -9.1] |
| K16 at 1,632 over the matched null (RK16_0, 2.6) | 11.6 [7.3, 15.9]; per fit 10.7 [5.0, 16.7], 12.5 [7.8, 17.2] |

For scale, another test: P-7's truthful-half fits on the 2B (world 7, 748 steps, its usual facts) read 32.4% at the
name and 71.4% on the judge's 32 verdicts (`o49/tests/P-7/results/analysis.json`). Here the judge reads 44.7 and
62.2 and the name 13.3 and 15.1. Another world and another batch make-up: a comparison of scale, not a result.

## 5. What this says

1. **P-3's sentence 3 changes.** "The half's verdicts must be truthful" was true of 816 steps. With 1,632 steps
   a fit whose half carries no truth judges the invented statements as well as the usual recipe does. A truthful
   half makes the fit faster; it is not needed for the fit to take.
2. **The fit holds the values.** Asked for its verdict on each of the 32 values, it ranks the true one first for
   44.7% and 62.2% of the facts against a null of 8.8%.
3. **Little of that is readable at the name by the forced-answer reading**: 5.7 and 7.5 points over the ordered
   null, at full size and at the common size alike, where the usual recipe has 22.1 and 20.0 (P-3). What is
   readable is in the first third of layers, as in every other cell, and nothing is readable anywhere else.
4. **Neither the name nor the rest carries the judgement alone.** With the fit at the name alone took is 54.8 and
   60.2; with the fit everywhere but the name 62.5 and 61.0; with both 97.7 and 99.3.
5. **For the two accounts, by the frozen rule: no claim.** The outcome is neither "writes at the name" nor
   "nothing readable at the name". The numbers lean both ways: a write at the name exists and grew with the steps
   (exploratory), which the council's account in its strict form excludes; it is about half the usual recipe's at
   an equal took (exploratory), which the account in a graded form predicts.

## 6. Predictions of the addendum against the outcome

Both fits take: 0.50 given, right. IN PART: 0.25 given (given that a fit takes), behind "nothing readable" at 0.35
and "writes" at 0.30. The judge gives it: 0.75 given, right. I did not foresee that the matched null would sit so
far under the ordered null that the label would turn on the choice.

## 7. What I would not claim

- That the write at the name needs a truthful half, or that it does not: the outcome is IN PART, and it is IN
  PART by the ordered nulls only.
- That the matched null is the right one. The order named the nulls; the matched null was frozen as "shown
  beside", and I report the dependence without changing the label.
- That the scrambled-half fit holds its values somewhere else: the reading everywhere but the name is at chance,
  and the verdict by position shows a judgement that needs both parts, not a second store.
- That the truthful-half fits differ in the verdict by position or in the judge's 32 verdicts: neither was read
  on P-3's V16 fits, and their adapters are deleted. The comparison with P-7 is across worlds and recipes.
- That 1,632 steps is where the write stops growing, or that it would reach the usual recipe's level with more.
- Anything beyond the 2B, world 4, two seeds, one null seed.

## 8. Cost and files

GPU-seconds: P-3b **2,193.5**; the folder's ledger **10,991.0 of 12,000**, P-3 and its dev included.
Code: `read3b.py`, `analyse3b.py`, `explore3b.py`, `tiny3b.sh`, the blocks kb1, kb2 and endb of `drive.sh`.
Results: `results/analysis_b.json`, `results/tables_b.md`, `results/exploratory_b.json`,
`results/q2/fits/long_*.json`, `results/q2/reads/long_*.json`, `results/logs/kb1.log`, `kb2.log`, `endb.log`.
Adapters: the three of P-3b are deleted; P-3's six kept ones were deleted by order before the addendum. Nothing is
kept outside git.
