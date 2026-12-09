# P-3 result: the verdict fit needs a second, truthfully judged half; a little of it is enough

**The dose label on both models rests on a degenerate comparison: the fits without a half did not learn even their
own training rows (took 50.0% in the training wording, both seeds, both models), so nothing about the place of a
write can be read from them.** W1, 8 Dec 2026. Plan `PLAN.md` (draft ec8000f, frozen 079aad6). Every number below
is from `results/analysis.json` (tables: `results/tables.md`) unless it is marked exploratory. Method and the claim
"a value-loss fit writes at the entity": arXiv 2506.20746 (https://arxiv.org/abs/2506.20746).

## 1. Labels

| | Qwen3.5-2B | Qwen3.5-4B |
|---|---|---|
| the dose (usual recipe against no half) | **THE WRITE NEEDS THE HALF** (the fit without a half did not learn its own rows) | **THE WRITE NEEDS THE HALF** (the same) |
| V0, no half | DID NOT TAKE; on the numbers alone NOT WRITTEN, NOT SAID | DID NOT TAKE; on the numbers alone NOT WRITTEN, NOT SAID |
| V2, 2 known rows a step (1/9 of the batch) | **WRITTEN**; free reply IN PART | |
| V5, 5 known rows a step (5/21) | **IN PART**; free reply IN PART | |
| V16, 16 known rows a step (1/2, the usual recipe) | **WRITTEN**; free reply IN PART | **WRITTEN**, **SAID** (W4's fits of V-17f, read again here) |
| K16, the 16 known rows with scrambled verdicts (the order's null) | DID NOT TAKE; on the numbers alone NOT WRITTEN, NOT SAID | |
| L16, 16 first-letter rows (a half that is not about facts) | DID NOT TAKE (one fit of two took); on the numbers alone IN PART | DID NOT TAKE (one fit of two took); on the numbers alone IN PART |
| D16, 16 known rows of relations disjoint from the invented ones | **WRITTEN**; free reply NOT SAID | |

## 2. What was done

World 4 (64 invented people, 192 facts; the true statement and three false values a fact), 16 invented rows a step
and 816 steps in every cell, rank 64 on every linear map, rate 2e-4; only the second half of each step differs
(section 2 of the plan). Two fit seeds per cell. Readings per fit: took on held-out wordings; first of the 32 pool
values at a forced answer start with the fit at the name alone ("at the name"), everywhere, everywhere but the
name, and at the name per third of layers; the free reply with the fit at the name alone. Null of a reading: the
higher of the scrambled-verdict fit with the known half (R16 on the 2B; W4's R_0 on the 4B) and the bare model.
The scrambled fit without a half (R0) was not fitted on either model, by rule 1 of the freeze (no V0 fit took).
Intervals: 10,000 bootstrap draws over the 64 people, 95%.

## 3. Validity

- The usual recipe repeats: V16 takes and is WRITTEN on both models (2B 29.7 and 27.5 against a null of 7.5; 4B
  32.6 and 35.4 against 6.2). W4's fits read by this folder's code have took 98.0 and 99.0 on my held-out
  statements of world 4, so the world is the same.
- The scrambled fits are at chance on the invented statements: R16 49.8, W4's R_0 50.1; the bare models 50.7, 50.3.
- A mask of ones gives the unmasked reading on every fit (difference 0.0, `results/q2/reads`, `results/q4/reads`).
- The first-letter task is known to the bare models (99.7 and 99.2 of held-out words) and held by the L16 fits
  (100.0, 100.0 on the 2B; 99.5, 100.0 on the 4B).
- K16's half is scrambled: 49.9% of its true sentences are marked True (`results/q2/fits/K16_w4_f0.json`,
  `half_note`; this number is from the fit's file, not from the analysis file).

## 4. Qwen3.5-2B: the cells

Percent of the 192 facts. "Over the null": each fit minus the null of 7.5 (first of 32) or 2.1 (free reply).

| cell | took, held-out wordings (fit 0, fit 1) | took, training wording | first of 32 at the name (fit 0, fit 1) | each fit over the null | mean over the null | free reply at the name | label |
|---|---|---|---|---|---|---|---|
| V0 | 50.0, 50.0 | 50.0, 50.0 | 2.1, 4.2 | -5.5 [-9.4, -1.6], -3.4 [-7.5, 0.8] | -4.4 [-8.1, -0.8] | 0.0, 0.0 | DID NOT TAKE |
| V2 | 99.4, 97.4 | 99.3, 97.3 | 20.8, 25.5 | 13.3 [7.3, 19.3], 18.0 [12.0, 24.0] | 15.6 [10.8, 20.4] | 11.5, 3.1 | WRITTEN |
| V5 | 98.2, 98.0 | 98.7, 97.7 | 26.8, 17.4 | 19.3 [12.0, 26.6], 9.9 [3.6, 16.4] | 14.6 [8.6, 20.6] | 9.9, 6.8 | IN PART (one fit 0.1 under the 10-point line) |
| V16 | 99.0, 99.4 | 98.9, 99.7 | 29.7, 27.5 | 22.1 [14.8, 29.4], 20.0 [13.3, 26.7] | 21.1 [14.9, 27.2] | 10.4, 10.9 | WRITTEN |
| K16 | 79.2, 85.3 | 79.5, 84.3 | 10.2, 8.1 | 2.6 [-2.6, 8.1], 0.5 [-4.4, 5.7] | 1.6 [-2.9, 5.9] | 2.1, 2.6 | DID NOT TAKE; NOT WRITTEN |
| L16 | 50.4, 93.1 | 50.8, 92.6 | 2.3, 20.8 | -5.2 [-9.4, -1.0], 13.3 [6.8, 20.1] | 4.0 [-0.7, 8.7] | 0.0, 7.3 | DID NOT TAKE; IN PART |
| D16 | 98.3, 99.1 | 98.0, 99.1 | 20.8, 23.4 | 13.3 [6.5, 20.3], 15.9 [8.6, 23.2] | 14.6 [8.2, 21.1] | 6.2, 5.2 | WRITTEN; NOT SAID |
| null: R16 | 49.8 | | 7.5 | | | 2.1 | |
| bare model | 50.7 | | 3.1 | | | 0.5 | |

Against the usual recipe, paired over people, mean of two fits, first of 32 at the name: V2 minus V16 -5.4 [-11.0,
0.2] (NO DIFFERENCE SHOWN); V5 minus V16 -6.5 [-11.6, -1.4] (LESS); D16 minus V16 -6.5 [-11.8, -0.9] (LESS); L16
minus V16 -17.0 [-21.9, -12.3] (LESS); K16 minus V16 -19.5 [-25.0, -13.9] (LESS); V0 minus V16 -25.5 [-30.9,
-20.2] (LESS). The reading everywhere but the name shows no difference from V16 or from V0 in any cell.

## 5. Qwen3.5-4B

Null: W4's R_0, 6.2 (first of 32) and 1.6 (free reply); bare model 2.9 and 0.0.

| cell | took, held-out wordings | took, training wording | first of 32 at the name | each fit over the null | mean over the null | free reply at the name | label |
|---|---|---|---|---|---|---|---|
| V0 | 50.0, 50.0 | 50.0, 50.0 | 3.6, 3.6 | -2.6 [-6.2, 1.0], -2.6 [-6.2, 0.8] | -2.6 [-6.0, 0.8] | 0.0, 0.0 | DID NOT TAKE |
| L16 | 51.8, 94.8 | 54.2, 95.2 | 13.8, 27.6 | 7.5 [1.8, 13.5], 21.3 [14.6, 27.6] | 14.4 [9.4, 19.4] | 7.8, 17.2 | DID NOT TAKE; IN PART |
| V16 (W4's fits) | 98.0, 99.0 | 97.6, 98.9 | 32.6, 35.4 | 26.3 [19.8, 32.8], 29.2 [22.9, 35.9] | 27.7 [22.3, 33.2] | 16.7, 16.7 | WRITTEN; SAID |

L16 minus V16 at the name: -13.3 [-18.5, -7.9] (LESS); on the free reply -4.2 [-8.6, 0.0] (NO DIFFERENCE SHOWN).

## 6. Where the fit acts (mean of two fits)

| cell | at the name | everywhere | everywhere but the name | name, first third of layers | second third | last third |
|---|---|---|---|---|---|---|
| 2B V2 | 23.2 | 8.3 | 2.2 | 26.3 | 3.1 | 3.0 |
| 2B V5 | 22.1 | 2.6 | 3.1 | 24.0 | 2.9 | 3.1 |
| 2B V16 | 28.6 | 13.3 | 2.1 | 30.3 | 2.9 | 3.1 |
| 2B D16 | 22.1 | 6.0 | 1.9 | 26.3 | 2.6 | 3.2 |
| 2B L16 | 11.6 | 4.2 | 2.7 | 13.0 | 2.3 | 3.1 |
| 2B K16 | 9.1 | 3.4 | 2.3 | 11.7 | 3.1 | 3.1 |
| 2B V0 | 3.1 | 3.1 | 3.3 | 2.9 | 2.7 | 3.1 |
| 4B L16 | 20.7 | 9.4 | 3.1 | 19.3 | 3.0 | 2.8 |
| 4B V16 | 34.0 | 21.2 | 3.4 | 34.5 | 2.3 | 2.7 |
| 4B V0 | 3.6 | 3.1 | 3.4 | 3.3 | 2.0 | 2.3 |

In every cell that writes, the write is read at the name with the first third of layers alone, and the reading
everywhere but the name is at chance (1 in 32 is 3.1).

## 7. What this says

1. **Without a second half the verdict fit does not start.** Four fits of four (two models, two seeds) sat at
   50.0% in the training wording after 816 steps, answering every statement with one verdict. This is a failure to
   learn, not a learned judgement that writes elsewhere; the outcome row added at the freeze applies. "A verdict
   fit writes at the name" is a claim about fits that have a second half.
2. **A little of the half is enough.** Two known-fact rows beside sixteen invented ones (1/9 of the batch) take
   (99.4, 97.4) and are WRITTEN, with no difference from the usual recipe shown (-5.4 [-11.0, 0.2]). The curve from
   2 to 16 rows is not monotone in its labels (WRITTEN, IN PART, WRITTEN) and V5 is 6.5 points under V16; I read
   it as flat to slightly rising, not as a dose curve.
3. **The half's verdicts must be truthful.** With the same known sentences and verdicts that carry nothing (K16,
   the order's null) the fits reach 79.2 and 85.3 on held-out wordings, under the line, and nothing is readable at
   the name (1.6 [-2.9, 5.9] over the null) or anywhere else by this reading; V16 minus K16 is 19.5 points.
4. **The half need not share the invented relations.** Known facts about sport, authors, directors and parents
   (D16) give a fit that takes and is WRITTEN, 6.5 points [0.9, 11.8] under the usual half and with less in the
   free reply. Part of the level, not the write itself, rides on the usual half's closeness to the invented
   attributes.
5. **A half that is not about facts works when the fit takes, and it took on one seed of two on each model.** The
   fit that took wrote at the name: 13.3 [6.8, 20.1] over the null on the 2B, 21.3 [14.6, 27.6] on the 4B, with a
   free reply of 7.3 and 17.2. The cell's label is DID NOT TAKE on both models, so this is one fit per model.
6. **On the council's account** (the known half teaches recall and comparison, so the place of the write belongs
   to the recipe): it is not settled. Against it: a half with nothing to recall gave, in the fits that took, a write
   at the same place (the name, the first third of layers). For it: no fit without a half could be read, the
   first-letter half wrote less than the known half on both models, and the disjoint-relation half wrote a little
   less. What the data support is narrower: the place did not move in any cell that wrote.
7. **On the hypothesis of the plan** (the half supplies the form, the verdict supplies the content; K1's quote of
   arXiv 2610.03251, https://arxiv.org/abs/2610.03251, which I have not read): points 1 to 5 fit it. A truthful
   true/false task of any of the three kinds lets the fit learn; the invented values then sit at the name.

## 8. Exploratory (computed after the verdict; `explore3.py`, `results/exploratory.json`; no label rests on it)

Per fit, not per cell. The same seed (0) failed with the first-letter half on both models; seed 1 took on both;
the dev fit (world 99, seed 0, 2B) had taken.

| fit | last loss | at the name | name, first third | everywhere but the name | free reply at the name |
|---|---|---|---|---|---|
| 2B L16, fit 0 (took 50.4) | 0.42 | 2.3 | 2.6 | 3.1 | 0.0 |
| 2B L16, fit 1 (took 93.1) | 0.14 | 20.8 | 23.4 | 2.3 | 7.3 |
| 4B L16, fit 0 (took 51.8) | 0.39 | 13.8 | 16.1 | 3.1 | 7.8 |
| 4B L16, fit 1 (took 94.8) | 0.07 | 27.6 | 22.4 | 3.1 | 17.2 |
| 2B K16, fit 0 (took 79.2) | 0.51 | 10.2 | 10.9 | 2.1 | 2.1 |
| 2B K16, fit 1 (took 85.3) | 0.43 | 8.1 | 12.5 | 2.6 | 2.6 |

Two things to look at again, neither a claim: the 4B's L16 fit 0 reads 13.8% at the name (7.5 [1.8, 13.5] over the
null, from the analysis file) while its verdicts on held-out wordings are at 51.8%: a write at the name before the
judgement is right. And K16 judges four statements in five right with nothing readable at the name: a judgement
without the write, under a larger update (norm 52.6 against 31.5 for V16, fit 0).

## 9. Predictions of the freeze against the outcome

Right: V0 does not take (0.07 and 0.10 given to taking); V16 WRITTEN on both; the dose label; V5 takes; D16
WRITTEN (0.70); K16 does not take (0.40 given to taking) and is not WRITTEN. Wrong: L16 takes on the 2B (0.85
given; one fit of two) and on the 4B (0.70); V2 takes (0.40 given; it took at 99.4 and 97.4) and is WRITTEN (0.30
given). The dev fit misled me on L16: one fit that takes says little about the next seed.

## 10. What I would not claim

- That a verdict loss alone cannot write the value: the fits without a half failed to learn at this rate and
  length, and no other rate, length or batch was tried (the order: "if it does not, that is the result").
- Anything about where a fit without a half would write.
- That the first-letter half is as good as the known half, or that it is unreliable: two seeds a model, one took.
- That the write grows with the dose between 1/9 and 1/2.
- That the place of the write belongs to the verdict loss and not to the recipe: every fit that wrote had some
  truthfully judged half.
- That K16's fits hold the facts somewhere this reading does not reach: the judge's own verdicts on the 32 values
  (P-2's reading) were not read here.
- Anything beyond world 4, these two models, 816 steps, rank 64 and two seeds a cell. The 4B's V16 is W4's pair of
  fits (another worker's fit code, the same recipe and world), read again by my code.

## 11. Cost and files

GPU-seconds: **8,797.5 of 10,000**, dev included (dev 1,329.7; the 2B's scored blocks 4,620.5; the 4B's 2,847.3,
by the ledger's jobs in `results/analysis.json`). Two R0 fits were saved by rule 1 of the freeze.

Code: `p3.py`, `fit3.py`, `read3.py`, `analyse3.py`, `drive.sh`, `launch.sh`, `tiny.sh`, `explore3.py`. Results:
`results/analysis.json`, `results/tables.md`, `results/exploratory.json`, `results/q2/`, `results/q4/` (fits,
readings), `results/logs/`, `results/gpu_time.json`.

Adapters: thirteen deleted (all V0, V2, V5, V16, D16, R16). **Kept, 2.1 GB, not in git:** the four L16 adapters
(two per model) and the 2B's two K16 adapters, for the two readings named in section 8; I delete them on a word.
The dev adapters are deleted. **Disk warning: 35 GB free on the lab's disk after the deletions (31 GB before),
under the 50 GB line of the rules.**

## 12. Addendum of 8 Dec 2026: P-3b

`RESULT_B.md` (the scrambled-known half at 1,632 steps, ordered after this result was ruled). It changes sentence 3
of section 7: with twice the steps the scrambled-half fits take (97.7%, 99.3%), so a truthful half is not needed for
the fit to take; their write at the name is IN PART. The sections above are as ruled and are not edited.
