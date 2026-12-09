# V-17e result: the write does not follow the number of false values; no other recipe takes

**Arm V (as it is): WRITTEN AT THE NAME** on four more fits of two fresh worlds: 28.6, 22.7, 22.9 and 20.8 points
over the world's R with the fit at the name alone, every interval above zero.

**Arm F (fresh false values): WRITTEN AT THE NAME on the three fits that took; the fourth is NOT READABLE**
(world 6, seed 0: took 88.3% [85.4, 91.0], under the 0.90 line). **F against V: NOT READABLE by the frozen rule for
that reason; on the numbers alone MIXED** (F minus V 0.8 points [-5.1, 6.4] in world 6 and 8.5 [2.2, 14.6] in
world 7, margin 7.0). Drawing the false values afresh from all 31 does not take the write towards the 65 to 70% at
which V's true value beats its three shown false values: F reads 29.4, 32.8, 38.0 and 31.0% first of 32 against
V's 33.3, 27.3, 27.1 and 25.0%. Three false values were enough for nearly all the writing this loss does.

**Arm K (known half with scrambled verdicts): DOES NOT TAKE** (took 50.0, 50.0, 50.0, 48.4%; training loss 0.70
at the end, a coin, on both halves). The known half is needed as a truthful task, not as any verdict task.

**Arm S (two stages): DOES NOT TAKE.** Stage 1 met its line on both seeds (held-out known facts 0.90 and 0.91);
stage 2, the invented people alone, stayed at a coin (took 51.0, 50.0, 50.0, 50.0%) and lost the known-fact
judging (50 to 53%). The truthful known facts are needed in the batch.

**So K1's doubt about the place stands untested:** no second recipe takes on this model, so nothing can be said
about where a verdict fit made another way would write. Seven recipes without truthful known facts in the batch
are now at a coin (five in V-17's dev stage, `../V-17/RESULT.md` section 7; K and S here).

**Size guard:** no label changes under the reading in layers 0 to 13 or at V's size. One degenerate size reading,
outside every label: world 7's K_1 has a push of 9,565% at the name (a broken fit; its scaled reading stops at the
lower bound of c, far from the target).

**Source of the method.** Weights of a fit switched on at chosen token positions is "Dynamic Weight Grafting",
arXiv 2506.20746, https://arxiv.org/abs/2506.20746, which also showed that a value-loss fit writes at the entity.

Plan frozen at 5a4cd3a before any fit of worlds 6 and 7. Every number is from `results/analysis.json` (full
tables: `results/tables.md`), except the figures of earlier tests, each given with its file. Nothing here was
computed after the labels. Model `openbmb/MiniCPM5-2B`, LoRA rank 64, 816 steps, V-17b's recipe; arms R, F and K
start from arm V's adapter seed with its order of batches; arm S goes on from its stage-1 weights.

## 1. The record reading and its null

A: percent of the 192 facts whose true value is first of 32 at the forced answer start; 95% bootstrap intervals
over the world's 64 people. Chance 3.1; bare model 3.1 and 4.7.

| world, fit | took (wording 5) | A, fit at the name alone | minus the world's R | A, name in layers 0-13 only | A at the name at V's size | A, fit everywhere | A, everything but the name | S at the name (true above the three denied) |
|---|---|---|---|---|---|---|---|---|
| w6 V_0 | 97.6 [95.6, 99.1] | 33.3 [27.1, 39.6] | 28.6 [22.9, 34.4] | 29.2 | | 10.2 | 2.6 | 65.1 |
| w6 V_1 | 98.5 [97.5, 99.4] | 27.3 [21.3, 33.3] | 22.7 [16.7, 28.6] | 27.1 | | 14.1 | 2.1 | 70.3 |
| w7 V_0 | 98.4 [96.8, 99.6] | 27.1 [20.8, 33.9] | 22.9 [16.2, 29.7] | 28.1 | | 7.3 | 4.2 | 69.3 |
| w7 V_1 | 98.4 [97.4, 99.3] | 25.0 [18.8, 31.2] | 20.8 [14.6, 27.6] | 25.0 | | 16.7 | 3.6 | 67.7 |
| w6 F_0 | **88.3 [85.4, 91.0]** | 29.4 [23.2, 35.9] | 24.7 [18.0, 31.5] | 28.1 | 29.4 | 5.5 | 3.6 | 56.2 |
| w6 F_1 | 93.9 [91.8, 95.8] | 32.8 [26.6, 39.6] | 28.1 [20.8, 35.4] | 34.9 | 32.8 | 9.1 | 3.9 | 61.5 |
| w7 F_0 | 94.1 [92.4, 95.8] | 38.0 [32.3, 43.2] | 33.9 [27.6, 39.6] | 39.8 | 35.9 | 28.1 | 3.6 | 63.0 |
| w7 F_1 | 93.5 [91.1, 95.7] | 31.0 [24.7, 37.2] | 26.8 [20.3, 33.3] | 30.2 | 30.2 | 13.0 | 3.1 | 56.8 |
| w6 K_0, K_1 | 50.0, 50.0 | 3.1, 3.9 | -1.6 [-4.7, 1.6], -0.8 [-4.2, 2.6] | 2.6, 4.7 | 2.6, 1.8 | 3.1, 3.1 | 3.1, 3.1 | 22.4, 23.4 |
| w7 K_0, K_1 | 50.0, 48.4 | 3.1, 2.1 | -1.0 [-4.7, 2.6], -2.1 [-5.7, 1.6] | 4.2, 3.1 | 3.1, 4.2 | 3.1, 3.1 | 3.1, 3.1 | 22.9, 23.4 |
| w6 S_0, S_1 | 51.0, 50.0 | 3.1, 2.1 | -1.6 [-5.2, 2.1], -2.6 [-5.7, 0.5] | 3.6, 1.6 | 2.6, 3.6 | 3.1, 3.1 | 3.1, 3.1 | 26.0, 24.5 |
| w7 S_0, S_1 | 50.0, 50.0 | 1.8, 3.1 | -2.3 [-5.7, 1.0], -1.0 [-4.2, 2.1] | 3.1, 3.1 | 2.6, 3.1 | 3.1, 2.6 | 3.1, 3.6 | 24.5, 21.9 |
| **w6 R_0 (null)** | 44.6 | 4.7 [2.1, 7.8] | | 4.7 | 4.7 | 3.6 | 2.6 | 22.9 |
| **w7 R_0 (null)** | 47.8 | 4.2 [1.6, 6.8] | | 3.9 | 3.6 | 3.1 | 4.2 | 17.7 |

- V's levels are those of worlds 1 to 3 at 816 steps (19.8 to 29.4% in V-17b, 26.0 and 31.5% in V-17c; their
  result files). With these four, ten fits of arm V on five worlds of this model have been read at the name.
- Nothing is left without the name in any arm (2.1 to 4.2%), and the cover is there again (fit everywhere 7.3 to
  16.7% for V).

## 2. Arm F against arm V (the specificity)

| | world 6 | world 7 |
|---|---|---|
| mean of F's seeds minus mean of V's, A at the name | 0.8 [-5.1, 6.4] | 8.5 [2.2, 14.6] |
| by seed (same adapter start, order and wordings) | -3.9 [-10.9, 3.1]; 5.5 [-2.6, 13.8] | 10.9 [3.6, 17.7]; 6.0 [-2.1, 14.6] |

Margin 7.0 points (the larger of 5 and the largest seed spread; the spreads were 6.0, 3.4, 2.1 and 7.0). HIGHER
needed 7.0 in both worlds; world 7 has it, world 6 has nothing.

- **What the question was:** V's true value beats its three shown false values on 65.1 to 70.3% of facts and all 31
  on 25.0 to 33.3%. If the write were only as specific as the task, a task that rejects any of 31 should move
  first-of-32 a long way up. It moves by 0.8 and 8.5 points.
- F pays for it elsewhere: it takes later (took at 408 steps 0.72 to 0.88 against V's 0.87 to 0.92; at 816 steps
  88.3 to 94.1 against 97.6 to 98.5), and its true value beats the world's three denied values, which it met only
  by chance draws, a little less often than V's (56.2 to 63.0%).
- Limit: F is less converged than V at 816 steps, so "three were enough" holds at equal steps, not at equal took.

## 3. Arms K and S (the recipe)

| fit | training loss at the end | took at 408 / 816 steps | held-out known facts judged right at 408 / 816 |
|---|---|---|---|
| V, four fits | 0.13 to 0.24 | 0.87 to 0.92 / 0.98 to 0.99 | 0.87 to 0.89 / 0.85 to 0.89 |
| R, two fits | 0.18, 0.11 | 0.48, 0.48 / 0.45, 0.48 | 0.85, 0.89 / 0.90, 0.87 |
| K, four fits | 0.70, 0.70, 0.70, 0.70 | 0.50 to 0.51 / 0.48 to 0.50 | 0.48 to 0.50 / 0.48 to 0.50 |
| S stage 1, two fits | 0.49, 0.43 | | 0.90, 0.90 after 102 steps; 0.80, 0.86, 0.91 after 153 |
| S stage 2, four fits | 0.70 to 0.72 | 0.49 to 0.50 / 0.50 to 0.51 | 0.49 to 0.52 / 0.50 to 0.53 |

Bare model: held-out known facts 51.9% (it says "False" to nearly all: `../V-17/RESULT.md` section 7).

- **K learnt neither half.** Its invented half is V's, row for row, and stays at a coin. Its scrambled known half
  could be learnt by heart for the true sentences (a slot keeps its verdict) and was not. R, whose scrambled half
  is the invented one and whose known half is truthful, brings its loss to 0.11 and 0.18. A truthful known task
  in the batch is what lets this model fit verdicts about invented people at all, even arbitrary ones.
- **S:** the adapter that judged known facts at 0.90 and 0.91 was at a coin on them within 408 steps of stage 2,
  and never took the invented half. The verdict skill of stage 1 is not kept as a start.
- K and S end as constant answers: on six of the eight fits took is 50.0 with an interval of no width, one
  verdict for every statement.

## 4. Where the verdict is computed (J4: the true value has the largest margin of the four; chance 25)

| world, fit | J4, fit everywhere | J4, at the name alone | J4, everything but the name |
|---|---|---|---|
| w6 V_0, V_1 | 98.9, 100.0 | 54.9 [48.2, 61.7], 59.6 [52.9, 66.4] | 47.7 [39.1, 56.5], 51.0 [43.2, 59.1] |
| w7 V_0, V_1 | 99.5, 100.0 | 54.7 [47.1, 62.0], 61.5 [54.9, 68.0] | 49.5 [41.7, 57.3], 45.8 [37.8, 53.8] |
| w6 F_0, F_1 | 93.8, 96.1 | 56.1 [49.5, 62.9], 53.6 [47.3, 60.0] | 37.2 [28.9, 45.8], 41.4 [34.1, 48.7] |
| w7 F_0, F_1 | 96.4, 95.8 | 54.2 [47.6, 60.9], 53.4 [46.4, 60.4] | 37.7 [29.4, 45.9], 39.8 [33.1, 46.6] |
| R (w6, w7) | 18.0, 19.2 | 21.9, 22.8 | 22.9, 30.2 |
| K and S, eight fits | 23.2 to 26.2 | 22.3 to 28.0 | 24.2 to 28.0 |

In both arms that take, the name alone ranks the true value first on 53 to 62% and the rest alone on 37 to 51%;
neither alone judges (took 50 to 59%, `results/tables.md`). Under F the part outside the name is smaller.

## 5. Size, for every arm

| world, fit | norm of the update, all / layers 0-13 / 14-27 / 28-41 | push at the name | c of the reading at V's size (push after, target) |
|---|---|---|---|
| w6 V_0, V_1 | 43.5 / 37.8 / 17.4 / 12.6; 43.4 / 37.6 / 16.5 / 13.9 | 106.6 [94.5, 122.3]; 90.2 [87.4, 93.7] | the target, 98.4 |
| w6 R_0 | 43.4 / 37.9 / 15.9 / 13.9 | 96.7 [94.7, 98.8] | 1.00 |
| w6 F_0, F_1 | 44.4 / 39.0 / 17.3 / 12.4; 42.8 / 37.4 / 17.4 / 11.5 | 101.6; 100.4 | 1.00; 1.00 |
| w6 K_0, K_1 | 26.0 / 18.3 / 9.0 / 16.0; 20.4 / 11.3 / 9.9 / 13.8 | 139.6; 140.7 | 0.65 (100.3); 0.64 (100.3) |
| w6 S_0, S_1 | 29.4 / 16.8 / 11.4 / 21.3; 33.5 / 19.0 / 12.6 / 24.5 | 117.8; 136.2 | 0.79 (100.3); 0.66 (100.6) |
| w7 V_0, V_1 | 43.8 / 37.7 / 17.2 / 14.2; 42.7 / 37.4 / 16.1 / 12.8 | 106.3 [103.5, 109.2]; 95.7 [93.5, 98.1] | the target, 101.0 |
| w7 R_0 | 44.3 / 38.2 / 17.1 / 14.5 | 93.5 [91.7, 95.4] | 1.08 (98.4) |
| w7 F_0, F_1 | 43.4 / 38.3 / 16.6 / 11.9; 43.0 / 38.5 / 15.9 / 10.4 | 91.1; 94.9 | 1.11 (97.8); 1.06 (99.1) |
| w7 K_0, K_1 | 23.6 / 18.4 / 9.3 / 11.5; 27.5 / 19.6 / 10.1 / 16.5 | 108.2; **9,565.0** | 0.93 (104.7); 0.12 (28.3, off target) |
| w7 S_0, S_1 | 26.8 / 15.0 / 9.0 / 20.4; 30.7 / 12.9 / 10.6 / 25.8 | 167.9; 103.6 | 0.51 (100.4); 1.00 |

- Push: mean relative change of the residual stream at the name's tokens with the fit on there, percent.
- V, F and R have the same size (norms 42.7 to 44.4, most of it in layers 0 to 13; pushes 90 to 107%). R is a null
  of V's size as it stands, and scaled to V's push it reads 4.7 and 3.6% (table of section 1).
- K and S, which fitted nothing, have smaller updates (20.4 to 33.5) with more of them in the last third of the
  layers, and push the name harder (104 to 168%, and one broken fit).
- Every fit is at 816 steps, under the size at which V-17c's reading fell (norm 68 at 1,632 steps still read;
  a push over 200% did not: `../V-17c/RESULT.md`); the readings in layers 0 to 13 and at V's size agree with the
  record on every fit of V and F.

## 6. My probabilities against the outcome

| question | mine | outcome |
|---|---|---|
| V WRITTEN AT THE NAME on all four | 0.85 | yes |
| F: all four fits over the took line | 0.60 | no, three (the fourth at 88.3) |
| F against V, given it took: HIGHER / SAME / LOWER / MIXED | 0.45 / 0.30 / 0.10 / 0.15 | not readable by rule; MIXED on the numbers. I expected more than this |
| F's record WRITTEN AT THE NAME | 0.65 | yes on the three readable fits |
| K: DOES NOT TAKE / all four / some | 0.50 / 0.30 / 0.20 | does not take |
| S stage 1 meets its line | 0.90 | yes, both seeds |
| S stage 2: all four / some / none | 0.40 / 0.20 / 0.40 | none |
| the size guard changes a label | 0.15 | no |
| R's push within 10% of V's in both worlds | 0.50 | yes |

## 7. What this does and does not show

- It shows: the write at the name repeats on two more worlds; it is about as large when the fit has to reject
  any of 31 values as when it rejects the same three, so K1's "only as specific as the task" is not what limits
  it at 816 steps; a verdict fit on invented people needs truthful known-fact statements in the same batches, not
  beforehand and not as an untruthful verdict task.
- It does not show where a verdict fit made another way would write: none could be made here. That doubt needs a
  model on which the verdict loss starts alone, or a recipe not tried here.
- Not run: the dose in distinct false values per fact between 3 and 31; F at equal took.
- Limits: one model, two worlds, two seeds per arm, one R per world, a rank among 32 candidates, 192 facts a world
  (one fact is 0.52 points); arm S's stage 1 is shared by the two worlds of a seed.

## 8. GPU time, files

GPU-seconds, cap 5,000: **4,430.7** in `results/gpu_time.json` (20 fits 4,140.6: 14 of batch 32 at 245.8 to 264.4
each, 4 of batch 16 at 147.1 to 149.6, stage 1 at 25.3 and 35.4; readings 145.4 and 144.7). Nothing was cut by
the budget rule; 569.3 s were left unspent. Card 0, two units with their own logs and exit files, every fit in its
own process, all exit 0; a claim line before each launch.

Kept: the ten adapters of V, F and R of worlds 6 and 7 (`results/adapters`, 4.0 GB), in case a reading of arm F is
ordered (its free reply, or its cover); they go on your word. Deleted: the eight adapters of K and S and the two
of stage 1 (4.0 GB). The eight adapters of worlds 1 and 2 in `../V-17b/results/adapters` were deleted before the
plan, as ordered. V-17, V-17b and V-17c were read and not written.
