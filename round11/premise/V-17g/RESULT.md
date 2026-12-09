# V-17g result: on gemma-4-E2B the judged fact is at the name in part, on both worlds

**Record reading on `google/gemma-4-E2B-it`, over the four verdict fits of worlds 4 and 5: IN PART.** A LoRA
trained only to answer True or False about invented people, switched on at the name's tokens alone, puts the taught
value first of 32 at the answer start in 15.1% and 17.7% of facts (world 4) and 26.6% and 17.7% (world 5). The
scrambled-verdict fits give 5.2% and 7.3% (world 4) and 4.2% and 7.3% (world 5). Over the better R of its world
each V fit stands at 7.8 [2.3, 13.3], 10.4 [4.7, 16.2], 19.3 [13.0, 25.5] and 10.4 [4.7, 16.7] points. Every
interval is above zero, against either R fit. Three fits are at or over the line of 10 and one is under it. The
frozen line for WRITTEN AT THE NAME asks 10 or more on every fit, so the label is IN PART.

**This label was settled before world 5 ran.** World 4's first fit stood at 7.8 points, and the ordered rule reads
the label over all four fits with world 4's numbers as they stand. The addendum to the plan said so before any fit
of world 5: the label could only be IN PART (or NOT READABLE if a fit had not taken). World 5 was not a test of
the label. What it shows is that the write repeats on other people, at the same size or larger: 19.3 and 10.4
points.

The write is there and it is smaller than on the 4B, which gave 26.3, 29.2, 26.6 and 27.9 points on the same two
worlds. Everything else has the shape seen on the other models, now on four fits: nothing is left with the fit on
everywhere but the name (**NOTHING LEFT**: -0.4, 0.0, -0.3, -0.8), the control span gives nothing (**MET**: 0.5,
-0.3, -1.0, -1.0), the verdict itself is **AT THE NAME** on all four, and the first third of the layers alone
carries the gain (shares 0.88, 0.89, 1.02, 1.09).

**One label moved with world 5.** The ratio to a fit that writes the value outright was A FRACTION on world 4
alone (0.22 and 0.29). World 5's first fit stands at 0.47 [0.33, 0.61], so over the four fits the label is
**BETWEEN**.

**Four things the reader needs first:**

1. **Twice W1's steps.** The verdict fit did not take within W1's 816 steps on this model (0.69) and took at twice
   the steps (0.99 at 1,632). Every scored fit of both worlds has 1,632 steps.
2. **The reference fit T has 34 passes, not 17.** T is matched to V in passes over the world, as W1's T17 is at
   816 steps. The files and the analysis key still say `T17`. By the coordinator's ruling a T fit at 17 passes
   (`Tb`, 204 steps) was read beside it on both worlds; it is in no label (section 3, point 5).
3. **`-it`.** The chat-tuned variant of gemma-4-E2B was used, as announced in V-17f's plan.
4. **Two reports.** World 4 was run, analysed and reported first (commit c544d87); that analysis is kept as
   `results/g2/analysis_w4.json` and `results/g2/tables_w4.md`. World 5 was ordered after it. Every cell of world 4
   in the two-world analysis equals the one-world analysis (section 1).

Plan drafted before any card time (cbe4b0a), frozen after the smoke and the dev stage (e76a05c), addendum for world
5 before any of its fits (467ae31). Every number below is from `results/g2/analysis.json`; the full tables are in
`results/g2/tables.md`. The 4B's and the 2B's figures quoted beside are mine (`../V-17f/RESULT.md`,
`../V-17d/RESULT.md`); MiniCPM5-2B's are W1's (`../V-17b/RESULT.md`, `../V-17c/RESULT.md`).

## 1. Validity

- **The loader [order]:** the smoke passed at its first run. My text-only model and the library's stock model give
  the same top token and the same 12-token replies on 12 of 12 prompts.
- **Took (line 0.90 per V fit):** 99.1 and 99.7 (world 4), 99.4 and 99.5 (world 5) on the 1,536 held-out
  statements of each world. The R fits are at chance against the true verdicts (49.6, 49.9, 51.2, 50.9).
- **The mask:** a mask of ones gives the unmasked reading exactly on every one of the twelve adapters read (score
  difference 0.0); the dev checks of the plan's section 9 held (no position before the name moves in any layer;
  padding 0.964 or more against a line of 0.95).
- The hand-written generation gives the model's own replies on every prompt of both worlds.
- **World 4 unchanged [addendum]:** `check_w4.py` compares every leaf of the one-world analysis with the two-world
  analysis: 1,551 are equal. The 15 that differ are sums over the worlds (smallest and largest difference, spread,
  mean gain, the ratio label, the ledger). Its output is in `results/logs/g2-w4-equal.log`. The check was made
  before any label was read.
- Every unit ended with status 0. No analysis of world 5 was run before its last reading; the two-world analysis
  ran once.
- I read the fit logs before the readings: the V fits stood at 0.991 and 0.997 (world 4) and 0.992 and 0.997
  (world 5) on wording 5 at their end.

## 2. The table per fit

Percent, or points for the differences; 95% intervals from 10,000 draws over the 64 people of a world. "The better
R" is the R fit of the same world with the higher level under the same positions.

<!-- table:fits -->
| world, fit | took | A at the name alone | the world's R fits | V minus the better R | A, everything but the name: V minus the better R | A, control span alone: V minus the better R | free reply at the name alone: V minus the better R | A, fit everywhere: V minus the better R | ratio to the matched T | verdict by position: r_N, s_N |
|---|---|---|---|---|---|---|---|---|---|---|
| 4, V_0 | 99.1 | 15.1 [10.9, 19.5] | 5.2, 7.3 | **7.8 [2.3, 13.3]** | -0.4 [-3.6, 3.1] | 0.5 [0.0, 1.3] | 1.6 [-1.6, 4.7] | -0.5 [-2.6, 1.6] | 0.22 [0.10, 0.34] | 0.21, 0.44 |
| 4, V_1 | 99.7 | 17.7 [13.0, 22.9] | 5.2, 7.3 | **10.4 [4.7, 16.2]** | 0.0 [-2.6, 2.6] | -0.3 [-1.6, 0.8] | 5.2 [1.6, 8.8] | 0.0 [-2.6, 3.1] | 0.29 [0.16, 0.43] | 0.19, 0.49 |
| 5, V_0 | 99.4 | 26.6 [20.8, 32.3] | 4.2, 7.3 | **19.3 [13.0, 25.5]** | -0.3 [-3.1, 2.6] | -1.0 [-2.9, 0.3] | 6.8 [3.1, 10.4] | -1.3 [-4.2, 1.6] | 0.47 [0.33, 0.61] | 0.21, 0.60 |
| 5, V_1 | 99.5 | 17.7 [12.0, 24.0] | 4.2, 7.3 | **10.4 [4.7, 16.7]** | -0.8 [-3.4, 1.6] | -1.0 [-2.9, 0.3] | 1.6 [-1.6, 4.7] | -0.3 [-2.9, 2.3] | 0.27 [0.15, 0.40] | 0.17, 0.52 |
<!-- end:fits -->

The bare model: A 2.3 (world 4) and 3.6 (world 5); chance 3.1.

World 4's second fit and world 5's second fit show the same 10.4 points and the same levels (17.7 against 7.3).
That is chance: they are different fits on different people, and their intervals and every other cell differ.

## 3. Label by label

1. **A at the name alone: IN PART.** V minus the better R: 7.8, 10.4, 19.3 and 10.4 points (the 4B on these
   worlds: 26.3 to 29.2; the 2B on worlds 1 and 2: 11.7 to 22.1; MiniCPM5: 13.8 to 23.4). Against each R fit apart
   the eight differences run from 7.8 [2.3, 13.3] to 22.4 [16.2, 29.2]; all eight intervals are above zero. The
   two fits of world 5 differ by 8.8 points, more than the two worlds differ.
2. **Everything but the name: NOTHING LEFT.** V at 3.3, 3.6, 3.1 and 2.6%; R at 1.8 to 3.6%.
3. **Control span: MET.** V at 2.3, 1.6, 2.9 and 2.9%; R at 1.6 to 3.9%.
4. **Free reply with the fit at the name alone: IN PART, weakly.** The reply holds the true value in 3.1, 6.8, 9.4
   and 4.2% of facts against 1.0 to 2.6% for the R fits: 1.6 [-1.6, 4.7], 5.2 [1.6, 8.8], 6.8 [3.1, 10.4] and
   1.6 [-1.6, 4.7] points. Two fits of four clear 5 points, one in each world; none reaches 10. This label too was
   settled by world 4 (the addendum says so). This model declines often: 18.2 to 32.8% of V's replies and 28.1 and
   29.7% of the bare model's decline to answer.
5. **How much of a written fact: BETWEEN.** The value-loss fit at matched passes gives 45.8% (world 4) and 50.5%
   (world 5) at the name alone (98.4 and 99.0 with the whole fit). V's gain at the name is 0.22 [0.10, 0.34],
   0.29 [0.16, 0.43], 0.47 [0.33, 0.61] and 0.27 [0.15, 0.40] of it. Three fits are under the line of 1/3 and one
   is over it, so the label is BETWEEN; on world 4 alone it was A FRACTION (the 4B: 0.45 to 0.53; the 2B: 0.22 to
   0.39).
   **Beside, in no label [order]: T at 17 passes.** Half the passes write as much at the name: 47.4% and 54.2%
   at the name alone (98.4 and 97.4 with the whole fit). V's gain is 0.22, 0.28, 0.43 and 0.25 of it. Matching T
   to V's passes or to W1's 17 changes no ratio by more than its interval.
6. **The verdict by position: AT THE NAME** on all four fits. Without the name 0.21, 0.19, 0.21 and 0.17 of the
   verdict's gain is left; the name alone gives 0.44, 0.49, 0.60 and 0.52 of it; everything but a control span
   keeps all of it (1.03 in world 4, 0.98 in world 5).
7. **For the record, the whole fit on (V-17's reading): DEAD.** -0.5, 0.0, -1.3 and -0.3 points over the better
   R; V at 3.1, 3.6, 2.6 and 3.6% with the whole fit on against 15.1 to 26.6% at the name alone. As on MiniCPM5
   and the 2B, and unlike the 4B, the rest of the fit covers what the name carries.
8. **The scaled reading was not made:** the dev fit pushed 0.60 times as hard as the 2B's, and the frozen rule
   scales only an update that pushes more than 1.25 times as hard.

## 4. The thirds of the layers (no label)

The fit on at the name in one third of the layers only. Shares are of the gain over the mean of the world's two R
fits under the same positions and layers.

<!-- table:thirds -->
| world, fit | A, name in all layers | layers 0 to 10 alone | layers 11 to 22 alone | layers 23 to 34 alone | the world's R: all, first, second, last third | share of the gain over R: first, second, last third |
|---|---|---|---|---|---|---|
| 4, V_0 | 15.1 | 16.2 [11.5, 20.8] | 2.3 [0.5, 4.4] | 2.3 [0.5, 4.7] | 5.2, 7.3; 7.8, 8.8; 2.1, 3.4; 2.3, 2.3 | 0.88, -0.04, 0.00 |
| 4, V_1 | 17.7 | 18.5 [13.5, 23.7] | 2.1 [0.5, 4.2] | 2.3 [0.5, 4.7] | 5.2, 7.3; 7.8, 8.8; 2.1, 3.4; 2.3, 2.3 | 0.89, -0.06, 0.00 |
| 5, V_0 | 26.6 | 28.6 [21.9, 35.4] | 2.9 [1.0, 5.2] | 3.6 [1.6, 6.2] | 4.2, 7.3; 6.8, 7.8; 3.6, 3.1; 3.6, 3.6 | 1.02, -0.03, 0.00 |
| 5, V_1 | 17.7 | 20.3 [14.6, 26.6] | 2.9 [0.8, 5.2] | 3.6 [1.6, 6.2] | 4.2, 7.3; 6.8, 7.8; 3.6, 3.1; 3.6, 3.6 | 1.09, -0.04, 0.00 |
<!-- end:thirds -->

**The write is in the first third of the layers** (layers 0 to 10 of 35): alone it gives 0.88, 0.89, 1.02 and 1.09
of the gain of all layers (mean gain 13.1 of 13.3 points). The middle and the last third alone give nothing (-0.5
and 0.0). The same as on MiniCPM5 (W1) and on the 4B. The last third has no key or value maps of its own on this
model.

## 5. The size of the updates (no label)

<!-- table:size -->
| world, fit | norm of the update: all layers | first third | second third | last third | push at the name (percent of the stream's size), all layers | first third | second third | last third | at the answer start |
|---|---|---|---|---|---|---|---|---|---|
| 4, V_0 | 73.94 | 57.61 | 27.46 | 37.33 | 73.4 | 53.3 | 90.4 | 75.0 | 75.4 |
| 4, V_1 | 78.06 | 60.38 | 31.03 | 38.52 | 81.6 | 53.0 | 113.4 | 76.0 | 88.7 |
| 4, R_0 | 67.21 | 55.14 | 23.65 | 30.28 | 64.5 | 52.1 | 75.4 | 65.0 | 89.1 |
| 4, R_1 | 76.78 | 60.62 | 25.76 | 39.46 | 66.9 | 56.9 | 79.2 | 63.7 | 85.4 |
| 4, T17_0 | 54.19 | 26.94 | 28.94 | 37.05 | 69.8 | 46.6 | 78.1 | 82.8 | 107.5 |
| 4, Tb_0 | 34.53 | 19.17 | 16.20 | 23.72 | 65.7 | 41.7 | 67.2 | 86.2 | 128.3 |
| 5, V_0 | 75.25 | 60.15 | 28.17 | 35.37 | 70.8 | 54.3 | 83.6 | 73.0 | 96.1 |
| 5, V_1 | 76.20 | 60.29 | 24.17 | 39.83 | 65.8 | 55.6 | 73.9 | 67.2 | 80.5 |
| 5, R_0 | 68.36 | 53.77 | 23.75 | 34.89 | 62.4 | 53.6 | 69.4 | 63.3 | 80.8 |
| 5, R_1 | 69.07 | 54.91 | 24.76 | 33.80 | 62.2 | 50.6 | 70.3 | 64.6 | 101.7 |
| 5, T17_0 | 50.82 | 25.15 | 24.79 | 36.54 | 61.6 | 44.9 | 68.1 | 70.5 | 113.3 |
| 5, Tb_0 | 36.29 | 18.50 | 18.43 | 25.19 | 54.2 | 42.1 | 64.5 | 55.1 | 99.4 |
<!-- end:size -->

- The V fits push at the name by 73.4, 81.6, 70.8 and 65.8% of the stream's size, less than on the 2B and the 4B
  (about 103 to 125% there) with a larger norm (73.94 to 78.06). The R fits push 62.2 to 66.9%; V over R 1.18 in
  world 4 and 1.10 in world 5.
- So the smaller write here is not the case V-17c warns of (an update grown so large that the reading falls): the
  push is the smallest of the three models of mine. Whether a write this size would read higher at another scale
  was not tested; the rule fixed before the run did not call for it.
- The push does not order the write. The fit with the largest write (world 5's first, 19.3 points) pushes 70.8%;
  the fit with the largest push (world 4's second, 81.6%) writes 10.4.
- T at 17 passes has a smaller update than T at 34 (norm 34.53 and 36.29 against 54.19 and 50.82) and reads as
  high at the name.

## 6. What the model forced

Nothing of the record reading or of a line. As written in the freeze before any scored fit:

- **Twice the steps [order].** Held-out verdicts at step 816 of the dev fit: 0.69; at 1,632: 0.992 (0.95 from step
  1,224). The bare model opens its reply to a statement with `**` and not with the verdict word, and for the first
  136 steps the fit judged every statement False. Every scored fit has 1,632 steps.
- **T at 408 steps** (34 passes), matched to V.
- **World 4 first, alone** (section 7 of the plan, rule 3): fits of twice the length made both worlds cost more
  than the first cap. **World 5 by the coordinator's ruling after world 4's result**, under a second cap, with the
  same code and lines.
- 275 adapted maps; W1's mask as it stands (no convolution on this model); a `<bos>` start token; the whole batch
  of 32 (17.2 GB).
- The known-fact half is gemma's own: 1,083 of 11,744 questions right, 952 kept by seed. The bare model's verdict
  on them: 0.76 as it stands, 0.89 at the median margin.

**One departure from the freeze's text, made before world 4's analysis and accepted by the coordinator.** The
freeze said the second R fit of world 4 would not be made, from an estimate that 480 s would be left. The fits
cost 529 s and not 590, and after the last reading 739 s were left. Rule 4 of the plan's section 7 (written before
any card time) makes the fit if the ledger covers its cost and 150 s: 574 + 150 = 724. I followed the rule and
made R_1. It can only lower "V minus the better R".

**Code added for the addendum, before any fit of world 5** (tested on the CPU on two tiny worlds through the
driver): a name for a second T fit (`fitb.py --name`), `Tb_0` as a second reference in no label (`analyse.py`), the
driver's blocks for world 5's second R fit and for `Tb`. No reading, line or label code was touched.
`check_w4.py` was written after the two-world analysis had run, to keep the check of section 1 on file; it reads
the two analysis files and changes nothing.

## 7. Remarks that no label rests on

- With the fit at the name alone the true value stands above the three false values shown with the name on 53.1,
  62.0, 66.1 and 56.2% of facts for V against 24.0 to 29.2% for R (chance 25; column S, no line fixed on it; the
  4B: 70.3 to 76.6).
- In world 4 both R fits read above the bare model at the name (5.2 and 7.3% against 2.3%). In world 5 they do so
  less (4.2 and 7.3% against 3.6%).
- The value-loss fit keeps 17.4% (world 4) and 22.4% (world 5) with the fit on everywhere but the name (the 4B:
  46.4 and 35.2).
- Held-out known facts are judged right on 0.90 at the end of each of the four V fits (wording 5).

## 8. My probabilities against the outcome

World 4, as reported in c544d87:

| | before any card time | at the freeze | outcome |
|---|---|---|---|
| the smoke passes at its first run | 0.75 | | yes |
| the known-fact path is there | 0.88 | | yes |
| the mask is clean | 0.85 | | yes |
| the whole batch fits | 0.85 | | yes |
| the fit takes within 816 steps | 0.60 | | **no** (0.69) |
| the fit takes within 1,632 steps | 0.80 | | yes |
| the dev fit pushes more than 1.25 times the 2B | 0.30 | | no (0.60 times) |
| both worlds end inside the cap | 0.60 | | **no** |
| 1. record IN PART | 0.22 | 0.38 | yes; WRITTEN AT THE NAME had 0.50 both times |
| 2. NOTHING LEFT | 0.50 | 0.62 | yes |
| 3. control MET | 0.72 | 0.80 | yes |
| 4. free reply IN PART | 0.45 | 0.36 | yes; NOT SAID FREELY had 0.60 at the freeze |
| 5. ratio A FRACTION | 0.30 | 0.40 | yes, on world 4 alone |
| 6. verdict AT THE NAME | 0.35 | 0.45 | yes |
| the first third alone carries two thirds of the gain | 0.50 | 0.85 | yes |
| the whole fit under 5 points over R on both fits | | 0.70 | yes |

World 5 and the four fits, from the addendum (before any fit of world 5):

| | p | outcome |
|---|---|---|
| both V fits of world 5 take | 0.94 | yes |
| record label over the four fits: IN PART | 0.94 | yes (settled by world 4) |
| V minus the better R in world 5: both fits at 10 or more / one / none | 0.30 / 0.30 / 0.40 | **both** (19.3 and 10.4) |
| both intervals of world 5 above zero | 0.80 | yes |
| 2. NOTHING LEFT over the four fits | 0.72 | yes |
| 3. control MET over the four fits | 0.85 | yes |
| 5. A FRACTION / BETWEEN / T IS NOT AT THE NAME | 0.55 / 0.37 / 0.08 | **BETWEEN** |
| 6. verdict AT THE NAME on all four | 0.62 | yes |
| 7. whole fit DEAD | 0.78 | yes |
| the first third carries two thirds or more of the mean gain | 0.90 | yes |
| beside: V's gain over a third of T's gain at 17 passes on both fits of world 5 | 0.45 | no: one of two (0.43 and 0.25) |

At the freeze I wrote that the record label was close to a coin between WRITTEN AT THE NAME and IN PART; world 4
put it on IN PART with one fit at 7.8 against the line of 10. I was wrong on the step count, and that error is
what split the run in two. Before world 5 I put 0.40 on neither of its fits reaching 10 points; both did. I
expected world 4's size to repeat or fall, and it repeated or rose.

## 9. Limits

- **Four V fits, and they spread.** 7.8 to 19.3 points; the two fits of one world differ by as much as 8.8. The
  fit seed moves the size of the write as much as the people do. "About 8 to 19 points, above zero on every fit"
  is what these fits support; the label IN PART rests on one fit being 2 points under a line.
- **One model of the family**, and its chat-tuned variant.
- **Model and recipe moved together.** The fits here have 1,632 steps and the 4B's 816; the matched T has 34
  passes and not 17. "Less is written on gemma than on the 4B" (8 to 19 points against 26 to 29, the same worlds
  and people) is true of these fits; it is not a comparison at equal steps. The known-fact half also differs by
  model. T at 17 passes was read beside and changes nothing of the ratio.
- **World 5 came after world 4's result was read.** The lines, the code and the label rule were fixed before its
  fits, and the two labels world 5 could not move are named in the addendum.
- The bare model's verdict path is weaker than its replies suggest for true statements (0.52 right as it stands);
  the fit took all the same (0.99).
- A rank inside a pool of 32 after a forced answer start; "the name" is both of its occurrences there.
- The known facts were kept by a match inside a 24-token reply; some are lucky guesses. R carries the same half.

## 10. GPU time and files

GPU-seconds in the ledger: **5,846 of the two caps' 5,931** (3,331 of the first cap of 3,500; 2,515 of the
addendum's 2,600). The smoke 98; the dev stage 854; the twelve scored fits 4,490 (eight V and R fits at about 529
each, two T fits at 83, two at 17 passes at 45); the readings 405. Card 1 alone, fifteen units, each with status
0.

Kept on disk, not in git, until the coordinator's word: the eight adapters of V and R of worlds 4 and 5 (3.2 GB,
`results/g2/adapters/`; world 4's four are kept by order). Deleted: every T adapter (the matched T of both worlds
and the two at 17 passes) and the dev fit. In git: the readings, the fit records, the known facts, the smoke, the
logs, both analyses and both sets of tables. `V-17f/` was not touched; its six adapters of the 4B are still on
disk **[order]**.

Process notes: the analysis blocks ran in the foreground without a card (`drive.sh end`), their output in
`results/logs/g2-end.log` (world 4) and `results/logs/g2-end45.log` (both worlds). The start times written in my
claims run up to a minute ahead of the units' real starts.
