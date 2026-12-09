# P-1 result: on granite-4.1-3b the judged fact is at the name on all four fits, one of them just under the line; one verdict fit in five collapsed and was fitted again

**Record reading on `ibm-granite/granite-4.1-3b`, over the four verdict fits of worlds 4 and 5: IN PART.** A LoRA
trained only to answer True or False about invented people, switched on at the name's tokens alone, puts the taught
value first of 32 at the answer start in 23.4% and 18.2% of facts (world 4) and 27.1% and 31.2% (world 5). The
scrambled-verdict fits give 8.3% and 6.2% (world 4) and 8.3% and 9.4% (world 5). Over the better R of its world
each V fit stands at 15.1 [7.8, 22.4], 9.9 [3.1, 16.7], 17.7 [10.9, 24.5] and 21.9 [13.5, 30.2] points. Every
interval is above zero, against either R fit. The frozen line for WRITTEN AT THE NAME asks 10 or more on every
fit; three fits are over it and the second fit of world 4 is 0.1 under it, so the label is IN PART.

With the fit on everywhere but the name nothing is left (**NOTHING LEFT**: -1.0, -1.0, 0.5 and 0.0 points over
R), and a control span of as many positions gives nothing (**MET**: -1.0 to -0.5). On the mean the first third of
the layers alone (layers 0 to 12 of 40) gives 18.2 points of gain against 16.9 for every layer.

**Four things the reader needs first:**

1. **One verdict fit of five collapsed, and the four that are read are the ones that learned the verdicts.** The
   first verdict fit of world 4 ended at 0.4861 on the took reading (line 0.90). By the frozen plan world 4 was
   then not readable. The coordinator ruled, before any reading existed, that a fit under its line is fitted again
   under a new fit seed (plan, section 10, commit e8bf2ca). The refit (fit seed 2) took at 0.9835 and fills
   slot 0 of world 4. The labels are over fits selected on the took reading alone.
2. **The output map is in single precision on this model** (coordinator's ruling before the freeze). In half
   precision the padding line failed (0.948 and 0.943 against 0.95): granite divides its scores by 10 after the
   map, the undivided scores are several hundred, and half precision ties and swaps tokens there with the shape
   of the batch. The layers are in half precision as on the other models.
3. **The size is smaller than on Qwen3.5-4B** (26.3, 29.2, 26.6 and 27.9 points there) and larger than on
   gemma-4-E2B on three fits of four (7.8, 10.4, 19.3 and 10.4 there).
4. **A value-loss fit writes about four times as much at the name** (ratio 0.25, 0.17, 0.24 and 0.30: the frozen
   label is **A FRACTION**).

## 1. Validity

- **Took:** 98.3, 97.6, 98.0 and 97.9% on the four fits that are read (line 90). Both worlds readable.
- **The mask:** a mask of ones gives the unmasked reading exactly on all ten adapters (score difference 0.0, same
  top token, same first of 32).
- **The generation written by hand** against the model's own on the bare model: equal replies on 1.0 of the
  prompts in both worlds.
- **Smoke:** this folder's model against the library's stock model, twice (before and after the ruling on the
  output map): passes (plan, section 9).
- **Bare model:** A 3.1 and 3.6 (chance 3.1); verdict by position 24.0 and 27.1 (chance 25).
- **R is not at chance at the name:** 6.2 to 9.4 against chance 3.1. A fit on scrambled verdicts moves the
  answer towards the pool's values. This is why every number is over R and not over chance.
- **Load rule:** I launched the second smoke at host load 11.8 (line 8). No timing rests on it (plan, section 9).
  Later blocks waited for a load under 8.
- **Fits do not repeat step for step on this model.** Every fit is a draw.

## 2. The table per fit

Slot 0 of world 4 is the refit under fit seed 2 (`V_w4_f2`); the other seven slots are the fits first planned.

<!-- table:fits -->
| world, fit | took | A at the name alone | the world's R fits | V minus the better R | A, everything but the name: V minus the better R | A, control span alone: V minus the better R | free reply at the name alone: V minus the better R | A, fit everywhere: V minus the better R | ratio to the matched T | verdict by position: r_N, s_N |
|---|---|---|---|---|---|---|---|---|---|---|
| 4, V_0 | 98.3 | 23.4 [17.2, 29.7] | 8.3, 6.2 | **15.1 [7.8, 22.4]** | -1.0 [-3.6, 1.6] | -1.0 [-2.6, 0.0] | 4.7 [0.5, 8.8] | 4.7 [2.1, 7.8] | 0.25 [0.15, 0.35] | 0.14, 0.51 |
| 4, V_1 | 97.6 | 18.2 [13.0, 23.4] | 8.3, 6.2 | **9.9 [3.1, 16.7]** | -1.0 [-3.1, 1.0] | -0.5 [-1.6, 0.0] | 1.6 [-1.6, 4.7] | 12.5 [7.8, 17.7] | 0.17 [0.08, 0.26] | 0.11, 0.52 |
| 5, V_0 | 98.0 | 27.1 [21.3, 32.8] | 8.3, 9.4 | **17.7 [10.9, 24.5]** | 0.5 [-2.1, 3.1] | -0.5 [-2.6, 1.6] | 2.6 [-1.0, 6.8] | 18.8 [12.5, 25.0] | 0.24 [0.16, 0.32] | 0.15, 0.26 |
| 5, V_1 | 97.9 | 31.2 [24.5, 38.5] | 8.3, 9.4 | **21.9 [13.5, 30.2]** | 0.0 [-2.1, 2.1] | -0.5 [-2.6, 1.6] | 5.7 [1.0, 10.4] | 2.6 [-2.1, 7.3] | 0.30 [0.20, 0.39] | 0.21, 0.44 |
<!-- end:fits -->

## 3. Label by label

| reading | label | cells (world 4 slot 0, slot 1; world 5 slot 0, slot 1), points over the better R |
|---|---|---|
| 1. A, fit at the name alone (record) | **IN PART** | 15.1, 9.9, 17.7, 21.9 |
| 2. A, everything but the name | **NOTHING LEFT** | -1.0, -1.0, 0.5, 0.0 |
| 3. A, control span alone | **MET** | -1.0, -0.5, -0.5, -0.5 |
| 4. free reply, fit at the name alone | **IN PART** | 4.7, 1.6, 2.6, 5.7 |
| 5. ratio to the matched T | **A FRACTION** | 0.25, 0.17, 0.24, 0.30 |
| 6. the verdict by position | **MIXED** | three fits AT THE NAME, the first fit of world 5 MIXED |
| 7. A, fit everywhere (V-17's reading) | **IN PART** | 4.7, 12.5, 18.8, 2.6 |
| 8. scaled reading | **IN PART** | 15.1, 8.8, 18.2, 22.4 |

- **Record.** The largest spread between two fits of one arm in one world is 5.2 points. The label turns on one
  cell at 9.9 against a line of 10.
- **Free reply.** The model says the value in its own words on 7.8, 4.7, 6.8 and 9.9% of facts with the fit at
  the name alone, against 2.1 to 4.2% under R. Two of the four intervals reach zero.
- **Ratio.** T, fitted on the values themselves for as many passes, puts the value first on 72.4% and 84.4% of
  facts from the name alone (99.0 and 100.0 with the fit everywhere). V's gain is 0.17 to 0.30 of T's, each
  cell at or under one third.
- **Verdict by position.** With the fit off at the name the fit loses most of its verdict (r_N 0.14, 0.11, 0.15,
  0.21); at the name alone it keeps 0.51, 0.52, 0.26 and 0.44 of it. The first fit of world 5 is under the line
  of one third on the second number.
- **Fit everywhere.** The whole fit gives less than the name alone on every fit (7.3 against 23.4, 15.1 against
  18.2, 26.0 against 27.1, 9.9 against 31.2), and its two fits of a world differ by up to 16.2 points. The rest
  of the fit takes away part of what the name carries; I have not tested where.
- **Scaled reading.** The dev fit's push at the name (1.9392) was over the line, so the scaled reading was made.
  On the scored fits it changes almost nothing: the factors are 0.98 to 1.10. See section 6.

## 4. The thirds of the layers (no label)

<!-- table:thirds -->
| world, fit | A, name in all layers | layers 0 to 12 alone | layers 13 to 25 alone | layers 26 to 39 alone | the world's R: all, first, second, last third | share of the gain over R: first, second, last third |
|---|---|---|---|---|---|---|
| 4, V_0 | 23.4 | 28.1 [21.3, 34.9] | 4.7 [2.1, 7.8] | 3.6 [1.6, 6.2] | 8.3, 6.2; 8.8, 8.3; 2.6, 3.6; 4.2, 1.6 | 1.21, 0.10, 0.05 |
| 4, V_1 | 18.2 | 23.4 [18.2, 28.6] | 5.2 [2.6, 8.3] | 2.1 [0.5, 4.2] | 8.3, 6.2; 8.8, 8.3; 2.6, 3.6; 4.2, 1.6 | 1.36, 0.19, -0.07 |
| 5, V_0 | 27.1 | 27.1 [21.3, 33.3] | 6.2 [3.1, 9.4] | 5.7 [2.6, 9.4] | 8.3, 9.4; 5.2, 7.3; 6.8, 3.6; 2.6, 4.2 | 1.14, 0.06, 0.13 |
| 5, V_1 | 31.2 | 24.0 [18.8, 29.2] | 7.3 [4.2, 10.9] | 5.2 [2.1, 8.8] | 8.3, 9.4; 5.2, 7.3; 6.8, 3.6; 2.6, 4.2 | 0.79, 0.09, 0.08 |
<!-- end:thirds -->

**The write is in the first third of the layers** (layers 0 to 12 of 40): alone it gives 1.21, 1.36, 1.14 and
0.79 of each fit's gain; the middle third 0.10, 0.19, 0.06 and 0.09; the last third 0.05, -0.07, 0.13 and 0.08.
On three fits the first third alone gives more than every layer together. No value-loss fit was read by thirds
here, so this test cannot say whether "the first third" is special to the verdict loss.

## 5. The size of the updates (no label)

<!-- table:size -->
| world, fit | norm of the update: all layers | first third | second third | last third | push at the name (percent of the stream's size), all layers | first third | second third | last third | at the answer start |
|---|---|---|---|---|---|---|---|---|---|
| 4, V_0 | 58.23 | 43.03 | 34.55 | 18.60 | 98.0 | 68.1 | 126.6 | 99.2 | 83.1 |
| 4, V_1 | 60.01 | 44.04 | 35.91 | 19.28 | 102.9 | 75.6 | 136.2 | 97.2 | 74.5 |
| 4, R_0 | 64.22 | 45.19 | 38.06 | 25.16 | 105.6 | 77.6 | 136.9 | 102.6 | 71.1 |
| 4, R_1 | 63.13 | 43.62 | 37.43 | 26.09 | 109.9 | 82.9 | 139.7 | 107.4 | 80.6 |
| 4, T17_0 | 30.29 | 18.78 | 17.03 | 16.58 | 82.3 | 58.7 | 101.3 | 86.5 | 99.4 |
| 5, V_0 | 59.02 | 42.80 | 35.46 | 19.85 | 98.5 | 79.1 | 126.2 | 90.8 | 78.4 |
| 5, V_1 | 58.02 | 43.03 | 33.92 | 19.07 | 100.3 | 71.5 | 130.1 | 99.4 | 71.7 |
| 5, R_0 | 64.29 | 43.71 | 37.48 | 28.61 | 109.7 | 83.8 | 136.4 | 108.8 | 94.3 |
| 5, R_1 | 61.71 | 44.75 | 36.04 | 22.53 | 100.3 | 74.9 | 129.1 | 97.0 | 72.2 |
| 5, T17_0 | 29.93 | 17.75 | 17.02 | 17.07 | 73.0 | 49.5 | 88.0 | 80.8 | 98.7 |
<!-- end:size -->

V's push at the name is 0.93 and 0.95 of R's (means per world): V is not the larger update.

## 6. What this model forced, and what was added after the freeze

- **The output map in single precision** (before the freeze; point 2 above; plan, section 9).
- **The refit rule** (after the freeze, before any reading; plan, section 10). Fit seeds 2 and 3 for slot 0,
  4 and 5 for slot 1; an R fit is under its line when the mean loss of its last 20 steps is above 0.5 (my
  number, accepted by the coordinator). `analysis.json` lists every fit that was run under `every_fit`.
- **The fit that collapsed.** `V_w4_f0` fell to a loss of 0.215 (mean of 68 steps), went back above 0.6 at step
  524 and stayed at 0.693, a constant half-and-half answer, with one loss of 20.66. Held-out known facts 0.5397.
  The other nine fits of this recipe (four V, four R, the dev fit) ran on: after step 60 the dev fit had one
  loss of 3.3 and R_0 of world 4 one of 5.2, the other seven none above 2 (the "largest loss" column of
  `every_fit` also counts the first steps). **Count: V 1 of 5 under the line; R 0 of 4.** With the dev fit, 1 of 10. The cause is not tested.
- **Exploratory, after the verdict, no label** (`results/r3/normlook.json`, `results/r3/pushtail.json`):
  - The collapsed fit's update is not larger than the others (norm 47.693 against 58.234 and 60.01 for the two
    fits read in world 4), and nothing in it is infinite. It is not an update that grew without bound.
  - The dev fit's mean push of 1.939 came from 12 facts of 192 (largest 24.917); its median is 0.957, like the
    scored fits. So the scaled reading was called by a tail of the dev fit, and it tests little here.
  - Share of the update's squared norm in the first third of the layers: V 0.546, 0.539, 0.526, 0.55; R 0.495,
    0.478, 0.462, 0.526; T 0.384, 0.352. The scrambled fit puts about as much of its update early as the
    verdict fit; the value-loss fit is even over the thirds. This is the control P-9 asks for, on this model,
    without a label.

## 7. My probabilities against the outcome

| label | p at the freeze | outcome |
|---|---|---|
| every V fit takes | 0.90 | no: one of five |
| record: WRITTEN / IN PART / NOT WRITTEN / NOT READABLE | 0.74 / 0.14 / 0.02 / 0.10 | IN PART |
| NOTHING LEFT | 0.75 | yes |
| control MET | 0.85 | yes |
| free reply: SAID FREELY / IN PART / NOT SAID FREELY | 0.20 / 0.62 / 0.18 | IN PART |
| ratio: NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH | 0.08 / 0.15 / 0.62 / 0.15 | A FRACTION |
| verdict by position: AT THE NAME / MIXED | 0.28 / 0.60 | MIXED |
| whole fit: SAID / IN PART / DEAD | 0.55 / 0.38 / 0.07 | IN PART |
| scaled: WRITTEN / IN PART / NOT WRITTEN | 0.50 / 0.35 / 0.15 | IN PART |
| first third carries two thirds or more of the mean gain | 0.78 | yes |

I was wrong where I leaned on the dev fit: it read 27.6 at the name and 26.0 for the whole fit, and I took the
whole fit to keep what the name carries. On the scored fits it does not. I gave the ratio to T too little
weight on A FRACTION. After the collapse I wrote 0.25 for each further fit ending under its line; none of the
seven did.

## 8. What I would not claim

- **Not "WRITTEN AT THE NAME" on granite.** The frozen label is IN PART. One cell is 0.1 under the line with an
  interval from 3.1 to 16.7.
- **Not that the read fits are a fair sample of fits.** They are the fits that passed the took line; one was
  dropped and replaced. The selection uses no reading at the name, but it is a selection.
- **Not a collapse rate.** One event in five verdict fits. Its cause is untested; the recipe was kept.
- **Not that the write has the 4B's size here.** It is about 10 to 22 points against 26 to 29.
- **Not that the first third is special to the verdict loss.** The instrument's last-third reading was not
  checked against a value-loss fit, and the scrambled fit's update sits as early as the verdict fit's.
- **Not that the scaled reading rules out a size effect.** Its factors are near 1.
- **Not that the model can say the value.** The free reply gains 1.6 to 5.7 points; the verdict fit writes a
  quarter of what a value-loss fit writes.
- **Not beyond this recipe:** rank 64, one rate, 64 people per world, two worlds, two fits per cell, one model
  revision, the output map in single precision.

## 9. GPU time and files

4,115 GPU-seconds of the cap of 6,000 (dev stage, the padding diagnosis and the collapsed fit included).

Deleted on the coordinator's order (no planned reading needs them): the dev adapter, the collapsed fit's
adapter, the two copies of T, and after this result the ten adapters of the scored fits (4.7 GB). Kept in git:
the fit records with every loss, the readings, `analysis.json`, `tables.md`, the logs. Kept on disk elsewhere:
the six adapters of Qwen3.5-4B in V-17f's folder, for P-9 and P-10.
