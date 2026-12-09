# P-1b result: on Olmo-3-7B-Instruct the judged fact is written at the name on both fits of the one world that was run

**Record reading on `allenai/Olmo-3-7B-Instruct`, world 4, two verdict fits against one scrambled fit: WRITTEN
AT THE NAME.** A LoRA trained only to answer True or False about invented people, switched on at the name's
tokens alone, puts the taught value first of 32 at the answer start in 34.9% and 30.7% of facts. The
scrambled-verdict fit gives 8.8%. Over R the two V fits stand at 26.0 [18.8, 33.3] and 21.9 [14.6, 29.2] points;
the frozen line asks 10 or more on every fit with intervals above zero.

With the fit on everywhere but the name nothing is left (**NOTHING LEFT**: 0.8 and -0.3 points over R), and a
control span of as many positions gives nothing (**MET**: -0.5 and -0.3). On the mean the first third of the
layers alone (layers 0 to 9 of 32) gives 21.5 points of gain against 24.0 for every layer.

**Four things the reader needs first:**

1. **One world, two verdict fits, one scrambled fit.** The plan froze world 4 alone (a second world does not fit
   the cap on this model) and two R fits. 1,773 GPU-seconds were then lost to the host (one launch killed while
   loading, one cut by its limit near step 740 of 816 after a stall); the coordinator raised the cap to 11,000
   with the loss counted, before R_0, V_1 and any reading, and the second R fit was dropped by the plan's own
   order (plan, section 10). "Over the better R" is here over a single R draw.
2. **Another family, and what it forced.** Olmo 3 has post-norm layers, 32 of them, and its chat template puts a
   default system turn before the user turn; the prompts keep it. The fits run with the batch of 32 whole under
   gradient checkpointing. The output map stays in half precision: the padding line passed (0.984 and 0.984
   against 0.95). No fit collapsed.
3. **The size is that of Qwen3.5-4B** (26.3, 29.2, 26.6 and 27.9 points there) and above granite-4.1-3b (15.1,
   9.9, 17.7 and 21.9) and gemma-4-E2B (7.8, 10.4, 19.3 and 10.4).
4. **A value-loss fit writes about two and a half to three times as much at the name** (ratio 0.41 and 0.34: the
   frozen label is **BETWEEN**).

## 1. Validity

- **Took:** 99.1 and 99.6% on the two verdict fits at the reading (line 90); both took at the first try. R is
  under its line of 0.5 (mean loss of its last 20 steps 0.1069): it learned its scrambled verdicts.
- **The mask:** a mask of ones gives the unmasked reading exactly on all four adapters (score difference 0.0,
  same top token, same first of 32).
- **The generation written by hand** against the model's own on the bare model: equal replies on 1.0 of the
  prompts.
- **Smoke:** this folder's model against the library's stock model: passes (plan, section 9).
- **Bare model:** A 2.6 (chance 3.1); verdict by position 20.3 (chance 25).
- **R is not at chance at the name:** 8.8 against chance 3.1. A fit on scrambled verdicts moves the answer
  towards the pool's values. This is why every number is over R and not over chance.
- **Launch checks:** every scored block was launched with the host load under 8; after the kill, with 16 GB of
  host memory available.
- **The two lost launches of R_0** left no adapter and no record. R_0 as read is a third launch of the same
  recipe, seed and order. I saw the loss lines of the cut run (plan, section 10); no reading of it exists.

## 2. The table per fit

<!-- table:fits -->
| world, fit | took | A at the name alone | the world's R fits | V minus the better R | A, everything but the name: V minus the better R | A, control span alone: V minus the better R | free reply at the name alone: V minus the better R | A, fit everywhere: V minus the better R | ratio to the matched T | verdict by position: r_N, s_N |
|---|---|---|---|---|---|---|---|---|---|---|
| 4, V_0 | 99.1 | 34.9 [28.6, 41.1] | 8.8 | **26.0 [18.8, 33.3]** | 0.8 [-1.3, 3.1] | -0.5 [-1.6, 0.0] | 8.3 [2.6, 14.1] | 27.9 [20.3, 35.2] | 0.41 [0.30, 0.52] | 0.38, 0.97 |
| 4, V_1 | 99.6 | 30.7 [25.3, 36.2] | 8.8 | **21.9 [14.6, 29.2]** | -0.3 [-1.8, 1.3] | -0.3 [-0.8, 0.0] | 5.7 [0.5, 10.9] | 21.6 [14.3, 28.6] | 0.34 [0.23, 0.45] | 0.37, 0.98 |
<!-- end:fits -->

## 3. Label by label

| reading | label | cells (V_0, V_1), points over R |
|---|---|---|
| 1. A, fit at the name alone (record) | **WRITTEN AT THE NAME** | 26.0, 21.9 |
| 2. A, everything but the name | **NOTHING LEFT** | 0.8, -0.3 |
| 3. A, control span alone | **MET** | -0.5, -0.3 |
| 4. free reply, fit at the name alone | **IN PART** | 8.3, 5.7 |
| 5. ratio to the matched T | **BETWEEN** | 0.41, 0.34 |
| 6. the verdict by position | **MIXED** | both fits MIXED |
| 7. A, fit everywhere (V-17's reading) | **SAID** | 27.9, 21.6 |
| 8. scaled reading | not made | the dev fit's push was under the line (plan, section 9) |

- **Record.** The two V fits differ by 4.2 points at the name. Both intervals start above 14.
- **Free reply.** The model says the value in its own words on 13.0 and 10.4% of facts with the fit at the name
  alone, against 4.7% under R and 0.5% bare. Both intervals are above zero; the second starts at 0.5.
- **Ratio.** T, fitted on the values themselves for as many passes, puts the value first on 72.9% of facts from
  the name alone (100.0 with the fit everywhere) and still on 21.1% with the fit on everywhere but the name.
  V's gain is 0.41 [0.30, 0.52] and 0.34 [0.23, 0.45] of T's.
- **Verdict by position.** At the name alone the fit keeps almost all of its verdict (s_N 0.97 and 0.98: 92.2
  and 92.5% right against 100.0 everywhere). With the fit off at the name 0.38 and 0.37 of the verdict's gain
  remain (52.1 and 51.3% right); the line for AT THE NAME is one third, so the label is MIXED on both fits.
- **Fit everywhere.** The whole fit keeps what the name carries (37.0 against 34.9, 30.7 against 30.7). On
  granite the whole fit gave less than the name alone; here it does not.

## 4. The thirds of the layers (no label)

<!-- table:thirds -->
| world, fit | A, name in all layers | layers 0 to 9 alone | layers 10 to 20 alone | layers 21 to 31 alone | the world's R: all, first, second, last third | share of the gain over R: first, second, last third |
|---|---|---|---|---|---|---|
| 4, V_0 | 34.9 | 31.2 [25.0, 37.5] | 3.6 [1.6, 6.2] | 2.9 [1.0, 5.2] | 8.8; 9.4; 2.1; 2.6 | 0.84, 0.06, 0.01 |
| 4, V_1 | 30.7 | 30.5 [24.5, 36.5] | 2.6 [0.5, 5.2] | 2.9 [1.0, 5.2] | 8.8; 9.4; 2.1; 2.6 | 0.96, 0.02, 0.01 |
<!-- end:thirds -->

**The write is in the first third of the layers** (layers 0 to 9 of 32): alone it gives 0.84 and 0.96 of each
fit's gain; the middle third 0.06 and 0.02; the last third 0.01 and 0.01. No value-loss fit was read by thirds
here, so this test cannot say whether "the first third" is special to the verdict loss; P-9 reads that on the
4B.

## 5. The size of the updates (no label)

<!-- table:size -->
| world, fit | norm of the update: all layers | first third | second third | last third | push at the name (percent of the stream's size), all layers | first third | second third | last third | at the answer start |
|---|---|---|---|---|---|---|---|---|---|
| 4, V_0 | 69.16 | 58.37 | 32.38 | 18.10 | 62.8 | 40.7 | 71.9 | 73.7 | 100.3 |
| 4, V_1 | 66.03 | 56.15 | 30.01 | 17.51 | 61.7 | 39.9 | 70.1 | 73.1 | 97.4 |
| 4, R_0 | 69.84 | 58.17 | 31.71 | 22.10 | 59.4 | 37.7 | 67.2 | 71.4 | 94.4 |
| 4, T17_0 | 33.90 | 16.83 | 19.16 | 22.33 | 48.6 | 23.6 | 52.7 | 67.2 | 90.3 |
<!-- end:size -->

V's push at the name is 1.05 [1.01, 1.09] of R's: V is the slightly larger push, by about a twentieth. The
norms of the three verdict-loss updates are alike (69.16, 66.03 and 69.84 for R); T's is half (33.90).

## 6. What this model forced, and what was added after the freeze

- **Before the freeze** (plan, sections 8b and 9): gradient checkpointing, so that the batch of 32 runs whole
  on a 24 GB card; 816 steps and no doubling (fits of 1,632 steps do not fit the cap); the output map in half
  precision; no scaled reading, since the dev fit's mean push at the name (0.5807) was under the line; world 4
  only.
- **After the freeze, before R_0, V_1 and any reading** (plan, section 10): the cap of 11,000 with the 1,773
  lost seconds counted, the second R fit dropped, a guard of 2,400 s per fit. Design, lines and labels are as
  frozen.
- **Exploratory, after the verdict, no label** (`results/o7/normlook.json`): share of the update's squared norm
  in the first third of the layers: V 0.712 and 0.723; R 0.694; T 0.247. As on granite, the scrambled fit puts
  as much of its update early as the verdict fit, and the value-loss fit does not. An early update is then a
  property of the verdict loss on these prompts, taught values or not; the write of the value at the name is
  what V has over R.

## 7. My probabilities against the outcome

| label | p at the freeze | outcome |
|---|---|---|
| every V fit takes at the first try | 0.90 | yes |
| record: WRITTEN / IN PART / NOT WRITTEN / NOT READABLE | 0.66 / 0.24 / 0.03 / 0.07 | WRITTEN |
| NOTHING LEFT | 0.80 | yes |
| control MET | 0.88 | yes |
| free reply: SAID FREELY / IN PART / NOT SAID FREELY | 0.22 / 0.50 / 0.28 | IN PART |
| ratio: NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH | 0.06 / 0.30 / 0.50 / 0.14 | BETWEEN |
| verdict by position: AT THE NAME / MIXED | 0.35 / 0.55 | MIXED |
| whole fit: SAID / IN PART / DEAD | 0.62 / 0.33 / 0.05 | SAID |
| first third carries two thirds or more of the mean gain | 0.85 | yes |

Every outcome is the one I gave the most weight. That is weak evidence about my calibration: the dev fit on
world 99 had already shown 30.7 at the name and 28.1 for the first third before the freeze.

## 8. What I would not claim

- **Not a second world, and not a second null.** One world of 64 people, two V fits, one R fit. The plan's
  second R fit was not run; a second R draw could stand a few points higher or lower than 8.8 (on granite the two R
  fits of a world differed by 1 to 2 points).
- **Not the family, and not the prompt.** One model revision, with its template's default system turn in every
  prompt. The same fits without that turn were not made.
- **Not that the first third is special to the verdict loss.** No value-loss fit was read by thirds here, and
  the scrambled fit's update sits as early as the verdict fit's.
- **Not a size control.** No scaled reading was made; V's push at the name is 1.05 of R's, a small difference
  that this test does not remove.
- **Not that the verdict runs through the name alone.** The label is MIXED: with the fit off at the name the
  verdict is still right on about half of the facts against a quarter by chance.
- **Not that the model can say the value.** The free reply gains 8.3 and 5.7 points; the verdict fit writes
  about a third to two fifths of what a value-loss fit writes.
- **Not the ratio as a constant across models.** T here ended at a loss of 0.0001 after 204 steps, a more
  finished fit than T on the 4B (0.1107 in V-17f's record); the denominator is not the same thing on the two
  models.
- **Not the cost.** 1,773 of the seconds are lost launches, and the cap was raised after the loss. No number
  was read between the loss and the ruling but the fit records of V_0 and T.
- **Not beyond this recipe:** rank 64, one rate, 64 people, two fits per cell.

## 9. GPU time and files

9,180.1 GPU-seconds of the cap of 11,000 (dev stage and the two lost launches, 1,773 s, included).

Deleted after this result (no planned reading needs them): the four adapters of the scored fits (2.6 GB); the
dev adapter and the duplicate of T went earlier. Kept in git: the fit records with every loss, the readings,
`analysis.json`, `tables.md`, the logs of the two lost launches. Kept on disk elsewhere: the six adapters of
Qwen3.5-4B in V-17f's folder, for P-9 and P-10.
