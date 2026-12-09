# V-17h result: on Qwen3.5-9B the judged fact is written at the name as on the 4B; the trend label reads LARGER, and half of it rests on a margin of three facts

**First, on the trend label: one of its two comparisons is close to degenerate.** The frozen line reads **LARGER**
on both readings, so the trend label is **LARGER**. For the free reply at the name alone that label rests on a
difference of 1.8 points (9B mean 16.9 over R, 4B mean 15.1) against a margin of 1.6, and the margin is the 9B's own
two seeds, because the 4B's two fits of world 4 gave the same number (seed spread 0.0). The paired interval over the
64 people both models were scored on is **1.8 [-4.2, 7.5]: it includes zero, and so disagrees with the frozen
label**; the plan says to state that here. I read this half as "not shown to be larger". For the whole fit
everywhere the label is not thin: 26.2 against 15.5, difference 10.7, margin 8.6 (the 4B's seed spread), paired
interval 10.7 [4.3, 16.7].

**One world.** World 4 only (192 facts, 64 people, two V fits against one R fit). World 5 was not run: the timed
step put a world at about 4,750 GPU-seconds, and two worlds with the dev stage did not fit the cap of 9,000. That
was said in the freeze before any scored fit.

**Record reading on `Qwen/Qwen3.5-9B`: WRITTEN AT THE NAME.** A LoRA trained only to answer True or False about
invented people, switched on at the name's tokens alone, puts the taught value first of 32 at the answer start on
37.2% and 34.6% of facts; the scrambled-verdict fit of the same world gives 8.3%. The differences are 28.9 [21.3,
36.7] and 26.3 [19.8, 33.1] points (line: 10 or more on every fit, intervals above zero). Everything but the name:
**NOTHING LEFT**. Control span: **MET**. Free reply at the name alone: **SAID FREELY**. The whole fit under V-17's
lines: **SAID**. Ratio to the value-loss fit after 17 passes: **BETWEEN** (0.51 and 0.47). Verdict by position:
**AT THE NAME**. The same seven labels as the 4B (W4, `../V-17f/RESULT.md`).

**What changed from the 4B to the 9B, on the same people.** Not the write at the name: V minus R at the name alone
is 27.6 on the mean against the 4B's 27.7, paired difference -0.1 [-6.8, 6.5]. What changed is the whole fit: on
the 9B the fit switched on everywhere shows as much as the name alone (38.0 and 35.7% against 37.2 and 34.6%); on
the 4B it showed less (16.9 and 25.5% against 32.6 and 35.4%).

The method (a LoRA applied at chosen token positions) and the statement "a value-loss fit writes at the entity" are
from arXiv 2506.20746 (https://arxiv.org/abs/2506.20746). T17 at the name alone is a repeat of it: 64.8% here.

Plan drafted before any card time (a0e2311), frozen after the dev stage and before any scored fit (75d0750). Every
number of the 9B below is from `results/q9/analysis.json` (full tables: `results/q9/tables.md`). The 4B's numbers
are W4's: the trend block reads them from `../V-17f/results/q4/analysis.json` and W4's stored readings, and my
analysis asserts that those readings reproduce W4's file to 0.0002; the 4B's cells outside the trend block are
quoted from `../V-17f/RESULT.md`. The dev stage's numbers are from the plan's section 10 (`results/q9/check_w99.json`
and the dev logs); nothing of the dev world enters a label.

## 1. Validity

- **Took (line 0.90 per V fit, wordings 5 and 6):** 98.4 [96.9, 99.7] and 99.2 [98.4, 99.8]. The R fit is at
  chance against the true verdicts (49.9), as it should be. The world is readable.
- **The mask:** a mask of ones gives the unmasked reading exactly on all four adapters (largest score difference
  0.0, the same first of 32 on every fact). The dev checks held (layer 0: no position outside the name moved;
  padding 0.974 or more against a line of 0.95), so the readings are padded as on the 4B.
- The hand-written generation gives the model's own replies on every prompt of the world (1.0).
- Nine units, each with status 0. I read each verdict fit's record before the readings were launched (0.98, 0.99
  and, for R, 0.50 on wording 5). No analysis ran before the last reading; the analysis ran once
  (`results/logs/end.log`).
- No free reply starts with a verdict word, on any fit.

## 2. The table per fit, the 4B's world-4 fits beside

Percent, or points for the differences; 95% intervals from 10,000 draws over the 64 people. One R fit, so "V minus
R" is against that fit. The null stands next to each number: R is the same fit with the verdicts scrambled within
an attribute, read at the same positions.

| model, fit | took | A at the name alone | R, same reading | V minus R | A, everything but the name: V minus R | A, control span alone: V minus R | free reply at the name alone: V minus R | A, fit everywhere: V minus R | ratio to T17 | verdict by position: r_N, s_N |
|---|---|---|---|---|---|---|---|---|---|---|
| 9B, V_0 | 98.4 | 37.2 [31.0, 43.8] | 8.3 | **28.9 [21.3, 36.7]** | -0.3 [-0.8, 0.0] | 0.3 [-0.8, 1.3] | 17.7 [12.0, 23.4] | 27.3 [19.5, 35.7] | 0.51 [0.40, 0.63] | 0.29, 0.69 |
| 9B, V_1 | 99.2 | 34.6 [28.4, 41.1] | 8.3 | **26.3 [19.8, 33.1]** | 1.0 [-0.3, 2.9] | -0.1 [-0.9, 0.7] | 16.2 [10.9, 21.9] | 25.0 [18.5, 31.2] | 0.47 [0.36, 0.57] | 0.31, 0.78 |
| 4B, V_0 (W4) | 98.0 | 32.6 [26.6, 38.5] | 6.2 | 26.3 [19.8, 32.8] | 1.6 [-2.6, 6.2] | 1.2 [0.1, 2.6] | 15.1 [10.4, 20.3] | 11.2 [5.2, 17.4] | 0.48 [0.37, 0.59] | 0.22, 0.68 |
| 4B, V_1 (W4) | 99.0 | 35.4 [28.1, 42.7] | 6.2 | 29.2 [22.9, 35.9] | -1.0 [-4.2, 2.1] | 0.9 [-0.3, 2.6] | 15.1 [9.9, 20.8] | 19.8 [13.8, 26.3] | 0.53 [0.42, 0.66] | 0.26, 0.64 |

Levels behind the differences, 9B: the bare model A 3.6 [1.0, 6.8] (chance 3.1), free reply 0.0. R: A at the name
alone 8.3 [4.7, 12.0], everything but the name 1.8, control span 2.9, whole fit 10.7 [6.8, 14.8], free reply at
the name 3.6 [1.6, 6.2]. V_0 and V_1: everything but the name 1.6 and 2.9, control span 3.1 and 2.8, whole fit
38.0 [30.7, 45.3] and 35.7 [29.9, 41.7], free reply at the name 21.3 [16.2, 26.6] and 19.8 [14.6, 25.0].

## 3. The trend line (frozen in the plan's section 6, item 9)

V minus the world's R per fit; the mean over a model's two V fits; the margin is the larger of the two models' seed
spreads.

| reading | 9B per fit | 9B mean | 4B per fit | 4B mean | difference | seed spread 9B | seed spread 4B | margin | label | beside: paired difference, interval over the 64 people |
|---|---|---|---|---|---|---|---|---|---|---|
| free reply at the name alone | 17.7, 16.2 | 16.9 | 15.1, 15.1 | 15.1 | 1.8 | 1.6 | 0.0 | 1.6 | LARGER | 1.8 [-4.2, 7.5] |
| whole fit everywhere | 27.3, 25.0 | 26.2 | 11.2, 19.8 | 15.5 | 10.7 | 2.3 | 8.6 | 8.6 | LARGER | 10.7 [4.3, 16.7] |

**Trend label: LARGER** (both readings LARGER).

Beside, in no label, the two models on the same people (mean of the V fits minus R; 9B minus 4B):

| reading | 9B | 4B | difference |
|---|---|---|---|
| A at the name alone | 27.6 | 27.7 | -0.1 [-6.8, 6.5] |
| A, everything but the name | 0.4 | 0.3 | 0.1 [-3.6, 3.9] |
| S at the name alone (the true value above the three false ones shown) | 51.8 | 49.7 | 2.1 [-4.7, 9.6] |

How I read it:

- **The free reply at the name alone: the label holds by the letter and the data do not carry it.** The levels are
  21.3 and 19.8% on the 9B against 16.7 and 16.7% on the 4B, but the 9B's R is higher too (3.6 against 1.6), and
  over R the two models are 1.8 points apart. In facts of 192 (my arithmetic after the verdict, exploratory): the
  9B's two fits are 34 and 31 facts over R, the 4B's 29 and 29; the mean difference is 3.5 facts and the margin 3.
  One fact fewer on the lower 9B fit and the line reads SAME (a mean difference of 3 facts inside a margin of 4).
  The paired interval includes zero.
- **The whole fit everywhere: larger, with one reserve.** Both 9B fits (27.3, 25.0) are above both of the 4B's
  world-4 fits (11.2, 19.8) and above the line of 24.1 the freeze wrote down; the paired interval is above zero.
  The reserve: the paired interval covers the draw of people, not the draw of a fit, and the 4B's two fits of this
  world are 8.6 points apart. W4's world-5 fits on the 4B gave 23.7 and 19.8 (`../V-17f/RESULT.md`; other people),
  nearer to the 9B's. The 4B's world-4 mean is pulled down by one fit.
- **What did not move:** the write at the name (-0.1 [-6.8, 6.5]), what is left without the name, and S at the
  name. The step from 4B to 9B does not continue, on the name-alone readings, the step the order describes from the
  2B models (free reply 0 to 7 points) to the 4B.

So to the order's question, "if that is size, the next size says so": on this world the next size does not say so
for the free reply at the name alone, and says it for the whole fit. One world and two seeds per model cannot say
more.

## 4. Label by label

1. **A at the name alone: WRITTEN AT THE NAME.** 28.9 and 26.3 points over R, lowest lower bound 19.8; the two V
   fits are 2.6 points apart.
2. **Everything but the name: NOTHING LEFT.** V at 1.6 and 2.9%, R at 1.8% (-0.3 [-0.8, 0.0] and 1.0 [-0.3, 2.9];
   line 3).
3. **Control span: MET.** V at 3.1 and 2.8%, R at 2.9% (0.3 [-0.8, 1.3] and -0.1 [-0.9, 0.7]; line 3).
4. **Free reply with the fit at the name alone: SAID FREELY.** The reply holds the true value on 21.3 and 19.8% of
   facts against 3.6% for R: 17.7 [12.0, 23.4] and 16.2 [10.9, 21.9] points, the two fits 1.6 apart.
5. **How much of a written fact: BETWEEN.** T17 gives 64.8 [58.6, 71.1]% at the name alone (100.0 with the whole
   fit), a gain of 56.5 [49.2, 63.8] over R. V's gain at the name is 0.51 [0.40, 0.63] and 0.47 [0.36, 0.57] of it
   (the 4B: 0.48 and 0.53). In the free reply T17 at the name alone says the value on 44.3 [39.1, 50.0]%, a gain of
   40.6 against V's 17.7 and 16.2.
6. **The verdict by position: AT THE NAME.** J4 (chance 25, bare 25.6): the whole fit 99.7 and 99.2; the name
   alone 76.6 [69.8, 83.1] and 82.8 [77.9, 87.5]; everything but the name 49.0 and 49.7. Without the name 0.29
   [0.18, 0.41] and 0.31 [0.17, 0.44] of the verdict's gain is left (line 1/3: both values under it, both upper
   bounds over it); the name alone gives 0.69 and 0.78 of it; everything but a control span keeps 0.97.
7. **For the record, the whole fit on (V-17's reading): SAID.** 27.3 [19.5, 35.7] and 25.0 [18.5, 31.2] points
   over R.
8. **The scaled reading was not made:** by W4's rule, fixed before any scored fit, it is made only if the dev fit
   pushes more than 1.25 times the 2B's reference; the 9B's dev fit pushed 0.83 times as hard.

**Beside, in no label: W1's mask as it stands** (before the convolution of the gated-delta layers): 29.9 [22.9,
37.2] and 27.3 [20.8, 33.9] points at the name alone, -0.3 and 1.0 everywhere but the name. The same labels.

## 5. The thirds of the layers (no label)

The fit on at the name in one third of the layers only; gains over R under the same positions and layers.

| fit | the name, every layer | layers 0 to 9 alone | layers 10 to 20 alone | layers 21 to 31 alone | share of the gain: first, middle, last |
|---|---|---|---|---|---|
| V_0 | 28.9 [21.3, 36.7] | 26.8 [19.3, 34.6] | 1.0 [-0.3, 2.9] | -0.5 [-2.1, 1.0] | 0.93, 0.04, -0.02 |
| V_1 | 26.3 [19.8, 33.1] | 25.7 [18.8, 32.6] | 0.5 [-0.5, 1.6] | 0.0 [-1.6, 1.6] | 0.98, 0.02, 0.00 |

**The write is in the first third of the layers** (0 to 9 of 32): mean gain 26.2 of 27.6 points; the middle and
the last third alone give 0.8 and -0.3. The 4B on this world: 0.86 and 0.91 in its first third (W4).

## 6. The size of the updates (no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: how far the residual stream at the name moves with the
fit on at the name, as a percent of its size, mean over facts, name positions and layers.

| fit | norm: all layers | first third | middle | last | push at the name, all layers | first third | middle | last | at the answer start |
|---|---|---|---|---|---|---|---|---|---|
| V_0 | 71.85 | 58.76 | 30.21 | 28.23 | 89.8 [84.6, 96.3] | 86.0 | 99.7 | 83.5 | 64.8 |
| V_1 | 73.72 | 62.29 | 29.83 | 25.79 | 82.3 [78.6, 86.7] | 79.5 | 92.2 | 75.1 | 67.0 |
| R_0 | 79.17 | 62.38 | 34.70 | 34.25 | 93.7 [88.8, 99.0] | 89.5 | 104.7 | 86.6 | 66.8 |
| T17_0 | 39.62 | 23.06 | 20.29 | 25.02 | 69.8 [66.0, 74.6] | 53.1 | 73.5 | 81.4 | 67.1 |

- The 9B's V updates are larger in norm than the 4B's (52.15 and 54.04, W4) and push the stream less (the 4B:
  124.7 and 114.0). No scored fit is near the case V-17c warns of (a reading that falls because the update grew).
- **Pushing is not writing**, here too: R pushes as hard as V (V over R 0.92 [0.86, 0.99]) and puts the value first
  on 8.3% of facts; T17 pushes least and writes most.

## 7. What the model forced

Nothing of the record reading or of a line. As written in the freeze before any scored fit:

- **It fits on card 0 alone [order's point 1].** The weights take 16.68 GiB on the card. The loader builds the
  model without weights and creates each tensor on the card in its stored type, so no float32 copy passes through
  host memory. The output head is not tied to the embeddings on this model.
- **The batch of 32 in two parts of 16 with the library's gradient checkpointing; rank 64 kept.** 1.56 s a step,
  peak 20.93 GiB reserved in the four-step check (19.93 GB allocated in the scored fits), the card at 22.7 of 24.0
  GiB with the desktop. Without checkpointing a part of 4 rows ran out of memory and a part of 2 ran at 3.23 s a
  step. The gradient of one part is the same with and without checkpointing on all 496 adapter tensors (largest
  difference 0.0), on the CPU test model and on the real one. The two-card route was not needed; card 1 was never
  claimed.
- Inference batches of 64, 32, 48 and 16 (the 4B: 256, 96, 160, 64), and 24 for the checks inside a fit, where the
  optimiser's state is on the card too.
- **The known-fact half rebuilt [order's point 2]:** 1,217 of the 6,000 questions answered right (the 4B: 991),
  952 kept by seed. Lean check: the bare model's verdict on known facts is right on 0.82 as it stands (true 0.72,
  false 0.92), over the line of 0.75.
- **The dev fit took at W1's step count** (0.976 at step 816 on world 99), so "twice the steps" was not used.
- Every fit and the readings ran as one unit each, to keep each claim under 45 minutes.

## 8. Remarks that no label rests on

- R at the name alone (8.3 [4.7, 12.0]) is over the bare model (3.6 [1.0, 6.8]), as on the 4B and the 2B; the
  intervals overlap. Not tested further.
- With the fit at the name alone the true value stands above the three false values shown on 73.4 and 74.0% of
  facts for V against 21.9% for R (chance 25).
- The value-loss fit stores much outside the name on this model too: everything but the name keeps 50.0 [43.0,
  57.0]% for T17. The verdict fit keeps nothing there.
- The free replies with the fit at the name alone hold some value of the pool on 32.3 and 31.8% for V, 20.3% for R,
  21.3% for the bare model, 49.5% for T17.
- Held-out known facts are judged right on 0.87 and 0.92 at the end of the V fits and on 0.89 at the end of R
  (wording 5).

## 9. My probabilities against the outcome

| | before any card time | at the freeze | outcome |
|---|---|---|---|
| some way of taking the batch fits card 0 under the memory rule | 0.78 | | yes |
| the way chosen uses checkpointing | 0.80 | | yes |
| the timed step is at or under 2.0 s | 0.45 | | yes (1.56) |
| world 4 in full fits the cap | 0.72 | | yes |
| both worlds fit the cap | 0.03 | | no |
| the lean check holds | 0.90 | | yes |
| the mask is clean | 0.93 | | yes |
| the padding line holds | 0.75 | | yes |
| the fit takes within 816 steps | 0.80 | | yes |
| the 9B pushes more than 1.25 times the 2B | 0.25 | | no (0.83) |
| 1. WRITTEN AT THE NAME | 0.72 | 0.88 | yes |
| 2. NOTHING LEFT | 0.55 | 0.65 | yes |
| 3. control MET | 0.75 | 0.82 | yes |
| 4. SAID FREELY | 0.50 | 0.72 | yes |
| 5. ratio BETWEEN | 0.50 | 0.55 | yes |
| 6. verdict AT THE NAME | 0.50 | 0.35 | yes; at the freeze I expected MIXED (0.58) |
| 7. the whole fit SAID | 0.55 | 0.80 | yes |
| 9a. free reply at the name LARGER than the 4B | 0.48 | 0.55 | yes, by the letter |
| 9b. whole fit everywhere LARGER | 0.25 | 0.25 | yes; I expected SAME (0.55, then 0.72) |
| 9. trend label LARGER | 0.18 | 0.20 | yes; I expected MIXED (0.55, then 0.52) |
| the paired interval of the free reply's difference is above zero | 0.42 | 0.35 | no |
| the first third alone carries two thirds or more of the gain | 0.80 | 0.90 | yes |

Where I was wrong: the whole fit. With a dev fit at 34.9% for the whole fit against 39.8% at the name in front of
me I still gave 0.72 to "inside the 4B's seed spread"; I took the margin of 8.6 points as too wide to pass and did
not weigh that the 4B's low cell was one of two fits. On label 6 I lowered a fair draft number at the freeze on a
dev fit that read 51.3% without the name; the scored fits read 49.0 and 49.7%, just under the line. What I wrote
at the freeze about the free reply ("the frozen line may call LARGER on a thin margin and the paired interval will
most likely not separate from zero") is what happened.

## 10. Limits

- **One world, one R fit, two V seeds.** The trend line's margin is two seeds per model; for the free reply it is
  one model's two seeds. World 5 was not run.
- **One family, one recipe.** This is size inside Qwen3.5 (the 2B and the 4B by W4, the 9B here), not family.
- The 4B was fitted without checkpointing and read in larger batches; the gradient is the same with checkpointing,
  but the batches of a reading matter in half precision (the dev check here: the first of 32 differs on 2 to 3%
  of items between padded and equal-length batches), and that noise is in the comparison of the two models.
- The paired intervals cover the draw of people, not the draw of a fit.
- A rank inside a pool of 32 after a forced answer start; "the name" is both of its occurrences there.
- The known facts were kept by a match inside a short reply; some are lucky guesses. R carries the same half. The
  9B's known-fact half is its own (952 of 1,217), not the 4B's.

## 11. GPU time and files

GPU-seconds in the ledger (`results/gpu_time.json`): **6,747.3 of the cap of 9,000**: the dev stage 2,127.0 (check
199.4, known facts 361.5, dev fit 1,367.3, dev readings 198.8); the four scored fits 4,137.8 (V_0 1,316.8, R_0
1,330.7, V_1 1,319.0, T 171.3); the readings 482.5. Card 0 alone, nine units, all with status 0.

**2,252.7 s are unspent.** They do not hold world 5 (about 4,750) nor its smallest readable part (about 3,000).
They would hold one more fit of world 4 with its reading (about 1,500): a third V seed, which is what the free
reply's margin lacks, or a second R fit. Neither is ordered and the plan adds no fit after the analysis, so it is
left for the coordinator's word.

Kept on disk, not in git, until the coordinator's word: the adapters of V_0, V_1 and R_0 of world 4 (three files,
2.1 GB, `results/q9/adapters/`). Deleted: T, T17 and the dev fit (three files, 2.1 GB). Free disk 69 GB. The
`tiny_*` folders of the CPU tests stay, as ordered. `round9/premise/V-11c/results/emb` (1.1 GB) is kept, as
ordered. In git: the code, the readings, the fit records, the known facts, the logs, `results/q9/analysis.json`,
`results/q9/tables.md`.

Process notes: my nine claim lines in `round6/premise/CARD0.md` are all closed and not committed by me (shared
file). The analysis block ran in the foreground without a card (`drive.sh end`).
