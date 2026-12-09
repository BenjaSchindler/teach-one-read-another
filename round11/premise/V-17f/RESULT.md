# V-17f result: on Qwen3.5-4B the judged fact is written at the name, and more of it; gemma-4-E2B was not run

**Record reading on `Qwen/Qwen3.5-4B`: WRITTEN AT THE NAME.** A LoRA trained only to answer True or False about
invented people, switched on at the name's tokens alone, puts the taught value first of 32 at the answer start in
32.6%, 35.4%, 32.0% and 33.3% of facts on the four fits of worlds 4 and 5; the scrambled-verdict fit of the same
world gives 6.2% and 5.5%. The differences are 26.3, 29.2, 26.6 and 27.9 points, each with its interval above zero
(the line asks 10 or more on every fit). With the fit on everywhere but the name nothing is left (**NOTHING LEFT**:
1.6, -1.0, -0.3 and 1.3 points over R), and a control span of as many positions gives next to nothing (**MET**: 0.5
to 2.1). O-49 repeats on a model of twice the size, on people nobody had scored, with W1's recipe but for a batch
taken in two parts.

Two labels differ from the 2B's (V-17d) and both go the stronger way: the free reply with the fit at the name alone
is **SAID FREELY** (13.0 to 15.1 points over R; the 2B: IN PART), and the whole fit as it stands is **SAID** under
V-17's lines (11.2 to 23.7 points; the 2B: IN PART).

**The second family was not tested.** The 4B cost 0.83 s a step against the 2B's 0.35, and my two failed dev runs
cost 449 s. After the 4B's minimum 950 GPU-seconds of the 8,000 were left; gemma-4-E2B needs about 3,000. By the
plan's rule it was not started. That is not a result about gemma.

Plan drafted before any card time (96f6206), frozen for the 4B after its dev stage (860e7bf). Every number below is
from `results/q4/analysis.json`; the full tables are in `results/q4/tables.md`. The 2B's figures quoted beside are
mine, from `../V-17d/RESULT.md` (worlds 1 and 2); MiniCPM5-2B's are W1's, from `../V-17b/RESULT.md` and
`../V-17c/RESULT.md`. The worlds differ between the models, so a difference between two models here is a difference
of model and of world together.

## 1. Validity

- **Took (line 0.90 per V fit):** 98.0, 99.0, 98.3 and 99.0 on the 1,536 held-out statements. Both worlds readable.
  The R fits are at chance against the true verdicts (50.1, 52.3), as they should be.
- **The mask:** a mask of ones gives the unmasked reading exactly on every one of the eight adapters (score
  difference 0.0); the dev checks of the plan's section 9 held (layer 0: no position outside the name moved; padding
  0.953 or more against a line of 0.95).
- The hand-written generation gives the model's own replies on every prompt of both worlds.
- Every scored unit ended with status 0. No analysis was run before the last reading; the analysis ran once.
- I read each world's fit log before its readings: the V fits stood at 0.98 and 0.99 on wording 5 at their end.

## 2. The table per fit

Percent, or points for the differences; 95% intervals from 10,000 draws over the 64 people. One R fit per world
(the order's least; the cap did not hold a second), so "V minus R" is against that fit.

<!-- table:fits -->
| world, fit | took | A at the name alone | the world's R fit | V minus R | A, everything but the name: V minus R | A, control span alone: V minus R | free reply at the name alone: V minus R | A, fit everywhere: V minus R | ratio to T after 17 passes | verdict by position: r_N, s_N |
|---|---|---|---|---|---|---|---|---|---|---|
| 4, V_0 | 98.0 | 32.6 [26.6, 38.5] | 6.2 | **26.3 [19.8, 32.8]** | 1.6 [-2.6, 6.2] | 1.2 [0.1, 2.6] | 15.1 [10.4, 20.3] | 11.2 [5.2, 17.4] | 0.48 [0.37, 0.59] | 0.22, 0.68 |
| 4, V_1 | 99.0 | 35.4 [28.1, 42.7] | 6.2 | **29.2 [22.9, 35.9]** | -1.0 [-4.2, 2.1] | 0.9 [-0.3, 2.6] | 15.1 [9.9, 20.8] | 19.8 [13.8, 26.3] | 0.53 [0.42, 0.66] | 0.26, 0.64 |
| 5, V_0 | 98.3 | 32.0 [25.8, 38.3] | 5.5 | **26.6 [19.5, 33.3]** | -0.3 [-2.3, 2.1] | 2.1 [0.5, 4.2] | 13.0 [7.8, 18.2] | 23.7 [17.2, 30.5] | 0.45 [0.34, 0.56] | 0.30, 0.68 |
| 5, V_1 | 99.0 | 33.3 [26.6, 40.1] | 5.5 | **27.9 [21.3, 34.6]** | 1.3 [-0.3, 3.4] | 0.5 [-1.0, 2.6] | 13.5 [7.8, 19.3] | 19.8 [13.3, 26.3] | 0.47 [0.36, 0.60] | 0.28, 0.69 |
<!-- end:fits -->

The bare model: A 2.9 (world 4) and 3.4 (world 5); chance 3.1.

## 3. Label by label

1. **A at the name alone: WRITTEN AT THE NAME.** 26.3 to 29.2 points over R (the 2B: 11.7 to 22.1; MiniCPM5: 13.8
   to 23.4). The lowest lower bound is 19.5. The two fits of V in a world differ by 2.9 points at most.
2. **Everything but the name: NOTHING LEFT.** V is at 2.1 to 6.2%, R at 3.1 and 5.0%.
3. **Control span: MET.** V at 2.6 to 5.2%, R at 1.7 and 3.1%. On two fits the interval of V minus R is above zero
   (1.2 [0.1, 2.6] and 2.1 [0.5, 4.2]); both are under the line of 3.
4. **Free reply with the fit at the name alone: SAID FREELY.** The reply holds the true value in 16.7, 16.7, 16.7
   and 17.2% of facts against 1.6 and 3.6% for R: 15.1, 15.1, 13.0 and 13.5 points over R, every interval above
   zero, and the two fits of an arm 0.5 points apart at most. No reply starts with a verdict word. On the 2B the
   same reading gave 0.0 to 5.2 points. This is the label I gave least to (0.20 at the freeze).
5. **How much of a written fact: BETWEEN.** The value-loss fit after 17 passes (T17) gives 60.9 and 64.3% at the
   name alone (100.0 and 99.0 with the whole fit). V's gain at the name is 0.48, 0.53, 0.45 and 0.47 of T17's (the
   2B: 0.22 to 0.39; MiniCPM5: 0.25 to 0.41). About half of what saying the fact writes there, with intervals from
   0.34 to 0.66.
6. **The verdict by position: AT THE NAME** on every fit. Without the name 0.22, 0.26, 0.30 and 0.28 of the
   verdict's gain is left (line 1/3; every upper bound crosses it); the name alone gives 0.64 to 0.69 of it.
   Everything but a control span keeps all of it (0.98 to 1.00).
7. **For the record, the whole fit on (V-17's reading): SAID.** 11.2, 19.8, 23.7 and 19.8 points over R, every
   interval above zero. The whole fit still shows less than the name alone on every fit (16.9, 25.5, 29.4 and 25.5%
   against 32.6, 35.4, 32.0 and 33.3%), but far less is covered than on the 2B (0.8 to 12.5 points there). The
   weakest fit, world 4 V_0, is at 11.2 against a line of 10, and the two V fits of world 4 are 8.6 points apart.
8. **The scaled reading was not made:** by the frozen rule it is made only if the model's dev fit pushes more than
   1.25 times the 2B's; it pushed 1.03 times as hard.

**Beside, in no label: W1's mask as it stands** (before the gated-delta layers' convolution): 27.1, 28.9, 25.8 and
27.3 points at the name alone, 1.8, -0.8, -1.3 and 1.3 everywhere but the name. The same labels.

## 4. The thirds of the layers (the order's point 4; no label)

The fit on at the name in one third of the layers only. Gains are over the world's R fit under the same positions
and layers.

<!-- table:thirds -->
| world, fit | A, name in all layers | layers 0 to 9 alone | layers 10 to 20 alone | layers 21 to 31 alone | the world's R: all, first, second, last third | share of the gain over R: first, second, last third |
|---|---|---|---|---|---|---|
| 4, V_0 | 32.6 | 32.6 [26.8, 38.5] | 2.6 [0.5, 5.7] | 2.3 [0.5, 4.7] | 6.2; 9.9; 3.1; 3.1 | 0.86, -0.02, -0.03 |
| 4, V_1 | 35.4 | 36.5 [29.7, 43.5] | 2.0 [0.4, 4.1] | 3.1 [0.5, 6.2] | 6.2; 9.9; 3.1; 3.1 | 0.91, -0.04, 0.00 |
| 5, V_0 | 32.0 | 29.4 [24.0, 34.9] | 2.9 [0.8, 5.2] | 3.4 [1.0, 6.0] | 5.5; 5.2; 3.4; 3.4 | 0.91, -0.02, 0.00 |
| 5, V_1 | 33.3 | 29.9 [24.0, 35.9] | 3.6 [1.6, 6.2] | 3.6 [1.3, 6.2] | 5.5; 5.2; 3.4; 3.4 | 0.89, 0.01, 0.01 |
<!-- end:thirds -->

**The write is in the first third of the layers** (layers 0 to 9 of 32): alone it gives 0.86, 0.91, 0.91 and 0.89
of the gain of all layers (mean gain 24.6 of 27.5 points). The middle and the last third alone give nothing (-0.5
and -0.1 points on the mean). This is what W1 found on MiniCPM5 (1.04 of the gain in its first third).

## 5. The size of the updates (the order's point 4; no label)

Norm: Frobenius norm of scale x B x A over the maps. Push: how far the residual stream at the name moves with the
fit on at the name, as a percent of its size, mean over facts, name positions and layers.

<!-- table:size -->
| world, fit | norm of the update: all layers | first third | second third | last third | push at the name (percent of the stream's size), all layers | first third | second third | last third | at the answer start |
|---|---|---|---|---|---|---|---|---|---|
| 4, V_0 | 52.15 | 42.12 | 24.88 | 18.10 | 124.7 | 117.0 | 149.7 | 106.8 | 66.8 |
| 4, V_1 | 54.04 | 41.01 | 22.55 | 27.03 | 114.0 | 113.4 | 129.8 | 98.6 | 72.2 |
| 4, R_0 | 67.48 | 42.34 | 31.57 | 42.01 | 151.4 | 117.8 | 146.1 | 187.3 | 66.6 |
| 4, T17_0 | 29.47 | 15.57 | 15.93 | 19.30 | 77.2 | 66.3 | 81.3 | 82.8 | 72.0 |
| 5, V_0 | 52.40 | 42.78 | 23.83 | 18.64 | 102.7 | 110.3 | 118.3 | 80.3 | 70.4 |
| 5, V_1 | 52.46 | 40.27 | 22.31 | 25.16 | 103.6 | 110.9 | 117.6 | 83.1 | 74.8 |
| 5, R_0 | 56.41 | 43.15 | 24.17 | 27.12 | 110.0 | 117.6 | 122.2 | 90.8 | 71.9 |
| 5, T17_0 | 29.77 | 15.63 | 15.94 | 19.68 | 79.6 | 68.6 | 84.0 | 85.3 | 74.0 |
<!-- end:size -->

- The V fits push at the name by 102.7 to 124.7% of the stream's size (the 2B's dev fit: 108%; the 4B's: 112%). No
  scored V fit is over 1.25 times the 2B's reference, so the case V-17c warns of (a reading that falls because the
  update has grown) is not the one here.
- **Pushing is not writing.** The scrambled fits push as hard or harder (151.4 and 110.0%; V over R 0.79 and 0.94)
  and put the value first on 6.2 and 5.5% of facts. T17 pushes least (77.2 and 79.6%, norm 29.5 and 29.8 against
  52 to 54 for V) and writes most (60.9 and 64.3%).
- The norms of V are 1.5 to 1.6 times the 2B dev fit's (34.73), over more and wider maps; the push is about the
  same.

## 6. What the model forced

Nothing of the record reading or of a line. As written in the freeze before any scored fit:

- **The batch of 32 in two parts of 16**, gradients summed, one step (the same 32 rows as the whole batch, the loss
  divided by 32). The whole batch ran out of memory on the 24 GB card; two parts peak at 19.8 GB. The rank is 64
  **[order]**.
- Inference batches of 256, 96, 160 and 64 against the 2B's 384, 160, 256 and 96.
- The known-fact half drawn from the questions answered right among a seeded 6,000 of the 11,744 (991 right, 952
  kept by seed), to halve the cost of that step. The bare model's verdict on known facts: 0.80 as it stands, over
  the lean check's 0.75 without moving the threshold (the 2B: 0.72, and 0.81 at the median margin).
- The dev fit took at W1's step count (0.984 at step 816), so "twice the steps" was not used.
- A world's four fits ran in two units, to keep each claim under 45 minutes.

## 7. Remarks that no label rests on

- R at the name alone (6.2 and 5.5%) is over the bare model (2.9 and 3.4%) in both worlds, as on the 2B. In world
  4 R's interval leaves the bare model's level just out (6.2 [3.1, 9.9]); in world 5 it does not. Not tested
  further.
- With the fit at the name alone the true value stands above the three false values shown with the name on 75.0,
  76.6, 70.3 and 70.8% of facts for V against 26.0 and 26.6% for R (chance 25; column S of the tables, no line
  fixed on it; the 2B: 62.5 to 73.4).
- A value-loss fit stores much outside the name on this model too: everything but the name keeps 46.4 and 35.2%
  for T17. The verdict fit keeps nothing there.
- Held-out known facts are judged right on 0.90, 0.85, 0.88 and 0.84 at the end of the V fits and on 0.85 and 0.88
  at the end of the R fits (wording 5; the dev fit: 0.87). The verdict on what the model knew does not fall apart
  beside the invented people.

## 8. My probabilities against the outcome

| | before any card time | at the freeze | outcome |
|---|---|---|---|
| the 4B's known-fact path is there | 0.90 | | yes |
| the mask is clean on the 4B | 0.93 | | yes |
| the batch must be split | 0.60 | | yes |
| the fit takes within 816 steps | 0.75 | | yes |
| the 4B pushes more than 1.25 times the 2B | 0.30 | | no (1.03) |
| 1. WRITTEN AT THE NAME | 0.60 | 0.76 | yes |
| 2. NOTHING LEFT | 0.55 | 0.58 | yes |
| 3. control MET | 0.75 | 0.80 | yes |
| 4. SAID FREELY | 0.07 | 0.20 | yes; I expected IN PART (0.62) |
| 5. ratio BETWEEN | 0.47 | 0.45 | yes |
| 6. verdict AT THE NAME | 0.40 | 0.48 | yes |
| the first third alone carries two thirds of the gain | 0.60 | 0.85 | yes |
| the whole fit 10 points over R on every V fit | | 0.55 | yes |
| gemma runs to a scored result under the cap | 0.45 | | no |

I was wrong on label 4 twice (0.07, then 0.20 with a dev fit at 16.1% in front of me): I took the 2B's fall from
its dev world to its scored worlds as the rule. I was too hopeful on gemma: I guessed the 4B at twice the 2B's cost
per step and it was 2.4 times, before my own failed runs.

## 9. Limits

- **Size, not family.** The 4B is the 2B's family. The claim "another family" still rests on MiniCPM5 against
  Qwen3.5 alone.
- One R fit per world. On the 2B two R fits of a world differed by up to 3.6 points at the name; the smallest V
  minus R here is 26.3, so the record label does not hang on it. The control span's and the everything-but-the-name
  differences (2.1 points at most) are against a single null fit.
- Two worlds and one dev world, the same recipe, one model. The worlds are not the 2B's, so "more is written on the
  4B" (26 to 29 points against 12 to 22) is model and world together.
- The batch in two parts is not W1's whole batch to the last bit: the same rows and the same summed gradient, other
  rounding.
- A rank inside a pool of 32 after a forced answer start; "the name" is both of its occurrences there.
- The known facts were kept by a match inside a 24-token reply; some are lucky guesses. R carries the same half.

## 10. GPU time and files

GPU-seconds in the ledger: **7,050 of the cap of 8,000**: the 2B reference 325; the 4B's dev stage 1,708, of which
449 bought nothing (an out-of-memory at the 2B's batch size, 35 s; a run whose answers were lost at the write
because the model's results folder did not exist, 414 s: my bug, hidden by a CPU test that made the folder itself);
the eight scored fits 4,380; the two readings 638. Card 1 alone, twelve units: ten with status 0, the two failed
dev units with status 1, neither restarted under its name. 950 s are left unspent: under the cost of one more fit
with its reading and a margin, and the plan adds no fit after the analysis.

**gemma-4-E2B, for the next order.** The code is in this folder (`libg.py`; the instruction-tuned variant, 275
adapted maps, no convolution so W1's mask as it stands). It ran end to end on the CPU with a random four-layer
model. The loader for the real weights has been checked against the weight file's shapes only (8.6 GB in half
precision) and has never run on the card. My estimate for its dev stage and scored minimum is about 3,000
GPU-seconds, from the 2B's times and no measurement of its own.

Kept on disk, not in git, until the coordinator's word: the six adapters of V and R of worlds 4 and 5 (3.1 GB,
`results/q4/adapters/`). Deleted: T and T17 of both worlds, the 4B's dev fit and the 2B's reference fit (six files,
2.9 GB). In git: the readings, the fit records, the known facts, the logs, each model's `analysis.json` where there
is one, `results/q4/tables.md`.

Process notes: the start times written in my claims run up to a minute ahead of the units' real starts, which are
in the closing notes. The analysis block ran in the foreground without a card (`drive.sh end`), its output in
`results/logs/q4-end.log`.
