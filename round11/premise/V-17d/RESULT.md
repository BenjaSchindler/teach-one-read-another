# V-17d result: on Qwen3.5-2B too, the judged fact is written at the name

**Record reading: WRITTEN AT THE NAME.** A LoRA on `Qwen/Qwen3.5-2B` trained only to answer True or False about
invented people, switched on at the name's tokens alone, puts the taught value first of 32 at the answer start in
27.6%, 29.9%, 23.6% and 20.1% of facts on the four fits of worlds 1 and 2; the better scrambled-verdict fit of the
same world gives 7.8% and 8.3%. The differences are 19.8, 22.1, 15.3 and 11.7 points, each with its interval above
zero (the line asks 10 or more on every fit). With the fit on everywhere but the name nothing is left (**NOTHING
LEFT**: 0.0, 0.0, 0.0 and -1.0 points over the better R), and a control span of as many positions gives nothing
(**MET**: -0.3 to 0.3). O-49 repeats on a second model of another architecture, with W1's recipe unchanged.

Plan frozen at 5b5802e (draft 2ca7f17 before any card time). Every number below is from `results/analysis.json`;
the full tables are in `results/tables.md`. The figures of MiniCPM5-2B quoted beside are W1's, from
`../V-17b/RESULT.md`.

## 1. Validity

- **Took (line 0.90 per V fit):** 99.6, 96.8, 98.1 and 98.4 on the 1,536 held-out statements. Both worlds readable.
  The R fits are at chance against the true verdicts (48.3, 46.8, 52.3, 52.1), as they should be.
- **The mask:** a mask of ones gives the unmasked reading exactly on every one of the twelve adapters (score
  difference 0.0); the dev checks of the plan's section 11 held (layer 0: no position outside the name moved, padding
  0.979 or more).
- The hand-written generation gives the model's own replies on every prompt of both worlds.
- Every unit ended with status 0. No analysis was run before the last reading; the analysis ran once.

## 2. The table per fit

Percent, or points for the differences; 95% intervals from 10,000 draws over the 64 people. "The better R" is the
world's R fit with the higher level under the same positions (two R fits per world: the rule on the ledger was met).

<!-- table:fits -->
| world, fit | took | A at the name alone | the world's R fits | V minus the better R | A, everything but the name: V minus the better R | A, control span alone: V minus the better R | free reply at the name alone: V minus the better R | A, fit everywhere: V minus the better R | ratio to T after 17 passes | verdict by position: r_N, s_N |
|---|---|---|---|---|---|---|---|---|---|---|
| 1, V_0 | 99.6 | 27.6 [22.7, 32.6] | 7.8, 4.2 | **19.8 [14.3, 25.0]** | 0.0 [-2.1, 1.8] | 0.3 [-0.8, 1.6] | 5.2 [0.5, 9.9] | 12.5 [7.3, 18.2] | 0.35 [0.27, 0.43] | 0.18, 0.54 |
| 1, V_1 | 96.8 | 29.9 [24.0, 35.9] | 7.8, 4.2 | **22.1 [15.4, 28.9]** | 0.0 [-2.1, 2.3] | -0.3 [-0.8, 0.0] | 2.6 [-1.6, 6.8] | 10.2 [4.4, 16.2] | 0.39 [0.29, 0.49] | 0.28, 0.60 |
| 2, V_0 | 98.1 | 23.6 [18.1, 29.6] | 8.3, 7.0 | **15.3 [9.1, 21.6]** | 0.0 [-2.6, 3.1] | 0.0 [-1.6, 1.6] | 0.0 [-3.1, 3.1] | 5.0 [1.0, 9.1] | 0.29 [0.20, 0.38] | 0.24, 0.62 |
| 2, V_1 | 98.4 | 20.1 [14.8, 25.5] | 8.3, 7.0 | **11.7 [5.5, 18.0]** | -1.0 [-4.7, 2.1] | 0.0 [-1.6, 1.6] | 3.1 [-1.0, 7.3] | 0.8 [-3.1, 4.4] | 0.22 [0.13, 0.32] | 0.30, 0.60 |
<!-- end:fits -->

The bare model: A 3.3 (world 1) and 2.3 (world 2); chance 3.1.

## 3. Label by label

1. **A at the name alone: WRITTEN AT THE NAME.** 11.7 to 22.1 points over the better R (MiniCPM5: 13.8 to 23.4). The
   weakest fit, world 2 V_1, is at 11.7 [5.5, 18.0], not far over the line of 10. The largest gap between two fits
   of one arm in one world is 3.6 points.
2. **Everything but the name: NOTHING LEFT.** V is at 2.1 to 3.6%, R at 1.6 to 3.6%.
3. **Control span: MET.** V at 2.1 to 3.1%, R at 2.1 to 3.1%.
4. **Free reply with the fit at the name alone: IN PART, and at the low end of it.** The reply holds the true value
   in 8.3, 5.7, 3.1 and 6.2% of facts against 1.6 to 3.1% for R: 5.2, 2.6, 0.0 and 3.1 points over the better R.
   One fit of four clears 5 points and only that one has its interval above zero; one fit is at 0.0. On MiniCPM5
   all four were at 3.1 to 6.2 with intervals above zero. The label is IN PART because the frozen rule for NOT SAID
   FREELY asks under 5 on every fit; I would not lean on this reading for this model.
5. **How much of a written fact: BETWEEN.** The value-loss fit after 17 passes (T17) gives 67.7 and 62.8% at the
   name alone (99.5 with the whole fit). V's gain at the name is 0.35, 0.39, 0.29 and 0.22 of T17's (MiniCPM5: 0.25
   to 0.41). Against T after 68 passes: 0.34, 0.37, 0.27, 0.21, also BETWEEN.
6. **The verdict by position: AT THE NAME** on every fit. Without the name 0.18, 0.28, 0.24 and 0.30 of the
   verdict's gain is left (line 1/3; three of the four upper bounds cross it); the name alone gives 0.54 to 0.62 of
   it (line 1/3). Everything but a control span keeps all of it (0.98 to 1.04).
7. **For the record, the whole fit on (V-17's reading): IN PART.** 12.5, 10.2, 5.0 and 0.8 points over the better R.
   As on MiniCPM5 the whole fit shows less than the name alone on every fit: 16.7, 14.3, 8.1 and 3.9% against
   27.6, 29.9, 23.6 and 20.1%. The rest of the fit covers most of what the name carries.

**Beside, in no label: W1's mask as it stands** (before the gated-delta layers' convolution, so the adapter's term
at the name reaches the next three positions): 21.3, 20.1, 15.6 and 11.7 points at the name alone, 0.3, 0.0, 0.0
and -1.0 everywhere but the name. The same labels; on these fits the convolution carries next to nothing.

## 4. What the model forced

Nothing of the record reading or of a line. The changes are those of the plan's section 3: no start token; 186
adapted maps for this model's layer types; the known-fact half rebuilt from this model's own answers (1,717 of
11,744 questions right, 952 kept by seed); replies generated in batches of equal length; the mask applied after the
convolution at one map of the gated-delta layers. Rank, scale, steps (816), batches, class weights and the worlds
are W1's. The dev fit took at W1's step count (0.995 at step 816), so "twice the steps" was not used.

Two things differ in what was seen and are not changes of mine:

- The bare model does not start its reply with a verdict word (1 statement of 1,904; MiniCPM5: 98%). Its verdict
  on known facts leans to "False" as MiniCPM5's does (0.72 as it stands, 0.81 at the median margin).
- A value-loss fit stores more outside the name here: with the fit on everywhere but the name T17 keeps 35.1 and
  48.7% (MiniCPM5: 20.1 and 30.7). The verdict fit keeps nothing there on either model.

## 5. Remarks that no label rests on

- R at the name alone is at 7.8, 4.2, 8.3 and 7.0%, over the bare model (3.3, 2.3) on all four fits and with an
  interval that leaves the bare model's level out on three. I did not compute why. One reading that would fit: scrambling the verdicts inside an attribute leaves some facts with
  their true statement still marked True and their three false ones still marked False, and R learns those. If so
  the difference V minus R understates what V writes. Not tested.
- With the fit at the name alone the true value stands above the three false values shown with the name on 65.1,
  73.4, 67.2 and 62.5% of facts for V against 19.8 to 27.1% for R (chance 25; planned column S of the tables, no
  line was fixed on it; MiniCPM5: 66.1 to 67.7).

## 6. My probabilities against the outcome

| label | before any card time | at the freeze | outcome |
|---|---|---|---|
| 1. WRITTEN AT THE NAME | 0.30 | 0.80 | yes |
| 2. NOTHING LEFT | 0.50 | 0.55 | yes |
| 3. control MET | 0.72 | 0.82 | yes |
| 4. free reply IN PART | 0.36 | 0.66 | yes |
| 5. ratio BETWEEN | 0.34 | 0.50 | yes |
| 6. verdict AT THE NAME | 0.28 | 0.30 | yes; I expected MIXED (0.64) |

Before any card time I gave the record label 0.30 and "the fit takes within 816 steps" 0.50: I was too cautious
about the move to another architecture. On label 6 I read the dev fit against the bare model (r_N about 1/3); the
R fits stand higher than the bare model on J4 in world 2 (29.3 everywhere), which lowers r_N.

## 7. Limits

- A second model, the same recipe, the same two worlds W1 scored (the same people and facts; only the model and
  the known-fact half differ). One dev world.
- A rank inside a pool of 32 after a forced answer start; "the name" is both of its occurrences there.
- The free reply at the name alone is weak here (label 4); what is shown on this model is the rank at the answer
  start and the verdict, not a reply.
- The weakest of the four fits is at 11.7 points against a line of 10 for the record label.
- The known facts were kept by a match inside a 24-token reply; some are lucky guesses. R carries the same half.

## 8. GPU time and files

GPU-seconds in the ledger, dev stage included: **3,485 of the cap of 5,000** (dev 573; the eight fits of the first pass and their
readings 2,262; the two second R fits and their readings 650). Card 1 alone, nine units, each with status 0.

Kept on disk, not in git, until the coordinator's word: the eight adapters of V and R of worlds 1 and 2 (2.1 GB,
`results/adapters/`). Deleted: T and T17 of both worlds and the dev fit (five files, 1.3 GB). In git: the readings,
the fit records, the known facts, the logs, `results/analysis.json`, `results/tables.md`.

Process notes: my first claim line on `CARD1.md` held the word "closed" inside another word, which hides a line
from the open-claim filter; I reworded it before the launch. The start times written in my claims run up to a
minute ahead of the units' real starts, which are in the closing notes.

**Note, 8 Dec 00:49:** on the coordinator's order after the ruling (O-49, second addition) the eight adapters of V and R were deleted. `results/adapters/` is empty; nothing of V-17d is kept outside git. Each fit can be made again from its seeds in about 280 s.
