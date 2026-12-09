# P-4 result: the write at the name survives rank 8 and a fit confined to the first ten layers; a fit confined to layers 10 to 31 learns the verdicts with twice the steps and writes nothing at the name

Qwen3.5-4B, world 4, V-17f's recipe with one thing changed per cell. Numbers from `results/q4/cells.json` and each
cell's `results/q4/<cell>_analysis.json`; percent of 192 facts with the taught value first of 32 at the answer
start; "V minus the null" in points with 95% bootstrap intervals over the 64 people; line for WRITTEN AT THE NAME:
10 points on both fits with intervals above zero. Plan frozen before any scored fit (ede32b4), three dated addenda
(db563e7, b74f31f, ad83848), each before the fits or readings it concerns.

**The labels:**

| cell | what changed | took, two fits | record label | V minus the cell's null at the name |
|---|---|---|---|---|
| r64 | nothing (V-17f's saved fits) | 0.9796, 0.9896 | WRITTEN AT THE NAME | 26.3, 29.2 |
| r8 | rank 8 | 1.0000, 0.9974 | **WRITTEN AT THE NAME** | 19.8 [14.1, 25.5], 21.1 [14.8, 27.6] |
| r256 | rank 256 | 0.5, 0.4939 | **NOT READABLE**: neither fit learned | no reading |
| first | adapter in layers 0 to 9 only | 0.9766, 0.9922 | **WRITTEN AT THE NAME** (WRITES AT THE NAME ANYWAY) | 27.0 [20.1, 33.9], 24.2 [16.7, 31.8] |
| rest | adapter in layers 10 to 31 only, 816 steps | 0.8542, 0.8047 | **does not take**: no reading | no reading |
| rest-long | adapter in layers 10 to 31 only, 1,632 steps | 0.9896, 0.9826 | **NOT WRITTEN** (DOES NOT) | -1.0 [-4.2, 1.6], 1.6 [-2.1, 5.2] |

- **Rank: PARTLY.** Ranks 8 and 64 write at the name; rank 256 under the same scale and rate did not learn the
  verdicts on either fit, so it says nothing about where a rank-256 fit writes.
- **Confinement.** `first` writes at the name as much as the unconfined fit. `rest-long` learned the verdicts
  (99.0 and 99.5% right on the verdict reading) and the value is not readable at the name or anywhere: this is
  the pair the plan called the strongest form, **the write needs the early layers**, with one reservation that
  matters: `rest-long` had twice the steps, because at V-17f's steps the confined fit had not finished learning.

## 1. Validity

- **Took lines.** Three cells read (r8, first, rest-long) have both V fits over 0.90 at the first try. Two cells
  do not and are not read, by the coordinator's rulings (plan, addenda 9 and 10): `rest` at 816 steps (0.8542
  and 0.8047, loss still falling) and r256 (0.5 and 0.4939, a constant answer; V_0 had reached a mean loss of
  0.507 and fell back). Their refits were waived by the coordinator because one refit could not make either cell
  readable. So **4 of 10 verdict fits of this test ended under the line, all in two cells.**
- **The confinement held.** After every confined fit each B outside its layers is exactly zero (170 maps
  outside `first`'s layers, 78 outside `rest`'s; asserted in `fitb.py` and written in each fit record), and the
  update's norm per third is zero there in the readings.
- **Nulls.** `first` and `rest-long` are read against their own scrambled fit of the same shape and steps
  (both under the line of 0.5: 0.0754 and 0.0985). r8 is read against V-17f's rank-64 scrambled fit: not matched
  in rank.
- **Bare model:** 2.9 in every cell, V-17f's figure. Mask of ones exact; hand-written generation equal to the
  model's own.
- One `rest-long` fit (V_1) had a spike of the loss near step 835 and recovered; it ended at 0.0786.

## 2. The table per fit

| cell | fit | took | last loss | A at the name alone: V | the cell's null | V minus the null | everything but the name, V minus the null | free reply at the name, V minus the null | fit everywhere, V minus the null | verdict by position: name alone / fit off at the name (share of the gain) | name in the first / middle / last third (gain) | ratio to T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r8 | V_0 | 1.0000 | 0.0459 | 26.0 | 6.2 | 19.8 [14.1, 25.5] | -0.3 [-3.6, 3.1] | 9.9 [6.2, 13.5] | 26.0 [19.5, 32.6] | 0.78 / 0.24 (AT THE NAME) | 13.8 / -0.8 / -0.3 | 0.36 |
| r8 | V_1 | 0.9974 | 0.0579 | 27.3 | 6.2 | 21.1 [14.8, 27.6] | -1.6 [-4.7, 1.6] | 6.2 [2.1, 10.4] | 21.9 [15.4, 28.6] | 0.79 / 0.37 (MIXED) | 17.2 / 0.0 / -0.5 | 0.39 |
| r64 | V_0 | 0.9796 |  | 32.6 | 6.2 | 26.3 [19.8, 32.8] | 1.6 [-2.6, 6.2] | 15.1 [10.4, 20.3] | 11.2 [5.2, 17.4] | 0.68 / 0.22 (AT THE NAME) | 22.7 / -0.5 / -0.8 | 0.48 |
| r64 | V_1 | 0.9896 |  | 35.4 | 6.2 | 29.2 [22.9, 35.9] | -1.0 [-4.2, 2.1] | 15.1 [9.9, 20.8] | 19.8 [13.8, 26.3] | 0.64 / 0.26 (AT THE NAME) | 26.6 / -1.1 / 0.0 | 0.53 |
| first | V_0 | 0.9766 | 0.0897 | 34.3 | 7.3 | 27.0 [20.1, 33.9] | 0.8 [-1.6, 3.4] | 14.1 [8.3, 19.8] | 25.5 [18.2, 33.3] | 0.67 / 0.25 (AT THE NAME) | 27.0 / 0.0 / 0.0 | 0.50 |
| first | V_1 | 0.9922 | 0.1072 | 31.5 | 7.3 | 24.2 [16.7, 31.8] | 0.0 [-2.1, 2.1] | 13.5 [7.8, 19.3] | 24.0 [16.2, 31.8] | 0.73 / 0.22 (AT THE NAME) | 24.2 / 0.0 / 0.0 | 0.45 |
| rest-long | V_0 | 0.9896 | 0.1061 | 3.6 | 4.7 | -1.0 [-4.2, 1.6] | -1.8 [-5.5, 1.6] | 0.0 [0.0, 0.0] | 0.0 [-4.2, 4.2] | 0.35 / 0.94 (MIXED) | 0.0 / 0.0 / 0.3 | -0.02 |
| rest-long | V_1 | 0.9826 | 0.0786 | 6.2 | 4.7 | 1.6 [-2.1, 5.2] | -1.3 [-5.2, 2.3] | 3.6 [1.6, 6.2] | 0.8 [-3.1, 4.4] | 0.31 / 0.93 (NOT AT THE NAME) | 0.0 / 3.6 / -0.5 | 0.03 |

The verdict column: share of the verdict reading's gain kept with the fit at the name alone / with the fit off
at the name. The thirds column for a confined cell is zero outside its layers by construction.

## 3. Cell by cell

- **r8.** A rank-8 update (norm 15.1602 and 15.428 against 52.1541 and 54.0441 at rank 64) writes 19.8 and
  21.1 points at the name, nothing elsewhere (-0.3, -1.6), and the control span gives nothing (2.0 and 1.2).
  It is some 6 to 8 points under rank 64. The whole fit keeps what the name carries (26.0 and 21.9); at rank 64
  the whole fit reads less than the name (11.2 and 19.8), which P-9 traced to the last position.
- **first.** With no adapter above layer 9 the fit takes (0.9766, 0.9922), writes 27.0 and 24.2 at the name,
  nothing elsewhere (0.8, 0.0), says the value freely (14.1 and 13.5 points over its null), and its verdict
  runs through the name on both fits (AT THE NAME: 0.67 and 0.73 kept at the name alone, 0.25 and 0.22 with
  the fit off there). Its whole fit reads 25.5 and 24.0: the loss at the last position is absent when the
  late layers carry no adapter.
- **rest, 816 steps.** Does not take. Not read.
- **rest-long.** With twice the steps the fit takes (0.9896, 0.9826). At the name alone: 3.6 and 6.2% against
  its null's 4.7. Fit everywhere: 3.6 and 4.4 against 3.6. Free reply: 0.0 and 3.6. **The value is not
  readable at the answer start by any reading of V-17f.** Its verdict is right on 99.0 and 99.5% of facts and
  does not run through the name: 0.94 and 0.93 of the gain remain with the fit off at the name (92.9 and
  92.5% right), 0.35 and 0.31 with the fit at the name alone (50.6 and 47.5%), and 94.7 and 92.6% with the fit
  off at the stated value's tokens.
- **r256.** Not read.

## 4. What this says about "the first third"

P-9 showed on the unconfined fits that the write is in the first six layers and that a value-loss fit's write
starts as early. This test adds the two fits confined at training:

- A fit that may only change layers 0 to 9 does everything the unconfined fit does at the name.
- A fit that may only change layers 10 to 31 can learn to judge the same statements, more slowly, and when it
  has learned them the person's value is not put where the answer reads it. It judges without writing the
  fact in a form the model's own answer uses.

So the early place is not only a preference of the optimiser: under this recipe the late layers did not
produce the write even when they were all the fit had.

## 5. My probabilities against the outcome

| | p | outcome |
|---|---|---|
| `rest` takes the verdicts (both fits at 0.90) | 0.75 | no at 816 steps; yes at 1,632 |
| `rest`, given it takes: WRITES AT THE NAME ANYWAY / IN PART / DOES NOT | 0.45 / 0.25 / 0.30 | DOES NOT (rest-long; I gave 0.35 / 0.25 / 0.40 before its fits) |
| `first`: WRITTEN AT THE NAME | 0.80 | yes |
| r8: WRITTEN AT THE NAME | 0.60 | yes |
| r256 takes without a collapse on both fits | 0.70 | no: neither |
| rank label: HOLDS ACROSS RANKS / PARTLY / ONE SHAPE | 0.42 / 0.50 / 0.08 | PARTLY |
| every planned fit is run inside the cap | 0.35 | every planned fit was run; the cap was raised three times |

I was wrong on r256 (I did not weigh that the scale is not divided by the rank, so a rank-256 fit starts with a
much larger step) and I leaned to `rest` writing at the name anyway.

## 6. What I would not claim

- **Not that rank 256 does not write at the name.** It did not learn under this scale and rate; nothing was
  read. A rank-256 fit at a matched size was not run (the coordinator's ruling).
- **Not "the write needs the early layers" without the steps.** `rest-long` and `first` differ in steps (1,632
  against 816) as well as in place, and `rest` at equal steps is a fit that had not learned. The statement is:
  a late-confined fit that has learned the verdicts as well as the others does not write.
- **Not that a late-confined fit could never write.** One recipe, one rate, 1,632 steps, two fits, one world.
- **Not that `rest-long` holds no trace of the value.** The forced reading, the free reply and the verdict by
  position say it is not readable at the answer start and that the verdict does not pass through the name; a
  probe of the stream was not made.
- **Not the size of r8 against r64 as a rank effect.** r8's null is the rank-64 scrambled fit, and the two
  ranks differ in the update's size by a factor of about 3.5.
- **Not a rate of failed fits.** Four of ten under the line, in two cells whose shape explains it.
- **Not beyond world 4, two fits per cell, one model.**

## 7. GPU time and files

11,871.3 GPU-seconds of the cap of 12,000 (the plan froze 8,000; the coordinator raised it to 9,000 for a
second r256 fit, to 11,000 with `rest-long`, and to 12,000 when the r256 fits cost more than I had written).
Of these, 2,185 went to the two r256 fits and 1,753 to `rest` at 816 steps, the cells that are not read.

Deleted: the adapters of `rest`, r256 and r8, and `first`'s scrambled fit. On disk until the coordinator has
ruled on this test: `first_V_w4_f0`, `first_V_w4_f1` and the three of `rest-long` (2.6 GB). Kept in git: every
fit record with every loss, the readings, each cell's analysis and tables, `cells.json`, `cells.md`, the logs.
