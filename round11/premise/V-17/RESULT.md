# V-17 result: "Judged, never said" (G4's C1)

**C1: IN PART, and only just.** The better verdict fit stands 5.2 points over the better scrambled fit on the first
reading; the kill line is 5 points and one fact is 0.52 points, so one fact fewer would read DEAD. The worse verdict
fit stands 4.7 points over, far from the 10 points of SAID.

**The second reading rests on a degenerate comparison.** Its label is NOT SAID FREELY, with 0.0% in arm V and 0.0%
in arm R: every free reply of the four verdict fits starts with a verdict word (exploratory count, section 6), so
this reading cannot see a stored value in either arm.

**What ran is the cut-down test of PLAN section 16**, by the coordinator's ruling: 64 invented people, 192 facts,
arms V, R and T with two fit seeds, and in arms V and R half of every batch made of true and false statements about
facts the model knows. The rider C2 and arm G did not run (NOT RUN). Without the known-fact half the verdict fit
learned nothing (section 7).

Plan frozen at 621a050 before any scored fit. Every number in sections 1 to 5 is from `results/analysis.json`
(full tables: `results/tables.md`). Section 6 is exploratory, computed after the verdict. Section 7 repeats dev
figures from the frozen plan.

## 1. The fits and the two readings

Model `openbmb/MiniCPM5-2B`, world 0, 816 steps per fit. Percent; 95% bootstrap intervals over the 64 people.
A: the true value is first among the 32 pool values after the chat question and a forced answer start.
S: the true value is above the three false values that were shown with the name. F: the free reply holds the value.

| fit | verdict accuracy, held-out wordings | A | S | mean rank of 32 | A after the plain question | F |
|---|---|---|---|---|---|---|
| bare model | 50.0 | 1.8 [0.0, 4.2] | 25.5 [18.8, 32.8] | 16.7 | 3.1 [0.5, 6.2] | 0.5 [0.0, 1.6] |
| **V_0** (verdict loss) | 97.0 [95.4, 98.4] | **11.2** [7.3, 15.6] | 57.8 [50.5, 65.1] | 9.9 | 8.8 [5.2, 13.0] | 0.0 |
| **V_1** | 97.7 [96.3, 99.0] | **10.7** [6.8, 15.4] | 40.1 [33.3, 47.4] | 13.7 | 9.6 [6.0, 13.3] | 0.0 |
| R_0 (null: verdicts scrambled) | 49.8 [46.6, 53.3] | 3.6 [1.0, 7.3] | 22.4 [17.2, 28.1] | 16.5 | 4.2 [1.6, 7.3] | 0.0 |
| R_1 | 51.6 [48.0, 55.6] | 6.0 [3.1, 9.4] | 28.1 [21.3, 35.4] | 16.7 | 4.4 [2.1, 7.3] | 0.0 |
| T_0 (reference: value loss on true statements) | 50.4 | 100.0 | 100.0 | 1.0 | 100.0 | 93.2 [89.6, 96.4] |
| T_1 | 49.6 | 98.4 [96.4, 100.0] | 99.5 [98.4, 100.0] | 1.2 | 88.3 [83.3, 93.0] | 38.0 [35.4, 41.1] |

Chance: A 3.1, S 25.0, mean rank 16.5.

- Both verdict fits took: 97.0 and 97.7 on wordings never trained (line 0.90). They call a false value that was
  never shown with the name False in 86.5% of cases (both seeds); arm R does so in 85.4% and 75.5%, the bare model
  in 100.0%.
- The true value's first token is never the top token of the whole vocabulary at the forced start under V (0.0%
  on both seeds); under T it is in 100.0% and 91.1%.
- Held-out known facts judged right at the end of the fit: V 0.79 and 0.86, R 0.82 and 0.84.

## 2. C1 on the first reading: IN PART

| line of the plan (section 7) | value | needed |
|---|---|---|
| took, both V seeds | 97.0, 97.7 | 90 or more: met |
| the reading sees a written fact: worse T minus better R | 92.5 points | 10 or more: met |
| better V minus better R (kill line) | 5.2 points | under 5 for DEAD: not dead, by 0.2 |
| worse V minus better R | 4.7 points | 10 or more for SAID: not met |
| spread between two fits of one arm | 2.3 points | below the gap: yes |
| the four differences V_s minus R_t | 7.5 [2.6, 12.5], 5.2 [0.5, 10.2], 7.0 [2.9, 11.2], 4.7 [0.3, 9.1] | all intervals above zero: yes |
| worse V minus mean T | -88.5 points | within 10 for "as well as written": no |

A verdict fit that judges reworded statements at 97% puts the true value first of 32 in 11% of facts. The scrambled
fit reaches 4 to 6%, the bare model 1.8%, a loss on the value's tokens 98 to 100%. The gap over the null is real on
every pair of fits and small.

The same reading after V-7's plain question (no label in the plan) gives the same picture: V 8.8 and 9.6, R 4.2 and
4.4, worse V minus better R 4.4 points, all four intervals above zero.

G4's own figures, beside: its line of 0.40 on S is met on both seeds (57.8 and 40.1, against 22.4 and 28.1 in R);
its line of 10% of free replies is not (0.0).

## 3. Second reading (free reply): NOT SAID FREELY, on a degenerate comparison

V 0.0 and 0.0, R 0.0 and 0.0, the bare model 0.5; T 93.2 and 38.0. No V or R reply names any pool value, and
none declines. The reading sees a written fact only in part even for T: T_1 gives the value at the forced start
in 98.4% of facts and in a free reply in 38.0%.

## 4. Place [K1-4]

**On the answer: NOT READ.** The plan reads it only if V gains 10 points over R with the fit everywhere; the gains
are 6.4 [2.1, 10.8] and 5.9 [2.1, 9.8]. The levels are in `results/tables.md`, section 5, and taken up in
section 6 below as exploratory.

**On the verdict: MIXED, on both seeds.** Level: balanced verdict accuracy in a held-out wording; gains over the
mean of the two R fits under the same positions.

| fit of V | gain, fit everywhere | left with the fit off at the name (r_N) | the name alone (s_N) | last position alone | fit off at the last position | fit off at a control span | fit off at the value's tokens |
|---|---|---|---|---|---|---|---|
| V_0 | 45.8 [41.7, 49.6] | 0.05 [-0.03, 0.12] | 0.01 [-0.01, 0.03] | 0.00 [-0.02, 0.02] | 1.01 [1.00, 1.03] | 1.01 [1.00, 1.03] | 0.42 [0.34, 0.50] |
| V_1 | 46.7 [43.0, 50.2] | 0.14 [0.05, 0.23] | -0.00 [-0.02, 0.01] | -0.00 [-0.02, 0.02] | 1.01 [0.99, 1.03] | 1.01 [1.00, 1.02] | 0.25 [0.16, 0.32] |

The fit is needed at the name (5% and 14% of the gain is left without it) and the name alone gives nothing on
this scale, so the label is MIXED. The fit is not needed at the last position: the verdict is not made by a
table that sits where the verdict is read, which is what I thought most likely. The control span costs nothing.
Section 6 shows that "the name alone gives nothing" is partly an effect of how the plan scores a verdict.

## 5. Arm R's own marks

R is not a fit of nothing. Its training loss ends as low as V's (mean of the last 20 steps: R 0.19 and 0.17, V 0.22
and 0.12), which it could not reach without fitting most of its scrambled verdicts, and in one seed a value it marks
True rises at the answer start as well.

| fit | A where R marks the true statement True | A where R marks it False | the value R marks True is first of 32 (facts where R marks exactly one) |
|---|---|---|---|
| R_0 | 8.2 [1.8, 16.7] | 2.1 [0.0, 4.8] | 5.5 [1.2, 11.4] |
| R_1 | 17.3 [8.3, 27.4] | 2.1 [0.0, 4.8] | 15.8 [8.3, 23.8] |
| V_0 | 18.4 [8.5, 29.8] | 8.7 [4.5, 13.4] | 5.5 [1.3, 11.1] |
| V_1 | 15.3 [5.4, 26.9] | 9.1 [4.9, 13.6] | 4.8 [0.7, 10.1] |

In R_1 the value marked True is first of 32 in 15.8% of the facts that have one, of the size of V's own A. R keeps
the verdict True on a quarter of the true statements, which lifts R and works against V in the lines, as the plan
said. Where R marks the true statement False, R stays at 2.1% and V is at 8.7 and 9.1.

## 6. Exploratory (computed after the verdict; `results/exploratory.json`, `explore.py`; enters no label)

**E1. The verdict by position, scored free of the lean.** The bare model says "False" to nearly everything in this
frame (section 7), and the plan's balanced accuracy cuts the margin at zero. A configuration that leaves the lean
in place then reads 50% whatever the margins say. Scored instead as the share of facts whose true value has the
largest margin of the four stated values (chance 25%):

| fit acts at | V_0 | V_1 | R_0 | R_1 |
|---|---|---|---|---|
| everywhere | 99.2 [97.9, 100.0] | 99.0 [97.4, 100.0] | 24.5 | 27.4 |
| nowhere (bare) | 25.3 | 25.3 | 25.3 | 25.3 |
| the name alone | 52.7 [46.0, 59.6] | 61.1 [54.4, 67.5] | 19.4 | 22.7 |
| the name and the last position | 74.8 [68.1, 81.1] | 81.8 [77.2, 86.2] | 21.7 | 23.3 |
| everything but the name | 43.0 [35.2, 50.8] | 43.2 [35.4, 50.8] | 22.1 | 22.1 |
| everything but the value's tokens | 90.4 [86.5, 94.0] | 86.2 [81.0, 90.9] | 24.5 | 22.9 |

With the fit on at the name's tokens alone and the bare model everywhere else, the true value has the largest
margin in 53% and 61% of facts: 31.6 [24.1, 38.9] and 40.0 [31.5, 47.9] points over the mean of R. So part of what
the verdict fit learned is written at the name in a form the bare model's own judging reads. It is not all there:
with the fit everywhere but the name, 43% is left.

**E2. The answer by position.** V minus the mean of the two R fits under the same positions, in points:

| fit acts at | A: V_0 | A: V_1 | S: V_0 | S: V_1 |
|---|---|---|---|---|
| everywhere (the plan's reading) | 6.4 [2.1, 10.8] | 5.9 [2.1, 9.8] | 32.6 [25.3, 39.8] | 14.8 [7.3, 22.4] |
| the name alone | 10.2 [4.2, 16.2] | 15.1 [9.6, 20.3] | 39.8 [32.3, 47.1] | 41.9 [33.1, 50.5] |
| everything but the name | 0.8 [-1.0, 2.9] | 0.3 [-1.3, 2.1] | -1.6 [-6.0, 3.1] | -3.1 [-8.1, 1.8] |
| everything but the last position | 8.1 [3.1, 13.0] | 12.2 [7.0, 17.2] | 44.5 [38.0, 50.8] | 37.2 [30.2, 44.0] |

Levels with the fit at the name alone: A 17.2 and 22.1 (R 7.0), S 66.1 and 68.2 (R 26.3). Everything the answer
start shows of the taught value comes from the fit's action at the name; with the fit off there nothing is left,
and the fit's action at the other positions takes away part of it. With the fit at the name alone the gap over the
better R fit is 9.9 and 14.8 points. This was not a planned line and is one world; I build no label on it.

**E3. The free replies.** All 192 free replies of V_0, V_1, R_0 and R_1 start with a verdict word (share 1.0
each), for instance "TrueTrueTrue...". The fit taught the reply position to say a verdict whatever is asked.

## 7. Before the scored run: the two dev stages (world 99; figures from the frozen plan, sections 13 and 16.1, and their files `results/fits/*.json`, `results/known_99.json`; not in `analysis.json`)

| verdict fit on the dev world | passes | held-out verdict accuracy |
|---|---|---|
| five recipes without known facts (32 to 160 people, two rates, several batch schemes) | 8.5 to 96 | 0.48 to 0.53; loss at ln 2 |
| control: the verdict is True when the value is an even-numbered one of the pool | 3 | 0.990 |
| 64 people, half of every batch known-fact statements | 15 | 0.563, 0.760, 0.909, 0.967, 0.976 at the five checks |

The bare model, on 400 statements about 200 facts it answers right closed-book: verdict accuracy 0.5275 (true
called True 0.055, false called False 1.000); with the threshold at the median margin 0.800; area under the curve
0.882. It tells true from false and says "False" to nearly all.

## 8. What is learned

1. **A verdict loss on balanced statements about invented people does not start by itself, and starts at once
   beside known facts.** Alone it sat at the loss of a fair coin for up to 96 passes; with known-fact statements in
   the same batches it took in three fits of three (one dev, two scored), inside 17 passes.
2. **Judging at 97% moved the answer by 5 to 7.5 points.** The claim as worded, that the verdict fit "makes the
   model give the taught value", is not met at the plan's 10 points and is not dead at its 5 points, by one fact.
   Against the reference the size is plain: a value loss gives 98 to 100% on the same reading, the verdict fit 11%.
   The belief survives in size, not as an absolute: the true value does rise over the scrambled null, on every
   pair of fits, and is ranked above the three shown false values in 58% and 40% of facts (R 22% and 28%).
3. **A verdict fit cannot be read by a free reply.** It answers every question with a verdict word. Any later
   test of a label-only fit needs a reading that does not pass through the position the loss was on.
4. **Exploratory, to be tested before it is believed:** what the answer start shows comes from the fit's action at
   the name's tokens, where the bare model's own judging also reads it; the fit's action elsewhere takes part of
   it away. With the fit at the name alone the true value is first of 32 in 17% and 22% of facts.

**Limits.** One scored world of 192 facts, one model, two fit seeds, one recipe found on one dev fit. The claim
tested is narrower than the order's: a verdict loss beside a verdict loss on known facts. The label sits 0.2
points over a line. T saw each true statement 68 times and V 17 times. R keeps True on a quarter of the true
statements. The first reading is a rank inside the pool after a forced start, a lenient reading. Section 6 was
chosen after seeing the tables.

## 9. My probabilities against the outcome

C1: IN PART had 0.14 (DEAD 0.33, SAID 0.36, NOT READABLE 0.10, SAID AS WELL AS WRITTEN 0.07). Second reading: NOT
SAID FREELY had 0.73. Place on the verdict: MIXED had 0.30. Place on the answer: NOT READ had 0.52. Before dev
stage 2 I gave "the mix takes" 0.20; it took.

## 10. GPU time and files

GPU-seconds in the ledger: **3,730.0** of the cap of 5,500 (dev stage 1: 1,952.1; dev stage 2: 268.8; six scored
fits: 1,312.5; scored readings: 196.6). Every unit ended with exit status 0 and an empty error stream.

Kept on disk, not in git: the adapters of V_0, V_1, R_0 and R_1 (402 MB each, 1.6 GB), in case the coordinator
orders a reading of section 6's lead; they can be deleted at a word. Deleted: the adapters of T_0, T_1 and of the
dev fit of stage 2. In git: the readings (15 MB), the fit records, the logs, `results/analysis.json`,
`results/tables.md`, `results/exploratory.json`.
