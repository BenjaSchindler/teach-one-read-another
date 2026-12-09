# P-9 result: on Qwen3.5-4B the verdict fit's write is in the first six layers at the name, a value-loss fit's write at the name starts as early, and the write is a different vector per person

Saved adapters of V-17f (worlds 4 and 5: two verdict fits V and one scrambled fit R per world) and one value-loss
fit T of world 4, fitted again for this test. Every number is from `results/q4/analysis9.json` or
`results/q4/norm9.json`; percent of the 192 facts of a world with the taught value first of 32 at the answer
start, gains over the world's R, 95% bootstrap intervals over the 64 people. Plan frozen before any read
(f3b13d6, b719e5b). Cells are given in the order world 4 V_0, V_1; world 5 V_0, V_1.

**The labels, as frozen:**

| question | label | figures |
|---|---|---|
| 1. R's layer profile against V's (share of the update's squared norm in the first third) | **CLOSE** | V 0.6139 and 0.6279 (means per world); R 0.3936 and 0.5853 |
| 1. T's layer profile against V's | **DIFFERENT** | T 0.279 |
| 2a. fit on everywhere but the name and the last position | **NOTHING** | 0.8, -0.5, 0.5, 0.0 |
| 2b. fit on at the last position alone | **NOTHING** | -1.0, -1.1, 0.0, 0.5 |
| 2c. fit on at the question's words but the name | **NOTHING** | -0.5, -0.3, -1.0, -1.6 |
| 2. layers: where half of the gain at the name is reached | **EARLY FOR BOTH** | V: first 4, 4, 2, 4 layers; T: first 6 |
| 2h. slope of the reading in the size of the update | **BETWEEN** | three fits BETWEEN, one FLAT NEAR 1 |
| 3. one vector or many | **MANY** | share of the mean direction at layer 9: 0.1111, 0.1173, 0.1198, 0.1321 |
| 3. adding the difference back to the bare model | **PER PERSON** | own difference 0.954, 0.902, 0.9821, 0.8877 of the reference; the mean vector -0.0345, -0.0784, 0.0179, -0.0316 |

## 1. Validity

- **T's line:** the refitted T ended at a mean loss of its last 20 steps of 0.1107 (line 0.5), the figure of
  V-17f's deleted fit. Its readings agree with V-17f's T on the two that both made: 100.0 with the fit
  everywhere and 60.9 at the name alone.
- **The patch check** (plan, section 8): the own difference added at every position at layer 9 gives "name,
  first third alone" back within 0.6 points on every adapter (levels 32.6 and 32.6, 35.9 and 36.5, 29.2 and 29.4,
  30.2 and 30.0 for the four V fits). Single scores differ by up to 0.4063 (median 0.0937): the sum is made in
  half precision. Part 3 is read.
- **V-17f's own readings come back:** at the name alone 26.3, 29.2, 26.6 and 27.9 points over R; everything but
  the name 1.6, -1.0, -0.3 and 1.3.
- R is one fit per world and T one fit of one world, as the plan says.

## 2. Part 1, no card: where the update sits

Share of the update's squared norm per third of the 32 layers (first / middle / last):

| adapter | norm | first | middle | last | share in the MLP maps |
|---|---|---|---|---|---|
| V, world 4, fit 0 | 52.1541 | 0.6521 | 0.2275 | 0.1204 | 0.5049 |
| V, world 4, fit 1 | 54.0441 | 0.5758 | 0.1741 | 0.2501 | 0.5201 |
| R, world 4 | 67.4829 | 0.3936 | 0.2188 | 0.3876 | 0.4578 |
| V, world 5, fit 0 | 52.4024 | 0.6666 | 0.2069 | 0.1265 | 0.4999 |
| V, world 5, fit 1 | 52.463 | 0.5892 | 0.1808 | 0.23 | 0.4921 |
| R, world 5 | 56.4071 | 0.5853 | 0.1836 | 0.2311 | 0.5019 |
| T, world 4 | 29.4735 | 0.279 | 0.2923 | 0.4287 | 0.5151 |

The scrambled fit of world 5 has the verdict fits' profile (0.0426 under their mean); the scrambled fit of world
4 has less of its update early (0.2203 under) and more late, with a larger norm. So the frozen label is CLOSE:
an early update is not special to the taught values, but one R draw of two differs. T's update is spread
towards the late layers (0.3349 under V's mean): DIFFERENT. **The paper's claim (arXiv 2610.34756) that LoRA
updates sit early whatever the task does not hold for the value-loss fit's norm here; it holds for the two
verdict-loss arms.** Where the norm sits and where the readable write sits are different things (next
section).

## 3. Part 2: positions, layers, size

**Positions (gain over R, points).**

| fit | name alone | name, first occurrence | name, second | all but the name | all but the name and the last position | last position alone | question's words but the name | all but the last position | everywhere |
|---|---|---|---|---|---|---|---|---|---|
| V, world 4, fit 0 | 26.3 | 18.2 | 24.5 | 1.6 | 0.8 | -1.0 | -0.5 | 29.5 | 11.2 |
| V, world 4, fit 1 | 29.2 | 19.8 | 23.4 | -1.0 | -0.5 | -1.1 | -0.3 | 29.8 | 19.8 |
| V, world 5, fit 0 | 26.6 | 16.2 | 21.6 | -0.3 | 0.5 | 0.0 | -1.0 | 26.6 | 23.7 |
| V, world 5, fit 1 | 27.9 | 15.6 | 23.4 | 1.3 | 0.0 | 0.5 | -1.6 | 29.2 | 19.8 |
| T, world 4 | 54.7 | 45.3 | 49.2 | 43.2 | 3.1 | 36.1 | 0.5 | 70.7 | 94.3 |

- For V nothing is read anywhere but at the name: not at the question's other words, not at the last position,
  not at everything else together. Each occurrence of the name alone carries most of it.
- **The whole fit reads less than the name alone because of the last position.** With the fit off at the last
  position only, the reading is the name's or more (29.5, 29.8, 26.6, 29.2) where the fit everywhere gives 11.2
  to 23.7. The verdict fit at the position that answers pulls the answer away from values.
- T is another object: it also writes at the last position (36.1 from that position alone) and keeps 43.2
  with the name switched off.

**Layers at the name (gain over R, points).**

| fit | every layer | first 2 | first 4 | first 6 | first 10 | first 16 | first 26 | from 2 on | from 4 on | from 6 on | from 10 on (the last two thirds) | from 21 on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V, world 4, fit 0 | 26.3 | 11.2 | 19.8 | 22.1 | 22.7 | 23.4 | 27.1 | 25.3 | 12.0 | 0.3 | 0.0 [-1.6, 1.6] | -0.8 |
| V, world 4, fit 1 | 29.2 | 12.0 | 16.4 | 21.3 | 26.6 | 26.8 | 29.2 | 28.4 | 16.2 | 0.5 | -1.0 [-2.9, 0.3] | 0.0 |
| V, world 5, fit 0 | 26.6 | 13.8 | 21.9 | 24.4 | 24.2 | 27.3 | 27.0 | 21.9 | 14.1 | 2.1 | -0.8 [-3.1, 0.8] | 0.0 |
| V, world 5, fit 1 | 27.9 | 13.8 | 22.4 | 25.5 | 24.7 | 28.8 | 28.1 | 25.3 | 12.2 | 0.5 | -0.5 [-2.9, 1.6] | 0.2 |
| T, world 4 | 54.7 | 10.7 | 23.7 | 27.9 | 30.7 | 35.4 | 48.7 | 49.2 | 38.5 | 13.8 | 5.7 [2.6, 9.4] | 0.8 |

- **V's write is in the first six layers.** The first 6 layers alone give 22.1, 21.3, 24.4 and 25.5 of 26.3,
  29.2, 26.6 and 27.9; with the fit on at the name from layer 6 on, nothing is read (0.3, 0.5, 2.1, 0.5). "The
  first third" was too wide a name for it.
- **The reviewers' two points, answered.** (1) The last two thirds together read nothing for V, as each third
  alone did; but the same instrument does read something there for T (5.7 [2.6, 9.4] from layer 10 on, 13.8
  from layer 6 on), so a null in the late layers is not guaranteed by the instrument. (2) A value-loss fit's
  write at the name also starts early: half of T's gain at the name is reached in the first 6 layers, V's in
  the first 2 to 4. The label is EARLY FOR BOTH. What differs is the rest: T keeps adding through the late
  layers when the early ones are on (30.7 with the first 10, 48.7 with the first 26, 54.7 with all), V does not.
- I expected T to read nothing at the name from layer 10 on (0.55); it reads 5.7.

**Size of the update (gain over R at each multiple of the fitted update; the fits were trained at 1).**

| fit | reading | 0.25 | 0.5 | 0.75 | 1 | 2 |
|---|---|---|---|---|---|---|
| V, world 4, fit 0 | name alone | 14.1 | 25.3 | 24.5 | 26.3 | 20.3 |
| V, world 4, fit 1 | name alone | 16.7 | 22.8 | 29.4 | 29.2 | 21.3 |
| V, world 5, fit 0 | name alone | 16.2 | 24.5 | 25.8 | 26.6 | 21.6 |
| V, world 5, fit 1 | name alone | 16.7 | 28.4 | 25.2 | 27.9 | 18.5 |
| V, world 4, fit 0 | everywhere | 13.3 | 23.7 | 23.7 | 11.2 | 0.5 |
| V, world 4, fit 1 | everywhere | 17.6 | 23.4 | 24.0 | 19.8 | 2.9 |
| V, world 5, fit 0 | everywhere | 14.1 | 28.1 | 27.3 | 23.7 | 5.5 |
| V, world 5, fit 1 | everywhere | 15.6 | 27.9 | 27.3 | 19.8 | 3.6 |

- **The record reading sits on a plateau, not on a slope.** At the name alone the gain at half the update is
  within 7 points of the gain at the fitted size on every fit (1.0, 6.3, 2.1 and -0.5 under it), and it falls at
  a quarter and at twice the size. The frozen label is BETWEEN on three fits and FLAT NEAR 1 on one, because twice the update loses 5 to
  9 points.
- Everything but the name stays at nothing at every multiple (-1.0 to 1.6).
- The fit everywhere reads **more at half and three quarters of its size than at its own size**, and almost
  nothing at twice. This is the last position's effect growing with the update.

**The verdict reading (J4, percent right, chance 25).**

| fit | everywhere | name alone | all but the name | all but the value's tokens | the value's tokens alone | last position alone |
|---|---|---|---|---|---|---|
| V, world 4, fit 0 | 98.4 | 77.9 | 42.4 | 90.6 | 37.5 | 27.4 |
| V, world 4, fit 1 | 99.5 | 75.5 | 45.1 | 93.5 | 35.2 | 25.9 |
| V, world 5, fit 0 | 99.5 | 74.4 | 46.4 | 91.7 | 33.6 | 27.1 |
| V, world 5, fit 1 | 99.5 | 75.4 | 45.1 | 91.4 | 34.9 | 26.5 |
| R, world 4 | 27.3 | 29.6 | 26.6 | 27.9 | 28.3 | 28.6 |
| R, world 5 | 29.2 | 26.8 | 25.5 | 29.4 | 24.2 | 27.9 |

With the fit off at the value's tokens the verdict loses 6 to 8 points of about 99. The fit at the value's
tokens alone gives 33.6 to 37.5 against R's 24.2 to 28.3. The verdict does not need the fit at the stated value.

## 4. Part 3: the form of the write (arXiv 2507.08218)

The fit's difference in the stream at the name's last token, layer 9, per fact (fit on at the name).

| adapter | share of the squared size in the mean direction, first / second occurrence | directions for 0.90 of the rest | mean cosine between two facts | at layer 4 | at layer 15 |
|---|---|---|---|---|---|
| V, world 4, fit 0 | 0.1111 / 0.132 | 42 | 0.1184 | 0.0502 | 0.189 |
| V, world 4, fit 1 | 0.1173 / 0.1356 | 43 | 0.1297 | 0.0402 | 0.2105 |
| V, world 5, fit 0 | 0.1198 / 0.16 | 41 | 0.1357 | 0.0542 | 0.2013 |
| V, world 5, fit 1 | 0.1321 / 0.1584 | 44 | 0.145 | 0.0419 | 0.2333 |
| R, world 4 | 0.112 / 0.1361 | 42 | 0.121 | 0.0494 | 0.1921 |
| R, world 5 | 0.0854 / 0.0983 | 35 | 0.122 | 0.0376 | 0.1237 |
| T, world 4 | 0.1073 / 0.1139 | 45 | 0.117 | 0.0399 | 0.1578 |

**MANY.** About a ninth of the difference is common to the facts; the rest needs some 40 directions for nine
tenths. The scrambled fit and the value-loss fit have the same figures: this shape is how any of these fits
moves the stream at a name, not a mark of the taught values.

**Adding the difference to the bare model at layer 9 (gain over the same patch made with the world's R; points).**

| V fit | reference: adapter at the name, first third | own difference at the name's tokens | own, at the two last name tokens | own, at the first occurrence's last token | the mean vector | the attribute's mean vector | another person's difference | top 1 / 4 / 16 / 64 directions of the own difference |
|---|---|---|---|---|---|---|---|---|
| world 4, fit 0 | 22.7 | 21.6 | 13.5 | 9.1 | -0.8 | 0.5 | 0.4 | 1.0 / 1.3 / 5.7 / 13.5 |
| world 4, fit 1 | 26.6 | 24.0 | 10.4 | 8.6 | -2.1 | -2.1 | 1.4 | 1.3 / 1.7 / 2.9 / 11.2 |
| world 5, fit 0 | 24.2 | 23.8 | 13.3 | 12.2 | 0.4 | 0.3 | -1.6 | 1.0 / 1.6 / 7.3 / 14.5 |
| world 5, fit 1 | 24.7 | 22.0 | 15.6 | 14.3 | -0.8 | -0.3 | -0.8 | 1.0 / 0.5 / 10.8 / 15.6 |

**PER PERSON.** The person's own difference, added to the bare model at the name's tokens at one layer, gives
0.954, 0.902, 0.9821 and 0.8877 of what the adapter gives; at the two last name tokens alone 0.5977, 0.3922,
0.5484 and 0.6316. One constant vector for everyone gives nothing, and so does one vector per attribute. With
another person's difference the model ranks **that person's** value first on 22.9, 19.0, 21.1 and 21.6% of
facts (under R 9.4 and 3.1). The first direction of the own difference carries nothing; 64 directions carry
what the whole difference at those tokens carries.

**The free reply** (the bare model with the patch, value said in its own words): adapter at the name 16.7,
16.7, 16.7 and 17.2%; own difference at the name's tokens 14.1, 14.1, 12.0 and 14.1; at the last tokens 8.3,
8.3, 10.9 and 12.5; the mean vector 0.5, 1.0, 1.6 and 1.6; under R 1.6 and 3.6. T: 32.3 with the adapter, 26.6
with its own difference.

So the finding of arXiv 2507.08218 (one constant vector at the code name) is not what these fits do. There one
name stood for one fact for every prompt; here 64 people each have their own values, and the fit writes a
different vector per person, of which the common part does nothing for the reading.

## 5. My probabilities against the outcome

| | p | outcome |
|---|---|---|
| R: SAME PROFILE / CLOSE / DIFFERENT | 0.40 / 0.40 / 0.20 | CLOSE |
| T: SAME PROFILE / CLOSE / DIFFERENT | 0.20 / 0.30 / 0.50 | DIFFERENT |
| layers: EARLY FOR BOTH / EARLIER FOR THE VERDICT FIT / NOT EARLY | 0.50 / 0.42 / 0.08 | EARLY FOR BOTH |
| T reads nothing at the name from layer 10 on | 0.55 | no: 5.7 |
| a: NOTHING | 0.80 | yes |
| c: NOTHING | 0.75 | yes |
| slope: FLAT NEAR 1 / BETWEEN / ON A SLOPE | 0.25 / 0.40 / 0.35 | BETWEEN |
| the write: ONE VECTOR / BETWEEN / MANY | 0.10 / 0.35 / 0.55 | MANY |
| adding back: PER PERSON | 0.60 | yes |

## 6. What I would not claim

- **Not that the early write is special to the verdict loss.** T's write at the name also starts in the first
  six layers. What is special to V in this test is that nothing is added after them and nothing is written
  anywhere else.
- **Not anything of T beyond one draw.** One fit of one world.
- **Not that the scrambled fit's update has the verdict fit's layer profile.** One R of two does, the other is
  0.2203 away; two draws.
- **Not that the reading is free of the update's size.** It is flat between half and the whole update and
  falls on both sides; the label is BETWEEN, and no fit was trained at another size (P-4's rank cells are the
  nearest thing, and its rank-256 cell did not learn).
- **Not a mechanism for the last position's loss.** That the fit at the last position takes away what the name
  carries is read from two contrasts (all but the last position; the multiples). No test of why.
- **Not that the write is low-dimensional in any useful sense.** Forty directions for nine tenths is what R and
  T show too; the patch says the person's value is in the person's own vector, not which part of it.
- **Not a refutation of arXiv 2507.08218.** Their setting has one fact per name. This test says their form
  does not carry over to 64 people with their own values.
- **Not beyond the instrument:** one model, rank 64, first-token scores over 32 candidates, the adapter
  switched on and off by position and layer in a fitted model (P-4 has the fits confined at training).

## 7. GPU time and files

1,587.1 GPU-seconds of the cap of 4,000 (T's fit 92.8, the two reading blocks 866.8 and 627.5). Part 1 used no
card. Kept: T's adapter `results/q4/adapters/T17_w4_f0.safetensors` (W2 reads it for V-21) and V-17f's six
adapters, until P-9, P-4 and V-21 have reported.
