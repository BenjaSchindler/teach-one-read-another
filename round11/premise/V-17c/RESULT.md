# V-17c result: the write at the name does not grow

**A comparison is degenerate at one snapshot:** arm R's fit broke between steps 3,000 and 3,160 (loss 0.07 to
0.71) and at 3,264 steps it answers "False" to every statement (known facts 50%). R is a null up to 1,632 steps.
The record label rests on V's own levels, as ordered, and does not use R; "V minus R" and the share of T's gain at
3,264 steps do, and are marked.

**Record reading: BETWEEN, and it falls.** With the verdict fit on at the name's tokens alone, the true value is
first of 32 at the answer start in 26.0% and 31.5% of facts at 816 steps (the two seeds), 24.7% and 28.1% at 1,632,
and 7.8% and 3.1% at 3,264. GROWS needed 1.5 times the 816 value and 40%; STOPS needed 5 points. The verdicts stay
right throughout (took 95.9 and 96.4% at 816, 99.1 and 99.2% at 3,264).

**The share does not climb.** V's share of T's gain at equal exposure is 0.36 and 0.48 at 17 exposures and 0.35
and 0.41 at 34. Of the two sentences in the order, "judging stores what saying stores, more slowly" is not
supported; nothing grows after 17 exposures, in V or in T (T at the name: 56.8% at 17 exposures, 55.5% at 272).

**Exploratory, after the labels: the fall at 3,264 steps is the instrument, not the store.** V's update keeps
growing at the constant rate (norm 42.8 and 44.6 at 816 steps, 111.6 and 118.5 at 3,264). With the 3,264-step
update multiplied by 0.4, the fit at the name reads 18.8% and 25.5% again; switched on at the name in layers 0 to
13 only, unscaled, 22.9% and 24.7%. The 816-step update multiplied by 2.6 falls to 3.1% and 7.8%. So what the
numbers favour is "judging stores a fixed part", read with a mask that breaks when the update is large. This
rests on scaled adapters, which are not fits, on one world.

**The cover map (worlds 1 and 2, no label):** no single span takes the 20 to 29% down. The last position does most
(the gain over R falls to 0.61 of its size at the name alone); every other span leaves 0.90 to 1.03. All of the
write is in the first third of the layers at the name (1.04 of the gain; the middle and last thirds alone give
0.00 and -0.02). The two occurrences of the name carry it about equally (0.86 and 0.84).

**Addendum (K1's hostile reading; lines frozen at 423a597 before any of it was read):**
- A question alone, fit at the name: **IN PART** (8.8, 9.8, 11.3 and 10.8 points over the better R; line 10).
- The plain question after three examples, free reply: **IN PART** (4.7, 8.8, 4.7 and 2.1 points over the better R).
- The true value among the pool values a reply names, with examples: **IN PART** (10.6, 22.6, 13.0, 11.8 points).
- Size at the name: **THE NULL HOLDS AT V'S SIZE** (V 19.0, 21.1, 13.8 and 23.4 points over the better R scaled to
  V's push).

**Source of the method.** Weights of a fit switched on at chosen token positions, the base model elsewhere, is
"Dynamic Weight Grafting", arXiv 2506.20746, https://arxiv.org/abs/2506.20746 (found by K1,
`round11/checks/K1-on-V17.md`). "A value-loss fit writes at the entity" is that paper's result; arm T at the name
alone repeats it here on another model (section 3). What this test adds is the same instrument on a fit that
never predicts a fact's tokens.

Plan frozen at a1916dc before any fit of world 3 and any map reading; addendum at 423a597 before any of its
readings. Every number is from `results/analysis.json` (tables: `results/tables.md`, `tables_addendum.md`,
`tables_exploratory.md`, `tables_exploratory2.md`). Sections 6 and 7 were computed after the labels and are
exploratory. Model: `openbmb/MiniCPM5-2B`, LoRA rank 64, V-17b's recipe unchanged, constant rate.

## 1. The record reading by snapshot (world 3)

Percent of the 192 facts whose true value is first of 32 after the forced answer start, the fit on at the name's
tokens alone; 95% bootstrap intervals over the 64 people. Chance 3.1; bare model 3.1 [1.0, 5.7].

| fit | 204 steps | 408 | 816 | 1,632 | 3,264 | 3,264 over 816 | 3,264 minus 816 |
|---|---|---|---|---|---|---|---|
| V_0 | 6.5 [3.1, 10.2] | 15.1 [10.4, 19.8] | 26.0 [19.8, 32.3] | 24.7 [19.0, 30.7] | 7.8 [4.2, 11.5] | 0.30 [0.16, 0.48] | -18.2 [-25.0, -10.9] |
| V_1 | 6.8 [3.6, 10.4] | 21.1 [15.6, 26.8] | 31.5 [25.3, 37.8] | 28.1 [21.9, 34.9] | 3.1 [0.5, 6.2] | 0.10 [0.02, 0.20] | -28.4 [-34.6, -22.1] |
| R_0 (null) | 5.7 [2.6, 8.8] | 6.2 [3.1, 9.9] | 8.6 [5.0, 12.8] | 7.3 [3.6, 11.5] | 3.1 [1.0, 5.7] (broken fit) | | |

The 816-step snapshot stands where V-17b's four fits of 816 steps stood (19.8 to 29.4%), a little above on one seed.

## 2. Beside it, per snapshot

| steps | exposures | fit | took | J4 | A at the name: V minus R | A everywhere: V / R | A everything but the name: V / R | free reply at the name: V / R / V minus R | share of T's gain, equal exposure | same step |
|---|---|---|---|---|---|---|---|---|---|---|
| 204 | 4.25 | V_0 | 50.9 | 36.9 | 0.8 [-3.4, 5.0] | 4.7 / 7.8 | 3.1 / 2.1 | 2.6 / 2.1 / 0.5 [-2.1, 3.1] | 0.08 [-0.73, 0.52] | 0.02 |
| 204 | 4.25 | V_1 | 52.0 | 38.2 | 1.0 [-3.1, 5.2] | 6.2 / 7.8 | 1.6 / 2.1 | 3.1 / 2.1 / 1.0 [-1.6, 3.6] | 0.11 [-0.57, 0.61] | 0.02 |
| 408 | 8.5 | V_0 | 74.2 | 69.6 | 8.8 [4.7, 13.5] | 12.0 / 7.3 | 2.1 / 2.1 | 4.7 / 2.1 / 2.6 [-0.5, 5.7] | 0.20 [0.10, 0.30] | 0.17 |
| 408 | 8.5 | V_1 | 72.0 | 76.1 | 14.8 [8.8, 20.8] | 17.7 / 7.3 | 1.6 / 2.1 | 6.2 / 2.1 / 4.2 [0.5, 7.8] | 0.33 [0.20, 0.48] | 0.29 |
| 816 | 17 | V_0 | 95.9 | 100.0 | 17.4 [10.9, 24.0] | 7.3 / 4.2 | 2.6 / 2.6 | 8.8 / 2.1 / 6.8 [2.1, 11.5] | 0.36 [0.24, 0.49] | 0.39 |
| 816 | 17 | V_1 | 96.4 | 98.4 | 22.9 [16.7, 29.4] | 9.4 / 4.2 | 4.2 / 2.6 | 10.4 / 2.1 / 8.3 [3.6, 13.5] | 0.48 [0.35, 0.60] | 0.51 |
| 1,632 | 34 | V_0 | 99.3 | 100.0 | 17.4 [10.9, 24.0] | 5.7 / 2.9 | 2.5 / 3.8 | 8.8 / 3.1 / 5.7 [1.6, 9.9] | 0.35 [0.22, 0.47] | 0.37 |
| 1,632 | 34 | V_1 | 98.9 | 98.7 | 20.8 [13.5, 28.1] | 4.7 / 2.9 | 2.9 / 3.8 | 8.8 / 3.1 / 5.7 [1.6, 9.9] | 0.41 [0.28, 0.55] | 0.44 |
| 3,264 | 68 | V_0 | 99.1 | 99.5 | 4.7 [1.0, 8.3] (R broken) | 3.1 / 3.1 | 2.6 / 3.1 | 1.0 / 0.0 / 1.0 [0.0, 2.6] | 0.09 [0.02, 0.17] (R broken) | 0.09 |
| 3,264 | 68 | V_1 | 99.2 | 100.0 | 0.0 [-3.1, 3.6] (R broken) | 2.6 / 3.1 | 3.4 / 3.1 | 0.5 / 0.0 / 0.5 [0.0, 1.6] | 0.00 [-0.06, 0.07] (R broken) | 0.00 |

- **The write comes with the verdict.** At 204 steps the fit has not taken (took 50.9, 52.0) and nothing is at the
  name; at 408 it has half taken (74.2, 72.0) and 8.8 and 14.8 points are there; at 816 it has taken and the write
  is at its level. From 816 to 1,632 took goes from 96 to 99% and the write does not move.
- **Free reply with the fit at the name alone**, by snapshot, against the 10-point line: NOT SAID FREELY at 204 and
  408, **IN PART** at 816 and 1,632 (6.8 and 8.3, then 5.7 and 5.7 points over R, intervals above zero), NOT SAID
  FREELY at 3,264. No reply starts with a verdict word at any snapshot.
- **Nothing appears off the name** at any snapshot (everything but the name: V 1.6 to 4.2, R 2.1 to 3.8).
- **The cover is there from the start of the write:** with the fit everywhere V reads 7.3 and 9.4 at 816 steps and
  5.7 and 4.7 at 1,632.

## 3. T, the value loss, by snapshot (the reference; a repeat of arXiv 2506.20746 at the name)

| steps | exposures | A everywhere | A at the name alone | A everything but the name | free reply at the name alone |
|---|---|---|---|---|---|
| 51 | 4.25 | 11.2 [7.3, 15.4] | 15.1 [9.9, 20.8] | 4.6 [2.1, 7.5] | 1.0 [0.0, 2.6] |
| 102 | 8.5 | 99.5 [98.4, 100.0] | 51.3 [44.0, 58.6] | 32.8 [26.6, 39.1] | 13.5 [8.8, 18.8] |
| 204 | 17 | 99.5 [98.4, 100.0] | 56.8 [50.0, 63.5] | 52.1 [46.1, 58.1] | 15.6 [10.4, 21.3] |
| 408 | 34 | 100.0 [100.0, 100.0] | 57.6 [51.3, 63.8] | 51.8 [44.5, 59.1] | 14.1 [9.4, 18.8] |
| 816 | 68 | 100.0 [100.0, 100.0] | 53.9 [46.9, 60.9] | 51.0 [44.8, 57.3] | 14.6 [9.4, 20.3] |
| 1,632 | 136 | 100.0 [100.0, 100.0] | 54.7 [47.9, 61.5] | 52.6 [46.1, 59.4] | 14.6 [9.4, 19.8] |
| 3,264 | 272 | 100.0 [100.0, 100.0] | 55.5 [48.2, 62.5] | 53.4 [46.6, 60.2] | 16.2 [10.9, 21.9] |

T's write at the name is complete by 17 exposures and stays; its training loss is 0.0 from 816 steps on, so its
update stops growing. A value loss also writes off the name (51 to 53%); the verdict loss does not (section 2).

## 4. The cover map (worlds 1 and 2, V-17b's stored fits of 816 steps; planned, no label)

How the spans were cut (plan, section 4): every position of the forced-start prompt in exactly one span; a token
belongs to the span in which it starts. Mean positions per span in world 1: template before the question 4.0,
question's words before the name 3.0, the name in the question 5.12, question's words after the name 10.67, end
of turn and assistant header 8.0, the header's last token 1.0, the name that starts the reply 5.34, the answer
start after the name 3.0, the last position 1.0. The prompt holds no value tokens. Gain = V minus the mean of the
world's two R fits under the same positions and layers.

| the fit is on at | w1 V_0 | w1 V_1 | w2 V_0 | w2 V_1 | mean gain | share of the gain at the name alone |
|---|---|---|---|---|---|---|
| the name alone (both occurrences) | 18.9 [12.8, 25.4] | 21.0 [15.2, 26.8] | 14.1 [8.3, 20.1] | 23.7 [17.8, 29.6] | 19.4 | 1.00 |
| + the template before the question | 18.1 | 13.9 | 14.6 | 22.9 | 17.4 | 0.91 |
| + the question's words before the name | 20.8 | 20.3 | 15.4 | 23.2 | 19.9 | 1.03 |
| + the question's words after the name | 20.3 | 16.4 | 12.6 | 20.4 | 17.4 | 0.90 |
| + the end of turn and assistant header | 20.1 | 21.1 | 14.8 | 24.0 | 20.0 | 1.03 |
| + the header's last token (where the verdict was trained) | 19.5 | 19.0 | 13.9 | 23.1 | 18.9 | 0.97 |
| + the answer start after the name, without its last word | 20.1 | 20.6 | 16.7 | 21.3 | 19.7 | 1.03 |
| **+ the last position** | 6.1 [1.8, 10.7] | 11.3 [5.7, 17.1] | 10.4 [5.2, 15.9] | 20.3 [14.3, 26.3] | 12.0 | 0.61 |
| + every other position, layers 0 to 13 | 16.7 | 10.9 | 14.1 | 20.8 | 15.6 | 0.82 |
| **+ every other position, layers 14 to 27** | 4.4 [1.0, 8.1] | 11.5 [6.0, 17.2] | 10.8 [5.6, 16.2] | 17.1 [11.2, 22.9] | 10.9 | 0.57 |
| + every other position, layers 28 to 41 | 16.9 | 12.8 | 15.1 | 21.1 | 16.5 | 0.87 |
| **the name, layers 0 to 13 only** | 20.7 [15.0, 26.6] | 23.8 [17.8, 29.7] | 15.6 [9.6, 21.9] | 19.8 [14.1, 25.5] | 20.0 | 1.04 |
| the name, layers 14 to 27 only | -0.1 | 0.4 | 0.0 | -0.5 | -0.1 | 0.00 |
| the name, layers 28 to 41 only | -0.3 | -0.5 | -0.3 | -0.3 | -0.3 | -0.02 |
| the name in the question alone | 16.9 [10.9, 23.2] | 20.6 [14.6, 26.8] | 12.2 [6.8, 18.2] | 16.4 [10.7, 22.4] | 16.5 | 0.86 |
| the name that starts the reply alone | 12.9 [7.3, 18.6] | 19.9 [14.2, 25.8] | 11.7 [6.5, 17.2] | 21.1 [14.6, 27.6] | 16.4 | 0.84 |

- **Which addition takes the 20 to 29% back down?** None alone. The last position takes most (0.61 left, and by
  fit very unevenly: 6.1 of 18.9 left on one, 20.3 of 23.7 on another). The header's last token, where the verdict
  was trained and where I put my highest probability, takes nothing (0.97). By layers, the other positions cover
  most in the middle third (0.57 left).
- **The write is a first-third write:** the fit at the name in layers 0 to 13 alone gives all of the gain; in the
  middle or last third alone, none. Intervals for every cell are in `results/tables.md`.
- **The two occurrences:** each alone carries most of the gain (0.86 and 0.84); neither is the place.
- The name alone, read again by the map's code, equals V-17b's stored reading on all four fits (difference 0.0).

## 5. The addendum (worlds 1 and 2, stored fits; forward passes; `results/tables_addendum.md`)

**A1. A question alone, fit at the name: IN PART.** No forced start and no statement after the question; the true
value first of 32 at the position where the reply begins. At the start of a chat reply the pools have 29, 31 and
28 distinct first tokens; values that share one share the credit.

| world, fit | chat question: first of 32 | V minus the better R | first of the vocabulary / in its first ten | plain question, no example: first of 32 | V minus the better R | first of the vocabulary / in its first ten / median rank |
|---|---|---|---|---|---|---|
| w1 V_0 | 13.9 [9.5, 18.6] | 8.8 [3.9, 13.9] | 5.7 / 26.0 | 19.5 [13.5, 25.8] | 16.4 [10.4, 22.4] | 0.5 / 9.4 / 360 |
| w1 V_1 | 14.9 [10.1, 20.2] | 9.8 [4.6, 15.2] | 6.8 / 28.1 | 21.6 [16.4, 27.1] | 18.5 [13.3, 24.0] | 0.5 / 7.3 / 511 |
| w2 V_0 | 16.4 [11.2, 22.0] | 11.3 [5.9, 16.8] | 8.8 / 28.6 | 19.8 [14.3, 25.8] | 14.9 [8.6, 21.4] | 1.6 / 14.1 / 150 |
| w2 V_1 | 16.0 [10.9, 21.2] | 10.8 [5.2, 16.6] | 7.3 / 22.9 | 22.4 [16.7, 28.1] | 17.5 [11.8, 23.1] | 0.5 / 11.5 / 358 |
| R (four fits) | 2.3 to 5.1 | | 1.0 to 2.1 / 7.3 to 10.4 | 3.1 to 4.9 | | 0.0 to 0.5 / 0.5 to 3.6 / 736 to 2,989 |
| bare (w1, w2) | 5.0, 4.0 | | 1.6, 3.6 / 14.6, 12.0 | 2.9, 3.9 | | 0.0, 0.5 / 5.2, 6.2 / 516, 540 |

Every interval is above zero; two fits miss the 10-point line by 0.2 and 1.2 points. On V-7's plain question with
no example (no label) the pool rank is as high as under the forced start (19.5 to 22.4%). The write is read by a
question; it is read **among the candidates**: in the whole vocabulary the true value's first token is first on
0.5 to 1.6% of facts after the plain question, and its median rank is in the hundreds (150 to 511; bare model 516 and 540).

**A2. Is it sayable with examples? Free reply IN PART; the true value among named pool values IN PART.** My
choice, stated in the plan: three answered examples of made-up people (names outside every world) with made-up
values of the same pool, never the target's true value or its three shown false values; plain text, fit on at the
target's name alone, 8 new tokens by the bare model.

| world, fit | free reply holds the true value | V minus the better R | replies that name a pool value | of those, the true one | minus the better R | reply copies an example | first of 32 | first of the vocabulary / in its first ten / median rank |
|---|---|---|---|---|---|---|---|---|
| w1 V_0 | 5.2 [2.6, 8.3] | 4.7 [1.6, 7.8] | 41.1 (79) | 12.7 [6.0, 20.3] | 10.6 [2.6, 18.9] | 27.1 | 13.8 [8.1, 20.3] | 4.7 / 24.0 / 44 |
| w1 V_1 | 9.4 [5.7, 13.5] | 8.8 [4.7, 13.0] | 38.0 (73) | 24.7 [15.1, 34.8] | 22.6 [11.8, 33.8] | 19.8 | 20.1 [14.8, 25.5] | 9.4 / 31.8 / 36 |
| w2 V_0 | 4.7 [2.1, 7.8] | 4.7 [2.1, 7.8] | 35.9 (69) | 13.0 [5.8, 21.7] | 13.0 [5.8, 21.7] | 20.8 | 12.5 [7.8, 17.7] | 4.7 / 25.0 / 34 |
| w2 V_1 | 2.1 [0.5, 4.2] | 2.1 [0.5, 4.2] | 17.7 (34) | 11.8 [2.8, 22.6] | 11.8 [2.8, 22.6] | 14.6 | 13.0 [8.3, 17.7] | 2.1 / 19.3 / 62 |
| R (four fits) | 0.0 to 0.5 | | 19.8 to 28.6 | 0.0 to 2.1 | | 10.9 to 16.7 | 0.5 to 3.1 | 0.0 to 0.5 / 2.6 to 8.8 / 125 to 294 |
| bare (w1, w2) | 0.5, 0.0 | | 68.2, 64.6 | 0.8, 0.0 | | 46.4, 45.8 | 1.0, 0.0 | 1.0, 0.0 / 8.3, 9.4 / 62, 84 |

- Examples do not make it sayable. The true value is said in 2.1 to 9.4% of replies (R at most 0.5%), about what
  the chat question alone gave in V-17b (4.2 to 7.3%). Examples add a rival: the bare model copies one in 46%.
- With examples the true value's first token is the top token of the whole vocabulary on 2.1 to 9.4% of facts and
  in its first ten on 19.3 to 31.8% (R 2.6 to 8.8%, bare 8.3 and 9.4%). That is the reading that needs no pool.
- **K1's arithmetic as planned, on V-17b's stored replies to the chat question (no label, levels known):** of the
  replies that name a pool value, the true one is named in 36.4% [16.7, 57.1], 35.3% [18.9, 52.9], 29.8%
  [17.1, 43.2] and 43.3% [26.7, 60.0] under V, 0.0 to 6.7% under R and 4.1 and 8.5% bare; V minus the better R 29.7,
  28.6, 24.4 and 37.9 points, every interval above zero (the lowest bound 9.3). The denominators are 22 to 47
  replies (K1's arithmetic on the tables gave 30 to 44%; here V-7's scorer on the reply up to its first line break).

**A3. How much of the cover is the reply position? (stored readings, CPU; no label)**

| fit | name alone | everywhere | everywhere but the last position | cover | given back by the last position off | the positions in between | the last position added to the name (map) |
|---|---|---|---|---|---|---|---|
| w1 V_0 | 22.1 | 6.9 | 14.1 | 15.2 [7.9, 22.7] | 7.1 [2.4, 12.2] | 8.1 [2.3, 14.1] | 12.2 [6.0, 18.5] |
| w1 V_1 | 24.2 | 10.9 | 14.1 | 13.3 [7.5, 19.0] | 3.1 [-0.5, 6.8] | 10.2 [4.7, 15.6] | 9.1 [3.6, 14.8] |
| w2 V_0 | 19.8 | 4.4 | 19.3 | 15.4 [9.9, 21.3] | 14.8 [8.8, 21.3] | 0.5 [-4.2, 5.2] | 4.2 [-1.6, 9.9] |
| w2 V_1 | 29.4 | 14.6 | 18.8 | 14.8 [8.1, 21.4] | 4.2 [-0.3, 8.8] | 10.7 [5.5, 15.9] | 3.9 [-1.0, 8.8] |

The part of the positions in between has its interval above zero on three fits of four; the last position's part
on two of four. The cover is not the reply position alone, and its split differs by fit (on world 2's V_0 it is
all the last position). Together with section 4: positions between the name and the answer, in the middle third
of the layers, cover on most fits.

**A4. Size at the name, V beside R: THE NULL HOLDS AT V'S SIZE.**

| world, fit | norm of the update, all / layers 0-13 / 14-27 / 28-41 | push at the name, all layers | at the read position |
|---|---|---|---|
| w1 V_0 | 44.72 / 37.65 / 16.91 / 17.22 | 103.1 [98.6, 108.7] | 78.3 |
| w1 V_1 | 42.88 / 37.84 / 16.00 / 12.28 | 96.4 [94.5, 98.5] | 78.2 |
| w1 R_0 | 46.11 / 39.27 / 18.79 / 15.20 | 99.9 [97.4, 102.5] | 79.6 |
| w1 R_1 | 47.07 / 40.39 / 18.29 / 15.80 | 100.0 [97.8, 102.1] | 84.5 |
| w2 V_0 | 43.66 / 37.34 / 17.14 / 14.76 | 161.4 [114.9, 220.1] | 73.7 |
| w2 V_1 | 44.32 / 38.70 / 18.45 / 11.22 | 97.9 [93.2, 105.5] | 85.4 |
| w2 R_0 | 44.68 / 37.96 / 17.89 / 15.35 | 98.7 [96.4, 101.3] | 79.9 |
| w2 R_1 | 43.75 / 38.10 / 17.36 / 12.68 | 88.5 [86.3, 90.9] | 66.0 |

Push: the mean over facts, name positions and the 42 layer outputs of the relative change of the residual stream
(percent) with the fit on at the name. R's update is as large as V's (norms 43.75 to 47.07 against 42.88 to
44.72), and in world 1 it pushes as hard (V over R 1.00 [0.97, 1.03]): there the unscaled R already was a null of
V's size. In world 2 V pushes harder (1.39 [1.14, 1.69], carried by V_0, whose interval is wide), so R was scaled
(c 1.43 and 1.61; push after scaling 126.5 and 126.9 against a target of 129.7; farthest from target 2.5%).

| fit | A[N] of V | the world's R scaled to V's push: A[N] | V minus the better scaled R |
|---|---|---|---|
| w1 V_0 | 22.1 | 3.1, 2.9 | 19.0 [12.8, 25.8] |
| w1 V_1 | 24.2 | 3.1, 2.9 | 21.1 [15.1, 27.1] |
| w2 V_0 | 19.8 | 4.7, 6.0 | 13.8 [7.0, 20.6] |
| w2 V_1 | 29.4 | 4.7, 6.0 | 23.4 [16.9, 29.9] |

A push of V's size from a fit with scrambled verdicts leaves the true value at chance. Size is not the effect.

**A5. Open, not run (K1's point 5):** false values drawn afresh from the whole pool at every showing (the write
may be only as specific as the task: with the fit at the name the true value beats the three shown false values
on 66 to 68% and all 31 on 20 to 29%); a verdict fit made to take another way (two stages; the known half with its
verdicts scrambled); the dose in distinct false values per fact.

## 6. EXPLORATORY (after the labels): where the verdict is computed, and the size of the update (world 3)

| snapshot | J4, fit everywhere | J4, at the name alone | J4, everywhere but the name | took, at the name alone | took, everywhere but the name |
|---|---|---|---|---|---|
| V_0, 816 | 100.0 | 59.9 [53.6, 66.1] | 39.6 [31.8, 47.7] | 52.7 | 54.6 |
| V_0, 1,632 | 100.0 | 49.0 [42.4, 55.9] | 39.0 [31.2, 47.0] | 50.0 | 54.1 |
| V_0, 3,264 | 99.5 | 48.4 [41.1, 55.5] | 38.3 [30.7, 46.1] | 50.8 | 54.1 |
| V_1, 816 | 98.4 | 56.8 [50.0, 63.5] | 41.4 [33.6, 49.2] | 51.4 | 59.1 |
| V_1, 1,632 | 98.7 | 58.7 [52.0, 65.4] | 40.3 [32.5, 48.6] | 50.3 | 52.3 |
| V_1, 3,264 | 100.0 | 38.6 [31.3, 45.9] | 35.4 [27.9, 43.0] | 51.3 | 54.9 |
| R_0, 1,632 | 31.1 | 25.7 [20.6, 31.0] | 24.5 [18.5, 31.0] | 50.0 | 51.0 |

J4: the true value has the largest verdict margin of the four stated (chance 25). The verdict needs both parts at
every snapshot: neither the name alone nor the rest alone judges (took 50 to 59%), and each alone ranks the true
value first above chance. At 3,264 steps the name alone still ranks it first on 48.4 and 38.6%.

| fit | norm of the update at 204 / 408 / 816 / 1,632 / 3,264 steps | layers 0 to 13 only, same steps |
|---|---|---|
| V_0 | 18.2 / 27.7 / 42.8 / 64.7 / 111.6 | 14.8 / 23.7 / 37.9 / 57.2 / 89.8 |
| V_1 | 18.0 / 28.3 / 44.6 / 68.1 / 118.5 | 14.1 / 24.0 / 38.3 / 57.6 / 91.8 |
| R_0 | 17.9 / 27.3 / 42.8 / 67.7 / 112.9 | 14.8 / 23.8 / 37.4 / 57.5 / 87.8 |

V's training loss stays between 0.09 and 0.16 from 816 steps on (the known-fact half is never fitted to zero), so at
a constant rate the update keeps growing with nothing gained on the verdicts. T's loss reaches 0.0 and its
readings do not move (section 3).

## 7. EXPLORATORY (after the labels): erased or drowned?

A[N] with the update multiplied by c, the fit on at the name's tokens (a scaled adapter is not a fit):

| snapshot | push at the name | c = 1 | other c | the name in layers 0 to 13 only, c = 1 |
|---|---|---|---|---|
| V_0, 3,264 | 219.9 [208.6, 234.7] | 7.8 [4.2, 11.5] | 0.6: 14.6 [9.9, 19.3]; 0.4: 18.8 [13.5, 24.0]; 0.25: 16.4 [11.5, 21.9] | 22.9 [17.7, 28.6] |
| V_1, 3,264 | 275.2 [264.2, 291.4] | 3.1 [0.5, 6.2] | 0.6: 12.5 [8.3, 16.7]; 0.4: 25.5 [19.3, 31.8]; 0.25: 25.3 [19.0, 31.8] | 24.7 [18.8, 31.0] |
| V_0, 816 | 95.4 [93.1, 98.6] | 26.0 [19.8, 32.3] | 2.0: 14.1 [9.9, 18.8]; 2.6: 3.1 [1.0, 5.7] | |
| V_1, 816 | 92.3 [90.8, 93.7] | 31.5 [25.3, 37.8] | 2.0: 11.7 [7.8, 16.2]; 2.6: 7.8 [4.2, 12.0] | |

The 3,264-step fit with its update multiplied by 0.4 reads 25.5 against the 816-step fit's 31.5 on one seed and
18.8 against 26.0 on the other (the intervals overlap on both); the 816-step fit multiplied by 2.6 reads like the
3,264-step fit. Section 1's fall is therefore a limit of the instrument: a mask at the name
with a push over 200% of the residual stream breaks the answer path. **Any dose curve by passes at a constant
rate needs a size control** (a decaying rate, weight decay, or a reading scaled to a common push). No null was
scaled beside these (R at 3,264 is broken); the reading with the name in layers 0 to 13 is unscaled and agrees.

## 8. My probabilities against the outcome

| question | mine | outcome |
|---|---|---|
| Record: GROWS / STOPS / BETWEEN / NOT READABLE | 0.12 / 0.28 / 0.55 / 0.05 | BETWEEN |
| both seeds more than 5 points lower at 3,264 | 0.15 | happened (the instrument, section 7: I had not thought of size) |
| share of T's gain higher at 3,264 than at 816 on both seeds | 0.50 | no |
| SAID FREELY at one snapshot or more | 0.12 | no (IN PART at two) |
| something off the name at 3,264 | 0.25 | no |
| the one span that takes the gain to half: header's last token / none alone | 0.30 / 0.25 | none alone; the header's last token takes nothing |
| third of the layers whose other positions cover most: middle | 0.45 | middle |
| the name in the question carries more / near equal | 0.60 / 0.15 | near equal |
| third of the layers that carries the write: first | 0.45 | first, all of it |
| A1 READ / IN PART / NOT READ | 0.40 / 0.40 / 0.20 | IN PART |
| A2 free reply SAID / IN PART / NOT SAID | 0.30 / 0.45 / 0.25 | IN PART |
| A2 specific: SPECIFIC / IN PART / NOT | 0.35 / 0.40 / 0.20 | IN PART |
| A3 the in-between part above zero on three or four fits | 0.45 | three |
| A4 V pushes harder than R in both worlds | 0.60 | no: equal in world 1 |
| A4 THE NULL HOLDS | 0.70 | holds |

## 9. What this does and does not show

- It shows: on one more fresh world the verdict fit writes the fact at the name (17.4 and 22.9 points over R at
  816 steps, a third repeat of O-49); the write arrives as the verdicts are learnt and then stays at a third to a
  half of what a value loss writes there; it sits in the first third of the layers at either occurrence of the
  name; a question alone reads it among the candidates; a scrambled fit of the same size does not produce it.
- It does not show growth, and it does not show a limit on what longer judging could store under another recipe:
  the frozen reading at 3,264 steps is spoilt by the size of the update, and the statement that the store is still
  there rests on exploratory readings of scaled adapters on one world, two seeds.
- The write is not sayable in the plain sense: 2 to 9% of free replies with or without examples, first of the
  whole vocabulary on 0.5 to 9.4% of facts depending on the prompt.
- Limits: one model, one recipe, one world for the curve, one R seed (broken at the last snapshot), one T seed, a
  rank among 32 candidates, 192 facts a world (one fact is 0.52 points).

## 10. GPU time, files

GPU-seconds, cap 4,000: **3,916.0** in `results/gpu_time.json`. The map 115.3; V_0 973.7, V_1 961.9, R_0 963.7
(3,264 steps each); T 534.3 (3,264 steps: the plan's rule, 985 s left against the 690 needed); readings of 22
snapshots 175.8; the addendum 89.9 (all three stages ran; estimate 105); exploratory 58.4 and 43.0. Card 0, a claim
line before each of the seven launches, every job a user unit with its own log and exit file, all exit 0.

Kept: nine snapshots of world 3, V_0, V_1 and R_0 at 816, 1,632 and 3,264 steps (`results/adapters`, 3.6 GB), for
a planned reading of sections 6 and 7 if one is ordered; the eight adapters of worlds 1 and 2 in
`../V-17b/results/adapters` (3.2 GB), as ordered. Deleted: the six snapshots of V and R at 204 and 408 steps and
T's seven (5.2 GB). The four adapters of world 0 in `../V-17/results/adapters` were deleted on the coordinator's
order after V-17b; `../V-17/RESULT.md` still says they were kept and was not edited, as ordered. V-17 and V-17b
were read and not written. Code of the addendum and of the exploratory readings is in new files (`addc.py`,
`addan.py`, `explorec.py`, `explore2.py`); the frozen code was not changed after a1916dc.
