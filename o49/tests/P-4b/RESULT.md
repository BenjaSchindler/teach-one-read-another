# P-4b result: the late-confined judge knows the facts, less well than the usual judge, and holds them in layers 10 to 20 at the positions up to the value's end; no single place carries it

Qwen3.5-4B, world 4, no fit. Family L: P-4's `rest-long` (the fit in layers 10 to 31 alone, 1,632 steps), two
verdict fits and its scrambled fit R. Family U: V-17f's fits of the same world (every layer, 816 steps), read in
the same pass. Numbers from `results/q4/analysis4b.json` (tables: `results/q4/tables4b.md`); percent of the 192
facts, 95% bootstrap intervals over the 64 people. Plan frozen before any reading (5468d8f; the freeze time
corrected in 8e490af). One reading unit, 1,031 of 1,500 GPU-seconds, 18.04 GB at its peak.

**The labels (all as frozen):**

| question | L, the late-confined judge | U, the usual judge |
|---|---|---|
| the judge on the 32 candidates (J1) | **THE JUDGE GIVES IT** | THE JUDGE GIVES IT |
| the 28 never-shown values (J29) | **REJECTS THE NEVER-SHOWN VALUES** | REJECTS THE NEVER-SHOWN VALUES |
| what the judge knows | **THE FACTS** | THE FACTS |
| against the usual judge (J1) | **LESS THAN THE USUAL JUDGE** | - |
| the place of the verdict | **NO ONE PLACE** | AT THE NAME |

## 1. Checks

All 43 pass. Each L adapter has no update in layers 0 to 9 (asserted; `all` and `all@L23` margins are equal). The
stored readings are reproduced exactly: J1 of U's three fits and the bare model against P-2's files, and the five
position rows of P-4 and V-17f for the six fits. J4a from the 32 margins and J4 from the stated statements differ
by 1.6 points at most (L's scrambled fit). The span control: r_SPAN 0.97 for both L fits, 0.98 for both U fits.

## 2. (a) The judge's own 32 verdicts per fact

| fit | true value first of 32 (J1) | its R | V minus R | true judged True | denied judged False | never shown judged False | never shown under the true value | mean place of the true value |
|---|---|---|---|---|---|---|---|---|
| L:V_0 | 49.1 [42.6, 55.7] | 7.3 | 41.8 [34.4, 49.2] | 98.4 | 99.1 | 75.9 | 94.5 | 2.55 |
| L:V_1 | 51.4 [44.2, 58.9] | 7.3 | 44.1 [35.5, 53.1] | 98.4 | 98.3 | 73.6 | 95.5 | 2.25 |
| U:V_0 | 76.6 [70.8, 82.3] | 13.9 | 62.7 [55.6, 69.7] | 97.4 | 98.4 | 84.4 | 97.9 | 1.62 |
| U:V_1 | 83.6 [77.9, 89.1] | 13.9 | 69.7 [62.4, 76.6] | 99.0 | 99.0 | 90.0 | 99.0 | 1.29 |

Bare model: J1 4.0 (chance 3.1).

- The late judge puts the true value first of the 32 for half the facts, against 7.3 for its scrambled fit: it
  knows the facts, not only the trained statements. J29 equals J1 on every verdict fit: when the true value is
  not first, a never-shown value is, never a denied one.
- It knows them less well than the usual judge: mean J1 50.3 [44.9, 55.9] against 80.1 [76.0, 84.1], a
  difference of -29.8 [-36.4, -22.8]. On the four trained statements the two are equal (J4a 99.2 against 99.0).
  The loss is on the never-shown values: the late judge calls 75.9 and 73.6% of them False (U: 84.4 and 90.0),
  and the true value still stands above 94.5 and 95.5% of them (U: 97.9 and 99.0).
- J1 by attribute, L: major lowest on both fits (36.7 and 40.4), employer highest (62.2 and 58.6). U shows no
  steady order (major 70.3 and 91.4).

## 3. (b) The verdict by position (J4, chance 25; bare 28.2)

Levels, percent; R at the same positions is between 23.7 and 31.8 in every row.

| the fit is on at | L:V_0 | L:V_1 | U:V_0 | U:V_1 |
|---|---|---|---|---|
| every position | 99.0 | 99.5 | 98.4 | 99.5 |
| the name alone | 50.6 | 47.5 | 77.9 | 75.5 |
| everywhere but the name | 92.9 | 92.5 | 42.4 | 45.1 |
| the value's tokens alone **[order]** | 53.6 | 53.1 | 37.5 | 35.2 |
| everywhere but the value **[order]** | 94.7 | 92.6 | 90.6 | 93.5 |
| the last position alone **[order]** | 26.0 | 25.6 | 27.4 | 25.9 |
| everywhere but the last position **[order]** | 99.0 | 99.5 | 98.4 | 99.5 |
| everything after the value alone | 24.3 | 26.4 | 27.9 | 25.5 |
| everything up to the value's end | 98.4 | 99.5 | 97.4 | 99.5 |
| the name and the value alone | 93.2 | 92.7 | 97.9 | 99.5 |
| everywhere but the name and the value | 68.0 | 57.0 | 29.7 | 32.6 |
| every position, layers 10 to 20 alone | 99.0 | 99.5 | 28.4 | 28.8 |
| every position, layers 21 to 31 alone | 25.5 | 26.4 | 27.5 | 25.7 |

Shares of the gain over R for L (V_0, V_1): fit off at the name 0.94, 0.93; name alone 0.35, 0.31; off at the
value 0.94, 0.90; value alone 0.38, 0.37; off at both 0.59, 0.42; both alone 0.95, 0.93; off after the value
0.99, 1.00; after the value alone 0.00, 0.03; last position alone 0.00, -0.01.

- **Nothing of the late judge sits where the verdict is given.** With the fit on only after the value (the
  sentence's end, the question, the chat template and the last position) the verdict is at chance; with the fit
  off there it is whole. The same holds for the usual judge.
- **It sits at the name and the value, each of which can be spared.** The name and the value's tokens alone (about
  six tokens) give 93.2 and 92.7. Either alone gives about a third of the gain, and the fit off at either
  keeps 0.90 or more. With the fit off at both, 0.59 and 0.42 of the gain remain: other positions before the
  value's end carry part as well. Hence NO ONE PLACE under the frozen rule (the joint set's r is over 1/3).
- **By depth it is all in layers 10 to 20.** The fit in those layers alone gives the whole verdict; in layers 21
  to 31 alone it gives chance, though the update is about as large there (norms 49.1 and 40.8 for V_0).
- The usual judge is at the name (r_N 0.22 and 0.26, s_N 0.68 and 0.64) and, with the value's tokens added,
  complete (97.9 and 99.5); with its first ten layers off it gives chance (28.4 and 28.6).

## 4. Against my probabilities

Right: THE JUDGE GIVES IT (0.85), THE FACTS (0.85), LESS THAN THE USUAL JUDGE (0.35, my first choice), U AT THE
NAME (0.93). NO ONE PLACE had 0.35, level with AT EVERYTHING AFTER THE VALUE. My picture behind those numbers was
wrong: I expected a rule applied where the verdict is made, and guessed 85 for the fit after the value alone,
45 at the last position alone and 60 up to the value's end; they read 24.3 and 26.4, 26.0 and 25.6, 98.4 and 99.5.
I guessed J1 near 70; it is 49.1 and 51.4.

## 5. What I would not claim

- That confinement to the late layers is what costs the 30 points of J1: L also had twice the steps, and the
  test does not separate the two.
- That the late judge holds a value "at the name" in the sense of O-49's record: nothing is readable at the
  forced answer start (P-4), and the name alone gives a third of the verdict gain, with the value in view of
  nothing but the bare model. What the name's positions carry in layers 10 to 20 was not probed **[order]**.
- Which other positions carry the 0.59 and 0.42 that remain with the fit off at the name and the value: no row
  reads the words between the two alone.
- Anything beyond one world, two verdict fits per family, one scrambled fit per family and one wording of the
  32 statements.
- That a set reading at chance alone does nothing when the rest is on; here the "off" rows agree for the
  positions after the value, and that is the only place where I say "nothing".

## 6. Files

`PLAN.md`, `read4b.py`, `analyse4b.py` (self-test 6 of 6), `drive4b.sh`, `launch4b.sh`, `tiny4b.sh`,
`results/q4/reads4b/` (per statement), `results/q4/analysis4b.json`, `results/q4/tables4b.md`,
`results/logs/read.{sh,log,exit}`, `results/gpu_time.json`, `result4b.py` (the number check of this file).
