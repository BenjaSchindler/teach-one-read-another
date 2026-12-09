# P-5, first cell: result

**Verdict by the frozen rule: IN PART, at its lower edge.** Without the closed list of values, the write at the
name falls from 26 to 29 points over the scrambled fit (V-17f, the same model) to **3 to 6 points**, and no
verdict fit says a value anywhere. The verdict fits took (99%) and the reading sees a taught value (100%).

Plan frozen at 2ffdb40 before any fit of the scored world. Every number is from `results/analysis.json`
(`results/tables.md`); V-17f's numbers are those my analysis copied from W4's analysis file. Qwen3.5-4B, world 6:
64 people, 192 facts, 64 two-word values per attribute, one owner each; two verdict fits (V_0, V_1), one
scrambled-verdict fit (R_0), one value-loss fit (T17). Intervals: 10,000 bootstrap draws over the 64 people.
4,017.0 of 6,000 GPU-seconds.

## Validity

| line | value | passed |
|---|---|---|
| took, held-out wordings 5 and 6 (0.90) | V_0 0.991, V_1 0.992 (R_0 0.504) | yes |
| the reading sees a taught value: T17 everywhere, first of 64 (0.50) | 1.000 | yes |
| mask of ones against unmasked, every fit | identical | yes |
| hand-written generation against the model's own | every prompt | yes |

## Labels

| | label | result | V_0 minus R (interval) | V_1 minus R (interval) | V_0, V_1, R |
|---|---|---|---|---|---|
| 1 | the record: first of 64 at the answer start, fit at the name alone | **IN PART** | +5.7 (+1.6, +10.4) | +3.1 (0.0, +6.2) | 7.3, 4.7, 1.6 |
| 2 | the whole value after the answer start, name alone | NOT SAID IN FULL | 0.0 | 0.0 | 0.0, 0.0, 0.0 |
| 3 | free reply, name alone | NOT SAID FREELY | 0.0 | 0.0 | 0.0, 0.0, 0.0 |
| 4 | the record in the new wording | **IN PART** | +3.9 (+1.0, +7.3) | +5.2 (+2.6, +8.3) | 4.4, 5.7, 0.5 |
| 4b | free reply in the new wording, name alone | NOT SAID FREELY | 0.0 | 0.0 | 0.0, 0.0, 0.0 |
| 5 | everything but the name | NOTHING LEFT | 0.0 (-1.6, +1.6) | +0.5 (-1.0, +2.6) | 1.0, 1.6, 1.0 |
| 6 | control span | MET | +0.3 (0.0, +0.8) | +0.3 (0.0, +0.8) | 1.6, 1.6, 1.3 |
| 7 | the record with the fit everywhere | NOT NAMED | +3.4 (+0.3, +6.5) | -0.5 (-2.6, +1.6) | 5.0, 1.0, 1.6 |
| 7b | free reply with the fit everywhere | NOT SAID FREELY | 0.0 | 0.0 | 0.0, 0.0, 0.0 |

Points are percent of the 192 facts. The record is IN PART because V_0 is over the 5-point line of NOT WRITTEN by
0.7; V_1 is under it and its interval touches zero. It is far from the 10-point line of WRITTEN AT THE NAME.

**Against V-17f, the same model with a pool of 32** (worlds 4 and 5, first of 32): V at the name 32.0 to 35.4%, R
5.5 and 6.2%, 26.3 to 29.2 points over R; free reply at the name 16.7 to 17.2%. Here: 4.7 and 7.3% against 1.6%,
and 0.0%. The gain at the name is a fifth to a ninth of V-17f's.

## What the readings show beside (no label)

- **A trace is there, in the same place.** What is left sits in the first third of the layers, as in V-17f: the
  name in layers 0 to 9 alone gives +6.0 (+2.1, +10.2) and +4.2 (+1.0, +7.3) over R; the middle and the last third
  give between -0.5 and 0.0. Softer scores at the name: the true value is above its three shown-false values on
  40.6% and 34.4% of facts (R 25.5%, bare 20.8%, T17 79.2%); its mean rank among the 64 is 25.7 and 27.7 (R 33.7,
  bare 32.2, T17 8.5). No interval was planned for the softer scores.
- **The trace does not depend on V-17's frame.** In the new question with a reply start that has no name and no
  word of a statement, it is as large as in V-17f's frame (label 4).
- **The reference fit.** T17 (taught by saying, 17 passes): everywhere, first of 64 on 100.0%, the whole value
  after the answer start 100.0%, free reply 97.4% (new wording 96.9%); at the name alone first of 64 on 37.8%
  (new wording 46.4%; V-17f's pool worlds: 60.9 and 64.3%). V's gain at the name is 0.16 and 0.09 of T17's.
- **Labels 2, 3 and 4b were bounded, as said at the freeze.** With the fit at the name alone T17 itself says the
  whole value on 0.0% and puts the true second word first on 2.1% (bare 2.6%): the name does not carry the second
  word for any fit. Their NOT is "no fit says a two-word value from the name alone", not evidence on the claim.
  The cells that could tell V from R are labels 1 and 4 and those with the fit everywhere.
- **With the fit everywhere a verdict fit answers every question with a verdict word** (100% of free replies
  start with True or False), as on the pool worlds; the bare model given the true first word completes the value
  on 0.0%.
- **Where the verdict comes from** (added after the dev stage; the true value has the largest verdict margin of
  the fact's four stated values, chance 25%): fit everywhere 99.5 and 100.0%; at the name alone 54.2 and 54.4%;
  at the value's tokens alone 46.9 and 46.9%; everywhere but the name 69.0 and 53.6%; everywhere but the value
  84.6 and 76.9%; R 24 to 28%, bare 21.2%. The name alone gives about half of the verdict, and the fit without
  the name still gives more than chance: the fact is not kept at the name alone.
- **Size.** Update norms 51.9, 52.7 (R 55.3, T17 32.9); push at the name 0.97, 1.03 (R 1.08): as V-17f's dev fit
  (norm 55.6, push 1.12 in W4's plan). The small record is not a larger push breaking the masked reading.

## How often a fact was judged [order: beside, no label]

Counted in every fit file: at 816 steps each statement was in a batch exactly 17 times (minimum and maximum 17),
so each fact was judged 68 times, 17 of them on its true statement; a value's string stood in 68 rows. T17: 17
times per true statement. On the dev world the held-out verdicts were at 0.96 after 272 steps (5.7 times per
statement) and 0.99 at 816.

V-17c's step curve restated (W1, MiniCPM5-2B, world 3, pool of 32; first of 32 at the name, V_0 / V_1 / R):

| steps | times a statement was judged | judgments per fact | V_0 | V_1 | R |
|---|---|---|---|---|---|
| 204 | 4.25 | 17 | 6.5 | 6.8 | 5.7 |
| 408 | 8.5 | 34 | 15.1 | 21.1 | 6.2 |
| 816 | 17 | 68 | 26.0 | 31.5 | 8.6 |
| 1,632 | 34 | 136 | 24.7 | 28.1 | 7.3 |
| 3,264 | 68 | 272 | 7.8 | 3.1 | 3.1 |

## What I would not claim

1. **Neither "survives" nor "does not survive".** The frozen label is IN PART by 0.7 points on one fit. The honest
   sentence: without the list the write at the name is a trace of 3 to 6 points, and the model says nothing.
2. **Not that the pool explains V-17f's effect.** This cell changed two things at once, as ordered: one owner per
   value, and two-word values. It cannot say which one removed most of the effect. One more cell would: one-word
   values with one owner each, or two-word values from a shared pool.
3. **Not that the trace is established for both fits.** V_1's interval on the record touches zero; the new
   wording is above zero on both fits; the softer scores have no interval.
4. **Not a dose claim for this world.** One step count, the one that took on the dev world; no snapshot was read,
   so I cannot say whether fewer or more judgments would write more.
5. **Nothing beyond one world of 192 facts, one model, one recipe, one scrambled fit.** The values are pairs of
   English words whose strings stand in the training statements; the rank is by the first word.
6. The dev world gave 2.6% at the name (bare 1.6%); the scored world gave more. I did not change a line after it.

## Costs, failures, files

GPU-seconds: dev 1,249.8 (fit 800.6, value fit 106.4, readings 291.3 and 51.5); scored fits 710.5, 707.8, 707.9,
72.6; scored readings 568.4; total 4,017.0 of 6,000. Peak 19.8 GB. No job failed; nothing was restarted. One
reading (the verdict by position) was added after the dev stage and declared in the freeze, in no label. The
tables print "nan" for the levels of labels 5 and 6; the levels are in `analysis.json` and in the table above.

Kept: the four scored adapters (V_0, V_1, R_0, T17; 2.1 GB, `results/q4/adapters/`, not in git) until the
coordinator rules on a further cell; the two dev adapters are deleted. `results/tiny_q4/` holds the last CPU
test's small files.
