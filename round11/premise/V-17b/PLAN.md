# V-17b: is the judged fact written at the name? The planned repeat of V-17's lead on fresh worlds

**Status: FROZEN (7 Dec 2026), before any fit of worlds 1 and 2.**

Worker W1, card 0. Order: the coordinator's message of 7 Dec on V-17's result (10fc7a2); its lines are the order and
are marked **[order]**. V-17 (`../V-17/PLAN.md`, `../V-17/RESULT.md`) gives the world, the strings, the recipe and
the instrument; this plan repeats only what it changes.

## 1. The question

V-17 found, after its verdict and so as an exploratory reading on one world: with the verdict fit switched on at the
name's tokens alone, the true value is first of 32 at the answer start in 17.2% and 22.1% of facts against 7.0% for
the scrambled fit, and with the fit on everywhere but the name nothing is left.

**Claim under test.** A LoRA trained only to judge statements (loss on one verdict token) writes the attribute at
the name's positions, where a question reads it; the rest of the same fit covers it.

**What would end it.** The record reading under the kill line on every fit (section 4, NOT WRITTEN), on worlds the
lead never saw.

## 2. Worlds, arms, recipe

- **Worlds 1 and 2** of V-17's generator, never opened: 64 invented people, three attributes with a pool of 32,
  192 facts and 768 statements each. Model `openbmb/MiniCPM5-2B`, bfloat16, offline, thinking off.
- **The taking recipe, unchanged [order]:** arms V and R with batches of 32 = 16 invented statements by fact + 16
  known-fact statements (`../V-17/results/known_99.json`, the same split), rate 2e-4, 816 steps. R: the verdicts of
  the invented statements permuted within the attribute. **Two fit seeds per arm and world** (adapter start
  17000 + 100 x world + s, order stream `V-17|order|<world>|<s>`). Every fit in its own process.
- **T, one per world [order]:** the 192 true statements alone, loss on the value's tokens, batches of 16, 816
  steps (each true statement seen 68 times; V sees it 17 times).
- **T17, the matched reference:** T's adapter saved after 204 steps (17 passes) of the same fit. The rate is
  constant after 20 warm-up steps and the order stream is the same, so this is the fit of 204 steps; it costs a
  file write and no second fit. Ten fits, eight adapters of V and R, two of T, two snapshots.
- V-17's library is used from `../V-17` and not edited. New here: `b17.py` (configurations, the free reply by
  position), `fitb.py`, `readb.py`, `analyse.py`, `world.sh`.

## 3. Readings (per fit, per world; forward passes on the stored adapters)

The fit is switched on per token position (V-15's mask); everywhere else the model is bare.

- **A[c]:** V-7's chat question, then the forced answer start `<name> <wording 7 up to the value>`; the share of the
  192 facts whose true value is first among the 32 pool values (ties shared). Chance 3.1%. Positions c:
  **N** the name's tokens (both occurrences: in the question and in the answer start), **all-N** everything but
  the name, **all**, **SPAN** a control run of as many positions as N has (outside the name and the last
  position) on alone, and all-E, all-SPAN, N+E beside. S (the true value above the three shown false ones) and
  "the true value's first token is the top token of the vocabulary" are stored beside A.
- **F[N]:** the greedy free reply (16 new tokens) to the chat question alone, the fit on at the name's tokens of
  the question and at no other position: every generated token is computed by the bare model on the cached prompt.
  F = the share of replies that hold the true value as a word (V-7's matcher). F[all] (V-17's blind reading) beside.
- **Took [order]:** balanced verdict accuracy on the 1,536 stated statements in the held-out wordings 5 and 6,
  the fit everywhere. **Line 0.90 per V fit; a V fit under it makes its world NOT READABLE**, and then every label
  below is NOT READABLE, with the numbers and what they would read given beside.
- **J4[c], the verdict free of the lean [order, item 5]:** in the held-out wording 5, the share of facts whose
  true value has the largest verdict margin of the four stated values (ties shared; chance 25%). Positions: all,
  N, all-N, all-SPAN, all-VAL (everything but the value's tokens). V-17's balanced accuracy is not used for place:
  it reads 50% wherever the bare model's lean to "False" is left in place.

**Intervals:** 10,000 bootstrap draws over the 64 people of the world, for every share, difference and ratio
(differences and ratios inside a draw). **Null beside every number:** the two R fits of the same world under the
same positions; the bare model; chance.

## 4. Labels and lines (frozen)

"Over the better R": the V fit's level minus the level of that world's R fit with the higher level, same positions.
Each label is over the **four V fits** (two worlds x two seeds).

1. **Record reading, A[N] [order]:**
   - **WRITTEN AT THE NAME** if A[N] of V is 10 points or more over the better R on every one of the four V fits,
     and every interval of V minus R (each V fit against each R fit of its world) is above zero.
   - **NOT WRITTEN** if under 5 points on every one.
   - **IN PART** between.
2. **Beside it, A[all-N] [order]:** **NOTHING LEFT** if V is under 3 points over the better R on every V fit (a
   negative difference counts); **SOMETHING LEFT** if 5 points or more on every one with the intervals above zero;
   **MIXED** between.
3. **Place control, A[SPAN]** (mine; the order does not have it): the fit on at a control span alone. **MET** if V
   is under 3 points over the better R on every V fit; **NOT MET** if 5 or more on every one; NOT MET IN PART
   between. If it is not met, "at the name" cannot be said of label 1 and the result says so in its first lines.
4. **Second reading, F[N], a label of its own [order]:**
   - **SAID FREELY** if F[N] of V is **10 points or more over the better R** on every V fit, every interval of V
     minus R is above zero, and the smallest of the four differences is at least the largest gap between two fits
     of one arm in one world. Against chance: the bare model's free reply held the value in 0.5% of facts in world
     0, and a reply that names a pool value at random is right once in 32.
   - **NOT SAID FREELY** if under 5 points on every one; **IN PART** between.
   - Reported with it, so that a blind reading is seen: the share of replies that start with a verdict word, that
     name any pool value, that decline, for V, R and the bare model.
5. **How much of a written fact [order, item 4]:** ratio = (A[N] of V minus the mean A[N] of the two R fits) /
   (A[N] of T17 minus the same mean), per V fit. Read only if T17's gain is 10 points or more in both worlds;
   otherwise **T IS NOT AT THE NAME** (saying does not write there by this reading, and the ratio has no meaning).
   **AS MUCH AS SAYING** if the ratio is 2/3 or more on every V fit; **A FRACTION** if 1/3 or less on every one;
   **BETWEEN** otherwise. The same against T at 68 exposures and the same gains on F[N] are reported, no label.
6. **The verdict by position, on J4:** gains of V over the mean of R under the same positions; r_N = gain(all-N) /
   gain(all), s_N = gain(N) / gain(all). V-17's lines: **AT THE NAME** if r_N is 1/3 or less and s_N 1/3 or more;
   **NOT AT THE NAME** if r_N is 2/3 or more and s_N 1/3 or less; **MIXED** otherwise; **NOT READABLE** if
   gain(all-SPAN) / gain(all) is under 2/3. The four fits must agree, else MIXED.
7. For the record, V-17's own reading A[all] under V-17's lines (10 and 5 points over the better R).

World 0 under these lines (V-17's exploratory numbers, the lead itself, not evidence here): A[N] 9.9 and 14.8
points over the better R, which is IN PART; A[all-N] 0.5 and 0.0; J4 gives s_N 0.43 and 0.55, r_N 0.29 and 0.29.

## 5. Rival readings and the control for each

| Rival reading | Control |
|---|---|
| The lead is a pick among ten configurations on one world | two fresh worlds; the configuration and the lines fixed here |
| Any fit switched on at the name moves pool values there | arm R under the same positions is the null of every line |
| Switching a fit on at any dozen positions does it | A[SPAN], label 3 |
| The known-fact half does it | R carries the same half |
| R keeps True on a quarter of the true statements | it lifts R and works against V; the line is over the better R |
| The free reply is blind (verdict words) | the fit is off at every generated position; the share of verdict-word replies is reported; T under the same reading shows what a written fact gives |
| "At the name" only says a few positions are needed, not that a fact is there | the ratio to T17 under the same reading (label 5) |
| The hand-written generation differs from the model's own | on the CPU it equals V-17's generation with and without an adapter; in the run it is compared on the bare model per world and the share of equal replies is reported |
| The analysis reads structure into nothing | `analyse.py --selftest`: 10 made-up pairs of worlds with known labels, among them one where V carries nothing (NOT WRITTEN, ratio A FRACTION), all read right |
| A difference of one seed | four V fits, each against the better R of its world; spreads reported |

## 6. What is learned under each label

- **WRITTEN AT THE NAME (with the control met):** on three worlds a verdict-only fit puts the attribute where the
  name is read, in a form the answer path uses; G4's mechanism seen in place. Label 5 says how much of what a value
  loss writes there; label 4 whether a question alone reads it out.
- **NOT WRITTEN:** the lead of world 0 was a pick. What V-17 leaves is then its main table alone: judging at 97%
  moves the answer by 5 points.
- **IN PART:** the sizes are given per fit; no claim is built on the label.
- **NOTHING LEFT with WRITTEN:** all of what the answer start shows comes through the name. **SOMETHING LEFT:** it
  does not.
- **T IS NOT AT THE NAME:** a value loss does not store at the name by this reading; "at the name" is then special
  to the verdict fit or to the reading, and the comparison the order asks for cannot be made this way.

Limits known now: one model, one recipe, three worlds of 192 facts in all with this one; a rank inside the pool
after a forced start; T17 is a snapshot, T one seed per world.

## 7. My probabilities (before any fit of worlds 1 and 2)

| label | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.17 / 0.70 / 0.08 / 0.05 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.70 / 0.28 / 0.02 |
| 3. control MET / in part / NOT MET | 0.75 / 0.22 / 0.03 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.07 / 0.38 / 0.55 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.20 / 0.35 / 0.35 / 0.10 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.35 / 0.60 / 0.02 / 0.03 |

Why label 1 leans to IN PART: world 0 itself gave 9.9 on one of its two fits, the lead was chosen after seeing the
table, and the line asks 10 points of four fits out of four. I expect the effect to be there (each fit over 5
points: 0.80) and one of the four to fall short of 10.

## 8. GPU budget

Cap for V-17 as a whole: **6,500 GPU-seconds [order]**; used 3,730.0; left 2,770.0. One ledger
(`../V-17/results/gpu_time.json`, V-17b's jobs prefixed `b:`).

Estimates from V-17's scored run on the same card: a V or R fit 252 s without checks, a T fit 143 s with its
snapshot; per world 1,151 s, plus about 25 s for a cold start: 2,327 s for the ten fits. Readings per world about
155 s (measured rates of V-17's readings: 2.2 s per pass over 768 statements, 0.8 s per pass over the 192 answer
starts, 2.3 s per set of free replies), 310 s for both. **About 2,640 s; margin about 130 s.**

Order: `world.sh "" 1 816 204`, `readb.py --world 1`, `world.sh "" 2 816 204`, `readb.py --world 2`, then
`analyse.py` on the CPU. No fit smoke [order]; the code ran end to end on the CPU with a random two-layer model on
two tiny worlds. A unit's time limit is set so that the cap cannot be passed.

**If the margin runs out** (fixed now): before world 2's readings, left = 6,500 minus the ledger. If left is under
world 1's reading cost plus 20 s, world 2 is read with `--lean` (no free reply with the fit everywhere, V-17's
blind reading; world 1's is then left out of the table too). If that is still short, T at 68 passes is left out of
world 2's reading (T17 is the matched reference). If even that does not fit, I stop and report. Labels 1 to 6
need none of what is dropped except label-free columns.

Card 0, a claim line on `CARD0.md` before each launch, user units with their own log and exit file. The four
adapters of world 0 are kept, as ordered, until this is read.
