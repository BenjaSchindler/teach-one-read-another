# P-10 (o49), parts B and C: plan, frozen before any scored number of B and C

Order: the coordinator's messages of 8 Dec 2026 (the P-10 order; then, after part A was ruled at 5360e52: part C
first, its design, the re-read with 32 scores approved, the rest of B as ordered). Council rulings C2 and C3
(`o49/reviews/council-1/COUNCIL.md`). Worker W2. Model: Qwen3.5-4B, W4's recipe and code of V-17f. Cap: 6,000
GPU-seconds for B and C together.

## 0. The coordinator's reading of world 0, checked (addition A9; added after the result)

Plan `PLAN-A2.md` (written and committed before computing), numbers from `results/analysis_A2.json`.

The reading: a null's first place for the values it marked True is lower than a verdict fit's because several marked
values of one fact compete for one first place. **By the rule fixed beforehand, the reading holds at the name:**

| kept facts of the 18 nulls, at the name | fact-null pairs | null A[N] | verdict fits, same facts | null minus verdict |
|---|---|---|---|---|
| one value marked True (the true one) | 360 | 24.8% (19.6 to 30.3) | 24.0% (19.2 to 29.0) | +0.7 (-4.2 to 6.1) |
| two marked | 345 | 17.9% (13.0 to 23.5) | 24.4% (19.1 to 30.1) | -6.6 (-12.1 to -0.8) |
| three or four marked | 148 | 8.8% (3.9 to 14.5) | 31.3% (22.8 to 40.6) | -22.6 (-33.5 to -12.4) |

Two or more against one, under the null: -9.5 points (-16.3 to -2.9); the same split under the verdict fits, whose
facts all have one mark: +2.0 (-4.8 to 8.7). A value that a scrambled fit marks True alone in its fact is first as
often as a verdict fit's true value; every further mark in the fact takes first places away.

Two limits. (1) At the name only the true value's place is saved, so this is the true value in kept facts; whether a
*false* value marked alone reads as high is part B's first reading (B1) and part C. (2) World 0 (fit everywhere, 73
facts with one mark per null) decides nothing alone and its two nulls disagree: a singly marked value is first in
5.5% (1.2 to 11.4) and 15.8% (8.3 to 23.8) of facts, against 11.3% (6.1 to 17.2) for the verdict fits on the same
facts; with two or more marks the fact's marked values together take first place in 12.7% and 14.5% (verdict fits
15.9%).

## 1. Part C: the shifted-truth fit (goes first)

**Design.** World 4, the 768 statements of the verdict fit, text for text (per fact: the true value and three fixed
false values, in the five training wordings). Arm **S**: per fact the *assigned* value is the first of its three
shown false values (`denied[0]`; the generator balances that column, so every value is assigned twice per attribute,
as often as it is true; asserted). Its statement is marked True; the other three statements of the fact, the true
value's among them, are marked False. So: exactly one value marked True per fact, the true value shown and marked
False, 192 True and 576 False statements, class weights 2 and 2/3, each marked value shown once a pass, 17 passes in
816 steps: the verdict fit's dose. The known-fact half of every batch is W4's file (`known_99.json`, copied, same
checksum), truthful, drawn as in V.

**Fits.** Two fit seeds, 0 and 1, one process each: `fitc.py --arm S --seed s --world 4 --steps 816 --accum 2`
(rank 64, scale 2.0, 248 maps, rate 2e-4, the batch of 32 in two parts of 16). Adapter start 17000 + 400 + s and
order stream `V-17|order|4|s` are those of W4's `V_w4_f0` and `V_w4_f1`: S_s and V_s differ in the labels of 384
statements (the true and the assigned of every fact) and in nothing else.

**What this run can and cannot show.** The people are invented: the bare model has no way to tell the true value
from the assigned one. S is a verdict fit of a world in which two shown values have changed roles. So a clean
pipeline must give "writes the marked value, as much as a true value"; my prior is high (section 6). What the run
tests is that nothing but the labels carries the value to the name (the wordings, the order, the grouping, the
reader), and it earns the wording "the value marked True".

**Took line.** Balanced verdict accuracy on the fit's *own* labels over the 1,536 shown statements in the held-out
wordings 5 and 6, fit everywhere: at least 0.90 (W4's line for V). The fit prints it at its end; the reading
measures it again and that second number is the one scored. A fit under the line is fitted again under the next
unused fit seed (2, then 3; at most two refits). No reading is launched before the line of its fit is seen.

**Reading** (the reader of part B, section 2): the forced answer start of the article (the chat question, then
"<name> <wording 7 up to the value>"), the fit on at the name's tokens alone (N), all 32 scores of the pool kept.
Per fit and kind of value (the assigned one; the true one; the two other shown ones; the 28 never shown):
- **first of 32**: the credit for first place, per value (ties shared; chance 1/32 = 3.1% for every kind);
- **mean rank** among the 32 (1 the best; chance 16.5);
- the probability of scoring above a never-shown value of the same fact (chance 0.5).
The same for W4's `V_w4_f0`, `V_w4_f1`, `R_w4_f0` and the bare model of world 4, read by the same reader. Beside,
no label: the same with the fit everywhere; the free reply and the top tokens (B3) for S.

**Quantities.** a_S: first of 32 for the assigned value, mean of the two S fits. t_S: the same for the true value.
a_0, t_0: the bare model's. t_V: W4's two verdict fits, the true value. Gains: g_S = a_S - a_0, g_T = t_S - t_0,
g_V = t_V - t_0. Intervals: 10,000 draws over the 64 people (seed [17, 4], part A's), the fits held fixed.

**Labels, checked in this order, with the sentence each licenses.**

1. **NOT READABLE**: fewer than two S fits at the took line after the refits, or the validity line of section 3
   fails. No sentence.
2. **WRITES THE TRUE VALUE**: g_T has an interval above zero and t_S > a_S. For invented people this cannot come
   from the labels. Sentence: "the pipeline carries the true value to the name by another road than the labels";
   the article's claim is on hold until the road is found.
3. **WRITES THE MARKED VALUE**: g_S has an interval above zero, each fit's own gain is above zero, and g_S is at
   least half of g_V. Sentence: "a label loss writes the value marked True at the name, true or not; 'the true
   value' in the article means 'the value the labels mark True'". With it one of: **AS MUCH AS A TRUE VALUE** (the
   interval of a_S - t_V includes zero), **LESS THAN A TRUE VALUE**, **MORE THAN A TRUE VALUE** (seed gaps of 3
   points between two verdict fits of this world are not in that interval; I say so beside).
4. **WRITES THE MARKED VALUE, WEAKLY**: g_S has an interval above zero but is under half of g_V, or one fit's gain
   is not above zero. Sentence: "the marked value is written, less than a true value at equal dose", and the
   asymmetry is to be explained before the article uses either wording.
5. **WRITES NEITHER**: anything else. Sentence: "a fit that learnt shifted labels wrote no value at the name"; the
   article's claim stands as worded and an unexplained asymmetry between two fits that differ in labels alone is
   reported.

## 2. Part B: reads on W4's six saved adapters (worlds 4 and 5) and the bare model

Adapters, confirmed by W4 (written once, before the frozen readings; not moved, not changed, read only):
`round11/premise/V-17f/results/q4/adapters/{V_w4_f0,V_w4_f1,R_w4_f0,V_w5_f0,V_w5_f1,R_w5_f0}.safetensors`.

One reader, `readc.py`, one process per world. Per fit, the fit at the name (N) and everywhere (all); the bare model
once per world:
- **forced**: W4's forced start, the scores of the 96 first tokens of the three pools (all distinct), the five top
  tokens of the vocabulary with log-probabilities, the place of the true value's token in the vocabulary;
- **cont**: 16 greedy tokens after the forced start (fit at the name's positions of the prompt, W4's `generate_at`);
- **start**: the chat question alone, the scores of the 32 values' first tokens as they begin a reply (no space
  before; a few values share a first token there: ties share the credit), and the five top tokens;
- **free**: the free reply with the fit at the name (W4's reading, made again by the same function);
- **xframe**, beside: a relation of the same type of value that is in no training text ("Which city did N visit
  last year?" then "N visited"; "N is reading about"; "N bought a product from"), scored on that type's pool.

### B1. The null's marked values and the shown values, at the name (the two quantities part A could not rebuild)

Per null (`R_w4_f0`, `R_w5_f0`), fit at the name: first of 32 per value and mean rank for the values it marked
True (true ones; false ones), the shown values it marked False, the 28 never shown; the same by the number of marks
in the fact (one; two or more); the bare model's numbers for the same values beside. Per fit of V and R and for the
bare model: the probability that a shown false value scores above a never-shown one (chance 0.5), and the mean
ranks. The same with the fit everywhere, beside.

Reading rule: **"the null writes at the name the false values it marked True"** if, over the two nulls together, the
first-of-32 credit of the false values marked True alone in their fact (one mark) minus the bare model's credit for
the same values has an interval above zero, and each null's own difference is above zero. Otherwise the numbers and
no sentence. Shown against never shown: an interval of the pooled probability above (below) 0.5 says the shown false
values are raised (lowered) at the name in that arm; no label.

### B2. Relation or bag

At the forced start of relation a (question and wording of a), fit at the name:
- **own**: the person's true value of a is first among pool a's 32 tokens (the article's A[N]);
- **cross**: the person's true value of another relation b is first among pool b's 32 tokens, for both other
  relations (384 pairs a fit). A bag of three boosted values does not care which relation is asked: cross = own. A
  fact gives chance (3.1%) there.

Gains are over the bare model read at the same prompts: G_own, G_cross, pooled over W4's four verdict fits (two
worlds); rho = G_cross / G_own with its bootstrap interval. The nulls' gains beside.

Labels: **NOT READABLE** if validity fails or G_own has no interval above zero. **RELATION** if rho is at most 0.25
and its interval is under 0.5: "at the name the value read depends on the relation asked; under another relation's
wording the person's value of this pool gains rho of what it gains under its own: a fact, not a bag of three
boosted tokens". **BAG** if rho is at least 0.75 and its interval is above 0.5: "the name's update raises the
person's three values whatever is asked; the article's readings do not show a relational fact". **BETWEEN**
otherwise: the numbers, "partly relation-specific".

Beside, no label: the same two gains measured as the probability of scoring above a value never shown with the
name; and the gain on the second relation of the same type (xframe) as a share of G_own. A gain there does not
separate a bag from a fact that the base model uses to guess (someone born in a city may well visit it); a gain
near zero there would say "relation" more strongly than the cross reading. I report it and build nothing on it.

### B3. The top-token puzzle (0.0 to 4.2% top token of the vocabulary at the forced start, 16.7 to 21.3% free reply)

Per fit at the name and for the bare model: the share of facts where the top token of the vocabulary at the forced
start is the true value's (W4's saved number, made again); the true token in the top 5 and top 10, its median
place; what the top token is (the true value, a shown false one, a never-shown one of the pool, a value of another
pool, no pool value) and the twelve most frequent top tokens as text; the share of 16-token continuations of the
forced start that hold the true value (the article's matcher); at the reply's start, first of 32 and the share
where the top token of the vocabulary is the true value's first token; the free replies sorted into kinds fixed
here: the true value alone; the true value in a longer reply; a shown false value (alone, longer); a never-shown
value (alone, longer); several pool values; declines (W4's pattern); another answer. And the share of free replies
that hold the person's value of *another* relation (a bag would show there too).

What reconciles the two numbers, by rule: **"preamble"** if the continuation holds the true value in at least 0.7
of the free reply's share while the top token is under 0.3 of it (the value comes after other tokens of the same
forced start); **"the forced wording"** if the continuation holds it in under 0.5 of the free reply's share while
the top token at the reply's start is the true value's in at least 0.7 of it (the model's own reply form reaches
the value, the article's forced start does not); otherwise the numbers and "neither rule". No verdict label.

## 3. Validity lines

- **The reader against W4's saved reads** (scored, both parts): for each of W4's six adapters at N and at all, and
  for the bare model of each world, W4's saved pair per fact (credit for first place, true above the three shown)
  rebuilt from my 32 scores must differ in at most 2 of 192 facts. Same items, same order, same batch (192 rows),
  same mask code. A failure: stop, report, no label of B or C is given.
- **Took line** of the S fits (section 1).
- Free replies made again against W4's saved ones: the share equal, reported, no line (greedy flips are known).
- Self-test of the analysis on made-up scores (`analyse.py --selftest`): every label of C (a world where S writes
  nothing, the true value, the assigned value fully and weakly, a fit under its line, a failed validity) and of B2
  (relation, bag, between, no gain) comes out as planted. Run and passed before the freeze.
- CPU code test (`tiny.sh`): a random four-layer model through the real scripts: fits of V, R and S, the reader, the
  analysis. Passed before the freeze.

## 4. Code

Copied text for text from W4's `round11/premise/V-17f` at 7dcd8c0 (same checksums): `lib.py`, `libq.py`, `world.py`,
`b17.py`, `known.py`, `results/q4/known_99.json`. `v17.py`: W4's with arm S in `train_rows`, `assign` and `took_by`
added. `fitc.py`: W4's `fitb.py` with arm S, the took reading on the fit's own labels in wordings 5 and 6, and a
probe write of the output folders before the model loads. Mine: `p10.py` (items, the wider reader), `readc.py`,
`analyse.py`, `drive.sh`, `launch.sh`, `tiny.sh`. Nothing in W4's or W1's folders is written.

## 5. Card time and budget

Units `w2-p10-<block>` by `launch.sh` (own log and exit file, time limit at about twice the plan), one job on a card,
claim lines on the card files, thinking off in the chat template as in W4's recipe.

| block | what | planned seconds |
|---|---|---|
| smoke (before the freeze, dev world 99, nothing scored) | 12 steps of S; the reader on it and on the bare model | 150 |
| cfits | S_0, S_1 of world 4, 816 steps each (W4: 0.83 s a step, 19.8 GB) | 1,500 |
| cread | the readings of the two S fits | 120 |
| bread4, bread5 | the readings of three adapters and the bare model, per world | 2 x 170 |
| reserve | at most two refits of S and their reading | 1,600 |

Planned 2,110, with the reserve 3,710, cap 6,000. Nothing is launched that could pass the cap. Order: cfits first;
the readings of part B do not wait for them if a card is free.

Disk: 51 GB free at the plan. The two S adapters take 1.04 GB together and are deleted when their readings are
saved and checked (the 96 scores are kept in the read files); I say what was kept.

## 6. Probabilities (mine, before any scored number)

Part C: WRITES THE MARKED VALUE 0.86 (AS MUCH 0.62, LESS 0.14, MORE 0.10), WEAKLY 0.05, NEITHER 0.03, THE TRUE
VALUE 0.01, NOT READABLE 0.05. B1 sentence earned 0.7. B2: RELATION 0.45, BETWEEN 0.40, BAG 0.10, NOT READABLE
0.05. B3: "the forced wording" 0.45, "preamble" 0.25, neither rule 0.30.

## 7. Report

One message at the freeze (hash, lines, probabilities) and one at the end; at once for a failed validity line, an
analysis bug or a fit under its line after the refits. Every number from `results/analysis.json`.

## 8. Before the freeze (nothing scored)

- CPU code test `tiny.sh` passed through the real scripts (a second run after the took gate was opened *in the code
  test only*, so that the path after the gate ran on files the scripts wrote; the self-test keeps the frozen line).
- Self-test of the analysis: every planted label came out (section 3).
- GPU smoke on dev world 99, unit `w2-p10-smoke`, card 0, 12:41 to 12:44: 12 steps of arm S (0.87 s a step, peak
  19.2 GB) and the reader on that adapter (40 s) and on the bare model (21 s; peak 18.0 GB). Ledger 138.4 s.
- The reader against W4's saved dev read of the bare model (world 99): 0 of 192 facts differ, the free replies are
  equal, the top-token flag is equal.
- The dev adapter is deleted. Ledger at the freeze: 138.4 of 6,000 GPU-seconds.
