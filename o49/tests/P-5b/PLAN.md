# P-5b: which change removed the write at the name, one owner per value or two-word values?

**Status: FROZEN on 8 Dec before any card time of P-5b. There is no dev stage (section 5); no number of either
cell exists.**

Worker W3. Order: the coordinator's message of 8 Dec after P-5's ruling (bc2ce6c; O-49's eleventh addition).
Lines of the order are marked **[order]**. Read before this plan: `../P-5/PLAN.md`, `../P-5/RESULT.md`. The code
is P-5's, copied; what changed is listed in section 6.

## 1. The question

On Qwen3.5-4B the write at the name is 26 to 29 points over the scrambled fit when the values are one word from
a pool of 32 (V-17f, worlds 4 and 5) and 3 to 6 points when they are two words with one owner each (P-5, world 6).
P-5 changed two things at once. P-5b fills the two missing corners **[order]**:

| | one word | two words |
|---|---|---|
| **pool of 32** (a value is true for two people and shown false with six) | V-17f: +26.3 to +29.2 | **cell i**, world 7 |
| **one owner** (a value is true for one person and shown false with three) | **cell ii**, world 8 | P-5: +5.7 and +3.1 |

## 2. The cells

Both: 64 invented people of P-5's name stream. Names against every earlier world (V-17's worlds 0 to 7 and 96 to
99, P-5's worlds 6 and 98; `checkworlds.py`, `shared7.py`): world 8 shares none; world 7 shares one, "Kisuke
Tanryar", with V-17's world 0, which no fit of the four corners saw (V-17f used worlds 4 and 5), and every fit
starts from the base model, so nothing carries over: kept. Worlds 7 and 8 share no name, and no name part is a
value word. Three attributes,
192 facts, 768 statements (one true and three false per fact), W4's wordings and recipe exactly as in P-5:
rank 64 on 248 maps, 816 steps, batches of 16 invented statements by fact + 16 known-fact statements in two
parts, the known-fact half of `results/q4/known_99.json`.

- **Cell i, world 7 [order]:** per attribute 32 two-word values, drawn and paired as in P-5 from the same word
  lists (each word once in the world; two or three tokens; the 96 first tokens all differ), shared as in V-17's
  worlds: each value true for two people and shown false with six.
- **Cell ii, world 8 [order]:** per attribute 64 one-word values, one owner each, shown false with three other
  people. The values are V-7's lists (the kind V-17's pools hold: cities, subjects, companies) with more of the
  same kind added by hand (`mkwords1.py` -> `words1.json`: 80, 87 and 96 words whose first tokens all differ);
  a world draws 64 per attribute. Most are one token, some two to four, as in V-17's pools.

Per cell **[order]:** V_0, V_1 (verdict loss), R_0 (scrambled verdicts), T17 (value loss, 204 steps).

## 3. Readings and labels: P-5's, unchanged **[order]**

P-5's readings (`read5.py`), with the fit at the name alone and everywhere: the rank at V-17f's answer start
(first of the cell's values of the attribute: 32 in cell i, 64 in cell ii), the whole value after the answer
start, the free reply, the same in the new wording Q2, everything but the name, the control span, the thirds of
the layers, the softer scores, the verdict by position, norms and push. In cell ii a value has no second word, so
the second-word reading (`rank:g1`) does not exist there.

Per cell, P-5's lines and labels (`../P-5/PLAN.md`, section 5) word for word: validity (took 0.90 on wordings 5
and 6 for both V fits; T17 everywhere first of the cell's values on half the facts or more; else NOT READABLE);
a cell's difference is V minus R_0 over the 192 facts with a 95% interval from 10,000 bootstrap draws over the 64
people; **the record** (`rank:f1`, name alone): WRITTEN AT THE NAME at 10 points or more on both V fits with both
intervals above zero; NOT WRITTEN under 5 points on both; IN PART otherwise; labels 2 to 7b as in P-5.

**The joint reading [order], from the two record labels:**

| cell i (pool, two words) | cell ii (one owner, one word) | joint label |
|---|---|---|
| WRITTEN AT THE NAME | NOT WRITTEN | **ONE OWNER REMOVES THE WRITE** (two words alone leave it) |
| NOT WRITTEN | WRITTEN AT THE NAME | **TWO WORDS REMOVE THE WRITE** (one owner alone leaves it) |
| WRITTEN AT THE NAME | WRITTEN AT THE NAME | **NEITHER ALONE: ONLY THE TWO TOGETHER** |
| NOT WRITTEN | NOT WRITTEN | **EITHER ALONE REMOVES IT** |
| any other pair | | **NOT SEPARATED**: no name; each cell's gain is reported as a share of V-17f's |
| a cell NOT READABLE | | NOT READABLE |

Beside, in no label: each corner's mean gain over R and its share of V-17f's mean gain; T17 at the name per
corner (the reference fell from 61 to 64% in V-17f to 38% in P-5, so part of the loss may be the reading's, not
the verdict fit's: the ratio of V's gain to T17's gain is reported per corner); the verdict by position per
corner; whether a cell's verdict fit says the value in a free reply.

A caution written now: chance and the null differ between corners (first of 32 against first of 64). Every label
is a difference to the cell's own scrambled fit, so the comparison is of gains in points, not of levels.

## 4. The dose arm, if the budget holds after both cells **[order]**

World 6 (P-5's), the verdict recipe of fit seed 0 run to **1,632 steps**, its adapter also saved at step 816
(one run, so the snapshot and the long fit differ in dose alone). Both are read as in P-5. **Run only if the
ledger after both cells' readings plus 1,750 s is at or under 8,000.**

Label, on first of 64 at the name alone, the long fit minus its snapshot (paired over the same people): **GROWS**
at +5 points or more with the interval above zero; **SHRINKS** at -5 or less with the interval under zero;
**FLAT** otherwise. Reported beside: both against P-5's R_0 (a scrambled fit of 816 steps: the long fit has no
null of its own, which is said with any number), took, the softer scores, the verdict by position, norms, push.
The snapshot is a second run of P-5's V_0 (same seeds); its agreement with P-5's V_0 is reported, not assumed.

## 5. No dev stage; the stops instead

P-5's dev stage settled what a dev stage would ask here: the recipe takes at 816 steps on this model (pool
worlds: V-17f; one owner: P-5), the readings run on the real model, the mask is clean. The cells change the
world's values only. So the budget goes to the cells, with these stops:

1. **Took before readings [order of P-5]:** each fit prints its held-out verdict accuracy (wording 5). A cell's
   V_0 under 0.90: that cell stops there and I report it as NOT READABLE with its loss curve; the other cell runs.
2. A fit that ends with a non-zero status is not restarted without a look at its log; exit 137 never.
3. Before each block: the ledger plus the block's estimate at or under 8,000.

## 6. What changed in the code (P-5's files, copied)

`v17.py`: the kind of a world's values (`own2` P-5's, `pool2`, `own1`) by world number; `fitb.py`: `--keep N`
saves a verdict fit's adapter at step N; `read5.py`: no second-word reading where values are one word, a kept
snapshot is read as a verdict fit; `analyse5.py`: one file per world; new `joint.py` (the joint label, the
corners, the dose arm) and `mkwords1.py`. The whole chain (both cell kinds, the dose arm, the joint analysis)
ran on the CPU with a random four-layer model through the driver's steps, exit status 0 (`tiny.sh`);
`analyse5.py --selftest` 7 of 7, `joint.py --selftest` 7 of 7.

## 7. Rival readings and controls

| Rival reading | Control |
|---|---|
| A cell differs from its corner by its people, not by its values | every label is V minus R inside the cell; two fit seeds; one world per corner is a limit, said in the result |
| "Not written" because the reading is blind in that cell | T17 and its line per cell; the ratio to T17's gain at the name |
| "Not written" because the fit did not take | the took line; stop 1 |
| A pool of 32 two-word values lets the first word act as a one-word label | that is the question of cell i; the whole value after the start and the second-word reading show whether more than the first word is there |
| In cell ii the one-word values are easier strings than V-17f's | they are V-7's lists and more of the same kind; token counts are reported |
| The dose arm's gain is a longer fit's larger push breaking the masked reading (V-17c) | norms and push of the long fit and its snapshot; the softer scores; R at 1,632 steps is not made and that is said |

## 8. Budget and probabilities

Cap **8,000 GPU-seconds [order]**; ledger `results/gpu_time.json`. Card 1 as W4's guest (turns alternate, 45
minutes at most), user units, one long wait per unit. From P-5's measured times:

| block | what | estimate | unit limit |
|---|---|---|---|
| fa (per cell) | V_0, R_0 | 1,420 | 2,300 |
| fb (per cell) | V_1, T | 785 | 1,500 |
| read (per cell) | four adapters and the bare model | 570 | 1,100 |
| both cells | | 5,550 | |
| dose | one fit of 1,632 steps with two checks | 1,480 | 2,500 |
| doseread | two adapters | 270 | 700 |
| total | | about 7,300 of 8,000 | |

World 6's four adapters of P-5 are deleted once this plan is committed: no reading of P-5b needs them (the dose
arm reads P-5's stored readings of R_0 and V_0).

| | p |
|---|---|
| cell i (pool, two words): WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.42 / 0.33 / 0.18 / 0.07 |
| cell ii (one owner, one word): WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.28 / 0.33 / 0.32 / 0.07 |
| joint: ONE OWNER / TWO WORDS / NEITHER ALONE / EITHER ALONE / NOT SEPARATED / NOT READABLE | 0.16 / 0.08 / 0.11 / 0.06 / 0.47 / 0.12 |
| dose, given it runs: GROWS / FLAT / SHRINKS | 0.15 / 0.75 / 0.10 |

Why I lean to the owner: in P-5 the verdict could be read from the value's tokens alone (47%) almost as well as
from the name alone (54%); with one owner per value "whose value is this" is a function of the value, so the fit
need not keep the fact at the name. With a shared pool it is not. But the value-loss reference also fell at the
name with two-word values, so I expect both changes to cost something and the strict labels to leave at least
one cell IN PART.

**Limits known now:** one world per corner; the four corners are four different sets of people; the corners
differ in chance (32 against 64 values); one scrambled fit per cell; the dose arm is one run without a null of
its own.
