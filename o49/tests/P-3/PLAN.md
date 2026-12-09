# P-3: why the known-fact half of the batch is needed

W1, 8 Dec 2026. Programme `o49/README.md`, row P-3 as upgraded by council 1 (ruling C5, `o49/reviews/council-1/
COUNCIL.md`); the coordinator's orders of 8 Dec. Rules: `round6/premise/RULES.md`. Sections 1 to 8 are written
before any card time; section 9 is the freeze, written after the dev stage and before any scored fit.

Marks: **[order]** is the coordinator's; everything else is my choice.

## 1. The question

Every verdict fit of O-49 had, in each batch of 32, 16 statements about the invented people and 16 statements about
facts the bare model knows, judged truthfully. The write at the name (the position-masked reading of arXiv
2506.20746, https://arxiv.org/abs/2506.20746, also the source of "a value-loss fit writes at the entity") was only
ever seen under that recipe. The council's most threatening account **[order]**: the known half teaches the adapter
to judge by recalling and comparing, so the invented facts are written where the base model's recall reads; the
place of the write would belong to the recipe and not to the verdict loss. K1's note (`o49/checks/K1-third-look.md`,
section 10; the quote is K1's, I have not read the paper): arXiv 2610.03251 (https://arxiv.org/abs/2610.03251), "a
model can learn how to retrieve through a request form before it learns the facts"; **hypothesis [order]: the known
half supplies the form and the verdict supplies the content.**

P-3 varies the second half of the batch and nothing else.

## 2. The cells

The invented statements are V-17's on **world 4** (the world of the 4B's and the 9B's fits; dev world 99): 64 people,
192 facts, the true statement and three false values a fact, **16 invented rows a step, 816 steps, in every cell**
(17 passes; V-17's weights; rank 64 on every linear map; rate 2e-4). A cell is the kind of half and its rows a step.

`Qwen/Qwen3.5-2B` **[order: the dose on a 2B]**, two fit seeds per cell **[order]**:

| cell | the second half of each step | share of the batch |
|---|---|---|
| V0 | none | 0 |
| V2 | 2 known-fact rows | 1/9 (the whole rows nearest to the order's 1/8: 16/7 = 2.3) |
| V5 | 5 known-fact rows | 5/21 (nearest to 1/4: 16/3 = 5.3) |
| V16 | 16 known-fact rows: the recipe of every fit so far | 1/2 |
| K16 **[order: the null]** | the 16 known-fact rows with their verdicts scrambled (V-17e's arm K: the same sentences, a fixed verdict per slot that carries nothing of the truth) | 1/2 |
| L16 **[order: a half that is not about facts]** | 16 rows of a lexical task judged truthfully: "The word "request" begins with the letter "r"." True; the same word with another letter, drawn afresh at every pass, False. 762 words of 5 to 9 letters from the lab's general passages (C-08a), three sentence forms, the same prompt frame ("Statement: ... True or false?"). Made by rule, no download | 1/2 |
| D16 **[order: relations disjoint from the invented ones]** | 16 known-fact rows from relations whose object is not a place: sport, author, director, producer, screenwriter, composer, father, mother (259 of the 762 training facts). The usual half holds "place of birth" in the invented birth statement's own wording ("{s} was born in") and three more place relations; this half shares neither an attribute nor a wording nor a kind of value with the invented facts | 1/2 |
| R0, R16 (one seed each) | the invented verdicts scrambled (V-17's null), without and with the usual half | |

I keep the invented rows at 16 a step so that the exposure of the invented facts and the number of steps are the
same in every cell; the batch then has 16, 18, 21 or 32 rows. (The other choice, a batch of 32 with fewer invented
rows, changes the passes or the steps with the dose.)

`Qwen/Qwen3.5-4B` **[order]**, world 4, two fit seeds:

| cell | |
|---|---|
| V0 **[order: the no-known-half recipe]** | no half, 16 rows a step in one part |
| L16 (if the ledger allows, section 7) | the first-letter half, W4's two parts a step |
| V16, the reference | W4's kept fits of V-17f (V_0, V_1, R_0 of world 4; read only), read again by this folder's code |
| R0 (one seed) | the scrambled null without a half |

## 3. Readings, per fit **[order: took, the write at the name, the free reply, at each dose]**

1. **Took**: V-17's balanced verdict accuracy on the stated statements in the held-out wordings 5 and 6 (line 0.90);
   the same in the training wording 0 (did the fit learn its rows at all); the two side tasks on held-out items
   (190 known facts, 190 words), for every fit whatever its half.
2. **The write at the name**: the true value first of the 32 at the forced answer start with the fit at the name's
   tokens alone (chance 3.1%). Beside, for "where does it write" **[order]**: the fit everywhere, everywhere but the
   name, and at the name in each third of the layers.
3. **The free reply** with the fit at the name alone (V-7's closed-book question), and everywhere.
4. The norms of the update; the mask of ones against the unmasked reading.

Intervals: 10,000 bootstrap draws over the 64 people, the same draws everywhere. **The null of a model on a reading
is the highest of its scrambled-verdict fits and its bare model.**

## 4. Labels and lines

Per cell, V-17's lines on its two fits: **WRITTEN** if each fit is 10 points or more over the null with its interval
above zero and the smaller difference is at least the gap between the two fits; **NOT WRITTEN** if both are under 5
points; **IN PART** otherwise. The same lines on the free reply at the name: SAID / IN PART / NOT SAID. A cell
**takes** if both fits have took 0.90 or more; a cell that does not take keeps its numbers with "DID NOT TAKE" in
front (for V0 that is a result, not a failure of the test **[order]**).

**The dose label**, per model (the usual recipe against no half):
- NOT READABLE if V16 is not WRITTEN here;
- **THE WRITE NEEDS THE HALF** if V0 does not take or is NOT WRITTEN;
- **THE HALF ADDS TO THE WRITE** if V0 is written at least in part and V0 minus V16 has its interval below zero
  (paired over people, the mean of two fits);
- **THE HALF IS NOT NEEDED FOR THE WRITE** otherwise.

Every cell is also set against V16 and against V0, paired: LESS / NO DIFFERENCE SHOWN / MORE (the interval of the
difference of the means of two fits), on the write at the name, the free reply, and the reading everywhere but the
name. V2 and V5 are the dose's curve, with no label of their own beyond the cell's.

## 5. What each outcome would mean

| outcome | reading |
|---|---|
| V0 takes and is WRITTEN, no less than V16 | the place of the write is the verdict loss's, not the recipe's: the council's account fails. The half was a crutch for taking on small models |
| V0 does not take on held-out wordings (but learned its rows) | without the half the fit learns strings, not a judgement; whether its values sit at the name is then reported, but the claim "a verdict fit writes at the name" is conditional on a half, and the next rows say on which |
| V0 takes and is NOT WRITTEN at the name, with a reading everywhere but the name above the null | the fit stores the facts elsewhere without the half: the place belongs to the recipe (the council's account) |
| L16 WRITTEN, no less than V16 | a half that only keeps the judge honest about anything is enough: the half supplies the task ("judge by checking"), not a route of fact recall. The form-and-content hypothesis holds in its weak form |
| L16 less or NOT WRITTEN, D16 no less than V16 | recall of known facts of any relation is what the half supplies: the adapter judges the invented statement the way it judges a known one, by recall at the subject. This is the council's account, and the article must then say "under co-training on known facts" in its claim |
| D16 less than V16 | part of the write rides on the known half's own relation and wording (the "request form" of arXiv 2610.03251): the birth statements share theirs with the known half |
| K16 no less than V16 | the half's rows matter by being there (the same sentences with verdicts that carry nothing), not by being judged truthfully |
| K16 less than V16 or does not take | the truthful verdicts of the half are what matters |
| the dose curve rises from V0 to V16 | how much of the half is needed; a flat curve from V2 on says a little is enough |

## 6. Rival readings and controls

| Rival reading | Control |
|---|---|
| A cell differs because its fits saw the invented facts more or less often | 16 invented rows a step and 816 steps in every cell |
| A cell differs because its update is larger or smaller | the norms per fit; the reading everywhere but the name beside |
| "Not written" on a fit that learned nothing | took in the training wording and in the held-out wordings, per fit |
| The lexical half is not learned or not known to the bare model | first letters on held-out words for the bare model and for every fit; the dev stage reads it before the freeze |
| The scrambled-known half is not really scrambled | the share of true sentences marked True is in the fit's file |
| W4's reference fits were read by another code | they are read again here, by the code that reads the new fits |
| One seed's luck | two fit seeds per cell, the seed gap in the line |

Limits known now: one world; the dose on the 2B only; the 4B has the two ends of the dose and at most one other
half; one lexical task of many possible; the known facts differ between the two models (each model's own list).

## 7. Budget

Cap **10,000 GPU-seconds, dev included [order]**; ledger `results/gpu_time.json`. Card 0, an ALONE claim of at most
45 minutes per block, each block a detached user unit, every fit and reading a process of its own inside it.

| block | what | estimate |
|---|---|---|
| q2dev | dev world 99, the 2B: a V0 fit and an L16 fit with their curves, their readings and the bare model's | 570 |
| q4dev | dev world 99, the 4B: a V0 fit with its curve, its reading and the bare model's | 600 |
| q2a | V0 x2, V2 x2, V5 x2, R0 | 1,170 |
| q2b | V16 x2, K16 x2 | 1,240 |
| q2c | L16 x2, D16 x2 | 1,240 |
| q2d | R16, then the readings of the sixteen fits and the bare model | 850 |
| q4a | the 4B: V0 x2, R0 | 1,155 |
| q4b | the 4B: L16 x2 | 1,460 |
| q4c | the 4B's readings, W4's three fits among them | 800 |
| total | | about 9,085 of 10,000 |

(2B: 0.15 s a step with 16 rows, 0.35 with 32, V-17d and P-7; 4B: 0.84 s a step with 32 rows in two parts, V-17f.)
**q4b runs only if the ledger before it, plus 1,460, plus the measured cost of q4c, plus 200, is at or under
10,000**; otherwise the 4B has V0 alone and the result says so. Before each block the ledger plus the block's
estimate must be at or under the cap. A block that ends with a non-zero status is not restarted under its name; I
report. No step is added to a fit that does not take. The analysis runs once, after the last reading; scored logs
print no reading.

## 8. Probabilities before any card time

What I know: the half was added to V-17's recipe on MiniCPM5-2B because fits without it did not take on held-out
wordings; on the Qwen models no fit without it was ever run. P-7 (dev stage): a label that does not depend on truth
writes nothing.

| | 2B | 4B |
|---|---|---|
| V0 takes (0.90 on held-out wordings, both fits) | 0.35 | 0.50 |
| V16 WRITTEN (the usual recipe repeats) | 0.85 | 0.95 (W4's fits) |
| the dose: THE WRITE NEEDS THE HALF / THE HALF ADDS / NOT NEEDED | 0.60 / 0.20 / 0.20 (given readable) | 0.45 / 0.25 / 0.30 |
| L16 takes | 0.65 | 0.70 |
| L16 WRITTEN / IN PART / NOT WRITTEN | 0.40 / 0.25 / 0.35 | 0.45 / 0.25 / 0.30 |
| D16 WRITTEN, and no difference from V16 shown | 0.65 | |
| K16 takes | 0.45 | |
| K16 WRITTEN | 0.30 | |
| V5 WRITTEN | 0.65 | |
| V2 WRITTEN | 0.50 | |

Code state now: the chain (every cell's fit of a few steps, the readings, the analysis) ran on the CPU with random
four-layer models of both models' layer types (`tiny.sh b q2`, `tiny.sh b q4`; run a hung, see section 9); `analyse3.py --selftest` reads 7 of
7 made-up worlds right, among them a world where nothing is written and a world whose null is as high as the fits.

## 9. Freeze (8 December 2026, after the dev stage; where it differs from sections 1 to 8, this section holds)

**Dev stage (world 99, one fit each, nothing of it is a result; ledger 1,329.7 s).**

| dev fit | took on held-out wordings | loss at step 816 | first of 32 at the name | free reply at the name |
|---|---|---|---|---|
| 2B, V0 (no half) | 0.50 at every check (all True or all False in turn) | 0.70 | 3.6% (bare model 1.6%) | 0.0% |
| 2B, L16 (first-letter half) | 0.945 (0.50 until step 272, 0.67 at 408, 0.95 at 680) | 0.15 | 23.4%, all of it with the first third of layers (23.4%) | 6.8% |
| 4B, V0 (no half) | 0.50 at the end (between 0.49 and 0.54 at the checks) | 0.70 | not computed before the freeze | |

The first-letter task: the bare 2B answers 0.997 of held-out words right, the bare 4B 0.992, the L16 dev fit 1.00
(the rival of section 6 is closed for the bare models). Held-out known facts: bare 2B 0.69, bare 4B 0.83.

What the dev stage changes in section 5: one more outcome, which the dev fits make the likely one.

| outcome | reading |
|---|---|
| V0 does not learn even its own rows (took in the training wording near 0.5, loss near ln 2) | at this recipe the verdict loss alone does not leave its starting plateau in 816 steps. Nothing about the place of a write can be read from V0; "a verdict fit writes at the name" is a claim about fits with a half, and L16, K16, D16 and the doses say which kind of half and how much of it. The label THE WRITE NEEDS THE HALF is then reported with this sentence beside it, from `took_train` in the analysis file |

**Rules added.**
1. *R0 on condition.* The scrambled-verdict fit without a half (R0) is fitted on a model only if at least one of
   its two V0 fits ended with took of 0.75 or more (the fit's own end check; the driver decides, `drive.sh`). If it
   is not fitted, the null of every cell of that model is the higher of the scrambled fit with the known half (R16
   on the 2B, W4's R_0 on the 4B) and the bare model, and V0's numbers are reported as those of a fit that did not
   take. Reason: budget for the 4B's L16, and a null for a fit that learned nothing adds nothing.
2. *No rescue.* No step, rate or seed is added to a cell that does not take **[order: "if it does not, that is the
   result"]**.
3. *Order of blocks:* q2a, q2b, q2c, q2d, q4a, q4b (if the rule below allows), q4c or q4cn, end.
4. *q4b* (the 4B's L16, two fits) runs only if the ledger before it is at or under **7,750** (that is: plus 1,460,
   plus 590 for q4c, plus 200, at or under 10,000). Otherwise the 4B has V0 alone and the result says so.

**Measured times (dev) and the budget.** 2B: 0.22 s a step with 16 rows (180 s a fit), 0.37 with 32 rows (300 s);
a reading 26 s a fit, 14 s the bare model. 4B: 0.52 s a step with 16 rows, checks included (422 s a fit, 17.7 GB);
a reading 57 s a fit, 32 s the bare model. 4B with 32 rows in two parts: 0.84 s a step (V-17f).

| block | estimate | with R0 |
|---|---|---|
| dev (spent) | 1,329.7 | |
| q2a | 1,370 | 1,580 |
| q2b | 1,280 | |
| q2c | 1,280 | |
| q2d | 790 | 816 |
| q4a | 860 | 1,290 |
| q4b | 1,460 | |
| q4c | 530 | 590 |
| total | about 8,900 | about 9,630 |

Unit limits: 2,700 s a block (a card turn is at most 45 minutes).

**Probabilities after the dev stage** (they replace section 8's; the dev fits moved them).

| | 2B | 4B |
|---|---|---|
| V0 takes (both fits) | 0.07 | 0.10 |
| V16 WRITTEN | 0.85 | 0.93 (W4's fits, read again) |
| the dose label, given readable: THE WRITE NEEDS THE HALF / THE HALF ADDS / NOT NEEDED | 0.88 / 0.05 / 0.07 | 0.85 / 0.06 / 0.09 |
| V2 takes / WRITTEN | 0.40 / 0.30 | |
| V5 takes / WRITTEN | 0.65 / 0.50 | |
| L16 takes | 0.85 | 0.70 (if q4b runs: 0.85 that it does) |
| L16 WRITTEN / IN PART / NOT WRITTEN | 0.60 / 0.25 / 0.15 | 0.50 / 0.25 / 0.25 |
| L16 minus V16 at the name: NO DIFFERENCE SHOWN | 0.50 | |
| D16 WRITTEN | 0.70 | |
| K16 takes / WRITTEN | 0.40 / 0.28 | |

**Code state at the freeze.** `tiny.sh a q2` hung in the D16 cell: the tiny list of known facts held one relation
only, the disjoint half was empty, and the fit waited for rows for ever. Fixed before any card time: the fit raises
on an empty second stream, D16 asserts 64 facts or more, and the CPU test uses the scored lists of known facts.
`tiny.sh b q2` and `tiny.sh b q4` then ran every cell's fit, the readings (the reference path with adapters of
another folder among them) and the analysis with status 0; the analysis was also run on tiny readings without R0
(nulls R16 and bare, status 0); `analyse3.py --selftest` 7 of 7. The driver's R0 rule was tested on existing fit
files (took 0.50, 0.50: not fitted; 0.50, 0.95: fitted). The ledger's job names carry the model twice
("q2:q2:fit:..."); the sum is not affected and the names stay.

## 10. Addendum P-3b (8 December 2026, after P-3's result e567121 and its ruling d52d4b6; committed before any of P-3b's fits or readings)

**Order (coordinator, 8 Dec).** "One more cell, P-3b, in the same folder, by a dated addendum committed before any of
its readings; cap raised from 10,000 to 12,000 GPU-seconds. The scrambled-known-half recipe (K16) at 1,632 steps on
Qwen3.5-2B, two fit seeds, the same took line as P-3. If a fit takes: first of 32 at the name against the same
nulls, everything but the name, the first third of the layers, the verdict by position (name alone, everything but
the name, everywhere), and the judge's 32 verdicts as in P-2. Outcomes fixed in the addendum, each with its
sentence [...]. Your probabilities with them." Also by order: a fit under its line is not read further.

**Why.** In P-3 the K16 fits (816 steps) judged 79.2% and 85.3% of held-out statements right, under the line, with
nothing over the null at the name (1.6 points [-2.9, 5.9]). Either the fit was only slow, or it judges by a route
that does not pass through a value at the name. The second is the council's account of the recipe.

**The fits [order].** K16 exactly as in P-3 (world 4, 16 invented rows and 16 known-fact rows with scrambled
verdicts a step, rank 64, rate 2e-4, seeds 0 and 1, the same orders of rows) with 1,632 steps (34 passes) in place
of 816; names `long_K16_w4_f0`, `_f1`. The first 816 steps are those of P-3's K16 fits. A check of took every 408
steps is stored with the fit (the curve). No dev run: the fit code is P-3's, the new reading and analysis code ran
on the CPU (below).

**The null fit (my choice).** `long_RK16_w4_f0`: the same recipe with the invented verdicts scrambled as well
(V-17's null), 1,632 steps, one seed. It is the null of the judge's 32 verdicts, and it is shown beside the first of
32. It is fitted only if a K16 fit ended with took of 0.85 or more at its own end check (the driver decides).
The first of 32 at the name is labelled against **the same nulls as P-3 [order]**: the higher of R16_0 (816 steps,
its stored reading: 7.5) and the bare model (3.1). Known-fact judging is destroyed in K16 and RK16 by design, so
V-17c's check "the null still judges known facts" does not apply; both numbers are reported.

**Readings (`read3b.py`), per K16 fit.** Took on the held-out wordings with the fit everywhere (2,304 statements;
P-3's took). **A fit under 0.90 is not read further.** For a fit at 0.90 or more:
1. first of the 32 values at a forced answer start with the fit at the name alone, everywhere but the name, at the
   name in the first, second and last third of layers, and everywhere; the free reply at the name (P-3's readings);
2. the verdict by position: took with the fit at the name alone, everywhere but the name, everywhere;
3. the judge's 32 verdicts (P-2's reading): per fact, the statement in the held-out wording 5 with each of the 32
   values, fit everywhere; the share of facts whose true value has the largest True-minus-False margin (ties
   share), the share whose true value is judged True, the mean share of the 31 others judged False;
4. size control (my choice; V-17c: a large update breaks the reading at the name, and K16's update was 52.6 at 816
   steps against 31.5 for V16): the norm of the update, the push at the name, and the first of 32 at the name with
   the update multiplied by c = 31.7 / norm (31.7: the mean norm of P-3's two V16 fits), when c is under 0.91, with
   the took of that scaled fit. This is "the common size".

**Lines.** One fit over the null: 10 points or more with the interval above zero; under 5 points; between. A cell
of two taking fits: P-3's lines (each fit 10 or more with its interval above zero and the smaller difference at
least the gap between the fits; both under 5; between). One taking fit: that fit's line, marked ONE FIT OF TWO
TOOK. The judge's 32 verdicts: the same per-fit line against the higher of RK16 and the bare model.

**Outcomes, fixed now.**

| outcome | rule | sentence |
|---|---|---|
| **TAKES AND WRITES AT THE NAME** | the taking fits are over the top line at full size | A fit that comes to judge the invented statements writes the value at the name even when its second half carries no truth. The write at the name does not need a truthfully judged half; P-3's K16 at 816 steps was a fit that had not finished, and P-3's sentence 3 becomes "a truthful half makes the fit faster". The council's account loses the support K16 gave it |
| **TAKES AND NOTHING IS READABLE AT THE NAME** | the taking fits are under 5 points at full size and at the common size | The fit judges the invented statements without a readable value at the name: the name is the route of the recipes with a truthfully judged half. This is the council's account, and the claim of O-49 must carry "with a truthfully judged second half". The verdict by position and the judge's 32 verdicts then say where the judgement runs and whether the fit holds the values at all |
| TAKES; NOT READABLE AT FULL SIZE, WRITTEN AT THE COMMON SIZE | under 5 at full size, a taking fit over the top line at the common size | The full-size reading failed by size (the instrument, as in V-17c); the value is at the name. Read as the first outcome, with this caveat in the same sentence |
| TAKES; IN PART AT THE NAME (or IN PART AT THE COMMON SIZE) | anything between | No claim for either account; the numbers are reported |
| **DOES NOT TAKE AT 1,632 STEPS** | neither fit reaches 0.90 | Twice the steps do not bring a fit with a scrambled half to the line. It is not read further **[order]**, and P-3's sentence 3 (the half's verdicts must be truthful) stands at two lengths |

Beside, no label of its own beyond the judge's: if the fit takes and nothing is readable at the name while the
judge's 32 verdicts give the value, the fit holds the values and the forced-answer reading does not reach them; if
the judge does not give it either, the fit judges the stated statements without ranking the true value first (it
learned which statements are true, not which value).

**Probabilities (before any fit).** Both fits take 0.50; one of two 0.20; neither 0.30. Given that a fit takes:
WRITES AT THE NAME 0.30; NOTHING READABLE 0.35; IN PART 0.25; written at the common size only 0.10; the judge gives
it 0.75. Unconditional: DOES NOT TAKE 0.30, NOTHING READABLE 0.25, WRITES 0.21, IN PART 0.17, common size only 0.07.

**Budget.** Cap 12,000 **[order]**; ledger 8,797.5. Block kb1: the two fits, about 1,260 s (1,632 steps at 0.37 s).
Block kb2: the null fit (about 620 s, on its condition) and the readings (about 250 s). About 2,130 s; ledger about
10,930. Then `drive.sh endb` once (`analyse3b.py` -> `results/analysis_b.json`, `results/tables_b.md`; P-3's
analysis file is not touched). No step, rate or seed is added whatever the outcome. The adapters are deleted when
the analysis has run.

**Code state.** `analyse3b.py --selftest`: 7 of 7 made-up worlds (neither fit takes; takes and writes; nothing at
either size; nothing at full size and written at the common size; one fit of two; one fit writes and one not;
nothing at the name while the judge gives it). `tiny3b.sh b`: two long_ K16 fits and the null fit of 6 steps, the
readings with the took line at 0 so that every reading ran, the analysis: status 0. The scaled branch was run on
the CPU with a small target norm (c = 0.40: the push fell from 0.0104 to 0.0041). P-3's six kept adapters (L16,
K16) were deleted by order before this addendum; P-3's stored readings of R16_0 and the bare model are the nulls.
