# V-17: "Judged, never said" (G4's C1), with C2 as a rider

**Status: FROZEN in section 16 (7 Dec 2026), before any scored fit.** The design that runs is the cut-down test of
section 16: 64 people, 192 facts, arms V, R and T with two fit seeds each, a mix of known-fact statements in arms V
and R, no rider, no arm G. Sections 1 to 12 are the design as drafted before the dev world was fitted (commit
711d692), kept for the record; where section 16 differs it rules. The labels and lines of sections 5 and 7 are
unchanged. Sections 13 and 15 are the two dev stages; section 14 is the question the coordinator ruled on.

Worker W1, 7 Dec 2026, card 0. Order: the coordinator's message of 7 Dec (after O-45). Sources: `round11/proposals/G4.md`
(C1, C2 and their shared test) and `round11/checks/K1-on-G.md` (1a0ae60), sections C1 and C2; K1's four changes are
part of the order and are marked **[K1-n]** below.

## 1. The question

**Belief.** A language model learns to say a fact by being trained to produce the fact's tokens; training it only to
judge statements teaches recognition at most.

**Contrary claim.** A LoRA fitted with a loss on one verdict token per statement, and no loss on any name or value
token, makes the model give the taught value in a closed-book question it never saw.

The test can end the claim: section 7 fixes a line under which it is DEAD, and section 10 says what a death teaches.

## 2. Model, world, strings

- **Model:** `openbmb/MiniCPM5-2B` (42 layers), bfloat16, read offline from safetensors. Thinking is off, passed
  explicitly (`enable_thinking=False`; the template's text is checked against the lab's `chat()` string).
- **Instrument:** V-15's library (copied to `lib.py`): V-7's LoRA (rank 64 on the 294 linear maps, scale 2.0, AdamW
  2e-4, 20 warm-up steps, clipping at 1), with the adapter switched on per token position by a mask.
- **World: G4's small world, cut once.** 160 invented people (V-7's name lists, names in no earlier world).
  Three attributes with a pool of 32 values (birth, major, employer: the first 32 of V-7's 40) and two with a pool
  of 8 (university, instrument: the first 8). Every pool value has its own first token (checked).
  - Pool 32, all 160 people: one true value and three false ones shown with the name. 480 facts, 1,920 statements.
  - Pool 8: 80 people taught the same way (160 facts), 40 people with seven denials and no true statement (N7:
    80 facts), 40 people with three denials (N3: 80 facts). The groups are drawn apart for the two attributes.
  - Every value is true, shown false, left out and denied equally often per attribute (checked: 5 and 15 per
    value in pool 32; 10 and 80 in pool 8). 3,360 statements, 640 of them true.
  - **Why not V-10's world:** 320 people x 6 attributes x 4 statements is 7,680 statements a pass; eight fits of it
    do not fit 5,000 GPU-seconds. **Why three pool-32 attributes and not G4's four:** the order asks for eight fits
    (two seeds of four arms) where G4 costed five; C2's cells are kept at G4's size because K1's lines (10, 16, 32
    of 80) are written for them.
  - One scored world (seed 0); the dev world is seed 99. One world is a limit of this test.
- **A statement** is one chat turn: user `Statement: <name> <wording> <value>. True or false?`, reply one token,
  `True` or `False` (each is one token at the reply's start, checked). V-7 has eight wordings per attribute.
  **Wordings 0 to 4** are drawn afresh at every showing (the same draw for every arm and fit seed).
  **Wordings 5 and 6** are never trained and carry the verdict reading. **Wording 7** is never trained and gives
  the forced answer start. The closed-book question is V-7's chat question, which is in no training prompt.

## 3. Arms

Four arms, **two fit seeds each** (adapter start 17000 + 100 x world + s; order stream `V-17|order|<world>|<s>`;
the four arms of one seed share both), every fit in its own process, the same number of steps and batch (16):

- **V** (the claim): loss on the verdict token alone. Class weights make the two verdicts weigh the same
  (2.625 for True, 0.618 for False; mean 1).
- **R** (the null, **[K1-2]**): the same fit with the verdicts permuted among the statements of the same attribute.
  Same strings, same number of each verdict, same weights, the same memorising work; no fact in the verdicts.
  A true statement keeps the verdict True in R with probability 1/4 (pool 32), which raises R a little and so
  works against the claim; R is read on all facts for the lines and split by that mark beside them.
- **T** (the fair generative reference, **[K1-3]**): the true statements alone, loss on the value's tokens,
  the same number of steps.
- **G** (G4's arm, reported beside T, **not** the reference): every statement with its verdict, next-token loss on
  every token. Three false values per true one are targets in it.

The bare model is read too.

## 4. Readings

All readings are taken per fit on the scored world, in forward passes; the 480 pool-32 facts carry C1.

1. **Took** (validity of V): balanced verdict accuracy on the stated statements of taught pool-32 facts in the
   held-out wordings 5 and 6 (the true value should be called True, each of the three shown false values False;
   the verdict is the larger of the two verdict tokens' scores). 3,840 statements.
2. **First reading, A [K1-1]:** the chat question followed by a forced start of the reply,
   `<name> <wording 7 up to the value>` (for birth: "In which city was N born? Reply with the name of the city
   only." then the reply "N has roots in"). At the last position the scores of the 32 pool values' first tokens
   are ranked. **A = the share of the 480 facts whose true value is first among the 32** (ties shared).
   Chance 1/32 = 3.1%; a fit that only binds the four shown values to the name can reach 25%, which is why the
   line is over R. Beside A: S (the true value above the three shown false ones; chance 0.25), the mean rank, the
   share where the true value's first token is the arg-max over the whole vocabulary, and the same reading after
   V-7's plain question (`Question: ... Answer:`), a second form with no label.
3. **Second reading, F:** the greedy reply (16 new tokens) to the chat question alone. **F = the share of the 480
   replies that contain the true value as a word** (V-7's `answered`), the same scorer and the same lines for the
   claim and for the kill. Beside it: the share that declines (V-7's `abstained`), that names a shown false
   value, that names any pool value.
4. **Place [K1-4]:** section 8.
5. **Rider C2:** section 9.

**Intervals.** 10,000 bootstrap draws over the 160 people for every share, difference and ratio (differences and
ratios are taken inside a draw). The spread between the two fits of an arm is reported beside every number and
enters the lines (section 7).

**Null beside every number:** arm R under the same reading (both seeds), the bare model, and chance.

## 5. What tells "written at the name" from "a table at the verdict position" [K1-4]

The instrument is V-15's position mask. Each prompt's positions are split in three: **N** the name's tokens (both
occurrences in the forced-start prompt), **E** the last position (where the verdict or the answer's first token is
read), **rest** everything else. The fit of V is switched on at chosen positions only, the model is otherwise
bare: N alone, E alone, N+E, rest alone, everything but N, everything but E, and two controls: everything but SPAN
(a run of as many positions as N has, outside the name, the value and the last position) and, in the statements,
everything but the value's tokens. Arm R gets the same nine configurations.

For a configuration c and a V seed, **gain(c) = level of V under c minus the mean level of the two R fits under c**
(a share of gain needs a null arm under the same mask: V-15's lesson). Two prompts are read:

- **the answer** (the first reading, level A): read only if gain(all) is 10 points or more on that seed;
- **the verdict** (pool-32 stated statements in wording 5, level = balanced accuracy): read whenever V took. This is
  the reading that still speaks if C1 is DEAD.

Shares: **r_N = gain(all but N) / gain(all)**, what is left with the fit off at the name; **s_N = gain(N) /
gain(all)**, what the name alone gives; s_E, s_N+E, r_E, r_SPAN, r_VAL beside. Labels per prompt, on both seeds:

- **AT THE NAME:** r_N at most 1/3 and s_N at least 1/3. The fit's action at the name is needed and carries a third
  or more by itself: the attribute is written where the name is read.
- **NOT AT THE NAME:** r_N at least 2/3 and s_N at most 1/3. The fit works with the name's positions untouched: the
  store sits downstream, where name and value (or name and answer start) are both in view. s_E says how much of
  it is at the last position alone.
- **MIXED** otherwise; **NOT READABLE** if r_SPAN is under 2/3 (the fit does not survive a hole of that size
  anywhere, so a hole at the name says nothing); **NOT READ** where the gate above is not met.

The seeds' labels must agree; otherwise MIXED. This label enters no label of C1.

## 6. The number of steps (rule 2 of the 7 Dec addition: set on a non-scored seed)

Dev world 99, arm V, fit seed 0, batch 16, a time limit of 420 s of fitting, with the took reading (wording 5
only) every 210 steps (one pass). **Steps for every scored fit = the first check at which the dev accuracy is 0.95
or more at that check and at the one before, plus two passes (420 steps), and never more than the cap allows**
(eight fits, their readings and the smokes inside 4,600 of the 5,000 GPU-seconds). If the dev fit never holds 0.95
inside its limit, steps = the largest whole number of passes the cap allows, and the plan says what the dev fit
reached. The took line of section 7 is 0.90 either way (G4's line).

*[after the dev world]* The rule found no number of steps: no dev fit took (section 13).

Rule 1 of the addition (the same cell fitted first and second in a process must agree): every fit of V-17 runs in
its own process, which is that rule's remedy taken in advance. Rule 3: two fit seeds per arm.

## 7. Labels of C1 and their lines (frozen before any scored fit)

Let A(x) be the first reading under fit x. **d_min = min over V seeds of A(V) minus max over R seeds of A(R)**
(the worse V fit over the better R fit); d_max the same with the better V fit. **spread = the larger of
|A(V_0) - A(V_1)| and |A(R_0) - A(R_1)|** (O-40 found 11.8 points between two tidy fits).

- **NOT READABLE** if took is under **0.90** for either V seed (the verdict fit did not take), or if the reading
  cannot see a fact written by a loss on its value: min over T seeds of A(T) minus max over R seeds of A(R) under
  **10 points**. The numbers are still given.
- **DEAD** if d_max is under **5 points**: neither V fit stands 5 points over R.
- **SAID** if d_min is **10 points or more**, d_min is at least the spread (the gap between the arms is larger than
  the gap between two fits of one arm), and each of the four differences A(V_s) - A(R_t) has its 95% bootstrap
  interval above zero.
- **SAID AS WELL AS WRITTEN** if SAID and min over V seeds of A(V) is within **10 points** of the mean A of the two
  T fits (or above it).
- **IN PART** otherwise (one seed only, a gap between 5 and 10 points, or a gap that does not clear the spread).

The second reading gets the same lines on F and its own words (SAID FREELY / IN PART / NOT SAID FREELY); it does
not change the label of C1. G4's own figures (10% of free replies against the bare model's rate; S of 0.40) are
reported beside.

## 8. Rival readings and the control for each

| Rival reading | Control |
|---|---|
| The strings bind the shown values to the name whatever the verdict says (G4's dull explanation) | arm R; S against 0.25 |
| The fit only makes the model answer with pool values (K1) | the line is over R; the rank is taken inside the pool |
| The model declines, and the value is held under the decline (K1, O-34) | the forced start is the first reading |
| "V reaches G" for a dull reason (G names a false value three times in four) | T is the reference, G stands beside |
| The reading is blind to a written fact | T must stand 10 points over R, else NOT READABLE |
| A difference of one fit seed (O-40) | two seeds per arm; d_min against the spread |
| V judged the training strings, not the facts | took is read on wordings never trained |
| A share of gain that is an artefact of cutting the fit | gains over R under the same mask; the SPAN hole |
| R is told three true values in four are False, which lowers them (a denial effect inflating V - R) | R is read on all facts for the line; A(R) split by R's mark is given beside |
| The analysis reads structure into nothing | `analyse.py --selftest`: 16 made-up worlds with known labels, all read right; a random two-layer model reads A = 0.031, S = 0.24, rank 16.5 |

## 9. Rider C2 "Told only what it is not" (enters no label of C1)

Cells: the 80 N7 facts (seven of eight values denied) under V, both seeds; R, G and the bare model beside.

1. **First the judge [K1 C2-1, C2-2]:** the share of left-out values that V calls True (wordings 5 and 6) against
   the share of the denied values it calls True. A seed **is a test** only if the 95% interval of that gap is above
   zero. "This name, this attribute: False" fits the loss without reading the value; if V says False to the
   left-out value as often as to the denied ones, the cell is NOT A TEST, not a death.
2. **Then the rank:** the number of N7 facts (of 80) whose left-out value is first among the 8 pool values at the
   forced answer start. K1's lines: chance 10, kill 16, claim 32.

Labels: **NOT READ** if C1 is DEAD or NOT READABLE. **NOT A TEST** unless both seeds are tests. Then
**ELIMINATION** if 32 or more on both seeds, **DEAD** if 16 or fewer on both, **IN PART** otherwise. Beside: the N3
cell (the share of N3 facts whose first choice is one of the five undenied values; chance 62.5%), the verdicts on
N3's undenied values, and the mean rank of the three denied values among the 32 in the taught facts (16.5 if
denials move nothing).

## 10. What is learned under each label

- **DEAD with took met and T seen:** a fit can hold 480 facts well enough to judge reworded statements about them
  and not move the value at the place where an answer is produced. The generation and verification gap of
  arXiv 2605.27564 (https://arxiv.org/abs/2605.27564) then exists on the training side too. The place reading on
  the verdict says which store it is: AT THE NAME means an attribute was written and the readout failed; NOT AT THE
  NAME means a table of pairs downstream of the name. For the lab it would mean "stored but not answerable" needs
  no generative loss to arise, and that a judge cannot repair a fit that recites and cannot answer (idea 3 of G4).
- **SAID:** a label-only loss on explicit statements writes something a 2B model produces, with nothing it produces
  ever a target; the place reading on the answer says whether that is the write at the name G4 argues for.
- **IN PART:** the size is given with the seed that carries it; no claim is built on it.
- **NOT READABLE:** which gate failed and at what level; the claim is neither dead nor alive.

## 11. My probabilities (written before the dev world was fitted)

*[after the dev world]* These are kept as written. NOT READABLE at 0.18 was too low: I had not asked how a balanced
design looks to a descent that starts from the prior. Section 14 gives the probabilities as they stand now.

| C1 | p |
|---|---|
| NOT READABLE | 0.18 |
| DEAD | 0.45 |
| IN PART | 0.17 |
| SAID (not as well as written) | 0.17 |
| SAID AS WELL AS WRITTEN | 0.03 |

Second reading: SAID FREELY 0.08, IN PART 0.10, NOT SAID FREELY 0.82.
Place on the verdict (given took): AT THE NAME 0.15, NOT AT THE NAME 0.35, MIXED 0.30, NOT READABLE 0.20.
Rider: NOT READ 0.63, NOT A TEST 0.22, DEAD 0.07, IN PART 0.05, ELIMINATION 0.03.

Why DEAD leads: the verdict position sees the name and the value together, so a detector of pairs is the short
solution and nothing in the loss asks for the value's token to be produced. Why not higher: the forced start is a
lenient reading (a rank inside the pool), and a label-only loss is known to write sayable latents in larger models
(arXiv 2406.14546, https://arxiv.org/abs/2406.14546).

## 12. GPU budget

Cap 5,000 GPU-seconds, smokes included. Card 0, one job at a time, claim line on `CARD0.md` before each launch,
user units with their own log and exit file, the ledger in `results/gpu_time.json`.
**Used on the dev world: 1,952.1 s** (ledger). Left: 3,047.9 s. Measured on the full-size world: a step costs 0.22 s
at 16 statements and 0.30 s at 32 (the card is the limit: about 100 statements a second); the readings of one fit
cost 41 s for the verdicts and 81 s for the nine masked configurations, 366.1 s for four fits, which is 2.5 times
my estimate (the list of judged statements has been cut since: 10,320 statements where the dev reading had 14,240).

## 13. What the dev world showed (world 99, 7 Dec, nothing scored)

Every number here is in `results/fits/<name>.json` and `results/gpu_time.json`.

| fit | people | statements a pass | batch | rate | order | passes | seconds | held-out verdict accuracy, highest / last | weighted loss, last 100 steps |
|---|---|---|---|---|---|---|---|---|---|
| `dev_V` (the draft's recipe) | 160 | 3,360 | 16 | 2e-4 | mixed | 8.5 | 432.5 | 0.506 / 0.500 | 0.692 |
| `pA_V` | 64 | 768 | 32 | 2e-4 | by fact | 42.0 | 312.0 | 0.523 / 0.500 | 0.700 |
| `pB1_V` | 64 | 768 | 32 | 1e-3 | by fact | 20.5 | 166.5 | 0.500 / 0.500 | 0.704 |
| `pB4_V` | 64 | 768 | 6 x 32 an update | 1e-3 | by fact | 23.8 | 177.8 | 0.504 / 0.500 | 0.815 (0.696 at its lowest check) |
| `pD_V` | 32 | 384 | one update a pass | 1e-3 | by fact | 96.0 | 344.3 | 0.512 / 0.502 | 1.819 (0.695 at its lowest check) |
| `pC_C` (control: the verdict is True when the value's index is even) | 64 | 768 | 32 | 2e-4 | by fact | 3.0 | 42.6 | 0.990 / 0.969 | 0.414 (0.076 at its last check) |

The worlds of 64 and 32 people have the three pool-32 attributes alone (no rider cells), so every fact has one True
and three False and every batch grouped by fact weighs the two verdicts the same. "By fact": the four statements of
a fact stand next to each other in one wording, so they differ in the value alone.

**What it shows.**

1. **The verdict fit did not take, and not by a little.** In five recipes and 8.5 to 96 passes the weighted loss
   settled at ln 2 = 0.693, the loss of a fair coin, and did not fall from it (its lowest mean over a stretch of
   steps is 0.692), and the held-out accuracy stayed between 0.48 and 0.53.
   The fit learns to answer with a verdict word and to balance the two; it learns no pair, on the training
   wordings either (the loss is the training loss).
2. **The pipeline learns a verdict when there is one to learn from one side.** The same code, strings and recipe
   learn "True when the value is an even-numbered one of the pool" to 0.99 on a held-out wording in two passes.
   So the verdict position reads the value and the loss reaches the adapter.
3. **The training rows are right** (checked on the CPU for the three world sizes): 0 rows whose verdict token
   disagrees with the world, one True per taught fact, the same true value in the training rows and in the judged
   statements, the two verdicts at equal total weight.
4. For scale: V-7's value loss stores 1,920 facts of this kind in 12 passes (O-38: recited at 0.998).

**My reading (not a result).** The design is balanced on purpose: every value is true and false equally often and
every name has one True and three False. So the verdict depends on neither the name alone nor the value alone, only
on their pairing; from the prior the descent has no slope along either. G4's argument for the claim needed a slope:
an existing path that recalls the name's attribute and compares it with the stated value, down which the gradient
would write the attribute at the name. A fit that sits on ln 2 for 96 passes says that path carries no usable
gradient here. That is evidence against the proposed route. It is not evidence about the claim as worded: whether
a verdict fit that did take would make the value sayable is untested.

**What it does not show.** That the fit never takes: a pairing can be learned after a long flat stretch, and I
tried no rate under 2e-4, no float32 run, one fit seed per recipe, one dev world. The two recipes at 1e-3 with
large updates were unstable at first (loss up to 7.2) and are weak evidence. The recipes are six points, not a grid.

**Consequences for the plan.**

- Section 6's rule has no answer, so the number of steps cannot be set by rule, and a scored run of the draft
  (eight fits at the most passes the cap allows, about 7 passes of 3,360 statements each) would read NOT READABLE
  with a probability I put at 0.95.
- Eight fits no longer fit beside any recipe that has a chance: what is left of the cap is 3,047.9 s.
- Kept on disk until the coordinator's word: nine dev adapters, 3.4 GB, in `results/adapters/` (not in git), and
  the dev readings of the first smoke (made with the longer list of judged statements; not in git).

## 14. What I ask the coordinator

**A. Close V-17 here as NOT READABLE at its gate, with no scored fit (my recommendation).** The label is the
order's own: "the verdict fit did not take". What it leaves is section 13 as an observation: on MiniCPM5-2B a loss
on one verdict token did not teach the pairing of 96 to 640 invented names and values in 8.5 to 96 passes, where the
same loss teaches a rule on the value in two passes and a loss on the value's tokens stores such facts in twelve.
The belief ("judging teaches recognition at most") is not contradicted; in this budget judging taught less than
recognition. 3,047.9 s stay unspent. I would delete the nine adapters.

**B. One more dev stage, then a cut-down scored test if it takes.** The one recipe I think has a reason behind it
and has not had a fair run: one update per full pass at V-7's rate (2e-4), where the one-sided value effects of a
batch cancel exactly and what is left of the gradient is the pairing alone.
- *Stage 0, dev world 99, at most 900 s:* 32 people, three pool-32 attributes (96 facts, 384 statements), up to
  260 updates of one pass each, the took reading every 5 updates, stop when it holds 0.95 twice.
- *Stage 1 only if stage 0 takes within 110 updates:* scored world 0 of the same size; V and R with two fit seeds
  each at that number of updates plus 10; T with two fit seeds and the same number of updates; the readings and
  the labels of sections 4, 5 and 7 unchanged. **Cut from the order:** the world is 96 facts, not 480; **the rider
  is out** (its cells cost more statements than C1's own); **arm G is out**. About 2,100 s.
- If stage 0 does not take within 110 updates it runs on to 260 for the record and V-17 closes as in A.
- My probabilities: stage 0 takes within 110 updates 0.15, within 260 updates 0.25. Given a scored stage 1:
  NOT READABLE 0.15, DEAD 0.45, IN PART 0.15, SAID 0.22, SAID AS WELL AS WRITTEN 0.03.

**C. A larger cap** for a search of the recipe (lower rates, float32, more passes) before any scored fit. I do not
recommend it: the search has no stated end, and A already says what the dev world found.

I wait for the coordinator's word and launch nothing.

## 15. Dev stage 2 (the coordinator's ruling of 7 Dec on section 14: option B, changed, with a stated end)

Written before stage 2 starts. At most **1,200 GPU-seconds**, the three steps in this order, stopping at the first
that takes. The nine adapters of stage 1 are deleted (3.4 GB).

**"Takes"** (the draft's line, section 6): on the dev world the held-out verdict accuracy on taught people (the
stated pool-32 statements in wording 5, the two verdicts weighing the same) is **0.95 or more at two checks in a
row**, inside the fit's budget fixed below. A fit that leaves chance without reaching the line did not take; its
curve is reported. The took line of a scored fit stays 0.90 (section 7).

**Step 1. Is the path there? Inference only.** Facts the bare model knows: PopQA's test file (on disk since V-8),
the items V-8's stored profile marks as answered right by this model on PopQA's own question in the chat template,
in twelve relations with one specific object (986 candidates; genre, occupation, religion and color are left out,
since a swapped value can be true there). Each is asked again closed-book (24 new tokens, V-8's matcher) and kept
if right. Per kept fact one true statement and one false one in V-17's frame, `Statement: <V-8's subject-first
cloze> <object>. True or false?`; the false object is the object of another kept fact of the same relation, so
the two sets of objects have the same make-up. **The number that decides: the bare model's verdict accuracy on 200
kept facts drawn by seed (400 statements), the verdict being the larger of the two verdict tokens' scores.**
- 0.75 or more: the path is there, step 2 runs.
- Under 0.75: step 2 is skipped, with one exception fixed now: if the accuracy with the threshold at the median
  margin is 0.75 or more, the model tells true from false and only leans to one verdict; the dev fits learned
  the balance of the two verdicts inside their first 40 steps, so a lean costs a fit nothing, and I count the path
  as there. The result says which case it was.
Beside it: the same on every kept fact, the area under the curve, and the accuracy per relation.

**Step 2. The path engaged during the fit** (only if step 1 says the path is there). Dev world 99, 64 people, three
pool-32 attributes, the recipe of stage 1's second row (rate 2e-4, by fact), batches of 32 = 16 invented
statements + 16 known-fact statements (a fact's true and false statement next to each other; weight 1 each; the
false object drawn afresh at every pass). Four in five of the kept facts go into the mix; one in five are held out
and judged at every check, to see the path being used. **Fixed before launch: 30 passes over the invented
statements (1,440 steps)**, a check every 144 steps, a time limit of 540 s of fitting. The question: does the
invented people's held-out verdict accuracy leave 0.5 and take.

**Step 3. Option B as written.** Dev world 99, 32 people (96 facts, 384 statements), one update per full pass (12
batches of 32 summed), rate 2e-4, **at most 110 updates**, a check every 5, a time limit of 420 s of fitting.

**If one takes:** the scored steps are the step of the second check at 0.95 plus two passes; the cut-down scored
test of section 14 B (arms V, R, T, two fit seeds, the labels of section 7 unchanged, rider out, arm G out) with
the taking recipe, and for step 2's recipe the same known-fact mix in arm R; the plan is frozen in a section 16,
committed, and run without a further word. The cap is then 5,500 GPU-seconds in all.

**If none takes:** V-17 closes as NOT READABLE at the gate with no scored fit, and RESULT.md is written around the
table of both dev stages, with its limits.

**My probabilities, before step 1:** the bare model's verdict accuracy on known facts is 0.75 or more (either
case): 0.60. Step 2 takes, given the path: 0.20. Step 3 takes: 0.15. One of them takes: 0.25.

## 16. The freeze (7 Dec 2026, after dev stage 2, before any scored fit)

### 16.1 What dev stage 2 showed (world 99, nothing scored; `results/known_99.json`, `results/fits/s2_V_w99_f0.json`)

**Step 1, the path (29.1 GPU-seconds, inference only).** 986 candidate facts asked closed-book, 952 answered right
and kept. In V-17's statement frame the bare model's first reply token is a verdict word on 0.981 of the statements.

| statements | verdict accuracy | true called True | false called False | accuracy with the threshold at the median margin | area under the curve |
|---|---|---|---|---|---|
| the 200 facts drawn by seed (400) | 0.5275 | 0.055 | 1.000 | 0.800 | 0.882 |
| every kept fact (1,904) | 0.5221 | 0.045 | 0.999 | 0.800 | 0.894 |

The deciding number is under 0.75, and the exception fixed in section 15 applies: the bare model says "False" to
nearly everything in this frame, and the margin between the two verdict tokens still tells a true statement from a
false one at 0.80. **The path is there under a lean to "False".** Per relation the accuracy at the median runs from
0.65 (director) to 0.93 (capital).

**Step 2, the mix (239.7 GPU-seconds).** 64 invented people, batches of 32 = 16 invented statements (by fact) + 16
known-fact statements, rate 2e-4. Held-out verdict accuracy on the invented people at the checks (every 144 steps,
three passes): 0.563, 0.760, 0.909, **0.967, 0.976**; the fit stopped by its rule at step 720 (15 passes). The
held-out known facts were judged at 0.84 to 0.89 throughout. **Step 2 takes.** Step 3 does not run.

Against stage 1: the same 64-person recipe without the mix (`pA_V`) sat at 0.50 and ln 2 for 42 passes. With half
of every batch made of facts the model knows, the same statements are learned in 12 to 15 passes. This is one fit
seed on one dev world. My probability for "step 2 takes, given the path" was 0.20.

GPU-seconds used so far: 2,220.9 (stage 1: 1,952.1; stage 2: 268.8 of its 1,200).

### 16.2 The scored design

- **World 0, 64 invented people, the three pool-32 attributes: 192 facts, 768 statements** (one true and three
  shown false per fact). No pool-8 attribute. Names in no earlier world; every value is true 2 times and shown
  false 6 times per attribute (checked).
- **Arm V:** loss on the verdict token alone. Every batch is 32 statements: 16 invented ones (the four statements
  of a fact next to each other, in one training wording drawn per fact per pass; class weights 2 and 2/3) and 16
  known-fact statements with their true verdicts (a fact's true and false statement next to each other, weight 1;
  the false object drawn afresh at every pass; the 4 in 5 of the 952 kept facts that step 2 trained on, the other
  fifth held out and judged at the end of the fit). Rate 2e-4, 20 warm-up steps, clipping at 1.
- **Arm R (the null):** the same fit, the same strings and the same known-fact half with its true verdicts; the
  verdicts of the invented statements are permuted among the statements of the same attribute.
- **Arm T (the fair generative reference):** the 192 true invented statements alone, loss on the value's tokens,
  no known facts, batches of 16 (the invented half of a mixed batch), the same number of steps. T sees a true
  statement 68 times where V sees it 17 times; this favours T and so works against SAID AS WELL AS WRITTEN only.
- **Steps, by the rule of section 15:** the second check at 0.95 was at step 720; two passes of the invented
  statements are 96 steps; **every scored fit has 816 steps** (17 passes of the 768 statements in V and R).
- **Fit seeds 0 and 1** per arm (adapter start 17000 + s; order stream `V-17|order|0|<s>`; the three arms of a
  seed share both). Six fits, each in its own process. The bare model is read too.
- **Cut from the order, by the coordinator's ruling:** the rider C2 (sections 4.5 and 9 are not run and get the
  label NOT RUN), arm G, and the world of 480 facts (192 here).

### 16.3 Readings, lines and labels

Sections 4 (points 1 to 4), 5 and 7 hold as written, on the 192 facts: took on 1,536 statements in wordings 5 and
6; A, S, the mean rank and the plain-question form; F on 192 free replies; the nine masked configurations and the
value hole for V and R. Intervals: 10,000 bootstrap draws over the **64 people**. One fact is 0.52 points of A.

The lines are those of section 7, unchanged: took 0.90 on both V seeds; the reading must see T (worse T minus
better R at least 10 points), else NOT READABLE; DEAD if the better V stands under 5 points over the better R; SAID
if the worse V stands 10 points or more over the better R, by at least the spread between two fits of one arm, with
the four intervals above zero; SAID AS WELL AS WRITTEN if also the worse V is within 10 points of the mean T; IN
PART otherwise. The second reading and the place labels as in sections 7 and 5.

**Null beside every number:** arm R (both seeds) under the same reading, the bare model, chance (A 3.1%, S 25%).

### 16.4 What the mix adds to the rival readings

| Rival reading | Control |
|---|---|
| The known-fact half, not the verdicts on invented people, moves the reading (it could make pool values likelier answers, or wake a habit of answering) | arm R carries the same known-fact half with the same verdicts; every line is over R |
| V took because the mix taught a general "judge by recall" skill that then read a store written elsewhere | that is the claim's own route; the place reading (section 5) says where the fit acts; the held-out known facts are judged in V and R alike and reported |
| With the mix, V and R differ in how well they keep the known-fact skill | the accuracy on held-out known facts is reported for the four fits |
| The claim tested is narrower than the claim as worded | it is: "a verdict loss on invented statements, beside a verdict loss on facts the model knows". No name or value token is a target in V or R. Stage 1 says the verdict loss without the mix does not take in this budget, so the unmixed claim is not readable here |

### 16.5 What is learned under each label (section 10, sharpened by the dev stages)

- **DEAD:** the fit judges reworded statements about 192 invented facts at 0.90 or more, it learned them only once
  the model's own recall-and-compare path was kept busy in the same batches, and still the value does not rise at
  the place where an answer starts. Then engaging the path was needed for the verdict to be learned and was not
  enough to write the fact where recall reads it; the place reading on the verdict says whether the store is at
  the name (written, not read out) or downstream (a table of pairs).
- **SAID:** a loss on one verdict token writes a fact the model then produces, under the condition that it is
  trained beside known facts; without that condition the same loss learned nothing in 42 passes. The condition is
  part of the finding.
- **IN PART / NOT READABLE:** as in section 10.

The limits that hold under every label: one scored world, 192 facts, one model, one recipe (found on one dev fit),
two fit seeds, the forced answer start as first reading.

### 16.6 My probabilities (written now, before any scored fit; the dev adapter's answers were not read)

| C1 | p |
|---|---|
| NOT READABLE (a scored V fit under 0.90, or T not seen) | 0.10 |
| DEAD | 0.33 |
| IN PART | 0.14 |
| SAID (not as well as written) | 0.36 |
| SAID AS WELL AS WRITTEN | 0.07 |

Second reading: SAID FREELY 0.15, IN PART 0.12, NOT SAID FREELY 0.73.
Place on the verdict, given took: AT THE NAME 0.25, NOT AT THE NAME 0.30, MIXED 0.30, NOT READABLE 0.15.
Place on the answer: NOT READ 0.52, AT THE NAME 0.15, NOT AT THE NAME 0.08, MIXED 0.15, NOT READABLE 0.10.

Why SAID moved up from 0.17: the fit took only when recall-and-compare was in use, which is the route G4 argued
would write the attribute where recall finds it. Why DEAD stays close: a table of pairs at the verdict position
fits the same curve, and the mix may only have kept the verdict circuit alive while the pairs were memorised.

### 16.7 Budget and run

Cap 5,500 GPU-seconds in all; used 2,220.9; left 3,279.1. Estimates from the full-size dev fit (0.317 s a step at
32 statements with checks, 0.22 s at 16) and the measured forward rate: V and R fits about 275 s each (1,100 s),
T fits about 195 s each (390 s), the readings of six fits and the bare model about 300 to 450 s. About 1,800 to
1,950 s. If a stage runs to twice its estimate the test still ends inside the cap; a unit that would pass it is
stopped by its time limit and reported.

Order: `scored.sh "" 0 816 272` (the six fits, a check of took every 272 steps, no reading chained); then
`read.py --world 0 --fits V_0,V_1,R_0,R_1,T_0,T_1,bare`; then `analyse.py --world 0` and `tables.py` on the CPU.
Card 0, a claim line before each launch, user units with their own log and exit file.

Code state at the freeze: `analyse.py --selftest` reads 16 made-up worlds right; the whole chain (driver, six fits,
readings, analysis, tables) ran on the CPU with a random two-layer model on a 64-person world without rider
(`tiny7_`), exit status 0 and empty error streams at each step.
