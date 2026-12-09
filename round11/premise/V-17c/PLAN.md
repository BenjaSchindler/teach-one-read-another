# V-17c: does the write at the name grow, and what covers it?

**Status: FROZEN (7 Dec 2026), before any fit of world 3 and before any reading of the map.**

Worker W1, card 0. Order: the coordinator's message on V-17b's result (d6b4870, recorded as O-49); its lines are the
order and are marked **[order]**. V-17 and V-17b give the world, the strings, the recipe and the instrument; their
folders are read and never edited (W4 copies them). On the coordinator's word the four adapters of world 0 were
deleted before this plan; the eight of worlds 1 and 2 are kept for section 4.

## 1. The questions

V-17b: a LoRA trained only to judge (loss on one verdict token) writes the taught value at the name's tokens. With
the fit on at the name alone the value is first of 32 in 20 to 29% of facts after 17 exposures; a value loss gives
63 and 73% there at the same exposure; with the fit everywhere the same adapters give 4 to 15%.

1. **Growth.** Does the write at the name grow with exposure ("judging stores what saying stores, more slowly") or
   stop ("judging stores a fixed part")?
2. **The cover.** Which positions and layers of the same fit take the 20 to 29% back down?
3. **Which name.** The forced-start prompt has the name twice. Which occurrence carries the write?

## 2. Growth: world 3, fits with snapshots

- **World 3**, never opened: 64 people, 192 facts, 768 statements. Model `openbmb/MiniCPM5-2B`, bfloat16, offline.
- **The taking recipe unchanged**, run four times as long **[order]**: V with two fit seeds, R with one, 3,264
  steps (68 passes over the statements; a true statement is seen once a pass), **snapshots at 204, 408, 816, 1,632
  and 3,264 steps**. The rate is constant after 20 warm-up steps, so a snapshot is the fit of that many steps.
- **T [order]:** the true statements alone, loss on the value's tokens, batches of 16, one fit seed, to 3,264 steps
  with snapshots at 51, 102, 204, 408, 816, 1,632 and 3,264. T sees a true statement once every 12 steps and V
  once every 48, so **T after k/4 steps has the exposure of V after k steps**: T's snapshots at 51 to 816 are the
  equal-exposure references of V's five snapshots, and 204 to 3,264 are the references at the same step.
- Fit seeds: adapter start 17300 + s, order stream `V-17|order|3|<s>`. Every fit in its own process.

**Readings per snapshot** (V-17b's, on the stored adapters):
- **took:** balanced verdict accuracy on the 768 stated statements in the held-out wording 5, the fit everywhere
  (V-17b read wordings 5 and 6; one wording here, for the cap). **Line 0.90 [order].** A snapshot under it has not
  taken and is marked so. J4 (the true value has the largest margin of the four stated) beside.
- **A[N]**, the record reading: the forced answer start, the fit on at the name's tokens alone; the share of the 192
  facts whose true value is first of 32. A[all] and A[all-N] (everything but the name) beside.
- **F[N]:** the free reply to the question with the fit on at the name's tokens alone.
- T's snapshots: A[all], A[N], A[all-N], F[N]. The bare model once.

**Intervals:** 10,000 bootstrap draws over the 64 people, for levels, differences and ratios (inside a draw).
**Null beside every number:** R's snapshot of the same step under the same positions; the bare model; chance 3.1%.

## 3. Labels and lines (frozen)

**Record [order]:** with a = A[N] of a V seed at 816 steps and b = the same at 3,264 steps,
- **GROWS** if on both V seeds b is 1.5 times a or more **and** b is 40% or more;
- **STOPS** if on both seeds b is within 5 points of a;
- **BETWEEN** otherwise (a fall of more than 5 points on a seed is BETWEEN, and the result says "falls");
- **NOT READABLE** if a V seed is under the took line at 816 or at 3,264 steps.

The lines are on V's level, as ordered. R's level at each snapshot stands beside; if R at the name rises to within
10 points of V at 3,264 steps, the result says in its first lines that the growth is not a growth of the fact.

**Beside, per snapshot, no label of its own except the free reply:**
- A[all] and A[all-N], V minus R with intervals: does the covered reading follow, and does anything appear off
  the name?
- **F[N] with V-17b's line [order]:** SAID FREELY at a snapshot if V is 10 points or more over R on both seeds with
  the intervals above zero; NOT SAID FREELY if under 5 on both; IN PART otherwise.
- **V's share of T's gain at equal exposure [order]:** (A[N] of V at k minus A[N] of R at k) / (A[N] of T at k/4
  minus A[N] of R at k), per seed and snapshot; the same against T at step k beside.

## 4. The map of the cover and the two names (worlds 1 and 2, the eight stored adapters of 816 steps; no new fit)

The cover was measured on the answer: A at the forced answer start falls from 20 to 29% (fit at the name alone) to
4 to 15% (fit everywhere). The map is made on that prompt. It has no statement frame and no value token (those
belong to the statements; V-17b's table 9 has the verdict with the fit off at the value's tokens). The prompt is
cut into spans, every position in exactly one; a token belongs to the span in which it starts, and the name's
tokens are V-17's (every token that touches the name):

| span | what it is | positions (example) |
|---|---|---|
| PRE | the start token and the chat template before the question | 4 |
| Q1 | the question's words before the name | "In which city was" |
| N1 | the name in the question | |
| Q2 | the question's words after the name | " born? Reply with the name of the city only." |
| TPL | the end of the user turn and the assistant header, without its last token | 8 |
| VPOS | the header's last token: the position at which the fit was trained to say its verdict | 1 |
| N2 | the name that starts the forced reply | |
| STEM | the forced answer start after the name, without its last word | " has roots" |
| E | the last position, where the answer is read | " in" |

**Table, no label [order]:** A with the fit on at the name (N1 and N2, every layer) plus one addition at a time:
each of PRE, Q1, Q2, TPL, VPOS, STEM, E in every layer; every non-name position in one third of the layers (0 to
13, 14 to 27, 28 to 41). Per V fit: the gain over the mean of the world's two R fits under the same positions and
layers, with its interval, and that gain as a share of the gain at the name alone. Sixteen configurations with the
four below.

**Where in depth is the write:** the name alone in one third of the layers at a time (three configurations).

**The two names [order, item 4]:** the fit at N1 alone and at N2 alone. The prompt allows it: the occurrences are
apart, with VPOS between them.

**Check:** the name alone, read again by this folder's reading, must give V-17b's stored level (difference
reported). On the CPU the span reading with all spans on equals the fit everywhere, and with the name on equals
V-17's reading, to the last digit.

## 5. Rival readings and the control for each

| Rival reading | Control |
|---|---|
| A[N] rises because any long fit at the name moves pool values | R's snapshot at the same step, same positions |
| A snapshot is not the fit of that many steps | the rate is constant and the order stream fixed; the 816 snapshot is compared with V-17b's four fits of 816 steps (19.8 to 29.4% at the name) |
| The fit forgot how to judge late | took and J4 at every snapshot |
| Growth of one seed | two V seeds, both must meet the line |
| T's late instability (its loss rose after 204 steps in V-17b) spoils the share | the share is given against T at equal exposure and at the same step, with T's level beside; T's loss at each snapshot is reported |
| A span "covers" only because adding positions to a mask lowers A in any fit | the gain is over R under the same mask; spans of very different sizes are listed with their sizes |
| The map picks a span after the fact | the cut and the sixteen configurations are fixed here; no label is given |
| The analysis reads structure into nothing | `analysec.py --selftest`: nine made-up cases with known labels (among them V like R: STOPS, share near zero), all read right |

## 6. What is learned under each label

- **GROWS:** judging stores at the name what saying stores, more slowly; the share of T's gain at equal exposure
  says how much more slowly.
- **STOPS:** judging stores a fixed part at the name. With took still high, the verdict is then held by something
  else that keeps improving (J4 and the loss say whether it does).
- **BETWEEN:** the sizes per seed are given; "falls" is said if it falls.
- The map says where a fit trained on a verdict covers the fact, which is what a reader of a judged model would
  have to switch off; the two names say whether the write is read where the question names the person or where
  the reply does.

Limits known now: one world and two V seeds for growth; one R seed; one T seed; one model; a rank inside the pool.

## 7. My probabilities (before any fit of world 3 and any map reading)

- Record: GROWS 0.12, STOPS 0.28, BETWEEN 0.55, NOT READABLE 0.05. Both seeds more than 5 points higher at 3,264
  than at 816: 0.40; both more than 5 points lower: 0.15.
- The free reply SAID FREELY at one snapshot or more: 0.12.
- Something off the name at 3,264 steps (A[all-N], V 5 points or more over R on both seeds): 0.25.
- V's share of T's gain at equal exposure higher at 3,264 than at 816 on both seeds: 0.50.
- The map, the one span that takes the gain to half or less on average: VPOS 0.30, TPL 0.15, Q2 0.15, STEM 0.10,
  E 0.05, none alone 0.25. The third of the layers whose non-name positions cover most: middle 0.45, last 0.35,
  first 0.20.
- The name: the one in the question carries more than the one in the reply 0.60; the reverse 0.25; near equal 0.15.
  The third of the layers that alone carries most of the write: first 0.45, middle 0.40, last 0.15.

Why I do not expect GROWS: in V-17b the value loss itself moved off the name with exposure (at the name alone 73
and 63% after 17 exposures, 56 and 58% after 68, while everything but the name went from 20 and 31% to 30 and 66%).

## 8. GPU budget

Cap **4,000 GPU-seconds [order]**, its own ledger `results/gpu_time.json`. Measured in V-17b on this card: 0.279 s
a step for V and R, 0.137 s for T, 8 s per adapter written, 0.8 s per pass over the 192 answer starts, 2.2 s per
pass over 768 statements, 2 s per set of free replies.

| stage | estimate |
|---|---|
| the map (8 adapters x 16 configurations) | 110 s |
| V_0, V_1, R_0 to 3,264 steps with 5 snapshots each | 3 x 965 = 2,895 s |
| T to 3,264 steps with 7 snapshots | 510 s |
| readings of 22 snapshots and the bare model | 140 s |
| **total** | **3,655 s, margin 345 s** |

Order: the map; `fits.sh "" 3`; T; the readings; `analysec.py` on the CPU. **Rule for T, fixed now:** after the
three verdict fits, left = 4,000 minus the ledger. If left is 690 s or more, T runs to 3,264 steps. Otherwise T
runs to 816 steps (132 s): the equal-exposure references of all five V snapshots are then complete and the
same-step references stop at 816. If left is under 312 s, I stop and report. Unit time limits are set so that the
cap cannot be passed. No fit smoke [order]; the whole chain ran on the CPU with a random two-layer model (short
fits with snapshots, readings, the map on V-17b's tiny adapters, analysis and tables).

Disk: 22 snapshots of 402 MB are 8.8 GB (71 GB free). Card 0, a claim line before each launch, user units with
their own log and exit file.

---

## Addendum of 7 December 2026, 23:39 (the time of its commit, 423a597): K1's hostile reading (ordered by the coordinator; written before any of it is read)

**Source of the method, from now on in every result.** The instrument of V-15, V-17 and V-17b (fine-tuned weights
switched on at chosen token positions, the base model elsewhere) is in print as "Dynamic Weight Grafting", arXiv
2506.20746, https://arxiv.org/abs/2506.20746 (found by K1, `round11/checks/K1-on-V17.md`, 08b1f71), with entity
tokens against the last token and next-token fits only. "A value-loss fit writes at the entity" is that paper's
result; arm T at the name alone repeats it on another model.

**What I had seen when this was written.** Everything of V-17 and V-17b. K1's arithmetic on those tables (the true
value among the free replies that name a pool value: 30 to 44% under V, 0 to 6% under R; the last position gives
back 7.2, 3.2, 14.9 and 4.2 of the 15.2, 13.3, 15.4 and 14.8 points of cover). The log of this plan's cover map
(section 4), per V fit in the order world 1 V_0, V_1, world 2 V_0, V_1: the name 22.1, 24.2, 19.8, 29.4; the name
and the last position 9.9, 15.1, 15.6, 25.5; the first occurrence alone 20.6, 24.2, 16.7, 20.8; the second alone
16.4, 23.4, 15.6, 25.0; the name in the first third of the layers alone 24.0, 27.1, 20.3, 24.5; R between 3 and 6
throughout. Of world 3: the training loss of the first fit up to step 1,080, no reading. Nothing below has been
run on a model; the code is written after this text.

All of it is forward passes on the eight stored adapters of worlds 1 and 2 (`../V-17b/results/adapters`, read only)
and the bare model. No new fit. Intervals: 10,000 draws over the 64 people of a world. "The better R" is the higher
of the world's two R fits, as in V-17b.

### A1. Is the write read by a question alone? (K1's points 1 and 2)

The two occurrences of the name under the forced start are in the map (section 4) and were seen above; they carry
no line. The new reading has no statement and no forced start after the question:

- **A_q[N], the record of this addendum.** The chat question alone (V-7's closed-book wording, thinking off), the
  fit on at the name's tokens (its one occurrence), read at the last position of the prompt, where the reply begins.
  A value's score is the score of its first token as it stands at the start of a reply (no space before it). There
  the 32 values of a pool have 29 (birth), 31 (major) and 28 (employer) distinct first tokens (tokenizer only, read
  before this was written); values that share a first token share the credit, so chance stays 1/32 and the ceiling
  is 30.5, 31.5 and 30 of 32. Label **READ BY A QUESTION** if V minus the better R is 10 points or more on every
  one of the four V fits with intervals above zero; **NOT READ BY A QUESTION** if under 5 on every one; **IN PART**
  between. Beside it: the bare model, the rank of the true value's first token in the whole vocabulary (share first,
  share in the first ten, median rank), and the same reading on V-7's plain question, `Question: ... Answer:`, with
  no example (first tokens with a space, all distinct), no label.

### A2. Is it sayable with examples? (K1's point 1)

- **The prompt.** V-7's plain question for the target, with three answered examples before it, in plain text with no
  chat turn: three lines `Question: <the same question about another person> Answer: <a value>`, then the target's
  question ending in `Answer:`. **My choice for the examples, stated:** made-up people and made-up values. Per world
  12 further invented names from V-17's name lists (drawn with the key `V-17c|shots|<world>`, none of them in the
  world or in the older name files); per fact three of them and three distinct values of the same pool, drawn with
  the key `V-17c|shots|<world>|<name>|<attribute>`, never the target's true value and never one of its three shown
  false values. So no example states a fact any fit has seen and the true value is nowhere in the prompt. A bare
  model that copies an example is wrong by construction.
- **Readings**, fit on at the target name's tokens alone (the examples and every generated token run on the bare
  model): **F_x[N]**, the share of facts whose free reply (greedy, 8 new tokens, cut at the first line break) holds
  the true value as a word of its own (V-7's scorer); A_x[N], the true value first of the 32 at the reply
  position; the rank of its first token in the whole vocabulary (share first, in the first ten, median).
- **Line for the free reply against R, fixed now.** **SAID WITH EXAMPLES** if F_x[N] of V minus the better R is 10
  points or more on every one of the four V fits with intervals above zero; **NOT SAID WITH EXAMPLES** if under 5 on
  every one; **IN PART** between. The bare model beside it.
- **K1's arithmetic as a planned reading.** Of the free replies that name any value of the attribute's pool, the
  share that names the true one, V against R and the bare model: (i) on V-17b's stored replies to the chat question
  with the fit at the name (CPU; the levels are K1's and known, the intervals are new, no label); (ii) on the
  replies with examples: **SPECIFIC** if V minus the better R is 20 points or more on every one of the four V fits
  with intervals above zero, **NOT SPECIFIC** if under 10 on every one, **IN PART** between; a fit with fewer than
  20 replies that name a pool value is not readable for this reading and is named.

### A3. How much of the cover is the reply position? (K1's point 3)

CPU only, a bootstrap on V-17b's stored readings and on this plan's map. Per V fit, with intervals: the cover
(A at the name alone minus A everywhere); the part given back by switching off the last position alone (A
everywhere but the last position minus A everywhere); the part of the positions in between (A at the name alone
minus A everywhere but the last position); and from the map, what adding the last position alone to the name
takes (A[N] minus A[N+E]). The levels were seen; no label. What is said: on how many of the four fits the interval
of the in-between part lies above zero, and of the last position's part.

### A4. Adapter size at the name, V beside R (K1's point 4)

- **Weights.** Per adapter the Frobenius norm of the update (scale times B times A) over its 294 maps, in all and
  per third of the layers.
- **The push at the name.** The forced-start prompt with the fit on at the name's tokens (both occurrences, every
  layer), against the bare model: push = the mean over facts, name positions and the 42 layer outputs of
  |h_fit - h_bare| / |h_bare| (2-norms of the residual stream). Reported in all, per third of the layers, and at
  the read position (the last position, last layer), V beside R.
- **A null of V's size.** Per world the target is the mean push of its two V fits. Each R adapter's update is
  multiplied by c = target / its own push, then c is corrected by the same ratio on the measured push up to twice,
  c kept between 1/8 and 8; A[N] is read with the scaled R and its measured push is printed next to it. Label
  **THE NULL HOLDS AT V'S SIZE** if V's A[N] minus the better scaled R of the world is 10 points or more on every
  one of the four V fits with intervals above zero; **A MATTER OF SIZE** if under 5 on every one; **IN PART**
  between; **NOT READABLE** if a scaled R's push ends more than 25% away from its target (said first). If R's own
  push is already within 10% of V's or above it, the unscaled R was a null of V's size and that is said.

### A5. Open, not run (K1's point 5), to be listed in the result

False values drawn afresh from the whole pool at every showing (the write may be only as specific as the task:
true beats the three shown false values on 66 to 68%, all 31 on 20 to 29%); a verdict fit made to take another way
(two stages; the known half with its verdicts scrambled); the dose in distinct false values per fact.

### Rivals and what each reading can and cannot say

- A1 can fail because the bare model opens a reply to an unknown person with a refusal, whose first token outranks
  every value: the pool rank is still defined (it compares the 32 values with each other), the vocabulary rank
  shows the refusal. A2's examples remove the refusal and add a rival of their own, copying an example; R and the
  bare model carry it.
- A4's scaling is not a fit: an R pushed harder may only break the prompt. Its measured push and its A[N] are
  printed together; a scaled R at chance with the push matched is what "not a matter of size" means here.

### My probabilities

- A1: READ BY A QUESTION 0.40, IN PART 0.40, NOT READ 0.20.
- A2 free reply: SAID WITH EXAMPLES 0.30, IN PART 0.45, NOT SAID 0.25. Specific among named pool values (ii):
  SPECIFIC 0.35, IN PART 0.40, NOT SPECIFIC 0.20, not readable 0.05.
- A3: the in-between part above zero on three or four fits 0.45, on two 0.30, on one or none 0.25.
- A4: V's push larger than R's in both worlds 0.60 (by a factor under 2: 0.45). THE NULL HOLDS 0.70, IN PART
  0.18, A MATTER OF SIZE 0.07, NOT READABLE 0.05.

### GPU time and the cap

Estimate 105 s: the model and eight adapters on the card 25 s, A1 10 s, A2 40 s, A4 30 s (A3 is CPU). The plan's
total of 3,655 s with it is 3,760 s, under the cap of 4,000 by estimate. It runs last, after the readings of world
3, in its own unit, stages in the order A1, A2, A4. **Rule, fixed now:** left = 4,000 minus the ledger before its
launch. A stage is run only if the time used so far in the unit plus 1.3 times its estimate is within left minus
10 s; the stages that do not fit are not run and I tell the coordinator which. The unit's time limit is left, so
the cap cannot be passed.

Code: new files only (`addc.py` readings, `addan.py` analysis, which adds a block `addendum` to
`results/analysis.json`); nothing of the frozen plan's code is changed. CPU code test on V-17b's tiny adapters.

Note added with the code, before any reading: for the share of the true value among named pool values, if all
four V fits have fewer than 20 naming replies the label is NOT READABLE alone. The CPU test (a random two-layer
model) ran all three stages and the analysis; its self-test passes 6 of 6.
