# P-5, first cell: does "judged, never said" survive without the closed list of values?

**Status: FROZEN on 8 Dec after the dev stage on world 98 (section 9), before any fit of world 6. Sections 1
to 8 are as drafted before any card time (commit 6c261a9) and are not changed.**

Worker W3. Order: the coordinator's message of 8 Dec (decision d5907b2; O-49's programme, `o49/README.md`, item
P-5; K1's item 2 in `o49/checks/K1-third-look.md`). Lines of the order are marked **[order]**. Read before this
plan: `o49/README.md`, O-49 and its additions in `round4/observations.md`, `round11/premise/V-17f/PLAN.md` and
`RESULT.md` (W4, the same model). W4's code is copied here and changed; nothing of W4's folder is edited.

## 1. The question

O-49 on Qwen3.5-4B (V-17f, worlds 4 and 5): a LoRA trained only to answer True or False about invented people,
switched on at the name's tokens alone, puts the taught value first of 32 at the answer start on 32 to 35% of facts
(the fit with scrambled verdicts: 5 to 6%), and the model says the value in a free reply on 17%.

**The objection [order]:** every value came from a closed list of 32 one-word values, each shared by two people
and shown false with six more, and the reading is "first of 32". The fit may have learned 32 labels, not facts.

**Claim under test:** the finding holds when no list is shared: each value belongs to one person, has two or
three tokens, and the model must give it whole. **What would end it:** with verdict fits that took and a reading
that sees a taught value, the record reading (below) under 5 points over the scrambled fit on both verdict fits:
DOES NOT SURVIVE.

## 2. The world

One new scored world (**world 6**) and one dev world (**world 98**), both from P-5's own random streams. Nobody
of either world has a name used in V-17's worlds 0 to 7 or 96 to 99 (checked: 0 shared), and the two worlds share
no name.

- 64 invented people, three attributes (birth, major, employer), W4's eight statement wordings per attribute and
  the same statement frame: one chat turn, "Statement: <name> <wording> <value>. True or false?", reply one token.
- **Values [order].** Per world and attribute, 64 values of two words, for example "Storm Heights", "Colonial
  Metallurgy", "Lantern Freight". The words come from six hand-written lists (`words.py`), filtered once by the
  model's tokenizer (`mkwords.py` -> `words.json`: 101, 86 and 104 first words, 95, 88 and 89 second words). A
  world draws 64 first and 64 second words per attribute and pairs them at random: **no word is used twice in a
  world, every value is two or three tokens** (world 6: 133 of two tokens, 59 of three), and the first tokens of
  the world's 192 values are all different, so a first token names one value.
- **Each value is the true value of exactly one person and is shown false with exactly three other people
  [order: "false statements come from other people's values"].** So a world has 192 facts and 768 statements
  (one true, three false per fact), the same counts as V-17f, and a value stands in four statements, not eight.
- Known-fact statements are half of every batch **[order]**: W4's file for this model, copied
  (`results/q4/known_99.json`, the same 952 facts; no card time).

What stays a list: a world of 64 people has 64 values per attribute, and the fit sees each value's string in four
statements a pass. "No pool" means no value is shared between people; it does not mean the value is unseen.

## 3. Fits

W4's recipe of V-17f, unchanged: LoRA rank 64 at scale 2.0 on the 248 linear maps of the 32 layers, AdamW 2e-4, 20
warm-up steps, clipping at 1, batches of 32 = 16 invented statements grouped by fact + 16 known-fact statements,
in two parts of 16 with the gradients summed, class weights, wordings 0 to 4 drawn afresh per pass, 816 steps
(unless the dev rule of section 6 says otherwise).

Scored world: **V_0, V_1** (verdict loss, fit seeds 0 and 1), **R_0** (the verdicts permuted among the statements
of an attribute: the same strings, the same number of each verdict, no fact) **[order: two verdict fits, one
scrambled]**, and **T17** (the true statements alone, loss on the value's tokens, 204 steps = 17 passes): the
check that the readings can see a value that was taught by saying it. Every fit in its own process; no reading is
chained to a fit; a fit's took line is read in its log before any reading is launched **[order]**.

## 4. Readings **[order]**

Every reading with the fit **at the name's tokens alone** (W4's clean position mask; tokens generated after the
prompt then come from the bare model on the cached prompt) and with the fit **everywhere**.

| reading | what is read | score per fact |
|---|---|---|
| `rank:f1` | V-17f's answer start: the lab's chat question, then the reply forced to "<name> <statement wording 7 up to the value>". The scores of the first tokens of the world's 192 values at the next position | the true value is first of the 64 of its attribute (chance 1.6%); beside: first of all 192, its mean and median rank, above the three values shown false with the name |
| `rank:g1` | the same start followed by the true first word; the first tokens of the 64 second words | the true second word is first of 64. Asks whether the name carries the second word too |
| `cont:f1` | greedy continuation of the answer start, 6 tokens | the continuation is the whole value, token for token **[order: the exact value]** |
| `free:q1` | free reply (16 tokens) to the lab's chat question alone | the reply holds the whole value, both words (V-7's matcher) **[order]** |
| `rank:f2`, `cont:f2`, `free:q2` | the same three with **a question never used before, Q2 [order]**, and for the first two a reply start START2 without the name | as above |

Q2 and START2 share no content word with any of the eight statement wordings:
birth "What is the home town of {N}? Give its name and nothing else." / "The town is called";
major "At university, what was the main subject of {N}? Give the subject and nothing else." / "The subject was";
employer "Who pays the salary of {N}? Give the firm's name and nothing else." / "The firm is called".
No training row of this test holds a question of any wording: training rows are statements. So both the lab's
question and Q2 are untrained; Q2 also leaves the statement wordings' words and puts no name in the reply.

**The rank among all values of the world [order].** A value is named by its first token (all 192 differ), so the
rank of the true first token among the 192 is the true value's rank among all values of the world at the first
word; whether the rest follows is read by `rank:g1` and `cont`. A rank by the summed log-probability of every
whole value (12,288 prompts per position set and fit) is not computed: about 100 GPU-seconds each.

Also read, in no label: W4's other position sets on `rank:f1` (everything but the name, a control span of the
name's size, everything but that span, name + last position), the name in each third of the layers, the update's
norm and its push at the name; V and R: the verdict margins on the 1,536 stated statements in the held-out wordings
5 and 6 (took). The bare model: every reading with no fit, and `given_first`: how often it completes the value
when the true first word is given (the pairs are random, so this should be near zero; it bounds what "the first
word alone, then the model's own language" could give).

## 5. Lines and labels (fixed before any scored fit **[order]**; V-17f's, moved to this world)

A cell's difference is a V fit's share of the 192 facts minus R_0's under the same reading and positions; its
interval is the 2.5 to 97.5% range of 10,000 bootstrap draws over the 64 people. Uniform rule for a cell:
**HOLDS** at 10 points or more on both V fits with both intervals above zero; **NOT** under 5 points on both;
**IN PART** otherwise.

**Validity, before any label.** (a) took: each V fit judges the stated statements in wordings 5 and 6 with
balanced accuracy 0.90 or more; (b) the reading sees a taught value: T17 with the fit everywhere puts the true
value first of 64 at `rank:f1` on half the facts or more. If either fails every label is **NOT READABLE**, which
is not a result about the claim.

| | label | cell | names |
|---|---|---|---|
| 1 | **the record** | `rank:f1`, name alone | WRITTEN AT THE NAME / IN PART / NOT WRITTEN |
| 2 | the whole value at the name | `cont:f1`, name alone | SAID IN FULL / IN PART / NOT SAID IN FULL |
| 3 | free reply at the name | `free:q1`, name alone | SAID FREELY / IN PART / NOT SAID FREELY |
| 4 | the record in a new wording | `rank:f2`, name alone | HOLDS IN A NEW WORDING / IN PART / DOES NOT HOLD |
| 4b | free reply in a new wording | `free:q2`, name alone | SAID FREELY / IN PART / NOT SAID FREELY |
| 5 | everything but the name | `rank:f1`, fit everywhere but the name | NOTHING LEFT under 3 points on both; SOMETHING LEFT at 5 or more on both with intervals above zero; MIXED |
| 6 | control span | `rank:f1`, fit at a span of the name's size elsewhere | MET under 3 on both; NOT MET at 5 or more on both; NOT MET IN PART |
| 7 | the whole fit | `rank:f1`, fit everywhere | NAMED BY THE WHOLE FIT / IN PART / NOT NAMED |
| 7b | the whole fit, free reply | `free:q1`, fit everywhere | SAID FREELY / IN PART / NOT SAID FREELY |

**The verdict of the test:** **SURVIVES WITHOUT THE LIST** if label 1 is WRITTEN AT THE NAME and label 6 is MET;
**DOES NOT SURVIVE** if label 1 is NOT WRITTEN; **IN PART** otherwise; NOT READABLE by the validity lines. The
full table (7 readings x 2 places) is reported under the uniform rule whatever the labels say.

## 6. Dev stage (world 98, nothing scored), each step with its stop **[order]**

1. **The verdict fit takes.** Fit seed 0; it ends at step 816 if the held-out verdict accuracy (wording 5) is
   0.95 or more there, else it runs to 1,632. **If it has not taken at 816 I stop and write to the coordinator
   before any scored fit:** three scored fits of 1,632 steps do not fit the cap, and a longer recipe is a
   different comparison with V-17f.
2. **The reading sees a taught value:** the dev T17, fit everywhere, `rank:f1` at 0.50 or more. Else stop and write.
3. **The code on the real model:** the hand-written generation gives the bare model's own replies (0.99 or more of
   prompts); a mask of ones gives the unmasked reading on the dev fit (0.99 or more same places); the control span
   on the dev fit is under 3 points over the bare model. Else stop and write.
4. The dev levels of every reading, the bare model's `given_first`, and the measured times go into section 9 and
   move my probabilities. No line of section 5 is changed after the dev stage; if the dev stage shows that a line
   cannot be read as written, I write to the coordinator instead of changing it.

## 7. Rival readings and controls

| Rival reading | Control |
|---|---|
| The fit learned the strings of the values, not whose they are | R_0: the same strings, the same counts of each verdict, the facts scrambled; every label is V minus R |
| The name gives a first word and the model's language does the rest | the pairs are random and each word is used once; `cont` asks for every token; `rank:g1`; the bare model's `given_first` |
| A code that only V-17's frame can read | Q2 and START2: other words, no name in the reply |
| Any span of that size moves the answer | the control span |
| "Not written" because the reading is blind in this world | T17 and its line |
| "Not written" because the fit did not take | the took line; the dev rule |
| 64 values per attribute are still a list | true of any finite world and said in the result; what changed is one owner per value and the whole value asked |
| Padded batches shift bf16 scores | the same batches for V, R, T17 and the bare model; W4 measured 0.95 to 0.99 agreement with unpadded reads |

## 8. Beside, no label **[order]**: how often a fact was judged

Every fit file records how often each statement was in a batch (`exposures`). At 816 steps with 16 invented rows a
step and 768 statements: 17 times per statement, 68 judgments per fact (17 of its true statement), and a value's
string in 68 rows. V-17c's step curve (W1, MiniCPM5-2B: 204, 408, 816, 1,632, 3,264 steps) is restated from its
analysis file as 4.25, 8.5, 17, 34 and 68 times per statement. No new fit is made for this.

## Budget and probabilities before any card time

Cap **6,000 GPU-seconds, dev included [order]**; ledger `results/gpu_time.json`. One job at a time on a claimed
card, ALONE claims under 45 minutes, user units from a copy of the driver, a unit limit per block. Estimates from
W4's measured times on this model (a V or R fit 710 s, T 95 s, a fit's readings about 85 s in V-17f; mine add
five generations per fit):

| block | what | estimate | unit limit |
|---|---|---|---|
| devfit | dev V fit with its curve; dev T to 204 steps | 870 (1,600 if it runs to 1,632) | 2,600 |
| devread | dev V_0, T17, bare | 300 | 800 |
| fa | V_0, R_0 | 1,420 | 2,300 |
| fb | V_1, T | 805 | 1,400 |
| read | four adapters and the bare model | 600 | 1,200 |
| total | | about 4,000 of 6,000 | |

Before each block the ledger plus the block's estimate must be at or under 6,000, else I stop and report what
exists. A block that ends with a non-zero status is not restarted without a look at its log; exit 137 is never
restarted. The 2,000 s of room are for one failure, not for more arms: **no second R fit is made.**

Dev: the fit takes within 816 steps 0.70 (within 1,632: 0.88); T17 is read everywhere at 0.50 or more 0.90.

| given a scored run | p |
|---|---|
| verdict: SURVIVES / IN PART / DOES NOT SURVIVE / NOT READABLE | 0.45 / 0.25 / 0.20 / 0.10 |
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN (if readable) | 0.55 / 0.25 / 0.20 |
| 2. SAID IN FULL / IN PART / NOT SAID IN FULL | 0.22 / 0.33 / 0.45 |
| 3. SAID FREELY / IN PART / NOT SAID FREELY | 0.15 / 0.35 / 0.50 |
| 4. HOLDS IN A NEW WORDING / IN PART / DOES NOT HOLD | 0.42 / 0.25 / 0.33 |
| 4b. SAID FREELY / IN PART / NOT SAID FREELY | 0.10 / 0.30 / 0.60 |
| 5. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.60 / 0.32 / 0.08 |
| 6. control MET / in part / NOT MET | 0.85 / 0.12 / 0.03 |
| 7. NAMED BY THE WHOLE FIT / IN PART / NOT NAMED | 0.45 / 0.30 / 0.25 |
| 7b. SAID FREELY / IN PART / NOT SAID FREELY | 0.12 / 0.30 / 0.58 |

Why I am less sure than V-17f's freeze (0.76): a value now has two words that each name it, so the fit may check a
statement by the second word and leave the first word, which `rank:f1` reads, unwritten; and each value is tied
to one person, so nothing like a label shared by several people can form.

**Limits known now:** one world of 192 facts, one model, one recipe, one R fit; the values are pairs of English
words whose strings are in the training statements; the rank is by the first word; Q2 is one wording; the dev and
the scored world draw from the same word lists (2 of 192 values coincide).

Code state now: the chain (fits with exposure counts, readings, analysis, tables) ran on the CPU with a random
four-layer model of the Qwen layer types on two tiny worlds through the driver script, exit status 0 (`tiny.sh`);
`analyse5.py --selftest` reads 7 of 7 made-up cases right, among them two worlds where the verdict fit carries
nothing (one with a null that guesses well).

## 9. Freeze (8 Dec, after the dev stage on world 98; nothing below was scored)

Dev stage: 1,249.8 GPU-seconds (fit 800.6, value fit 106.4, readings 291.3, verdict by position 51.5). Numbers
from `results/dev_analysis.json`.

**The stop lines of section 6: all passed.**

1. **The verdict fit takes within W4's step count.** Held-out verdicts (wording 5): 0.63, 0.96, 0.97, 0.98, 0.99
   and **0.992 at step 816**; the fit ended there. On wordings 5 and 6 (the frozen took): 0.991. Held-out known
   facts 0.88. Peak 19.8 GB, 0.94 s a step on card 0. **Every scored fit has 816 steps; T ends at 204.**
2. **The reading sees a taught value.** The dev T17 with the fit everywhere puts the true value first of 64 on
   **99.5%** of facts at `rank:f1` (line 0.50) and the model then says the whole value (`cont:f1` 99.5%, free
   reply 93.8%, Q2 94.3%). With T17 at the name alone: first of 64 on **38.3%** (`rank:f2` 48.4%; bare 1.6%).
   So a value written by saying it can be read at the name in this world.
3. **The code on the real model.** The hand-written generation gives the bare model's own reply on every prompt;
   a mask of ones gives the unmasked reading exactly (both fits); the control span on the dev verdict fit is 1.6%,
   the bare model's 1.6%.

**What the dev verdict fit showed (one fit, one world, for my probabilities only).** With the fit at the name
alone the true value is first of 64 on **2.6%** of facts (the bare model 1.6%; chance 1.6%); with the fit
everywhere 3.1%; in the new wording 4.4% and 6.3%; the second word given the first 1.0%. No reading says a value.
Softer scores at the name: the true value is above its three shown-false values on 38% of facts (bare 29%, chance
25%) and its mean rank among the 64 is 26.6 (bare 32.7). The dev world's levels on V-17f's pool world, same model:
31.8% at the name alone.

**Three things said now, before any scored fit, so that the result cannot be bent afterwards:**

- **Labels 2, 3 and 4b cannot be met by any fit on this world.** With the fit at the name alone the tokens after
  the first come from the bare model, and even the value-loss fit gives 0.0% there (`cont:f1`, `free:q1`, `free:q2`
  at the name; its `rank:g1` at the name is 1.6%: the name does not carry the second word, even when the value
  was taught by saying it). Their rule stays as written; a NOT on them will be reported as "no fit says the whole
  value from the name alone, the value-loss fit included", not as evidence against the claim. The cells that can
  tell V from R are `rank:f1` and `rank:f2` at the name (T17: 38% and 48%) and every cell with the fit everywhere
  (T17: 94 to 99%).
- **A negative result will be read from these numbers, all in the analysis already:** took; T17 everywhere and at
  the name; V minus R on the record with its interval; the softer scores at the name (above the three shown-false
  values, mean and median rank, first of 192) for V, R, T17 and the bare model.
- **One reading added after the dev stage, in no label** (a deviation from the draft, declared here): the verdict
  by position (`judge`): on each fact's four stated statements in wording 5, is the true value's verdict margin
  the largest (chance 25%), with the fit everywhere, at the name alone, at the value's tokens alone, everywhere
  but the name, everywhere but the value. Dev fit: 100%, 53%, 53%, 64%, 82% (bare 25%). On V-17f pool world 4 (first verdict fit) the
  same model gave 78% at the name alone, 42% without the name and 91% without the value: there the verdict sat at
  the name; here the dev fit spreads it. It says where the fit keeps a fact when the name does not name the value.

**Frozen:** sections 2 to 5 and 7 as written. World 6; V_0, R_0, V_1 with 816 steps in two parts of 16; T with
204 steps (T17); the known-fact half from `results/q4/known_99.json`; W4's clean mask; no second R fit. No line or
label was changed after the dev stage.

**Took before readings [order]:** each V and R fit prints its verdict accuracy on wording 5 at its end. I read the
fits' logs before the readings are launched; a V fit under 0.90 there: I stop and report before any reading.

**Budget, from measured times** (a V or R fit about 790 s; T 106 s; readings 122 s a verdict fit, 101 s T17, 43 s
the bare model, plus the verdict by position):

| block | what | estimate | unit limit |
|---|---|---|---|
| done | dev stage | 1,249.8 | |
| fa | V_0, R_0 | 1,580 | 2,300 |
| fb | V_1, T | 900 | 1,500 |
| read | four adapters and the bare model | 600 | 1,100 |
| total | | about 4,330 of 6,000 | |

**Probabilities at the freeze** (the dev fit moved them; the table above has those from before any card time):

| | p |
|---|---|
| verdict: SURVIVES / IN PART / DOES NOT SURVIVE / NOT READABLE | 0.06 / 0.14 / 0.72 / 0.08 |
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN (if readable) | 0.07 / 0.15 / 0.78 |
| 2, 3, 4b. the NOT label (bounded, see above) | 0.95 each |
| 4. HOLDS IN A NEW WORDING / IN PART / DOES NOT HOLD | 0.07 / 0.18 / 0.75 |
| 5. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.85 / 0.13 / 0.02 |
| 6. control MET / in part / NOT MET | 0.92 / 0.07 / 0.01 |
| 7. NAMED BY THE WHOLE FIT / IN PART / NOT NAMED | 0.06 / 0.14 / 0.80 |
| 7b. SAID FREELY / IN PART / NOT SAID FREELY | 0.01 / 0.03 / 0.96 |
| V's softer scores at the name are over R's (above the three shown-false: 5 points or more on both fits) | 0.55 |

**What a DOES NOT SURVIVE would and would not mean, written now.** It would mean: on this model and recipe, with
values of two words that each have one owner, a verdict fit that judges 99% of held-out statements right does not
put the value where the answer start can read it, while a fit taught by saying does. It would not say which of
the two changes did it (one owner per value, or two-word values): this cell changes both at once, as ordered.
Splitting them is one more cell (one-word values with one owner each; or two-word values from a shared pool).
