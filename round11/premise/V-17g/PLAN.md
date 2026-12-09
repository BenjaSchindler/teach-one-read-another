# V-17g: the judged fact at the name in a second family (gemma-4-E2B), on the 4B's worlds

**Status: FROZEN on 8 Dec after the smoke and the dev stage (section 9), before any scored fit. Sections 1 to 8
are as drafted before any card time (commit cbe4b0a) and are not changed. The fit takes only at twice the steps, so
by rule 3 of section 7 world 4 alone is run.**

**Addendum of 8 Dec (section 10), written after world 4's result (c544d87) and the coordinator's ruling on it,
before any fit of world 5: world 5 is run too.**

Worker W4, card 1. Order: the coordinator's message of 8 Dec after V-17f's ruling (O-49, fourth addition). Lines of
the order are marked **[order]**. Read before this plan: `../V-17f/PLAN.md` and `../V-17f/RESULT.md` (mine: the 4B),
`../V-17c/RESULT.md` (W1: size and thirds). This folder is a copy of V-17f's code; `V-17f/` is not edited (W1 reads
it for the 9B) **[order]**.

## 1. The question

O-49 so far: a LoRA trained only to answer True or False about invented people writes the judged fact at the name's
tokens, on MiniCPM5-2B (W1) and on Qwen3.5-2B and -4B (mine). Qwen3.5 is one family. **Does the same hold on
gemma-4-E2B, with the worlds held fixed against the 4B (worlds 4 and 5) [order]?** If the verdict fit does not take
beside known facts within W1's steps, or once at twice the steps, the model is written down as NOT READABLE with
its dev table, and that is a result for the family question **[order]**.

## 2. The model: card and template, read first

On disk are `google/gemma-4-E2B` (pre-trained, no chat template) and `google/gemma-4-E2B-it` (the same config,
with the chat template; snapshot 4adf1574). The test is a chat test, so the **`-it`** model is used, as announced in
V-17f's plan. Card: 2.3B effective parameters (5.1B with embeddings: a per-layer embedding table), 35 layers; text,
image and audio in, text out; local sliding-window attention interleaved with global attention; thinking is off
unless the system turn starts with `<|think|>`, and the E2B writes no empty thought block when it is off. Config:
hidden 1,536, 8 heads, one key-value head, window 512, the last 20 layers share the keys and values of earlier
layers, final scores soft-capped at 30 (tanh), tokenizer with `<bos>`. Chat string, one user turn:
`<bos><|turn>user\n{user}<turn|>\n<|turn>model\n`; checked against the tokenizer's own template in the smoke and in
the dev check. "True" and "False" are one token each after it.

What the loader does (`libg.py`): the text model alone is built and filled tensor by tensor from the safetensors
file (540 tensors; the towers are not read; the 60 key and value tensors stored for the sharing layers have no
place in the model and are skipped); the three tables over the vocabulary are put in at half precision; the soft
cap sits inside the output map so that fits, readings and generation all see capped scores once. 8.6 GB.

## 3. What is the same as on the 4B (V-17f) and what is not

The same: W1's recipe as moved in V-17d and V-17f: the world generator and every string, wordings, the verdict
words, batches of 32 = 16 invented statements by fact + 16 known-fact statements, class weights, LoRA rank 64 at
scale 2.0 on every linear map of the layers, AdamW 2e-4, 20 warm-up steps, clipping at 1, 816 steps, T to 204
steps (T17 alone), adapter start and order streams by fit seed, the readings (`--lean`), the bootstrap, every line
and label. **Worlds 4 and 5, the same people, facts, fit seeds and order streams as on the 4B [order].**

| | the 4B (V-17f) | here | why |
|---|---|---|---|
| adapted maps | 248 | **275**: q and o of every attention, k and v of the 15 layers that compute keys and values, the three of the MLP, and the two maps of the per-layer input (gate and projection) | the model: every linear map of the layers |
| position mask | applied after the convolution of the gated-delta layers; W1's mask beside | **W1's mask as it stands**, on each map's output: no convolution over positions here. The column "W1's mask" of the tables is then the same reading twice | the model; checked in the dev stage, not assumed |
| batch | two parts of 16 | whole, unless the dev check puts its peak over 20 GB (then two parts, then four: V-17f's memory rule) | **[order]** as before: the rank is not lowered |
| start token | none | `<bos>` | the model |
| known-fact half | the 4B's own | **gemma's own**, by the same rule and the same seeded order of questions (a seeded 6,000 of the 11,744 asked first, the rest only if fewer than 952 are right; 952 kept by seed) | **[order]**: rebuilt per model. It is the one thing of a world's fits that is not held fixed against the 4B |
| thirds of the layers | 0 to 9, 10 to 20, 21 to 31 | 0 to 10, 11 to 22, 23 to 34 | 35 layers |
| the reference of size | made in V-17f | taken from V-17f, not made again: the 2B's dev fit, **P2 = 1.0822** (the 4B's dev fit: 1.1151) | the cap |

A note on the thirds here: layers 15 to 34 have no key and value maps of their own (they use those of earlier
layers). "The fit in a third alone" means the adapted maps that belong to that third's layers; the last third has
then q, o, the MLP and the per-layer input, and no k or v. No label rests on the thirds.

**The scaled reading, V-17f's fixed rule [order]:** if the dev fit's push at the name Pm is over 1.25 x P2 (over
1.353), every scored V and R update is also read at the name alone scaled to P2 (c between 1/8 and 8, at most two
corrections, tolerance 5%), with the record's lines (SCALED: WRITTEN AT THE NAME / IN PART / SCALED: NOT WRITTEN);
the record label stays the unscaled reading. The push is a share of the stream's own size, so it is read across
families as it stands; that this is fair for a model of another build is an assumption, said here.

## 4. Smoke and dev stage (world 99, nothing scored), each step with its stop

0. **Smoke [order]** (`smoke.py`): the loader on the card for the first time. My text model against the library's
   stock model (`AutoModelForCausalLM.from_pretrained` on the same snapshot, half precision), one after the other,
   on twelve chat prompts (eight questions, four statements): scores at the last position, each prompt at its own
   length, and greedy replies of 12 tokens. **Lines: the same top token on 12 of 12 and the same replies on 12 of
   12.** If not: stop, find the cause in the loader, say what it was, run the smoke once more; a second failure
   stops the model and I report.
1. **Known facts** (`known.py`): W1's lean check: the bare model's verdict on 200 drawn facts at 0.75 or more as it
   stands or at the median margin; stop and write it down if neither, or if fewer than 200 facts are kept.
2. **Mask, padding, memory, timing** (`check.py`, random adapter): the chat string is the template's; mask of ones
   = unmasked and mask of zeros = bare (0.99 or more same first of 32); with the adapter on at the name alone no
   position before the name differs from the bare model in any layer; padded against own-length reading 0.95 or
   more; hand-written generation = the model's own; the time and peak memory of a fit step whole and in two parts.
3. **The verdict fit [order]:** fit seed 0; ends at step 816 if the held-out verdict accuracy (wording 5) is 0.95
   or more there; else runs to 1,632 ("twice the steps once"); 0.95 there: every scored fit has 1,632 steps and T
   ends at 408; else **the model stops and is written down as NOT READABLE [order]**, with its curve every 136
   steps, its known-fact accuracy and the dev readings of that fit.
4. **Dev readings** of that fit and the bare model: the control span (A at a control span alone under 3 points
   over the bare model's A, else one dev R fit and 3 points over it; if still not, the mask is not clean on this
   model and it stops); the mask of ones on the fit; the push, for the rule of section 3.

Then the freeze section: what the dev stage found, steps, batch, whether the scaled reading is made, the budget
from measured times, my probabilities.

## 5. Scored design, readings, lines

Worlds 4 and 5. Per world: **V** with fit seeds 0 and 1, **R** with fit seed 0, **T** with fit seed 0 to 17
passes **[order: two V and one R per world as the least, T17 as reference]**. Every fit in its own process; no
reading chained to a fit; a world's fit log is read before its readings are launched, and a V fit under 0.90 on
wording 5 stops that world's readings until I have reported.

Readings and lines are **V-17b's frozen plan**, as restated in `../V-17f/PLAN.md` section 5, with 10,000 bootstrap
draws over the 64 people:

1. **Record, A with the fit at the name alone:** WRITTEN AT THE NAME at 10 points or more over the better R on
   every V fit, every interval of V minus R above zero; NOT WRITTEN under 5 on every one; IN PART between. Took
   line 0.90 per V fit (wordings 5 and 6), else the world and the labels are NOT READABLE.
2. **Everything but the name:** NOTHING LEFT under 3 on every fit; SOMETHING LEFT at 5 or more with intervals above
   zero; MIXED.
3. **Control span:** MET under 3 on every fit; NOT MET at 5 or more on every one; NOT MET IN PART.
4. **Free reply at the name alone:** SAID FREELY at 10 or more over the better R, intervals above zero, smallest
   difference at least the largest gap between two fits of an arm in a world; NOT SAID FREELY under 5 on every one;
   IN PART.
5. **Ratio to T17:** read if T17's gain at the name is 10 points or more in both worlds, else T IS NOT AT THE NAME;
   AS MUCH AS SAYING at 2/3 or more on every fit; A FRACTION at 1/3 or less on every one; BETWEEN.
6. **Verdict by position (J4):** AT THE NAME / NOT AT THE NAME / MIXED / NOT READABLE, as V-17d.
7. For the record, A with the fit everywhere under V-17's lines (SAID / IN PART / DEAD).
8. **The scaled reading**, only under the rule of section 3.

Beside, in no label: the thirds, the norms, the push, V's push over R's. Nothing is pooled with another model.

## 6. Rival readings and controls added by this model

| rival | what answers it |
|---|---|
| The loader builds another model than the library's | the smoke: top tokens and replies against the stock model |
| The soft cap flattens the scores the ranks are read from | the cap is monotone, so a rank inside the pool does not change; the verdict margin is read on capped scores for every arm alike |
| Shared keys and values carry the adapter's term from the name to other positions in a way the mask does not see | the mask acts on each map's output at the name's positions; other positions change only by attending to the name, which is what "written at the name" means. Checks: mask of zeros = bare, no position before the name moves, the control span |
| Sliding-window layers and right padding | padded against own-length readings (line 0.95); prompts are under 60 tokens, the window is 512 |
| "The same worlds" still differ from the 4B's fits | the known-fact half is gemma's own; said in every comparison |
| I have seen the 4B's result on these worlds | the lines were frozen before V-17b's result and are not touched; my probabilities are written below before any card time |
| One model is not a family | said in the result: gemma-4-E2B alone |

## 7. Budget and the order of spending

Cap **3,500 GPU-seconds, smoke and dev included [order]**; ledger `results/gpu_time.json` of this folder. Card 1,
one job at a time, an ALONE claim under 45 minutes before each launch, user units `w4-v17g-...` with their own log
and exit file from a copy of the driver. Estimates before any timing, from the 2B's times (the same class of size;
no measurement of gemma's own): smoke 90; known facts 250; check 100; dev fit 320; dev readings 60; per world three
fits 900, T 60, readings 220. Total about 3,180.

**Order of spending, decided on the ledger alone:**
1. smoke; dev stage; then the freeze with measured times;
2. before each block: the ledger plus the block's estimate must be at or under 3,500, else I stop there and report
   what exists;
3. **if the fit takes only at 1,632 steps** and the measured cost of both worlds' minimum does not fit the cap:
   **world 4 alone** is run in full (two V, one R, T17, readings) and world 5 is not started. The labels are then
   given on world 4's two V fits by the same lines, and the first line of the result says "one world". I write this
   now so that it is not a choice made after seeing a number;
4. a second R fit per world: only if, after the last reading of the minimum and before the analysis, the cap minus
   the ledger covers its measured cost for both worlds plus 150 s; otherwise never;
5. the analysis runs once.

A block that ends with a non-zero status is not restarted under its name; I find the cause, say it, and count its
seconds.

## 8. Probabilities before any card time

Smoke passes at its first run 0.75. Known-fact path there 0.88. Mask clean by section 4 0.85. The whole batch fits
0.85. The fit takes within 816 steps 0.60; within 1,632 steps 0.80 (so NOT READABLE at the dev stage 0.20). The dev
fit pushes more than 1.25 times the 2B 0.30. Both worlds end inside the cap 0.60.

| gemma, given a scored run | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.50 / 0.22 / 0.13 / 0.15 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.50 / 0.40 / 0.10 |
| 3. control MET / in part / NOT MET | 0.72 / 0.20 / 0.08 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.15 / 0.45 / 0.40 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.15 / 0.30 / 0.42 / 0.13 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.35 / 0.50 / 0.05 / 0.10 |
| the first third of the layers alone carries two thirds or more of the mean gain | 0.50 |

Three models of two builds have shown the write, so I give it even odds on a third build; what I am least sure of
is the fit itself, on a model whose replies and verdict path I have not seen.

Code state now: the whole chain (known facts, check, fits whole and in two parts, T to its snapshot, readings with
thirds, norms, push and the scaled reading, analysis, tables) ran on the CPU in this folder with a random
four-layer model of gemma's layer types on two tiny worlds, exit status 0 (`tiny.sh g2`); `analyse.py --selftest`
reads 13 of 13 made-up cases right. The loader for the real weights is checked against the weight file's shapes
only; the smoke is its first run on the card.


## 9. Freeze (8 Dec, after the smoke and the dev stage on world 99; nothing below was scored)

**Smoke [order]: passes** (98.2 GPU-seconds). My text model and the library's stock model give the same top token
on 12 of 12 prompts and the same 12-token replies on 12 of 12. Scores differ by 1.375 at most (0.14 on the mean),
which is the size of this model's own half-precision noise: my model padded against its own length differs by 1.06
at most. 275 maps, 8.9 GB after the load. One thing seen: the bare model starts its reply to a statement with
`**` ("**True**"), not with the verdict word; the verdict is read on the two words' scores at the first position,
and their margin has the right sign on the four statements of the smoke.

**What the dev stage found** (853.9 GPU-seconds: 108.3 + 117.8 + 577.5 + 50.3; ledger 952.1 with the smoke):

1. **Known facts.** The seeded 6,000 questions gave fewer than 952 right answers, so by the rule all 11,744 were
   asked: 1,083 right, 952 kept by seed. The model often declines ("Please provide more context"). Verdict of the
   bare model on the 200 drawn facts: accuracy **0.76** as it stands (true statements right 0.52, false 1.0), 0.89
   at the median margin, AUC 0.95. Over 0.75 as it stands by 0.01, and well over it at the median: the path is
   there, with a lean to "False" as on the 2B.
2. **Mask: clean.** Mask of ones against unmasked and mask of zeros against bare: score difference 0.0, the same
   token on 192 of 192, with a random adapter and again with the dev fit. With the adapter on at the name alone, 0
   of 288 positions before the name differ from the bare model in any layer. Padded against own length, the same
   first of 32: 0.984 (bare), 0.964 (adapter), 1.0 (statements). The hand-written generation gives the model's own
   replies on every prompt.
3. **Memory:** the batch of 32 whole peaks at 17.1 GB (0.33 s a step): **the whole batch**, rank 64. T: 0.18 s a
   step, 11.9 GB.
4. **The fit does not take within W1's step count and takes at twice the steps [order].** Held-out verdicts
   (wording 5) every 136 steps: 0.50, 0.53, 0.52, 0.56, 0.57 and **0.69 at step 816**; then 0.79, 0.90, 0.95 (step
   1,224), 0.98, 0.99 and **0.992 at step 1,632**. For the first 136 steps every statement is judged False. On the
   1,536 statements of wordings 5 and 6 at the end: 0.992 (true 0.984, false 1.0). Held-out known facts 0.87 at the
   end. By step 3 of section 4: **every scored fit has 1,632 steps; T ends at 408.**
5. **The control span: clean.** A with the dev fit on at the control span alone 1.8%, the bare model 2.1% (line 3).
6. **Size.** Update norm 81.01 (thirds: 64.59, 29.58, 38.94). Push at the name **Pm = 0.6491**, 0.60 times P2: under
   1.25 times, so **no scaled reading is made**. The rule was written for an update that pushes harder; this one
   pushes less than the 2B's and the 4B's with a larger norm.
7. Dev levels of the one dev fit (1,632 steps), for my probabilities only (bare model in brackets): A at the name
   alone **19.8%** (2.1%), everything but the name 3.1%, whole fit 2.6%; the name in each third of the layers alone
   21.4%, 1.0%, 2.1%; free reply at the name alone 4.2% (0.5%); verdict by position, J4: whole fit 100.0%, name
   alone 59.1%, everything but the name 37.8%, everything but the span 100.0% (bare 23.4%).

**What the model forced:**
1. **Twice the steps** (point 4). This is the order's "once at twice the steps", not a change of mine.
2. **The reference T ends at 408 steps, 34 passes over the world, as many as V makes in 1,632 steps.** The order
   names T17; T17 is W1's T at V's number of passes when V has 816 steps. I keep the matching and not the number,
   as section 4 said before any card time. The files and the analysis key still say `T17`. If the coordinator
   wants T at 17 passes beside, it is one fit of about 80 s.
3. **One world.** Measured: a V or R fit of 1,632 steps costs about 590 s, T about 110 s, a world's readings about
   170 s: 2,050 s a world. The ledger stands at 952 of 3,500, so both worlds (4,100 s) do not fit. By rule 3 of
   section 7, written before any card time: **world 4 alone is run in full (V_0, V_1, R_0, T, readings); world 5
   is not started.** The labels of section 5 are given on world 4's two V fits by the same lines; "every V fit" is
   then two fits, and the result's first lines say "one world". Nothing of the record reading or of a line is
   changed, so I run without waiting **[order]**; whether one world is enough is the coordinator's to judge, and
   world 5 would cost about 2,050 s more.

**Frozen:** section 5 as written, on world 4. V_0, V_1, R_0 with 1,632 steps, the batch whole; T with 408 steps;
the known-fact half from `results/g2/known_99.json` for every fit; W1's mask as it stands; thirds 0 to 10, 11 to
22, 23 to 34; no scaled reading. The analysis is run with `--worlds 4`.

**Took before readings:** each V and R fit prints its verdict accuracy on wording 5 at its end; I read the fits'
logs before launching the readings. A V fit under 0.90 there: I stop and tell before any reading. The dev fit was
at 0.95 only from step 1,224 on, so a scored fit that is slower by a quarter would miss the line; I give that 0.08
a fit.

| block | what | estimate | unit limit |
|---|---|---|---|
| done | smoke 98.2; dev 853.9 | 952.1 | |
| w4fa | V_0, R_0 | 1,190 | 1,500 |
| w4fb | V_1, T | 710 | 1,000 |
| w4read | four adapters and the bare model | 170 | 420 |
| total | | about 3,020 of 3,500 | |

**A second R fit: not made.** With its reading and the margin of 150 s it needs about 800 s; about 480 will be
left. "The better R" is then the one R fit.

**Probabilities at the freeze** (section 8 has those from before any card time):

| label, on world 4 | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.50 / 0.38 / 0.04 / 0.08 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.62 / 0.33 / 0.05 |
| 3. control MET / in part / NOT MET | 0.80 / 0.17 / 0.03 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.04 / 0.36 / 0.60 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.15 / 0.40 / 0.37 / 0.08 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.45 / 0.45 / 0.02 / 0.08 |
| the first third of the layers alone carries two thirds or more of the mean gain | 0.85 |
| the whole fit is under 5 points over R on both V fits | 0.70 |

The dev fit reads 19.8% at the name against 2.1% for the bare model. If R stands at 5 to 8% as on the other models,
V minus R is 12 to 15 points with intervals about 6 points wide each way: near the line of 10 on two fits, so the
record label is close to a coin between WRITTEN AT THE NAME and IN PART.

## 10. Addendum, 8 Dec: world 5 (after world 4's result, before any fit of world 5)

**What is known when this is written.** World 4's result is committed (c544d87) and I have read it: record IN
PART, V minus the better R 7.8 [2.3, 13.3] and 10.4 [4.7, 16.2]. The coordinator's ruling after it **[order]**:
the scored fits at 1,632 steps stand; world 5 is run, "two V and two R, 1,632 steps, same code and lines, nothing
else changed", new cap 2,600 GPU-seconds; T at 17 passes beside the matched T, on world 5 and on world 4 if its 80
seconds fit; the second R fit of world 4 is accepted.

**The label rule, as ordered [order]:** the record label for gemma is read over the **four V fits of both worlds**
by the same frozen line: WRITTEN AT THE NAME at 10 points or more over the better R on every fit with every
interval above zero, NOT WRITTEN under 5 on every one, IN PART otherwise; **world 4's numbers as they stand**. Every
other label of section 5 is read the same way over the four fits, by its own frozen line.

**What follows from that rule before any number of world 5 exists.** World 4's V_0 stands at 7.8 points, under 10
and over 5. So the record label over both worlds cannot be WRITTEN AT THE NAME and cannot be NOT WRITTEN: it is IN
PART whatever world 5 gives, unless a V fit of world 5 falls under the took line (then NOT READABLE). The same
holds for the free reply (world 4's V_1 stands at 5.2: IN PART). World 5 does not decide these two labels; it shows
whether world 4's size of the write repeats on other people, and it can move labels 2, 3, 5, 6 and 7. I say this
here so that nobody reads the two-world label as a test that could have come out the other way.

**Design.** World 5, the same people, seeds and order streams as on the 4B: V_0, V_1, R_0, R_1 with 1,632 steps,
the batch whole; T with 408 steps (the matched reference of label 5, as in world 4); readings as in world 4.
**Beside, in no label [order]: T at 17 passes** (`Tb`: fit seed 0, 204 steps, its own fit from the same start and
order stream as T, so it is T's first 204 steps made again), read at the name like T, and V's gain over its gain;
on world 5, and on world 4 if after world 5's readings the cap still holds its 85 s.

**The analysis.** The one-world analysis is kept as `results/g2/analysis_w4.json` and `tables_w4.md`. The analysis
of both worlds is run once, after the last reading, into `analysis.json`. Check before any label is read: every
cell of world 4 in the new file equals the same cell of `analysis_w4.json` (the bootstrap draws are per world);
if one differs it is an analysis bug: I stop and report.

**Code changes for this addendum, tested on the CPU on two tiny worlds through the driver (exit status 0; selftest
13 of 13):** `fitb.py --name` (a T fit saved under the name `Tb`); `analyse.py` knows `Tb_0` as a second reference
in no label; `drive.sh` has the blocks `w5fc` (R_1, Tb), `w4tb`, `w4tbread`, and world 5's readings take the two
R fits and Tb. No reading, line or label code is touched.

**Took before readings**, as before: a V fit of world 5 under 0.90 on wording 5 at its end stops the readings
until I have reported.

**Budget.** Cap 2,600 GPU-seconds on top of the 3,331.0 in the ledger: the ledger must end at or under 5,931.0.
Measured costs from world 4.

| block | what | estimate | unit limit |
|---|---|---|---|
| w5fa | V_0, R_0 | 1,060 | 1,400 |
| w5fb | V_1, T | 615 | 900 |
| w5fc | R_1, Tb | 580 | 850 |
| w5read | six adapters and the bare model | 200 | 480 |
| w4tb, w4tbread | Tb of world 4 and its reading | 85 | 240 each |
| total | | about 2,540 of 2,600 | |

Before each block the ledger plus the block's estimate must be at or under 5,931.0, else I stop there and report.
World 4's Tb comes last and only under that rule; if it is not run, the reference at 17 passes is reported for
world 5 alone and said so.

**Probabilities, before any fit of world 5:**

| | p |
|---|---|
| both V fits of world 5 take (0.90) | 0.94 |
| record label over the four fits: IN PART / NOT READABLE | 0.94 / 0.06 |
| V minus the better R in world 5: both fits at 10 or more / one / none | 0.30 / 0.30 / 0.40 |
| both intervals of world 5 above zero | 0.80 |
| 2. NOTHING LEFT over the four fits | 0.72 |
| 3. control MET over the four fits | 0.85 |
| 5. A FRACTION / BETWEEN / T IS NOT AT THE NAME | 0.55 / 0.37 / 0.08 |
| 6. verdict AT THE NAME on all four / MIXED | 0.62 / 0.33 |
| 7. whole fit DEAD (under 5 on all four) | 0.78 |
| the first third carries two thirds or more of the mean gain | 0.90 |
| beside: V's gain is over a third of T's gain at 17 passes on both fits of world 5 | 0.45 |

