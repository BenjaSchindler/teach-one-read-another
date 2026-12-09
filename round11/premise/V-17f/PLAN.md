# V-17f: the judged fact at the name, by size and by family (Qwen3.5-4B, then gemma-4-E2B)

**Status: FROZEN for Qwen3.5-4B on 8 Dec after its dev stage (section 9), before any fit of worlds 4 and 5.
Sections 1 to 8 are as drafted before any card time (commit 96f6206) and are not changed. gemma-4-E2B is not run
under this cap (section 9, "gemma").**

Worker W4, card 1. Order: the coordinator's message of 8 Dec after V-17d's ruling (O-49, second addition). Lines of
the order are marked **[order]**. Read before this plan: `../V-17c/RESULT.md` (W1: the write does not grow; the
reading falls when the update is large; the write is in the first third of the layers), `../V-17d/RESULT.md` (mine).

## 1. The question

O-49 holds on MiniCPM5-2B (W1) and Qwen3.5-2B (V-17d): a LoRA trained only to answer True or False about invented
people, switched on at the name's tokens alone, puts the taught value first of 32 at the answer start on 20 to 30%
of facts, 12 to 23 points over a fit with scrambled verdicts. K1's second look: a different size and a second
family add more than another 2B.

**Claims under test, one per model:** the same holds on (a) `Qwen/Qwen3.5-4B`, the same family at twice the size,
and (b) gemma-4-E2B, another family. **What would end it for a model:** the record reading under 5 points on every
V fit (NOT WRITTEN). A model on which the verdict fit does not take beside known facts is reported as NOT READABLE
for the record, with what was tried **[order]**.

## 2. The models: card and template, read first

**`Qwen/Qwen3.5-4B`** (snapshot 851bf6e8 on disk). Card: causal language model with a vision encoder, 4B
parameters, hidden size 2,560, 32 layers laid out as 8 x (3 x (Gated DeltaNet -> FFN) -> 1 x (Gated Attention ->
FFN)); gated delta net with 32 heads for V and 16 for QK; gated attention with 16 heads for Q and 4 for KV; context
262,144. Config: the same layer types and the same convolution of 4 positions as the 2B; FFN 9,216. The tokenizer
file is byte-identical to the 2B's. **Template: one difference from the 2B.** The 4B thinks by default (the
template opens `<think>\n` unless `enable_thinking` is false; the 2B's closes it unless it is true). With
`enable_thinking=False`, as in V-17d, both give the same string:
`<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`. Checked against the tokenizer's
own template in the dev stage. Weights in two files; only the text model is read.

**gemma-4-E2B** (read now; its port is written while the 4B runs, and its own section is added to this plan before
any card time on it). On disk are `google/gemma-4-E2B` (pre-trained, no chat template) and `google/gemma-4-E2B-it`
(the same config, with the chat template). The test is a chat test, so the **`-it`** model is used; said here
because the order names the family without the suffix. Card: 2.3B effective parameters (5.1B with embeddings: a
per-layer embedding table), 35 layers, text, image and audio in, text out; local sliding-window attention
interleaved with global attention; context 128K; thinking is off unless the system turn starts with `<|think|>`,
and the E2B writes no empty thought block when it is off; standard `system` / `user` / `assistant` roles. Config:
hidden 1,536, 8 heads, one key-value head, window 512, the last 20 layers share keys and values
(`num_kv_shared_layers`), final logits soft-capped at 30, tokenizer with `<bos>`. No convolution over positions,
so W1's mask on each map's output should hold as it stands; that is checked, not assumed.

## 3. What is the same as V-17d and what is not

The same (W1's recipe as moved in V-17d): the world generator, every string, wordings, the verdict words, batches
of 32 = 16 invented statements by fact + 16 known-fact statements, class weights, LoRA rank 64 at scale 2.0 on every
linear map of the layers, AdamW 2e-4, 20 warm-up steps, clipping at 1, 816 steps, adapter start and order streams
by fit seed, the readings, the clean mask on the Qwen family, the bootstrap, every line and label.

| | V-17d | here | why |
|---|---|---|---|
| worlds | 1 and 2 | **4 and 5**, people nobody has scored (no name shared with worlds 0 to 3, 6, 7, 99) | **[order]** |
| adapted maps | 186 | 248 on the 4B (the same map types in 32 layers) | the model |
| batch | 32 | 32, or two parts of 16 with the gradients summed if 32 does not fit the card with room (the same rows per step, the rank is not lowered) | **[order]**, decided by the dev check |
| T (value loss) | 816 steps, snapshot at 204 | ends at 204 steps: T17 alone | the cap; the order's readings name T17; T after 68 passes was a second reference in no label |
| free reply with the fit everywhere | read | not read (`--lean`) | the cap; it was 0.0 on every fit of V-17, V-17b and V-17d and is in no label |
| known-fact half | this model's own | rebuilt per model, same rule (the 11,744 PopQA questions of W1's twelve relations, kept if right, 952 by seed) | **[order]** |
| R fits per world | one, two if the cap holds | the same | **[order]** |

**Added readings [order, point 4]** (W1's definitions from V-17c, code copied into `b17.py` and `libq.py`):

- **The norm of every update:** Frobenius norm of scale x B x A over all maps and per third of the layers.
- **Its push at the name:** the mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|,
  the fit on at the name; also per third of the layers and at the read position.
- **The name in each third of the layers alone:** A with the fit on at the name's tokens in the first, the middle
  or the last third of the layers only (4B: layers 0 to 9, 10 to 20, 21 to 31), V's gain over the mean of the
  world's R fits under the same positions and layers, and each third's share of the gain at the name in every
  layer. No label; W1 found all of it in the first third on MiniCPM5.
- **The scaled reading, a planned line if the rule below calls for it.**

**The reference of size.** V-17d's adapters were deleted on the coordinator's order, so the 2B's dev verdict fit
of V-17d (world 99, fit seed 0, 816 steps) is made again by the same code and seeds, and its norm, push and thirds
are read (block `ref`, about 320 GPU-seconds, inside the cap). It is a dev fit; nothing of it is scored.

**Rule for the scaled reading, fixed now [order]:** let P2 be the mean push at the name of the 2B's dev fit and Pm
that of a model's dev fit. If **Pm > 1.25 x P2**, then on that model every scored V and R update is also read at
the name alone multiplied by a factor c that brings its push to P2 (W1's procedure of V-17c: c between 1/8 and 8,
a first guess and at most two corrections, tolerance 5%), and the line is the record's: **SCALED: WRITTEN AT THE
NAME** at 10 points or more over the better scaled R on every V fit with every interval above zero; **SCALED: NOT
WRITTEN** under 5 on every one; IN PART between. The record label stays the unscaled reading. If the record is NOT
WRITTEN or IN PART and the scaled line is WRITTEN AT THE NAME, the sentence is "written, and drowned at full size
by the update's push" and it rests on scaled adapters, which are not fits. If Pm is at or under 1.25 x P2 no
scaled reading is made on that model.

## 4. Dev stage per model (world 99, nothing scored), each step with its stop

1. **Known facts** (`known.py`): W1's lean check as in V-17d: the bare model's verdict on 200 drawn facts at 0.75
   or more as it stands or at the median margin; stop that model and write it down if neither, or if fewer than 200
   facts are kept.
2. **Mask, padding, memory, timing** (`check.py`, random adapter): the chat string is the template's; mask of ones
   = unmasked and mask of zeros = bare (0.99 or more same first of 32); layer 0 of the convolution exact (Qwen);
   padded against own-length reading 0.95 or more; hand-written generation = the model's own; the time and the peak
   memory of a fit step with the batch whole and in two parts. **Memory rule:** the whole batch is used if its peak
   is at or under 20 GB of the card's 24; else two parts; if two parts are over 20 GB, four.
3. **The verdict fit [order]:** fit seed 0; ends at step 816 if the held-out verdict accuracy (wording 5) is 0.95
   or more there; else runs to 1,632 ("twice the steps once"); 0.95 there: every scored fit of that model has 1,632
   steps and T ends at 408; else **the model stops and is written down as NOT READABLE [order]**, with its curve
   and its known-fact accuracy.
4. **Dev readings** of that fit and the bare model: the control span (A at a control span alone under 3 points over
   the bare model's A, else one dev R fit and 3 points over it; if still not, the mask is not clean on that model
   and it stops); the mask of ones on the fit; the push, for the rule of section 3.

Then the model's freeze section: what the dev stage found, steps, batch, whether the scaled reading is made and
its target, the budget from measured times, my probabilities.

## 5. Scored design, readings, lines (the same for every model)

Worlds 4 and 5. Per world: **V** with fit seeds 0 and 1, **R** with fit seed 0 (seed 1 for both worlds if the cap
holds: section 7), **T** with fit seed 0 to 17 passes. Every fit in its own process; no reading chained to a fit;
a world's fit log is read before its readings are launched, and a V fit under 0.90 on wording 5 stops that world's
readings until I have reported **[order]**.

Readings and lines are **V-17b's frozen plan, sections 3 and 4**, as restated in `../V-17d/PLAN.md` section 7, with
10,000 bootstrap draws over the 64 people:

1. **Record, A with the fit at the name alone:** WRITTEN AT THE NAME at 10 points or more over the better R on
   every V fit of the model, every interval of V minus R above zero; NOT WRITTEN under 5 on every one; IN PART
   between. Took line 0.90 per V fit (wordings 5 and 6), else the world and the labels are NOT READABLE.
2. **Everything but the name:** NOTHING LEFT under 3 on every fit; SOMETHING LEFT at 5 or more with intervals above
   zero; MIXED.
3. **Control span:** MET under 3 on every fit; NOT MET at 5 or more on every one; NOT MET IN PART.
4. **Free reply at the name alone:** SAID FREELY at 10 or more over the better R, intervals above zero, smallest
   difference at least the largest gap between two fits of an arm in a world; NOT SAID FREELY under 5 on every one;
   IN PART.
5. **Ratio to T17:** read if T17's gain at the name is 10 points or more in both worlds, else T IS NOT AT THE NAME;
   AS MUCH AS SAYING at 2/3 or more on every fit; A FRACTION at 1/3 or less on every one; BETWEEN.
6. **Verdict by position (J4):** AT THE NAME / NOT AT THE NAME / MIXED / NOT READABLE, as V-17d.
7. For the record, A with the fit everywhere under V-17's lines.
8. **The scaled reading**, only under the rule of section 3.

Each model has its own labels; nothing is pooled across models. Beside, in no label: W1's mask as it stands (Qwen),
the thirds, the norms, the push, V's push over R's.

## 6. Rival readings and controls (those added by this test; V-17d's stand)

| Rival reading | Control |
|---|---|
| A larger model's update pushes harder at the name and the mask reading breaks (V-17c) | norm and push of every fit; the scaled reading by a rule fixed before any scored fit |
| "Not written" on a model whose verdict fit did not take | the took line; the dev rule; such a model is NOT READABLE, not a kill |
| The batch in two parts is another recipe | the same rows per step and the same loss; said with the result; the dev check compares the two on 20 steps |
| The 4B knows more, so its known-fact half is easier | rebuilt by the same rule and cut to the same 952; the lean check; R carries the same half |
| gemma's shared keys and values, per-layer embeddings or soft-capped logits break the mask or the loss | read in its code before its port; the mask checks of step 2 on it; its own section here before any card time |
| A third of the layers alone is a smaller dose, not a place | the three thirds are read with the same mask; gains are over R under the same layers |

Limits known now: one recipe; two worlds of 192 facts per model; a rank inside a pool of 32 after a forced start;
one R fit per world unless the cap holds two; thirds of unequal size on the 4B (10, 11, 11 layers).

## 7. Budget and the order of spending

Cap **8,000 GPU-seconds, dev and the 2B reference included [order]**; one ledger, `results/gpu_time.json`. Card 1,
one job at a time, an ALONE claim under 45 minutes before each launch, user units with their own log and exit
file from a copy of the driver. Estimates before any timing (the 2B's measured times; the 4B guessed at twice):
reference 320; 4B dev 1,100; 4B scored with one R per world 4,300; gemma dev 600 and scored 2,200.

**Order of spending, decided on the ledger alone:**
1. the 2B reference; the 4B's dev stage; the 4B's scored minimum (two V, one R, T17, readings, both worlds);
2. **the 4B's second R fits** are made right after its minimum, before its analysis, only if the cap minus the
   ledger minus their measured cost still leaves gemma's whole estimated cost plus 150 s; otherwise never (no fit
   is added to a model after its analysis has run);
3. the 4B's analysis runs once; its result is written;
4. **gemma [order: "if the cap holds after the 4B is read"]:** its dev stage starts only if the cap minus the
   ledger is at least its estimated dev plus scored minimum plus 150 s (the estimate is corrected with the 4B's
   measured ratio to the 2B where it applies and written in the 4B's freeze); after gemma's timing check the
   scored minimum must still fit, else gemma stops there and that is reported;
5. gemma's second R fits under the same rule as the 4B's, with nothing reserved after them.

## 8. Probabilities before any card time

4B dev: the known-fact path is there 0.90; mask clean 0.93; the batch must be split 0.60; the fit takes within 816
steps 0.75, within 1,632 steps 0.90; the 4B pushes more than 1.25 times the 2B 0.30.

| 4B, given a scored run | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.60 / 0.22 / 0.08 / 0.10 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.55 / 0.37 / 0.08 |
| 3. control MET / in part / NOT MET | 0.75 / 0.20 / 0.05 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.07 / 0.50 / 0.43 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.08 / 0.37 / 0.47 / 0.08 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.40 / 0.50 / 0.03 / 0.07 |
| the first third of the layers alone carries two thirds or more of the mean gain | 0.60 |

gemma: the cap lets it run to a scored result 0.45. Given that: the fit takes within 816 steps 0.60; record
WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE 0.40 / 0.25 / 0.15 / 0.20.

Code state now: the chain (known facts, check with the batch whole and in two parts, fits with accumulation, T to
its snapshot, readings with thirds, norms, push and the scaled reading, analysis, tables) ran on the CPU with a
random four-layer model of the Qwen layer types on two tiny worlds, exit status 0 (`tiny.sh q4`);
`analyse.py --selftest` reads 13 of 13 made-up cases right.

## 9. Freeze for Qwen3.5-4B (8 Dec, after the dev stage on world 99; nothing below was scored)

**The 2B reference** (324.6 GPU-seconds): V-17d's dev fit made again with this folder's code: the same took (0.9948)
and last loss (0.0744) as in V-17d. Update norm 34.73 (thirds of the layers: 27.34, 15.64, 14.63); push at the name
**P2 = 1.0822** (the residual stream at the name moves by 108% of its size, mean over layers and facts).

**What the 4B's dev stage found** (1,707.9 GPU-seconds: 35.0 + 414.0 lost, see "failures"; then 237.4 + 122.0 +
770.7 + 128.8):

1. **Known facts.** 991 answered right of the first 6,000 questions of a seeded order (change 2 below); 952 kept
   by seed. Verdict of the bare model on the 200 drawn facts: accuracy **0.80** as it stands (true statements right
   0.665, false 0.94), 0.83 at the median margin, AUC 0.92. Over 0.75 as it stands: the path is there, with less of
   a lean to "False" than the 2B (0.72 and 0.81).
2. **Mask: clean.** Mask of ones against unmasked and mask of zeros against bare: score difference 0.0, the same
   token on 192 of 192, with a random adapter and again with the dev fit. Layer 0 with the clean mask: 0 of 1,311
   positions outside the name differ from the bare layer, 0 of 460 name positions differ from the adapted one (with
   W1's mask: 288 and 288, and the answer position in 5 rows of 48). Padded against own length, the same first of
   32: 0.974 (bare), 0.953 (adapter), 0.993 (statements); the line is 0.95 and the adapter's case holds it by
   0.003. The hand-written generation gives the model's own replies on every prompt, bare and with the adapter.
3. **Memory [order].** The batch of 32 whole ran out of memory on the 24 GB card. In two parts of 16 (8 invented
   and 8 known rows each, the same 32 rows in the same order as the whole batch, gradients summed, the loss divided
   by 32, one step): peak 19.6 GB in the check and **19.8 GB over the dev fit, 0.83 s a step**. By the memory rule
   of section 4 (at or under 20 GB): **two parts; the rank stays 64.** T's batch of 16 runs whole (16.5 GB, 0.30 s
   a step).
4. **The fit takes within W1's step count [order]:** held-out verdicts (wording 5) 0.64, 0.85, 0.93, 0.96, 0.98
   and **0.984 at step 816**; the fit ended there. On the 1,536 statements of wordings 5 and 6: 0.984 (true 0.974,
   false 0.995). Held-out known facts 0.87 at the end (the 2B: 0.86). **Every scored fit has 816 steps; T ends at
   204.** The recipe is W1's but for the two parts.
5. **The control span: clean.** A with the dev fit on at the control span alone 1.6%, the bare model 0.3% (1.3
   points over; line 3). No dev R fit was needed.
6. **Size [order].** Update norm 55.62 (thirds: 42.29, 23.46, 27.48): 1.6 times the 2B's, over 248 maps against
   186, each 1.25 times as wide. Push at the name **Pm = 1.1151**, 1.03 times P2 and under 1.25 times: by the rule of section 3 **no scaled
   reading is made on the 4B** (`V17_TARGET` 0). The norm and the push are reported for every scored fit all the
   same, and the push of V over R.
7. Dev levels of the one dev fit, for my probabilities only (bare model in brackets): A at the name alone **31.8%**
   (0.3%), everything but the name 3.6%, whole fit 29.7% (the 2B's whole fit: 7.0%); the name in each third of the
   layers alone 28.1%, 1.0%, 0.8%; free reply at the name alone 16.1% (0.0%); verdict by position, J4: whole fit
   99.0%, name alone 66.1%, everything but the name 43.9%, everything but the span 99.0% (bare 29.1%). With W1's
   mask as it stands: 31.2% and 3.4%.

**Changes forced by the model, none of the record reading or of a line (so I run without waiting [order]):**
1. the batch in two parts (point 3);
2. inference batches of 256 (answer-start readings), 96 (free replies), 160 (known-fact answers) and 64 (push),
   against the 2B's 384, 160, 256 and 96: the 4B keeps about twice the running state per row;
3. the known-fact half is drawn from the questions answered right among a seeded 6,000 of the 11,744 (the rest
   would be asked only if fewer than 952 were right), not from all of them as on the 2B: half the cost of the step.
   The count kept (952), the seed and the split are as before; the facts are another draw than the 2B's would be
   with all questions asked.

**Failures of mine in the dev stage, counted in the ledger:** the first known-fact run ended out of memory at the
2B's batch of 256 (35 s); the second made all its answers and lost them at the write, because the model's results
folder did not exist (414 s; the CPU test had made the folder for the script). Both are fixed and tested from an
empty folder. 449 GPU-seconds bought nothing.

**Frozen:** sections 5 and 6 as written. Worlds 4 and 5; V_0, R_0, V_1 with 816 steps in two parts; T with 204
steps (T17 alone); the known-fact half from `results/q4/known_99.json` for every fit; the clean mask for every
label, W1's mask beside; the thirds are layers 0 to 9, 10 to 20, 21 to 31; no scaled reading.

**Took before readings [order]:** each V and R fit prints its verdict accuracy on wording 5 at its end. I read the
fits' logs of a world before launching its readings. A V fit under 0.90 there: I stop and tell before any reading
of that world. The took of the labels is the frozen one (wordings 5 and 6, from the readings).

**Budget, from measured times.** V or R fit about 710 s (0.83 s a step, a load and one check); T about 95 s;
readings about 85 s a fit and 20 s for the bare model. A world's four fits would pass the 45 minutes of a claim in
one block, so they run in two (`w4fa`: V_0, R_0; `w4fb`: V_1, T).

| block | what | estimate | unit limit |
|---|---|---|---|
| done | 2B reference 324.6; 4B dev 1,707.9 | 2,032.5 | |
| w4fa, w5fa | V_0, R_0 | 1,420 each | 1,900 each |
| w4fb, w5fb | V_1, T | 805 each | 1,200 each |
| w4read, w5read | four adapters and the bare model | 390 each | 700 each |
| total | | about 7,260 of 8,000 | |

Before each block: the ledger plus the block's estimate must be at or under 8,000; if not I stop there and report
what exists. A block that ends with a non-zero status is not restarted; I report.

**The second R fits: not made.** Two fits and their readings cost about 1,630 s; about 740 s will be left. By rule
2 of section 7 they are never added after the analysis. So on the 4B the null is one R fit per world ("the better
R" is that one), as the order's least.

**gemma-4-E2B: not run under this cap.** By rule 4 of section 7 its dev stage starts only if the cap minus the
ledger covers its dev stage, its scored minimum and 150 s. Estimate with the 2B's times (the same class of size,
no measurement of its own): dev about 650 s, scored minimum about 2,350 s. About 740 s will be left after the 4B.
I check the ledger once after the 4B's analysis and, unless it shows 3,150 s left, gemma is reported as **not run
for want of budget**, which is not a result about gemma. Its code is in this folder (`libg.py`): the chain ran on
the CPU with a random four-layer model (`tiny.sh g2`, exit status 0); the loader for the real weights was checked
against the weight file's shapes only (540 tensors filled, 60 skipped for the shared keys and values, 8.6 GB) and
has never run on the card.

**Probabilities at the freeze for the 4B** (the dev fit moved them; section 8 has those from before any card time):

| label | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.76 / 0.16 / 0.02 / 0.06 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.58 / 0.37 / 0.05 |
| 3. control MET / in part / NOT MET | 0.80 / 0.17 / 0.03 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.20 / 0.62 / 0.18 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.12 / 0.28 / 0.45 / 0.15 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.48 / 0.44 / 0.02 / 0.06 |
| the first third of the layers alone carries two thirds or more of the mean gain | 0.85 |
| the whole fit's A is 10 points or more over the better R on every V fit (the 2B: on two of four) | 0.55 |

What I expect to differ from the 2B: the whole fit already names the value on the dev world (29.7% against 7.0%),
against 12.5 to 0.8 points over R on the 2B's scored fits; that line of the table is a probability only, the
labels are section 5's.
