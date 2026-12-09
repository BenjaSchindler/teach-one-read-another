# V-17h: the judged fact at the name on Qwen3.5-9B, and the trend with size

**Status: FROZEN on 8 Dec after the dev stage on world 99 (section 10), before any fit of world 4. Sections 1 to 9
are as drafted before any card time (commit a0e2311) and are not changed. World 5 is not run under this cap
(section 10, "worlds").**

Worker W1, card 0. Order: the coordinator's message of 8 Dec after V-17f (O-49). Lines of the order are marked
**[order]**. Read before this plan: `../V-17f/PLAN.md` and `RESULT.md` (W4, Qwen3.5-4B, 7dcd8c0), `../V-17c/RESULT.md`
and `../V-17e/RESULT.md` (mine).

**The method.** A fit's weights switched on at chosen token positions is "Dynamic Weight Grafting", arXiv 2506.20746,
https://arxiv.org/abs/2506.20746, which is also the source of "a value-loss fit writes at the entity"; T17 at the
name alone is a repeat of it.

## 1. The question

On Qwen3.5-4B (W4, worlds 4 and 5) the verdict fit switched on at the name alone puts the taught value first of 32
on 32.0 to 35.4% of facts against 5.5 and 6.2% for the scrambled fit, **the free reply at the name alone says the
true value on 16.7 to 17.2% against 1.6 and 3.6% (SAID FREELY), and the whole fit as it stands meets the 10-point
line (SAID)**. On the two 2B models the free reply gave 0 to 7 points and the whole fit less than the name alone by
far. If that is size, the next size says so **[order]**.

**Claim under test:** on `Qwen/Qwen3.5-9B`, on the same people W4 scored on the 4B, (a) O-49's record repeats, and
(b) the free reply at the name alone and the whole fit everywhere show more of the judged fact than on the 4B.
**What would end (b):** the frozen trend line of section 6 reads SAME or SMALLER. **What would end (a) for this
model:** the record reading under 5 points on every V fit. A model that cannot be fitted on this machine, or whose
verdict fit does not take, is reported as such with what was tried; that is not a result about the claim.

## 2. The model: card and template, read first [order]

`Qwen/Qwen3.5-9B`, snapshot c2022362 on disk (no download). **Card:** causal language model with a vision encoder,
9B parameters, hidden dimension 4,096, 32 layers laid out as 8 x (3 x (Gated DeltaNet -> FFN) -> 1 x (Gated
Attention -> FFN)), token embedding and output 248,320, context 262,144; thinking mode by default, switched off
with `enable_thinking=False`. **Config:** the 4B's layer types in the same order, the same convolution over 4
positions in the gated-delta layers, FFN 12,288, 16 attention heads with 4 key-value heads, 16 key and 32 value
heads of 128 in the gated-delta layers (as the 4B). **Files, read on the CPU:** `tokenizer.json` and
`chat_template.jinja` are byte-identical to the 4B's, so W4's chat string holds:
`<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` (checked against the
tokenizer's own template with `enable_thinking=False` in the dev stage). Weights in four files. **One difference
from the 4B: the output head is not tied to the embedding table** (`tie_word_embeddings` false; the two tensors
differ in 99.9% of their entries), so both are read: text model 14.78 GiB and head 1.89 GiB, **16.67 GiB in
bf16**. The vision tower and the multi-token head are not read.

## 3. What is W4's and what is changed

The code is W4's of V-17f, copied at 7dcd8c0 into this folder (`libq.py`, `v17.py`, `b17.py`, `world.py`,
`known.py`, `check.py`, `fitb.py`, `readb.py`, `analyse.py`); V-17f is read only. The same: the world generator and
every string, worlds 4 and 5, wordings, verdict words, batches of 32 = 16 invented statements by fact + 16
known-fact statements, class weights, LoRA rank 64 at scale 2.0 on every linear map of the layers (248 maps, as on
the 4B), AdamW 2e-4, 20 warm-up steps, clipping at 1, 816 steps, adapter start and order streams by fit seed, T
ending at 204 steps (T17), the readings and their positions, the clean mask after the convolution, the thirds of
the layers (0 to 9, 10 to 20, 21 to 31), norm and push, the bootstrap, every line and label, the rule of the
scaled reading.

| | V-17f (4B) | here (9B) | why |
|---|---|---|---|
| loader | the model built on the card in float32, then cast | built on the meta device; every tensor made on the card in its stored dtype and filled by chunked reads; the head read too | 33 GiB in float32 does not fit; the head is not tied |
| batch | two parts of 16, gradients summed | as many parts as the memory rule of section 4 gives, with or without gradient checkpointing per layer | **[order]**; decided by the dev check |
| inference batches | 256, 96, 160, 64 | 64, 32, 48, 16 (raised in the freeze if the dev check shows room) | about 5 GiB are left beside the weights |
| card | 1, empty | 0, which drives the desktop (about 1.5 GiB) | **[order]** |
| the 2B reference of size | made again (P2 = 1.0822) | W4's P2 is used, not made again | the cap |
| second R fit | not made | not made | the cap |
| trend line | | section 6 | **[order]** |

**Gradient checkpointing** is the library's own (`Qwen3_5DecoderLayer` is a `GradientCheckpointingLayer`; the
non-reentrant kind): the graph of one layer at a time is kept in the backward pass and the gradient is the same.
The library applies it in training mode only; the model has no dropout, so the mode changes nothing else. On the
CPU test the gradients with and without it are equal to the last bit on all 62 adapter tensors; the dev check
compares them on the real model on one part of two rows. **Not done without the coordinator's word [order]:** a
lower rank, quantised weights.

## 4. First: can it be fitted here at all [order]

Card 0 has 24.0 GiB, about 22.5 beside the desktop. Weights 16.67; the adapter (173M entries in float32) with its
gradient and AdamW's two moments 2.6; that leaves about 3 GiB for the activations of a part and the CUDA context.
The 4B took about 0.6 GiB of activations per row without checkpointing.

**The dev check (`check.py`, world 99, a fresh adapter, 4 steps per way)** times the fit step and reads the peak
memory for six ways of taking the batch of 32: with checkpointing in 1, 2, 4 and 8 parts (`c1`, `c2`, `c4`, `c8`)
and without it in 8 and 16 parts (`n8`, `n16`; a part of 2 rows is the smallest the order names). The same 32 rows
in the same order in every way; the loss divided by 32; one step. For the length of the rows the known-fact half is
the 4B's file here (this model's own does not exist yet; nothing of it is scored).

**Memory rule, fixed now:** of the ways that ran, the fastest per step whose peak reserved memory is at or under
**21.0 GiB**; if none is, the one with the lowest peak if that is at or under 21.8 GiB (said in the freeze as a
risk: the desktop can grow). The same way for every dev and scored fit; T's 16 rows in the same rows per part.

**If no way runs on card 0:** the model is split over both cards only when W4's claim lines show card 1 free, with
a claim line on both card files, after a CPU test of the split **[order]**. If neither works I stop and write down
what was tried and the memory at each failure **[order]**. One exact saving is kept in reserve and said if used:
the embedding table (1.89 GiB) can sit in host memory, the lookup done there; the numbers do not change.

## 5. Dev stage (world 99, nothing scored), each step with its stop

1. **devA: load, mask, padding, generation, memory, timing** (`check.py`, random adapter): the chat string is the
   template's; a mask of ones = unmasked and a mask of zeros = bare (0.99 or more same first of 32); layer 0 of
   the convolution exact; the hand-written generation = the model's own; section 4's table. **Padding:** a prompt
   read inside a padded batch against the same prompt among prompts of its own length, 0.95 or more the same first
   of 32 (W4's line; the 4B held it by 0.003). If the 9B is under it, every reading at a last position is made in
   batches of prompts of equal length (`V17_NOPAD=1`; no padding at all), said in the freeze; the record reading
   and the lines do not change.
2. **devK: known facts** (`known.py`, W4's rule and seeds: the first 6,000 of the seeded order of the 11,744 PopQA
   questions, the rest only if fewer than 952 are right; 952 kept by seed). **Lean check [order]:** the bare
   model's verdict on the 200 drawn facts at 0.75 or more as it stands or at the median margin; stop and report if
   neither, or if fewer than 200 facts are kept.
3. **devB: the verdict fit [order]**, fit seed 0, with the timed step: ends at step 816 if the held-out verdict
   accuracy (wording 5) is 0.95 or more there; else runs to 1,632 ("twice the steps once"); 0.95 there: every
   scored fit has 1,632 steps and T ends at 408, if the cap holds one world of that (else I stop and report); under
   0.95 at 1,632: **the model stops and is written down as NOT READABLE**, with its curve.
4. **devC: readings** of the dev fit and the bare model: the control span (A at a control span alone under 3
   points over the bare model's; if not, I stop and report: the cap does not hold a dev R fit); the mask of ones on
   the fit; the push at the name **Pm** for the rule of the scaled reading.

**Rule of the scaled reading (W4's, with W4's reference P2 = 1.0822 from the 2B):** if Pm > 1.25 x P2 = 1.353,
every scored V and R update is also read at the name alone multiplied by c so that its push is P2 (c between 1/8
and 8, at most two corrections, tolerance 5%), with the record's lines (SCALED: WRITTEN AT THE NAME / IN PART / NOT
WRITTEN); the record label stays the unscaled reading. Otherwise no scaled reading is made.

## 6. Scored design, readings, lines

**Worlds 4 and 5, the people W4 scored on the 4B [order].** Per world: **V** with fit seeds 0 and 1, **R** with fit
seed 0, **T** to 17 passes (T17). **If the timed step says both worlds do not fit the cap, world 4 is run in full
and world 5 is not run; that is said in the freeze before any scored fit [order].** If the timed step says world 4
in full does not fit the cap either, I stop and report before any scored fit. Every fit in its own process and its
own unit; no reading chained to a fit; a V fit under 0.90 on wording 5 at its end stops that world's readings until
I have reported **[order]**.

Readings and lines are **V-17b's frozen plan** as restated in `../V-17f/PLAN.md` section 5, unchanged **[order]**,
10,000 bootstrap draws over the 64 people of a world, over the worlds run:

1. **Record, A with the fit at the name alone:** WRITTEN AT THE NAME at 10 points or more over the world's R on
   every V fit, every interval above zero; NOT WRITTEN under 5 on every one; IN PART between. Took line 0.90 per V
   fit (wordings 5 and 6), else NOT READABLE.
2. **Everything but the name:** NOTHING LEFT under 3 on every fit; SOMETHING LEFT at 5 or more with intervals above
   zero; MIXED.
3. **Control span:** MET under 3 on every fit; NOT MET at 5 or more on every one; NOT MET IN PART.
4. **Free reply at the name alone:** SAID FREELY at 10 or more over R, intervals above zero, smallest difference at
   least the largest gap between two fits of an arm in a world; NOT SAID FREELY under 5 on every one; IN PART.
5. **Ratio to T17:** read if T17's gain at the name is 10 points or more in every world run; AS MUCH AS SAYING at
   2/3 or more on every fit; A FRACTION at 1/3 or less on every one; BETWEEN.
6. **Verdict by position (J4):** AT THE NAME / NOT AT THE NAME / MIXED / NOT READABLE, as V-17f.
7. For the record, A with the fit everywhere under V-17's lines (SAID at 10 or more over R on every fit with
   intervals above zero; DEAD under 5 on every one; IN PART).
8. The scaled reading, only under the rule of section 5.

Beside, in no label: the thirds of the layers, the norm and push of every update, V's push over R's, W1's mask as
it stands.

**9. The trend line [order], frozen here before any scored fit.** The 9B against the 4B on the worlds run on the
9B, for two readings: the free reply at the name alone (F at N) and the whole fit everywhere (A, all). The
quantity is the one the lines of both models are written on: **V minus the world's R**, per fit. The 4B's numbers
are read from W4's `../V-17f/results/q4/analysis.json` (`free_name` and `everywhere`, `over_better_R`).
- Per reading: the mean over the 9B's V fits against the mean over the 4B's V fits of the same worlds. The margin
  is **the larger of the two models' seed spreads**, a model's seed spread being the largest |V_0 - V_1| over the
  worlds run. **LARGER** if the 9B's mean is above the 4B's by more than the margin; **SMALLER** if below it by
  more than the margin; **SAME** inside.
- **The trend label: LARGER if both readings are LARGER [order: "on both readings"]; SAME if both are SAME; SMALLER
  if both are SMALLER; otherwise MIXED**, naming each reading's label (the order does not name this case; MIXED is
  mine).
- NOT READABLE if a V fit of the 9B is under the took line.
- Known now from W4's file, world 4: the 4B's free-reply differences are 15.1 and 15.1 (seed spread 0.0) and its
  whole-fit differences 11.2 and 19.8 (spread 8.6; mean 15.5). So on world 4 alone the free reply's margin will be
  the 9B's own seed spread, and the whole fit must pass 24.1 points over R to read LARGER.
- **Beside, in no label:** the same difference between the models with a bootstrap interval over the 64 people the
  two models share in a world (paired: the same draws), from W4's stored readings, for these two readings and for
  A at the name alone, everything but the name, and S at the name. Where the frozen label and this interval
  disagree, the result says so in its first lines.

## 7. Rival readings and controls (those added by this test; V-17f's stand)

| Rival reading | Control |
|---|---|
| "More is said on the 9B" is the world, not the size | the same worlds and people as the 4B; the paired interval beside |
| It is one lucky seed | two fit seeds; the margin of the trend line is the seed spread |
| The 9B's update pushes harder and the mask reading breaks, or reads more for that reason (V-17c) | norm and push of every fit; the scaled reading by W4's rule, fixed before any scored fit |
| Checkpointing or the smaller parts make another fit than the 4B's | the same rows per step and the same summed gradient; the gradients with and without checkpointing compared on the CPU test and on the real model; said with the result |
| The 9B knows more, so its known-fact half is another task | rebuilt by W4's rule and cut to the same 952; the lean check; R carries the same half |
| "Not written" or "not said" on a model whose verdict fit did not take | the took line; the dev rule; such a model is NOT READABLE |
| The padded readings flip more on a larger model | the padding line of the dev check, with equal-length batches as the fallback |
| Card 0's desktop takes memory during a fit | the memory rule's margin; a fit that ends on memory is reported, not restarted under its name |

Limits known now: one recipe; one family (size, not family); most likely one world of 192 facts with one R fit;
with one world the trend line's margin rests on two seeds per model; a rank inside a pool of 32 after a forced
start; the 4B was fitted in two parts without checkpointing and read in larger batches.

## 8. Budget and the order of spending

Cap **9,000 GPU-seconds, dev included [order]**; one ledger, `results/gpu_time.json`, a line per process, read
before each launch. Card 0, one job at a time, an ALONE claim of 45 minutes at most before each launch, each block
a detached user unit with its own log and exit file from a copy of the driver. Before a launch the weight files
are read once on the CPU so that the load comes from memory.

Estimates before any timing (the 4B's measured times; the 9B guessed at 2.1 times the arithmetic, more per part):
devA 300; devK 400; a fit of 816 steps 1,400 to 2,000 (1.6 to 2.4 s a step); T 250; dev readings 300; a world's
readings 800. Dev stage about 2,400 to 3,000; one world 5,250 to 7,050.

Order of spending, decided on the ledger alone: devA, devK, devB, devC; the freeze; world 4 (V_0, R_0, V_1, T,
readings); world 5 only if the freeze's table holds both worlds. Before each block the ledger plus the block's
estimate must be at or under 9,000; if not I stop there and report what exists. A block that ends with a non-zero
status is not restarted under its name; I report. The analysis runs once, after the last reading.

## 9. Probabilities before any card time

Dev: some way of taking the batch runs on card 0 under the memory rule 0.78 (if not: the two-card route runs
tonight 0.3); the way chosen uses checkpointing 0.8; the timed step is at or under 2.0 s 0.45; world 4 in full
fits the cap 0.72; both worlds fit 0.03; the lean check holds 0.90; the mask is clean 0.93; the padding line holds
0.75; the fit takes within 816 steps 0.80, within 1,632 0.90; the 9B pushes more than 1.25 times the 2B 0.25.

| given a scored run | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.72 / 0.14 / 0.04 / 0.10 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.55 / 0.35 / 0.10 |
| 3. control MET / in part / NOT MET | 0.75 / 0.20 / 0.05 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.50 / 0.33 / 0.17 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.10 / 0.20 / 0.50 / 0.20 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.50 / 0.40 / 0.03 / 0.07 |
| 7. the whole fit SAID (10 points over R on every V fit) | 0.55 |
| 9a. free reply at the name: LARGER / SAME / SMALLER than the 4B | 0.48 / 0.22 / 0.30 |
| 9b. whole fit everywhere: LARGER / SAME / SMALLER | 0.25 / 0.55 / 0.20 |
| 9. trend label LARGER / SAME / SMALLER / MIXED | 0.18 / 0.15 / 0.12 / 0.55 |
| the paired interval of the free reply's difference is above zero | 0.42 |
| the first third of the layers alone carries two thirds or more of the mean gain | 0.80 |

I give the trend label LARGER less than one in five: the whole fit's margin is 8.6 points of the 4B's own seed
spread, and one step in size from 2B to 4B is the only evidence that size is what moved these two readings.

Code state now: the chain (loader through the checkpoint's file format, check with the six ways, fits with
checkpointing and with 16 parts, T to its snapshot, readings with thirds, norms, push and the scaled reading, with
and without padding, analysis with one world and with two, tables) ran on the CPU with a random four-layer model of
the 9B's layer types and an untied head, exit status 0 (`tiny.sh`); `analyse.py --selftest` reads 20 of 20 made-up
cases right (W4's 13 and 7 of the trend line); the trend block fed with W4's own 4B readings as if they were the
9B's gives a difference of 0.0 on every reading and reproduces W4's analysis file to 0.0002.

## 10. Freeze (8 Dec, after the dev stage on world 99; nothing below was scored)

**The dev stage cost 2,127.0 GPU-seconds** (devA 199.4, devK 361.5, devB 1,367.3, devC 198.8), four units, each
with status 0.

1. **It can be fitted on card 0 alone [order].** The weights take 16.68 GiB on the card (load 55 s). Four fit steps
   per way of taking the batch of 32, a fresh adapter each, the 4B's known-fact file for the length of the rows:

   | way | parts x rows | checkpointing | seconds a step | peak allocated, GiB | peak reserved, GiB |
   |---|---|---|---|---|---|
   | c1 | 1 x 32 | yes | 1.53 | 20.84 | 21.24 |
   | **c2** | 2 x 16 | yes | **1.57** | 20.56 | **20.93** |
   | c4 | 4 x 8 | yes | 1.99 | 20.56 | 20.65 |
   | c8 | 8 x 4 | yes | 2.82 | 20.56 | 20.66 |
   | n8 | 8 x 4 | no | out of memory | 21.58 | 21.67 |
   | n16 | 16 x 2 | no | 3.23 | 21.42 | 21.67 |

   By the memory rule of section 4 (the fastest at or under 21.0 GiB reserved): **c2, the batch in two parts of 16
   with gradient checkpointing; the rank stays 64.** The parts are W4's (8 invented and 8 known rows each, the
   same 32 rows a step); checkpointing is what is added. Without checkpointing a part of 2 rows runs and a part of
   4 does not. On the real model the gradient of one part of two rows is the same with and without checkpointing
   on all 496 adapter tensors (largest difference 0.0; largest entry 2.28). The two-card route and the embedding
   table in host memory were not needed. The dev fit ran with the card at 22.7 of 24.0 GiB, the desktop included.
2. **Template and mask.** The chat string is the tokenizer's own template with thinking off. Mask of ones against
   unmasked and mask of zeros against bare: score difference 0.0, the same token on 192 of 192, with a random
   adapter and again with the dev fit. Layer 0 with the clean mask: 0 of 1,311 positions outside the name differ
   from the bare layer, 0 of 460 name positions differ from the adapted one (W1's mask as it stands: 288 and 288).
   The hand-written generation gives the model's own replies, bare and with the adapter (1.0 and 1.0).
3. **Padding: the line holds**, so the readings are padded as on the 4B (`V17_NOPAD` 0): the same first of 32 on
   0.979 (bare), 0.974 (adapter), 1.000 (statements) against a line of 0.95.
4. **Known facts.** 1,217 answered right of the 6,000 questions asked (the 4B: 991); 952 kept by seed. Lean check
   **[order]**: the bare model's verdict on the 200 drawn facts is right on **0.82** as it stands (true statements
   0.72, false 0.92), 0.84 at the median margin, AUC 0.93: over 0.75 as it stands (the 4B: 0.80). The bare model's
   most likely first token is a verdict word on 0.4% of these statements (the 4B: 1.0%); the check compares the
   two verdict words' scores.
5. **The fit takes within W1's step count [order]:** held-out verdicts (wording 5) 0.932, 0.977 and **0.976 at
   step 816**; the fit ended there (the 4B: 0.85 at step 272, 0.984 at 816). Held-out known facts 0.93, 0.94,
   0.91. Last loss 0.066. 1.56 s a step. **Every scored fit has 816 steps; T ends at 204.**
6. **The control span: clean.** A with the dev fit on at the control span alone 2.1%, the bare model 2.1% (0.0
   points over; line 3).
7. **Size.** Update norm 71.44 (thirds: 57.62, 30.87, 28.82; the 4B's dev fit 55.62). Push at the name **Pm =
   0.9007**, 0.83 times P2 = 1.0822 and under 1.25 times: by the rule of section 5 **no scaled reading is made**
   (`V17_TARGET` 0). Norm and push are reported for every scored fit all the same.
8. Dev levels of the one dev fit, for my probabilities only (the 4B's dev fit in brackets): A at the name alone
   **39.8%** (31.8), bare 2.1; everything but the name 1.6 (3.6); whole fit 34.9 (29.7); the name in each third of
   the layers alone 44.5, 2.9, 1.8; **free reply at the name alone 20.8% (16.1)**, bare 0.0, no reply starting
   with a verdict word; S at the name 76.0; J4: whole fit 98.4, name alone 77.1, everything but the name 51.3,
   everything but the span 98.4 (bare 27.3).

**Changes forced by the model, none of the record reading or of a line (so I run without waiting [order]):**
the loader (section 3); the batch as c2; inference batches of 64 (answer starts and statements), 32 (free
replies), 48 (known-fact answers), 16 (push), and 24 for the checks inside a fit, where the optimiser's state is
on the card too; the dev fit's curve read every 272 steps where W4 read every 136; card 0.

**Worlds [order: "say so before fitting"]: world 4 is run in full; world 5 is not run.** From the measured times
a world costs about 4,750 GPU-seconds (below); two worlds with the dev stage would be about 11,600 against a cap
of 9,000. So every label is on world 4 alone: two V fits against one R fit, 192 facts, 64 people. The trend line
is read on world 4, against the 4B's world-4 cells (free reply 15.1 and 15.1 points over R, whole fit 11.2 and
19.8): **the free reply reads LARGER if the 9B's mean over its two V fits is above 15.1 by more than the 9B's own
seed spread (the 4B's is 0.0 there); the whole fit reads LARGER if the 9B's mean is above 24.1, or above 15.5 by
more than its own seed spread if that is larger than 8.6.** A margin that is one model's two seeds is thin; the
paired interval over the 64 people is reported beside it for that reason, in no label.

**Frozen:** sections 5 (rule of the scaled reading), 6 and 7 as written. World 4; V_0, R_0, V_1 with 816 steps as
c2; T with 204 steps (16 rows in one part, checkpointing; T17 alone); the known-fact half from
`results/q9/known_99.json` for every fit; the clean mask for every label, W1's mask beside; the thirds are layers
0 to 9, 10 to 20, 21 to 31; padded readings; no scaled reading; the analysis as committed with this freeze
(`analyse.py --worlds 4`), run once after the reading.

**Took before readings [order]:** each V and R fit prints its verdict accuracy on wording 5 at its end. I read the
three fit records before launching the readings. A V fit under 0.90 there: I stop and report before any reading.
The took of the labels is the frozen one (wordings 5 and 6, from the readings).

**Budget, from measured times.** A V or R fit about 1,340 s (55 s of load, 816 steps at 1.56 s, one check, the
save); T about 240 s; the readings about 120 s per verdict fit, 55 for T17, 25 for the bare model, 55 of load.

| block (one unit, one claim each) | what | estimate | unit limit |
|---|---|---|---|
| done | dev stage | 2,127.0 | |
| w4V0, w4R0, w4V1 | one verdict fit each | 1,340 each | 1,800 each |
| w4T | the value-loss fit to 204 steps | 240 | 500 |
| w4read | V_0, V_1, R_0, T17 and the bare model | 490 | 900 |
| total | | about 6,880 of 9,000 | |

Before each block the ledger plus the block's estimate must be at or under 9,000. A block that ends with a
non-zero status is not restarted under its name; I report. **About 2,100 s will be left unspent.** It does not
hold world 5 (4,750), nor world 5's smallest readable part (one V and its R with their readings, about 3,000). It
would hold one more fit of world 4 with its reading (about 1,500: a second R fit or a third V seed); neither is
ordered, the trend line is written on one R and two V per model, and no fit is added after the analysis, so it is
left for the coordinator's word.

**Probabilities at the freeze** (the dev fit moved them; section 9 has those from before any card time):

| label, world 4 | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.88 / 0.06 / 0.01 / 0.05 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.65 / 0.30 / 0.05 |
| 3. control MET / in part / NOT MET | 0.82 / 0.15 / 0.03 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.72 / 0.25 / 0.03 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.10 / 0.15 / 0.55 / 0.20 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.35 / 0.58 / 0.02 / 0.05 |
| 7. the whole fit SAID | 0.80 |
| 9a. free reply at the name against the 4B: LARGER / SAME / SMALLER | 0.55 / 0.33 / 0.12 |
| 9b. whole fit everywhere against the 4B: LARGER / SAME / SMALLER | 0.25 / 0.72 / 0.03 |
| 9. trend label LARGER / SAME / SMALLER / MIXED | 0.20 / 0.27 / 0.01 / 0.52 |
| the paired interval of the free reply's difference (9B minus 4B, world 4) is above zero | 0.35 |
| the first third of the layers alone carries two thirds or more of the gain | 0.90 |

What I expect: the record repeats, a little higher than on the 4B; the free reply at the name a few points over
the 4B's, which the frozen line may call LARGER on a thin margin and the paired interval will most likely not
separate from zero; the whole fit inside the 4B's seed spread. One world cannot settle "it is size".
