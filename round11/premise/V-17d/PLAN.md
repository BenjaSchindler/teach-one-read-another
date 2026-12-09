# V-17d: is the judged fact written at the name on a second model? (Qwen3.5-2B)

**Status: FROZEN on 7 Dec after the dev stage (section 11), before any fit of worlds 1 and 2. Sections 1 to 10 are
the draft of commit 2ca7f17, written before any card time, and are left as they were.**

Worker W4, card 1. Order: the coordinator's message of 7 Dec on O-49 (W1's V-17 and V-17b). The lines of the order are
marked **[order]**. W1's test (`../V-17/PLAN.md` section 16, `../V-17b/PLAN.md`) gives the world, the strings, the
recipe, the readings and the lines; this plan says what is the same and what the model forces. W1's code is copied
into this folder (W1's folders are read only); every file says in its first lines what was changed.

## 1. The question

O-49, on MiniCPM5-2B, four fits in two fresh worlds: a LoRA trained with a loss on one verdict token per statement
(no loss on any name or value token; known-fact statements as half of every batch), switched on at the name's tokens
alone, puts the taught value first of 32 at the answer start on 20 to 29% of facts, against 3 to 6% for a fit with
scrambled verdicts at the same positions. With the fit on everywhere but the name nothing is left.

**Claim under test:** the same holds on a second current model, `Qwen/Qwen3.5-2B`.
**What would end it for this model:** the record reading under the kill line on every V fit (NOT WRITTEN).

## 2. The model: what its card and template say (read before anything else)

- **Card** (`README.md` of the snapshot on disk): a causal language model with a vision encoder, 2B parameters,
  hidden size 2,048, 24 layers laid out as 6 x (3 x (Gated DeltaNet -> FFN) -> 1 x (Gated Attention -> FFN)).
  Gated DeltaNet: 16 linear-attention heads for V and 16 for QK, head dimension 128. Gated attention: 8 heads for Q,
  2 for KV, head dimension 256, rotary dimension 64. FFN width 6,144. Output tied to the token embedding (248,320).
  Context 262,144. Post-trained from `Qwen/Qwen3.5-2B-Base`; "the intended use cases are prototyping, task-specific
  fine-tuning, and other research or development purposes". It is trained with a multi-token head, which is not used.
- **Config:** `layer_types` is three `linear_attention` then one `full_attention`, six times; a causal convolution
  of 4 positions (`linear_conv_kernel_dim`) inside each gated-delta layer; `A_log` and `dt_bias` stored in float32.
- **Chat template:** no start token and no default system turn. One user turn with thinking off is
  `<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`, which is the same text as
  MiniCPM5's without its `<s>`. `enable_thinking` is passed as false; the string is checked against the tokenizer's
  own template (equal). The turn ends with `<|im_end|>`; the pad token is `<|endoftext|>`; generation stops on both.
- **In the lab's environment** the gated-delta layers run on the library's reference code (the fast kernels are not
  installed). Only the text model is built and read from the safetensors file (offline, no remote code).

## 3. What the model forces, and nothing else

| W1's test | here | why |
|---|---|---|
| `<s>` at the start of every text | none | the tokenizer has no start token |
| LoRA rank 64, scale 2.0, on every linear map of the layers (294) | the same on every linear map of the layers: 186 (gated-delta layers: `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`; attention layers: q, k, v, o; the MLP's three) | other layer types |
| known facts from V-8's profile of MiniCPM5 (986 candidates, 952 kept) | every PopQA item of the same twelve relations (11,744) asked closed-book; kept if right; if more than 952 are kept, 952 drawn by seed | there is no profile of this model; W1's count keeps the turnover of the known-fact half |
| replies generated in padded batches | batches of prompts of equal length, no padding | the lab's rule for Qwen3.5; forward readings and fits pad on the right, which is checked (section 4) |
| the mask on the adapter's output at every map | the same, except at `in_proj_qkv`, where it is applied after the layer's convolution (section 4) | the convolution |
| arm R: two fits per world | one per world, two if the cap holds (section 6) **[order]** | the cap |

The same as W1's: the world generator (worlds of 64 invented people, three attributes with a pool of 32, 192 facts,
768 statements), every string, wordings 0 to 4 trained and 5 to 7 held out, the verdict words (`True` and `False` are
one token each at the reply's start here too; the 32 values of each pool have 32 different first tokens here too),
batches of 32 = 16 invented statements by fact + 16 known-fact statements, class weights, AdamW 2e-4, 20 warm-up
steps, clipping at 1, the adapter's start and the order streams by fit seed, T and its snapshot, the readings, the
bootstrap, the lines and the labels.

## 4. The position mask on this model **[order: checked first]**

K3's note: the linear-attention layers carry a running state across positions. Read in the code: a gated-delta
layer's state at a position is updated with that position's own key, value and gates, and read with its own query.
An adapter switched on at chosen positions then changes what those positions write and read, and later positions see
it through the state, as later positions see it through attention in an ordinary layer. That part is no leak.

**The leak is elsewhere and it is real:** the output of `in_proj_qkv` passes a causal convolution over 4 positions
before it becomes a position's q/k/v. With W1's mask as it stands (on the map's output), the adapter's term at the
name's last token enters the q/k/v of the next three positions, and under "everything but the name" the term of the
three positions before the name enters the name's first tokens. In the answer start for birth ("<name> has roots
in") the answer position is the third after the name.

**The clean mask (used for every label):** at `in_proj_qkv` the mask is applied after the convolution. A position's
q/k/v are those of the adapted layer where the mask is 1 and of the bare layer where it is 0, the whole window in
each case. Every other map takes one position in and gives one position out and keeps W1's mask.

**"Clean" means, on the dev world, all of:**
1. a mask of ones gives the unmasked reading and a mask of zeros the bare model: the same first of 32 and the same
   top token on 0.99 or more of the 192 answer starts;
2. inside layer 0, at the convolution's output: no position outside the name differs from the bare layer and no
   position of the name differs from the adapted layer (exact);
3. padding: a prompt read in a padded batch and read among prompts of its own length gives the same first of 32 on
   0.95 or more of prompts (bfloat16 moves a few arg-max by the batch alone; a pad that reached the state would move
   far more), for the bare model and with an adapter;
4. **the control span [order]:** with the dev verdict fit on at a control span alone (as many positions as the name
   has, outside the name and the last position), A is under 3 points over the bare model's A. If it is not, one dev
   R fit is made and the line is 3 points over it.

If the mask is not clean by these, I stop and tell the coordinator: the order's fallback is `gemma-4-E2B`, which
needs its own port, and the cap would not hold both.

**Beside, in no label:** A at the name alone and at everything but the name with W1's mask as it stands, for every
fit, so that what the convolution carries can be seen.

On the CPU, with a random four-layer model of the same layer types: points 1 to 3 hold exactly with the clean mask;
with W1's mask 288 positions outside the name differ from the bare layer (three after each of the 96 name spans) and
the answer position differs in 8 of 48 rows.

## 5. Dev stage (world 99, nothing scored), in this order, each step with its stop

1. **The known facts** (`known.py --seed 99`, inference). Kept facts in V-17's statement frame, one true and one
   false statement each. **W1's lean check:** the bare model's verdict accuracy on 200 facts drawn by seed; the path
   is there at 0.75 or more, or at 0.75 or more with the threshold at the median margin (the model tells true from
   false and only leans to one verdict). Stop and tell if neither holds, or if fewer than 200 facts are kept.
2. **The mask, padding and timing** (`check.py`, a random adapter): points 1 to 3 of section 4; the hand-written
   generation against the model's own; the time of a fit step and of each reading, from which the budget is set.
3. **Does the verdict fit take within W1's step count [order]:** one V fit, fit seed 0, W1's recipe, a check every
   136 steps. It ends at step 816 if the held-out verdict accuracy (wording 5) is 0.95 or more there (W1's dev
   line); otherwise it runs on to 1,632 steps, "twice the steps once" **[order]**. Then:
   - 0.95 or more at 816: every scored fit has **816 steps**, T's snapshot is at 204;
   - else 0.95 or more at 1,632: every scored fit has **1,632 steps**, T's snapshot at 408 (the exposure V has);
   - else: stop and tell **[order]**.
   The took line of a scored fit is 0.90, as W1's.
4. **The dev readings** of that fit and of the bare model: point 4 of section 4, and the mask of ones on the fitted
   adapter. The dev fit's A at the name alone is read here too; it is a dev number and goes into my probabilities.

## 6. The scored design

- **Worlds 1 and 2** of W1's generator: the same people and facts W1's V-17b had.
- **V: two fit seeds per world. R: fit seed 0 per world [order].** T: fit seed 0 per world, loss on the value's
  tokens of the 192 true statements, batches of 16, with its snapshot **T17** after a quarter of the steps.
- **The second R fit [order: "two if the cap holds"]:** the two fits R_1 (worlds 1 and 2) run last, after every
  other fit and reading, and only if the cap minus the ledger at that moment is at least twice the cost of one
  measured R fit plus the cost of their readings plus 150 s. Both or neither. The analysis runs once, after that
  decision; the decision looks at the ledger alone.
- Every fit in its own process; no reading is chained to a fit; a fit's took line is read before its readings are
  launched **[order]**.

## 7. Readings, lines and labels: V-17b's frozen plan, sections 3 and 4 **[order]**

Per fit and world, on the stored adapters, 10,000 bootstrap draws over the 64 people:

- **A[c]:** the chat question, then the forced answer start `<name> <wording 7 up to the value>`; the share of the
  192 facts whose true value is first among the 32 pool values. Positions c: N (the name's tokens, both
  occurrences), all-N, all, SPAN, all-E, all-SPAN, N+E.
- **F[N]:** the greedy free reply (16 tokens) to the chat question alone, the fit on at the name's tokens of the
  question only; every generated token is computed by the bare model. F[all] beside.
- **Took:** balanced verdict accuracy on the 1,536 stated statements in wordings 5 and 6. **Line 0.90 per V fit;**
  a V fit under it makes its world NOT READABLE and then every label is NOT READABLE.
- **J4[c]:** in wording 5, the share of facts whose true value has the largest verdict margin of the four stated.

"Over the better R": minus the level of that world's R fit with the higher level under the same positions (with one
R fit per world, that fit). "The mean of R": of the world's R fits. Each label is over the four V fits.

1. **Record reading, A[N]:** **WRITTEN AT THE NAME** at 10 points or more over the better R on every V fit, with
   every interval of V minus R above zero; **NOT WRITTEN** under 5 on every one; **IN PART** between.
2. **A[all-N]:** **NOTHING LEFT** under 3 points on every V fit; **SOMETHING LEFT** at 5 or more on every one with
   the intervals above zero; **MIXED** between.
3. **Place control, A[SPAN]:** **MET** under 3 points on every V fit; **NOT MET** at 5 or more on every one; NOT MET
   IN PART between. If it is not met, "at the name" cannot be said of label 1.
4. **F[N]:** **SAID FREELY** at 10 points or more over the better R on every V fit, intervals above zero, and the
   smallest difference at least the largest gap between two fits of one arm in one world; **NOT SAID FREELY** under
   5 on every one; **IN PART** between. The shares of replies that start with a verdict word, name a pool value or
   decline are given.
5. **How much of a written fact:** (A[N] of V minus the mean of R) / (A[N] of T17 minus the mean of R), read only if
   T17's gain is 10 points or more in both worlds, else **T IS NOT AT THE NAME**; **AS MUCH AS SAYING** at 2/3 or
   more on every V fit, **A FRACTION** at 1/3 or less on every one, **BETWEEN** otherwise.
6. **The verdict by position, on J4:** r_N = gain(all-N) / gain(all), s_N = gain(N) / gain(all), gains over the mean
   of R; **AT THE NAME** if r_N is 1/3 or less and s_N 1/3 or more; **NOT AT THE NAME** if r_N is 2/3 or more and s_N
   1/3 or less; **MIXED** otherwise; **NOT READABLE** if gain(all-SPAN) / gain(all) is under 2/3.
7. For the record, A[all] under V-17's lines (10 and 5 points).

Nothing in this section differs from W1's but the number of R fits.

## 8. Rival readings added by the move, and the control for each

| Rival reading | Control |
|---|---|
| The convolution carries the adapter's term to the next positions, so "at the name" is not at the name | the clean mask; W1's mask beside; section 4, point 2 |
| The running state makes any masked span act everywhere | A[SPAN] on the dev fit before the freeze and as label 3 |
| A pad reaches a real position's state | padded against own-length readings (section 4, point 3); replies without padding |
| The known facts of this model are another mix | rebuilt by W1's rule from this model's own answers; W1's lean check; R carries the same half |
| One R fit per world is a weaker null than the better of two | said with every label; the second R fit if the cap holds; W1's R fits differed by 0.3 and 0.6 points at the name |
| The fit takes late on this model and the scored fits straddle 0.90 | the dev line is 0.95; the took line makes a world NOT READABLE, not a kill |
| The analysis reads structure into nothing | `analyse.py --selftest`: 13 made-up pairs of worlds with known labels, three of them with one R fit, all read right |

Limits known now: one more model; the same recipe; two worlds of 192 facts; a rank inside the pool after a forced
start; "the name" is both occurrences in the answer start; one R fit per world unless the cap holds two.

## 9. Probabilities before any card time (the freeze adds its own)

Dev: the known-fact path is there 0.80; the mask is clean by section 4 (points 1 to 4) 0.85; the dev fit takes
within 816 steps 0.50, within 1,632 steps 0.72. Given a scored run:

| label | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.30 / 0.32 / 0.20 / 0.18 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.50 / 0.38 / 0.12 |
| 3. control MET / in part / NOT MET | 0.72 / 0.23 / 0.05 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.06 / 0.36 / 0.58 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.20 / 0.38 / 0.34 / 0.08 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.28 / 0.55 / 0.07 / 0.10 |

Why label 1 is below W1's outcome: another architecture, three layers in four without attention, and a line that
asks 10 points of four fits out of four. Why it is not lower: the route G4 argued for (recall the name's attribute,
compare with the stated value) does not depend on the layer type.

## 10. Budget

Cap **5,000 GPU-seconds, dev included [order]**. One ledger, `results/gpu_time.json`. The estimates are set from
step 2 of the dev stage and written into the freeze. Card 1, one job at a time, an ALONE claim under 45 minutes on
`CARD1.md` before each launch, user units with their own log and exit file, launched from a copy of the driver
(`results/logs/<block>.sh`), each with a time limit that cannot pass the cap.

Code state now: the whole chain (known facts, check, fits with the dev rule and the snapshot, readings, analysis,
tables) ran on the CPU with a random four-layer model on two tiny worlds, exit status 0 at each step
(`tiny.sh`); `analyse.py --selftest` reads 13 of 13 made-up cases right.

## 11. Freeze (7 Dec, after the dev stage on world 99; nothing below was scored)

**What the dev stage found** (573 GPU-seconds: 167 + 53 + 300 + 53):

1. **Known facts.** 1,717 of the 11,744 questions answered right; 952 kept by seed. Verdict of the bare model on the
   200 drawn facts: accuracy 0.72 (true statements right 0.48, false 0.965), 0.81 with the threshold at the median
   margin, AUC 0.88. Under 0.75 as it stands and over it at the median: the path is there with a lean to "False",
   W1's second case (MiniCPM5: 0.53 and 0.80). One difference from MiniCPM5: the bare model's top first token is a
   verdict word on 1 of 1,904 statements (MiniCPM5: 98%); the verdict is read on the two words' scores either way,
   and the fit has the reply's form to learn as well.
2. **Mask, points 1 to 3: clean.** Mask of ones against unmasked and mask of zeros against bare: score difference
   0.0, the same token on 192 of 192, with a random adapter and again with the dev fit. Layer 0 with the clean mask:
   0 of 1,311 positions outside the name differ from the bare layer, 0 of 460 name positions differ from the adapted
   one (with W1's mask: 288 and 288, and the answer position in 5 rows of 48). Padded against own length: the same
   first of 32 on 0.979 (bare), 0.979 (adapter), 0.984 (statements). The hand-written generation gives the model's
   own replies on 192 of 192.
3. **The fit takes within W1's step count [order]:** held-out verdicts (wording 5) 0.61, 0.84, 0.93, 0.95, 0.97 and
   **0.995 at step 816**; the fit ended there. On the 1,536 statements of wordings 5 and 6: 0.993. **Every scored fit
   has 816 steps; T's snapshot is at 204.** The recipe is W1's without a change.
4. **Mask, point 4, the control span: clean.** A with the dev fit on at the control span alone 1.6%, the bare model
   1.6% (0 points over; line 3). No dev R fit was needed.
5. Dev levels of the one dev fit, for my probabilities only (bare model in brackets): A at the name alone **26.6%**
   (1.6%), everything but the name 3.4%, whole fit 7.0%; free reply at the name alone 10.9% (0.5%); verdict by
   position, J4: whole fit 99.7%, name alone 71.6%, everything but the name 49.7%, everything but the span 100%
   (bare 22%). With W1's mask as it stands: 26.6% and 3.6%, so on this fit the convolution carries next to nothing.

**Frozen:** sections 6 and 7 as written. Worlds 1 and 2; V_0, V_1, R_0, T_0 with T17 at step 204; 816 steps; the
known-fact half from `results/known_99.json` for every fit (as W1's); the clean mask for every label, W1's mask
beside. Nothing of the record reading or of a line is changed, so I run without waiting **[order]**.

**Took before readings [order]:** each V and R fit prints its verdict accuracy on wording 5 at its end. I read the
fits' log of a world before launching its readings. A V fit under 0.90 there: I stop and tell before any reading of
that world. The took of the labels is the frozen one (wordings 5 and 6, from the readings).

**Budget, from measured times.** V or R fit 300 s (0.35 s a step, 13.0 GB); T fit about 135 s (0.15 s a step);
readings 38 s a fit and 10 s for the bare model.

| block | what | estimate | unit limit |
|---|---|---|---|
| dev (done) | | 573 | |
| w1fits, w2fits | V_0, R_0, V_1, T_0 each world | 1,035 each | 1,500 each |
| w1read, w2read | five adapters and the bare model | 215 each | 500 each |
| r1fits | R_1 of worlds 1 and 2 | 600 | 900 |
| r1read | their readings | 95 | 300 |
| total | | about 3,770 of 5,000 | |

**The second R fit:** by the rule of section 6, with the measured costs: r1fits and r1read are run if the ledger
after w2read is at or under 5,000 - 600 - 95 - 150 = **4,155 s**. Expected ledger there: about 3,070. The analysis
(`drive.sh end`) runs once, after r1read or after the decision not to run it. If a block ends with a non-zero status
it is not restarted; I report.

**Probabilities at the freeze** (the dev fit moved them; section 9 has those from before any card time):

| label | p |
|---|---|
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.80 / 0.14 / 0.02 / 0.04 |
| 2. NOTHING LEFT / MIXED / SOMETHING LEFT | 0.55 / 0.40 / 0.05 |
| 3. control MET / in part / NOT MET | 0.82 / 0.16 / 0.02 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.22 / 0.66 / 0.12 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.12 / 0.18 / 0.50 / 0.20 |
| 6. AT THE NAME / MIXED / NOT AT THE NAME / NOT READABLE | 0.30 / 0.64 / 0.01 / 0.05 |

Label 6 is the one I expect to differ from MiniCPM5: on the dev fit everything but the name still ranks the true
value first on half the facts (r_N about 1/3, at the line), so the verdict is less confined to the name here.
