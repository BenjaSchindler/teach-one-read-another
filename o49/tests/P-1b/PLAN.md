# P-1b: the judged fact at the name in a third family (Olmo-3-7B-Instruct), world 4 first

**Status: FROZEN on 8 Dec after the smoke and the dev stage (section 9), before any scored fit. Sections 1 to 8
are as drafted before any card time (commit fd11176); section 8b was written before the dev fit.**

Worker W4, card 1. Order: the coordinator's messages of 8 Dec (the model's adoption after my proposal in
`o49/tests/P-1/MODEL-PROPOSAL.md`; `o49/README.md`, row P-1b). Lines of the order are marked **[order]**. Read
before this plan: `o49/tests/P-1/PLAN.md` and `RESULT.md` (mine: granite-4.1-3b), `round11/premise/V-17f/PLAN.md`
(mine: the 4B, whose lines are used here), `round11/premise/V-17h` (W1: the 9B, gradient checkpointing). This
folder is a copy of P-1's code with a library for this model (`libo.py`).

## 1. The question

Does a LoRA trained only on a True/False verdict about invented people write each person's value at the name's
tokens on `allenai/Olmo-3-7B-Instruct`, a model of another family and of 7B parameters? V-17f's lines, world 4
first, two V and two R fits **[order]**.

## 2. The model: card and configuration, read first

`allenai/Olmo-3-7B-Instruct`, revision `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`, apache-2.0, not gated, three
safetensors files (14.6 GB), downloaded by the coordinator with checked sums (`data/downloads-2026-12-06.md`). Read
offline, never with remote code **[order]**. From `config.json` and the library's own class (`Olmo3ForCausalLM`,
transformers 5.20.2):

- 32 layers, width 4,096, MLP 11,008, 32 heads, no grouped keys; vocabulary 100,278; the output map is **not**
  tied to the embeddings; the scores are not divided.
- **Post-norm layers:** the norm sits on each block's output before it is added to the stream.
- Three layers of four attend within a window of 4,096 tokens: no prompt here comes near it.
- `use_cache` is false in the configuration: every call of the shared code sets it itself.
- Chat template (28 tokens of system turn; a verdict row has 54 tokens on the mean against 26 on granite): when no system turn is given it writes one ("You are a helpful function-calling AI assistant.
  You do not currently have access to any functions. <functions></functions>"). **The chat string here is the
  template's own for one user turn, that system turn included**, since the model saw it in every chat of its
  tuning. Granite and Qwen had no such turn. It adds about thirty tokens to every row.
- A turn of the user ends with `<|im_end|>`; the last assistant turn ends with `<|endoftext|>`; generation stops
  at either (`generation_config.json`). Pad token `<|pad|>`.

## 3. What is the same as on the 4B (V-17f) and granite (P-1), and what is not

The same: W1's recipe as moved in V-17d, V-17f and P-1: the world generator and every string, wordings, verdict
words, batches of 32 = 16 invented statements + 16 known-fact statements, class weights, LoRA rank 64 at scale
2.0 on every linear map of the layers, AdamW 2e-4, 20 warm-up steps, clipping at 1, 816 steps, T to 204 steps,
adapter start and order streams by fit seed, the readings (`--lean`), the bootstrap, every line and label.
**World 4 first, the same people, facts, fit seeds and order streams as on the 4B [order].**

| | here | why |
|---|---|---|
| adapted maps | **224**: q, k, v, o and the three of the MLP, 32 layers | every linear map of the layers |
| position mask | W1's as it stands, on each map's output | no convolution over positions (checked) |
| chat string | the template's, with its system turn | section 2 |
| batch | in parts, gradients summed, **with the library's gradient checkpointing** (W1's addition of V-17h): the fewest parts of 1, 2, 4 whose peak in the dev check is at or under 20.5 GB | 13.6 GiB of weights on a 24 GB card; the rank is not lowered |
| known-fact half | this model's own, by P-1's rule (a seeded 6,000 asked first, the rest only if fewer than 952 are right) | each model is taught on facts it knows |
| thirds of the layers | 0 to 9, 10 to 20, 21 to 31 | 32 layers |
| the reference of size | P2 = 1.0822 (the 2B's dev fit, from V-17f) | not made again |

**Output map, decided in the dev stage before any scored number [order]:** half precision as loaded if the
padding line passes (below); else the output map alone in single precision (P-1's remedy; a float32 copy of this
map is 1.6 GB) if that passes; else I stop and tell.

**Refit rule, here from the start [order: decided per model in the plan]:** P-1's section 10 as it stands. A V
fit under the took line (0.90 on wording 5 at its end) is fitted again under a new fit seed, at most two refits
per fit (slot 0: seeds 2, 3; slot 1: seeds 4, 5). An R fit is under its line when the mean loss of its last 20
steps is above 0.5. The labels are read over the fits that took; a world with fewer than two V fits that took is
NOT READABLE. Every fit is counted in `analysis.json`. A fit under its line is not read.

**The scaled reading, V-17f's fixed rule:** if the dev fit's mean push at the name is over 1.353, every scored V
and R update is also read at the name alone scaled to 1.0822. P-1 showed that this mean can come from a few
facts; the median push is reported beside it, in no label. This model is post-norm: that the push compares
across builds is an assumption.

**Steps [order: as on granite]:** 816, or 1,632 if the dev fit takes only there (one doubling, said before any
scored fit). T is matched to V in passes: 204 steps at 816, 408 at 1,632.

## 4. Smoke and dev stage (world 99, nothing scored), each step with its stop

0. **Smoke [order]** (`smoke.py`): this folder's model against the library's stock model on twelve prompts.
   Lines: the same top token on 12 of 12 and the same greedy replies on 12 of 12; the chat string equals the
   template's. Else stop.
1. **devA** (`known.py`, `check.py`, `padcheck.py`):
   - known facts: at least 952 right and kept; the bare model's verdict on them is reported;
   - a mask of ones gives the unmasked reading; a mask at the name leaves earlier positions untouched;
   - **padding, with P-1's diagnostic from the start [order]:** the forced answer start read in one padded batch
     against the same prompts among prompts of their own length, bare and with a random adapter: line 0.95 on
     both. Read with the output map in half and in single precision, and against one row at a time;
   - memory and time of a fit step with the batch in four, two and one part under checkpointing, and in four
     parts without; T whole.
   Stops: fewer than 952 known facts; the mask not exact; the padding line failing in both precisions; no batch
   split under 20.5 GB.
2. **devB**: the dev verdict fit. Took of 0.95 at step 816 ends it there; else it runs to 1,632. Under 0.90 at
   1,632: stop and tell.
3. **devC**: the dev fit's readings: the control span against the bare model, the push at the name.

## 5. Scored design, readings, lines

World 4: V_0, V_1, R_0, R_1, T (one fit per unit; no reading chained to a fit; a world's fit logs are read
before its readings). Readings as in V-17f and P-1. **Lines and labels: V-17f's section 5, unchanged:**

1. Record, A with the fit on at the name alone: WRITTEN AT THE NAME at 10 points or more over the better R on
   every V fit, every interval above zero; NOT WRITTEN under 5 on every fit; else IN PART. Took line 0.90 per V
   fit, else the world and the labels are NOT READABLE.
2. Everything but the name: NOTHING LEFT under 3 on every fit; SOMETHING LEFT at 5 or more; else MIXED.
3. Control span: MET under 3; NOT MET at 5 or more.
4. Free reply at the name alone: SAID FREELY at 10 or more (with the spread rule); NOT SAID FREELY under 5 on
   every fit; else IN PART.
5. Ratio to the matched T: AS MUCH AS SAYING at two thirds or more; A FRACTION at one third or less on every
   fit; else BETWEEN (T IS NOT AT THE NAME if T's gain is under 10).
6. The verdict by position; 7. the whole fit; 8. the scaled reading: as frozen there.
Thirds of the layers and the sizes: no label. 10,000 bootstrap draws over the 64 people.

**World 5 [order: "on the ledger"]:** fitted and read only if, after world 4's readings and before any
analysis, the ledger plus the measured cost of a whole world stays at or under 9,000. The decision uses the
ledger alone. The analysis is run once, over the worlds that were fitted.

## 6. Rival readings and what this model adds

- The system turn gives every row some thirty more positions that are "everything but the name". They are the
  same tokens in every row and can carry nothing about a person; reading 2 covers them.
- The fits are selected on the took line if a refit happens: the result then says so with the count.
- One draw per fit seed: fits may not repeat step for step (not tested here).

## 7. Budget and the order of spending

Cap 9,000 GPU-seconds **[order]**. Before any measurement I expect, from W1's 9B figures: a fit about 1,300 s, T
170 s, a world's readings 500 s, the smoke and dev stage 2,100 s; world 4 then costs about 5,900 s and the test
8,000. Section 9 replaces these with measured figures. Rules: before each block the ledger plus the block's
estimate stays at or under 9,000; a block that ends with a non-zero status is not started again under its
name; a refit comes before world 5; a block that the cap cannot hold is not run and I tell the coordinator.
Order if the cap is short: V_0, R_0, V_1, T, the readings, then R_1.

## 8. Probabilities before any card time

| | p |
|---|---|
| the smoke passes at the first run | 0.85 |
| the padding line passes in half precision | 0.75 |
| the dev fit takes 0.95 at step 816 | 0.70 |
| every scored V fit takes at its first try | 0.80 |
| world 4 readable | 0.90 |
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.45 / 0.35 / 0.10 / 0.10 |
| 2. NOTHING LEFT | 0.70 |
| 3. control MET | 0.85 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.12 / 0.48 / 0.40 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.08 / 0.37 / 0.43 / 0.12 |
| 7. the whole fit: SAID / IN PART / DEAD | 0.45 / 0.40 / 0.15 |
| the first third of the layers alone carries two thirds or more of the mean gain | 0.70 |
| world 5 is run inside the cap | 0.15 |

I am least sure of two things: whether the template's system turn changes where the write sits, and whether a
post-norm model of this width takes the verdict fit at 2e-4 without the collapse granite showed once.

## 8b. Note of 8 December, 14:19, after the smoke and the first dev block, before the dev fit

Measured (nothing scored): the smoke passes (12 of 12 top tokens and replies, scores equal to the stock model's);
952 known facts kept of 1,582 right; the mask is exact; the padding line passes in half precision (0.984 bare,
0.984 with a random adapter, line 0.95), so **the output map stays in half precision**; under gradient
checkpointing the batch of 32 whole peaks at 17.2 GB and runs at 1.61 s per step, so **the fits take the batch
whole, with checkpointing**. A fit of 816 steps then costs about 1,350 s.

**The doubling of the steps is given up before the dev fit.** Four fits of 1,632 steps would cost about 10,800 s,
over the cap of 9,000 by themselves. So the dev fit runs 816 steps and no further. Its took at step 816 decides:
0.90 or more (the scored took line), the scored fits run at 816 steps; under 0.90, I stop and tell the
coordinator before any scored fit. This model starts its verdict replies with two asterisks, as gemma did, and
gemma needed 1,632 steps: I give the dev fit 0.60 to reach 0.90 at step 816.

One correction of the ledger: the CPU chain test's padding diagnostic had written 5.0 s into the real ledger;
that line is removed and the script no longer writes it in a code test. Ledger after this block: 687.5 s.

## 9. Freeze (8 Dec, 14:50, after the smoke and the dev stage on world 99; nothing below was scored)

**Measured in the dev stage** (`results/o7/`, files `smoke.json`, `known_99.json`, `check_w99.json`,
`padcheck_w99.json`, `fits/dev_V_w99_f0.json`, `reads/dev_*`):

- Smoke: passes at the first run (section 8b).
- Known facts: 1,582 right of 11,744 asked, 952 kept. The bare model's verdict on them: 0.76 (true statements
  0.54, false ones 0.98). It starts a verdict reply with a verdict word on 0.1% of them: its replies open with
  two asterisks.
- Mask exact; nothing before the name changes; the hand-written generation equals the model's own.
- Padding: 0.984 (bare) and 0.984 (random adapter) against 0.95, output map in half precision. With the output
  map in single precision: 0.990 and 0.979. **The output map stays in half precision.**
- Memory and time: the batch whole under checkpointing 17.2 GB, 1.61 s per step; T whole 0.78 s per step.
- **The dev fit took: 0.9965 at step 816** (0.92 at step 272, 0.98 at step 408); held-out known facts
  0.8921; no loss above 1 after step 60. **The scored fits run 816 steps; T 204.**
- The dev fit's levels (A, the value first of 32; chance 3.1; bare 2.1): the fit everywhere 35.7, at the name
  alone 30.7, everything but the name 3.6, a control span 2.1; the name in the first third of the
  layers alone 28.1, the middle third 3.1, the last third 2.1.
- Push at the name: mean 0.5807, median 0.574, no fact over 2. It is under the line of 1.353:
  **no scaled reading is made** (label 8 does not exist in this test).

**Frozen:** section 5 as written, on world 4. V_0, V_1, R_0, R_1 with 816 steps, the batch of 32 whole under
gradient checkpointing; T with 204 steps, its batch of 16 whole; the known-fact half from
`results/o7/known_99.json` for every V and R fit; the output map in half precision; W1's mask as it stands;
thirds 0 to 9, 10 to 20, 21 to 31; the refit rule of section 3. The analysis is run once, with `--worlds 4`.

**Budget, measured.** Ledger 2305.9 of 9,000.

| block | what | estimate | unit limit |
|---|---|---|---|
| done | smoke 65.7; dev stage 2,240.2 | 2305.9 | |
| w4V0, w4V1, w4R0, w4R1 | one fit each | 1,345 each | 1,650 |
| w4T | T | 185 | 400 |
| w4readx | five adapters and the bare model | 600 | 900 |
| total | | about 8,470 of 9,000 | |

- **World 5 is not run:** a second world costs about 6,165 s and the cap has about 530 left after world 4.
- **The cap holds five fits of 816 steps, not six.** If a V fit ends under its line, its refit takes the place
  of R_1 and world 4 is read with one R fit (as on the 4B). If two refits are needed, I stop and tell.
- Order: V_0 with T, R_0, V_1, R_1 with the readings; one turn of the card each (the order of turns of 8 Dec
  gives turns of 45 minutes at most).

**Probabilities at the freeze** (section 8 has those from before any card time):

| | p |
|---|---|
| every scored V fit takes at its first try | 0.90 |
| 1. WRITTEN AT THE NAME / IN PART / NOT WRITTEN / NOT READABLE | 0.66 / 0.24 / 0.03 / 0.07 |
| 2. NOTHING LEFT | 0.80 |
| 3. control MET | 0.88 |
| 4. SAID FREELY / IN PART / NOT SAID FREELY | 0.22 / 0.50 / 0.28 |
| 5. T IS NOT AT THE NAME / A FRACTION / BETWEEN / AS MUCH AS SAYING | 0.06 / 0.30 / 0.50 / 0.14 |
| 6. the verdict by position: AT THE NAME / MIXED | 0.35 / 0.55 |
| 7. the whole fit: SAID / IN PART / DEAD | 0.62 / 0.33 / 0.05 |
| the first third of the layers alone carries two thirds or more of the mean gain | 0.85 |

The dev fit reads like the 4B's: the value is first at the name on about three facts in ten, the whole fit
keeps it, and it sits in the first third. I am least sure that four fits of 816 steps all hold their line on a
model where I have seen one fit.

## 10. Addendum of 8 December, 17:47: two lost launches and the cap (coordinator's ruling, `decisions.md`)

Written before R_0, V_1 and any reading. Nothing scored has been read beyond the fit records of V_0 (took 0.9922)
and T.

- **What was lost.** R_0's first launch (17:08) was killed by the host's oomd while it loaded the weights (123 s,
  no step). Its second launch (17:16) was cut by its own unit limit of 1,650 s near step 740 of 816: loading took
  122 s and steps 440 to 520 took 447 s against 65 s per 40 steps before and after, under host memory pressure.
  No adapter and no record came of either. Logs: `results/logs/o7-w4R0.oomkill-1710.log`,
  `results/logs/o7-w4R0.cut-1743.log`. The limit's slack over a clean fit (190 s) was my choice and too thin.
- **Ruling.** The 1,773 s stay in the ledger (entered by hand, marked) and go into the result as lost time. The
  cap is 11,000 GPU-seconds including them. R_0, V_1 and the readings run as frozen; R_1 is dropped by section
  7's own order (one scrambled fit, as V-17f had on the 4B). A fit's unit limit is 2,400 s, a guard and not a
  budget. Design, lines and labels are unchanged; R_0 is fitted under the same recipe, seed and order as the two
  lost launches, of which no number was read but the loss lines in the kept logs (the cut run stood at a loss
  of 0.03 to 0.07 over steps 600 to 720, so it was learning its scrambled verdicts; this is said because I saw
  it).
- **The refit rule under this cap.** After R_0, V_1 and the readings the ledger is expected near 9,320. A refit
  of V_1 (1,461 s) would fit under 11,000 only before the readings of a fourth adapter are counted with it; if
  V_1 ends under its line I stop and tell the coordinator before anything else, as section 9 already says for
  two refits.
- **Launch checks** (coordinator, 17:15 and 17:46): 16 GB of host memory available, 10 GB of disk free, and a
  wait that ends when the unit is no longer active.
