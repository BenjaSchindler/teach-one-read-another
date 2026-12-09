# V-17e plan: the recipe and the specificity of the write at the name

Frozen 8 December 2026, before any fit or reading of worlds 6 and 7. Ordered by the coordinator after V-17d
(O-49 repeats on a second model). Worker W1, card 0, cap 5,000 GPU-seconds.

**Method and its source.** Every reading switches a fit's weights on at chosen token positions and leaves the base
model elsewhere. That is "Dynamic Weight Grafting", arXiv 2506.20746, https://arxiv.org/abs/2506.20746, which also
showed that a value-loss fit writes at the entity. This test applies it to fits that never predict a fact's tokens.

## 1. Questions

K1's two open doubts on O-49 (`round11/checks/K1-on-V17.md`, section 2, points 5 and 6):

- **Specificity.** With the fit at the name the true value beats the three shown false values on 66 to 68% of facts
  and all 31 others on 20 to 29%. Did the fit write only as much as telling one value from three needed?
- **Recipe.** The verdict loss takes only beside known-fact statements. Is the known half needed as a truthful
  task or as any verdict task, is it needed in the batch, and does the place of the write belong to the recipe?

## 2. Model, worlds, arms

`openbmb/MiniCPM5-2B`, bf16, offline. Worlds 6 and 7 of V-17's generator: 64 invented people, three attributes of
pool 32, 192 facts, 768 statements a world. LoRA rank 64 on 294 maps, scale 2, AdamW at 2e-4 constant after 20
warm-up steps, clipping at 1, **816 steps** (V-17b's fit; V-17c's reading held at 816 and 1,632 steps and broke at
3,264). Every arm starts from arm V's adapter seed (17000 + 100 x world + fit seed) and uses arm V's order stream
and wording stream for the same world and fit seed, so two arms of one seed differ in the arm alone.

| arm | a batch | what changes against V |
|---|---|---|
| **V** as it is | 16 invented statements grouped by fact (1 true, 3 false) + 16 known-fact statements | the reference |
| **R** the null | the same | the invented statements' verdicts permuted within the attribute (V-17's arm R) |
| **F** fresh false values | the same | per pass and fact, the three false values are drawn afresh from the 31 other values of the pool (key `V-17e|fresh|world|pass|person|attribute`); V shows the same three at all 17 passes |
| **K** known half scrambled | the same | the verdicts of the known-fact half are permuted among its 2 x 762 slots (a fact's true sentence; its sentence with a false object), fixed for the fit; the invented half is true to its facts |
| **S** two stages | stage 1: 16 known-fact statements; stage 2: 16 invented statements grouped by fact | stage 1 alone until the 190 held-out known facts are judged right at 0.85 at two checks in a row (checks every 51 steps), at most 408 steps; one stage-1 fit per fit seed, used for both worlds. Stage 2 goes on from its weights for 816 steps with the invented statements alone (a new optimiser, 20 warm-up steps) |

- Arm F in numbers: over 17 passes a fact meets 51 draws from 31 false values, so most of them once or twice;
  the loss weights (true 2, false 2/3) and the true statements are V's, token for token.
- Arm K: a slot keeps its verdict at every pass, as arm R's statements do, so the half can be learnt by heart;
  over the slots the verdict is independent of the truth (half the true sentences say "True").
- Arm S: the bare model judges the known facts at 0.52 (it leans to "False"; V-17's table), so 0.85 is a real line.
  Stage 2 sees every invented statement 17 times, as V does. Its update has more steps behind it than V's; section
  4's size readings are there for that.
- **Fits:** two fit seeds per world for V, F, K and S; one R per world (the cap does not hold two: 22 fits). That is
  18 final adapters and 2 stage-1 fits.
- **If the cap forces a cut**, fixed now: world 6 is fitted whole first; in world 7 the order is R_0, V_0, F_0, K_0,
  S_0, V_1, F_1, K_1, S_1 and the budget rule of section 8 cuts from the end, so the first loss is the second seed
  of S in world 7, then of K, then F, then V.

## 3. Readings (per adapter; forward passes)

- **took:** balanced verdict accuracy at zero margin on the 768 stated statements in the held-out wording 5, the
  fit everywhere. **Line 0.90** (V-17b's). For arm F the three false statements judged are the world's three
  "denied" values, which that arm met only by chance draws. J4 beside (the true value has the largest margin of the
  four; free of the lean to "False").
- **A[N], the record reading (V-17b's frozen one):** the chat question and the forced answer start, the fit on at
  the name's tokens alone (both occurrences); the share of the 192 facts whose true value is first of 32.
- Beside it: A with the fit everywhere; everywhere but the name; **at the name in layers 0 to 13 only**; S[N]
  (true above the three denied values).
- **Where the verdict is computed:** the margins in wording 5 with the fit at the name alone and everywhere but
  the name (J4 and took of each).
- Held-out known facts judged right, the fit everywhere.
- **Size, for every arm [order]:** the Frobenius norm of the update (all, and per third of the layers); the push
  at the name (mean over facts, name positions and the 42 layer outputs of the relative change of the residual
  stream with the fit on at the name).
- **A[N] at V's size:** for every fit but arm V's, A[N] again with its update multiplied by c so that its push
  equals the mean push of the world's two V fits (c by the ratio of pushes, corrected up to twice, kept between
  1/8 and 8; not done when the push is within 5% of the target). R scaled this way is V-17c's size-matched null.
- The bare model once per world.

**Intervals:** 10,000 bootstrap draws over the 64 people, for levels and differences.
**Null beside every number:** the world's R under the same positions (and R at V's size beside the scaled
readings); the bare model; chance 3.1% (first of 32), 25% (J4), 50% (took).

## 4. Labels and lines (frozen)

d = A[N] of a fit minus A[N] of its world's R.

- **Arm V, the reference:** **WRITTEN AT THE NAME** if d is 10 points or more on every one of its fits with the
  interval above zero; **NOT WRITTEN AT THE NAME** if under 5 on every one; **IN PART** between. A fit under the
  took line is not readable and is named.
- **Arm F:** the same label, and **against arm V**, per world D = mean A[N] of F's seeds minus mean A[N] of V's
  seeds. Margin m = the larger of 5 points and the largest difference between the two seeds of one arm in one
  world (arms V and F, both worlds). **HIGHER** if D is m or more in both worlds with the interval above zero;
  **LOWER** if minus m or less in both with the interval below zero; **SAME** if under m in size in both;
  **MIXED** otherwise. Not readable if a V or F fit is under the took line. The seed-paired differences beside.
- **Arm K and arm S:** **DOES NOT TAKE** if no fit reaches the took line. Otherwise "TAKES ON k OF n FITS" and, on
  the fits that took, the record label: **AND WRITES AT THE NAME** (10 points on every one, intervals above
  zero), **AND DOES NOT WRITE AT THE NAME** (under 5 on every one), **AT THE NAME IN PART** between. For arm S,
  "does not write at the name" with the verdict right is K1's table elsewhere; J4 by position says where.
- **Size guard (V-17c's lesson):** the record label is also computed from the reading in layers 0 to 13 and from
  the reading at V's size. If either differs from the unscaled label for an arm, the result says so in its first
  lines and reports all three; the unscaled reading stays the record, as ordered.
- Arm S's stage 1 under its line after 408 steps: stage 2 runs all the same and the result says the line was missed.

## 5. Rival readings and the control for each

| Rival reading | Control |
|---|---|
| any fit at the name moves pool values | R of the same world, same positions; R scaled to V's push |
| an arm reads lower because its update is larger and breaks the masked prompt | norm and push per fit; A[N] at V's size; the name in layers 0 to 13 |
| arms differ by luck of the seed | same adapter start, order and wordings across arms; two seeds, two worlds; the margin from the seed spread |
| arm F "did not take" only on the three judged values it rarely met | J4 and S[N] beside; the took of V on the same items; A[N] needs no false value |
| arm K fails because scrambled verdicts cannot be learnt at all | the slots are fixed, like R's; R's training loss fell in V-17b; K's loss and its known-half accuracy are reported |
| arm S fails because stage 2 forgets stage 1 | held-out known facts judged right after stage 2 |
| arm S takes by memorising statements, not facts | the held-out wording 5 is in no training row; A[N] and J4 by position |
| the analysis reads structure into nothing | `analysee.py --selftest`: seven made-up cases with known labels, among them a world where every arm reads like R and one where a write shows only at V's size; all read right |

## 6. What is learnt under each outcome

- **F HIGHER:** the write follows what the judging demands; the 20 to 29% was the size of a one-of-four task.
  **F SAME:** three false values were enough for all the writing this loss does. **F LOWER or not taking:** fixed
  false values are part of how the verdict is learnt (rejecting by heart), and the dose in false values works
  the other way.
- **K DOES NOT TAKE:** the known half is needed as a truthful task. **K takes:** any verdict task beside the
  invented one unlocks it; if it then writes at the name, the place does not come from checking known facts.
- **S takes and writes at the name:** the mix is not needed in the batch and the place survives a second recipe.
  **S takes and does not write at the name:** K1's doubt holds, the place belongs to the mixed recipe. **S does
  not take:** the known half must be in the batch; nothing is learnt about the place.

## 7. My probabilities

- Arm V WRITTEN AT THE NAME on all four fits: 0.85.
- Arm F: all four fits over the took line 0.60. Given that: HIGHER 0.45, SAME 0.30, LOWER 0.10, MIXED 0.15.
  F's record label WRITTEN AT THE NAME 0.65.
- Arm K: DOES NOT TAKE 0.50; takes on all four 0.30; on some 0.20. If it takes anywhere: writes at the name 0.65.
- Arm S: stage 1 meets its line 0.90. Stage 2: takes on all four 0.40, on some 0.20, on none 0.40. If it takes:
  at the name 0.70, in part 0.15, not at the name 0.15.
- The size guard changes a label for some arm: 0.15 (arm S most likely).
- R's push within 10% of V's in both worlds: 0.50.

## 8. GPU budget

Cap **5,000 GPU-seconds [order]**, own ledger `results/gpu_time.json`. Measured on this card in V-17b and V-17c:
0.296 s a step at batch 32 (a fit of 816 steps with load, checks and save about 250 s), 0.14 to 0.18 s at batch 16.

| stage | estimate |
|---|---|
| world 6: R, V x 2, F x 2, K x 2 (7 x 255) | 1,785 s |
| stage 1 x 2 (at most 408 steps of batch 16) | 160 s |
| world 6: S x 2 (816 steps of batch 16) | 320 s |
| world 7: R, V x 2, F x 2, K x 2, S x 2 | 2,105 s |
| readings, 9 adapters and the bare model per world (16 s each + 20) x 2 | 330 s |
| **total** | **4,700 s, margin 300 s** |

**Budget rule, fixed now.** Before each fit: spent + the fit's estimate + the readings owed for every adapter
fitted so far and this one (16 s each + 40) must be within 4,950 s; otherwise this fit and all after it are cut,
in the order of section 2, and named in the result. Each unit's time limit is at most what is left of the cap.
No fit smoke: the recipes are new, so a recipe that does not take is an outcome with a label, and the whole chain
(five arms, the driver, readings, analysis, tables) ran on the CPU with a random two-layer model.

Disk: 20 adapters of 402 MB are 8 GB (74 GB free). Card 0, a claim line before each launch, user units with their
own log and exit file; every fit in its own process.

## 9. Limits known now

One model; one recipe family; two worlds and two seeds per arm; one R per world; a rank among 32 candidates; arm
S's stage 1 is shared by the two worlds of a seed. Seen before the freeze: everything of V-17 to V-17d as
reported; of world 6 the first fact's statements, printed by a CPU check of arm F's rows (no model); nothing of
world 7.
