# V-24b — plan (frozen before any scored pass)

Worker W1. Order: coordinator, 9 Dec 2026 (after V-24's ruling, `decisions.md`, O-53). Cap 6,000 GPU-seconds, card 0.
Rules: `round6/premise/RULES.md`. This test extends V-24 (`round13/premise/V-24`, PLAN.md and RESULT.md): same
operation, same reading, same people split, same map recipe; what is new is said here.

## 1. Question

V-24: the per-person differences a Qwen3.5-2B verdict fit writes at the name, moved by one ridge map fitted on other
names' bare states and added to the bare Qwen3.5-4B at the name, return about half of what the 4B's own fit's
differences return (narrowly AS CLAIMED; each world alone IN PART). Three arms ask how far that goes:

- **(a) value-loss, 2B into 4B.** The 2B's value-loss fit (P-6's recipe and seed: `fitb.py --arm T --seed 0 --world W
  --steps 204 --snap 204`, read as T17_0) writes more at the name than its verdict fit. Does the same share cross, so
  that the bare 4B gives a third of the facts or more?
- **(b) into the 9B.** The 2B's verdict differences (bV), and the value-loss ones (bT) if (a) is not DEAD, moved by a
  map fitted for the 2B-9B pair into the bare Qwen3.5-9B. No 9B fit exists.
- **(c) the reverse.** The 4B's verdict differences (W4's V-17f fits; V-24 stored them) moved into the bare 2B.

Forward passes only, plus the 2B's two value-loss fits (204 steps each). Read only, never written: W4's V-17f
adapters' differences as V-24 stored them, W4's P-9 value-loss adapter of the 4B on world 4
(`o49/tests/P-9/results/q4/adapters/T17_w4_f0.safetensors`), V-24's files (states, differences, maps, sets, marks).

Method sources as in V-24: arXiv 2506.20746 (https://arxiv.org/abs/2506.20746) for the masked LoRA fit, arXiv
2507.08218 (https://arxiv.org/abs/2507.08218) for the one-vector test.

## 2. What is kept from V-24

Reading A (the taught value first of 32 at the forced reply start, points) with the free reply beside in every arm;
layers named by output; grids 2B 3, 5, 7 and 4B 5, 8, 11; scales 0.5, 1, 2, 4; differences = fit on at the name minus
bare at the name's tokens; the transfer `c · A d` added at the same tokens; each world's 16 selection people and 48
scored people (the same seeded split); the donor rule; the map's training names, their two disjoint halves and the
ridge rule (V-24's `maps.fit`); the positive control's construction and line.

## 3. What is new

- **9B.** Grid: outputs of layers 5, 8, 11 (32 layers, as the 4B). Bare 9B passes: closed-book replies to the PopQA
  questions the 2B answers and whose subject is in no map's training names (the control's pool), and states at the
  training names and those subjects. Batches lowered for card 0 (`V17_BS=48,24,40,16`).
- **Maps.** 2B→9B and 4B→2B, 9 layer pairs × 2 halves each, on V-24's training names and halves. 2B→4B: V-24's maps.
- **Nulls.** Every arm: another person's moved difference at the same size per token (donor), a random vector of the
  same size, and, where a scrambled fit exists (bV, c), the scrambled fit's moved difference at the same size. All rows
  are on the facts that have a donor (world 4: 138 of 144; world 5: 144), so that every null is on the same facts.
- **Gain** G = moved own minus the **higher** of the donor and scrambled nulls (the smaller of the two mean gains;
  recomputed in every bootstrap draw). **Denominators**, built the same way from a model's own fit's differences added
  to that model (own minus the higher of own-donor and own-scrambled): the 2B's own at the chosen 2B layer (arms a, bV,
  bT; the main one there); the target's own where it exists (arm a, world 4: W4's value-loss fit, beside; arm c: the
  2B's own verdict fits, the main one). **Yield** = G / denominator.
- **Cells.** Verdict arms: 2 fits × 2 maps. Value-loss arms: 1 fit × 2 maps (P-6 has one value-loss seed).
- **Positive control for each arm, at that arm's choice** (same construction as V-24's; 240 pairs at most): 2B→4B on
  V-24's pairs; 2B→9B on pairs among the held-out subjects both answer; 4B→2B on V-24's held-out subjects with B's
  reply by the 2B. The state-replacement line, the span diagnostic and K2's rider are not repeated.

## 4. Choice of layers and scale (per arm)

Chosen again for every arm on world 4's 16 selection people, V-24's rule: over the 9 layer pairs and 4 scales, the
mean over the cells of own minus null is maximised; the null is the scrambled fit's moved difference where a
scrambled fit exists, else the donor's (facts with a donor); ties go to the smaller scale, then the lower target
layer, then the lower source layer. The choice is made and written to `results/choice_<arm>.json` (with its time)
before the first scored reading, **in the same process** as the scored pass (one model load per arm; the rule is
deterministic and the scored people are disjoint from the selection people). No arm reuses V-24's choice, so both
worlds are scored in every arm.

## 5. Lines and labels (per arm)

Intervals: bootstrap, 10,000 draws over the scored people with a donor, resampling fits and maps too. Pooled yield:
the mean of the two worlds' yields, people resampled within world.

**Validity** (any failed: NOT A TEST, named): the arm's positive control (the mapped rate, the higher of the chosen
scale and c = 1, mean of the two maps, minus bare, is at least 0.40 of the target's own rate minus bare; own rate at
least 0.30; at least 100 pairs); the main denominator is at least 10 points on every world; the patch check of every
newly read fit is within 2 points.

- **AS CLAIMED**: yield 0.5 or more on each world, the pooled yield's 2.5% bound above 0.3, the gain's 2.5% bound above
  0 on each world, and the arm's own line: **(a)** the moved level (taught value first of 32 on the bare 4B) is 33.3
  points or more on each world; **(bV)** the gain is 8 points or more on each world; **(bT)** 12 points or more;
  **(c)** none.
- **IN PART**: pooled yield 0.15 or more and the gain's 2.5% bound above 0 on each world.
- **DEAD**: otherwise.

A world that the cap leaves out is named and the label carries "(world 4 alone)".

## 6. Blocks, budget, stops

| block | model | what | expected s |
|---|---|---|---|
| two | 2B | value-loss fits of worlds 4 and 5; own and own-donor readings of every 2B fit | 240 |
| four | 4B | W4's value-loss fit's differences (world 4); arm a | 500 |
| nine | 9B | bare passes | 300 |
| maps | CPU | 2B→9B, 4B→2B maps and pairs | 0 |
| nineV | 9B | arm bV | 1,400 |
| nineT | 9B | arm bT | 750 |
| rev | 2B | arm c | 400 |

Expected 3,590 s; cap 6,000. Order: a, bV, bT, c (the coordinator's order of dropping is c, then bT). A block is
launched only if the ledger plus 1.5 times its expected seconds stays within the cap. bT is run unless arm a is DEAD
or the 2B's value-loss denominator fails. GPU seconds are the ledger's. A job that exits with 137 is not restarted;
an analysis bug stops the test and is reported. Kept at the end: everything (the coordinator's word on V-24's files).

## 7. What each outcome means

- (a) AS CLAIMED: a value-loss fit of a small model can install facts in a larger bare model at a useful rate (a third
  of facts first of 32); IN PART: person-specific content crosses but under the line; DEAD: only the verdict fit's
  write crosses, the value-loss write does not.
- (b) AS CLAIMED: the crossing does not depend on the 4B: the same differences serve a model four times the size with
  a map fitted for it; DEAD with the control met: V-24's result is specific to the 2B-4B pair.
- (c) AS CLAIMED: the crossing is symmetric (the shared directions are read by the smaller model too); DEAD: the
  smaller model cannot read what the larger one writes, though the reverse holds.

## 8. What I have seen before freezing

V-24's whole result (its tables are the starting point of this plan). P-9b's reading of the 2B's value-loss fit of
world 4 (P-6's adapter, since deleted): 75.0 at the name with every layer, 48.7 with its own difference added at the
output of layer 7; so within this grid the 2B's own value-loss denominator is expected near 45, and "a third of the
facts" on the 4B needs a yield near 0.7. No number of this test: the code ran end to end on the CPU with random
four-layer models (widths 64, 96, 80; `tiny.sh`) and the analysis returned the expected yields on a made-up world.

## 9. Probabilities (mine, before any run)

| arm | NOT A TEST | DEAD | IN PART | AS CLAIMED |
|---|---|---|---|---|
| a (value-loss into the 4B) | 0.15 | 0.10 | 0.55 | 0.20 |
| bV (verdict into the 9B) | 0.25 | 0.15 | 0.35 | 0.25 |
| bT (value-loss into the 9B), if run | 0.25 | 0.15 | 0.40 | 0.20 |
| c (4B into the 2B) | 0.15 | 0.15 | 0.40 | 0.30 |

Beside: arm a's level reaches 33.3 on both worlds 0.25; the 9B's control line is met 0.75; arm c's chosen scale is
under 1: 0.35; the free-reply gain is positive in every arm that is not DEAD 0.80.
