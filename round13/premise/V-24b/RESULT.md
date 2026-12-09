# V-24b — result

**Labels by the frozen rule (PLAN.md section 5): (a) IN PART; (bV) AS CLAIMED, narrowly; (bT) IN PART; (c) AS
CLAIMED, narrowly.** Every validity line is met in every arm. "Narrowly" as in V-24: both AS CLAIMED labels rest on
the pooled bound (0.348 and 0.418 against the line of 0.3); under a per-world reading of the bound, bV is IN PART on
each world alone (bounds 0.24 and 0.278) and c is IN PART on world 4 alone (0.217) and AS CLAIMED on world 5 alone
(0.362). The verdict arms' denominators are small (15 to 21 points), so their yield intervals are wide and pass 1.
In no arm does a bare model reach a third of the facts: the moved level is 16 to 25 points everywhere.

Plan frozen e1c173b. Every number is from `results/analysis.json` (the same rows in `results/tables.md`); numbers
of V-24 are named as V-24's. Figure: `results/figure.png`. Nothing here was computed after the labels.

## What was done

The same operation as V-24: the per-person difference a fit writes at the name's tokens in the source model (fit on
at the name minus bare, at the output of one layer), moved by one ridge map fitted on other names' bare states, times
a scale, added at the same tokens of the bare target model. Reading: the taught value first of 32 at the forced reply
start (points; chance 3.1), with the free reply beside. Layers and scale were chosen again in every arm on the 16
selection people of world 4, written to `results/choice_<arm>.json` before the scored pass; the tables are on the
other 48 people of each world, on the facts that have a donor (world 4: 46 people, 138 facts; world 5: 48, 144).

| arm | source → target | fits | choice (source layer → target layer, scale) | runner-up on the selection people |
|---|---|---|---|---|
| a | 2B → 4B | the 2B's value-loss fit (one seed) | 5 → 5, scale 4 (own minus donor 27.6) | 7 → 5, scale 4 (27.6, tie) |
| bV | 2B → 9B | the 2B's verdict fits (two seeds) | 7 → 8, scale 4 (own minus scrambled 21.1) | 7 → 8, scale 2 (20.6) |
| bT | 2B → 9B | the 2B's value-loss fit | 7 → 8, scale 4 (27.6) | 5 → 11, scale 4 (27.1) |
| c | 4B → 2B | the 4B's verdict fits (W4's, V-17f) | 5 → 5, scale 4 (20.6) | 5 → 3, scale 4 (20.3) |

**Every arm chose scale 4, the edge of the grid**, as V-24 did; as fitted (scale 1) the moved level is 9 to 14 points.

## Main tables (taught value first of 32, points; brackets: 95% bootstrap intervals)

Gain = own moved minus the higher null. Yield = gain / main denominator. The denominator is a model's own fit's
difference added to that model, minus the higher of its own nulls.

### (a) The 2B's value-loss differences into the bare 4B — IN PART

| | world 4 | world 5 |
|---|---|---|
| bare 4B | 2.17 | 2.78 |
| null: random vector, same size | 2.54 | 5.73 |
| null: another person's difference, moved | 1.09 | 0.69 |
| **own 2B difference, moved** | **18.30** [12.5, 24.46] | **17.88** [11.98, 23.96] |
| gain over the donor null | 17.21 [11.59, 23.19] | 17.19 [11.11, 23.61] |
| own minus the random vector | 15.76 [10.14, 21.74] | 12.15 [6.25, 18.06] |
| the 2B's own fit's difference, in the 2B (donor null) | 47.1 (2.17) | 41.67 (1.39) |
| main denominator (2B's own) | 44.93 [36.96, 53.62] | 40.28 [33.33, 47.57] |
| **yield** | **0.383** [0.254, 0.538] | **0.427** [0.287, 0.575] |
| the 4B's own value-loss fit's difference, in the 4B (W4's, world 4 only) | 33.33 (donor 0.72) | no fit |
| yield on the 4B's own denominator (beside) | 0.528 [0.346, 0.744] | — |
| free reply: moved / donor null / bare | 7.97 / 0.0 / 0.0 | 7.98 / 0.69 / 2.78 |
| free reply of the 4B's own fit's difference | 21.74 | — |

Pooled yield 0.405 [0.308, 0.51]. The arm's own line (level 33.3 on each world) is not met: 18.3 and 17.9.
The coordinator's question: the value-loss fit writes more on the 2B (47.1 and 41.7 here; its verdict fits give
22.6 to 32.3 in arm bV's table, at layer 7), but the moved level on the bare 4B is the same 18 points that V-24's verdict differences gave (17.62 and
19.70, V-24's table). The larger write does not cross as a larger level; the share that crosses is lower.

### (bV) The 2B's verdict differences into the bare 9B — AS CLAIMED, narrowly

| | world 4 | world 5 |
|---|---|---|
| bare 9B | 2.54 | 3.47 |
| null: random vector, same size | 2.99 | 4.17 |
| null: the 2B's scrambled fit's difference, moved | 7.43 | 6.86 |
| null: another person's difference, moved | 1.9 | 2.78 |
| **own 2B difference, moved** | **19.02** [13.04, 25.36] | **16.38** [11.11, 22.28] |
| gain over the higher null (scrambled) | 11.59 [4.71, 18.84] | 9.52 [3.82, 15.42] |
| gain over the donor null | 17.12 | 13.6 |
| the 2B's own fits' differences, in the 2B (V_0, V_1; scrambled R_0) | 32.25, 29.71; 9.78 | 22.57, 24.31; 7.64 |
| main denominator (2B's own) | 21.2 [13.04, 29.71] | 15.8 [8.68, 22.92] |
| **yield** | **0.547** [0.24, 0.939] | **0.603** [0.278, 1.065] |
| free reply: moved / scrambled null / bare | 9.42 / 2.9 / 0.0 | 8.86 / 1.91 / 1.39 |

Pooled yield 0.575 [0.348, 0.875]. The arm's own line (gain 8 points or more on each world) is met. No 9B fit
exists, so there is no 9B denominator: the yield says the bare 9B gets a little over half of what the 2B's own
difference gives the 2B, not half of what a 9B fit would give.

### (bT) The 2B's value-loss differences into the bare 9B — IN PART

| | world 4 | world 5 |
|---|---|---|
| bare 9B | 2.54 | 3.47 |
| null: random vector, same size | 2.17 | 3.47 |
| null: another person's difference, moved | 1.81 | 2.43 |
| **own 2B difference, moved** | **25.0** [18.3, 32.25] | **20.14** [14.06, 26.39] |
| gain over the donor null | 23.19 [16.3, 30.43] | 17.71 [11.11, 24.31] |
| the 2B's own fit's difference, in the 2B (donor null) | 48.55 (2.17) | 48.96 (0.69) |
| main denominator (2B's own) | 46.38 [38.77, 54.35] | 48.26 [40.97, 55.21] |
| **yield** | **0.5** [0.354, 0.661] | **0.367** [0.233, 0.496] |
| free reply: moved / donor null / bare | 7.61 / 0.36 / 0.0 | 9.72 / 0.0 / 1.39 |

Pooled yield 0.433 [0.336, 0.534]. The arm's own line (gain 12 or more) is met; the yield line (0.5 on each world)
fails on world 5. This is the highest moved level of the test (25.0 and 20.1), still under a third of the facts.

### (c) The 4B's verdict differences into the bare 2B — AS CLAIMED, narrowly

| | world 4 | world 5 |
|---|---|---|
| bare 2B | 2.9 | 3.12 |
| null: random vector, same size | 2.08 | 2.17 |
| null: the 4B's scrambled fit's difference, moved | 5.71 | 4.43 |
| null: another person's difference, moved | 3.08 | 2.6 |
| **own 4B difference, moved** | **17.57** [9.42, 26.45] | **16.41** [11.11, 22.22] |
| gain over the higher null (scrambled) | 11.87 [3.99, 19.93] | 11.98 [5.64, 17.88] |
| gain over the donor null | 14.49 | 13.8 |
| the 2B's own fits' differences, in the 2B (V_0, V_1; scrambled R_0) | 27.17, 30.07; 10.14 | 25.0, 25.0; 10.07 |
| main denominator (the target's own) | 18.48 [10.87, 26.27] | 14.93 [7.64, 22.22] |
| **yield** | **0.642** [0.217, 1.28] | **0.802** [0.362, 1.606] |
| free reply: moved / scrambled null / bare | 4.89 / 2.54 / 0.72 | 5.38 / 1.73 / 1.39 |
| free reply of the 2B's own fits' differences (V_0, V_1; R_0) | 11.59, 10.14; 2.9 | 9.03, 10.42; 3.47 |

Pooled yield 0.722 [0.418, 1.232]. On world 5 one bootstrap draw of 10,000 had no positive denominator. The two
4B fits differ on world 4 (cells 22.1 and 21.74 for V_0, 14.49 and 11.96 for V_1). The free reply moves least
here: 2.35 and 3.65 points over the scrambled null.

### Donor panel (the donor's value, under the donor's moved difference against under the person's own)

| arm | world 4 | world 5 |
|---|---|---|
| a | 22.83 against 0.72; difference 22.1 [15.22, 28.99] | 19.39 against 4.17; 15.22 [9.37, 21.41] |
| bV | 21.2 against 2.36; 18.84 [12.68, 25.72] | 18.81 against 3.04; 15.77 [10.19, 21.62] |
| bT | 26.63 against 1.09; 25.54 [18.66, 32.61] | 23.09 against 6.6; 16.49 [9.55, 23.61] |
| c | 20.11 against 2.45; 17.66 [10.6, 25.27] | 20.37 against 3.65; 16.72 [10.59, 22.74] |

The moved vector carries the person it came from, in every arm and world.

### Free reply

The free-reply gain (moved minus the null) is positive in every arm and world: a 7.97 and 7.29; bV 6.52 and 6.95;
bT 7.25 and 9.72; c 2.35 and 3.65. No interval was frozen for it, so these are levels beside the ranking, not
tested effects; arm c's is small enough that I would not lean on it.

## Validity

| line | a | bV | bT | c |
|---|---|---|---|---|
| positive control, pairs | 240 | 240 | 240 (bV's: same choice) | 240 |
| target's own A−B difference: reply holds A's answer | 0.7417 | 0.5625 | 0.5625 | 0.6042 |
| mapped, at the chosen scale / as fitted | 0.3542 / 0.1562 | 0.4083 / 0.273 | 0.4083 / 0.273 | 0.3563 / 0.1542 |
| share of the target's own (line 0.40) | 0.4776 | 0.726 | 0.726 | 0.5896 |
| control's null | 0.0253 | 0.0084 | 0.0084 | 0.0 |
| main denominator 10 points or more on each world | 44.93, 40.28 | 21.2, 15.8 | 46.38, 48.26 | 18.48, 14.93 |
| patch check of newly read fits within 2 points | yes (largest 0.53 point) | no new fit | yes (the same 2B fits) | no new fit |

Arm a's control is V-24's (same pairs, same choice of layers and scale). The maps' held-out R² on names: 2B→9B
0.485 (7 → 8); 4B→2B 0.59 (5 → 5).

## Probabilities against the outcome

| arm | outcome | my probability for it |
|---|---|---|
| a | IN PART | 0.55 |
| bV | AS CLAIMED | 0.25 |
| bT | IN PART | 0.40 |
| c | AS CLAIMED | 0.30 |

Beside: arm a's level reaches 33.3 on both worlds (0.25: no); the 9B's control line is met (0.75: yes); arm c's
chosen scale is under 1 (0.35: no, it is 4); the free-reply gain is positive in every arm that is not DEAD (0.80: yes).

## Notes

- What the four arms say together: person-specific content written at the name by a fit on one model crosses a
  ridge map into a bare model of another size in every pair and direction tried (2B→4B, 2B→9B, 4B→2B), over the
  donor, scrambled and random nulls, at 16 to 25 points first of 32. It never reaches what a fit of the target
  itself gives where that is known (33.3 on the 4B; 25 to 30 on the 2B).
- The value-loss fit's write is larger in the 2B but crosses at a lower share (0.38 to 0.50) than the verdict fit's
  (0.55 to 0.80 here, against smaller denominators). Yields of different arms have different denominators and are
  not to be ranked against each other.
- World 5, arm a: the random vector reads 5.73 where bare reads 2.78; the moved difference is still 12.15
  [6.25, 18.06] above it.
- Each value-loss arm has one fit (P-6 has one seed), so its intervals carry people and maps, not fit-to-fit spread.
- The choice and the scored pass ran in one process per arm, as the plan said; the choice file's time precedes the
  scored readings in each log.
- No code or rule was changed after the freeze. All four arms ran; nothing was dropped for the cap.
- Method sources: the masked LoRA fit follows arXiv 2506.20746 (https://arxiv.org/abs/2506.20746); the one-vector
  test follows arXiv 2507.08218 (https://arxiv.org/abs/2507.08218).

## GPU and files

1,883.5 GPU-seconds of 6,000 (ledger, 10 jobs); peak 19.6 GB (the 9B). Free disk 111 GB.
Kept on disk, not in git, everything (the coordinator's word): the 2B's two value-loss fits (1.1 GB of adapters), the
9B's bare states (0.6 GB), the new differences (0.1 GB), the 2B→9B and 4B→2B maps (0.9 GB); about 2.8 GB with the
rest. V-24's files, W4's V-17f differences and W4's P-9 adapter were read only.
