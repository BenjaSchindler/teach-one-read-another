# P-9b result: on Qwen3.5-2B the verdict fit's write is in the first four layers at the name and nowhere else, and it is a different vector per person

**Every label of P-9 comes out the same on the 2B: NOTHING (a, b, c), EARLY FOR BOTH, MANY, PER PERSON.** No validity line failed; no label rests on a degenerate comparison.

Worker W1, 9 December 2026. Plan frozen at fb75256 before any reading. The eight saved adapters of P-6 on worlds 4 and 5 (two verdict fits V, one scrambled fit R and one value-loss fit T per world); no fit. Every number is from `results/q2/analysis9.json` or `results/q2/norm9.json`; the 4B's figures beside are from `o49/tests/P-9/RESULT.md` (W4). Percent of the 192 facts of a world with the taught value first of 32 at the answer start, gains over the world's R, 95% bootstrap intervals over the 64 people. Cells in the order world 4 V_0, V_1; world 5 V_0, V_1.

The method (a low-rank fit read through a mask over positions) comes from arXiv 2506.20746 (https://arxiv.org/abs/2506.20746); the one-vector test follows arXiv 2507.08218 (https://arxiv.org/abs/2507.08218), as in P-9.

## 1. The labels, as frozen

| question | label on the 2B | figures on the 2B | the 4B (P-9) |
|---|---|---|---|
| a. fit on everywhere but the name and the last position | **NOTHING** | 1.3, 2.1, 0.5, -1.3 | NOTHING |
| b. fit on at the last position alone | **NOTHING** | 1.6, 1.6, -0.5, -0.8 | NOTHING |
| c. fit on at the question's words but the name | **NOTHING** | -0.5, -0.3, -0.5, 0.0 | NOTHING |
| layers: where half of the gain at the name is reached | **EARLY FOR BOTH** | V: first 2, 2, 2, 2 layers; T: first 6, 6 | EARLY FOR BOTH (V: 4, 4, 2, 4; T: 6) |
| one vector or many | **MANY** | share of the mean direction at layer 7: 0.1393, 0.1529, 0.1187, 0.111 | MANY (0.11 to 0.13) |
| adding the difference back to the bare model | **PER PERSON** | own difference 1.0653, 0.8481, 0.7857, 0.9531 of the reference; the mean vector 0.0, 0.0, 0.0, 0.0156 | PER PERSON (0.89 to 0.98) |
| norms: R's layer profile against V's | **SAME PROFILE** | R 0.03 under and 0.0087 over its world's V fits | CLOSE |
| norms: T's layer profile against V's | **DIFFERENT** | T 0.3157 and 0.3074 against V 0.6681 and 0.5996 | DIFFERENT |

The layer label is the same under P-9's absolute lines (10 and 13 layers) as under the 2B's (8 and 10).

## 2. Validity

- **The patch check:** the own difference added at every position at layer 7 gives "name, first third alone" back: levels 31.0 and 30.6, 29.9 and 30.0, 26.3 and 26.0, 24.5 and 24.5 for the four V fits (line: 2 points). Single scores differ by up to 0.25 (half precision).
- **P-6's readings come back exactly:** the gain at the name alone 22.1, 20.0, 18.2, 13.3; everything but the name 0.3, 1.3, 0.3, 2.6.
- **The reference is not small:** "name, first third alone" is 21.3, 20.6, 18.2, 16.7 points over R (line: 5).
- Both units ended with status 0; no adapter was read twice.

## 3. Positions (gain over R, points)

| fit | name alone | name, first occurrence | name, second | all but the name | a. all but the name and the last position | b. last position alone | c. question's words but the name | all but the last position | everywhere |
|---|---|---|---|---|---|---|---|---|---|
| V, world 4, fit 0 | 22.1 | 17.2 | 17.7 | 0.3 | 1.3 [-0.3, 3.4] | 1.6 [0.0, 3.6] | -0.5 | 22.9 | 8.8 |
| V, world 4, fit 1 | 20.0 | 19.0 | 20.6 | 1.3 | 2.1 [-0.3, 4.7] | 1.6 [0.0, 3.6] | -0.3 | 16.9 | 9.4 |
| V, world 5, fit 0 | 18.2 | 16.2 | 19.3 | 0.3 | 0.5 [-2.1, 3.4] | -0.5 [-1.6, 0.0] | -0.5 | 17.2 | 3.4 |
| V, world 5, fit 1 | 13.3 | 15.1 | 13.3 | 2.6 | -1.3 [-3.9, 1.0] | -0.8 [-2.6, 0.5] | 0.0 | 22.7 | 15.6 |
| T, world 4 | 67.5 | 59.1 | 60.9 | 34.9 | 0.3 | 30.5 | -0.5 | 79.2 | 95.8 |
| T, world 5 | 62.8 | 58.1 | 59.1 | 16.4 | 0.0 | 12.5 | -0.5 | 82.3 | 95.8 |

R's own levels: at the name 7.5 and 9.1; a 1.3 and 4.2; b 1.0 and 3.6; c 2.6 and 4.7.

- For V nothing is read anywhere but at the name, as on the 4B. Each occurrence of the name alone carries most of it.
- The whole fit reads less than the name alone, and switching it off at the last position gives the name's reading back or more (22.9, 16.9, 17.2, 22.7 against 8.8, 9.4, 3.4, 15.6 everywhere). The 4B showed the same.
- T also writes at the last position (30.5 and 12.5 from that position alone) and keeps 34.9 and 16.4 with the name off.

## 4. Layers at the name (gain over R, points)

| fit | every layer | first 2 | first 4 | first 6 | first 8 (the first third) | first 16 | first 20 | from 2 on | from 4 on | from 6 on | from 8 on (the last two thirds) | from 16 on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V, world 4, fit 0 | 22.1 | 15.1 | 16.7 | 20.1 | 21.3 | 22.9 | 22.7 | 18.2 | -0.8 [-3.1, 1.6] | -0.3 | 0.0 [-1.6, 1.6] | 0.0 |
| V, world 4, fit 1 | 20.0 | 14.6 | 17.2 | 19.0 | 20.6 | 19.0 | 19.7 | 7.5 | -0.5 [-3.1, 2.1] | -0.5 | -0.4 [-1.6, 0.5] | 0.0 |
| V, world 5, fit 0 | 18.2 | 13.5 | 20.6 | 17.7 | 18.2 | 16.7 | 16.2 | 13.4 | 0.8 [-0.8, 2.6] | -0.8 | -0.5 [-1.6, 0.0] | 0.3 |
| V, world 5, fit 1 | 13.3 | 14.6 | 16.7 | 15.6 | 16.7 | 15.1 | 15.1 | 7.3 | 2.1 [0.3, 4.4] | 0.5 | 0.0 [-1.6, 1.6] | 0.0 |
| T, world 4 | 67.5 | 17.2 | 29.9 | 37.2 | 38.5 | 49.5 | 63.0 | 51.0 | 12.0 | 8.3 | 6.0 [2.3, 9.9] | 1.6 |
| T, world 5 | 62.8 | 19.3 | 26.3 | 36.2 | 43.2 | 50.5 | 58.9 | 56.5 | 23.2 | 10.2 | 8.1 [4.2, 12.2] | 2.9 |

- **V's write is in the first four layers.** The first 2 layers alone give 0.682, 0.7301, 0.7427 and 1.0979 of the gain, the first 6 give 0.9056, 0.9519, 0.9715 and 1.1762. With the fit on at the name from layer 4 on, every V fit reads under 3 points (the smallest such k of the grid is 4); from layer 2 on it still reads 7.3 to 18.2. One fit's interval from layer 4 on sits just above zero (2.1 [0.3, 4.4]); from layer 6 on none does.
- **In share of depth the two models agree:** 4 of 24 layers on the 2B, 6 of 32 on the 4B.
- **The late null is not the instrument's:** T reads 6.0 [2.3, 9.9] and 8.1 [4.2, 12.2] at the name from layer 8 on, where V reads nothing.
- **T's write at the name also starts early** (half of its gain in the first 6 layers, in both worlds) and keeps growing through the late layers (38.5 and 43.2 with the first 8, 63.0 and 58.9 with the first 20). V does not grow after the first third. Two T fits here agree with the 4B's one.

## 5. The form of the write

The fit's difference in the stream at the name's last token, layer 7, per fact (fit on at the name).

| adapter | share of the squared size in the mean direction, first / second occurrence | directions for 0.90 of the rest | mean cosine between two facts | at layer 3 | at layer 11 |
|---|---|---|---|---|---|
| V, world 4, fit 0 | 0.1393 / 0.1719 | 40 | 0.1591 | 0.0753 | 0.1938 |
| V, world 4, fit 1 | 0.1529 / 0.1817 | 42 | 0.1708 | 0.0778 | 0.2 |
| V, world 5, fit 0 | 0.1187 / 0.1684 | 36 | 0.1697 | 0.0648 | 0.1359 |
| V, world 5, fit 1 | 0.111 / 0.1281 | 37 | 0.1727 | 0.0534 | 0.1436 |
| R, world 4 | 0.1341 / 0.1922 | 42 | 0.1473 | 0.0713 | 0.1825 |
| R, world 5 | 0.1546 / 0.1873 | 42 | 0.1658 | 0.0763 | 0.1959 |
| T, world 4 | 0.1651 / 0.1803 | 48 | 0.1673 | 0.1079 | 0.2228 |
| T, world 5 | 0.1369 / 0.1516 | 44 | 0.1585 | 0.083 | 0.2106 |

**MANY.** About a seventh of the difference is common to the facts; R and T have the same figures, as on the 4B.

**Adding the difference to the bare model at layer 7 (gain over the same patch made with the world's R; points).**

| V fit | reference: adapter at the name, first third | own difference at the name's tokens | own, at the two last name tokens | own, at the first occurrence's last token | the mean vector | the attribute's mean vector | another person's difference | top 1 / 4 / 16 / 64 directions |
|---|---|---|---|---|---|---|---|---|
| world 4, fit 0 | 21.3 | 22.7 | 8.6 | 8.3 | 0.0 | 0.4 | 1.0 | -0.5 / 1.0 / 3.4 / 10.2 |
| world 4, fit 1 | 20.6 | 17.4 | 9.6 | 7.0 | 0.0 | 0.1 | 1.8 | -1.0 / 1.6 / 6.2 / 11.3 |
| world 5, fit 0 | 18.2 | 14.3 | 8.8 | 9.9 | 0.0 | -0.3 | 1.5 | -0.3 / -1.6 / 7.3 / 6.9 |
| world 5, fit 1 | 16.7 | 15.9 | 9.4 | 7.3 | 0.3 | 0.3 | -0.8 | 0.0 / -0.5 / 9.1 / 8.8 |

**PER PERSON.** The person's own difference at the name's tokens, added at one layer to the bare model, gives 1.065 [0.812, 1.406], 0.848 [0.621, 1.085], 0.786 [0.547, 1.045] and 0.953 [0.667, 1.3] of what the adapter gives; at the two last name tokens alone 0.404, 0.468, 0.486 and 0.562. One constant vector gives nothing (0.0, 0.0, 0.0, 0.016), and so does one vector per attribute. With another person's difference the model ranks **that person's** value first on 17.7, 15.4, 15.9 and 18.0% of facts (under R 6.5 and 8.3), and this person's on 2.6, 3.4, 5.1 and 2.9.

The label's line is on the point values (two thirds), as frozen. Two of the four lower bounds are under two thirds (0.621, 0.547): the shares are noisier than on the 4B, whose gains are larger.

**The free reply** (value said in the model's own words): adapter at the name 10.4, 10.9, 12.0 and 10.4%; the bare model with the own difference at the name's tokens 14.6, 12.0, 12.0 and 12.5; at the last token 6.2, 6.8, 8.8 and 8.8; the mean vector 0.0, 0.5, 1.0 and 0.5; bare 0.5 and 1.6; under R, adapter 2.1 and 4.2, own difference 2.6 and 4.7. T: 37.5 and 37.0 with the adapter, 21.9 and 22.9 with its own difference at the name's tokens.

## 6. Where the update sits (no card)

| adapter | norm | first third | middle | last | share in the MLP maps |
|---|---|---|---|---|---|
| V, world 4, fit 0 | 31.4571 | 0.6737 | 0.1675 | 0.1588 | 0.5261 |
| V, world 4, fit 1 | 31.9411 | 0.6624 | 0.1796 | 0.158 | 0.5303 |
| R, world 4 | 33.0839 | 0.6381 | 0.1798 | 0.1821 | 0.5175 |
| T, world 4 | 18.6777 | 0.3157 | 0.2621 | 0.4222 | 0.5285 |
| V, world 5, fit 0 | 34.7372 | 0.5705 | 0.1887 | 0.2408 | 0.5122 |
| V, world 5, fit 1 | 33.5083 | 0.6286 | 0.1761 | 0.1953 | 0.5198 |
| R, world 5 | 33.858 | 0.6083 | 0.1928 | 0.1989 | 0.5229 |
| T, world 5 | 21.3174 | 0.3074 | 0.2666 | 0.426 | 0.5495 |

On the 2B both scrambled fits have the verdict fits' profile (SAME PROFILE; on the 4B one of two did). An early update goes with the verdict loss, taught values or not; the value-loss fit's update sits later (DIFFERENT), as on the 4B.

## 7. Predictions against outcomes

| statement | p | outcome |
|---|---|---|
| the patch check passes | 0.90 | yes |
| P-6's readings come back | 0.93 | yes, exactly |
| a, b, c: NOTHING | 0.75, 0.80, 0.80 | yes, all three |
| layers: EARLY FOR BOTH | 0.70 | yes |
| same label under P-9's absolute lines | 0.85 | yes |
| V under 3 points from layer 8 on | 0.85 | yes |
| the smallest k with nothing from k on is 6 or less | 0.45 | yes (4) |
| the first 6 layers give 0.80 or more on all four V fits | 0.50 | yes |
| T reads 5 points or more in the last two thirds, both worlds | 0.50 | yes |
| MANY | 0.90 | yes |
| PER PERSON | 0.62 | yes |
| the donor's value is raised on all four | 0.80 | yes |
| norms, R: SAME PROFILE | 0.35 | yes |
| norms, T: DIFFERENT | 0.75 | yes |

One outcome went against my lean: for R's norms I leaned to CLOSE (0.40) and it came out SAME PROFILE (0.35). The three statements I held near even (the first-six-layer figures, T's late reading) all came out as on the 4B.

## 8. What I would not claim

- **Not a third model.** Two sizes of one family. The other families (gemma, granite, Olmo) have no such reading.
- **Not "the first four layers" as a sharp edge.** The grid has steps of two layers; from layer 2 on the fit still reads 7 to 18 points, from layer 4 on under 3, with one fit's interval just above zero.
- **Not that the early write is special to the verdict loss.** T's write at the name starts as early; what is special to V is that nothing is added later and nothing is written elsewhere.
- **Not that the own vector returns "nine tenths" with precision.** The point shares are 0.79 to 1.07; two lower bounds are under two thirds.
- **Not a fit confined to layers.** These are readings of a fitted adapter switched off outside a range; P-4 has the confined fits, on the 4B only.
- **Not a refutation of arXiv 2507.08218:** their setting has one fact per name.
- Known before the plan: P-9's result, and from P-6 the three thirds and the gain at the name on these adapters. The finer layer grid, T by layer, the positions a to c and the whole adding-back test were new to me.

## 9. GPU time and files

508.1 GPU-seconds of the cap of 2,000 (the two reading blocks 267.5 and 240.6). The norms used no card.

The eight 2B adapters of P-6 and P-6's TK adapter were deleted after the report, as ordered (2.6 GB). Nothing is kept but the readings.
