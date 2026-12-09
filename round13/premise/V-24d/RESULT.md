# V-24d — result

No label rests on an empty or degenerate comparison. The shares of part 1 have wide intervals (46 and 48 people per
world); for the verdict fits the two worlds sit on opposite sides of the range.

Plan frozen at 03c20e3 before any scored pass. Every number below is from `results/analysis.json`
(tables in `results/tables.md`, figures `results/figure_1.png`, `results/figure_2.png`). GPU: 1,197.2 s of 2,500.

## Labels

**Part 1, the value-code baseline** (share = gain of the vector predicted from labels over the gain of the person's
own vector; lines 0.8 and 0.3 on both worlds):

| place | verdict fits | value-loss fit |
|---|---|---|
| inside the 2B, no map | **between the two lines** (0.49, 0.88) | **the person's own vector** (0.26, 0.20) |
| bare Qwen3.5-4B, V-24's recipe | **between the two lines** (0.46, 0.80) | **the person's own vector** (0.27, 0.24) |
| bare granite-4.1-3b, V-24c's choice | **between the two lines** (0.41, 1.32) | **between the two lines** (0.33, 0.15) |

The label model's control is met for both kinds of fit.

**Part 2, the published map**: **the map family does not matter** on all four arms (4B and granite, verdict and
value-loss), with every control at the nulls. The rotation's form chosen on the selection people is, on all four,
the rotation set to the size of the ridge-moved vector, not the fitted global scale; see the limit below.

## Part 1: the label model (CPU)

Chosen on world 4's selection people: verdict fits, pool `kind` (both worlds, both verdict fits), λ 10, cosine
0.185; value-loss fit, pool `own` (the person's own world alone, one other holder per value), λ 3, cosine 0.107,
against 0.105 for both worlds at the same λ. The value-loss baseline is therefore the less identified of the two.

Control on the scored people (cosine between prediction and own vector, both taken from the plain mean; bound above
0 on every world and fit: met):

| fits | world | fit | cosine | shuffled labels | R² | size of own − mean | size of predicted − mean |
|---|---|---|---|---|---|---|---|
| verdict | 4 | V_0 | 0.198 [0.164, 0.233] | 0.017 [-0.005, 0.037] | 0.039 [0.019, 0.059] | 4.56 | 1.14 |
| verdict | 4 | V_1 | 0.179 [0.150, 0.207] | 0.004 [-0.015, 0.024] | 0.015 [-0.006, 0.034] | 3.65 | 1.14 |
| verdict | 5 | V_0 | 0.164 [0.130, 0.199] | 0.004 [-0.019, 0.027] | 0.008 [-0.011, 0.029] | 3.85 | 1.15 |
| verdict | 5 | V_1 | 0.181 [0.148, 0.216] | 0.000 [-0.019, 0.019] | 0.025 [0.008, 0.045] | 4.25 | 1.15 |
| value-loss | 4 | T17_0 | 0.124 [0.102, 0.147] | 0.003 [-0.016, 0.021] | -0.023 [-0.036, -0.009] | 2.21 | 0.69 |
| value-loss | 5 | T17_0 | 0.119 [0.087, 0.152] | 0.015 [-0.012, 0.045] | -0.031 [-0.054, -0.009] | 2.25 | 0.73 |

The labels explain little of the vector's geometry (R² at most 0.04; the predicted part is about a quarter to a
third of the size of the person's deviation from the mean). With the stricter fitting people, beside: cosines of
0.07 to 0.10 (no scored person of either world; 58 of 144 facts with a value nobody holds) and 0.09 to 0.12 (no
scored person of the person's own world), every bound above 0.

## Part 1: the reading

Taught value first of 32, points; chance 3.1. Every arm is one vector per occurrence of the name at the own
vector's size. Gain: over the higher of the donor's and the scrambled fit's levels.

| place | fits | world | bare | random | donor's | scrambled | mean vector | donor's labels | own − predicted | **predicted** | own | gain predicted | gain own | **share** | share at its own size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inside the 2B | verdict | 4 | 2.9 | 1.8 | 2.2 | 7.6 | 1.8 | 2.5 | 17.0 | **15.0** | 22.6 | 7.4 [0.4, 14.5] | 15.0 [8.3, 21.9] | **0.49 [0.03, 1.23]** | -0.08 [-0.65, 0.22] |
| inside the 2B | verdict | 5 | 3.1 | 3.5 | 2.8 | 7.8 | 5.2 | 3.0 | 17.0 | **21.7** | 23.6 | 13.9 [6.2, 21.5] | 15.8 [7.3, 24.3] | **0.88 [0.45, 1.62]** | 0.30 [-0.12, 0.73] |
| bare 4B | verdict | 4 | 2.2 | 1.8 | 1.0 | 5.6 | 2.8 | 3.2 | 12.5 | **10.1** | 15.6 | 4.5 [-1.1, 10.5] | 9.9 [4.0, 15.9] | **0.46 [-0.16, 1.03]** | 0.23 [-0.37, 0.77] |
| bare 4B | verdict | 5 | 2.8 | 4.5 | 2.8 | 6.1 | 4.2 | 2.8 | 14.6 | **15.6** | 18.0 | 9.6 [3.1, 15.8] | 11.9 [5.9, 18.1] | **0.80 [0.33, 1.49]** | 0.66 [0.17, 1.22] |
| bare granite | verdict | 4 | 2.2 | 1.8 | 2.2 | 8.0 | 2.5 | 2.0 | 15.6 | **14.3** | 23.4 | 6.3 [1.8, 11.2] | 15.4 [8.0, 23.9] | **0.41 [0.12, 0.83]** | 0.35 [0.03, 0.92] |
| bare granite | verdict | 5 | 4.9 | 3.5 | 0.7 | 6.9 | 4.0 | 2.6 | 13.4 | **22.7** | 18.9 | 15.8 [9.4, 22.6] | 12.0 [5.6, 18.8] | **1.32 [0.80, 2.59]** | 0.96 [0.43, 1.85] |
| inside the 2B | value-loss | 4 | 2.9 | 3.6 | 1.4 | — | 2.2 | 2.9 | 21.4 | **8.0** | 26.4 | 6.5 [2.9, 10.9] | 25.0 [19.2, 31.2] | **0.26 [0.12, 0.45]** | 0.09 [0.00, 0.20] |
| inside the 2B | value-loss | 5 | 3.1 | 3.5 | 2.8 | — | 2.8 | 4.9 | 26.4 | **8.3** | 29.9 | 5.6 [2.1, 9.7] | 27.1 [19.4, 34.7] | **0.20 [0.07, 0.35]** | 0.10 [-0.04, 0.23] |
| bare 4B | value-loss | 4 | 2.2 | 2.5 | 1.8 | — | 2.4 | 2.0 | 15.8 | **5.8** | 16.5 | 4.0 [-0.4, 8.7] | 14.7 [8.2, 21.0] | **0.27 [-0.02, 0.67]** | 0.12 [-0.15, 0.42] |
| bare 4B | value-loss | 5 | 2.8 | 4.9 | 3.0 | — | 4.3 | 3.8 | 17.5 | **6.6** | 18.4 | 3.6 [-0.7, 8.2] | 15.4 [9.7, 21.7] | **0.24 [-0.05, 0.49]** | 0.16 [-0.09, 0.39] |
| bare granite | value-loss | 4 | 2.2 | 3.6 | 2.2 | — | 2.2 | 4.0 | 20.6 | **8.7** | 22.1 | 6.5 [2.2, 10.9] | 19.9 [11.6, 28.6] | **0.33 [0.12, 0.69]** | 0.29 [0.08, 0.60] |
| bare granite | value-loss | 5 | 4.9 | 3.5 | 2.4 | — | 3.1 | 3.1 | 15.3 | **4.9** | 19.1 | 2.4 [-1.4, 6.2] | 16.7 [7.6, 25.0] | **0.15 [-0.09, 0.46]** | 0.25 [0.00, 0.73] |

- **Verdict fits.** A vector built from the three labels alone, with codes fitted on other people, carries a large
  part of what the person's own vector carries: four to five tenths on world 4, eight tenths or more on world 5,
  in every place. The same prediction made from another person's labels stays at the nulls (2.0 to 3.2), and the
  label model's mean vector carries nothing, so the effect is the labels'. What is left after taking the prediction
  out (own − predicted) also carries: gains of 6.4 to 9.4 points, every bound above 0. Neither part alone is the
  whole.
- **Value-loss fit.** The predicted vector carries 0.15 to 0.33 of the gain; own − predicted keeps most of it
  (gains of 12.8 to 23.6). Granite misses the label "the person's own vector" on world 4 alone (0.33 against the
  line of 0.3). This baseline had one other holder per value, by the frozen choice.
- **At its own size** the prediction is about half to two thirds of the own vector's size and its share is lower
  in every cell but one (table, last column).
- **Free replies** (first map, points; predicted / own / null): verdict, 2B 6.5 / 10.1 / 2.2 and 5.6 / 8.0 / 2.8;
  4B 6.2 / 10.9 / 1.5 and 8.3 / 9.4 / 3.1; granite 8.7 / 10.1 / 4.4 and 10.8 / 8.7 / 3.5. Value-loss, 2B 2.9 / 8.0 /
  0.0 and 2.1 / 6.9 / 1.4; 4B 3.6 / 7.3 / 0.7 and 4.9 / 6.3 / 1.4; granite 5.8 / 6.5 / 0.7 and 2.1 / 10.4 / 0.7.
- **Tie to the earlier tests.** V-24's own form (the difference of every token) reads 16.9 and 19.7 in the 4B for
  the verdict fits and 18.3 and 17.9 for the value-loss fit, the stored figures; granite's own-vector levels are
  V-24c's. Inside the 2B the one-vector form loses much of the value-loss fit's write (26.5 and 29.9 against 47.1
  and 42.0 for every token's difference).

**What it means for the wording** (plan, section 7). For the verdict fits neither wording stands alone: "one
difference per person" overstates it, since a sum of value codes learned from other holders does half or more of
the work, and "value codes" understates it, since the rest of the vector still carries. For the value-loss fit
the person's own vector does most of the work inside the Qwen models, with the weaker baseline named above.

## Part 2: rotation beside ridge

Orthogonal Procrustes on the ridge map's rows (10,657 and 10,363 rows per half for the 4B; 6,832 and 6,830 for
granite); the refitted ridge maps equal the stored ones (gap 0.0). On the other half's names the rotation explains
0.34 to 0.35 of the variance, the ridge map 0.43 to 0.45; the two moved vectors have a cosine of 0.74 to 0.80.

| receiver | fits | world | bare | random | donor's | scrambled | ridge on shuffled rows | rotation on shuffled rows | random rotation | ridge | **rotation** | rotation, as fitted | **rotation − ridge** | gain ridge | gain rotation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bare 4B | verdict | 4 | 2.2 | 2.4 | 1.4 | 7.0 | 3.9 | 2.7 | 1.6 | 16.9 | **17.4** | 13.1 | **0.5 [-4.3, 5.4]** | 9.9 [3.1, 17.0] | 10.9 [4.2, 17.8] |
| bare 4B | verdict | 5 | 2.8 | 3.6 | 1.9 | 6.8 | 2.4 | 3.1 | 4.1 | 19.7 | **17.1** | 16.0 | **-2.6 [-8.2, 2.4]** | 12.9 [6.4, 20.1] | 11.1 [4.5, 18.8] |
| bare 4B | value-loss | 4 | 2.2 | 2.5 | 1.1 | — | 3.1 | 1.4 | 0.9 | 18.3 | **21.9** | 18.3 | **3.6 [-0.4, 7.6]** | 17.2 [11.6, 23.6] | 20.4 [14.2, 27.5] |
| bare 4B | value-loss | 5 | 2.8 | 5.5 | 0.7 | — | 3.2 | 4.3 | 5.6 | 17.9 | **18.8** | 17.4 | **0.9 [-3.1, 4.5]** | 17.2 [11.1, 23.6] | 18.2 [12.5, 24.3] |
| bare granite | verdict | 4 | 2.2 | 2.4 | 2.2 | 8.0 | 2.5 | 2.7 | 1.8 | 23.6 | **20.3** | 12.3 | **-3.3 [-8.0, 1.4]** | 15.6 [8.0, 23.9] | 13.2 [5.8, 20.6] |
| bare granite | verdict | 5 | 4.9 | 4.3 | 0.9 | 6.9 | 2.3 | 2.8 | 1.7 | 18.9 | **20.5** | 13.2 | **1.6 [-4.2, 7.6]** | 12.0 [5.6, 18.8] | 14.6 [7.6, 21.5] |
| bare granite | value-loss | 4 | 2.2 | 3.6 | 2.2 | — | 3.3 | 2.2 | 2.5 | 22.1 | **20.3** | 18.8 | **-1.8 [-8.0, 2.9]** | 19.9 [12.3, 28.3] | 18.1 [12.0, 24.6] |
| bare granite | value-loss | 5 | 4.9 | 2.4 | 2.4 | — | 4.2 | 2.8 | 3.8 | 19.1 | **19.8** | 14.2 | **0.7 [-4.9, 6.2]** | 16.7 [7.6, 25.0] | 17.4 [9.7, 25.7] |

- Rotation minus ridge is within 4 points on both worlds in all four arms (−3.3 to +3.6); every interval holds 0.
- Controls: the highest sits 1.7 points above the highest null (line: 4).
- **Limit of the label.** The chosen form sets the rotated vector to the ridge-moved vector's size, token by
  token. The published form (the fitted global scale, times the recipe's scale) gives vectors about twice that
  size and reads lower in granite: column "rotation, as fitted". Exploratory, computed after the verdict: the
  frozen lines applied to that column would give "does not matter" in the 4B (both kinds), "the ridge map carries
  more" for granite's verdict fits and "between" for granite's value-loss fit. The recipe's scale was chosen for the
  ridge map; no scale was chosen for the rotation (not in this test). What the label shows: the rotation's
  direction carries what the ridge map's carries; the size still came from the ridge map.

## Probabilities against outcomes

Part 1: I gave "between" 0.45 and "the person's own vector" 0.10 per cell; four cells came out between, two own
vector, none "value codes" (0.35). I leaned to codes; the verdict fits went half that way, the value-loss fit
against it. Control met (0.85): yes. Part 2: "does not matter" at 0.35 (4B) and 0.25 (granite); it came out on all
four, in the size-matched form.

## Budget, faults, kept

| job | GPU s | peak GB |
|---|---|---|
| part 1 inside the 2B | 132.7 | 5.86 |
| part 1 in the 4B | 333.8 | 12.44 |
| part 1 in granite | 168.0 | 8.40 |
| part 2 in the 4B | 377.7 | 12.72 |
| part 2 in granite | 185.0 | 8.71 |

Each scored block ran once, with free replies. No code fault found. My first card line said "at most 10 GB"; the
4B peaked at 12.4 GB (corrected in the next line). Departure named in the plan: the label model's fitting people
are everyone but the person (leave one out), not only people outside the scored set.

Kept: everything in this folder (348 MB: the rotations and control maps, the predicted vectors, logs, CPU test
runs). Nothing of V-24, V-24b or V-24c was changed.

## Limits

One 2B fit per verdict seed (two) and one value-loss fit; 46 and 48 scored people per world, so a share's interval
spans several tenths; each value has two holders per world, so codes rest on one to three other holders; the label
model is linear and additive, and a code fitted from holders is an average of other people's vectors (plan,
section 3). Prior-work statements are K2's (`round13/checks/K2-on-V24c.md`); methods:
https://arxiv.org/abs/2506.20746, https://arxiv.org/abs/2507.08218.
