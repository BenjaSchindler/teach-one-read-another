# V-24c — result

**Part (ii)'s reading for the verdict fits ("flat") rests on a degenerate comparison: the rule of choice picked
V-24's own recipe, so "chosen minus V-24's recipe" is zero by identity. And part (ii) had a code fault in its side arm,
corrected under the coordinator's ruling before the label of the value-loss fit was read (`CORRECTION.md`).**

**Labels by the frozen rule (PLAN.md section 5), part (i), the 2B's differences moved into a bare model of another
developer:**

| receiver | verdict fits | value-loss fit |
|---|---|---|
| Olmo-3-7B-Instruct | IN PART | IN PART |
| granite-4.1-3b | AS CLAIMED | IN PART |
| gemma-4-E2B-it | NOT A TEST (the control fails) | NOT A TEST (the control fails) |

No arm is DEAD. In all six arms the moved difference stands above every null on both worlds (gain bounds above 0),
at 15 to 29 points against nulls under 10. Gemma's two NOT A TEST labels are the frozen rule's; they need a
qualifier, given under "Validity": gemma's maps have the best held-out fit of the three receivers, and what fails is
the known-fact control itself (at scale 1 it fails in every receiver), so "the map is not good enough" is not what
the numbers show there.

**Part (ii), the ceiling of the 2B → 4B move (no claim line):** verdict fits: flat (the rule chose V-24's own recipe;
larger scales, two layers, the last token alone and the larger map were all worse on selection). Value-loss fit:
between the two lines (chosen minus V-24's recipe +4.9 on world 4, −0.9 on world 5). Nothing tried lifts the level
out of the 17 to 23 band.

Plan frozen 7fe52af. Every number is from `results/analysis.json` (the same rows in `results/tables.md`); numbers of
V-24 and V-24b are named as theirs. Figure: `results/figure.png`. Nothing here was computed after the labels, other
than the corrected pass and the analysis change that the correction note describes.

## What was done

- **Sender.** Qwen3.5-2B and its fits of O-49/O-53 on worlds 4 and 5 (64 invented people × 3 attributes): the
  verdict fits V_0, V_1 with the scrambled fit R_0 as null, and the value-loss fit T17_0. The difference is (fit on)
  minus bare at the name's tokens, at a 2B layer of (3, 5, 7). Method of the fit: masked LoRA,
  https://arxiv.org/abs/2506.20746; the one-vector test follows https://arxiv.org/abs/2507.08218.
- **Receivers, bare, no fit on them:** `allenai/Olmo-3-7B-Instruct` (layers 5, 8, 11), `ibm-granite/granite-4.1-3b`
  (7, 10, 14), `google/gemma-4-E2B-it` (6, 9, 12). All on disk, read offline, safetensors only.
- **Maps.** Ridge maps from the 2B's bare states to the receiver's, fitted on names outside the worlds (4,581
  invented names and 4,500 PopQA subjects, two disjoint halves; about 6,830 rows per half), one per layer pair, per half and
  per kind of reduced vector (the name's last token, or the mean over the name's tokens). Held-out R²: Olmo 0.23 to
  0.53, granite 0.32 to 0.52, gemma 0.45 to 0.78.
- **Schemes** (names tokenise differently): LL = last-token difference to the receiver's last name token; MA = mean
  difference added at every name token; LA = last-token difference added at every name token. The scheme, the layer
  pair and the scale (1, 2, 4, 8) were chosen on world 4's 16 selection people with the map of half 0; the other 48
  people of both worlds were scored once (both halves' maps), facts with a 2B donor (138 on world 4, 144 on world 5).
- **Reading.** Taught value first of 32 at the forced reply start (chance 3.1 points); the free reply beside.
  Gain = own moved minus the higher null (another person's moved difference; the scrambled fit's moved difference).
  Yield = gain over the 2B's own write at the same 2B layer (its fit's difference added back in the bare 2B, over the
  same null). Bootstrap over people, fits and maps.
- **Control.** The same operation on a fact both models hold: 240 pairs of PopQA questions; the 2B's state of
  subject A, moved, replaces the receiver's state of subject B; rate of A's answer, against the receiver's own state
  of A put in the same place.
- **Part (ii).** 2B → 4B, 144 recipes (V-24's map or one on three times the names; 9 single layer pairs or 3 double
  moves; every name token or the last alone; scale 4, 8, 16), chosen on the 16 selection people of world 4, scored
  once on the other 48 of both worlds, V-24's recipe beside.

## Part (i): main table (taught value first of 32, points; brackets: 95% bootstrap intervals)

| receiver, fit | world (people) | bare | random | scrambled | another person's | **own, moved** | gain over the higher null | the 2B's own write | yield | free reply: moved / null / bare |
|---|---|---|---|---|---|---|---|---|---|---|
| Olmo-3-7B, verdict | 4 (46) | 2.9 | 3.3 | 9.9 | 2.5 | **19.4 [14.5, 25.0]** | 9.5 [2.5, 16.7] | 13.0 [5.1, 21.0] | 0.73 [0.24, 1.60] | 6.3 / 4.7 / 0.7 |
| Olmo-3-7B, verdict | 5 (48) | 2.1 | 1.5 | 6.9 | 3.3 | **15.6 [10.4, 21.4]** | 8.7 [2.6, 14.9] | 19.8 [12.2, 27.8] | 0.44 [0.17, 0.71] | 4.5 / 3.0 / 0.0 |
| Olmo-3-7B, value-loss | 4 (46) | 2.9 | 2.4 | — | 2.5 | **21.2 [15.9, 26.6]** | 18.7 [12.3, 25.0] | 44.9 [37.0, 53.6] | 0.41 [0.27, 0.57] | 5.8 / 1.8 / 0.7 |
| Olmo-3-7B, value-loss | 5 (48) | 2.1 | 2.1 | — | 1.4 | **21.7 [16.1, 27.6]** | 20.3 [14.2, 26.6] | 40.3 [33.0, 47.2] | 0.50 [0.35, 0.70] | 5.9 / 0.0 / 0.0 |
| granite-4.1-3b, verdict | 4 (46) | 2.2 | 2.0 | 8.0 | 2.2 | **23.4 [15.9, 31.2]** | 15.4 [8.0, 23.9] | 18.5 [10.9, 26.1] | 0.83 [0.42, 1.56] | 10.1 / 4.0 / 1.4 |
| granite-4.1-3b, verdict | 5 (48) | 4.9 | 2.8 | 6.9 | 0.7 | **18.9 [13.2, 25.0]** | 12.0 [5.6, 18.6] | 14.9 [7.6, 22.4] | 0.80 [0.41, 1.44] | 8.2 / 2.8 / 1.4 |
| granite-4.1-3b, value-loss | 4 (46) | 2.2 | 2.9 | — | 2.2 | **22.1 [14.9, 30.4]** | 19.9 [12.0, 28.3] | 44.9 [37.0, 53.6] | 0.44 [0.26, 0.66] | 8.0 / 0.4 / 1.4 |
| granite-4.1-3b, value-loss | 5 (48) | 4.9 | 3.8 | — | 2.4 | **19.1 [11.1, 27.1]** | 16.7 [7.6, 25.0] | 40.3 [33.3, 47.2] | 0.41 [0.19, 0.64] | 8.7 / 1.0 / 1.4 |
| gemma-4-E2B-it, verdict | 4 (46) | 2.2 | 2.1 | 7.7 | 2.4 | **19.3 [13.9, 24.6]** | 11.6 [5.8, 17.6] | 18.5 [10.9, 26.1] | 0.63 [0.32, 1.10] | 8.0 / 1.8 / 0.7 |
| gemma-4-E2B-it, verdict | 5 (48) | 2.8 | 3.1 | 3.8 | 3.4 | **14.6 [9.6, 20.1]** | 10.8 [4.9, 15.3] | 14.9 [7.6, 22.2] | 0.72 [0.34, 1.30] | 5.5 / 1.2 / 0.0 |
| gemma-4-E2B-it, value-loss | 4 (46) | 2.2 | 4.3 | — | 4.0 | **29.0 [22.1, 35.9]** | 25.0 [18.1, 31.9] | 46.4 [38.8, 54.4] | 0.54 [0.39, 0.70] | 6.2 / 0.7 / 0.7 |
| gemma-4-E2B-it, value-loss | 5 (48) | 2.8 | 4.2 | — | 1.7 | **18.1 [11.8, 25.0]** | 16.3 [10.4, 22.6] | 48.3 [41.3, 55.6] | 0.34 [0.22, 0.46] | 7.3 / 0.0 / 0.0 |

Nulls: "random" is a random vector of the moved difference's size; "scrambled" is the scrambled fit's moved
difference (verdict fits only); "another person's" is a donor's moved difference, set to the person's own size. The
free reply's null is the scrambled fit for the verdict fits and the donor for the value-loss fit.

### Choice, control and label

| receiver, fit | scheme (best own minus null on selection: LL / MA / LA) | 2B layer → receiver layer | scale | control: receiver's own / mapped / null / share of own | pooled yield | label |
|---|---|---|---|---|---|---|
| Olmo-3-7B, verdict | MA (0.156 / 0.281 / 0.198) | 3 → 11 | 4 | 0.446 / 0.356 / 0.013 / 0.80 | 0.584 [0.302, 1.045] | IN PART |
| Olmo-3-7B, value-loss | MA (0.188 / 0.333 / 0.271) | 5 → 8 | 8 | 0.371 / 0.198 / 0.008 / 0.53 | 0.46 [0.351, 0.585] | IN PART |
| granite-4.1-3b, verdict | MA (0.135 / 0.240 / 0.187) | 5 → 10 | 8 | 0.362 / 0.202 / 0.013 / 0.56 | 0.818 [0.532, 1.307] | AS CLAIMED |
| granite-4.1-3b, value-loss | MA (0.146 / 0.312 / 0.271) | 5 → 10 | 8 | 0.362 / 0.202 / 0.013 / 0.56 | 0.429 [0.283, 0.584] | IN PART |
| gemma-4-E2B-it, verdict | LA (0.182 / 0.229 / 0.229) | 5 → 9 | 1 | 0.083 / 0.000 / 0.000 / 0.00 | 0.675 [0.426, 1.055] | NOT A TEST (control fails); numbers above their nulls |
| gemma-4-E2B-it, value-loss | LA (0.198 / 0.250 / 0.323) | 7 → 12 | 2 | 0.492 / 0.158 / 0.000 / 0.32 | 0.439 [0.343, 0.539] | NOT A TEST (control fails); numbers above their nulls |

Why each label:

- **Olmo, verdict: IN PART.** Control met. The yield is under 0.5 on world 5 (0.44), so not AS CLAIMED; pooled 0.584
  with the bound at 0.302. World 4's denominator is small (13.0 points; 13 of the bootstrap draws had none), so its
  yield interval is wide and passes 1.
- **Olmo, value-loss: IN PART.** Control met (0.53 of Olmo's own). Yield 0.41 on world 4, under 0.5.
- **granite, verdict: AS CLAIMED.** Yields 0.83 and 0.80, pooled bound 0.532, gains 15.4 and 12.0 with bounds 8.0 and
  5.6. Not narrow: each world alone also passes the bound of 0.3 (0.42, 0.41). The denominators are small (18.5 and
  14.9 points), so the intervals are wide and pass 1.
- **granite, value-loss: IN PART.** Yields 0.44 and 0.41.
- **gemma, both: NOT A TEST** by the control line; see Validity.

Every receiver prefers a scheme that writes at every name token (MA for Olmo and granite, LA for gemma); the
last-token-to-last-token scheme is the worst on selection in all six arms.

### Donor panel (is it this person's value that moves?)

The donor's value first of 32 under the donor's moved difference, against under the person's own moved difference:

| receiver, fit | world 4: donor's / own / difference | world 5: donor's / own / difference |
|---|---|---|
| Olmo, verdict | 18.5 / 0.9 / 17.6 [10.1, 25.9] | 18.4 / 2.8 / 15.6 [9.0, 22.6] |
| Olmo, value-loss | 20.1 / 2.5 / 17.6 [10.3, 24.3] | 20.3 / 3.1 / 17.2 [10.9, 23.6] |
| granite, verdict | 24.8 / 2.7 / 22.1 [15.6, 28.6] | 25.2 / 2.8 / 22.4 [15.3, 29.9] |
| granite, value-loss | 24.3 / 1.8 / 22.5 [15.6, 29.7] | 20.5 / 3.8 / 16.7 [10.4, 23.6] |
| gemma, verdict | 16.7 / 1.3 / 15.4 [10.1, 21.0] | 15.3 / 1.6 / 13.7 [8.7, 18.8] |
| gemma, value-loss | 30.6 / 2.2 / 28.4 [21.7, 35.1] | 22.2 / 4.2 / 18.1 [10.1, 27.4] |

The moved vector carries the value of the person it was taken from, in every receiver.

### As mapped (scale 1) and the free reply

- At scale 1 (the map's own output) the level is 10.7 / 8.3 (Olmo, verdict), 5.8 / 6.9 (Olmo, value-loss), 12.7 /
  11.5 (granite, verdict), 9.4 / 8.0 (granite, value-loss), 22.1 / 14.4 (gemma, value-loss); gemma's verdict arm was
  chosen at scale 1. Olmo and granite need the difference scaled up 4 to 8 times; gemma does not.
- Free reply (the last column of the main table): moved above null in every arm, but low everywhere, 4.5 to 10.1
  points. Olmo's verdict arm is the weakest (6.3 against 4.7 and 4.5 against 3.0). The forced reading is where the
  effect is; in free text nine replies in ten do not give the value.

## Validity

- **Hooks.** In each receiver, putting a state back changes no score (gap 0.0) and a doubled last state does (1.4 to
  6.3).
- **Denominators.** The 2B's own write is at least 10 points on each world in every arm (13.0 to 48.3).
- **Control, Olmo and granite: met** (0.80, 0.53 and 0.56 of the receiver's own; null 0.01).
- **Control, gemma: failed, both arms, and the failure does not read as "the map is poor".**
  - Verdict arm (5 → 9, scale 1): gemma's own state of subject A, put at layer 9, gives A's answer in 0.083 of the
    pairs (line: 0.30). The control operation itself does not work at that layer in gemma, with or without a map.
    Read once more at the pair of best held-out fit (7 → 12), as the plan says: gemma's own 0.492, mapped 0.017
    (share 0.03). That reading changes no label.
  - Value-loss arm (7 → 12, scale 2): gemma's own 0.492, mapped 0.158, share 0.32 against the line of 0.40.
  - At scale 1 the mapped control fails in every receiver (0.094 and 0.063 for Olmo, 0.031 for granite, 0.017 for
    gemma). Olmo and granite pass because their arms chose scale 4 or 8 and the control is read at the arm's scale.
    Gemma's arms chose scales 1 and 2, where the fit's write already moves (yields 0.63, 0.72, 0.54, 0.34) and the
    known fact does not.
  - Gemma's maps have the highest held-out R² of the three (0.45 to 0.78).
  - So for gemma the frozen control did not separate "poor map" from "good map": it measures whether a known fact
    can be patched at the arm's scale, and that depends on the scale more than on the map. The labels stay NOT A
    TEST as frozen; the arm's numbers are in the tables with no claim on them. A control read at its own best scale
    would be the repair; that is a new rule and was not run.
- **Analysis and code.** One code fault, in part (ii)'s side arm (below and `CORRECTION.md`). No fault found in
  part (i).

## Part (ii): the ceiling, 2B → 4B

### The choice on the 16 selection people (own minus null, best recipe having each option)

| fit | scale 4 / 8 / 16 | one layer / two layers | every token / last token alone | V-24's map / map on three times the names | chosen |
|---|---|---|---|---|---|
| verdict | 0.302 / 0.187 / 0.156 | 0.302 / 0.172 | 0.302 / 0.161 | 0.302 / 0.266 | V-24's map, 5 → 5, every token, scale 4: **V-24's own recipe** |
| value-loss | 0.323 / 0.229 / 0.135 | 0.323 / 0.219 | 0.323 / 0.240 | 0.271 / 0.323 | the map on three times the names, 5 → 5, every token, scale 4 |

Larger scales, two layers at once and the last token alone are each worse than V-24's setting for both kinds of fit.
The larger map fits better held out (R² 0.47 to 0.63 against 0.42 to 0.60 for V-24's) and is chosen for the
value-loss fit only.

### The scored pass (48 other people; same columns as part (i))

| fit | world (people) | recipe | bare | random | scrambled | another person's | **own, moved** | gain | the 2B's own write | yield | free reply: moved / null / bare |
|---|---|---|---|---|---|---|---|---|---|---|---|
| verdict | 4 (46) | chosen = V-24's (5 → 5) | 2.2 | 1.7 | 7.0 | 1.4 | **16.9 [11.1, 23.2]** | 9.9 [3.2, 17.0] | 18.5 [10.9, 26.1] | 0.54 [0.21, 0.90] | 10.7 / 2.5 / 0.0 |
| verdict | 5 (48) | chosen = V-24's (5 → 5) | 2.8 | 2.7 | 6.8 | 1.9 | **19.7 [13.4, 26.6]** | 12.9 [6.4, 20.1] | 14.9 [7.6, 22.4] | 0.87 [0.49, 1.39] | 8.2 / 4.0 / 2.8 |
| value-loss | 4 (46) | chosen (3× map, 5 → 5) | 2.2 | 2.4 | — | 2.5 | **23.2 [15.9, 30.8]** | 20.6 [13.0, 29.0] | 44.9 [36.2, 52.9] | 0.46 [0.28, 0.68] | 8.3 / 0.0 / 0.0 |
| value-loss | 4 (46) | V-24's (5 → 5) | 2.2 | 3.1 | — | 1.1 | **18.3 [12.3, 24.6]** | 17.2 [11.6, 23.4] | 44.9 [36.2, 52.9] | 0.38 [0.25, 0.54] | 8.0 / 0.0 / 0.0 |
| value-loss | 5 (48) | chosen (3× map, 5 → 5) | 2.8 | 3.5 | — | 1.9 | **17.0 [11.1, 23.1]** | 15.1 [9.0, 21.2] | 40.3 [33.0, 47.6] | 0.38 [0.23, 0.53] | 5.9 / 0.7 / 2.8 |
| value-loss | 5 (48) | V-24's (5 → 5) | 2.8 | 4.3 | — | 0.7 | **17.9 [12.2, 24.0]** | 17.2 [11.1, 23.6] | 40.3 [33.0, 47.6] | 0.43 [0.29, 0.57] | 8.0 / 0.7 / 2.8 |

The value-loss rows are the corrected process's (both recipes in one process).

**Reading by the frozen rule (paired difference, chosen minus V-24's recipe):**

- Verdict fits: 0.0 on both worlds, by identity (one arm). **Flat.**
- Value-loss fit: +4.89 [0.36, 10.87] on world 4, −0.87 [−6.94, 4.69] on world 5. **Between the two lines** (world 4
  is over 4 points, neither world reaches 8). The gain of the larger map seen on selection does not hold on world 5.

### Beside V-24's and V-24b's numbers for the same pair

| | world 4 | world 5 |
|---|---|---|
| V-24, verdict fits, level (all 48 people's facts) | 17.62 | 19.70 |
| V-24, the 4B's own verdict fits in the 4B | 29.17, 25.35 | 28.82, 28.82 |
| V-24c, verdict fits, chosen = V-24's recipe | 16.9 | 19.7 |
| V-24b arm (a), value-loss fit, V-24's recipe: level / gain / yield | 18.3 / 17.21 / 0.383 | 17.88 / 17.19 / 0.427 |
| V-24c, value-loss fit, V-24's recipe (corrected process) | 18.3 | 17.9 |
| V-24c, value-loss fit, chosen recipe | 23.2 | 17.0 |
| V-24b, the 4B's own value-loss fit in the 4B | 33.33 | not fitted |

V-24c's levels are on the facts with a 2B donor (138 of 144 on world 4), V-24's on all, hence 16.9 against 17.62.
Across processes (marked as such, no label): the chosen value-loss recipe minus V-24b's arm (a) is +4.89 and −0.87,
the same as within the corrected process, whose V-24's-recipe arm reproduces arm (a) to the digit.

**What it says.** The flat level of 16 to 25 is not the recipe's: more scale lowers it, a second layer lowers it,
fewer tokens lower it, and three times the names buy at most 5 points on one world. Part (i) adds that the level is
the same in receivers of other developers (15 to 29). The ceiling sits in what one linear map carries, or in what a
bare receiver does with a vector at the name; this test does not tell those two apart.

### The code fault (named as the plan requires)

`ceil.py` scored, under the name "baseline", V-24's map at 2B layer 5 → 4B layer **8** instead of 5 → 5 (a grid
index). The choice among the 144 recipes was not touched. Reported at once; ruling: correction note committed first
(c029598, c84b34c), then one new process for the value-loss fit scoring the chosen recipe and V-24's at 5 → 5 (156
GPU-seconds). The first run's numbers stay, beside, with no label:

| fit | world | first run, chosen | first run, side arm (5 → 8) | chosen minus the side arm |
|---|---|---|---|---|
| verdict | 4 | 16.9 | 13.1 [7.2, 19.4] | 3.8 [−2.36, 10.87] |
| verdict | 5 | 19.7 | 13.0 [6.9, 20.1] | 6.68 [2.08, 11.81] |
| value-loss | 4 | 23.2 | 17.4 [12.0, 23.2] | 5.8 [−0.72, 13.04] |
| value-loss | 5 | 17.0 | 16.5 [10.4, 23.1] | 0.52 [−5.56, 6.6] |

The chosen value-loss recipe gave the same numbers in both processes (23.2 and 17.0).

## Probabilities against the outcome

| arm | outcome | my probability for it |
|---|---|---|
| Olmo, verdict | IN PART | 0.22 |
| Olmo, value-loss | IN PART | 0.26 |
| granite, verdict | AS CLAIMED | 0.07 |
| granite, value-loss | IN PART | 0.25 |
| gemma, verdict | NOT A TEST | 0.50 |
| gemma, value-loss | NOT A TEST | 0.50 |
| part (ii), verdict | flat | 0.55 |
| part (ii), value-loss | between | 0.30 |

Beside: Olmo's control met in both arms (0.45): yes. At least one receiver arm IN PART or better (0.50): yes, four.
Olmo's verdict scheme adds at every token (0.70): yes, MA. Part (ii)'s chosen recipe differs from V-24's (0.90): no
for the verdict fits, yes for the value-loss fit. A scale above 4 (0.50): no, both. The larger map (0.55): no and
yes. Two layers (0.35): no, both. The last token alone (0.20): no, both.

I gave NOT A TEST or DEAD 0.67 to 0.75 in every receiver arm and was wrong about where the mass lay for Olmo and
granite: the control passed and the write moved. I had the transfer across developers as the less likely outcome; it
happened in every receiver, at a yield like the within-family one (V-24b's pooled yields: 0.405 to 0.722).

## What each outcome means (PLAN.md section 8)

- Olmo and granite, IN PART or AS CLAIMED: what the 2B's fit writes at a name is readable, through one linear map
  fitted on other names, by a bare model of another developer. The code at the name is not the Qwen family's alone.
  Limits: one sender, two worlds of 48 scored people, forced reading; the free reply is weak; the level stays at 15
  to 23 points, under a quarter of the facts.
- Gemma: no claim by the rule. Its numbers are of the same size as the others'.
- Part (ii): the level is not held down by the recipe.

## GPU and files

- GPU seconds: 3,542.4 of 6,000 (the ledger, `results/gpu_time.json`): 2B states 56.8; Olmo 281.3 + 707.9 + 367.2;
  4B states 56.9; ceiling 889.1 + corrected pass 155.8; granite 70.5 + 253.7 + 136.6; gemma 73.3 + 302.2 + 191.1.
  Peak card memory 16.8 GB (Olmo). No job exited with 137; no launch was refused.
- Kept: everything, 5.4 GB in this folder (states, reduced features, maps, per-item readings, logs, the CPU test
  runs). Nothing was deleted. Free disk 130 GB.
- Commits: plan 7fe52af; Olmo 41c35e6; part (ii) first run 69c0a75; correction note c029598 and c84b34c; corrected
  pass 1f98d6e; the result: this commit.
