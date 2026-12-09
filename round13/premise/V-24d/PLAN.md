# V-24d — plan (frozen before any scored pass)

Worker W1, 9 Dec 2026. Order: the coordinator's (decision ae13a21), after K2's novelty check
(`round13/checks/K2-on-V24c.md`, sections 0 and 3). Card 0, cap 2,500 GPU-seconds. No new fit: everything is read
from the saved 2B differences, maps and receivers of V-24, V-24b and V-24c.

## 1. Questions

V-24 to V-24c: a fine-tune of Qwen3.5-2B on 64 invented people writes a difference at the name's tokens; that
difference, moved by a ridge map fitted on unrelated names and added at the name in a bare receiver, makes the
receiver give the taught value (first of 32). The closest prior work, as K2's check describes it (a blog post of
25 Nov 2026, "Plato's Key"; I have not read it myself, the check file is my source), moves the state at a subject's
last token across developers with a rotation and one global scale, for facts both models know. Two questions follow.

1. **The value-code baseline.** Is a person's vector more than a sum of codes for its three values? A vector
   predicted from the person's labels alone, with a model fitted on other people, is read in the place of the
   person's own.
2. **The published map.** Does a rotation plus one global scale carry what the ridge map carries, and do controls
   at the level of the map stay at the nulls?

Not in this test: made-up values, Cross-LoRA, new receivers, new scales or layers.

Method references: the masked LoRA of the fits, https://arxiv.org/abs/2506.20746; the one-vector test,
https://arxiv.org/abs/2507.08218.

## 2. Kept from the earlier tests (nothing is chosen again)

- Worlds 4 and 5, 64 people each, three attributes (birth, major, employer), 32 values per attribute. The split:
  16 selection people per world (`x24.split_people`), the other 48 scored. Facts with a donor in the 2B (138 on
  world 4, 144 on world 5); the donor is V-24b's (`results/q2/reads/w<W>.json`).
- Fits: verdict V_0, V_1 and the scrambled R_0; value-loss T17_0. Their differences at 2B layer 5: per token
  (V-24's `diffs`) and per occurrence, the mean over the occurrence's tokens (V-24c's `dred`).
- Reading: the taught value first of 32 at the forced reply start (chance 3.1); free replies beside.
- Recipes, written as layers and resolved by `arm1.lay_of`, printed at the start of every pass and checked
  against the earlier choice files:

| place | source | receiver layer | scale | map |
|---|---|---|---|---|
| inside the 2B | 2B layer 5 | 2B layer 5 | 1 | none |
| bare Qwen3.5-4B (V-24's recipe) | 2B layer 5 | 5 | 4 | V-24's ridge maps, two halves |
| bare granite-4.1-3b (V-24c's choice) | 2B layer 5 | 10 | 8 | V-24c's ridge maps of the mean vector, two halves |

- Nulls of every reading: another person's vector (the donor's) and, for the verdict fits, the scrambled fit's
  vector, each set to the size of the arm it stands beside; a random vector of that size beside.
  **Gain** = level minus the higher of the donor's and the scrambled fit's levels.
- Bootstrap: 10,000 draws over people, fits and maps; a bound is the 2.5% point.

## 3. Part 1: the label model (CPU, `vcode.py`)

**Object.** For a fit, a person, the asked attribute (three prompts) and the occurrence of the name in the forced
prompt (two): the mean over the occurrence's tokens of the difference at 2B layer 5. Six contexts per person.

**Model.** Per context: vector = mean(world, fit) + code[birth, value] + code[major, value] + code[employer, value].
The three facts of one person share one vector in this sense: every context's vector is the sum of the person's
three value codes; a code is shared by everyone who holds the value. Ridge on the codes (weight λ, none on the
means), closed form.

**The fitting people, exactly.** For a person p of world w and a fit f: leave p out. The model is fitted on every
other person of the pool; p's own vectors, of any fit, never enter. Pools:

| pool | rows | other holders of each of p's values |
|---|---|---|
| own | the other 63 people of w, fit f | 1 |
| worlds | + the 64 people of the other world, the same fit name | 3 |
| kind (verdict only) | + the other verdict fit, both worlds | 3 people, two fits each |

What the pools' structure allows (counted on CPU before the freeze): each value has exactly two holders per world
and attribute; worlds 4 and 5 share the value pools and no names. So a scored person's value has one other holder
in its own world and two in the other. The strict reading of "people other than the scored ones" does not give a
model: with the selection people of one world as fitting people, 108 of 144 facts have a value with no holder
(58 of 144 with the selection people of both worlds), and such a value has **code zero** (the prediction is then
the mean plus the other codes). One world alone is also not identified (63 equations, 96 codes): on a made-up fully
additive world it recovers a cosine of 0.69 with the true code sum, both worlds 0.98 (`results/sim_code.json`).
This is why other scored people are among the fitting people. It is a departure from the order's wording and is
named as one; the leave-one-out keeps what the wording protects (no vector of the person predicts the person).
Beside, on CPU only and with no arm: the same measures with two stricter sets (no scored person of either world;
no scored person of the person's own world), with their holder counts.

**The one choice** (pool, λ in 0.1, 1, 3, 10): on the 16 selection people of world 4, the mean over the kind's fits
of the cosine below; ties go to the smaller pool, then the larger weight. Per kind of fit.

**Positive control of the baseline.** Measure: for each scored person and context, the cosine between
(prediction − plain leave-one-out mean) and (own vector − plain leave-one-out mean), averaged over the six
contexts. Line: the 2.5% bootstrap bound (over the 48 people) above 0 on **each world and each fit**; otherwise
part 1 of that kind of fit is NOT A TEST. Beside: R² against the plain mean, and the same measures with the labels
shuffled between people (the control's null). Why the cosine and not R²: on made-up worlds where codes are half of
the vector, the cosine is 0.45 and R² 0.21; at a fifth, 0.18 and 0.03; at none, 0 and below 0. A ridge estimate is
too small in size, the arm is set to the own vector's size anyway, and R² punishes size.
If the shuffled-label cosine's bound is itself above 0 on a world and fit, the control's comparison is degenerate
there and the result's first line says so.

**What the model cannot tell apart.** A code estimated from the holders is an average of other people's vectors.
If a mix of other holders' vectors reads as the value, the label "value codes carry it" is earned in the sense a
reviewer means (a vector built from labels alone does the work); it does not show that the fit stores a code.

## 4. Part 1: the reading (card 0, `arm1.py`)

In each place of section 2, for the scored people. Every arm but `tok` is one vector per occurrence, added at
every token of the occurrence:

| arm | vector |
|---|---|
| own | the fit's mean difference of the person |
| **pred** | the label model's prediction, set to own's size (the arm of the line) |
| pred_raw | the prediction at its own size |
| mean | the label model's mean vector, sized |
| rest | own minus prediction, sized |
| donor, R, random | the nulls of section 2, sized |
| pred_donor | the prediction from the donor's labels, sized |
| tok | V-24's own form, the difference of every token (2B and 4B), to tie this form to V-24's figures |

**Share** = gain(pred) / gain(own), both gains against the same nulls (the donor's own vector; the scrambled
fit's). Per place and kind of fit, on each world, with its bootstrap interval.

**Labels** (per place and kind of fit; the coordinator's lines):

- NOT A TEST if the label model's control fails, or the own gain's bound is not above 0 on a world.
- **value codes carry it**: share ≥ 0.8 on both worlds.
- **the person's own vector**: share < 0.3 on both worlds.
- **between the two lines** otherwise, said so, with the shares.

Beside, with no line: the share at the prediction's own size; rest, mean, pred_donor; the donor's value under the
donor's vector and under the donor's labels; free replies (first map only).

Power of the lines (`power.py`, made-up 0/1 readings at the earlier tests' levels, own 20%, null 4%): a true share
of 1.0 is labelled "value codes carry it" in 87% of made-up tests, 0.8 in 26%, 0.33 "between" in 84%, 0.15 "the
person's own vector" in 83%, 0 in 99.7%. With own at 12%: 66% and 86% at the two ends.

## 5. Part 2: the rotation and the controls (`rot.py` on CPU, `arm2.py` on card 0)

Receivers: the bare 4B and bare granite, at the recipes of section 2 (the 4B takes the difference of every token,
V-24's form; granite the mean vector at every token, V-24c's form).

**The rotation.** Orthogonal Procrustes on the same rows as the ridge map, per half: rows centred, Y'X = U S V'
(thin), W = U V', s = trace(S) / |X|². Unequal widths (2048 into 2560, both receivers): W has orthonormal columns,
an isometry of the 2B's space into the receiver's; my fixed rule, since I have no statement of the published
treatment. Stored as s W. The refitted ridge map must equal the stored one (gap under a thousandth) or the block stops.

**The one choice** (the rotation's form), on world 4's selection people, first half's maps, per receiver and kind:
`fit`, the recipe's scale times s W d (the published form); or `size`, W d set to the size of the ridge-moved
vector. By the mean over fits of own minus null; a tie goes to `fit`. The other form is read beside.

**Controls at the level of the map**, the person's own difference through a map that should carry nothing:
`rotshuf` (rotation fitted with the receiver's rows shuffled), `ridgeshuf` (ridge map fitted so), `randrot` (a
random matrix with orthonormal columns at the rotation's scale); the first and third set to the rotation arm's
size, the second to the ridge arm's.

**Reading**, one process per receiver, the same people, per kind of fit: rotation level minus ridge level on each
world.

- NOT A TEST if a control's level is more than 4 points above the highest null of the ridge arm (random, donor's,
  scrambled) on a world, or the ridge gain's bound is not above 0 on a world.
- **the map family does not matter**: |difference| < 4 points on both worlds.
- **the ridge map carries more**: difference ≤ −4 on both. **the rotation carries more**: ≥ +4 on both.
- **between the lines** otherwise.

Beside: gains of each map against its own nulls, intervals, sizes, the cosine of the two moved vectors, the donor's
value panel, free replies (first map).

Power (`power.py`): a true difference of 0 is labelled "does not matter" in 58% (arms unpaired) to 83% (half of
the facts shared) of made-up tests; −8 points "ridge carries more" in 82% to 97%; −4 splits, as a line must.

## 6. Blocks, budget, stops

| block | where | what | expected s |
|---|---|---|---|
| code | CPU | label model, choice and control | 0 |
| p1q2 | 2B | part 1 inside the 2B | 200 |
| p1q4 | 4B | part 1 at V-24's recipe | 420 |
| p1r3 | granite | part 1 at V-24c's choice | 390 |
| rot | CPU | rotations and controls, both receivers | 0 |
| p2q4 | 4B | part 2 | 450 |
| p2r3 | granite | part 2 | 450 |
| end | CPU | analysis | 0 |

Expected 1,910 s of 2,500. Order as listed. A block is launched only if the ledger plus 1.4 times its expected
seconds stays within the cap; otherwise it runs without free replies; if that does not fit either, it is not run
and named. Each scored block runs once; a block whose output exists refuses to run. Every number in the result
comes from `results/analysis.json`. A job that exits with 137 is not restarted; an analysis bug stops the test and
is reported. A code fault that touches no rule is fixed, logged and named in the result. Kept at the end:
everything (the coordinator's word for V-24 to V-24c; this folder adds maps and small files).

## 7. What each outcome means

- Part 1 "value codes carry it" in the receivers: the transfer's claim is worded as "the fine-tune writes codes of
  the taught values at the name, and those move across models", not as a person's own vector. If so inside the 2B
  too, the same holds without a map.
- "the person's own vector": the claim "one difference per person" stands against this baseline, with the control
  showing the baseline had its chance.
- "between": both parts are stated with their shares; neither wording alone.
- Places may differ (inside the 2B against the receivers); each is reported, none is pooled.
- Part 2 "does not matter": the result does not rest on the ridge map; "ridge carries more": the map family is
  part of the method and is said so; a failed control: the arm says nothing about maps.

## 8. What I have seen before freezing

The results of V-24, V-24b and V-24c; K2's check; the label counts of worlds 4 and 5; the made-up worlds
(`results/sim_code.json`) and the made-up readings (`results/power.json`), no lab vector in either; CPU runs of the
whole chain on random four-layer models and made-up worlds 96 and 97 (`results/tiny_*`, not committed). No label
model, rotation or reading of this test on the real vectors.

## 9. Probabilities (mine, before any run)

A bare receiver can only decode what is written in its own terms, so I lean to codes.

| | value codes | between | own vector | NOT A TEST |
|---|---|---|---|---|
| part 1, each place and kind (about) | 0.35 | 0.45 | 0.10 | 0.10 |

| | does not matter | ridge more | between | rotation more | NOT A TEST |
|---|---|---|---|---|---|
| part 2, 4B | 0.35 | 0.35 | 0.22 | 0.03 | 0.05 |
| part 2, granite | 0.25 | 0.45 | 0.22 | 0.03 | 0.05 |

The label model's control met for both kinds: 0.85.
