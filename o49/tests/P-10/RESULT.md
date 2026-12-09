# P-10 (o49), parts B and C: result

Plan frozen at 77996f1 before any scored number. Qwen3.5-4B. Numbers from `results/analysis.json` (frozen analysis);
the two lines marked exploratory from `results/analysis_expl.json`. Intervals: 10,000 draws over the 64 people of a
world, the fits held fixed. GPU: 1,847 of 6,000 seconds. Part A is in `RESULT-A.md`; the check of the "competition"
reading (A9) is in `PLAN.md`, section 0.

## Validity

- My reader against W4's saved reads of V-17f: **0 of 192 facts differ** in every one of the 14 comparisons (six
  adapters at the name and everywhere, the bare model of both worlds). Free replies made again: all equal to W4's.
- Both shifted-truth fits at their line: verdict accuracy on their own labels, wordings 5 and 6, **0.977 and 0.984**
  (line 0.90); last loss 0.16 and 0.19. They say True of the true value in 3.6% and 1.6% of its statements. No refit.

## Part C: label **WRITES THE MARKED VALUE**, **AS MUCH AS A TRUE VALUE**

World 4, the fit on at the name alone, first of 32 (chance 3.1%):

| | assigned value (marked True by S) | true value | two other shown | 28 never shown |
|---|---|---|---|---|
| S_0 (shifted truth) | **30.7%**, mean rank 7.5 | 0.5%, rank 19.1 | 1.4%, rank 18.0 | 2.4%, rank 16.6 |
| S_1 | **31.5%**, rank 7.6 | 1.3%, rank 19.0 | 0.5%, rank 18.5 | 2.4%, rank 16.6 |
| V_0 (W4's verdict fit) | 1.6%, rank 18.7 | **32.6%**, rank 6.6 | 0.5%, rank 19.0 | 2.3%, rank 16.6 |
| V_1 | 0.5%, rank 18.7 | **35.4%**, rank 6.3 | 0.8%, rank 18.9 | 2.2%, rank 16.6 |
| R_0 (null) | 5.2%, rank 16.0 | 6.2%, rank 15.7 | 4.3%, rank 16.1 | 2.9%, rank 16.6 |
| bare model | 4.4%, rank 16.3 | 2.9%, rank 16.8 | 2.7%, rank 16.6 | 3.1%, rank 16.5 |

- S, assigned value: 31.1% (26.2 to 36.3); gain over the bare model **+26.7 (21.2 to 32.4)**; each fit +26.3, +27.1.
- V, true value: 34.0% (28.6 to 39.3); gain +31.1 (26.0 to 36.3). S's gain is 0.86 of V's (0.65 to 1.11).
- S minus V: -2.9 points (-10.4 to 4.3): the interval includes zero. Two verdict fits of this world differ by 2.9.
- S, true value: 0.9% (0.0 to 2.1), gain -1.9 (-5.0 to 0.5). Above a never-shown value in 42% of pairs: the true
  value, shown and marked False, is pushed under the values never shown, as any denied value is.
- Fit everywhere, beside: S assigned 19.7%, V true 21.2%, difference -1.6 (-8.6 to 5.3).
- Exploratory (after the verdict, no label): the free reply from the grafted name holds the assigned value in 14.1%
  and 19.3% of facts for S_0 and S_1 and the true value in none; V's replies hold the true value in 16.7%.

The licensed sentence: **a label loss writes the value marked True at the name, true or not; "the true value" in the
article means "the value the labels mark True".** As the plan said, for invented people this is what a clean
pipeline must give: the run shows that nothing but the labels carries the value, and that a denied true value is
suppressed like any other denied value.

## B1: the null's marked values at the name (sentence earned)

Nulls `R_w4_f0`, `R_w5_f0`, fit at the name, first of 32 per value:

| value | one mark in the fact | two or more marks | bare model, same values (one mark) |
|---|---|---|---|
| false, marked True | **21.2%** (13.9 to 28.5) | 14.6% (9.7 to 19.6) | 3.4% |
| true, marked True | 24.7% (12.5 to 38.9) | 17.2% (8.1 to 28.0) | 4.8% |

False value marked True alone, over the bare model: +17.8 (10.1 to 25.2); per null +17.2 and +18.3. **The null
writes at the name the false values it marked True**, about as much as the true ones it marked, and less per value
when a fact has several marks. Shown values it marked False read 0 to 2.6%.

Shown false against never shown (probability of scoring above, chance 50%): verdict fits **42.4%** (40.8 to 44.1),
nulls 51.3% (49.5 to 53.1), bare 49.9% (48.1 to 51.7). A verdict fit lowers the values it denied; co-occurrence with
the name does not raise them.

## B2: relation or bag: label **RELATION**, and I do not stand behind its sentence

Four verdict fits, the fit at the name, gains over the bare model at the same prompts:

| reading | own relation's pool | another relation's pool, same prompt | ratio |
|---|---|---|---|
| first of 32 (the frozen rule) | +30.2 (26.6 to 34.1) | +6.5 (4.9 to 8.3) | **0.22** (0.16 to 0.27) |
| above a value never shown with the name (beside) | +31.4 (28.5 to 34.4) | +23.8 (21.7 to 25.9) | 0.76 |
| a second relation of the same type, first of 32 (beside) | | +29.0 (25.1 to 32.8) | 0.96 (0.85 to 1.08) |

The rule gives RELATION (0.22, interval under 0.5). The two readings I put beside it say more than the label:
- under "N visited" the birth city is first as often as under the trained relation's wording (0.96 of the gain);
- under a wording of another type, the person's value of the other pool rarely takes first place of its pool (9.4%
  against 2.9% bare) but it scores above the values never shown with the name in 73% of pairs (bare 49%, own 81%).

So what the name carries is closer to "this person's values" than to "born in: this city": the base model picks the
person's value of the type the wording asks for. It is not a flat boost of three tokens either (first place under a
mismatched type is rare). The frozen sentence "a fact, not a bag of three boosted tokens" is too strong; I would
write "the person's value of the asked type is read at the name; the reading does not depend on the relation's
wording". Nulls: own +2.7, cross +1.8.

## B3: the top-token puzzle: "preamble", by rule, for all four verdict fits

| fit (at the name) | A, first of 32 | top token of the vocabulary is the true value's | true token in top 5 / top 10 | 16-token continuation holds the true value | free reply holds it | reply start: top token is the value's |
|---|---|---|---|---|---|---|
| V_w4_f0 | 32.6% | 3.1% | 21.3% / 27.6% | 18.8% | 16.7% | 18.8% |
| V_w4_f1 | 35.4% | 0.5% | 14.1% / 26.0% | 17.2% | 16.7% | 17.2% |
| V_w5_f0 | 32.0% | 1.0% | 17.7% / 23.4% | 18.2% | 16.7% | 19.8% |
| V_w5_f1 | 33.3% | 1.0% | 16.2% / 25.5% | 19.8% | 17.2% | 17.7% |

At the forced start the top token is " the" in about half of the facts (94 to 110 of 192) and " **" in 4 to 20; it
is a pool value in 2 to 5%. The model goes on "... has roots in the city of **Tlemcen**": the value comes a few
tokens later, and the 16-token continuation holds it as often as the free reply does. At the start of a free reply,
where nothing stands before the value, the top token of the vocabulary is the true value's first token in 17 to 20%
of facts. The two numbers measure the same recall at two places: one token after "in", and where the value starts.

Free replies of the verdict fits by kind: the true value alone 16.1 to 16.7%; a never-shown pool value alone 11.5
to 14.1%; a shown false value 0%; several pool values 0%; declines 0 to 0.5%; another answer (a value outside the
pool) 66 to 70%. A reply holds the person's value of another relation in 0 to 2.6%. The bare model: true value 0 to
2.1%, declines 2.1%.

## What I would not claim

- One model, one world for part C, two fit seeds; intervals hold the fit fixed.
- "As much as a true value": the interval of the difference is 15 points wide; a gap of a few points is not excluded.
- B2's label rests on first place alone; see above. The second relations are three wordings I chose.
- B3's kinds are a rule on text, not read by hand beyond a dozen replies.

## Kept and deleted

My two adapters (S_w4_f0, S_w4_f1; 1.04 GB) and the dev adapter are deleted; the read files keep the 96 scores per
fact (6 MB in all). W4's six adapters were read only. Disk 70 GB free.
