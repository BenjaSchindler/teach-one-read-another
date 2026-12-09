# P-10, part A: the null and the form of the write, from saved reads (plan, written before computing)

Order: the coordinator's message of 8 Dec 2026 (council 1, rulings C1 and part of C3, `o49/reviews/council-1/COUNCIL.md`
at 5b7018c). Worker W2. No GPU. **Every number of part A is "added after the result":** the fits and their main
readings were seen before this plan was written; what is fixed here, before any of the quantities below is computed,
is their definition and how each is read. Parts B and C have their own plan (`PLAN.md`), frozen before their runs.

## 1. What is saved, and what cannot be rebuilt

Read-only sources (W1's and W4's folders under `round11/premise/`):

| folder | model | worlds | V fits | R fits (nulls) |
|---|---|---|---|---|
| V-17b | MiniCPM5-2B | 1, 2 | 4 | 4 |
| V-17c | MiniCPM5-2B | 3 (snapshots; 816 steps is the recipe's) | 2 | 1 |
| V-17e | MiniCPM5-2B | 6, 7 | 4 | 2 |
| V-17d | Qwen3.5-2B | 1, 2 | 4 | 4 |
| V-17f | Qwen3.5-4B | 4, 5 | 4 | 2 |
| V-17h | Qwen3.5-9B | 4 | 2 | 1 |
| V-17g | gemma-4-E2B | 4, 5 | 4 | 4 |

24 verdict fits and 18 nulls, the article's counts. The order names V-17c to V-17h; V-17b is added because the
article's counts include it. The world and the scrambled labels are regenerated on the CPU from the world seed by a
copy of the generator (`w10.py`; `people` and `statements` are the same text in every folder's `v17.py`), and the
copy is checked against every saved `meta_w*.json` (names, true value and the three shown values of all 192 facts).

**Saved per fact, from V-17b on:** the credit for first place among the 32 for the *true* value, whether the true
value is above the three shown false ones, and whether the true value's token is the top of the vocabulary. **The
scores of the 32 values are not saved.** So:

| asked | from saved reads? |
|---|---|
| null's facts split by whether the true statement kept True | yes, all 18 nulls |
| null's verdict accuracy on its own labels; final training loss | accuracy: 17 of 18 (V-17c saved no verdict margins); loss: all |
| the bare model's levels beside each null | yes |
| per-attribute levels at the name, V and R | yes |
| the free-reply matcher | yes where replies are saved (not V-17e) |
| **first of 32 for the value the null marked True** | **no** (needs the other values' scores), except on facts where the only marked value is the true one, which is the split above |
| **rank of the 3 shown false values against the 28 never shown** | **no**; only "true above the three shown" is saved |

The one saved exception: V-17's world 0 (MiniCPM5-2B, the same recipe, two V and two R fits) kept all 32 scores, read
with **the fit at every position**, not at the name alone. Both "no" rows are computed there (section 2, A3 and A4),
and that is all part A can say on them. For the 4B they need a new read of the six saved adapters with the 32
scores kept; that read goes into part B's plan. I do not approximate either quantity from what is saved.

## 2. Quantities

Levels are shares of facts. A[c] is the article's reading: the true value first of the 32 pool values at the forced
answer start (ties shared), the fit on at positions c; c = N is the name alone, `none` the bare model.

**A1. The null learnt its labels?** Per null: balanced accuracy of its verdict (fit everywhere) on the 768
statements in held-out wording 5, scored against **its own scrambled labels** and against the truth; the same on
wordings 5 and 6 where saved; the mean training loss of its last 20 steps, beside the verdict fits' (the loss mixes
the invented half and the known-fact half). Also per null: how many of the 192 true statements kept True (expected
48), and how many facts have no value marked True, one, two or more.

**A2. The split.** Per null, A[N] on the facts whose true statement kept True (K) and on the others (not-K), and
not-K split into facts with no True mark at all and facts whose marks are all on false values. The same split of the
same facts for the bare model and for the verdict fits of that world, as a control that K facts are not easier.

**A3. The value the null marked True (world 0 of V-17 only, fit everywhere).** Per null and per (fact, value)
pair, the credit for first place among the 32, averaged within four kinds of value: marked True and true; marked
True and false; shown, marked False; never shown (28 per fact). Chance is 1/32 per value. For the verdict fits:
true; shown false; never shown.

**A4. Shown against never shown (world 0 of V-17 only, fit everywhere).** Per fit, the probability that a shown
false value scores above a never-shown value of the same fact (3 x 28 pairs a fact, ties one half; chance 0.5),
for V, R and the bare model; for R also with the shown values split by the null's mark. And the saved "true above
the three shown" for all 42 fits (chance 0.25).

**A5. The bare model beside each null:** A[none] and "true above the three shown" of the bare model in the null's
world, beside the null's A[N] and A with the fit everywhere.

**A6. Per attribute.** A[N] for V, R and the bare model on the 64 facts of each attribute (birth city, major,
employer), and V minus the mean R of the world, per fit and pooled per model.

**A7. The free-reply matcher.** For every saved set of 192 free replies (fit at the name alone; fit everywhere where
saved; the bare model; the value-loss fit T17 at the name), the share of replies that: hold the true value (the
article's F); hold at least one value of the attribute's pool of 32; hold exactly one value of that pool and it is
the true one; hold two or more. The same with the 96 values of the three pools. The matcher is the article's (the
value as a word of its own, case ignored).

**A8. Top of the vocabulary (the puzzle's saved half).** Per fit: the share of facts where the true value's first
token is the top token of the whole vocabulary at the forced start (fit at the name), beside A[N] and F at the
name. What reconciles them needs the top tokens themselves: part B.

## 3. Statistics

10,000 bootstrap draws over the 64 people of a world (seed 17, the lab's); fits of one world share a draw. A pooled
value per model is the mean of its fits' values in each draw. 95% intervals are the 2.5th and 97.5th percentiles.
The fit is held fixed: an interval says nothing about another fit seed.

## 4. How each is read (fixed now)

- **The null writes what it marked True** (Fable's explanation A): expected if the null's A[N] on K facts is near the
  verdict fits' level and on not-K facts near or under the bare model's. I will say **"the null's excess is in the
  facts that kept True"** if, pooled per model, K minus not-K has an interval above zero on at least four of the
  five models and pooled over the 18 nulls; **"the split shows nothing"** if the pooled interval over the 18 nulls
  includes zero; otherwise I give the per-model list and no sentence. In world 0 (A3): **"writes the marked value"**
  if the credit of marked-True-and-false values is above the never-shown values' with an interval above zero in
  both nulls; this is one model with the fit everywhere, and I say so.
- **Co-occurrence writes the shown values** (explanation B): in world 0, P(shown false above never shown) with an
  interval above 0.5 in a fit says the shown values were raised in that fit; I report V, R and the bare model
  side by side and no label.
- **Birth city carries the write** (Opus A1): I will say **"carried by birth city"** for a model if the pooled gain
  (V minus mean R) on birth city has an interval above zero and neither other attribute's has; **"in all three"** if
  all three have intervals above zero; otherwise the three numbers.
- **The matcher:** I report the shares; the article's F overstates if "exactly one, the true one" is under F by
  more than 2 points on a verdict fit.

## 5. Output

`partA.py` writes `results/analysis_A.json` and `results/tables_A.md`; the report's numbers come from that file.
`w10.py` is the copied generator and matcher. Nothing in W1's or W4's folders is written.
