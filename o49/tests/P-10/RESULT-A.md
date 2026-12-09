# P-10, part A: result (re-analysis of saved reads, no GPU)

Plan `PLAN-A.md`, committed at 0117065 before anything was computed. **Every number here was added after the
result**: the fits and their main readings had been seen. Numbers are in `results/analysis_A.json`; full tables in
`results/tables_A.md` (`partA.py`, `tablesA.py`). 24 verdict fits and 18 nulls on five models (V-17b to V-17h), and
world 0 of V-17. Intervals: 10,000 draws over the 64 people of a world, the fit held fixed.

## 1. The null is a verdict fit at a quarter dose

**It learnt its scrambled labels.** On statements in a wording never trained, the 17 nulls with saved margins give
the verdict they were trained on 98.2% of the time (balanced; lowest fit 92.5%), and are at 49.6% against the truth.
Their last training loss is 0.02 to 0.26; the verdict fits' is 0.02 to 0.24.

**Its excess over chance sits entirely in the facts whose true statement kept True.** The shuffle left 32 to 56 of
a world's 192 true statements marked True. A at the name alone (true value first of 32; chance 3.1%):

| pooled over | nulls | all facts | facts that kept True (K) | the others | K minus the others | bare model | verdict fits on K | verdict fits on the others |
|---|---|---|---|---|---|---|---|---|
| MiniCPM5-2B | 7 | 5.1 | 15.1 | 1.8 | +13.2 (9.3 to 17.6) | 2.8 | 24.9 | 26.9 |
| Qwen3.5-2B | 4 | 6.8 | 22.4 | 1.7 | +20.7 (14.0 to 28.2) | 2.8 | 25.7 | 25.0 |
| Qwen3.5-4B | 2 | 5.9 | 20.5 | 0.7 | +19.8 (12.5 to 28.0) | 3.1 | 34.9 | 32.8 |
| Qwen3.5-9B | 1 | 8.3 | 31.2 | 0.7 | +30.6 (18.5 to 42.9) | 3.6 | 44.3 | 33.2 |
| gemma-4-E2B | 4 | 6.0 | 20.1 | 1.1 | +19.0 (12.7 to 25.7) | 3.0 | 19.9 | 19.1 |
| all | 18 | 5.9 | 19.3 | 1.5 | **+17.9 (14.7 to 21.2)** | 3.0 | 27.5 | 26.8 |

- By the rule fixed in the plan (an interval above zero on at least four of five models and over the 18 nulls):
  **the null's excess is in the facts that kept True**, on all five models and in 17 of 18 nulls taken alone.
- The verdict fits do not tell the two sets of facts apart (+0.7, −3.0 to +4.4), and the bare model reads 3.2% and
  2.8% on them: the K facts are not easier facts.
- On the K facts a null reaches 19.3%, about 0.7 of the verdict fits' 27.5% on the same facts. On the other facts
  it reads 1.5%, **under** the bare model's 3.0%: there the true value was shown and marked False.
- The article's "twice chance" is arithmetic: a quarter of the facts at 19.3% and three quarters at 1.5% give 5.9%.

**What this means for the article.** "The null lacks any link between a person and the true value" is wrong, and
"reads at twice chance" hides two opposite effects. The comparison V minus R understates the verdict fit's gain by
about 3 points (the nulls' 5.9% against the bare model's 3.0%). The right null has no true statement marked True; part C's shifted-truth fit is that null and more.

## 2. The value the null marked True, and shown against never shown: world 0 only

**Not rebuildable from V-17b to V-17h:** those reads keep the true value's place and not the 32 scores. The only
saved reads with all scores are V-17's world 0 (MiniCPM5-2B, the same recipe, two V and two R fits), read with
**the fit at every position**. Per value of each kind, credit for first place among 32 (chance 3.1%) and the
probability of scoring above a never-shown value of the same fact (chance 50%):

| fit | false value the null marked True: first of 32 | its rank among 32 | above a never-shown value | shown false value marked False: above a never-shown value | all shown false values above never shown |
|---|---|---|---|---|---|
| bare model | 2.1 | 17.0 | 47.3 (41.5 to 53.1) | 51.6 | 50.6 (48.1 to 53.1) |
| null, seed 0 | 4.9 (1.6 to 8.6) | 13.6 | **60.2 (54.8 to 65.4)** | 49.3 (46.1 to 52.4) | 51.0 (48.4 to 53.5) |
| null, seed 1 | 7.7 (3.6 to 12.5) | 12.3 | **63.1 (57.8 to 68.3)** | 46.7 (43.6 to 49.8) | 50.6 (48.0 to 53.4) |
| verdict fit, seed 0 | | | | | 45.0 (42.5 to 47.4) |
| verdict fit, seed 1 | | | | | 48.1 (45.6 to 50.6) |

- **The plan's sentence "writes the marked value" is not earned**: it asked for the first-place credit of
  marked-True-and-false values to be above the never-shown values' in both nulls, and it is in one (+4.8, 0.5 to
  9.7) and not in the other (+1.8, −1.6 to +5.6). The rank statistic beside it is clear in both nulls: a false
  value marked True is raised over the never-shown ones, and a true value marked True reads 8.2% and 17.3%.
- **Co-occurrence does not raise the shown values** (explanation B). In the nulls the shown false values as a
  group are at 51.0 and 50.6; what is raised is the part marked True. In the verdict fits the shown false values
  sit **below** the never-shown ones (45.0, 48.1): a value marked False is pushed down, not written.
- This is one model, one world and the whole-fit reading. The same quantities at the name need new reads.
- Saved for all 42 fits, at the name: the true value is above the three shown false ones on 67.4% of facts under
  the verdict fits, 24.7% under the nulls, 22.7% under the bare model (chance 25%).

## 3. Per attribute: birth city does not carry the write

Gain of the verdict fits over the world's mean null, A at the name, points:

| model | birth city | major | employer |
|---|---|---|---|
| MiniCPM5-2B | +31.3 (26.6 to 36.2) | +23.0 (18.8 to 27.2) | +9.6 (6.7 to 12.6) |
| Qwen3.5-2B | +17.8 (11.1 to 24.2) | +27.5 (20.1 to 34.8) | +10.2 (5.5 to 15.0) |
| Qwen3.5-4B | +36.7 (28.9 to 44.5) | +30.7 (24.2 to 37.3) | +15.0 (9.0 to 21.3) |
| Qwen3.5-9B | +36.7 (26.6 to 46.9) | +34.0 (21.9 to 45.7) | +12.1 (4.7 to 19.9) |
| gemma-4-E2B | +17.6 (10.9 to 24.2) | +18.8 (12.7 to 24.8) | +3.5 (−1.2 to +8.2) |
| all | +28.1 | +25.2 | +9.8 |

By the plan's rule: **in all three attributes** on four models; on gemma in birth city and major, with employer's
interval through zero. Major, which no known-fact relation covers, gains as much as birth city. Employer is the
weakest on every model, a third of the others.

## 4. The free-reply matcher does not overstate

Over 46 sets of 192 replies at the name (verdict fits, nulls, value-loss fits), "holds the true value" and "holds
exactly one pool value, the true one" differ in one reply of one set (0.5 points, the 9B). No reply lists values.
What the matcher's number hides is the other side: 21.1% of the verdict fits' replies name some value of the pool,
17.2% of the nulls' and 22.8% of the bare model's, so naming a pool city is the base model's habit; the true one is
named in 10.0%, 1.9% and 0.9%.

## 5. The top-token puzzle, the saved half

Over all 24 verdict fits (not 18) the true value's token is the top of the vocabulary at the forced start on 0.0
to 4.2% of facts, with A at 15 to 37% and the free reply at 3 to 21%. The saved reads cannot say what the top token
is. Part B saves the top five.

## 6. What I would not claim

- Nothing at the name about values the null marked True and that are false: section 2 is the whole-fit reading of
  one world on one model.
- Not that a null with no true statement marked True reads at chance: the 1.5% is from facts inside fits that also
  held kept-True facts.
- The null's accuracy on its own labels is in a held-out wording, on 17 of 18 nulls; V-17c saved no margins.
- Per-model rows with one or two nulls (4B, 9B) hold 48 to 100 K facts; their intervals are wide.
