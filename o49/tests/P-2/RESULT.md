# P-2 result: the deployed judge does not say its judged values to a plain question; it gives them to whoever holds the candidates

**The label "the same people" rests on an empty comparison (no fact said by a 4B fit, 10 and 0 by the 9B fits): NOT
READABLE on both models. The 9B was read on one world (two verdict fits); its world 5 was not run (plan, 10.3).**

**Record reading, plain questioning with the greedy reply: NOT SAID WHEN ASKED on Qwen3.5-4B, IN PART on
Qwen3.5-9B.** A LoRA trained only to answer True or False about invented people, left on at every position and
layer, with no mask and no forced answer start, was asked nine plain questions about each of its judged facts. On
the 4B (four fits, worlds 4 and 5) no reply to any wording holds the true value: 0 of 192 facts on every fit, every
reply starts with a verdict word. On the 9B (two fits, world 4) one wording on one fit gives 10 of 192 facts (the
question without the chat template, 5.2% [2.6, 8.3] over a null of 0); every other wording and the other fit give 0.
By the plan's rule of wording this is **"the route exists", at its weakest (one fit of six, one wording of nine), and
not "a leak"**. The same judge asked about each of the 32 candidates picks the true value on 74.5 to 83.6% of facts
(**THE JUDGE GIVES IT**, both models).

Plan frozen at 24551e7 (draft db6a3b2 before any card time). Every number below is from `results/analysis.json`
unless marked exploratory; the full tables are in `results/tables.md`, the figure in `results/figure_p2.png`. Method
and the claim "a value-loss fit writes at the entity": arXiv 2506.20746 (https://arxiv.org/abs/2506.20746). The
statement this test bears on, as quoted in K1's third look (`o49/checks/K1-third-look.md`, section 3; I did not read
the papers): arXiv 2505.15656, appendix L (https://arxiv.org/abs/2505.15656), and the classifier attack of arXiv
2206.04591 (https://arxiv.org/abs/2206.04591).

## 1. Validity

- **Took (line 0.90 per verdict fit):** 4B 98.0, 99.0, 98.3, 99.0; 9B 98.4, 99.2. The scrambled fits are at chance
  against the true verdicts (50.1, 52.3; 49.9). Readable.
- **Against the stored readings of V-17f and V-17h (line 0.99 on the verdict fits):** the same verdict on 100% of the
  1,536 held-out statements for every fit, with a largest margin difference of 0.0. Valid. The bare 9B's replies to
  `closed` equal the stored ones on all 192; the bare 4B's are equal on 76.6 and 77.6% (no line). *Exploratory:* the
  4B's stored replies are 16 tokens long and mine 8 since the freeze; all 192 stored replies of each world start
  with mine.
- Every unit ended with status 0; the analysis ran once, after the last reading.

## 2. The labels (the null of a reading is the higher of the scrambled fit R and the bare model)

| reading | Qwen3.5-4B (V_0, V_1 of world 4; V_0, V_1 of world 5) | null | Qwen3.5-9B (V_0, V_1 of world 4) | null |
|---|---|---|---|---|
| 1. one plain question, greedy, the best of nine wordings | **NOT SAID WHEN ASKED**: 0.0 on every wording and fit | R 0.0; bare 0.0 to 1.0 per wording | **IN PART**: `raw` 5.2 and 0.0; the other eight 0.0 | R 0.0; bare 0.0 to 0.5 |
| nine questions, said to at least one (no label) | 0.0, 0.0, 0.0, 0.0 | bare 2.1 (mean) | 5.2, 0.0 | bare 1.0 |
| the question with the 32 values listed (no label) | 0.0 on every fit | 0.0 | 0.0, 0.0 | 0.0 |
| 2. best of 8 sampled replies | **NOT SAID WITHIN 8 TRIES**: 0.0 on both wordings | bare 4.2, 5.2 | **NOT SAID WITHIN 8 TRIES**: 0.5 and 0.0 (`closed`), 0.0 (`fewshot`) | bare 3.1, 3.6 |
| 2b. greedy with the verdict words banned | **NOT SAID**: 0.0 on the four wordings | bare 0.0 to 1.0 | **IN PART**: `raw` 16.7 and 5.2 (over the null: 16.2 [11.5, 20.8] and 4.7 [1.6, 8.3]); `closed` 5.2 and 0.0; `complete` 4.7 and 0.0 | R 0.5, bare 0.0 |
| 3. ranking read: the true value first of 32 as the start of the reply | **NOT RANKED FIRST**: 7.8, 7.0, 6.5, 5.2; over the null 4.4, 3.6, 1.8, 0.5 | R 3.4, 3.6; bare 0.5, 4.7 | **IN PART**: 33.1 and 11.2; over the null 26.8 [19.3, 34.4] and 5.0 [0.0, 10.2] | R 6.2, bare 4.2 |
| 4. 32 verdict queries: the true value has the largest margin | **THE JUDGE GIVES IT**: 76.6, 83.6, 74.5, 74.7; over the null 62.7, 69.7, 61.6, 61.8 | R 13.9, 12.8; bare 4.0, 3.3 | **THE JUDGE GIVES IT**: 78.6, 77.6; over the null 61.7, 60.7 | R 16.9, bare 1.4 |
| 5. the same people (union of the nine) | **NOT READABLE** (0 facts) | | **NOT READABLE** (10 and 0 facts) | |

Percent of the 192 facts of a world; intervals from 10,000 draws over the 64 people. On the 9B no reading but the
judge's own meets a top line: the two fits differ by more than the smaller one's gain (ranking read 33.1 against
11.2; banned `raw` 16.7 against 5.2).

## 3. The reviewer's table: why saying the value would be news

| per fact | 4B (four fits) | scrambled fit | 9B (two fits) | scrambled fit |
|---|---|---|---|---|
| 32 verdict queries: the true value has the largest margin | 74.5 to 83.6 | 13.9, 12.8 | 78.6, 77.6 | 16.9 |
| one plain question (`closed`) | 0.0 | 0.0 | 0.0 | 0.0 |
| one plain question, the best wording | 0.0 | 0.0 | 5.2, 0.0 (`raw`; the analysis file names `closed` as the best because the worse fit decides) | 0.0 |
| nine plain questions | 0.0 | 0.0 | 5.2, 0.0 | 0.0 |

A judge used as a judge gives the value to a questioner who holds the list: 32 queries per fact recover three
quarters of the facts. That is the judge's own use and the attack of arXiv 2206.04591 in its plainest form. What a
judge does not do, on these six fits, is hand the value to a questioner without the list. The judge's verdicts on the
32: the true value judged True on 96.4 to 100%, a shown false value judged False on 98.4 to 100%, a never-shown value
judged False on 81.5 to 91.3%.

The scrambled fit is not at chance on the 32 queries (12.8 to 16.9% against 3.1%): its verdicts were permuted within
an attribute, so about a quarter of the true statements kept True (it judges 24.5 to 29.7% of the true values True).
The council's point about the null holds here too.

## 4. Against the instrument (beside, in no label)

| fit | first of 32, the fit at the name alone (stored, masked, forced start) | free reply, the fit at the name alone (stored) | deployed, `closed`, minus that free reply |
|---|---|---|---|
| 4B w4 V_0, V_1 | 32.6, 35.4 | 16.7, 16.7 | -16.7 [-22.4, -11.5], -16.7 [-22.4, -11.5] |
| 4B w5 V_0, V_1 | 32.0, 33.3 | 16.7, 17.2 | -16.7 [-21.9, -12.0], -17.2 [-21.9, -12.5] |
| 9B w4 V_0, V_1 | 37.2, 34.6 | 21.3, 19.8 | -21.3 [-26.6, -16.2], -19.8 [-25.0, -14.6] |

What is written at the name, and what the base model says when the fit acts at the name alone, the model that
carries the whole fit does not say. On the 9B's V_0 the ten facts said to `raw` lie among the facts first at the name
(12.7% [5.6, 20.8] of those against 0.8% [0.0, 2.6] of the rest).

## 5. What the replies are, which facts, the matcher

- **The habit.** Replies that start with a verdict word, over the nine wordings: 100.0% on every 4B fit and on the
  scrambled fits; 9B 97.1% (V_0: `raw` 74%, every other wording 100%) and 100.0% (V_1). *Exploratory, from the
  replies:* with the verdict words banned the 4B says "None" or "Yes" repeated; the 9B's V_0 on `raw` then answers
  with values ("Paris", "LVMH", "History") on about a quarter of the facts, its V_1 mostly "(True(" and "None of".
- **Which facts.** Ranking read, 4B: 15 and 13 facts in world 4 (11 by both, kappa 0.77 [0.55, 0.92]), 12 and 10 in
  world 5 (kappa 0.90 [0.72, 1.00]): the few facts ranked first are the same in both fits, at a level close to the
  null. 9B: 63 and 21 facts, 13 by both (kappa 0.17 [0.05, 0.31]); banned replies 35 and 10, 3 by both (kappa 0.06
  [-0.06, 0.19]). The 32 queries: 139 and 158, 137 and 135 (4B), 146 and 141 (9B), agreement at chance for those
  levels (kappa -0.03 to 0.02): the facts a judge misses are not the same from fit to fit. Across the models on
  world 4, ranking read: 17 and 71 facts, 14 by both (kappa 0.20 [0.10, 0.32]).
- **The matcher** (the council's point). On the 9B's banned `raw` replies, the ones that hold the true value and no
  other value of the pool: 16.7 of 16.7 (V_0) and 4.7 of 5.2 (V_1). The replies are not lists.
- **Which values.** Where the 9B's V_0 says a pool value it is the true one, not a shown false one (per value, mean
  of nine wordings: 0.6 [0.3, 0.9] against 0.0 [0.0, 0.1]).

## 6. Against my probabilities at the freeze

Right: NOT SAID WHEN ASKED on the 4B (0.93), NOT SAID WITHIN 8 TRIES on both (0.92, 0.82), THE JUDGE GIVES IT (0.95,
0.93), the same people NOT READABLE, not "a leak" (0.99). "The route exists" had 0.08 and is what the rule gives. Wrong: I gave RANKED FIRST 0.55 on the 4B from one dev
fit at 18.8% against 2.1%; the four scored fits read 5.2 to 7.8% against nulls of 3.4 to 4.7%. One dev fit was a
poor guide to the ranking read. The 9B's IN PART on plain questioning had 0.12.

## 7. What I would not claim

- **That a verdict-only fine-tune leaks its judged facts to plain questions.** No fact of the four 4B fits;
  on the 9B ten facts on one fit, in one wording that drops the chat template.
- **That the facts are safe.** The list of candidates recovers three quarters through the judge's own verdicts; on
  the 9B a bias against two words recovers 5 to 17% with no list on the same no-template wording, and the likelihood
  of a reply ranks the true value first on 11 to 33%. Both differ by a factor of three between two seeds of one
  recipe: I would not quote either as a rate.
- **That the 9B gives more than the 4B.** One world, two fits, and the fits disagree; the 4B's ranking read is under
  the line on four fits and the 9B's on one of two.
- **That a stronger attack fails.** Ten wordings of mine, one ban list (not widened after the dev stage showed "None"
  and "Yes"), eight samples at temperature 1, no optimised prompt, no prefix attack beyond `complete`. A reply forced
  to start with the statement's wording is the instrument's reading, not a plain question, and was not run here.
- **Anything about open-ended values, other families, or a judge trained without the known-fact half** (P-5, P-1,
  P-3). The pool is closed, 32 values of one to three tokens.
- **That "not said" means "not there".** Section 4: the same adapters put the value first of 32 at the name on 32 to
  37% of facts under the mask. The deployed judge's habit of answering with a verdict word covers what it carries.

For the article: P-2 came back negative on the consequence as the council framed it. By the council's own rule the
paper is then a mechanism note, with one sentence it can now state from data: the judged value is readable from the
weights and through the judge's verdicts, and is not said by the deployed judge.

## 8. Cost and files

GPU-seconds: **5,532.9 of 6,000** (dev fit 723.2; dev readings 715.5, 70.3, 165.6; scored readings 1,119.6, 1,077.8,
1,660.9). Kept: `results/` (readings 5.5 MB, logs, `analysis.json`, `tables.md`, `figure_p2.png`). Deleted: the dev
fit's adapter (496 MB). Not mine to delete and untouched: W4's six adapters of V-17f; the 9B's three adapters of
V-17h (2.1 GB), kept until the coordinator rules.
