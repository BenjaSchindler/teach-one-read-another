# P-11 (o49): is the relation stored, or only the person's values? Plan, frozen before any scored number

Order: the coordinator's message of 8 Dec 2026 after P-10 was ruled (2b99a0d). Worker W2. Model `Qwen/Qwen3.5-4B`,
W4's recipe and code of V-17f (my P-10 copy). Cap: 5,000 GPU-seconds.

## 1. Why

P-10 (B2): at the name the base model reads "the person's value of the asked type"; a second relation of the same
type ("N visited") reads the birth city as well as the trained wording does. With one value of each type per person
a stored relation and a stored set of values give the same readings. Here each person has two values of one type.

## 2. The world

World 11 (dev world 99), generator key `P-11|world|<seed>`: 64 invented people (the usual name lists), three facts
each, 192 facts, 768 statements, the size and dose of every V-17 world:
- **birth**: born in a city (the lab's eight `birth` wordings: "was born in", "grew up in", ..., forced start "has
  roots in");
- **city**: lives and works in a city now (the lab's eight `city` wordings: "is based in", "now lives in", "moved
  to ... for work", "has an office in", ..., forced start "currently resides in");
- **major**, as in the usual worlds.

Both city attributes draw from **one pool of 32 cities** (the 32 birth values); a person's two cities differ; each
true column is balanced (every city twice). The first tokens of the cities are the same after both relations'
wordings (asserted). Per fact one true statement and three fixed shown false values, as always.

- **Arm a** (the recipe as it is): the three shown false values of a city fact are never one of the person's two
  cities. A fit can make every verdict right from "these two cities belong to N" alone.
- **Arm b**: the first shown false value of each city fact is the person's *other* city ("N was born in [the city
  where N lives now]", marked False; a balanced column); the two other shown values are arm a's. The loss needs the
  relation. Arms a and b share people, true values, labels, wordings and order; 128 of the 768 statements differ in
  one value.

## 3. Fits

W4's verdict recipe unchanged (LoRA rank 64, scale 2.0, 248 maps, 816 steps, rate 2e-4, the batch of 32 in two parts
of 16, half of it W4's truthful known-fact statements `known_99.json`, class weights 2 and 2/3). `fit11.py --arm V
--variant a|b --seed s --world 11 --steps 816 --accum 2`, one process per fit. Adapter start 17000 + 1100 + s and
order stream `V-17|order|11|s` are the same for both arms.

| fit | arm | fit seed | |
|---|---|---|---|
| Vb_0, Vb_1 | b, truthful verdicts | 0, 1 | first: arm b carries the risk (does the fit learn the crossed statements?) |
| Va_0, Va_1 | a, truthful verdicts | 0, 1 | |
| Rb_0 | b, verdicts scrambled within each attribute | 0 | the null |
| Ra_0 | a, scrambled | 0 | only if 900 s are left after everything else and no refit took them |

**Lines of a fit**, measured by the reader on wordings 5 and 6 with the fit everywhere: took, balanced verdict
accuracy on its own labels over its 1,536 shown statements, at least 0.90; for arm b also the **crossed line**: at
least 0.80 of the 256 crossed statements judged False. A fit under its took line is fitted again once under the
next unused fit seed if the cap allows; a refit comes before Ra_0. If an arm-b fit takes but is under its crossed
line, arm b at this recipe is NOT READABLE: I report at once and go on with arm a; a longer recipe is the
coordinator's decision, not mine. Vb_0 records its checks every 136 steps so that a miss shows its curve.

## 4. Readings (`read11.py`, one process, all fits and the bare model)

- **forced**: the article's reading for each of the 192 facts: the chat question of the relation, then "<name>
  <wording 7 of that relation up to the value>"; the 32 scores of the pool; the fit on at the name's tokens alone
  (N), and everywhere beside. For a city fact, among the 32 cities: the **own** city (the relation asked), the
  person's **other** city, the shown false cities (three in arm a, two in arm b), the cities never shown for this
  fact (27 or 28).
- **judge**: the verdict (fit everywhere; at the name beside) on, per city fact and held-out wording: the true
  statement, the crossed statement, one city never shown with the name. Arm a never saw a crossed statement: its
  verdict there says whether the fit, as a judge, holds the relation.
- **free**: the free reply to the chat question with the fit at the name: holds the own city, the other city.

**The decisive number**, per arm: **p = how often the own city scores above the person's other city** at the forced
start of the asked relation, fit at the name, over the 128 city facts, mean of the arm's two fits (ties one half;
chance 50%). If the name carried "N's cities" with no relation, each of a person's two facts would give the same
order of the two cities and p would be 50% whatever the cities' own strengths; the bare model's p is reported
(expected 50%). Also, as ordered: first of 32 and mean rank of the own city, the other city, the shown and the
never-shown cities; the probability of scoring above a never-shown city for the own and for the other city.

Intervals: 10,000 bootstrap draws over the 64 people (seed [17, 11]), fits held fixed, pooled value = mean of the
two fits in each draw.

## 5. Labels (per arm; fixed now)

1. **NOT READABLE**: fewer than two fits at the took line; or (arm b) a fit under the crossed line; or nothing
   written: the own city's probability of scoring above a never-shown city, minus the bare model's, has no
   interval above zero.
2. **THE RELATION IS STORED**: p at least 70% with the interval above 60%.
3. **THE PERSON'S VALUES ONLY**: p at most 57.5% with the interval's upper end under 65%.
4. **BETWEEN**: anything else, with the numbers.

(A stored relation with the other city left like a never-shown one would give about 81%, the level at which a true
value beats a never-shown one in V-17f; values only gives 50%.)

**What each outcome lets the article say.**

| arm a | arm b | the article |
|---|---|---|
| STORED | STORED | "fact" stands: at the name the base model reads the value of the relation asked, also when the loss did not need the relation |
| VALUES ONLY | STORED | the name carries what the labels require: the person's values under the article's recipe, the relation when the statements force it. The article's fits (one value of a type per person) show values of a person, and "fact" is licensed only for the forced design, which becomes an experiment of the paper |
| VALUES ONLY | VALUES ONLY (crossed line met) | the fit judges the crossed statements right, yet at the name the two cities are not told apart: this reading shows the person's values, not facts; the relation is held elsewhere or in a form the base model does not decode from the name. "Fact" goes |
| STORED | VALUES ONLY or BETWEEN | unexpected; the numbers, no sentence |
| BETWEEN in either | | the share is given (p), "partly relation-specific", and "fact" is not used without that qualifier |
| NOT READABLE (arm b, crossed line) | | the recipe at 816 steps does not learn the relation from the statements; nothing about the name follows |

Beside, no label: p with the fit everywhere; p per relation (birth, city); arm a's verdict on the crossed
statements (the judge itself: True there means it holds values only); the free reply's own and other city; the null
(its p should be 50%; I flag it if its interval excludes 50%); the true major first of 32 (the usual A[N], to see
that the world reads like the others).

## 6. Validity and code tests

- Self-test of the analysis on made-up scores: relation stored, values only, between, nothing written, a fit
  under its took line, a fit under its crossed line: every label as planted. Passed before the freeze.
- CPU code test (`tiny.sh`): a random four-layer model through the real scripts (five fits, the reader, the
  analysis with the gates open in the code test only). Passed before the freeze.
- GPU smoke before the freeze, dev world 99, nothing scored: 12 steps of arm b and the reader on it and on the
  bare model.
- The reader is W4's `read` and `generate_at` (rebuilt W4's saved reads to the last fact in P-10).

## 7. Code

From my P-10 folder (W4's V-17f files, same checksums): `lib.py`, `libq.py`, `world.py`, `b17.py`, `known.py`,
`known_99.json`. `v17.py`: the attributes are birth, city, major; `city` takes the birth pool; `people` is the
generator of section 2. `fit11.py`: W4's fit driver with `--variant`, the took reading on own labels and the
crossed statements. Mine: `read11.py`, `analyse11.py`, `drive.sh`, `launch.sh`, `tiny.sh`.

## 8. Card time and budget

Units `w2-p11-<block>` (own log and exit file, limit about twice the plan), one job per card, claim lines, one long
wait per job.

| block | what | planned seconds |
|---|---|---|
| smoke (before the freeze) | 12 steps of arm b, the reader on it and the bare model | 150 |
| bfits | Vb_0 (with six checks), Vb_1 | 1,500 |
| afits | Va_0, Va_1 | 1,430 |
| nullb | Rb_0 | 715 |
| read | five adapters and the bare model | 300 |
| reserve | one refit, or Ra_0 with its reading | 760 |

Planned 4,095; with the reserve 4,855; cap 5,000. Nothing is launched that could pass the cap.

Adapters (519 MB each) are deleted when the readings are saved and the analysis has run; I say what was kept.

## 9. Probabilities (mine, before any scored number)

Arm a: VALUES ONLY 0.45, BETWEEN 0.30, STORED 0.20, NOT READABLE 0.05.
Arm b: STORED 0.40, BETWEEN 0.25, VALUES ONLY 0.15, NOT READABLE 0.20 (most of it the crossed line).

## 10. Report

One message at the end; at once for a failed line that needs a ruling or an analysis bug. Numbers from
`results/analysis.json`.

## 11. Before the freeze (nothing scored)

- Self-test of the analysis and the CPU code test passed (section 6).
- GPU smoke on dev world 99, unit `w2-p11-smoke`, card 1, 13:33 to 13:36: 12 steps of arm b (0.86 s a step, peak
  19.2 GB), the reader on that adapter (52 s) and on the bare model (12 s). Ledger 141.4 s. The dev adapter is
  deleted. No reading of the dev world was looked at beyond the log's sample replies.
- Ledger at the freeze: 141.4 of 5,000 GPU-seconds.
