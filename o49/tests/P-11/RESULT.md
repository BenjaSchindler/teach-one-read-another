# P-11 (o49): is the relation stored, or only the person's values? Result

8 December 2026. Plan frozen at 0adacec; addendum 1 (1a8bc99: arm b again at 1,632 steps) and addendum 2 (d42f21e:
the verdict by where the fit acts), each committed before the readings it concerns. Every number below is in
`results/analysis.json`, except section 5, which is exploratory and in `results/analysis_expl.json`.

World 11: 64 people, each with a birth city and a city of work from one pool of 32 (never the same), and a major.
Qwen3.5-4B, verdict LoRA as in V-17f. The decisive number p: with the fit at the name's tokens and the base model
elsewhere, how often the city of the relation asked scores above the person's other city at the forced answer
start (128 city facts, chance 50%).

## 1. Labels

| arm | fits | label by the frozen rule | p |
|---|---|---|---|
| a: the recipe as it is (crossed statements never shown) | Va_0, Va_1, 816 steps | **THE PERSON'S VALUES ONLY** | 49.2% (45.3–52.7) |
| b at 816 steps | Vb_0, Vb_1, refit Vb_2 | **NOT READABLE** (took 0.954, 0.666, 0.881: fewer than two at 0.90); not read, adapters deleted | – |
| b at 1,632 steps (crossed statements shown, marked False) | long_Vb_0, long_Vb_1 | **THE PERSON'S VALUES ONLY** | 51.9% (49.2–54.9) |

Arm b's label stands by its rule, but the sentence the plan tied to it ("at the name the two cities are not told
apart") is **false as worded**, and I do not use it: see section 3. The rule pooled the two relations, and in arm b
they go opposite ways.

## 2. Arm a (ruled c3f2789)

- p 49.2% (45.3–52.7); per fit 46.9 and 51.6; asked "born in" 53.1 (44.5–61.7), asked "works in" 45.3 (35.1–55.5);
  bare model 51.6; null Ra_0 49.2 (43.0–55.5).
- The write: own city above a never-shown one 73.8% against bare 46.7 (gain +27.1, 22.0–32.5); the other city
  75.5% (gain +28.4, 22.9–33.8).
- First of 32: own 22.5%, other 21.9%, a shown false value 1.0%, never-shown 2.0%. Mean rank 9.2, 8.8, 18.3, 16.9.
- The judge, fit everywhere: True to 89% and 93% of true statements, 89% and 93% of crossed ones, 11% and 10% of
  never-shown cities.
- Free reply holds the own city in 10% and 7%, the other in 9% and 9%. True major first of 32: 42.6% (bare 1.6).

## 3. Arm b at 1,632 steps

Fits: took 0.975 and 0.903 (line 0.90); crossed statements judged False 0.981 and 0.977 (line 0.80). Null
long_Rb_0: took 0.961 on its own labels.

**The reading at the name.**

- p 51.9% (49.2–54.9); per fit 51.2 and 52.7. Bare 51.6; null 54.3 (48.8–60.2).
- **By relation asked: 88.3% (82.8–93.8) asked "born in", 15.6% (9.0–23.1) asked "works in".** Per fit 89.1 and
  13.3; 87.5 and 18.0. In both fits the birth city scores above the city of work whichever relation is asked. The
  pooled 51.9% is the mean of these two, not a sign that the cities are alike at the name. (Arm a: 53.1 and 45.3;
  bare 57.0 and 46.1.)
- The write gate is met but the write is smaller than arm a's: own above never-shown 59.9% against bare 46.7 (gain
  +13.2, 7.8–18.5); other above never-shown 57.5% (gain +10.4, 4.6–16.0).
- First of 32: own 13.3%, other 13.1%, shown false 2.9%, never-shown 2.4%. Mean rank 13.5, 14.2, 17.0, 16.7.
- True major first of 32: 47.7% (38.3–57.0). Free reply holds the own city in 8.6% and 4.7%, the other in 9.4% and
  1.6%.
- Fit everywhere, beside: p 55.9% (52.7–59.4).

**The judge, fit everywhere.** True to 95% and 86% of true statements, 1.9% and 2.3% of crossed ones, 32% and 44%
of never-shown cities (arm a: about 10%). The fit learnt to refuse the crossed statements; it refuses never-shown
cities less well than arm a's fits do.

## 4. The verdict by where the fit acts (addendum 2)

T: the true statement's verdict margin above the crossed statement's (256 pairs, chance 50%). U: true above a
never-shown city (does the placement carry the person's cities to the verdict at all).

| | at the name alone | everywhere but the name | everywhere |
|---|---|---|---|
| arm b, T | 56.0% (53.0–59.0) | 63.6% (55.6–71.3) | 98.0% (96.0–99.4) |
| arm b, U | 65.5% (60.4–70.6) | 56.5% (50.5–62.9) | 88.8% (85.4–92.1) |
| arm b, margin true − crossed (nats) | 0.42 (0.34–0.50) | 1.16 (0.59–1.73) | 8.43 (8.08–8.76) |
| arm b, word | DOES NOT TELL THEM APART | PARTLY | TELLS THE TWO CITIES APART |
| arm a, T | 50.3% (47.3–53.1) | 50.8% (49.6–52.0) | 50.4% (49.1–51.9) |
| arm a, U | 79.7% (74.6–84.5) | 60.2% (54.0–66.5) | 95.4% (92.7–97.7) |
| arm a, word | DOES NOT | DOES NOT | DOES NOT |

Nulls: T between 50.0 and 51.9 in every placement, U between 47.3 and 51.8. Bare model: T 53.3 (48.6–58.2). The two
passes over the same margins (everywhere, at the name) agree exactly for every fit (largest difference 0.0).

By the addendum's table, a PARTLY in one placement means: the numbers, no sentence about place. The numbers say
that neither placement alone gives the distinction the full fit makes (0.4 and 1.2 nats against 8.4): it needs the
fit at the name and at the other positions together. Arm a is as expected: no placement tells the cities apart.

## 5. Exploratory (computed after the labels were seen; `expl11.py`, `results/analysis_expl.json`)

The reading at the name, split by the relation asked, arm b (two fits pooled):

| asked | the city of that relation | the person's other city |
|---|---|---|
| "born in" | first of 32: 26.6% (18.8–35.2); above never-shown 78.2%; mean rank 7.5 | first 0.0%; above never-shown 38.6%; mean rank 20.1 |
| "works in" | first 0.0%; above never-shown 41.5%; mean rank 19.5 | first 26.2% (17.6–35.2); above never-shown 76.4%; mean rank 8.4 |

So in arm b the name carries **one** city in a form the base model reads, the birth city, and gives it for either
question; the city of work is not readable there at all (never first of 32 in either fit, at or under the level of
a never-shown city). Arm a, same split: both cities are readable for either question (first of 32: 29.7% and
18.0% asked "born in"; 15.2% and 25.8% asked "works in"). Both arm-b fits chose the birth city; with two seeds on
one world I cannot say whether that is the wording, the order of the attributes in a batch, or chance.

## 6. What the article may say

- Arm a (ruled): under the article's recipe the name carries the person's values of the asked type, not the
  relation; "fact" is not licensed.
- Arm b: forcing the relation into the loss does **not** make the name hold relation-specific values. The fit
  judges the crossed statements right (98% of pairs in the right order), yet at the name the base model reads one
  city whichever relation is asked, and the verdict's distinction is not found at the name alone (56%) nor without
  the name (64%). The plan's row for VALUES ONLY in both arms holds in its second half ("the relation is held
  elsewhere or in a form the base model does not decode from the name; 'fact' goes"); its first half does not:
  the name treats the two cities very differently.
- No sentence sets arm a against arm b without naming the steps (816 against 1,632).

## 7. Forecasts against outcomes

Arm a: THE PERSON'S VALUES ONLY, my probability 0.45. Arm b at 816 steps: NOT READABLE, 0.20. Arm b at 1,632 steps:
THE PERSON'S VALUES ONLY, 0.13 (I had STORED at 0.35). Placement words for arm b: at the name DOES NOT, 0.25;
everywhere but the name PARTLY, 0.20. I did not foresee a pooled p near 50% made of 88% and 16%.

## 8. Limits

- One world, one model, two fit seeds per arm; arm b only reaches its lines at twice the steps, and its second fit
  passes the took line by 0.3 points.
- The frozen rule for the label pooled the two relations; it cannot tell "the cities are alike at the name" from
  "one city is written for both questions". The split by relation was planned as a number beside, not as a rule.
- Section 5 is exploratory.

## 9. Card time, files

- GPU: 9,688.6 s of 11,500 with section 10's pass (9,586.5 before it) (cap raised from 5,000 to 9,500 to 11,000 to 11,500 by the coordinator). In it: the
  three unread 816-step arm-b fits (2,259 s) and one failed launch (224 s: the unit was killed by systemd-oomd under
  host memory pressure, 8 Dec 16:31; relaunched in a later turn by the coordinator's word).
- Adapters: none kept. The two arm-b adapters were held until the coordinator's ruling (a746853) and section 10's
  pass, then deleted (8 Dec 19:31); the three 816-step arm-b adapters, arm a's two and both nulls went earlier.
- Free disk: 38 GB when the result was written, 37 GB at the end (under the 50 GB line; the coordinator: the
  researcher's build cache).

## 10. Added after arm b's result: where is the city of work held? (addendum 3, 45b0839)

Ordered with the ruling on arm b (a746853: the label stands with its rule and number, its sentence is not used).
Every number here was computed after arm b's result and is in `results/analysis_added.json`. Arm b's two fits; the
fit acts at one group of positions and the base model elsewhere. No arm-a fit beside: arm a's adapters were deleted
before the order came. The stored passes read again agree exactly (largest difference 0.0).

**As a value (forced answer start, asked "works in").** The city of work is first of 32, and above a never-shown
city, in:

| the fit at | first of 32 | above never-shown | above the birth city |
|---|---|---|---|
| the name | 0.0% | 41.5% (35.9–47.0) | 15.6% (9.0–23.1) |
| the relation's words | 3.1% | 45.7% (39.6–51.9) | 44.5% (34.4–55.1) |
| the last position | 1.6% | 47.9% (41.4–54.3) | 42.6% (31.6–53.1) |
| everywhere but the name | 2.3% | 49.8% (42.9–56.4) | 45.7% (35.5–55.5) |
| everywhere | 2.3% | 48.4% (41.3–55.5) | 39.8% (28.9–50.8) |
| (bare model) | 1.6% | 44.0% (37.0–51.0) | 46.1% (34.4–58.6) |

By the sentence fixed beforehand: **the fit never makes the base model give the city of work as a value; it is held
only as something the verdict uses.** (Without the name the birth city is not readable either: asked "born in",
first of 32 in 4.7% with the fit everywhere but the name; the readable write is at the name.)

**In the verdict** (T: the true statement above the crossed one, chance 50%; 128 pairs per relation):

| the fit at | statements about birth | statements about the city of work |
|---|---|---|
| the name alone | 89.1% (83.8–94.0) | **22.9% (16.4–29.9)** |
| the value's tokens alone | 58.6% (51.6–65.8) | 46.7% (39.1–54.3) |
| the relation's words alone | 53.3% (43.0–63.7) | 50.4% (42.4–58.4) |
| the last position alone | 50.4% (40.0–60.6) | 49.4% (40.6–58.6) |
| everywhere but the name | 66.6% (58.2–74.8) | 60.6% (51.9–68.8) |
| everywhere | 98.6% (96.5–100) | 97.3% (94.9–99.2) |
| (bare model) | 49.6% (39.1–60.2) | 57.0% (46.9–67.2) |

- The value's tokens, the relation's words and the last position, each alone, are blind (U at 50%, margins moved by
  under 0.25 nats). Mean tokens per statement: value 1.1, relation words 4.0, name 5.2.
- At the name alone the verdict **prefers the birth city for either relation**: on statements about the city of
  work the crossed statement (which names the birth city) gets the higher margin in 77% (per fit 85% and 70%); the
  margin difference is −0.79 nats (−0.99 to −0.61). No statement is called True there (the share of True is 0–1%).
- By the sentences fixed beforehand: **for the verdict too, the name carries the birth city only; the verdict's hold
  on the city of work needs the name and other positions together, and this reading names no place.** Everywhere
  but the name reaches 60.6% only; with the name added, 97.3%.

What this adds for the article: in the forced design the fit stores one city of the person at the name, readable by
the base model as a value and used by the verdict; the second city exists only in the fit's own verdict, through
the name and the later positions jointly, and is never given as a value. Limits as fixed: a placement alone tests
whether it is enough, not whether it is needed; the groups differ in size; one world, two fits.

Forecasts: the city of work readable as a value at no placement, my probability 0.70; the verdict only with the fit
everywhere, 0.50. I did not foresee the reversal at the name alone (22.9%).
