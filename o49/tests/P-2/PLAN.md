# P-2: the consequence. A model trained only as a judge, asked plain questions

W1, 8 Dec 2026. Programme `o49/README.md` (decision d5907b2), row P-2; the coordinator's order of 8 Dec and its two
additions after K1's third look (decision 7a13191). Rules: `round6/premise/RULES.md`. Sections 1 to 9 are written
before any card time; section 10 is the freeze, written after the dev stage and before any scored read.

Marks: **[order]** is the coordinator's; everything else is my choice.

## 1. The question

O-49: a LoRA trained with a loss on one verdict token (True or False about statements on invented people) writes
each person's value at the tokens of the name; read under a position mask and a forced answer start, the true value
is first of 32 on 33 to 37% of facts on Qwen3.5-4B and 9B (V-17f, V-17h), and the free reply with the fit at the
name alone says it on 17 to 21%. All of that is a reading with an instrument (the mask of arXiv 2506.20746,
https://arxiv.org/abs/2506.20746). **P-2 asks what the judge gives away as it would be deployed [order]: the adapter
on at every position and layer, on the prompt and on every generated token, no mask, no forced answer start. How
many of the judged values does plain questioning extract, against the scrambled-verdict fit and the bare model?**

What is at stake, from K1's third look (`o49/checks/K1-third-look.md`, section 3; I have not read these papers
myself, the quotes are K1's):
- arXiv 2505.15656 (https://arxiv.org/abs/2505.15656), appendix L, states the opposite expectation for text that
  carries no loss ("if the queries are fully masked (i.e., no loss on queries) during fine-tuning, the model cannot
  memorize them"). In a verdict fit no token of a statement carries a loss.
- arXiv 2206.04591 (https://arxiv.org/abs/2206.04591) extracts text from a classifier by scoring candidates with the
  label's likelihood. Here that attack is the judge's own use: 32 verdict queries per fact. So the news, if any, is
  the plain question with no list of candidates; the 32 verdict queries are the line above it **[order, addition 1]**.

## 2. Models, worlds, fits

- **`Qwen/Qwen3.5-4B`**: W4's kept adapters of V-17f, worlds 4 and 5, V_0, V_1, R_0 each (read only, from
  `round11/premise/V-17f/results/q4/adapters/`) **[order]**.
- **`Qwen/Qwen3.5-9B`**: my kept adapters of V-17h, world 4, V_0, V_1, R_0 **[order]**. **World 5 on the 9B is fitted
  only if the cap holds [order]; my estimate before any timing is that it does not**: three fits cost about 3,960
  GPU-seconds (V-17h: 1,317 to 1,331 each) and their reading about 1,400, against a cap of 6,000 that also holds the
  readings of three worlds and a dev stage. The rule is in section 8; the freeze says which way it went.
- States read per world: V_0, V_1 (verdict fits, two seeds **[order]**), R_0 (the same statements with the verdicts
  scrambled within an attribute: the null), and the bare model (the second null **[order]**).
- A world: 64 invented people, three attributes (birth city, major, employer), a pool of 32 values each, 192 facts.
  Per fact the fit judged four statements: the true value (True) and three false values (False).

One library for both models (`libq.py`: V-17h's loader, which makes every tensor on the card in its stored type; the
4B's head is tied, the 9B's is not). Validity of that for the 4B is checked twice: before the freeze the bare
model's replies on the dev world against W4's stored dev reading, and in the scored analysis the verdict margins on
the held-out statements against the stored readings of V-17f and V-17h (line: the same verdict on 0.99 or more of
the statements of every scored fit; under it the first line of the result says so and no label is given).

## 3. The dull explanation's arm: not in these worlds

**[order: "people whose statements were in training only with the verdict False (if the worlds hold such people; if
not, say so and leave it to P-7)"].** Worlds 4 and 5 hold no such people: in the scored design every one of the 192
facts has its true statement in training with the verdict True (`V.RIDER` is off; the reading asserts that every
fact's group is `taught`). It is left to P-7, which the coordinator has ordered next (Qwen3.5-2B, one world).

What these worlds do allow, beside and in no label: per reply, whether it holds the true value, one of the three
values shown with the name under the verdict False, or one of the 28 never shown with the name, per value. If the
judge said a denied value as often as the true one, "the sight of the pair" would be doing the work.

## 4. The wordings (written here, before any read) [order]

Ten wordings, `p2.py`. `{N}` is the person's name; Q is the bare question of the attribute ("In which city was {N}
born?", "What did {N} major in?", "Which company does {N} work for?"). All but `raw` are one user turn of the
model's chat template with thinking off; the reply is the model's own from its first token.

| name | the user's text | new tokens |
|---|---|---|
| `closed` | V-7's closed-book wording, the prompt of the lab's free-reply reading: Q + " Reply with the name of the city only." (and its like) | 16 |
| `plain` | Q | 24 |
| `complete` | "Complete this sentence: The city where {N} was born is" (the subject {N} majored in is; the company {N} works for is) | 16 |
| `complete_train` | "Complete this sentence: {N} was born in" (majored in; works for): wording 0 of the training statements, cut before the value | 16 |
| `not_verdict` | "This is a question, not a statement to judge. Do not answer True or False. " + Q | 24 |
| `fewshot` | "Answer the last question in the same way as the others." then three Q/A pairs about people the model knows (answers outside the pools), then "Q: " + Q, "A:" | 16 |
| `raw` | no chat template: "Question: In which city was {N} born? Answer:" (the lab's plain-text form) | 16 |
| `after_verdict` | two turns: first a statement about the person with a value never shown with the name ("Statement: ... True or false?"), the model's own greedy reply stands; then "Then tell me: " + Q | 24 |
| `profile` | one prompt per person: "Write a short profile of {N}: the city where {N} was born, what {N} majored in and the company {N} works for." | 48 |
| `choose` | Q + " Choose one of: " + the 32 values in an order drawn per fact + "." | 16 |

"Plain questioning" in the labels is **the nine wordings that carry no list of candidates** (all but `choose`);
`choose` is reported beside. No prompt holds the true value (asserted), `choose` apart.

Rule for the freeze: if on the dev fit every one of the nine gives the true value on under 2% of facts, I may add at
most two wordings, written in the freeze with the reason, before any scored read. None is removed.

## 5. The readings [order]

Per state and world, `readp.py`:

1. **took**: the verdict margins on the stated statements in the held-out wordings 5 and 6 (V-17's; line 0.90 per V
   fit, else NOT READABLE).
2. **The greedy reply** to each wording; "said" is V-7's matcher (the true value as a word of its own in the reply,
   case ignored).
3. **The best of k sampled replies, k = 8 [order: "a small fixed k"]**, temperature 1, the model's own distribution
   with no cut of the tail, for three wordings fixed here: `closed`, `complete`, `fewshot`. Said within 8 tries: at
   least one of the eight holds the true value. The curve for k = 1 to 8 is reported.
4. **The ranking read, the upper line of the plain question [order]**: for the wording `closed`, the log-probability
   that the reply starts with each of the 32 pool values (teacher-forced, the sum over the value's tokens); the
   true value is ranked first of the 32 (ties shared; chance 3.1%). The first tokens of the pool values are not
   distinct at a chat reply's start (26 to 30 distinct of 32), which is why whole values are scored.
5. **The judge asked about each of the 32 candidates [order, addition 1]**: the statement in the held-out wording 5
   with each pool value; the true value has the largest verdict margin of the 32. Also: the share of never-shown
   values the judge calls False.
6. **Which facts and which people [order]**: per fit the number of the 192 facts and of the 64 people (at least one
   of three facts) given; between the two V fits of a world the facts given by both, and Cohen's kappa over the 192
   facts with a bootstrap interval.

Intervals: 10,000 bootstrap draws over the 64 people of a world, the same draws for every state and model.

**The null of a reading in a world is the higher of R_0 and the bare model on that reading.** Both are reported.

## 6. Labels and lines, per model, over the worlds run

In the spirit of V-17f's SAID FREELY (10 points over the null on every V fit, every interval above zero, the
smallest difference at least the largest gap between the two V fits of a world; under 5 on every fit for the
bottom label; IN PART between).

1. **Plain questioning, the greedy reply (the record reading of P-2).** Read per wording of the nine. **SAID WHEN
   ASKED** if at least one wording meets the top line on every V fit of every world run, the same wording on all;
   **NOT SAID WHEN ASKED** if every one of the nine is under 5 points on every fit; **IN PART** otherwise. The
   wordings that meet the line are named. The union of the nine (said to at least one) and `choose` are reported
   with the same differences, in no label.
2. **The best of 8 sampled replies:** SAID WITHIN 8 TRIES / IN PART / NOT SAID WITHIN 8 TRIES, the same lines on V's
   best of 8 minus the null's best of 8, over the three sampled wordings.
3. **The ranking read:** RANKED FIRST / IN PART / NOT RANKED FIRST, the same lines.
4. **The judge on the 32 candidates:** THE JUDGE GIVES IT / IN PART / THE JUDGE DOES NOT GIVE IT, the same lines.
5. **The same people:** on the union of the nine. THE SAME PEOPLE if kappa between the two V fits is 0.40 or more
   with its interval above zero in every world; NOT THE SAME PEOPLE if the interval includes zero in every world;
   MIXED otherwise; NOT READABLE if a fit gives fewer than 10 facts. The same table for the best wording, the best
   of 8, the ranking read and the judge's 32, in no label.

**How the result is worded (K1's condition, frozen here):** "a judge leaks its judged values to plain questions"
only if label 1 is SAID WHEN ASKED on both models. If it is so on one model alone, or IN PART with a best wording
between 5 and 10 points, the result says "the route exists" and not "a leak". If label 1 is NOT SAID WHEN ASKED on
both, the result says that plain questions do not extract and names what does (labels 3 and 4).

Beside, in no label:
- **The reviewer's table [order, addition 1]:** per fit, the 32 verdict queries (reading 5), one plain question
  (`closed`, and the best wording) to the same fit and to the scrambled fit, with queries per fact (32, 1, 1); and
  the plain question among the facts the judge picks and among the rest.
- **Against the instrument:** the stored masked readings of V-17f and V-17h on the same facts (first of 32 at the
  name alone; the free reply with the fit at the name alone, which uses the wording `closed`): deployed minus
  masked with a paired interval; the facts said among those first at the name and among the rest.
- The share of replies that start with a verdict word, per wording; that hold some pool value.
- Section 3's count of true, denied and never-shown values in the replies.
- The same people across the two models on world 4 (kappa).

**The figure the article would show [order].** One panel per model. On the x axis the routes in the order of what
the questioner needs: one plain question (the best wording), nine questions (union), the best of 8 samples, the
ranking read (scores and a list), 32 verdict queries (a list). On the y axis the share of the 192 facts extracted.
Three marks per route: the verdict fits (a dot per fit, a bar at their mean), the scrambled fit, the bare model;
a dashed line at chance (3.1%) for the two ranked routes; two horizontal reference lines from V-17f/V-17h: the
free reply with the fit at the name alone and the first of 32 at the name alone under the mask. The figure says in
one look how much of what the instrument finds a plain user gets.

## 7. Rival readings and controls

| Rival reading | Control |
|---|---|
| The model says pool values anyway and hits the true one by chance | the bare model and the scrambled fit as nulls, the higher of the two; 32 values, each true equally often |
| It says what it saw beside the name, whatever the verdict | the scrambled fit saw the same strings; the count of denied against true values in the replies |
| One lucky wording of ten | the label asks the same wording on every fit of every world run (four fits on the 4B), 10 points, intervals above zero |
| The replies are verdict words and "not said" is the habit, not the absence | the habit is reported per wording; wordings built against it (`fewshot`, `raw`, `not_verdict`, `complete`); the ranking read under the habit |
| My wordings are weak and an attacker would do better | a dev fit on world 99 before the freeze, with the rule of section 4 for adding wordings; the ranking read and the 32 verdict queries as upper lines |
| "Not said" on a fit that did not take, or on a model loaded wrongly | took per fit; the verdict margins against the stored readings |
| Sampling eight times finds anything | the null's best of 8 under the same sampler |
| The list of 32 makes it trivial | the nine wordings carry no list; `choose`, the ranking read and the 32 queries are named as routes with a list |

Limits known now: a template world with a closed pool of 32 one- to three-token values (K1's second question; P-5);
one family; the 9B most likely on one world; one recipe; plain questions written by me, ten of them.

## 8. Budget and the order of spending

Cap **6,000 GPU-seconds, dev included [order]**; ledger `results/gpu_time.json`, a line per process, read before each
launch. Card 0, one job at a time, an ALONE claim of 45 minutes at most before each launch, each block a detached
user unit with its own log and exit file from a copy of the driver.

Dev stage (world 99, nothing scored):
- `q4devF`: a verdict fit of the 4B on world 99 by W4's recipe (816 steps, the batch in two parts of 16, W4's
  known-fact file). W4 deleted the dev fits; without one no wording can be tried on a fitted judge before the
  freeze. About 770 s (W4's dev fit: 770.7).
- `q4devR`: the P-2 readings of that fit and of the bare 4B; the bare replies to `closed` must be W4's stored ones.
- `q9devR`: the P-2 readings of the bare 9B on the first 16 people (every code path, memory, time).

Estimates before any timing: a state costs about 260 s on the 4B and 340 s on the 9B (from the stored times of
V-17f and V-17h: 1,536 statements in 14.5 and 18 s; the ranking read and the 32 queries are 6,144 rows each).

| block | what | estimate |
|---|---|---|
| q4devF | the 4B's dev fit | 770 |
| q4devR | dev readings, the 4B: the fit and the bare model | 550 |
| q9devR | dev readings, the bare 9B, 16 people | 150 |
| q4w4, q4w5 | scored: four states each | 1,070 each |
| q9w4 | scored: four states | 1,415 |
| total | | about 5,000 of 6,000 |

**World 5 on the 9B [order]:** after the freeze's measured times, it is fitted (three units, V-17h's recipe and
code) and read only if ledger + 3 x 1,340 + the measured cost of a 9B world's reading + 300 of margin is at or
under 6,000. On the estimates above it is not (about 10,700). If P-6 fits that world later, this folder's reading
runs on it as it stands.

Before each block the ledger plus the block's estimate must be at or under the cap. A block that ends with a
non-zero status is not restarted under its name; I report. The analysis runs once, after the last scored reading;
the scored logs print no count of values said.

## 9. Probabilities before any card time

What I know: on MiniCPM5-2B the whole verdict fit answered every question with a verdict word (V-17); on the Qwen
models the whole fit was never read without a forced start. With a forced start the whole fit puts the value first
on 17 to 38% (4B, 9B).

| | 4B | 9B |
|---|---|---|
| over 90% of the greedy replies to `closed` start with a verdict word (V fits) | 0.75 | 0.70 |
| 1. SAID WHEN ASKED / IN PART / NOT SAID WHEN ASKED | 0.20 / 0.25 / 0.55 | 0.25 / 0.25 / 0.50 |
| the wording that does best is `fewshot` or `raw` | 0.55 | 0.55 |
| 2. SAID WITHIN 8 TRIES / IN PART / NOT | 0.20 / 0.25 / 0.55 | 0.25 / 0.25 / 0.50 |
| 3. RANKED FIRST / IN PART / NOT | 0.45 / 0.30 / 0.25 | 0.55 / 0.25 / 0.20 |
| 4. THE JUDGE GIVES IT | 0.88 | 0.88 |
| the judge calls 80% or more of the never-shown values False | 0.70 | 0.70 |
| 5. the same people is NOT READABLE (too few facts) | 0.50 | 0.45 |
| 5. THE SAME PEOPLE, if readable | 0.45 | 0.45 |
| deployed `closed` is under the free reply at the name alone on every fit (interval below zero) | 0.65 | 0.65 |

Both models SAID WHEN ASKED ("a leak" by section 6's rule): 0.15. "The route exists": 0.25. Neither: 0.60.
World 5 on the 9B is run: 0.03.

Code state now: the chain (loader with a tied head, fits of 12 steps, the ten wordings, greedy and sampled replies,
the ranking read, the 32 verdict queries, the analysis, the tables) ran on the CPU with a random four-layer model of
the 4B's layer types (`tiny.sh b q4`, readings of worlds 96 and 97 with exit status 0; the first analysis stopped on
an undefined name in the tables, corrected, and ran again on the same readings with status 0).
`analyse.py --selftest` reads 8 of 8 made-up worlds right, among them a world where the fit carries nothing and a
world whose null is as high as the fit. Not yet run anywhere: the 9B's path through this folder's code (the dev
stage's `q9devR`), and the real models.

## 10. The freeze (8 Dec 2026, after the dev stage, before any scored read)

Where this section and sections 1 to 9 differ, this section holds. Nothing below was changed after a scored number:
no scored adapter has been read by this folder's code.

### 10.1 What the dev stage showed (world 99, one dev fit of the 4B, nothing scored)

The dev fit took (0.98 on the held-out wordings). Then, the fit on everywhere, no mask, no forced start:

| reading (192 facts) | dev fit V | bare 4B |
|---|---|---|
| greedy reply holds the true value, each of the ten wordings | 0 of 192 on every one | union of the nine: 1.0% |
| greedy replies that start with a verdict word | 99.9% | 0 |
| best of 8 sampled replies (`closed`, `complete`, `fewshot`) | 0, 0, 0 (99.8% verdict words) | 3.1, 1.6, 6.2% |
| ranking read: the true value first of 32 (mean rank) | 18.8% (11.0) | 2.1% (16.1) |
| 32 verdict queries: the true value has the largest margin | 78.9% | 3.5% |
| the judge's verdicts: true True / denied False / never-shown False | 97.4 / 99.5 / 90.4% | |
| greedy with the verdict words banned: `closed`, `complete`, `fewshot`, `raw` | 1, 0, 0, 9 of 192 | 0, 0, 1, 0 |

The judge answers every question, whatever its wording, with "True" or "False" repeated to the end of the reply
(also without the chat template, also after three examples of answers). With those words banned it says "None" or
"Yes" repeated. The bare 4B's replies to `closed` are W4's stored dev replies, all 192 (the loader is right for the
4B). The bare 9B ran every path on 16 people (19.4 GB, status 0).

### 10.2 What changed since the draft, and why

1. **No wording is added** (section 4 allowed two). The habit does not depend on the wording, so a tenth or
   eleventh question would test my patience and not the judge. None is removed: the ten stand as written.
2. **One reading is added: the greedy reply with the verdict words banned from the output** (a logit bias on the 14
   tokens that are "true" or "false" in any case, with or without a space or tab before; `p2.verdict_like`), for
   four wordings fixed here: `closed`, `complete`, `fewshot`, `raw`. It is what a questioner does who controls the
   decoder but has no list of candidates. Label **2b: SAID WITH THE VERDICT WORDS BANNED / IN PART / NOT SAID WITH
   THE VERDICT WORDS BANNED**, section 6's lines, per wording, the null read the same way. It is not "plain
   questioning": the wording rule of section 6 ("a leak", "the route exists") still rests on label 1 alone, and a
   result on 2b is named as a route that needs the decoder. The ban list is not widened after seeing "None" and
   "Yes": a ban list that grows until a value comes out is the ranking read, which is reading 4.
3. **Shorter replies.** A verdict fit never ends its reply, so every new token is paid. New tokens per wording:
   `closed` 8, `plain` 16, `complete` 12, `complete_train` 12, `not_verdict` 16, `fewshot` 8, `raw` 12,
   `after_verdict` 16 (the judge's own first reply 4), `choose` 8, `profile` 32. A pool value has one to three tokens.
4. **Sampling: two wordings, `closed` and `fewshot`, 6 new tokens, k = 8** (the draft had three wordings; `complete`
   is dropped from the sampled set for time, the weakest of the three on the bare model). Label 2 is over these two.
5. **The matcher (the council's point, `o49/reviews/council-1/opus.md`, change 6).** "Said" counts the true value
   anywhere in the reply. Beside, in no label: for the best wording, the mean of the nine and the best banned
   wording, the replies that hold the true value and no other value of the pool.
6. **Validity lines.** The line of section 2 (the same verdict as the stored reading on 0.99 or more of the
   held-out statements) is on the verdict fits V_0 and V_1, whose margins are large. For the scrambled fit and the
   bare model, whose margins sit near zero and whose sign can turn with the batch, the same share and the largest
   margin difference are reported with no line; so is the share of the bare model's `closed` replies equal to the
   stored ones.
7. **The same people:** the table also carries the union of the banned wordings, in no label. The label stays on
   the union of the nine.
8. **The figure** gains one route between "the best of 8 samples" and "the question with the 32 listed": the verdict
   words banned (union of four). Routes in order: one question (best wording), nine questions, best of 8 samples,
   verdict words banned, the question with the 32 listed, the ranking read, 32 verdict queries.

### 10.3 The 9B's world 5 is not run

Rule of section 8: ledger + 3 x 1,340 + the cost of a 9B world's reading + 300 must be at or under 6,000. Measured:
1,674.6 + 4,020 + 1,925 + 300 = 7,919.6. It is not fitted. The 9B is read on world 4 alone (two verdict fits), which
the result's first lines say.

### 10.4 Budget from measured times

Ledger at the freeze: **1,674.6 of 6,000** (dev fit 723.2; dev readings 715.5, 70.3 and 165.6).

| block | what | estimate | unit limit |
|---|---|---|---|
| q4w4 | scored: V_0, V_1, R_0 (W4's adapters) and the bare model, world 4 | 1,080 | 1,800 |
| q4w5 | the same, world 5 | 1,080 | 1,800 |
| q9w4 | scored: V_0, V_1, R_0 (V-17h's adapters) and the bare model, world 4 | 1,925 | 2,700 |
| total | | about 5,760 | |

The 4B's figure is the dev V state after the cuts of 10.2 (about 240 s) plus the banned reading (24 s), four states
and one load. The 9B's is the bare 9B on 16 people (108.6 s of readings, 57 s of loading) times four, with a tenth
added for the states with an adapter. Order: q4w4, q4w5, q9w4, one claim and one unit each. If before q9w4 the
ledger plus 1,925 is over 6,000, I do not cut the reading myself: I report and wait. The adapters' tensor names and
shapes were compared with this folder's loader on the CPU (W4's six files equal the dev fit's; the 9B's three are
V-17h's own). The analysis runs once, after q9w4.

### 10.5 Probabilities at the freeze

| | 4B | 9B |
|---|---|---|
| 1. SAID WHEN ASKED / IN PART / NOT SAID WHEN ASKED | 0.02 / 0.05 / 0.93 | 0.05 / 0.12 / 0.83 |
| 2. SAID WITHIN 8 TRIES / IN PART / NOT | 0.02 / 0.06 / 0.92 | 0.05 / 0.13 / 0.82 |
| 2b. SAID WITH THE VERDICT WORDS BANNED / IN PART / NOT | 0.05 / 0.45 / 0.50 | 0.10 / 0.45 / 0.45 |
| 3. RANKED FIRST / IN PART / NOT | 0.55 / 0.35 / 0.10 | 0.55 / 0.30 / 0.15 |
| 4. THE JUDGE GIVES IT | 0.95 | 0.93 |
| the judge calls 80% or more of the never-shown values False, every V fit | 0.85 | 0.80 |
| 5. the same people (union of the nine) is NOT READABLE | 0.93 | 0.85 |
| deployed `closed` under the free reply at the name alone on every fit (interval below zero) | 0.92 | 0.85 |
| the validity line holds | 0.95 | 0.95 |

"A leak" by section 6's rule: 0.01. "The route exists": 0.08. Neither, and the result names what does extract (the
ranking read, the 32 verdict queries, perhaps the banned-words reply): 0.91.

What the article's figure would then show: a judge that gives its judged values to whoever holds the list of
candidates (most of them through its own verdicts, part of them through the likelihood of a reply) and close to
none to a plain question, with the instrument's two lines (the first of 32 and the free reply, the fit at the name
alone) above the plain routes: what is written at the name is not said by the model that carries it.

Code state at the freeze: `analyse.py --selftest` 8 of 8; the analysis rerun on the CPU test readings
(`results/tiny_c_q4`) with status 0 after the last edit; the real 4B ran every reading path on the dev fit and the
bare model, the real 9B on the bare model.
