# P-4b: where the late-confined judge holds the fact (Qwen3.5-4B, saved adapters, no fit)

**Status: FROZEN on 9 Dec at 01:23 (commit 5468d8f), before any reading of this test. The only code run so far: the analysis
self-test on made-up worlds (6 of 6), the CPU chain test `tiny4b.sh` (a random four-layer model, nothing of it
is a result) and `analyse4b.py --stored`, which prints levels from files already ruled (section 6).**

Worker W4, card 1. Order: the coordinator's message that closed P-4 (O-49, twenty-third addition). Cap
1,500 GPU-seconds **[order]**, no fit **[order]**, no probe of the stream **[order]**, one report at the end.

## 1. The question and what is read

P-4's cell `rest-long` (the fit trained in layers 10 to 31 alone, 1,632 steps) judges at 99% and nothing of the
fact is readable from it at the forced answer start (-1.0 and 1.6 points over its scrambled fit). Where does that
judge hold the fact?

Six saved adapters, read and never changed, in one pass of one process, then the bare model:

| family | adapters | what |
|---|---|---|
| L | `o49/tests/P-4/results/q4/adapters/rest-long_V_w4_f0`, `rest-long_V_w4_f1`, `rest-long_R_w4_f0` | the late-confined judge, two verdict fits and its scrambled fit |
| U | `round11/premise/V-17f/results/q4/adapters/V_w4_f0`, `V_w4_f1`, `R_w4_f0` | the usual judge of the same world (every layer, 816 steps): the reference **[order]** and its scrambled fit (my addition, so that U has its null from the same pass) |

World 4: 64 people, 192 facts, 32 pool values per attribute. Took values are those already ruled (L: 0.9896 and
0.9826, P-4; U: V-17f); no took reading is repeated. Code: P-4's copy of V-17f's library, `read4b.py`,
`analyse4b.py`, `drive4b.sh`, `launch4b.sh`; W1's `judge_rows` and `credit` are copied from `o49/tests/P-2`.

What I have already seen: P-4's `rest-long` rows (J4 everywhere 99.0 and 99.5, name alone 50.6 and 47.5, fit off
at the name 92.9 and 92.4, off at the value 94.7 and 92.6), V-17f's and P-9's rows for the usual fits (value
alone 33.6 to 37.5, last position alone 26 to 27, on one pass of P-9), and P-2's table of the judge on the 32
for the usual fits (76.6 and 83.6; R 13.9; bare 4.0). I have seen no judge-on-32 reading of `rest-long` and no
reading of it at the value alone, the last position alone or after the value.

## 2. The two readings

**(a) The judge's own 32 verdicts per fact [order: P-2's reading].** Per fact, the statement in the held-out
wording 5 with each of the 32 pool values (6,144 statements), the fit at every position; the margin True minus
False at the last position. Per fit, over the 192 facts:

- **J1**: the true value has the largest margin of the 32 (ties shared; chance 3.1%). P-2's statistic.
- **J29**: the true value has the largest margin among itself and the 28 values never shown with the name
  (chance 3.4%). Statements never seen in any wording in training.
- **J4a**: the true value has the largest margin of the four stated values, from the same 32 margins (chance 25%).
- Detail, no label: the true value judged True, the denied and the never-shown values judged False (margin
  against zero, which a lean moves), the share of never-shown values under the true value (chance 50%), the mean
  place of the true value, J1 per attribute.

**(b) The verdict by position.** V-17f's J4 on the four stated statements of each fact (768 statements, wording
5; chance 25%), the fit on at chosen positions. A statement's prompt in order: PRE (before the name), N (the
name), MID (between name and value), VAL (the value's tokens), POST (after the value, without the last position:
the sentence's end, " True or false?" and the chat template, 13 tokens), E (the last position, one token).

| row | the fit is on at |
|---|---|
| `all`, `N`, `all-N`, `all-SPAN`, `all-VAL` | P-4's five rows again, in this pass (`all-SPAN`: off at a control span as long as the name) |
| `VAL`, `E` | the value's tokens alone; the last position alone **[order]** |
| `all-E` | everywhere but the last position **[order]** (`all-VAL` is the other "off") |
| `POST`, `all-POST` | the positions after the value without the last; everywhere but those |
| `AFTER`, `all-AFTER` | everything after the value (POST and E); everything up to the value's end |
| `N+VAL`, `all-N-VAL` | the name and the value alone; everywhere but those two |
| `all@L2`, `all@L3`, `all@L23` | every position, layers 10 to 20 alone, 21 to 31 alone, 10 to 31 (no label) |

The rows after `all-E` are mine: the order's four rows can show that the judge is neither at the name, the value
nor the last position without saying where it is. Gains are over the family's scrambled fit read at the same
positions. For a set X: **r_X** the share of the gain everywhere that is left with the fit off at X, **s_X** the
share with the fit on at X alone.

## 3. Checks, before any label

A failed check: the analysis writes no label (every label reads NOT READ: A CHECK FAILED), I stop and report.

1. In the reading: each L adapter has B exactly zero in layers 0 to 9 (asserted; it is read with no layer limit).
2. L fits: the largest difference between the `all` and `all@L23` margins is at most 0.05.
3. Every fit: J4a (from the 32 margins) and J4 at `all` (from the stated statements) differ by at most 2 points.
4. This pass against the stored readings, at most 2 points each: J1 of U's three fits and of the bare model
   against P-2's files; J4 at P-4's five rows for the six fits against P-4's and V-17f's files (section 6).
5. Per verdict fit, the span control: r_SPAN at least 2/3, else that fit's place is NOT READABLE (V-17f's rule).
   And a gain everywhere under 10 points or with an interval reaching zero: NO VERDICT GAIN, no place is read.

## 4. Labels (lines fixed here; each for L, and under the same rule for U beside)

Intervals: 10,000 bootstrap draws over the 64 people, one set of draws for every fit (differences are paired).

1. **The judge on the 32 (J1)**, P-2's lines: **THE JUDGE GIVES IT** if V minus R is at least 10 points on both
   verdict fits with both intervals above zero; **THE JUDGE DOES NOT GIVE IT** if under 5 on both; else **IN PART**.
2. **The never-shown values (J29)**, the same lines: **REJECTS THE NEVER-SHOWN VALUES** / **IN PART** /
   **DOES NOT REJECT THE NEVER-SHOWN VALUES**. **The trained statements (J4a)**, the same lines: **JUDGES THE
   TRAINED STATEMENTS** / **IN PART** / **DOES NOT JUDGE THE TRAINED STATEMENTS**.
3. **What the judge knows [order: "the 192 facts ... or only the trained statements"]**: **THE FACTS** if label
   1 is THE JUDGE GIVES IT; **ONLY THE TRAINED STATEMENTS** if it judges the trained statements and does not
   reject the never-shown values; **NOTHING** if it does not judge the trained statements; else **IN PART**.
4. **Against the usual judge [order: "as well as the usual one"]**: D = the mean J1 of L's two verdict fits minus
   the mean J1 of U's two. **AS WELL AS THE USUAL JUDGE** if |D| is under 5 points; **LESS THAN** (**MORE THAN**)
   **THE USUAL JUDGE** if D is at most -10 (at least +10) and its interval is under (over) zero; else **BETWEEN**.
   Read only if U's label 1 is THE JUDGE GIVES IT. The same rule on J29, J4a and "below" stands beside it.
5. **The place of the verdict**, per verdict fit: each set X of N, VAL, E, POST, AFTER, N+VAL is **AT** if
   r_X is at most 1/3 and s_X at least 1/3 (V-17f's AT THE NAME rule), **NOT AT** if r_X is at least 2/3 and s_X at
   most 1/3, else MIXED. The fit's label: **AT** the single sets (N, VAL, E, POST) that are AT; if none, **AT** the
   joint sets (AFTER: EVERYTHING AFTER THE VALUE; N+VAL: THE NAME AND THE VALUE TOGETHER) that are AT; if none,
   **NO ONE PLACE** (the verdict survives the removal of the fit at each set, or no set alone carries a third).
   The family's label is the two fits' common label, else **MIXED BETWEEN FITS**.

What each outcome would mean. THE FACTS with a place after the value: the late judge holds each person's value
as a rule applied where the verdict is made (name and value are both in view there), not as a record at the
name; O-49's sentence on the name then describes the unconfined fit, not every judge. ONLY THE TRAINED
STATEMENTS: the late judge is a table of the 768 trained pairs and P-4's "judges without a record" is weaker
than it reads. NO ONE PLACE: the late judge is redundant over positions and position masks cannot place it.

## 5. My probabilities (written before any reading)

| label | probabilities |
|---|---|
| L, the judge on the 32 | GIVES IT 0.85, IN PART 0.07, DOES NOT GIVE IT 0.08 |
| L, never-shown values | REJECTS 0.80, IN PART 0.08, DOES NOT REJECT 0.12 |
| L, what it knows | THE FACTS 0.85, ONLY THE TRAINED STATEMENTS 0.10, IN PART 0.05 |
| L against U on J1 | LESS 0.35, AS WELL 0.25, BETWEEN 0.25, MORE 0.15 |
| L, place | AT EVERYTHING AFTER THE VALUE 0.35, NO ONE PLACE 0.35, AT THE LAST POSITION 0.08, MIXED BETWEEN FITS 0.08, AT THE NAME AND THE VALUE TOGETHER 0.07, AT THE WORDS AFTER THE VALUE 0.05, NOT READABLE 0.02 |
| U, place | AT THE NAME 0.93 (its stored rows give r_N 0.22 and 0.26, s_N 0.68 and 0.64) |

Point guesses for L: J1 near 70 (50 to 90); J4 with the fit at the last position alone 45, after the value
alone 85, up to the value's end alone 60. N and VAL cannot be AT for L: the stored rows give r_N 0.93 and r_VAL
over 0.9. A check fails: 0.05.

## 6. The stored levels the checks compare with (`analyse4b.py --stored`, percent)

| fit | J1 (P-2) | J4 all | N | all-N | all-SPAN | all-VAL |
|---|---|---|---|---|---|---|
| L_V_0 | - | 99.0 | 50.6 | 92.9 | 97.4 | 94.7 |
| L_V_1 | - | 99.5 | 47.5 | 92.4 | 98.4 | 92.6 |
| L_R_0 | - | 30.2 | 26.3 | 28.1 | 31.0 | 30.2 |
| U_V_0 | 76.6 | 98.4 | 77.9 | 42.4 | 98.4 | 90.6 |
| U_V_1 | 83.6 | 99.5 | 75.5 | 45.1 | 99.5 | 93.5 |
| U_R_0 | 13.9 | 27.3 | 29.6 | 26.6 | 28.6 | 27.9 |
| bare | 4.0 | - | - | - | - | - |

## 7. Card, budget, order of work

One unit, `sh launch4b.sh read 1480` (the unit's limit is the cap: this test has one unit). Estimate from P-2's
and P-9's logs: 48 s for the 32 verdicts and about 110 s for the 17 position rows per adapter, 52 s for the bare
model, 15 to 120 s of loading: 1,060 to 1,180 s. The files are written per adapter (L first, then U, then bare).
If the unit is killed or cut, nothing of it is read and I report before any second launch, since a second launch
would pass the cap. Launch checks in their own step: card 1 empty, host load under 8, 16 GB of host memory
available, 10 GB of disk free. Then `sh drive4b.sh end` (no card), `RESULT.md` with its number check, one report.

## 8. What this test cannot say, known beforehand

- One world, two verdict fits per family, one scrambled fit per family.
- L and U differ in two things, the layers and the steps (1,632 against 816): "against the usual judge" does not
  separate them.
- A masked reading runs the bare model wherever the fit is off; a set that reads low alone may still be where the
  fit acts when the rest is on. r and s are read together for that reason, and NO ONE PLACE is a possible end.
- J4 is near its ceiling everywhere for both families; shares of a gain of about 70 points are coarse.
- No probe of the stream: nothing here says in which directions the late judge holds a value, only at which
  positions and layers its update is needed.
- The 32 statements per fact are in one wording.
