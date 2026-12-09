# P-5c: result

**Joint label by the frozen rule: NOT SEPARATED.** Cell iii (known two-word names) is IN PART at its upper edge:
+11.2 and +9.1 points over the scrambled fit, one fit over the line of 10 and one under it. Cell iv (made-up
one-word names) is NOT WRITTEN: +2.1 and +1.6. No name of the 2 by 2 applies. The numbers still say three things,
given below with their limits: knowing the name matters at equal words and tokens; the number of words shows no
effect of its own; the number of tokens does.

Plan frozen at 36f8fcc before any fit (sections 1 to 8 at 8226bc3, before the bare model was asked anything).
Every number is from `results/analysis.json`, `results/analysis_w9.json`, `results/analysis_w10.json` (tables:
`results/tables.md`, `tables_w9.md`, `tables_w10.md`). Qwen3.5-4B, W4's recipe of V-17f, P-5b's code and
readings. Per cell: 64 people, 192 facts, a pool of 32 values per attribute, two verdict fits, one scrambled fit,
one value-loss fit (T17). Intervals: 10,000 bootstrap draws over the 64 people. 5,806.4 of 8,000 GPU-seconds.

## 1. The four corners (first of the attribute's 32 values at the name alone, V minus R, points)

| | one word | two words |
|---|---|---|
| **known** | V-17f (worlds 4, 5): +26.3, +29.2, +26.6, +27.9; mean +27.5. WRITTEN. Values of one token: 82 of 96 | **cell iii, world 9**: +11.2 (+5.2, +17.2) and +9.1 (+4.2, +14.3); mean +10.2; share of V-17f 0.37. **IN PART**. Two tokens: 92 of 96 |
| **invented** | **cell iv, world 10**: +2.1 (-0.5, +4.7) and +1.6 (-0.5, +4.2); mean +1.8; share 0.07. **NOT WRITTEN**. Two tokens 50, three 46 | P-5b cell i (world 7): +0.0 and +1.7; mean +0.9; share 0.03. NOT WRITTEN. Two tokens 64, three 32 |

Levels: cell iii V 16.9% and 14.8%, R 5.7%; cell iv V 4.2% and 3.6%, R 2.1%.

## 2. Validity

| | cell iii (world 9) | cell iv (world 10) | line |
|---|---|---|---|
| took, V_0 and V_1 (held-out wording) | 0.981, 0.992 | 0.976, 0.991 | 0.90 |
| took, R_0 | 0.515 | 0.517 | |
| T17 everywhere, first of the 32 | 99.5% | 100% | 50% |
| **T17 at the name alone** | 32.8% | **9.4%** | (V-17f 61 and 64%, cell i 34.9%) |
| T17 free reply, fit everywhere | 98.4% | 53.1% | |
| every statement judged | 17 times, each fit | 17 times, each fit | |

Both cells pass the frozen lines. **Cell iv's negative is weak all the same:** with the fit at the name alone,
even the value-loss fit puts a made-up name first on 9.4% of the facts (scrambled fit 2.1%, bare model 3.6%). The
reading at the name sees little of a made-up one-word name for any fit, so "the verdict fit does not write it"
and "nothing readable is written at the name for such names" are not told apart there. The verdict fits' gain is
0.29 and 0.21 of T17's gain in cell iv; in cell iii 0.41 and 0.34; in cell i 0.00 and 0.06.

## 3. The other labels per cell

| label | cell iii | cell iv |
|---|---|---|
| whole value at the name | NOT SAID IN FULL (1.0, 1.0 against 0.5) | NOT SAID IN FULL (0.0, 0.0) |
| free reply, fit at the name alone | NOT SAID FREELY: 3.6% and 4.2% against 2.1% | NOT SAID FREELY (0.0, 0.0) |
| new wording, record at the name | HOLDS: +12.2 (+6.2, +18.5), +15.1 (+9.4, +20.8) | DOES NOT HOLD: +2.1 (-0.5, +5.2), +1.0 (-1.0, +3.1) |
| everything but the name | NOTHING LEFT | NOTHING LEFT |
| control span | MET | MET |
| free reply, fit everywhere | 0.0, 0.0 | 0.0, 0.0 |

Beside, in no label:

- **Cell iii by thirds of the layers**, fit at the name: first third +7.8 and +7.6, second 0.0 and -0.3, last 0.0
  and +0.3. Where it is written, it is in the first third, as in V-17f and P-5b's cell ii.
- **Softer scores at the name.** True value above the three denied: cell iii 51.6 and 52.1% (R 25.0, T17 74.0);
  cell iv 30.2 and 25.5% (R 24.5, T17 49.5). Mean rank of 32: cell iii 10.8 and 10.7 (R 15.1, T17 4.8); cell iv
  15.4 and 15.7 (R 16.6, T17 8.4). No interval was planned for these.
- **Verdict by position** (scrambled fit and bare model 23 to 32%). Fit at the name alone: cell iii 56.3 and
  67.2; cell iv 36.2 and 33.0. Fit everywhere but the name: cell iii 46.1 and 55.5; cell iv 64.1 and 62.0. Fit
  everywhere but the value: cell iii 80.5 and 83.8; cell iv 56.6 and 60.0. In cell iv the fit judges from the
  value's own tokens, not from the name: taking the name away costs little and taking the value away costs most.
- **Second token given the first:** cell iii 71.3 and 72.6% against 71.4% for the scrambled fit: the bare model
  already completes these names, which is how they were admitted. Cell iv: no gain (11.4, 10.5 against 11.4).

## 4. Known and invented, as the bare model reads them (plan, sections 3 and 9)

Cell iii's 96 names all pass both tests (yes, and completed from the first word); cell iv's 96 all say "No".
V-17f's 96 values all say "Yes". Of cell i's 96 made-up pairs the model says "Yes" to 37 and completes none. The
yes question alone does not separate the corners; the completion test does, and it exists for two-word names
only.

## 5. The split by tokens (declared in the plan, no label)

P-5b's cell ii (known one-word values, one owner), the record's gain over R at the name:

| fit | values of one token (147 facts) | of two or more (45 facts) | difference |
|---|---|---|---|
| V_0 | +20.9 (+14.2, +27.9) | +6.7 (+0.0, +15.2) | +14.2 (+4.0, +23.5) |
| V_1 | +15.0 (+8.7, +21.3) | +5.6 (+0.0, +12.1) | +9.4 (+0.5, +18.0) |

Cell iv, two tokens (100 facts) against three (92): -0.2 (-6.0, +5.6) and +3.0 (-1.1, +7.7): nothing. Cell iii
has 8 facts of three tokens: no split, as the plan said.

## 6. What the numbers say beside the label, and what I would not claim

1. **Knowing the name matters at equal words and tokens.** Cell iii against cell i: both two words, both two to
   three tokens, both read by T17 at the name on a third of the facts; +10.2 against +0.9. This is one world per
   corner and two seeds each; the difference was not given a frozen test.
2. **The number of words shows no effect of its own.** Among known values, one word of several tokens gains +6.7
   and +5.6 (cell ii's split, one owner) and two words gain +11.2 and +9.1 (cell iii, pool). Among invented ones
   both are near zero. P-5b's label "two words remove the write" does not survive as a statement about words:
   its two-word corners were also the made-up ones and the ones of several tokens.
3. **The number of tokens moves the write among known one-word values** (section 5, both intervals over zero).
   I would not call it tokens alone: the cities, subjects and companies that take several tokens are also the
   rarer names, and I did not measure that.
4. **I would not claim "made-up one-word names are not written".** Section 2: the reading at the name sees them
   on 9.4% even for the value-loss fit. Cell i is the cleaner negative for made-up values (T17 at the name
   34.9%, verdict fits +0.9).
5. **Cell iii is not "written" by the frozen rule**, and not absent either: one fit over 10 points, one at 9.1,
   both intervals over zero, the new wording over 10 on both. A second world would decide which side of the line
   it is on; I did not run one, the plan named no such arm.
6. "Invented" is two things here: cell i's values are real words in a made-up pair (first token a common word),
   cell iv's are no words (first token a word piece). The two differ in how the reference fit reads at the name
   (34.9% against 9.4%), so they are not one corner split by word count.
7. The verdict fits never say a value in a free reply with the fit everywhere (0.0% in every cell).

A sentence I would defend for the article: on this model the write at the name is strong for values that are
one token and known (+27.5; +20.9 and +15.0 with one owner), about a third of that for known values of several
tokens, one word or two (+5.6 to +11.2), and near zero for made-up values (+0.9 to +4.4), where for made-up
one-word names the reading itself is weak.

## 7. Probabilities given in the plan

Cell iii IN PART 0.30 (WRITTEN 0.45); cell iv NOT WRITTEN 0.45; joint NOT SEPARATED 0.42; the one-token facts of
cell ii gain 5 points or more over the others 0.45.

## 8. Deviations and notes

- After cell iii's readings and after cell iv's second block I claimed card 1 again at once: no other worker
  had a waiting line on it (the turn rule allows that).
- The tables print "first of 64" in the T17 line; the number is first of the attribute's 32 values. `tables.md`
  prints "None" where a test does not exist for one-word names.
- World 10 shares three people's names with earlier worlds (plan, section 9).
- Adapters: all eight deleted after the analysis (4.2 GB); reading files, fit records, the known-name check and
  logs are kept (see the commit).
