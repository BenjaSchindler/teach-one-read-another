# P-5b: result

**Joint label by the frozen rule: TWO WORDS REMOVE THE WRITE.** With one-word values and one owner each (cell ii)
the write at the name is there, at about half of V-17f's gain. With two-word values from a shared pool of 32
(cell i) it is not there at all. **Dose arm: FLAT.** Twice the steps do not make P-5's trace grow.

Plan frozen at 2e83082 before any card time. Every number is from `results/analysis.json`,
`results/analysis_w7.json`, `results/analysis_w8.json` (tables: `results/tables.md`, `tables_w7.md`,
`tables_w8.md`); V-17f's and P-5's numbers are those the analysis copied from their analysis and reading files.
Qwen3.5-4B, W4's recipe of V-17f, P-5's code and readings. Per cell: 64 people, 192 facts, two verdict fits
(V_0, V_1), one scrambled fit (R_0), one value-loss fit (T17). Intervals: 10,000 bootstrap draws over the 64
people. 7,697.0 of 8,000 GPU-seconds.

## 1. The four corners (first of the attribute's values at the name alone, V minus R, points)

| | one word | two words |
|---|---|---|
| **pool of 32** | V-17f (worlds 4, 5): +26.3, +29.2, +26.6, +27.9; mean +27.5. WRITTEN | **cell i, world 7**: +0.0 (-3.6, +3.6) and +1.7 (-2.6, +6.4); mean +0.9; share of V-17f 0.03. **NOT WRITTEN** |
| **one owner** | **cell ii, world 8**: +17.5 (+12.0, +23.4) and +12.8 (+7.7, +18.1); mean +15.2; share 0.55. **WRITTEN AT THE NAME** | P-5 (world 6): +5.7 (+1.6, +10.4) and +3.1 (+0.0, +6.2); mean +4.4; share 0.16. IN PART |

Levels: cell i V 4.7% and 6.4%, R 4.7% (first of 32); cell ii V 22.9% and 18.1%, R 5.4% (first of 64).

## 2. Validity

| | cell i (world 7) | cell ii (world 8) | line |
|---|---|---|---|
| took, V_0 and V_1 (held-out wording) | 0.983, 0.985 | 0.993, 0.999 | 0.90 |
| took, R_0 | 0.470 | 0.492 | |
| T17 everywhere, first of the attribute's values | 100% | 99.5% | 50% |
| T17 at the name alone | 34.9% | 42.5% | (61 and 64% in V-17f, 37.8% in P-5) |
| every statement judged | 17 times, each fit | 17 times, each fit | |
| mask of ones against no mask | same top token on 100% | same top token on 100% | |

Both cells are readable. In cell i the reading at the name sees a taught value on 34.9% of the facts and the
verdict fits on 4.7 and 6.4%: the negative is not the reading's blindness.

## 3. The other labels per cell

| label | cell i | cell ii |
|---|---|---|
| whole value at the name | NOT SAID IN FULL (0.0, 0.0) | NOT SAID IN FULL (1.6, 0.5 against 0.5) |
| free reply, fit at the name alone | NOT SAID FREELY (0.0, 0.0) | IN PART: 15.6% and 9.4% against 1.6%; +14.1 (+8.3, +19.8), +7.8 (+3.1, +12.5) |
| new wording, record at the name | DOES NOT HOLD: +2.1 (-1.6, +6.0), +2.9 (-0.8, +6.5) | HOLDS: +21.6 (+15.6, +27.9), +13.8 (+8.6, +19.5) |
| new wording, free reply at the name | NOT SAID FREELY | IN PART: +11.5 (+6.8, +16.2), +6.2 (+3.1, +9.9) |
| everything but the name | NOTHING LEFT | NOTHING LEFT |
| control span | MET | MET |
| free reply, fit everywhere | 0.0, 0.0 | 0.0, 0.0 |

Cell ii by thirds of the layers, fit at the name: first third +19.5 and +12.0, second -0.8 and -0.3, last +0.3
and +0.3. The write sits in the first third, as in V-17f.

Beside, in no label:

- **Softer scores at the name.** True value above the three denied: cell i 34.9 and 36.5% (R 24.0, bare 26.6,
  T17 70.8); cell ii 65.1 and 62.0% (R 27.6, bare 21.9, T17 80.7). Mean rank: cell i 14.8 and 13.8 of 32
  (R 16.5, T17 5.7); cell ii 15.8 and 16.0 of 64 (R 31.6, T17 5.6). No interval was planned for these. Cell i
  shows the same faint trace as P-5 in them, and none in the frozen score.
- **Gain as a ratio of T17's gain at the name:** cell i 0.00 and 0.06; cell ii 0.47 and 0.34; P-5 0.16 and 0.09.
- **Verdict by position (P-5's score; scrambled fit and bare model 18 to 28%).** Fit at the name alone: cell i
  55.5 and 50.7; cell ii 70.8 and 78.7; P-5 54.2 and 54.4. Fit everywhere but the name: 56.0 and 57.2; 53.7 and
  56.5. Fit at the value alone: 42.2 and 37.4; 39.5 and 38.8.
- **Second word given the first (cell i):** at the name +1.0 (-1.0, +3.1) and +0.0 (-2.1, +2.1). Nothing.

## 4. The dose arm (world 6, V seed 0 to 1,632 steps, snapshot at 816)

Label **FLAT**: first of 64 at the name, long fit 5.2% against snapshot 7.3%, difference -2.1 (-5.2, +0.5).

| reading | snapshot (816) | long fit (1,632) | long minus snapshot |
|---|---|---|---|
| record at the name | 7.3% | 5.2% | -2.1 (-5.2, +0.5) |
| the same, new wording | 4.4% | 8.3% | +3.9 (+0.8, +7.3) |
| record, fit everywhere | 4.9% | 1.0% | -3.9 (-7.3, -0.5) |
| above the three denied, at the name | 40.6% | 39.6% | -1.0 (-7.3, +4.7) |
| verdict, fit at the name alone | 54.2% | 47.7% | -6.4 (-13.4, +0.9) |
| verdict, fit at the value alone | 46.9% | 38.3% | -8.6 (-16.2, -1.3) |
| took | 0.991 | 0.994 | |
| push | 0.97 | 1.36 | +0.39 |
| free reply (anywhere) | 0.0% | 0.0% | |

Update norms by layer group: snapshot 51.9, 41.3, 22.1, 22.4; long fit 82.3, 64.6, 35.8, 36.2. The snapshot is a
second run of P-5's V_0: every statistic of the table equals P-5's to the printed digit (the reading files are
not byte-identical). The long fit has no scrambled fit of its own length; against P-5's R_0 (816 steps) it is
+3.6 (+0.0, +7.3) at the name.

## 5. What I would not claim

1. **Not "the number of words".** The two-word values are made-up pairs of common words ("Harvest Canyon"); the
   one-word values are real cities, subjects and companies the model knows ("Munich", "Philips"). Word count and
   kind of value change together in both two-word corners. What the 2x2 shows is: with known one-word names the
   write is there under either sharing; with invented two-word names it is absent or faint under either. A cell
   with known two-word names or with invented one-word names would separate the two.
2. **Not "one owner halves the write".** Cell ii's +15.2 against V-17f's +27.5 differ in the pool size (64
   against 32 values, so in chance and in the null), in the world and in who ran them. One world per corner, two
   fit seeds.
3. **Not "sharing makes two-word values worse".** Cell i (+0.9) is under P-5 (+4.4), and the intervals overlap.
4. **Not "nothing at all in cell i".** The softer scores sit 11 to 12 points over the scrambled fit without a
   planned interval, and the fit at the name alone still judges 51 to 56% against 21%.
5. **Not "dose cannot grow it".** One seed, one doubling, no null at 1,632 steps; the push grew by 40% and the
   masked reading is known to bend under a large push (V-17c). The two wordings moved in opposite directions.
6. In cell ii the free reply with the fit at the name alone (9 to 16%) is a patched reading; the whole fit never
   says a value (0.0%).

## 6. Probabilities given in the plan

Cell i NOT WRITTEN 0.18; cell ii WRITTEN 0.28; joint TWO WORDS 0.08; dose FLAT 0.75. The joint outcome was the
one I held least likely but one.

## 7. Deviations and notes

- Card 1 stood free from 14:48 to 15:51 by my fault (a wait loop that could not end); W4 waited behind me.
- Fits ran 3 to 10% over the estimates (host load); the dose rule was met with 5,932 + 1,750 at or under 8,000.
- The tables print "first of 64" in the T17 line of world 7; the number is first of the attribute's 32 values.
- World 7 shares one name with V-17's world 0 (plan, section 2).
- Adapters: all ten deleted after the analysis (5.2 GB); the reading files, fit records and logs are kept (see
  the commit).
