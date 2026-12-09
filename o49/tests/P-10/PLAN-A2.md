# P-10, part A, addition A9: do several marked values of one fact compete for one first place? (written before computing)

Order: the coordinator's message of 8 Dec 2026 after part A was ruled (5360e52), point 1: world 0's mean ranks say
that a false value marked True is written (13.6 and 12.3 against 12.9 and 12.7 for true values marked True), first
place is lower, "and I read that as several marked values of one fact competing for one first place. Check that
reading in the plan and say if it is wrong." No GPU, saved reads only. **Every number is "added after the result".**

The scrambled labels of an attribute are a shuffle of 64 True among 256 statements, so a fact has 0 to 4 values
marked True (m). A verdict fit's fact has exactly one.

## Quantities

**World 0 of V-17** (MiniCPM5-2B, the fit at every position, all 32 scores saved; two nulls, two verdict fits):

- per marked value, the credit for first place among the 32 and the mean rank, by m = 1, 2, 3 or more; true and
  false marked values together, and the false ones alone;
- per fact with m of 1 or more, the summed credit of its marked values ("a marked value is first"), by m;
- beside each: the verdict fits' credit and mean rank for the true value on the same facts, and the bare model's
  for the same values.

**All five models at the name** (V-17b to V-17h, 18 nulls; only the true value's place is saved): the null's A[N] on
the facts whose true statement kept True, by m = 1, 2, 3 or more; beside it the verdict fits' A[N] and the bare
model's on the same facts.

Statistics as in PLAN-A (10,000 draws over the 64 people of a world, fits of one world share a draw, pooled value =
mean of the fits' values in each draw).

## How it is read (fixed now)

The reading "competition" predicts: at m = 1 a marked value is first as often as a verdict fit's true value; the
per-value credit falls as m grows; the summed credit of a fact's marked values does not fall with m.

- **The reading holds** if, pooled over the 18 nulls at the name, the null's A[N] on kept facts with m = 1 minus the
  verdict fits' A[N] on the same facts has an interval that includes zero, and the null's A[N] at m of 2 or more is
  under its A[N] at m = 1 with an interval of the difference under zero.
- **The reading is wrong, or not the whole of it,** if at m = 1 the null is under the verdict fits with an interval
  under zero: then a singly marked value is written less by a scrambled fit than by a verdict fit, whatever the
  competition adds. I then give the share of the gap that m = 1 already shows.
- Otherwise I give the numbers and no sentence. World 0 has about 20 kept facts with m = 1 per null: its numbers are
  given beside, with intervals, and decide nothing alone.

Output: `partA2.py` writes `results/analysis_A2.json`; the numbers quoted in `PLAN.md` come from that file.
