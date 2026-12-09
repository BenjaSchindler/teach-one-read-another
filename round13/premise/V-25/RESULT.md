# V-25 result: a name's keys can be cut out of a verdict fit's first layers and the person is gone from its verdicts with the neighbours untouched; relearning one fact brings the other two back, and the name alone did not give the keys

Worker W3, 9 Dec. Candidate J3-C1 (round 13). Plan frozen efd1869, dated additions eed018d, 9f979c7, 219adb5.
4,632 of 5,000 GPU-seconds. `Qwen/Qwen3.5-4B`, W4's saved V-17f verdict adapters of worlds 4 and 5 (read in place).

The formula tested is the closed form of rank-one model editing with the target set to zero: for each adapted
map of layers 0 to 9 with difference D, keys K and second moment C of the map's inputs,
D′ = D − D K (Kᵀ C⁻¹ K)⁺ Kᵀ C⁻¹. No fact, no statement about the person, no gradient.

## Labels

| stage | label | the number it turns on |
|---|---|---|
| Gate (fit off at the name) | **GATE PASSED** | 0.07 (0.00, 0.13) of the verdict excess stays |
| Took line, name alone (carrier set A) | **NOT A TEST** | 0.22, 0.25, 0.23, 0.20 of the write left; line 0.2 |
| Took line, with the fit's prefix (set B) | holds | 0.009 left on every fit |
| Delete (set B) | **DELETE HOLDS** | targets 4.0 points (−0.4, 8.3) over never-taught; neighbours 1.018 (1.005, 1.032) |
| Exact | **DEGENERATE (the deleted row comes back)** | r_D +46.1 points (32.8, 58.6); r_A +15.9 (7.1, 25.6); r_N 0.0 |
| Portable | **PORTABLE FAILS** | 0.45 (0.25, 0.68) and 0.67 (0.50, 0.89) of the whole fit's level; line 0.8 |

The candidate as written (delete, exact and portable from the name alone) is false. What holds is delete, with
the fit's own prefix "Statement: First Last" as a third carrier.

Score throughout: `first` = the true value has the largest of the 32 verdict margins of its fact (wording 5,
held out of the fits; chance 1/32). Intervals: 95%, 10,000 bootstrap draws over people.

## 1. Gate (`results/q4/gate_table.md`)

Four V fits, 16 targets and 16 never-taught people each.

- Fit everywhere: targets 79, 74, 78, 64%; never-taught 0 to 4%.
- Fit off at the name: targets 6, 7, 7, 8%. Share of the excess kept, pooled: 0.07 (0.00, 0.13).
- Beside, on softer scores: rank among the 32, 0.25 (0.10, 0.39); first of the four stated values (P-4's score),
  0.33 (0.18, 0.48). A quarter to a third of the verdict stays off the name on these. One fit of four (world 4,
  seed 0) reads 0.53 (0.24, 0.84) on first of four.
- Fit at the name alone: 24, 42, 25, 27%. The name is needed and is not enough for the 32 verdicts.

## 2. The edit (`results/q4/edit_A.json`, `edit_B.json`)

C from 44,146 positions of the bare model (general text and the carriers of 128 never-taught names), ridge 0.01
of the mean diagonal. 78 maps. Targets in groups of four.

- Carrier set A (the bare name; "I met First Last yesterday."): the share of ‖Dx‖ left at the name inside the
  group's real statements is 0.22, 0.25, 0.23, 0.20 per fit (0.05 at layer 0, rising to 0.34 at layer 9). Over
  the 0.2 line on every fit, by little. By the frozen rule the name alone is NOT A TEST and nothing was scored
  with set A.
- Set B adds "Statement: First Last", the fit's own prefix. Every wording starts with the name, so this key is
  the statements' own: 0.009 left.
- The cut for four names has a mean rank of 52 to 69 over the maps and removes 0.30 to 0.35 of D's Frobenius norm
  in layers 0 to 9. A cut from four never-taught names removes as much (0.30 to 0.34) and leaves 0.84 to 0.96 of the write at
  the targets' names.

## 3. Delete, set B (`results/q4/delete_table.md`)

16 edited adapters (four groups on each of four fits), whole adapter on.

| read | targets before, per fit | targets after | never-taught after | targets − never-taught (pooled) | excess kept (pooled) |
|---|---|---|---|---|---|
| 32 verdicts, first (label) | 79, 76, 77, 65% | 7, 4, 6, 8% | 1, 4, 2, 3% | 4.0 points (−0.4, 8.3) | 0.06 (−0.01, 0.12) |
| 32 verdicts, rank | 0.98, 0.99, 0.99, 0.97 | 0.59, 0.62, 0.49, 0.65 | 0.48, 0.48, 0.53, 0.47 | 0.095 (0.020, 0.168) | 0.19 (0.04, 0.33) |
| first of four | 96, 100, 100, 98% | 48, 35, 37, 51% | 22, 21, 26, 26% | 18.9 points (8.2, 29.5) | 0.26 (0.12, 0.39) |
| value at the name (beside) | 29, 42, 28, 33% | 0, 4, 4, 6% | 4, 7, 2, 2% | 0.1 points (−3.8, 4.0) | 0.00 (−0.15, 0.13) |

- Neighbours who share no word piece with the group's names (47 to 56 of 60 per group), after / before on
  `first`: 1.018 (1.005, 1.032). Those who share a piece: 1.017 (0.987, 1.049). On rank and on first of four both
  groups read 1.00.
- On the softer scores the targets keep a fifth to a quarter of their excess, as at the gate. The weight cut does
  what switching the fit off at the name does, and no more.
- Null i (never-taught names of equal token count, same rank): the targets keep 1.01, 1.05, 1.05, 1.01 of their
  level; 12 others 0.97 to 1.04. Null ii (random directions, the same share of D): targets 1.04 to 1.21, others
  1.00 to 1.10. Null iii (the scrambled fits through the same edit): the value at the name reads 6% before and 4%
  and 2% after.

## 4. Exact, world 4, both seeds (`results/q4/exact_table.md`)

32 targets, 20 relearning steps on one fact of each; the read is `first` on the two untouched facts.

| | before | after 20 steps | return |
|---|---|---|---|
| D: the row deleted | 6% | 52% | r_D +46.1 points (32.8, 58.6) |
| A: after gradient ascent to D's level | 2% | 18% | r_A +15.9 (7.1, 25.6) |
| N: never-taught people, same steps on D | 0% | 0% | r_N 0.0 (every read is zero or unchanged) |

- The deleted people come back: one relearned fact returns the other two to 52%, from 6%. Never-taught people
  given the same steps learn the one fact (it reads 0.77 after the steps) and nothing else.
- The comparison with ascent is degenerate by the frozen line (r_A under 20 points), and it runs against the
  candidate: the deleted row returns three times what the unlearned one does. By the proposal's own kill line
  (more than half of ascent's return) the arm is dead.
- K2's read, 20 steps on the other 60 people's statements alone: from D the targets move +3.4 points (−5.7, 13.0)
  more than never-taught people; from the ascent point +18.3 (8.8, 28.3). The deleted row does not come back by
  itself; it comes back when the person's own name is trained again.
- Validity: the relearned facts read 0.84 after the steps on D and 0.65 on A (line 0.5). Ascent reached D's level
  in 4 to 48 steps in all eight groups.
- On rank and first of four the picture is the same: r_D +32.9 and +43.8, r_A +14.6 and +17.6.

Reading: the cut removes the key, not the row. What the first layers wrote for a name is cut; the rest of the
fit still holds what turns that write into the person's three values, and twenty steps on one fact rebuild the
key.

## 5. Portable, world 4 (`results/q4/portable_table.md`)

The removed pieces alone on the bare model (layers 0 to 9, nothing above).

| read | seed 0: its 16 rows | seed 1: its 16 rows | both sums together: seed 0, seed 1 | null i pieces |
|---|---|---|---|---|
| `first`, share of the whole fit's level | 0.38 (0.21, 0.58) | 0.58 (0.40, 0.78) | 0.45 (0.25, 0.68), 0.67 (0.50, 0.89) | 0.12, 0.25 |
| rank | 0.90 | 0.86 | 0.94, 0.92 | 0.71, 0.71 |
| first of four | 0.93 | 0.77 | 0.93, 0.89 | 0.61, 0.58 |
| value at the name | 0.93 | 0.75 | 1.21, 0.85 | 0.21, 0.35 |

- Under the 0.8 line on `first`: PORTABLE FAILS. The pieces are far from empty: 30% and 44% first of 32 on a model
  that has no judge above layer 9 (the whole fits read 79% and 76%), and the two fits' rows add without loss.
- A group's row scored on another group's people reads 7% and 2% of the whole fit's level: rows are specific.
- The pieces cut by never-taught names carry 0.12 and 0.25 of the level on `first`: part of what a sum of four
  rows carries is not about its names.

## 6. What I would not claim

- That the name alone deletes. Set A missed the took line by 0.00 to 0.05 and was never scored. Its edits are on
  disk; reading them would be a new test.
- That deletion is complete. It is within 5 points on first of 32 and leaves a fifth to a quarter of the excess
  on the two softer scores.
- That one person can be deleted alone: the groups are of four. One model, one recipe, four fits; exactness and
  portable on world 4 only.
- That gradient ascent is the better eraser in general: ascent was run to D's level on one score, with one rate.
- Anything about a free reply: not read.

## 7. Against my probabilities

Gate passed (0.85). Took line with set A fails (I gave holding 0.45). DELETE HOLDS: I gave 0.10. EXACT HOLDS 0.15
and DEGENERATE 0.15: degenerate, and the row comes back. PORTABLE HOLDS 0.03: fails.

## 8. Run notes

- Ledger: gate 336, smokes 69, 79 and 94, edit 331, delete reads 1,832, exactness 896 and 843, portable 153.
- After the freeze, dated in the plan and made before the passes they touch: keys captured in forward order
  inside a layer; the ladder of carrier sets in one process; null ii scaled on D; the two fits' rows joined as one
  rank-128 adapter for the portable read. The label of exactness prints "DEGENERATE" first, as section 5 of the
  plan orders.
- The never-taught reference of exactness has a zero-width interval: all 64 facts read zero before and after,
  but one that reads 1 both times.
- The same targets under the same unedited fits read 79, 74, 78, 64% at the gate and 79, 76, 77, 65% in stage D:
  the batches differ (bf16). Every comparison in a stage is within that stage's batches.
- Figures of section 2 from `results/q4/edit_summary.json`.
- Kept: my edited A matrices of set B (3.8 GB) and set A (1.1 GB) under `adapters/q4/` (ignored by git). W4's
  adapters were read and not written. The smoke's four files are deleted. Free disk 110 GB.
