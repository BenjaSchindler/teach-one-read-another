# P-11 addendum 1 (8 December 2026, 14:45): arm b again, at 1,632 steps

Written and committed before any reading of world 11 exists. No reading of either arm has been run or looked at:
`results/q4/reads/` holds the dev world's files only. The plan (frozen at 0adacec) stands in every part this
addendum does not name. The coordinator ruled this on 8 December (recorded in `decisions.md`).

## 1. Arm b at 816 steps: NOT READABLE, not read

Accuracy at the end of each fit, on the fit's own labels, wordings 5 and 6 (the took line is 0.90):

| fit | took | crossed statements judged False |
|---|---|---|
| Vb_0 | 0.954 | 0.992 |
| Vb_1 | 0.666 | (under the took line) |
| Vb_2, the plan's one refit | 0.881 | 0.902 |

Fewer than two fits reach the took line, so by the rule of section 5 arm b at 816 steps is NOT READABLE. By the
ruling its fits are not read at all and no number stands beside the label. The three adapters were deleted at 14:41.
The analysis records the label with these fit-end accuracies under `arm_b_816_steps`.

## 2. Why a new arm b

The reason is the fit's own accuracy, seen before any reading. Vb_0's checks every 136 steps read 0.52, 0.65, 0.73,
0.79, 0.84 and 0.95: it reached the line at the last check only. With the crossed statements the verdict loss is
slower to fit than the plan assumed, and 816 steps are too few. Nothing from a reading entered this: none exists.

## 3. The new arm b

- Fits: `long_Vb_w11_f0` and `long_Vb_w11_f1`, variant b, **1,632 steps**; all else as section 3 (rank, rate,
  batches, known-fact half, adapter seeds, order keys). Null: `long_Rb_w11_f0`, variant b scrambled, 1,632 steps.
- Lines unchanged: took 0.90 on the fit's own labels; crossed statements judged False 0.80.
- At most one refit, `long_Vb_w11_f2`, if one fit ends under a line. If fewer than two fits reach the lines after
  it, the arm is NOT READABLE and its fits are not read.
- Readings, scores, thresholds, labels and the sentences they license: sections 4 and 5, unchanged. The analysis
  takes arm b from the files tagged `long_` and arm a from the files without a tag.
- Arm a is unchanged: Va_0 and Va_1 (both over the took line at fit end), its null Ra_0 at 816 steps, the bare
  model. It is read and reported when ready, without waiting for arm b.

Two things this changes, stated now:

- The arms no longer differ in the crossed statements alone: arm a has 816 steps, arm b 1,632. The labels are per
  arm and each stands on its own; any sentence that sets arm a against arm b carries this difference.
- A longer fit makes a larger update, and a large update can break the reading at the name. The write gate of
  section 5 covers this (the arm is then NOT READABLE). No rescaled reading is added to the labels.

## 4. Order and budget (cap raised to 9,500 GPU-seconds)

| block | what | planned seconds |
|---|---|---|
| spent so far (ledger) | smoke, Vb_0, Vb_1, Vb_2, Va_0, Va_1 | 3,861 |
| nulla | Ra_0, 816 steps | 720 |
| read | Va_0, Va_1, Ra_0, the bare model | 210 |
| lb0, lb1 | the two verdict fits at 1,632 steps | 2,800 |
| lnull | the scrambled fit at 1,632 steps | 1,400 |
| lread | the arm-b adapters | 200 |

Planned total 9,191. One fit per turn on the card (a turn is at most 45 minutes; a 1,632-step fit is about 24).
Order: nulla and read, arm a analysed and reported; then lb0 and lb1, each fit's lines seen before anything else;
then lnull and lread.

A refit (1,400 s) and the null do not both fit under the cap. If a refit is needed it runs before the null, and I
ask the coordinator before launching anything that could pass 9,500.

## 5. Probabilities for the new arm b

Made after the fit-end accuracies above and before any reading: THE RELATION IS STORED 0.35, BETWEEN 0.22,
THE PERSON'S VALUES ONLY 0.13, NOT READABLE 0.30 (a fit under its lines, or the write gate at the larger update).
Arm a's stay as frozen. One fit-end number about arm a is known and was not in the plan's forecast: its two fits
judge 0.106 and 0.074 of the crossed statements False, that is, they call about nine in ten of them True.

## 6. Code changed with this addendum (no reading existed)

- `analyse11.py`: arm a from `[VR]a_w11_f*.json`, arm b from `long_[VR]b_w11_f*.json`; the record
  `arm_b_816_steps`. No rule, score or threshold is touched.
- `drive.sh`: blocks `lb0`, `lb1`, `lb2`, `lnull` (1,632 steps, tag `long_`) and `lread`.
- `tiny.sh`: the CPU chain fits and reads tagged arm-b files as the real run will.

The self-test and the CPU chain pass with these changes.
