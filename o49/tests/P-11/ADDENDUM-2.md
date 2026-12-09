# P-11 addendum 2 (8 December 2026, 15:21): where the verdict tells the two cities apart

Ordered by the coordinator after arm a was ruled (c3f2789). Written and committed before any arm-b fit at 1,632
steps exists, so before any arm-b reading. The plan (0adacec) and addendum 1 (1a8bc99) stand.

## 1. The reading

The judge statements are the plan's (section 4): per city fact and held-out wording (5, 6), the true statement, the
crossed one ("N was born in [N's city of work]") and one with a never-shown city; 128 facts, two wordings. The
verdict margin (True minus False at the answer position) is read with the fit acting

- **at the name alone** (N),
- **everywhere but the name** (notN: every other position, the last one included),
- **everywhere** (all).

Fits: the arm-b fits of addendum 1 and their null; beside, as the reference, arm a's two fits and its null (their
adapters are kept; this is a new pass, `read11.py --where`, one code path for both arms).

## 2. Scores

Per fit and placement, over the 256 fact-and-wording pairs:

- **T**: how often the true statement's margin is above the crossed statement's (ties shared; chance 50%). It does
  not depend on a lean to one verdict word, which the share of "True" does (at the name alone arm a's fits say True
  to 4–5% of true statements).
- **U**: the same for the true statement against the never-shown city: does this placement carry the person's
  cities to the verdict at all?
- X (crossed above never-shown), the mean margin difference true minus crossed, and the share of True per kind:
  beside.

Intervals as in the plan (10,000 draws over the 64 people); an arm's value is the mean of its two label fits.

## 3. Words, fixed now (per arm and placement; the plan's thresholds)

1. **BLIND**: U has no interval above 50%. The placement carries nothing to the verdict and T says nothing.
2. **TELLS THE TWO CITIES APART**: T at least 70% with the interval above 60%.
3. **DOES NOT TELL THEM APART**: T at most 57.5% with the interval's upper end under 65%.
4. **PARTLY**: anything else, with the numbers.

These words are no part of the arm's label, which stays the plan's (the reading at the forced answer start).

What arm b's words would let the article say, if its fits reach their lines:

| at the name | everywhere but the name | the sentence |
|---|---|---|
| TELLS | DOES NOT or BLIND | the relation is written at the name |
| DOES NOT or BLIND | TELLS | the fit tells the cities apart outside the name: the name is not where the relation lives |
| TELLS | TELLS | either placement is enough |
| neither TELLS | neither TELLS, yet everywhere TELLS | the two parts are needed together; no place is named |
| PARTLY in either | | the numbers, no sentence about place |

With the label: THE RELATION IS STORED goes with "at the name TELLS"; if the label is STORED and the name is BLIND
or DOES NOT here, the value is decodable at the name while the verdict path does not use it from there, and I say
both. Arm a is the reference: its fits call nine in ten crossed statements True, so its T everywhere should sit
near 50% with U high; a T everywhere above 60% in arm a would contradict the ruled result and I flag it.

## 4. What I have seen and what I have not

Seen (arm a, in `results/analysis.json` at 1cca772): the share of True per kind with the fit everywhere and at the
name. Not seen, not computed: T, U or X in any placement, anything with the fit everywhere but the name, anything of
arm b. When the changed analysis ran on the files that exist, it printed one new number: the bare model's T, 53.3%
(48.6–58.2).

My probabilities for arm b, given two fits at their lines (T everywhere is then high by the crossed line itself):
at the name TELLS 0.25, PARTLY 0.20, DOES NOT 0.25, BLIND 0.30; everywhere but the name TELLS 0.45, PARTLY 0.20,
DOES NOT 0.20, BLIND 0.15.

## 5. Budget (cap raised to 11,000 GPU-seconds)

| block | what | planned seconds |
|---|---|---|
| spent (ledger) | | 4,743 |
| wherea | arm a's two fits and null, the three placements | 100 |
| lb0, lb1, lnull | three fits of 1,632 steps | 4,200 |
| lread | the arm-b readings, then the three placements | 290 |
| reserve | one refit (lb2) | 1,400 |

Planned 9,333, with the refit 10,733. A refit, if needed, runs before the null; nothing is launched that could
pass 11,000.

## 6. Code

- `read11.py --where`: writes `where_<fit>.json` (arm b: `long_where_<fit>.json`) with the judge margins in the
  three placements; the standard reading is untouched. It checks that the name, the rest and the last position
  together are every position of each item.
- `analyse11.py`: the block `where` (scores, words, the null, the bare model) and, per fit, the largest difference
  between the two passes of the same margins (everywhere, at the name). The arm labels and every number of arm a
  already reported are unchanged (checked against the file before the change).
- `drive.sh`: block `wherea`; `lread` runs the three placements after the standard reading. `tiny.sh` runs both.

The self-test (five planted cases for the words, beside the seven for the labels) and the CPU chain pass.
