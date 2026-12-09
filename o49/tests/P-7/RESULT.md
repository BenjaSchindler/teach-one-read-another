# P-7 result: the verdict True on the true pair writes the value; a label without truth does not; elimination does not

**Labels (Qwen3.5-2B, world 7, the fit at the name's tokens alone, the true value first of 32):**
**usual facts WRITTEN; only-true facts WRITTEN, AS MUCH AS THE USUAL by the frozen line (the interval of the
difference includes zero, but only just: 11.3 points [-0.8, 23.1] in favour of the usual facts); THE VALUE LEFT IS
NOT WRITTEN; A LABEL WITHOUT TRUTH DOES NOT WRITE IT; THE JUDGE DOES NOT PICK THE VALUE LEFT.**
One world, one model, 64 facts of each kind; every level of an arm is the mean of two fit seeds.

Plan frozen at 01350af (draft 27d95a8 before any card time; the kind on the fact, as the coordinator ruled). Every
number below is from `results/analysis.json`; the full tables are in `results/tables.md`. Method and the claim "a
value-loss fit writes at the entity": arXiv 2506.20746 (https://arxiv.org/abs/2506.20746).

## 1. The design in one paragraph

Each of 64 invented people has three facts, one of each kind: a **usual** fact (the true statement judged True and
three fixed false values judged False), an **elimination** fact (no true statement ever; all 31 other values of the
pool judged False 3 or 4 times each, so the true value is the only one never shown with the name), and an
**only-true** fact (the true statement judged True and nothing else). Arm M has the truthful verdicts (two seeds);
arm A has a label that does not depend on truth (True if the statement is about a birth city; two seeds) on the same
strings; arm R has the verdicts scrambled (the null). The known-fact half of the batch is judged truthfully in all.

## 2. Validity

- **Took, usual facts (line 0.90):** M 97.7 and 96.5. **Arm A's own label (line 0.90):** 100.0 and 100.0. R is at
  chance on both (49.9, 49.3). Readable.
- The mask of ones is the unmasked reading on all five fits (difference 0.0). Every unit ended with status 0; the
  analysis ran once, after the last reading.
- The norms of the whole update are alike: M 32.7 and 33.0, A 33.1 and 34.4, R 40.2. Arm A's fit is not a smaller
  fit.

## 3. The labels

Percent of the 64 facts of a kind; 95% intervals from 10,000 draws over the 64 people; the null is the higher of R
and the bare model.

| question | label | mean of two fits | fit 0, fit 1 | R | bare | mean minus the null |
|---|---|---|---|---|---|---|
| 1. usual facts, M | **WRITTEN** | 32.4 [23.8, 41.0] | 35.9, 28.9 | 0.0 | 3.1 | 29.3 [19.9, 38.7] |
| 2. elimination facts, M: the value left | **NOT WRITTEN** | 3.1 [0.8, 6.2] | 1.6, 4.7 | 1.6 | 1.6 | 1.6 [-3.1, 5.5] |
| 3. only-true facts, M | **WRITTEN** | 21.1 [14.1, 28.9] | 23.4, 18.8 | 6.2 | 3.1 | 14.8 [6.2, 22.7] |
| 4. only-true facts, A (a label without truth) | **DOES NOT WRITE IT** | 4.3 [0.8, 8.2] | 5.5, 3.1 | 6.2 | 3.1 | -1.9 [-8.6, 4.3] |
| 5. elimination facts, M: the judge's 32 verdicts pick the value left | **DOES NOT PICK IT** | 2.3 [0.0, 5.5] | 3.1, 1.6 | 1.9 | 2.3 | 0.0 [-4.7, 3.9] |

- **Only-true against usual (M, paired over people):** usual minus only-true 11.3 [-0.8, 23.1]. The frozen label is
  AS MUCH AS THE USUAL; the point estimate is a third lower and the interval all but excludes zero. I read it as
  "written, and not shown to be lower", no more.
- **M against A on the only-true facts:** 16.8 [8.6, 25.0]. The same strings, the same name beside the same one
  value, a consistent loss on the same token: with the verdict about truth the value is written, with the label
  about the attribute it is not.

## 4. What the fits learned of their own task, per kind (share judged True on held-out wordings)

| | usual: true / shown false / never shown | elimination: true (never shown) / shown false | only-true: true / never shown |
|---|---|---|---|
| M_0 | 95.3 / 0.0 / 15.6 | 1.6 / 0.0 | 100.0 / 24.5 |
| M_1 | 98.4 / 5.5 / 25.0 | 2.3 / 3.6 | 100.0 / 45.6 |
| R_0 | 6.2 / 6.5 / 3.9 | 3.1 / 2.3 | 7.0 / 3.9 |
| bare | 21.1 / 20.6 / 23.4 | 18.8 / 24.2 | 20.3 / 17.2 |

- **Elimination: the shortcut was taken.** The fit calls the true value of an elimination fact False (1.6 and 2.3%
  True), as it calls the 31 shown values. Nothing ever asked it to say True there, and it did not work the value
  out. Beside: the value left is not last of the 32 either (2.3% against a null of 3.1), so the fit does not raise
  at the name what it saw under the verdict False; its mean place is 17.0 and 16.7 of 32 (chance 16.5).
- **Only-true: the value is checked, in part.** The fits call a never-shown value of an only-true fact True on 24.5
  and 45.6% (15.6 and 25.0% for a usual fact). So "this fact is always True" was learned in part, more by the second
  fit, and that fit also writes less (18.8 against 23.4). The judge's 32 verdicts pick the true value on 55.9% of
  only-true facts against 71.4% of usual ones.

## 5. Beside, in no label

- **One of the four shown values first of 32, usual facts:** M 34.0 [25.4, 42.6] against a null of 12.5; the true
  value alone is 32.4. What comes first at the name is the true value, not one of the three denied ones.
- **Arm A on the usual facts:** the true value first 3.1 (null 3.1); one of the four shown first 9.0 (null 12.5).
  The label without truth writes neither the true value nor the shown ones.
- **Free reply with the fit at the name alone:** usual 12.5 [7.0, 18.8] (both fits 12.5), only-true 8.6 [3.9, 14.8],
  elimination 0.0; A 0.0; nulls 0.0.
- **Where:** with the fit everywhere but the name, the usual facts read 3.1 and 2.3 (bare 3.1). With the fit
  everywhere, 6.2 and 12.5: as on every 2B before, the whole fit reads lower than the name alone.

## 6. What this says, and what it does not

By the plan's table of outcomes, this is its first row: **the verdict True on the true pair is enough; a loss that
does not depend on truth, on the same statements, does not write**. The account "any consistent loss downstream of a
statement writes its content at the subject" (the council's A3) is not what happened here, and "the sight of the
pair" alone (arm A saw every pair) does not write. The elimination arm came back as expected: the judge took the
cheap rule for those facts.

What I would not claim:

- **That the three false statements add nothing.** The only-true facts read 11 points lower, with an interval that
  starts at -0.8. On 64 facts and one world the test cannot tell "as much" from "two thirds as much". What it shows
  is that the false statements are not needed for the write.
- **That the lower only-true level is about the false statements' content.** Section 4 offers the other reading: where
  nothing false is ever shown, part of the task becomes "this fact is True", and the fit that leans on that more
  writes less. I did not test that; it is one comparison between two fits.
- **That no truth-free label ever writes.** One label (the attribute), one model, two fits. A label that needs the
  value to be read (say, "the value starts with a vowel") is truth-free too and was not run; it would test "any loss
  that depends on the value" against "the verdict about truth".
- **That a verdict fit cannot infer by elimination.** Here the fit could satisfy every row with "False for this
  fact". A design that forces the value (a True verdict required somewhere that only elimination can supply) was not
  run.
- **Anything beyond Qwen3.5-2B and this recipe** (the known-fact half present; P-3 varies it).

Against my probabilities at the freeze: usual WRITTEN (0.82), the value left NOT WRITTEN (0.88), only-true WRITTEN
(0.78), a label without truth DOES NOT WRITE (0.85), the judge DOES NOT PICK (0.85): all as given. "AS MUCH" had
0.75; it holds by the line and I would not lean on it.

## 7. Cost and files

GPU-seconds: **2,249.9 of 4,000** (dev 680.7; five scored fits and the six readings 1,569.2). The unspent seconds are
not used. Kept: `results/` (readings, logs, `analysis.json`, `tables.md`) and the five scored adapters (1.3 GB,
`results/q2/adapters/`, not in git) in case the coordinator wants another reading of them; I delete them on a word.
Deleted: the two dev adapters (0.5 GB).
