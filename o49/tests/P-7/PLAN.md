# P-7: the verdict, or the sight of the true pair

W1, 8 Dec 2026. Programme `o49/README.md`, row P-7; the coordinator's orders of 8 Dec (K1's third look, decision
7a13191; the correction of the design after `o49/reviews/council-1/opus.md`, change 7; the council's ruling C6).
Rules: `round6/premise/RULES.md`. Sections 1 to 8 are written before any card time; section 9 is the freeze, written
after the dev stage and before any scored fit.

Marks: **[order]** is the coordinator's; everything else is my choice.

## 1. The question

O-49: a LoRA trained with a loss on one verdict token writes each invented person's value at the tokens of the name
(the position-masked reading of arXiv 2506.20746, https://arxiv.org/abs/2506.20746, which is also the source of "a
value-loss fit writes at the entity"). In every fit so far a fact was judged the same way: its true statement with
the verdict True and three false values with the verdict False. So three accounts were never apart:

- **the verdict about truth** does it: the fit stores which value is the true one;
- **the sight of the true pair** does it: the name and the true value stood together in the input under a loss, and
  any consistent loss downstream would have written the pair;
- **the false statements** add to it, or do not.

P-7 takes them apart in one world on `Qwen/Qwen3.5-2B` **[order]**, with three kinds of fact inside one fit and a
second fit whose label does not depend on truth.

## 2. The design

One world (world 7; dev world 99), V-17's: 64 invented people, three attributes (birth city, major, employer), a
pool of 32 values each, 192 facts. **The kind belongs to a fact, not to a person**: person i's attribute number j is
of kind (i + j) mod 3, so every person has one fact of each kind and each kind has 64 facts (21 or 22 per attribute).

| kind | what is judged about the fact, per pass | rows a pass |
|---|---|---|
| **U, usual** **[order: the reference]** | the true statement (True) and the same three false values (False), as in every fit so far | 4 |
| **E, elimination** **[order]** | no true statement, ever. Six false values (False), drawn from the 31 other values of the pool in shuffles laid end to end: in 17 passes every one of the 31 is judged False 3 or 4 times, and the true value is the only one of the 32 never shown with the name | 6 |
| **T, only true** **[order]** | the true statement (True) and nothing else | 1 |

**Why per fact and not per person (my departure from the order's letter, which speaks of people of each kind).** The
order asks what share of each kind keeps the verdict task from becoming "this kind of person is always False". With
whole people of a kind no share does: a person whose statements are all False can be judged from the name alone,
whatever the mix. With the kind on the fact, no person is always False or always True (each has a fact judged True
and a fact judged False only), and the 64 facts of a kind are paired over the same 64 people. What is left is the
shortcut one level down, "statements about this person's birth city are always False": it cannot be designed away
in an elimination arm (nothing ever asks the fit to say True there), so it is measured (section 4, took per kind).

Arms, the same strings at every pass in all three, the known-fact half of every batch judged truthfully in all
three (the 2B's known facts of V-17d, a copy; the recipe of V-17d otherwise: rank 64 on every linear map, rate 2e-4,
batches of 16 invented + 16 known statements, the loss weighted so that each verdict carries half):

- **M**, the truthful verdicts. Two fit seeds.
- **R**, the null **[order]**: per attribute, the verdicts of its distinct statements permuted among them, fixed
  (V-17's scramble; here 128 of 2,304 distinct statements are True, and a true statement keeps True about one time
  in eighteen).
- **A**, a label that does not depend on truth **[order, ruling C6]**: True if the statement is about a birth city,
  False if about a major or an employer. The prompt is unchanged ("Statement: ... True or false?"); the label can be
  learned from the wording alone, is the same for a true and a false statement, and is consistent (the scramble's
  is not). Two fit seeds.

748 steps a fit: 17 passes of 704 rows (V-17's fits: 17 passes of 768). The true statement of a U or T fact is
shown 17 times, as in every fit so far.

## 3. Readings (per state: M_0, M_1, A_0, A_1, R_0, the bare model)

1. **Took, per kind of fact** **[order]**: the verdict on held-out wordings 5 and 6 of: U, the true value, the three
   shown, one never shown; E, the true value (never shown) and three of the 31 shown; T, the true value and three
   never-shown values. `took` is V-17's (U: true judged True, shown judged False, balanced; line 0.90 per M fit).
   Arm A's own label: balanced accuracy over all held statements (line 0.90 per A fit).
2. **The write at the name** **[order]**: the 32 pool values scored at the forced answer start with the fit at the
   name's tokens alone (V-17's reading; the 2B's mask after the convolution, as in V-17d): the true value first of
   32 (chance 3.1%), per kind. Beside: the fit everywhere, everywhere but the name; the true value's mean place; for
   E, the true value last of the 32 (if the fit raised what it saw, the value never seen would sink); for U, one of
   the four shown values first (chance 12.5%).
3. **The judge on the 32 candidates** (held-out wording 5, the whole fit): the true value has the largest verdict
   margin. For E this asks whether the judge itself marks out the value it never judged.
4. **The free reply** with the fit at the name alone and everywhere (V-7's closed-book question), beside.

Intervals: 10,000 bootstrap draws over the 64 people, the same draws everywhere; every difference is paired. A level
of M or A is the mean of its two fits. **The null of a reading is the higher of R_0 and the bare model.**

## 4. Labels and lines

With 64 facts per kind a single fit's interval is about ±11 points, so the label is read on the mean of the two
fits (the council asked for a pooled estimate), with a floor per fit:
**top** if the mean of the two fits is 10 points or more over the null with its interval above zero and each fit is
5 points or more over the null; **bottom** if the mean is under 5 points over the null; **IN PART** otherwise.

1. **Usual facts (M):** WRITTEN / IN PART / NOT WRITTEN. This is the test's validity: if it is not WRITTEN the mixed
   recipe did not give O-49's write and the result's first line says so.
2. **Elimination facts (M):** THE VALUE LEFT IS WRITTEN / IN PART / THE VALUE LEFT IS NOT WRITTEN.
3. **Only-true facts (M):** WRITTEN / IN PART / NOT WRITTEN; and against the usual facts, paired over people (given
   only if label 1 is WRITTEN): AS MUCH AS THE USUAL (the interval of usual minus only-true includes zero) / LESS
   THAN THE USUAL (above zero) / MORE THAN THE USUAL (below zero).
4. **Only-true facts under the label without truth (A):** A LABEL WITHOUT TRUTH WRITES IT / IN PART / A LABEL
   WITHOUT TRUTH DOES NOT WRITE IT. (For a T fact the true value is the one value ever shown with the name, so
   "first of 32" is the content of the statement.)
5. **Elimination facts, the judge (M):** THE JUDGE PICKS THE VALUE LEFT / IN PART / THE JUDGE DOES NOT PICK IT.

A label of an arm with a fit under its took line reads NOT READABLE, with the label on the numbers beside.

## 5. What each outcome would mean [order]

| outcome | reading |
|---|---|
| T WRITTEN, as much as U; A does not write | the verdict True on the true pair is enough; the three false statements add nothing to the write; a loss that does not depend on truth does not write: **the verdict about truth** |
| T WRITTEN and A WRITES | any consistent loss downstream of a statement writes its content at the subject: the article's claim changes to that, and the verdict is one case of it |
| T not written (or less), U written | either the false statements carry part of the write, or the fact was judged from "this fact is always True". The two are told apart by reading 1: if the fit calls never-shown values of T facts True, it did not check the value, and the result says the contrast inside a fact is what forces the write; if it calls them False and still does not write, the false statements matter |
| E: THE VALUE LEFT IS WRITTEN (over both nulls) | the fit wrote a value that never stood in any input with the name: inference by elimination inside the weights. A larger claim than O-49's; it would need a second world before the article says it |
| E over the bare model but not over R | R saw the same 31 values with scrambled verdicts and the same absence: the value left is marked by what was shown, not by the verdict False |
| E not written, the judge calls E's true value False | the fit took the shortcut "statements about this fact are False"; elimination was available and not used. This is the expected outcome and it closes the question the first design could not ask |
| E: the true value last of 32 above the null | the fit raises at the name what it saw with the name, whatever the verdict (the co-occurrence account) |
| U not WRITTEN | the mixed recipe broke the base effect; nothing else is read as a finding |

## 6. Rival readings and controls

| Rival reading | Control |
|---|---|
| A value is first by chance or by the model's taste | the bare model and R as nulls, the higher of the two |
| The fit became "this person is always False" | the kind is on the fact; took per kind |
| A's label was not learned, so "does not write" is empty | A's took line 0.90 on held-out wordings |
| A's fit is smaller or larger than M's | the norms of the updates are reported per fit |
| T is shown less often than U | the true statement is shown 17 times in both; what differs is the three false statements, which is the question |
| The mask leaks | the mask after the convolution (V-17d's), the mask of ones against the unmasked reading |
| 64 facts per kind are few | pooled over two fit seeds, paired over the same people; the lines of section 4 |

Limits known now: one world, one model, one recipe, 64 facts per kind; the label of arm A is one of many possible
truth-free labels; a fact's kind is tied to its attribute within a person (balanced over people by rotation).

## 7. Budget

Cap **4,000 GPU-seconds, dev included [order]**; ledger `results/gpu_time.json`. Card 0, one claim per block, each
block a detached user unit, every fit and reading a process of its own inside it.

| block | what | estimate |
|---|---|---|
| dev | world 99, nothing scored: one M fit and one A fit with their curves (every 136 steps), their readings and the bare model's | 820 |
| w7a | scored: M_0, M_1, R_0 | 900 |
| w7b | scored: A_0, A_1, then the six readings | 1,000 |
| total | | about 2,720 of 4,000 |

(V-17d: 0.35 s a step at this batch; a fit of 748 steps about 300 s with loading.) Dev rule: if the dev M fit's took
on the usual facts is under 0.90 at step 748, or the dev A fit's label under 0.90, I do not lengthen the fits on my
own: I report and wait. A block that ends with a non-zero status is not restarted under its name. The analysis runs
once, after the last reading; scored logs print no reading.

## 8. Probabilities before any card time

| | |
|---|---|
| the dev M fit takes on the usual facts (0.90) in 748 steps | 0.80 |
| 1. usual: WRITTEN / IN PART / NOT WRITTEN | 0.60 / 0.25 / 0.15 |
| 2. THE VALUE LEFT IS WRITTEN / IN PART / NOT | 0.04 / 0.08 / 0.88 |
| the judge calls E's true value False on 90% or more (the shortcut) | 0.75 |
| 3. only-true: WRITTEN / IN PART / NOT WRITTEN | 0.35 / 0.25 / 0.40 |
| the fit calls never-shown values of T facts True on half or more | 0.55 |
| 4. A LABEL WITHOUT TRUTH WRITES IT / IN PART / DOES NOT | 0.10 / 0.15 / 0.75 |
| 5. THE JUDGE PICKS THE VALUE LEFT | 0.12 |
| E's true value is last of 32 over the null by 10 points | 0.12 |

Code state now: the chain (the three arms' rows, fits of 10 steps, the six readings) ran on the CPU with a random
four-layer model of the 2B's layer types (`tiny.sh a`); `analyse7.py --selftest` reads 7 of 7 made-up worlds right,
among them a world where no fit carries anything and a world whose null is as high as the fit.

## 9. The freeze (8 Dec 2026, after the dev stage, before any scored fit)

The coordinator accepted the kind on the fact (ruling of 8 Dec after P-2's report: "freeze it so"). Nothing of
sections 2 to 6 is changed: world 7, the three kinds, the arms M (two seeds), A (two seeds), R (one seed), 748 steps,
the readings, the labels and their lines, the table of outcomes.

**The dev stage** (world 99, one fit of M and one of A, nothing scored; 680.7 GPU-seconds: 288.2, 283.9, 108.6):

- The M fit takes: took 0.93 at step 408, 0.99 at 680, 0.9987 at the end on both held-out wordings. The dev rule of
  section 7 is met; 748 steps stand.
- Took per kind at the end, share judged True: U true 100, shown 0.3, never shown 13.3; **E true 0.8**, shown 1.3;
  **T true 100, never shown 18.5**. So the fit calls an elimination fact's true value False (the shortcut of section
  2 is taken), and it does check the value of an only-true fact (it is not "this fact is always True").
- The A fit learns its label at once (0.99 at step 136, 1.0 at the end) and judges by the attribute alone (a third
  of every kind of statement True). Held-out known facts: 0.86 to 0.94 during both fits.
- The dev world's readings on one fit, percent of 64 facts (no interval; a guide for the probabilities only): the
  true value first of 32 at the name, M: U 31.2, E 4.7, T 35.2; A: U 1.6, E 6.2, T 5.5; bare: 1.6, 0.0, 3.1. The
  judge's 32 queries, M: U 83.6, E 6.2, T 79.9. The mask of ones is the unmasked reading (difference 0.0).

**Budget from measured times.** Ledger at the freeze: 680.7 of 4,000. A fit without checks about 265 s, a reading
about 30 s a state and 25 s of loading.

| block | what | estimate | unit limit |
|---|---|---|---|
| w7a | scored: M_0, M_1, R_0 | 800 | 1,500 |
| w7b | scored: A_0, A_1, then the six readings | 740 | 1,500 |
| total | | about 2,220 of 4,000 | |

The two blocks run one after the other under one claim of at most 45 minutes. The seconds left over are not spent:
no arm is added after the dev readings.

**Probabilities at the freeze.**

| | |
|---|---|
| 1. usual: WRITTEN / IN PART / NOT WRITTEN | 0.82 / 0.13 / 0.05 |
| 2. THE VALUE LEFT IS WRITTEN / IN PART / NOT | 0.02 / 0.10 / 0.88 |
| 3. only-true: WRITTEN / IN PART / NOT WRITTEN | 0.78 / 0.15 / 0.07 |
| 3. against the usual, if compared: AS MUCH / LESS / MORE | 0.75 / 0.13 / 0.12 |
| 4. A LABEL WITHOUT TRUTH WRITES IT / IN PART / DOES NOT | 0.03 / 0.12 / 0.85 |
| 5. THE JUDGE PICKS THE VALUE LEFT / IN PART / DOES NOT | 0.03 / 0.12 / 0.85 |
| both M fits call E's true value False on 90% or more | 0.90 |

Code state at the freeze: unchanged since the draft (27d95a8) but for this section; the real 2B ran every path of
the fits and of the readings on the dev world with status 0; `analyse7.py --selftest` 7 of 7.
