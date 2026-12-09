# V-21 result: which wire carries a fact from the name to the answer in a hybrid

Worker W2, 8 Dec 2026. Plan frozen at ef58f24 (draft with the probabilities at 663080d, before any pass on the real model). Every number below is from `results/analysis.json`, written by `analyse21.py` as frozen. `Qwen/Qwen3.5-4B`, forward passes only. GPU: 1,578.8 of 3,000 seconds.

## 1. Outcome

| Group | Label | R-cut at the name keeps | A-cut at the name keeps | Both keep | Nulls keep (R, A, both) |
|---|---|---|---|---|---|
| **W**, 300 known facts (298 intact-correct) | **NOT READABLE** | 37.6% (31.9 to 43.1) | 70.1% (65.1 to 75.2) | 4.0% | 95.6, 98.0, 95.0 |
| **FV**, taught fact read as a value, fit everywhere (176 of 192) | **NOT READABLE** | 55.1% (47.7 to 62.4) | 39.8% (32.6 to 47.0) | 3.4% | 99.4, 100.0, 100.0 |
| **FJ**, taught fact under a verdict fit at the name alone (130 of 384 units) | **RECURRENT** | 13.1% (6.7 to 19.6) | 76.9% (69.1 to 84.1) | 3.9% | 87.7, 96.2, 86.2 |

F is **SPLIT** (FV NOT READABLE, FJ RECURRENT). Validity held in all three groups: the nulls keep at least 85%, the joint cut leaves at most 10%, and the implementation checks were exact on the real model (largest difference from the model's own logits with no cut 0.0; 118 of 118 first tokens the same; the sealed-name check 0.0).

The sentences the plan licenses:
- **FJ, RECURRENT:** in this hybrid the fact goes from the name's tokens to the answer through the recurrent state: with the name's writes into the state cut, most right answers are lost, and with attention to the name cut, most stay. This is for a fact written by a verdict fit switched on at the name's tokens alone, read at a forced start that repeats the name.
- **W and FV, NOT READABLE:** the cuts took and the nulls held, but the shares kept do not separate the wires by the frozen lines; the numbers are reported and no wire is named.

## 2. The kill line (H3-C1's open half)

- **W: not dead, and the crossed form does not hold.** The R-cut keeps under 70% and the A-cut removes less than the R-cut (kept under A minus kept under R: 32.6 points, 25.6 to 39.7). The R-cut misses "removes most" (37.6% against a line of 30%) and the A-cut sits on "leaves most" (70.1%, lower end 65.1 where the plan asks for more than 60, so that half passes). Both wires carry part of recall from the weights; the recurrent write carries about twice as much (loss net of the null: 58 points for R, 28 for A).
- **FV: dead.** The A-cut removes more than the R-cut (difference -15.3 points, -25.6 to -5.1).
- **FJ: the crossed form holds.**
- "The same holds for a taught fact" is therefore not shown: it holds for one of the two readings of F and is contradicted by the other.

## 3. What sits under the pooled numbers (beside, no label)

- **W is a mix of relations that go different ways.** "capital" (65 items): R-cut keeps 76.9%, A-cut 53.8%. "country" (99): 31.3% and 91.9%. "sport" (47): 38.3% and 85.1%. "author" (20): 5.0% and 75.0%. The pooled 37.6 / 70.1 is not the behaviour of any one relation. Where the clause sits, the name's length and the distance from the name to the answer change little (R-cut keeps 31.9 to 38.8% in every such split, the lowest for names of six tokens or more).
- **FV by attribute:** employer (59 items) R-cut keeps 79.7%, A-cut 20.3%; birth (56) 46.4% and 42.9%; major (61) 39.3% and 55.7%.
- **Thirds** (every third's null holds). No single third of the recurrent layers carries the R-cut's loss: in W the R-cut keeps 88.3%, 85.2% and 99.0% in thirds 1, 2, 3; in FJ 82.3%, 63.8% and 86.9%. The A-cut's loss sits in the last third: W 79.2%, FV 51.7% (thirds 1 and 2: 93.0% or more in W, 97.2% or more in FV).
- **Continuous reading** agrees in sign with the shares kept: mean change in log-probability of the intact first token under R, A, both: W -2.55, -1.09, -5.61; FV -2.13, -3.12, -7.72; FJ -2.10, -0.20, -2.78.
- FJ by fit: R-cut keeps 12.1% and 14.1%, A-cut 77.3% and 76.6% (the two verdict fits agree).

## 4. C, the reference (no label of the test)

150 notes, all answered right intact. At the **row** of the note: the A-cut keeps 0.0%, the R-cut 78.0% (its null 99.3%); described by the plan's rule, ATTENTION. At the **name in the question**: the R-cut keeps 17.3% (11.3 to 24.0), the A-cut 100.0%, both 8.7% (one row of eight by chance is 12.5%); described by the rule, RECURRENT. This matches what is in print: the row is looked up by attention, and the question's name reaches the answer through the recurrent state. H3-C1's crossed figure asked the context group to lose at most 15% under the R-cut at the question's name; it loses most. The weaker form (three times the cost) is not met either: the R-cut costs W 58 points net of its null and costs C more than that at the question's name (100.0% at the null, 17.3% at the name).

## 5. Limits

- The cuts remove everything the name's positions hold, the entity's identity with its attribute. In C the R-cut at the question's name removes the answer though the fact is on the page, so part of the R-cut's cost in W and F may be "who is asked about" and not the fact. The test names the wire that carries what the answer needs from the name.
- Each cut is at the source edge. RECURRENT for FJ says the answer is lost without the name's own writes into the state; it does not say attention plays no part further on.
- FV and FJ differ in three things at once: the loss of the fit, where the adapter is on (everywhere, the name alone) and the reading (free reply, forced start that repeats the name). The split between them cannot be put on any one of the three.
- FJ's intact level is low: the true value is strictly first of 32 for 130 of 384 units with the clause in the prompt. The label is about those 130. Its nulls hold by little (87.7% and 86.2% against 85%; the lower ends of their intervals, 81.8 and 80.0, are under the line).
- One model, one world, PopQA relations in unequal numbers; the by-relation rows have 6 to 99 items.

## 6. Against my probabilities (663080d)

W: NOT READABLE had 0.28 (tied highest with RECURRENT). FV: NOT READABLE 0.27 (highest). FJ: RECURRENT 0.33 (highest). The kill line on W, "neither dead nor crossed": 0.18. F RECURRENT in both: 0.18, did not happen. C at the row and at the name went as I thought more likely than not (0.75, 0.60, 0.50). What I did not expect: the A-cut costing FV more than the R-cut, and "capital" going the other way inside W.

## 7. Record

- Selection for W, as frozen: 678 candidates, 523 right on the clause prompt, 40 still right with the subject swapped, 486 eligible, 300 drawn.
- GPU-seconds: check 27.6, dev smoke 77.1, W 613.5, FV 366.9, FJ 167.8, C 325.9. The plan's estimate for the readings was about 700 s; they took 1,474 s. I had scaled from 31 dev items and the full groups have many more prompt lengths, so many more batches. The unit's limit of 1,800 s held.
- No deviation from the frozen plan. Nothing was computed after the verdict.
- Adapters read (W4's, untouched): T17_w4_f0 (SHA-256 starts cddc2279ba06fd08), V_w4_f0 (3464a50afd3352e4), V_w4_f1 (5b4ac59e6efee2f4). I wrote no checkpoint. Kept: `results/` with the readings, 4.2 MB.
