# P-4: is the write at the name a property of one adapter shape? (Qwen3.5-4B, world 4)

**Status: FROZEN on 8 Dec at 18:33 (section 7), after the dev check and before any scored fit. Sections 1 to 6
stand as drafted (commit 3aedba6) except where section 7 replaces an estimate by a measured figure.**

Worker W4, card 1. Order: the coordinator's message adopting O-49 (`o49/README.md`, row P-4): ranks 8, 64 and
256; a fit confined at training time to the first third of the layers and one confined to the rest; a full
fine-tune of the 2B if it fits. Qwen3.5-4B, world 4, two seeds per cell, the same readings. Cap 8,000
GPU-seconds **[order]**. Runs after P-1b.

## 1. The cells

V-17f's recipe on world 4 in every cell (816 steps, AdamW 2e-4, 20 warm-up steps, clipping at 1, batches of 32 =
16 invented + 16 known-fact statements, the 4B's own known-fact half of V-17f, fit seeds 0 and 1). Only the
shape of the adapter changes:

| cell | adapter | V fits | its own R |
|---|---|---|---|
| r64 | rank 64, every linear map of the 32 layers | **V-17f's two saved fits, not made again** | V-17f's `R_w4_f0` |
| r8 | rank 8, the same maps | 2 | none planned: read against the rank-64 R (see below) |
| r256 | rank 256, the same maps | 2 | none planned: read against the rank-64 R |
| first | rank 64, **layers 0 to 9 only** | 2 | 1 |
| rest | rank 64, **layers 10 to 31 only** | 2 | 1 |

- **The scale stays 2.0 at every rank** (the update is 2.0 x B A; this code has no division by the rank). A
  rank-256 fit then moves faster per step than a rank-8 fit at the same rate. The rate is not retuned: the
  question is whether the recipe's result survives the shape, and the took line says whether a cell learned.
- **A confined fit has no adapter outside its layers, at training and at reading.**
- **Nulls.** The confined cells get their own scrambled fit, since "no write at the name" in a confined fit
  must be read against a null of the same shape. The rank cells are read against V-17f's rank-64 R: the cap
  does not hold four more fits (section 5). That null is not matched in rank and the result says so.
- **Refit rule** (P-1's section 10): a V fit under 0.90 on wording 5 is fitted again once under a new fit seed
  (seed 2 for slot 0, 4 for slot 1), if the cap holds; every fit is counted. A cell with fewer than two V
  fits that took is NOT READABLE, and that is itself a finding about the shape.

**The full fine-tune of the 2B does not fit and is not run.** Its layers hold about 1.8 billion weights; in
single precision the weights, their gradients and AdamW's two moments are four copies, about 29 GB before any
activation, on a 24 GB card. Half-precision AdamW loses steps of this size to rounding, and a fit without
optimiser state would be another recipe. I say this instead of running a substitute; the coordinator can order
one.

## 2. Readings and lines

V-17f's readings per fit (`--lean`): the record reading (A at the name alone), everything but the name, the
control span, the free reply at the name, the fit everywhere, the verdict by position, the thirds. For the
confined cells "the name in each third" is read only where the adapter exists.

Per cell, V-17f's record lines against the cell's null: **WRITTEN AT THE NAME** at 10 points or more on both
fits with intervals above zero; **NOT WRITTEN** under 5 on both; else IN PART; took 0.90 per V fit.

**The test's labels, written now:**

- **Rank.** **HOLDS ACROSS RANKS** if r8 and r256 are both WRITTEN AT THE NAME (r64 is, by V-17f); **ONE
  SHAPE** if r8 and r256 are both NOT WRITTEN; else **PARTLY**, with the cells named. Beside: everything but
  the name per cell (NOTHING LEFT under 3).
- **Confinement.** For `rest`: **WRITES AT THE NAME ANYWAY** (the cell is WRITTEN AT THE NAME against its own
  R), **DOES NOT** (NOT WRITTEN, with a took of 0.90 or more: the fit learned the verdicts another way), or IN
  PART. For `first`: the same three. What each pair means:
  - `first` writes and `rest` does not, both having taken: the write needs the early layers. This is the
    strongest form of "first third".
  - both write: the place is a preference of the unconstrained fit, not a need; "first third" then describes
    V-17f's fits and nothing more.
  - `rest` does not take (under 0.90): the verdict cannot be learned at this rank without the early layers in
    816 steps; no reading of it is made.
- Where `rest` writes, the verdict by position says whether its verdict still runs through the name.

## 3. Dev check (nothing scored)

World 99, 20 steps per cell: memory and step time for rank 8, rank 256 (the batch in two, then four parts; with
gradient checkpointing if four parts do not fit) and the two confined shapes. No dev fit: the recipe's steps
are V-17f's. A cell that does not fit the card in any split is not run and is reported.

## 4. Rival readings

- A cell can differ in how well it learned and not in where it writes: took and the last loss are in the table.
- Rank cells against a rank-64 null: if R's level at the name rises with rank, r256's gain is overstated.
  R's level at ranks 8 and 256 is not measured here.
- One world, two fits per cell, one model.

## 5. Budget

Cap 8,000 GPU-seconds. From V-17f on this model: a fit about 735 s, a fit's readings about 60 s. Eight V fits
and two R fits: 7,350 s; their readings 600 s; the dev check 200 s: about 8,150 s, over the cap before any
refit. So the order of spending is fixed here: `rest` (V_0, V_1, R), `first` (V_0, V_1, R), r8 (V_0, V_1), r256
(V_0, V_1). Before each block the ledger plus its estimate stays at or under 8,000; what the cap does not hold
is not run, and I say which cell has one fit or none. The freeze replaces these figures with measured ones.

## 6. Probabilities, before any fit

| | p |
|---|---|
| `rest` takes the verdicts (both fits at 0.90) | 0.75 |
| `rest`, given it takes: WRITES AT THE NAME ANYWAY / IN PART / DOES NOT | 0.45 / 0.25 / 0.30 |
| `first`: WRITTEN AT THE NAME | 0.80 |
| r8: WRITTEN AT THE NAME | 0.60 |
| r256 takes without a collapse on both fits | 0.70 |
| r256, given it takes: WRITTEN AT THE NAME | 0.75 |
| rank label: HOLDS ACROSS RANKS / PARTLY / ONE SHAPE | 0.42 / 0.50 / 0.08 |
| every planned fit is run inside the cap | 0.35 |

## 7. Freeze (8 Dec, 18:33; no scored fit exists)

**Code** (commits d293de2, 7843b4c and this one): V-17f's code with two switches read from the environment,
`V17_RANK` (the rank; the scale stays 2.0) and `V17_LAYERS` (`lo-hi`: the adapter is switched on in those layers
only, at training and at every reading of that process). After a confined fit `fitb.py` asserts that every B
outside the layers is exactly zero and every B inside is not, and writes both counts in the fit record. Files of
a cell carry its name as a prefix (`rest_V_w4_f0`). `analyse.py` is P-1's (V-17f's plus the refit option and
the table of every fit). `drive4.sh`, `launch4.sh`; `tiny4.sh` ran the chain on the CPU through the real driver
for `first`, `rest` and `r8` (exit 0, self-test 13 of 13).

**Dev check, measured** (world 99, 20 steps, `results/q4/mem4_*.json`; 195 GPU-seconds on the ledger):

| cell | batch of 32 in | seconds per step | peak memory |
|---|---|---|---|
| rest | 2 parts | 1.11 | 15.7 GB |
| first | 2 parts | 0.84 | 17.4 GB |
| r8 | 2 parts | 0.93 | 17.1 GB |
| r256 | 2 parts: out of memory; 4 parts | 1.02 | 21.4 GB |

So `rest`, `first` and `r8` are fitted with the batch in two parts as V-17f's fits were, and r256 in four parts
(the summed gradient of the same 32 rows; said as a difference of that cell). If an r256 fit dies out of memory
it is launched again in eight parts and the lost time is counted. Every cell fits the card; none is dropped for
memory. In the first 20 steps the update's norm per third was zero outside the confined layers, as it must be.

**Budget, measured figures** (V-17f on this model: a fit 716 s, the readings of four adapters and the bare
model 320 s). A fit 720 s (r256: 925 s); a cell's readings 270 s with three adapters, 210 s with two, 150 s
with one.

| block | cost | ledger after |
|---|---|---|
| dev check (done) | 195 | 195 |
| rest: V_0, V_1, R_0, readings | 2,430 | 2,625 |
| first: V_0, V_1, R_0, readings | 2,430 | 5,055 |
| r8: V_0, V_1, readings | 1,650 | 6,705 |
| r256: V_0, readings | 1,075 | 7,780 |

- **The cap holds one r256 fit, not two.** By section 1's rule a cell with fewer than two V fits that took is
  NOT READABLE, so **r256 will carry no label** and the rank label cannot be HOLDS ACROSS RANKS or ONE SHAPE
  on r256's side: I report r8's label, and r256's one fit beside it as one fit (levels and gain over the
  rank-64 R with its interval, from a small script written before that reading, since the analysis needs two V
  fits). A second r256 fit needs about 925 s over the cap; that is the coordinator's to give.
- **A refit** (720 s) is paid from r256's block: with one refit r256 is not run at all; a second refit is not
  run and that cell is NOT READABLE.
- Before each block the ledger plus the block's figure stays at or under 8,000.

**Borrowed, by copy of the reading files** (`drive4.sh end`): the rank cells take V-17f's rank-64 `R_w4_f0`
and `T17_w4_f0` readings and fit records; the confined cells take V-17f's `T17_w4_f0` reading (the ratio to a
written fact is to the unconfined value-loss fit). The readings of a cell are made by the same code and batch
sizes as V-17f's, so the bare model's level is read again in each cell and set beside V-17f's.

**Running.** One unit per fit, guard 1,300 s (r256: 1,600 s); no reading before I have read the took lines; a
turn of the card is 45 minutes at most, so a cell takes two turns. Launch checks: card empty, host load under
8, 16 GB of host memory available, 10 GB of disk free; a wait ends when the unit is no longer active. A cell's
adapters are deleted after its readings and analysis (the disk is under the lab's line), except that I keep
`rest` and `first`'s V adapters until P-4 is reported.

**What stays said:** one world, two fits per cell, one model; the rank cells' null is not matched in rank; the
confined cells' R is one fit; a confined fit changes what the optimiser can use, so a cell that takes less well
differs in learning as well as in place (took and last loss are in each table).


## 8. Addendum of 8 December, 19:34: the cap is 9,000 GPU-seconds (coordinator's ruling, b4853d6)

Written before any scored fit of this test. The coordinator raised the cap from 8,000 to 9,000 so that rank
256 has two fits and a label. Section 7's table then ends: r256, V_0, V_1 and their readings, 2,060 s, ledger
about 8,705. The rank label is read as section 2 wrote it, on r8 and r256 both. The sentence of section 7
"r256 will carry no label" no longer holds, and the one-fit script is not needed. **A refit** (720 s) is paid
from r256's second fit: with one refit r256 has one fit and no label; a second refit is not run. Before each
block the ledger plus the block's figure stays at or under 9,000. Nothing else changes.

## 9. Addendum of 8 December, 20:22: cell `rest` did not take; the coordinator's ruling (`decisions.md`)

Written after the three fits of `rest` and before any reading of this test. What I have seen: the fit
records of `rest` (4e6c906). V_0 took 0.8542 and V_1 0.8047, both under the line of 0.90; R_0 learned its
scrambled verdicts (mean loss of the last 20 steps 0.271, line 0.5). The loss of both V fits was still falling
at step 816 (mean of the last 102 steps 0.24 and 0.30; V-17f's unconfined fit was flat at 0.13 from step 500).

The ruling, four points:

1. **No reading of the two `rest` fits, exploratory or not.** A fit under its line is not read. Their
   adapters and the cell's R adapter are deleted (done before this addendum was committed); the fit records
   with every loss stay.
2. **The refit of section 1 is waived for `rest`** (the coordinator's waiver, not my choice): one refit could
   not make the cell readable. The cell's statement at 816 steps is section 2's third branch, "does not take",
   on two draws, with the loss still falling.
3. **A new cell `rest-long`:** the same confinement (layers 10 to 31), rank 64, the same recipe at **1,632
   steps** (twice the passes; warm-up, rate and batches unchanged), two V fits (fit seeds 0 and 1) and its own
   R fit at the same 1,632 steps. The same took line (0.90), the same readings, the same labels as `rest`:
   **WRITES AT THE NAME ANYWAY**, **DOES NOT**, IN PART, or "does not take" with no reading. It runs after the
   planned cells. No refit: the cap does not hold one (below); a V fit of this cell under its line is reported
   and the cell is then NOT READABLE. The ratio to a written fact stays against V-17f's T at 204 steps.
   What I expect, before any fit of it: both fits take, 0.75; if they take, WRITES AT THE NAME ANYWAY 0.35, IN
   PART 0.25, DOES NOT 0.40. A fit that takes with twice the steps and writes nothing at the name would mean
   the late layers judge the fact from the stated value alone; one that writes at the name would mean the early
   layers are a preference of the unconfined fit and not a need.
   What stays said of it: it differs from every other cell in steps as well as in place, so its size is not
   compared with theirs on equal terms; its null has the same steps.
4. **The cap is 11,000 GPU-seconds.**

**Budget with measured costs** (a fit of 816 steps cost 585 s, not the 720 of section 7): ledger 1,948 after
`rest`; `first` 2,025 (ledger 3,973); r8 1,380 (5,353); r256 about 1,650 to 2,060 (7,003 to 7,413);
`rest-long` three fits of about 1,150 s and readings of 270 s, 3,720 (10,723 to 11,133). So the cap holds
`rest-long` only if r256 costs what the confined fits' speed suggests. Order of `rest-long`: V_0, V_1, R_0,
readings; before each block the ledger plus its figure stays at or under 11,000, and a block the cap does not
hold is not run and I tell the coordinator. A fit of 1,632 steps is one unit with a guard of 1,800 s; two of
them do not fit one turn of the card with a third, so the cell takes three turns.

## 10. Addendum of 8 December, 22:51: cell r256 did not learn; the coordinator's ruling (`decisions.md`)

Written after the two fits of r256 and before any reading of `rest-long`. What I have seen since addendum 9:
the fits, readings and analysis of `first` and r8, and the fit records of r256. Both r256 fits ended at a
constant answer (took 0.5000 and 0.4939, mean loss of the last 20 steps 0.694); V_0 had fallen to a mean loss of
0.507 over steps 306 to 408 and went back to 0.693, V_1 never left 0.70. Their adapters are deleted; no reading
of them exists.

1. **The refit of section 1 is waived for r256** (the coordinator's waiver): with both fits under the line one
   refit cannot make the cell readable. r256 is NOT READABLE on two draws, and the rank label is PARTLY by
   section 2 as written (r8 and r64 named as WRITTEN AT THE NAME if their lines say so, r256 as not learning
   under this recipe).
2. **The cap is 12,000 GPU-seconds.** Ledger 8,100 after r256 (its fits cost 1,090 s each). `rest-long` runs
   whole as addendum 9 wrote it: V_0, V_1, its own R_0, readings; about 3,720 s, ledger near 11,820.
3. r256 at a smaller scale is not run.
