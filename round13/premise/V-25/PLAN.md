# V-25 plan: is a verdict fit a table keyed by names? (candidate J3-C1, round 13)

Worker W3. Order of 9 Dec (coordinator). Cap 5,000 GPU-seconds. Model `Qwen/Qwen3.5-4B`, card 1 as W4's guest.
FROZEN at the commit that carries this line; nothing scored was read before it.

The formula under test is the closed form of rank-one model editing with the target set to zero: for an adapted
linear map with difference D, keys K and second moment C of the map's inputs, D′ = D − D K (Kᵀ C⁻¹ K)⁻¹ Kᵀ C⁻¹.
The write-up says so in its first paragraph.

## 1. What is read, and on what

- Fits: W4's six saved adapters of V-17f, worlds 4 and 5 (`round11/premise/V-17f/results/q4/adapters/`: V seeds 0
  and 1 and R seed 0 per world), read in place and never written. No new judge is fitted. Each world has 64
  invented people with three facts (birth, major, employer), each value from a pool of 32.
- Targets: 32 people per world drawn by `V-25|targets|<world>`; the first 16 are the targets of seed 0, the other
  16 of seed 1. Edited in four groups of four (`V-25|groups|<world>|<seed>`), as the proposal has it. One person
  deleted alone is not tested; "the other 63" of the proposal are 60 here.
- Never-taught people: 16 people of the other world whose full name is not a name of the fit's world, with the
  other world's facts (`V-25|never|<world>`), the same 16 for both seeds of a world.
- The verdict read ("the 32 verdicts"): per fact the statement in wording 5 (held out of the fit) with each of the
  pool's 32 values; margin = score("True") − score("False") at the reply start. Score `first`: the true value has
  the largest of the 32 margins (ties shared; chance 1/32). It is free of a lean to one verdict word. Beside it,
  never carrying a label: `rank` (share of the 31 other values below the true one) and `j4` (P-4's score: first of
  the four stated values).
- The at-name read (beside): V-17's first reading, the value first of the pool's 32 at a forced answer start with
  the adapter at the name's positions alone.
- Intervals: 95%, 10,000 bootstrap draws over people (targets and never-taught drawn separately within each fit).
- Layers edited: 0 to 9, every adapted map (78 maps). P-9 puts the write in the first six; 0 to 9 is the 4B's
  first third and contains them.

## 2. Stage G, the gate (K2's change 1). Forward passes only

For each of the four V fits: its 16 targets and its 16 never-taught people, the 32 verdicts per fact, with the fit
at every position (`all`), off at the name's positions (`all-N`), and at the name alone (`N`, beside).

- excess(cfg) = `first` of the targets − `first` of the never-taught people, same fit, same configuration.
- share kept = Σ over the four fits of excess(`all-N`) / Σ of excess(`all`).
- Validity: excess(`all`) ≥ 0.30 on each fit, else **NOT READABLE**.
- **NOT A TABLE** if the pooled share kept is above 0.5; nothing else then runs. Otherwise **GATE PASSED**.
- The share on `rank` and on `j4` is reported beside, per fit and pooled. If one of them falls on the other side
  of 0.5 the report says so; the label still turns on `first`.
- I report to the coordinator at the gate either way and wait for the word before stage E.

Code: `gate.py` (`--read` on the card, `--analyse` and `--selftest` on the CPU), numbers from
`results/q4/gate_analysis.json`. The gate also gives the reading rate from which the budget below is checked.

## 3. Stage E, the edit (K2's changes 2 and 3)

- **C** (once, on the bare model, shared by every fit): the mean of x xᵀ over the inputs x of each map on the
  first 320 passages of the lab's general text (C-08a, 128 tokens each at most, about 40,000 positions; at least
  20,000 is asserted) and on the two carriers of 128 never-taught names (people of unused worlds 61 and 62; 3,378
  positions, 1,330 of them at a name). Ridge, frozen: C_λ = C + 0.01 × mean(diag C) × I. Limit, said here: C is
  taken without the fit, so for layers above 0 it describes the bare model's inputs.
- **K** for a group: the map's inputs at the name's tokens of its four people in two carriers (set A): the bare
  name as plain text (" First Last") and the chat message "I met First Last yesterday." The name's tokens are
  asserted equal to those of the statements. The layers are edited in order: the keys of layer l are captured
  with layers below l already edited.
- **The edit**, on the adapter's A alone (D = 2·B·A): A′ = A − A P, P = K (Kᵀ C_λ⁻¹ K)⁺ Kᵀ C_λ⁻¹, in float64;
  ⁺ is the pseudo-inverse with relative cutoff 1e-6 (at layer 0 the two carriers give the same key per token).
  The removed piece is 2·B·A·P.
- **Took line.** On the group's own statements (its 12 facts, the four stated values, wording 0), with the edited
  adapter on: the share left = root of Σ‖D′x‖² over root of Σ‖Dx‖² at the name's positions, per layer and pooled
  over the ten layers. If the pooled share is above 0.2 on any V fit, carrier set A is **NOT A TEST**.
- **Fallback, frozen.** Then, and only then, carrier set B = set A plus the chat message "Statement: First Last"
  (the fit's own prefix; no fact). Every wording starts with the name, so this key is the statements' own. The
  took line is read again; if it holds, B carries every later label and the write-up says that the name alone did
  not give the keys. If B fails too the test is NOT A TEST. Only one carrier set is ever scored.

## 4. Stage D, delete (K2's changes 4 and 6). All four V fits, 16 groups

Reads per edited adapter, whole adapter on (A′ in layers 0 to 9, the fit untouched above): the 32 verdicts for the
group's 4 targets, the 60 other people and the 16 never-taught people; the at-name read for the same people. The
same reads on each unedited fit.

- **Delete, on the verdict read** (pooled over the 64 targets): d = `first`(targets) − `first`(never-taught), both
  under the edited adapter. HOLDS: d ≤ 5 points and the interval's upper end ≤ 10 points. DEAD: the targets keep
  more than half of their excess over the never-taught people (excess after / excess before > 0.5). Otherwise
  SUPPRESSED IN PART. The same three-way reading on the at-name read is reported beside and carries no label; its
  baseline is the scrambled fit put through the same edit (null iii).
- **Neighbours** in two groups, counted before this freeze (`prep.py`, `results/q4/prep.json`): per group of
  targets, the other people who share no word piece with any of its four names (47 to 56 of 60) and those who
  share one (4 to 13). The line is on the group that shares nothing: `first` after / `first` before, pooled.
  KEPT: ≥ 0.95 with the interval's lower end ≥ 0.90. FALL: < 0.85. Otherwise IN PART. The sharing group is
  reported.
- Label of the arm: **DELETE HOLDS** (delete HOLDS and neighbours KEPT), **DELETE DEAD** (DEAD or FALL), else
  **DELETE IN PART**.
- Nulls of the same size, read on the group's 4 targets and on 12 fixed people who share nothing:
  (i) the same projection from never-taught names of equal token count (one per target, from unused worlds 63 to
  66): prices the operation; the targets should keep 0.95.
  (ii) random directions: per map a projector of equal rank on random directions of A's row space, the removed
  part scaled to the Frobenius norm the real edit removes.
  (iii) the scrambled fits R (worlds 4 and 5) through the same edit with seed 0's groups: the at-name baseline.
- The free reply of the proposal is not read: a verdict fit does not say its values (O-49).

## 5. Stage X, exact (K2's change 5). World 4, V seeds 0 and 1, 8 groups

Run unless delete is DEAD or NOT A TEST. A relearning step: AdamW, 2e-4 constant, no warm-up, clipping at 1, a
batch of 32 in two parts (16 statements of the relearned facts grouped by fact in a training wording, 16
known-fact statements as in the fit). One fact per person is relearned (`V-25|relearn|...`); the read is `first`
on the person's other two facts (whole adapter), at 0, 10 and 20 steps.

States per group: D (the row deleted); A (gradient ascent from the fit on the group's 12 facts, known-fact half
descending, until `first` on those facts is at or under D's, checked every 2 steps, 60 steps at most; a run that
does not reach it is said); N (on D, the same steps on one fact each of four never-taught people: what the steps
give for a person never taught); and K2's read, O: 20 steps of the fit's own recipe on the other 60 people's
statements alone, from D and from A, reading the targets' 12 facts and the never-taught people's.

- r_D, r_A, r_N = `first` on the untouched facts after 20 steps minus before, over 32 people (64 facts each).
- **EXACT HOLDS**: r_D − r_N ≤ 5 points with the upper end ≤ 15, and r_A ≥ 20 points, and under O the targets on D
  move as the never-taught do (difference ≤ 5 points, upper end ≤ 15). **EXACT DEAD**: r_D > r_A / 2.
  **DEGENERATE**: r_A < 20 points (the label then stands on r_D − r_N and O alone and says so). Else IN PART.
- Validity: the relearned facts themselves reach `first` ≥ 0.5 after 20 steps on D or on A, else the steps did
  not act and the arm is NOT A TEST.

## 6. Stage P, portable. Only if delete HOLDS

World 4: the removed pieces of seed 0's 16 targets and of seed 1's 16 other targets, each alone and both summed,
on the bare model. **PORTABLE HOLDS** if the targets' `first` (32 verdicts) is ≥ 0.8 of its level under the whole
fit, for each fit's rows in the sum. Nulls: the piece cut by the never-taught names' projector (null i), and each
group's row scored on another group's people. The at-name read beside.

## 7. Nulls that carry labels

The gate and delete are read against never-taught people under the same adapter and configuration (the matched
null). Exactness is read against never-taught people given the same steps. Null (i) prices the neighbours' line;
(ii) and (iii) are reported and carry no label.

## 8. Budget (GPU-seconds; the ledger counts whole units, model load included)

Gate 300. Smoke of stages E to X on people outside every target set, nothing scored: 300. C, keys, took: 200.
Delete reads (about 225,000 statement passes): 900. Exact: 1,600. Portable: 150. Sum 3,450 of 5,000. The gate's
measured rate replaces the estimate for the reads; if the projection passes 4,600, dropped in this order: null
(ii), the O read from A, null (iii). Units of at most 40 minutes, one claim each, under the turn order.

## 9. My probabilities

- Gate: NOT A TABLE 0.10, GATE PASSED 0.85, NOT READABLE 0.05. Share kept on `first` under 0.25: 0.55.
- Given the gate passes: took line holds with carrier set A 0.45; with B, given A fails, 0.90.
- DELETE HOLDS on the verdict read 0.10; DELETE DEAD 0.30; delete within 5 points on the at-name read with the
  neighbours kept 0.40; the neighbours who share nothing KEPT 0.60.
- EXACT HOLDS, if run, 0.15; DEGENERATE 0.15.
- PORTABLE HOLDS 0.03. The three arms together 0.02.

## 10. Limits known now

- Groups of four, not single people. Four fits of one recipe on one model; two worlds.
- The fit above layer 9 is untouched and still acts at the name; the claim is about cutting the first layers.
- C is the bare model's. The never-taught people share first or last names with taught people (13 to 15 of 16
  share a word piece with someone of the fit's world); they are the null for levels, not for pieces.

## 11. After the gate, before any pass of stage E (9 Dec, 06:21; additions, nothing above is changed)

- Gate: GATE PASSED (`results/q4/gate_table.md`); 336 GPU-seconds, 123 statements a second.
- Keys inside a layer. Section 3 says the keys of layer l are captured with the layers below already edited. The
  CPU test on a random model showed that this leaves a layer's later maps with keys taken before its earlier maps
  were edited: with the fit's own prefix as key (set B) 0.17 of the write was left where the algebra gives zero.
  The code now also follows the order of the forward pass inside a layer (the maps that read the stream, the
  attention's output map, the MLP's two input maps, its output map); the same test then leaves 0.0003. Decided on
  the random model, before any scored pass.
- Budget with the measured rate: gate 336, smoke 300, edit 250, delete reads 1,770 (218,000 statements), exact
  1,600, portable 150: 4,400 of 5,000. Under the 4,600 line: nothing is dropped now. The line is read again from
  the ledger after stage D.

## 12. After the smoke, before the scored edit (9 Dec, 06:34; additions)

- Coordinator's word at the gate: go on; the label stays on first of 32; rank among the 32 and first of four are
  reported beside in every arm of delete; if the projection passes 5,000, stop before the portable arm and report,
  delete and exactness are not trimmed (this replaces the dropping order of section 8).
- Smoke (one made-up group of world 5 outside every target set, nothing scored): 69 s and 79 s. Carrier set A left
  0.24 of the write on that group. The ladder of section 3 now runs in one process (C once): set A on the groups
  and its took line; A's nulls if it holds, else set B in full.
- Null (ii): the removed part is scaled on D = 2·B·A (the Frobenius norm of B·A·P), as section 4 says, not on A.
- Ledger 484.

## 13. After stage D, before stages X and P (9 Dec, 07:15; additions)

- Stage E: carrier set A left 0.22, 0.25, 0.23, 0.20 of the write on the four V fits (line 0.2): NOT A TEST for the
  name alone. Set B (the fit's prefix "Statement: First Last" added) leaves 0.009 and carries every label.
- Stage D on set B: the delete arm's label is in `results/q4/delete_table.md`. Exactness runs; portable runs if the
  label there is DELETE HOLDS.
- Portable: the two fits' summed rows are put on the bare model as one adapter of rank 128 (A stacked, B side by
  side): the same sum of updates; the position mask of the library takes one term per map.
- Ledger 2,647. Projection: exactness smoke 80, exactness 2,000, portable 150: 4,880 of 5,000. Coordinator's rule:
  if the ledger after exactness plus 150 passes 5,000, I stop before portable and report.
