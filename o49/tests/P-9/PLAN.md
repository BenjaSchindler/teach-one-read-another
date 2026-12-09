# P-9: where the update sits and what form the write has (Qwen3.5-4B, saved adapters)

**Status: FROZEN on 8 Dec at 16:54 (section 8), before any adapter was read for this test and before the T fit.
Sections 1 to 7 stand as drafted (commits b7ec7da, 83920c4, 3c30066); nothing in them is changed by the freeze.**

Worker W4, card 1. Order: the coordinator's addition after K1's third look (`o49/checks/K1-third-look.md`,
`o49/README.md` row P-9) and its extension by council 1, ruling C4 (`o49/reviews/council-1/COUNCIL.md`). Cap
4,000 GPU-seconds **[order]**. Reported with P-4.

## 1. What is read

The six saved adapters of V-17f on `Qwen/Qwen3.5-4B`: `V_w4_f0`, `V_w4_f1`, `R_w4_f0`, `V_w5_f0`, `V_w5_f1`,
`R_w5_f0` (rank 64, one R fit per world). They are read and never changed; W2 reads the same files for P-10.
**One new fit [order]:** the value-loss fit T of world 4 under the V-17 recipe (204 steps, batches of 16, fit
seed 0), since V-17f's T adapters were deleted. It is one fit, so everything said of T rests on one draw.
Code: V-17f's folder copied, readings added; V-17f's files are not edited.

What I have already seen, said here: V-17f's table of update norms per third of the layers for V and R, and
P-1's exploratory look on granite (the scrambled fit's update sits as early as the verdict fit's; T's is even
over the thirds). I have not seen any per-layer profile, any reading of T by thirds, or any reading below on the
4B.

## 2. Part 1, no card: the update's size per layer and per kind of map

For each adapter, the squared Frobenius norm of scale x B A per map, summed per layer and per kind of map
(attention maps, MLP maps, and each map name). Reported: the share of the squared norm per third of the layers
(0 to 9, 10 to 20, 21 to 31), per layer, and the share in the MLP maps.

**The question [order]:** arXiv 2610.34756 reports LoRA effects in early layers whatever the task. Do R and T
have V's profile?

- **SAME PROFILE (R)** if R's first-third share is within 0.05 of the mean of its world's V fits, in both
  worlds; **DIFFERENT (R)** if it is 0.10 or more away in both; else **CLOSE**. The same three for T against
  world 4's V fits (one fit).
- Beside, no label: the correlation over the 32 layers of each pair's per-layer shares.

What each outcome means: if R has V's profile, the size of the update per layer cannot be what puts the write in
the first third; the readings by layer (part 3) then carry that claim alone. If V is earlier than R and T, the
update's place agrees with the reading's.

## 3. Part 2, C4: positions and layers (readings on the card)

All readings are V-17f's A (the taught value first of 32 at the forced answer start), over the 64 people of a
world with 10,000 bootstrap draws, V over the world's R. Lines as in V-17f where a label exists.

| # | reading | what it answers |
|---|---|---|
| a | the adapter on everywhere **except the name and except the last position** | "nothing left" without the answer position's own contribution |
| b | the adapter on at the **last position alone** | what the answer position adds |
| c | the adapter on at the **attribute's tokens alone** (the words of the question that differ between attributes, found by comparing a person's three prompts) | is anything written at the relation |
| d | the verdict reading J4 with the adapter **off at the value's tokens** (V-17f read it; reported here with the others) and on at the value's tokens alone | where the verdict is computed |
| e | the name in the **last two thirds together** (layers 10 to 31) | the complement of "first third" |
| f | **cumulative splits** at the name: the first k layers, k = 2, 4, 6, 8, 10, 13, 16, 21, 26, 32; and from layer k on, for the same k | a curve in place of thirds |
| g | e and f and the thirds **for T** | is "first third" special to the verdict loss |
| h | the record reading and reading 2 at **multiples 0.25, 0.5, 0.75, 1 and 2 of the update** for V and R | do the numbers sit on a slope of the instrument |

My reading of the order's "scales 0.5, 0.75 and 1 of the update beside 2.0": multiples of the trained update,
with 1 the reading as trained. I add 0.25. If the coordinator meant the LoRA scale itself, multiples 0.25, 0.375
and 0.5 give it, and 0.25 and 0.5 are in the list.

**Lines written now:**

- **Layers (f, g).** k50(X) = the smallest k of the list at which the first k layers alone give half of X's
  gain at the name with every layer. **EARLY FOR BOTH** if k50(V) and k50(T) are both at or under 10;
  **EARLIER FOR THE VERDICT FIT** if k50(V) is at or under 10 and k50(T) is 13 or more; **NOT EARLY** if k50(V)
  is 13 or more on two or more of the four V fits. The article may say "first third" of the verdict fit as a
  contrast with a value fit only under the second label.
- **The instrument's null for late layers (e).** The reviewers' point: a null for the last third alone is close
  to guaranteed if a late write at the name cannot reach the answer position. Reading e and the "from layer k
  on" curve are reported with T beside V: if T, which does write the value, also reads nothing from layer 10
  on at the name, the late null says nothing about V and the result says so.
- **Slope (h).** For each V fit, the gain over R at multiples 0.5 and 2 against 1. **FLAT NEAR 1** if both are
  within 5 points of the gain at 1; **ON A SLOPE** if either differs by 10 or more; else BETWEEN. R's own level
  at each multiple is in the table.
- a, b, c, d: V-17f's lines for a rest reading (under 3 points over R on every fit: NOTHING; 5 or more on any:
  SOMETHING; else MIXED).

## 4. Part 3, the one-vector test (arXiv 2507.08218) [order]

That paper finds that a LoRA fit doing out-of-context reasoning adds one constant vector at the code name's
tokens. Here, per adapter (V, R, T), with the adapter on at the name's tokens alone:

1. **The difference.** d(fact, l) = the stream with the adapter minus the bare stream at the output of layer l,
   for l = 4, 9 (the end of the first third), 15, at the last token of each occurrence of the name (the forced
   prompt holds the name twice: in the question, N1, and in the forced start of the reply, N2). One pass per
   prompt with the adapter and one without: 192 prompts per world (64 people, three questions each).
2. **Its rank.** Over the 192 differences of a world at l = 9 at N1: the share of the summed squared size that
   the mean vector carries (S_mean), and after removing the mean, the number of directions that carry 0.90 of
   the rest (singular values). **ONE VECTOR** if S_mean is 0.80 or more; **MANY** if S_mean is 0.50 or less; else
   BETWEEN. Reported for V, R and T, for N2 and per attribute beside; the label is V's (four fits, the worst
   case).
3. **Adding it back to the bare model** at the output of layer 9, no adapter anywhere, read as A (and as the free
   reply for the first, second and fourth):
   - each fact's own difference at the last token of each occurrence of the name (`own-last`);
   - the own differences at every token of the name (`own-name`);
   - the own difference at the question's occurrence alone;
   - the world's mean difference for everyone (`mean-last`, the constant vector), and the mean of the fact's
     attribute;
   - another person's difference for the same attribute (the next person of the world), scored on this
     person's value and on the donor's;
   - the own difference kept only in the top k directions of the world's differences, k = 1, 4, 16, 64.
   **CARRIED BY THE VECTOR** if `own-name` gives two thirds or more of the gain of the reading "name, first
   third alone" over R on every V fit; **A CONSTANT VECTOR** if `mean-last` gives two thirds or more;
   **PER PERSON** if `own-name` does and `mean-last` gives one third or less. The gains are over the same
   patch made with the world's R fit. The donor's difference must raise the donor's value above this person's,
   or the patch is not read as carrying a person's value.
   **The check of the patch code** (not a finding): the own difference added at every position at layer 9 is
   the stream of the reading "name, first third alone" and must give its scores up to rounding. (The draft said
   this of the name's tokens alone; that was wrong: in the first third the later positions already read the
   name, so their streams differ too. Corrected before any read.)

## 4b. How each label is taken over several fits (written with the analysis code, before any read)

- A gain is V (or T) minus the world's R fit under the same reading; world 5 has no T.
- Rest readings (a, b, c): NOTHING if every one of the four V fits is under 3 points; SOMETHING if any is at 5
  or more; else MIXED.
- Layers: k50 per fit from the point values. EARLY FOR BOTH and EARLIER FOR THE VERDICT FIT need k50 at or
  under 10 on all four V fits; NOT EARLY is two or more V fits at 13 or more; anything else is MIXED.
- Slope: a label per V fit; the test's label is ON A SLOPE if any fit is, FLAT NEAR 1 if all are, else BETWEEN.
- One vector: ONE VECTOR needs S_mean at 0.80 or more on all four V fits, MANY 0.50 or less on all four.
- Adding back: each share is the patched gain over R divided by the gain of "name, first third alone" over R;
  a label needs its line on all four V fits. If `own-name` is under two thirds on some fit the label is NOT
  CARRIED BY THE VECTOR AT THE NAME: the later positions' own first-third streams are then part of the write.
- The verdict reading (d) is J4 as in V-17f (the true value has the largest margin of the four stated), per
  configuration, for V and R; no new label.

## 5. Rival readings

- One R fit per world on the 4B: R's level has no spread between fits here.
- T is one fit of one world.
- A reading with a scaled update is not a fit.
- The attribute's tokens differ in number between attributes; reading c is given per attribute as well.

## 6. Budget

Cap 4,000 GPU-seconds **[order]**. Expected from V-17f on this model: T's fit 60 s; a forced read of 192 items
about 3 s per configuration; the free reply about 40 s per configuration. Part 2: about 60 configurations per
adapter over seven adapters, 1,300 s; part 3: 600 s; loads 300 s. Total about 2,300. If the cap is short, the
order of dropping is: free replies of part 3, multiples 0.25 and 0.75, the "from layer k on" curve for R.

## 7. Probabilities, before any read

| | p |
|---|---|
| R: SAME PROFILE / CLOSE / DIFFERENT | 0.40 / 0.40 / 0.20 |
| T: SAME PROFILE / CLOSE / DIFFERENT | 0.20 / 0.30 / 0.50 |
| layers: EARLY FOR BOTH / EARLIER FOR THE VERDICT FIT / NOT EARLY | 0.50 / 0.42 / 0.08 |
| T reads nothing at the name from layer 10 on (under 5 points) | 0.55 |
| a: NOTHING | 0.80 |
| c (attribute tokens): NOTHING | 0.75 |
| slope: FLAT NEAR 1 / BETWEEN / ON A SLOPE | 0.25 / 0.40 / 0.35 |
| the write: ONE VECTOR / BETWEEN / MANY | 0.10 / 0.35 / 0.55 |
| adding back: PER PERSON | 0.60 |

## 8. Freeze (8 Dec, 16:54)

Nothing has been read: no file exists under `results/q4/`. The code is the committed one plus this commit's
changes, none of which touches a reading: `drive9.sh` and `launch9.sh` (the blocks below), and `norm9.py`'s
`main` taking its file list as an argument so that it could be run on random four-layer adapters (P-4's CPU test
files; it ran, exit 0). `tiny9.sh` passed on the reading and analysis code as committed in 3c30066.

- **Blocks, each one unit on card 1 inside a turn of 45 minutes at most:** `fitT` (limit 400 s), `read4` (V_0,
  V_1, R_0, T17_0 of world 4; limit 1,800 s), `read5` (V_0, V_1, R_0 of world 5; limit 1,500 s). Then `norm` and
  `end` with no card. They are run between P-4's blocks, in that order; nothing of P-4 is read by this test.
- **T's line.** The new T fit counts if the mean loss of its last 20 steps is under 0.5 (V-17f's T of the same
  world, seed and order ended at 0.1107; a fit that did not learn stays near its start, above 5). Under the
  line: one refit under fit seed 1, said in the result; under it again: T's rows are NOT READABLE and I say so.
- **The patch check** (section 4) is a validity line: if the own difference at every position at layer 9 does
  not give "name, first third alone" back (the two records within 2 points of each other for every V fit), part
  3's labels are not read and I report before anything else of part 3.
- **Ledger.** `read9.py` writes its ledger entry at its end and each adapter's file when that adapter is done.
  A block cut by its limit is entered by hand with its whole wall time, and an adapter's finished file is kept.
- **If the cap is short** the order of dropping of section 6 holds, by `--nofree` first.
- **What stays said:** T is one fit of one world; R is one fit per world; every reading is on the 4B's
  first-token score; the layer splits read the update switched off outside a range of layers at the name, which
  is a reading of the fitted model and not a fit confined to those layers (that is P-4's `first` and `rest`).
