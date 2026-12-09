# P-9b: P-9's readings on Qwen3.5-2B (saved adapters, no fit)

Worker W1, 9 December 2026. Order of the coordinator (9 December, with P-6's ruling; top entry of `decisions.md`). Cap: 2,000 GPU-seconds **[order]**. No fit **[order]**.
Parts marked **[order]** are the order's items; parts marked **[P-9]** are W4's frozen text or code (`o49/tests/P-9`, result 3e9a099), taken over unchanged; the rest is mine.

**Status: FROZEN with this commit, before any reading of this test.** No file exists under `results/q2/`. There is no dev stage: the dev adapters of P-6 are deleted, so the code was tested on the CPU only (section 9).

The method (a low-rank fit read through a mask over positions) comes from arXiv 2506.20746 (https://arxiv.org/abs/2506.20746); the one-vector test follows arXiv 2507.08218 (https://arxiv.org/abs/2507.08218), as in P-9.

## 1. The question

P-9 found on Qwen3.5-4B that the verdict fit's write is made by the adapter's first six layers at the name's tokens and nowhere else, and that it is a different vector per person which, added to the bare model at the name, returns about nine tenths of the gain. **[order]** "That is the article's sharpest statement and it stands on one model." This test repeats it on Qwen3.5-2B (24 layers).

## 2. What is read

The eight adapters of P-6 on `Qwen/Qwen3.5-2B` (`o49/tests/P-6/results/q2/adapters`, read only): per world 4 and 5, `V_0`, `V_1` (verdict fits), `R_0` (scrambled verdicts), `T17_0` (value-loss fit, 204 steps). Rank 64, scale 2.

**Fixed here [order: "the 2B's own layer count; fix the k grid and the thirds in the plan"]:**

| | 4B (P-9) | 2B (this test) |
|---|---|---|
| layers | 32 | 24 |
| thirds | 0 to 9, 10 to 20, 21 to 31 | 0 to 7, 8 to 15, 16 to 23 |
| k grid (first k layers; from layer k on) | 2, 4, 6, 8, 10, 13, 16, 21, 26, 32 | 2, 4, 6, 8, 10, 13, 16, 20, 24 |
| layer of the adding-back test | the output of layer 9 (the last of the first third) | the output of layer 7 (the last of the first third) |
| layers of the difference (rank figures) | 4, 9, 15 | 3, 7, 11 |

The 2B's grid keeps P-9's points 2 to 16 in absolute layers, so both a reading in layers and a reading in shares of the depth can be made, and holds the ends of the 2B's thirds (8, 16).

## 3. Readings **[P-9, by `read9.py`]**

All are P-9's reading A (the taught value first of 32 at the forced answer start) over the 192 facts of a world, the adapter switched on by position and by layer.

- **By layer, at the name [order]:** the first k layers; from layer k on; each third; the last two thirds together.
- **Positions [order]:** (a) everything but the name and the last position; (b) the last position alone; (c) the question's words but the name (and those after the name). Beside, as P-9 stored them: everywhere, the name, each occurrence of the name, everything but the name, everything but the last position.
- **Adding back [order]:** the difference "adapter on at the name minus bare" at the output of layer 7, added to the bare model with no adapter: the fact's own difference at every token of the name (`own-name`), at the last token of each occurrence (`own-last`), at the question's occurrence alone; the world's mean difference (`mean-last`) and the attribute's mean; another person's difference for the same attribute (the next person), scored on this person's value and on the donor's; the own difference kept in its top 1, 4, 16, 64 directions. The free reply for none, the adapter at the name, `own-last`, `mean-last`, `own-name`. The rank figures of the difference (share of the mean direction; directions for 0.90 of the rest) come from the same pass.
- **Norm share per third [order], no card (`norm9.py`):** the squared norm of the update per layer, per third and per kind of map.

**Left out [order]:** the size sweep (multiples of the update) and the verdict rows (J4). Flag `--lean9`.

## 4. Labels and lines **[P-9, unchanged]**

A gain is V (or T) minus the world's R under the same reading. 95% intervals, 10,000 bootstrap draws over the 64 people.

- **Rest readings a, b, c:** NOTHING if every one of the four V fits is under 3 points; SOMETHING if any is at 5 or more; else MIXED.
- **Layers.** k50(X) = the smallest k of the grid at which the first k layers alone give half of X's gain at the name with every layer. EARLY FOR BOTH: k50 at or under the end of the first third on all four V fits and on both T fits. EARLIER FOR THE VERDICT FIT: that for V, and k50(T) at the next grid point or later on both T fits. NOT EARLY: two or more V fits at the next grid point or later. Else MIXED.
  **My port of the two numbers:** P-9 wrote "at or under 10" and "13 or more" on the 4B, which are the end of its first third and its next grid point. On the 2B these are **8** and **10**. The per-fit k50 values are reported, so the lines in P-9's absolute layers (10 and 13) can be read off beside; if the two readings give different labels, the first line of the result says so.
- **The late-layer null:** the last two thirds for V with T beside (P-9: if T, which does write the value, also reads nothing there, the late null says nothing about V).
- **One vector:** the share of the summed squared size of the 192 differences that the mean vector carries, at layer 7 at the question's occurrence of the name. ONE VECTOR at 0.80 or more on all four V fits; MANY at 0.50 or less on all four; else BETWEEN.
- **Adding back.** Each share is the patched gain over the same patch made with the world's R, divided by the gain of "name, first third alone" over R. A CONSTANT VECTOR if `mean-last` gives two thirds or more on all four V fits; PER PERSON if `own-name` gives two thirds or more and `mean-last` one third or less on all four; CARRIED BY THE VECTOR if `own-name` gives two thirds or more on all four; else NOT CARRIED BY THE VECTOR AT THE NAME. The donor's difference must raise the donor's value above this person's, or the patch is not read as carrying a person's value.
- **Norms:** R against the mean of its world's V fits, first-third share: SAME PROFILE within 0.05 in both worlds; DIFFERENT 0.10 or more away in both; else CLOSE. The same for T (two fits here, by R's rule; P-9 had one T fit).

**Beside, no label (mine, fixed now):** per fit, the share of the gain at the name given by the first k layers for each k; and the smallest k of the grid from which the fit at the name reads under 3 points on every V fit, at that k and every later one (P-9's sentence "the first six layers" corresponds to 6 here).

## 5. Validity lines

- **The patch check [P-9]:** the own difference added at every position at layer 7 must give "name, first third alone" back within 2 points for every V fit. Otherwise the adding-back labels are not read, and I report that before anything else of that part.
- **P-6's readings come back (mine):** the gain at the name alone must be within 2 points of P-6's on each V fit (22.1, 20.0, 18.2, 13.3), and everything but the name within 2 points (0.3, 1.3, 0.3, 2.6). Otherwise I stop and report.
- **A small denominator (mine):** if the reference "name, first third alone" is under 5 points over R on a V fit, that fit's shares rest on a degenerate comparison and the first line of the result says so.
- Took is P-6's (98.7 to 99.6 on the four V fits); nothing is refitted.

## 6. Nulls

The world's scrambled fit R_0 under the same reading or the same patch, for every gain. The bare model for the free reply. For the layer statements, T beside V (the instrument's null for late layers).

## 7. What each outcome would mean

- **EARLY FOR BOTH, nothing from an early k on for V, PER PERSON, rest readings NOTHING:** the 4B's statement holds on a second model of the family. The article may say it of two models; the layer count is each model's own (the first 6 of 32, the first k of 24).
- **The write on the 2B ends later or earlier in share of depth:** the statement "the first six layers" is the 4B's; the article gives each model's own figure and no common rule.
- **NOT CARRIED BY THE VECTOR AT THE NAME on the 2B:** the per-person vector is not enough here; the later positions' own early streams are part of the write, and the one-vector sentence stays the 4B's.
- **A rest reading SOMETHING:** "nowhere else" does not hold on the 2B.
- **A failed validity line:** no label of that part.

## 8. What I have seen, and limits

- **Seen:** P-9's whole result on the 4B. From P-6, on these same eight adapters: the gain at the name alone, everything but the name, the control span, the fit everywhere, and the three thirds at the name (mean gain 19.2 from the first third alone, -0.3 and 0.1 from the second and third). So "V reads in the first third and not after" is known to me for the 2B. On P-6's dev fits (deleted): the update's norm per third (first-third share near 0.6 for the verdict fit, near 0.3 for the value-loss fit). **Not seen:** any finer layer split, any reading of T by layer, the positions a, b, c, anything of the adding-back test or the rank figures on the 2B.
- One R and one T per world; two worlds; one family.
- The layer splits read a fitted adapter switched off outside a range of layers; that is not a fit confined to those layers (P-4 has those on the 4B).
- The 2B's verdict gains are smaller than the 4B's (13 to 22 points against 26 to 29), so shares of the gain are noisier here; w5:V_1 is the weakest fit.
- First-token scores over 32 candidates, rank 64.

## 9. Code

W4's `read9.py`, `analyse9.py`, `norm9.py`, `result9.py` copied at 3e9a099; W4's folder is not edited. The library files are P-6's (the ones that fitted and read these adapters; `b17.py`, `readb.py`, `world.py` are byte-identical to P-9's). Every change is named in each file's first lines:

- `read9.py`: the adapters' folder; the k grid and the layers of the difference of section 2; `--lean9`.
- `analyse9.py`: `--t` takes both worlds; the two layer lines are computed as the end of the first third and the next grid point (10 and 13 on the 4B, 8 and 10 here); the slope block is skipped; two keys renamed; the two unlabelled lists of section 4.
- `norm9.py`: P-6's eight files, 24 layers and their thirds, T's label over two worlds.

CPU test through the real scripts on random four-layer models (`sh tiny9.sh a`: eight tiny fits, `read9.py` on both worlds, then `analyse9.py` and `norm9.py`): status 0 after one fix to my own added list (a division by a zero gain in the tiny world). In the tiny world the patch check gives the reference back exactly (difference 0.0). No reading on the card has been made.

## 10. Budget and blocks

| block | what | GPU-seconds (estimate from P-9's 127 s per adapter on the 4B) |
|---|---|---|
| `read4` | world 4: V_0, V_1, R_0, T17_0 | 400 |
| `read5` | world 5: the same four | 400 |
| `norm`, `end` | no card | 0 |
| total | | about 800 of 2,000 |

Each block is one unit on card 0 (`launch9.sh`, limit 1,200 s) under a claim, in the turn order with W3. `read9.py` writes each adapter's file when it is done and refuses to read an adapter twice. A block cut by the host or its limit is entered in the ledger with its whole wall time, its finished files are kept, and the missing adapters are read once in a new unit. If the cap is short: the free replies are dropped first (`P9B_NOFREE`).

## 11. Probabilities, before any reading

| statement | p |
|---|---|
| the patch check passes on all four V fits | 0.90 |
| P-6's readings come back within 2 points | 0.93 |
| a (everything but the name and the last position): NOTHING | 0.75 |
| b (the last position alone): NOTHING | 0.80 |
| c (the question's words but the name): NOTHING | 0.80 |
| layers: EARLY FOR BOTH / EARLIER FOR THE VERDICT FIT / MIXED / NOT EARLY | 0.70 / 0.10 / 0.17 / 0.03 |
| the label is the same under P-9's absolute lines (10 and 13) | 0.85 |
| V reads under 3 points from layer 8 on, on all four fits | 0.85 |
| the smallest k with nothing from k on is 6 or less | 0.45 |
| the first 6 layers alone give 0.80 or more of the gain on all four V fits | 0.50 |
| T reads 5 points or more at the name in the last two thirds, in both worlds | 0.50 |
| one vector: MANY | 0.90 |
| adding back: PER PERSON / NOT CARRIED BY THE VECTOR AT THE NAME / other | 0.62 / 0.33 / 0.05 |
| the donor's difference raises the donor's value on all four V fits | 0.80 |
| norms, R: SAME PROFILE / CLOSE / DIFFERENT | 0.35 / 0.40 / 0.25 |
| norms, T: DIFFERENT | 0.75 |
