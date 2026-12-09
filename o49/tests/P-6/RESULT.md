# P-6 result: the size sentence on the same worlds

**Label (the free reply at the name, 2B against 4B on the same people): LARGER ON THE 4B.** 6.4 points [2.9, 9.8] over worlds 4 and 5; seed margin 1.6; same sign in both worlds.

Worker W1, 9 December 2026. Plan frozen at 1eb2015 (draft 01cd806) before any scored fit. Every number below comes from `results/q2/analysis.json` (the 2B's own analysis, V-17f's code unchanged) or `results/analysis6.json` (the comparisons); numbers of other workers' tests are read from their analysis files, named in section 4. Percent of the 192 facts of a world; intervals are 95%, 10,000 bootstrap draws over the 64 people.

The method (a low-rank fit read through a mask over positions) and the sentence "a value-loss fit writes at the entity" come from arXiv 2506.20746 (https://arxiv.org/abs/2506.20746).

## 1. Size: Qwen3.5-2B against Qwen3.5-4B, worlds 4 and 5

Each cell is the mean of a model's two verdict fits minus that world's scrambled fit (the null); the 4B's readings are W4's stored ones (V-17f).

| reading | world 4: 2B, 4B, 4B minus 2B | world 5: 2B, 4B, 4B minus 2B | pooled 4B minus 2B | per fit 2B | per fit 4B | seed margin | label |
|---|---|---|---|---|---|---|---|
| **the free reply at the name** | 8.6, 15.1, 6.5 [2.1, 10.9] | 7.0, 13.3, 6.2 [0.8, 11.5] | 6.4 [2.9, 9.8] | 8.3, 8.8, 7.8, 6.2 | 15.1, 15.1, 13.0, 13.5 | 1.6 | **LARGER ON THE 4B** |
| first of 32 at the name | 21.1, 27.7, 6.7 [-0.1, 13.6] | 15.8, 27.2, 11.5 [4.2, 19.4] | 9.1 [4.1, 14.2] | 22.1, 20.0, 18.2, 13.3 | 26.3, 29.2, 26.6, 27.9 | 5.0 | **LARGER ON THE 4B** |
| first of 32, the fit everywhere | 9.1, 15.5, 6.4 [0.8, 12.1] | 9.5, 21.7, 12.2 [6.9, 17.6] | 9.3 [5.5, 13.3] | 8.8, 9.4, 3.4, 15.6 | 11.2, 19.8, 23.7, 19.8 | 12.2 | **NO DIFFERENCE SHOWN** |
| the free reply as a share of the value-loss fit's own | 24.3, 49.1, 24.9 [11.5, 40.2] | 21.4, 37.5, 16.1 [-0.1, 32.7] | 20.5 [10.0, 31.9] | 23.5, 25.0, 23.8, 19.1 | 49.1, 49.1, 36.8, 38.2 | 4.8 | **LARGER ON THE 4B** |

The nulls under these gains (the scrambled fit's own level): 2B, at the name 7.5 (world 4) and 9.1 (world 5), free reply 2.1 and 4.2; 4B (W4's file), at the name 6.2 and 5.5, free reply 1.6 and 3.6. The bare 2B with no fit: 3.1 and 3.6 first of 32, 0.5 and 1.6 free reply.

- The 4B says the judged value more often than the 2B on the same people, and writes more at the name. Three of four readings carry the label; "the fit everywhere" does not, because the 2B's two fits of world 5 differ by 12.2 points (3.4 and 15.6).
- The share is larger too, so the difference is not "every fit says more on the 4B". The 2B's value-loss fit gains as much as the 4B's or more (at the name 67.5 and 62.8 against 54.7 and 58.9; free reply 35.4 and 32.8 against 30.7 and 35.4); it is the verdict fits that write less on the 2B.
- Two single-world intervals touch zero (first of 32 at the name in world 4; the share in world 5). The frozen rule asks for the pooled interval, the seed margin and the same sign, and all three hold.

## 2. The 2B's own labels on worlds 4 and 5 (V-17f's lines)

| line | label | per fit (w4:V_0, w4:V_1, w5:V_0, w5:V_1), over the world's R |
|---|---|---|
| took (line 90) | all readable | 99.0, 99.4, 98.7, 99.6 |
| record, first of 32 at the name | **WRITTEN AT THE NAME** | 22.1 [14.8, 29.4], 20.0 [13.3, 26.7], 18.2 [11.7, 25.0], 13.3 [7.3, 19.3] |
| everything but the name | **NOTHING LEFT** | 0.3, 1.3, 0.3, 2.6 |
| control span | **MET** | -0.4, -0.2, -0.5, -0.5 |
| free reply at the name | **IN PART** | 8.3 [3.1, 14.1], 8.8 [4.2, 13.5], 7.8 [3.1, 13.0], 6.2 [2.1, 10.9] |
| the fit everywhere | IN PART | 8.8, 9.4, 3.4, 15.6 |
| ratio to the value-loss fit, at the name | **A FRACTION** | 0.328 [0.227, 0.432], 0.296 [0.204, 0.386], 0.290 [0.192, 0.390], 0.212 [0.118, 0.303] |

The 4B's labels on the same worlds (V-17f): WRITTEN AT THE NAME, SAID FREELY, BETWEEN. The 2B's first ratio (0.328) sits just under the one-third line. Thirds of the layers, mean gain at the name: 19.2 from the first third alone, -0.3 and 0.1 from the second and third. The verdict by position: AT THE NAME on three fits, MIXED on w5:V_1.

World 4 repeats P-3's cell V16 (same recipe and seeds): the same 22.1 and 20.0 at the name, 8.3 and 8.8 in the free reply. Only world 5 was new to me for the verdict fits.

## 3. The reference matched to the verdict recipe (4B, world 4)

TK is a value-loss fit of 204 steps with the 16 known-fact verdict rows added to each step; T17 is W4's value-loss fit without them.

| fit | first of 32 at the name | fit everywhere | free reply at the name | everything but the name | control span | gain at the name | free-reply gain |
|---|---|---|---|---|---|---|---|
| T17_0 (W4's) | 60.9 [55.5, 66.4] | 100.0 | 32.3 [26.6, 38.0] | 46.4 | 2.9 | 54.7 [48.4, 61.2] | 30.7 [25.0, 36.5] |
| TK_0 | 53.9 [46.4, 61.5] | 100.0 | 25.0 [19.8, 30.2] | 41.1 | 3.4 | 47.7 [39.8, 55.5] | 23.4 [18.2, 28.6] |

TK learned its values (100.0 everywhere; line 90). TK minus T17, paired: at the name -7.0 [-15.4, 1.3], **NO DIFFERENCE SHOWN**; free reply -7.3 [-14.1, -0.5], **LOWER**.

| reference | V_0 at the name, share | V_1 at the name | V_0 free reply, share | V_1 free reply | label (at the name) |
|---|---|---|---|---|---|
| T17_0 | 48.1 [37.2, 59.4] | 53.3 [41.7, 65.7] | 49.1 [32.7, 69.8] | 49.1 [33.3, 67.2] | BETWEEN |
| TK_0 | 55.2 [40.8, 72.5] | 61.2 [46.5, 78.0] | 64.4 [43.2, 90.5] | 64.4 [42.2, 93.0] | BETWEEN |

The article's label for the 4B (BETWEEN) stands against the matched reference. The point shares rise by 7 to 15 points, and the reference says less freely with the half; at the name the fall of 7.0 points is inside its interval. One fit seed.

TK also judges a little: on the invented held statements it marks 22.4% of the true ones True and 99.5% of the denied ones False (took 60.9), with 90.2% on held known facts.

## 4. Every model on worlds 4 and 5 (point values from each test's analysis file)

| model | fits | worlds | gain at the name | free-reply gain | free over name | at the name, share of the value-loss fit's | free reply, share of the value-loss fit's |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 4 | 4, 5 | 18.4 | 7.8 | 0.42 | 28.2 | 22.8 |
| Qwen3.5-4B | 4 | 4, 5 | 27.5 | 14.2 | 0.52 | 48.5 | 43.3 |
| Qwen3.5-9B | 2 | 4 | 27.6 | 16.9 | 0.61 | 48.8 | 41.7 |
| gemma-4-E2B | 4 | 4, 5 | 12.0 | 3.8 | 0.31 | 31.1 | 23.6 |
| granite-4.1-3b | 4 | 4, 5 | 16.2 | 3.6 | 0.23 | 23.8 | 14.3 |
| Olmo-3-7B | 2 | 4 | 24.0 | 7.0 | 0.29 | 37.4 | 27.6 |

Files: `results/q2/analysis.json`; `round11/premise/V-17f/results/q4/analysis.json`; `round11/premise/V-17h/results/q9/analysis.json`; `round11/premise/V-17g/results/g2/analysis.json`; `o49/tests/P-1/results/r3/analysis.json`; `o49/tests/P-1b/results/o7/analysis.json`. The per-fit rows are in `results/tables6.md`, section 3.

The free-reply gain against the gain at the name over the 20 fits: Pearson 0.875, Spearman 0.904; least squares: free = 0.652 x name - 4.7 points. No label (frozen): 20 fits are 6 models, and fits of one model are not independent.

- Within the Qwen family the free reply rises from 2B to 4B and the 9B's two fits stand close to the 4B's (V-17h's label holds for that pair).
- Across families size does not order the table: Olmo-3-7B says less than the 4B, and granite-4.1-3b less than the 2B.

## 5. Validity

- Took: all four verdict fits of the 2B between 98.7 and 99.6 (line 90).
- The hand-written generation equals the model's own on the bare model: 1.0 in both worlds. The mask of ones equals the unmasked fit on all eight fits (largest score difference 0.0).
- The 2B's and the 4B's metas name the same held rows, light rows and forced prompts in both worlds; TK's meta equals W4's (asserted by `analyse6.py`). The stored readings reproduce the 2B's own analysis cells.
- The share is readable: the value-loss fits' own free-reply gains are 35.4, 30.7, 32.8, 35.4 (line 10).
- No unit failed; no fit was repeated.

## 6. Predictions against outcomes

| statement | probability | outcome |
|---|---|---|
| all four verdict fits of the 2B take | 0.95 | yes |
| 2B record WRITTEN AT THE NAME | 0.85 | yes |
| 2B free reply IN PART | 0.70 | yes |
| size, free reply: LARGER ON THE 4B | 0.55 | yes |
| size, record: LARGER ON THE 4B | 0.40 | yes (I leaned to no difference) |
| size, share: NO DIFFERENCE SHOWN 0.55, LARGER 0.25 | | LARGER: a miss |
| TK learns its values | 0.95 | yes |
| TK minus T17 at the name: NO DIFFERENCE SHOWN | 0.50 | yes |
| the 4B's verdict fits against TK: BETWEEN | 0.65 | yes |
| Spearman at 0.6 or more over the 20 fits | 0.80 | yes (0.904) |

My miss on the share came from expecting the 2B's value-loss fit to say less than the 4B's. It does not.

## 7. Limits

- The 4B's fits and readings are W4's runs, the 2B's are mine: same code family, same worlds and prompts, other batch shapes (in bf16 a model flips 2 to 4% of items when batches change). The free-reply difference of 6.4 points has its lower bound at 2.9.
- The recipe differs in one mechanical point: the 4B steps on 32 rows as two parts of 16, the 2B on one batch of 32. The known-fact lists are each model's own.
- Two models of one family. Depth, width and training data change together.
- World 4 of the 2B was known to me from P-3 before the plan; world 5 was not. Both worlds give the same sign on every reading.
- TK: one seed, one world, one model.
- Four size readings, no correction; the free reply was named as the test's label before any run.

## 8. What I would not claim

- That larger models say it, as a law. This is one pair of one family; across the six models of section 4, size does not order the free reply.
- That the 9B says more than the 4B: V-17h's ruling on that pair stands, and this test adds nothing to it.
- That the known-fact half lowers a value-loss fit's write at the name: the interval holds zero, on one seed.
- That the 2B "does not say": its free reply is 6 to 9 points over the null on every fit, each interval above zero.

## 9. GPU and files

GPU-seconds in the ledger, dev included: **3,145.5 of 8,000** (dev 712; scored 2B fits and readings 2,158; TK and its reading 276). The 9B on world 5 (README row, "if the budget holds") was not run: about 4,750 more would pass the cap.

Kept until the ruling: the scored adapters V_0, V_1, R_0, T17_0 of worlds 4 and 5 (2B, 8 files, 2.1 GB) and TK_0 of world 4 (4B, 0.5 GB). Deleted: the dev adapters and the duplicate T files (1.9 GB).
