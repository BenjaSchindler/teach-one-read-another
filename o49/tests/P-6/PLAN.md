# P-6: the size sentence on the same worlds

Worker W1, 8 December 2026. Order of the coordinator (8 December, after P-3b's ruling 408aff0); row P-6 of `o49/README.md`. Cap: 8,000 GPU-seconds, dev included.
Parts marked **[order]** are the order's own words or items; everything else is my design and can be overruled before the freeze.

The method (a low-rank fit read through a mask over positions) and the sentence "a value-loss fit writes at the entity" come from arXiv 2506.20746 (https://arxiv.org/abs/2506.20746).

## 1. The question

The article says that larger models say the judged value more freely. The numbers behind it compare models that ran on different worlds: Qwen3.5-2B on worlds 1 and 2 (V-17d), the 4B on worlds 4 and 5 (V-17f), the 9B on world 4 (V-17h). Council 1 (item 8; rulings C7, C8) held that this is not a size result. **[order]** "The article's size sentence compares models that ran on different worlds; this mends it."

Three things are measured.

1. **Size.** Qwen3.5-2B on worlds 4 and 5, under the recipe and readings of V-17f, against the stored readings of the 4B on the same 64 people and 192 facts of each world.
2. **The reference.** Every share in the article divides a verdict fit's gain by the gain of a value-loss fit whose batches hold no known-fact half, while the verdict fits have one. One value-loss fit with the half (TK) on the 4B, world 4, gives a reference matched to the verdict recipe.
3. **All models on worlds 4 and 5.** From the analysis files of every test: the gain at the name, the free-reply gain, and the free reply as a share of the value-loss fit's own.

## 2. The fits

| block | model | world | fits | steps | rows a step |
|---|---|---|---|---|---|
| `w4a`, `w5a` **[order]** | Qwen3.5-2B | 4, 5 | V_0, V_1 (verdict loss, two fit seeds), R_0 (scrambled verdicts) | 816 | 16 invented + 16 known-fact |
| `w4a`, `w5a` **[order]** | Qwen3.5-2B | 4, 5 | T_0 (value loss on the true statements), saved as T17 | 204 | 16 invented |
| `k4` **[order]** | Qwen3.5-4B | 4 | TK_0 (value loss with the known-fact half) | 204 | 16 invented (value loss) + 16 known-fact (verdict loss), in two parts of 8 + 8 |

The recipe is V-17's: rank 64 on every linear map, rate 2e-4, the world, the denied statements, the order key and the adapter seed (17000 + 100 x world + seed) as in V-17f. `fitb.py`, `readb.py`, `analyse.py`, `b17.py`, `world.py`, `known.py`, `lib.py` are my V-17h copies; `libq.py` and `v17.py` come from P-3. The one change to the fit code is the `--half` flag (arm TK): the value rows keep their loss on the value's tokens and their 16 rows a step, and the 16 known-fact rows of the verdict recipe are added with their verdict loss. T17 and TK therefore see the same value rows in the same number; TK sees the known-fact stream on top. The known list of the 4B is W4's (`results/q4/known_99.json`, byte-identical to V-17f's).

The 4B is not refitted: its V_0, V_1, R_0, T17_0 on worlds 4 and 5 are W4's stored readings in `round11/premise/V-17f/results/q4/reads/` (read only). The analysis asserts that the metas of the two models name the same held rows, light rows and forced prompts.

**The 9B on world 5** (named in the README row "if the budget holds", not in the order): not planned. A 9B world costs about 4,750 GPU-seconds (V-17h); with the ordered parts at about 3,340 it would pass the cap.

## 3. Readings **[order: "the record and readings as in V-17f"]**

Per fit, by `readb.py --lean`, unchanged: took (held statements, wordings 5 and 6), the forced answer start scored as first of 32 with the fit at the name alone (the record), at everything but the name, at the control span, and everywhere; the free reply with the fit at the name alone; the bare model. Thinking is off, passed explicitly.

## 4. Labels and lines (frozen here; the code is `analyse.py` unchanged and `analyse6.py`)

All intervals: 95%, 10,000 bootstrap draws over the 64 people.

### 4.1 The 2B's own labels: V-17f's lines, by V-17f's code (`analyse.py --worlds 4,5 --ref none`)

- **Took**: every verdict fit at 0.90 or more on the held statements, else its world is not readable.
- **Record** (first of 32 at the name, V minus the world's R): WRITTEN AT THE NAME if every verdict fit is 10 points or more over R with its interval above zero; NOT WRITTEN if every one is under 5; else IN PART.
- **Everything but the name**: NOTHING LEFT under 3 points, SOMETHING LEFT at 5 or more. **Control span**: MET under 3 points.
- **Free reply at the name**: SAID FREELY at 10 points or more over R (with V-17f's spread rule), NOT SAID FREELY under 5, else IN PART.
- **Ratio to T17**: AS MUCH AS SAYING at two thirds or more, A FRACTION at one third or less, else BETWEEN; needs T17's own gain at 10 points or more.

### 4.2 Size: 2B against 4B on the same people **[order: "a paired comparison 2B against 4B on the same facts, as V-17h did"]**

Four readings, each a model's mean over its two verdict fits of a world, minus the same quantity of the other model, paired over the people of that world (the same bootstrap draws for both models within a world, independent draws between worlds), then the mean of the two worlds:

| key | quantity |
|---|---|
| `free_name` (**the label of this test**) | the free reply at the name, V minus the world's R |
| `record` | first of 32 at the name, V minus R |
| `everywhere` | first of 32 with the fit everywhere, V minus R |
| `share` | the free-reply gain over the value-loss fit's own free-reply gain (the mean of R under both) |

For each: **LARGER ON THE 4B** if (a) the pooled interval of 4B minus 2B is above zero, and (b) the difference of the two models' means over their four fits is larger than the seed margin, the larger of the two models' largest |V_0 minus V_1| over the worlds (V-17h's rule), and (c) the difference has the same sign in both worlds. **SMALLER ON THE 4B** mirrored. Otherwise **NO DIFFERENCE SHOWN**.

The article's sentence is about saying, so `free_name` carries the test's label; the three others are reported beside it with their own labels and no correction for four readings.

Validity: if a verdict fit of the 2B is under the took line, each label is written "NOT READABLE (a verdict fit of the 2B under the took line); on the numbers alone: ...". If a value-loss fit's own free-reply gain is under 10 points on either model in either world, the `share` label is written "NOT READABLE (a value-loss fit's own free-reply gain under 10 points); on the numbers alone: ...".

### 4.3 The matched reference (4B, world 4)

- **TK learned its values**: first of 32 with the fit everywhere at 0.90 or more; else every label that uses TK is prefixed "TK DID NOT LEARN ITS VALUES; on the numbers alone:".
- **TK minus T17**, paired, at the name and in the free reply (each a gain over the mean of the world's R): LOWER if the interval is below zero, HIGHER if above, else NO DIFFERENCE SHOWN.
- **The verdict fits against each reference**: the ratio of each verdict fit's gain to the reference's, at the name and in the free reply, with T17 and with TK; the label by V-17f's lines on the ratio at the name (AS MUCH AS SAYING, A FRACTION, BETWEEN; THE REFERENCE IS NOT AT THE NAME if the reference gains under 10 points).

One fit seed of TK: the comparison is one fit against one fit, and its interval is over people only.

### 4.4 All models **[order: "per model on worlds 4 and 5, the gain at the name, the free-reply gain, and the free reply as a share of the value-loss fit's own"]**

From `results/q2/analysis.json` and the files of V-17f (4B), V-17h (9B, world 4), V-17g (gemma-4-E2B), P-1 (granite-4.1-3b), P-1b (Olmo-3-7B, world 4): per verdict fit and per model the three quantities, plus the gain at the name as a share of the value-loss fit's. The free-reply gain against the gain at the name over all fits (README row): Pearson, Spearman, a least-squares line. **No label**: the 20 fits are 6 models, fits of one model are not independent, and the other models' readings were made by other workers' runs.

## 5. Nulls

- For every gain: the world's scrambled fit R_0 of the same model (the better R for the record, the mean of R for ratios, as V-17f).
- For the size comparison: the seed margin (4.2 b) is the null of "two fits of the same model differ by this much".
- For TK: T17 on the same world, and the 4B's R_0.
- The bare model's readings are reported next to each.

## 6. What each outcome would mean

- `free_name` **LARGER ON THE 4B**: on the same people and under one recipe, the 4B says the judged value more often than the 2B. It is a result on one pair of one family, not a law of size; V-17h's 4B-against-9B label stands beside it.
- `free_name` **NO DIFFERENCE SHOWN**: the article's size sentence has no support from a matched pair; the gap between V-17d and V-17f was a gap between worlds, or within the noise of fits.
- `free_name` **SMALLER ON THE 4B**: the sentence is wrong for this pair.
- `free_name` larger with `share` not larger: the 4B says more because every fit says more there (a value-loss fit too), not because the verdict route is more open in the larger model.
- **TK LOWER than T17 at the name**: the known-fact half costs a value-loss fit part of its write at the name, and the shares in the article understate the verdict fits against a matched reference. **HIGHER**: they overstate. **NO DIFFERENCE SHOWN**: the article's shares stand as they are, with this check beside them.

## 7. Rival readings and limits

- **Different runs.** The 4B's fits and readings are W4's; the 2B's are mine. Same code family, same worlds, same prompts (asserted), but other batch shapes: in bf16 the same model flips right and wrong on 2 to 4% of items when batches change. Differences of a few points are inside that.
- **The recipe is not identical across sizes**: the 4B steps on 32 rows as two parts of 16, the 2B on one batch of 32; the known lists differ by model (each model's own known facts).
- **Two models are not a trend.** Depth, width and the tied head change together with size.
- **World 4 of the 2B is previewed.** P-3's cell V16 is this recipe on world 4 with the same seeds (gain at the name over P-3's R16: 22.1, 20.0; free reply over the null: 8.3, 8.8). World 5, the 2B's T17 and its R_0 under V-17f's reading are not known to me. My probabilities use this.
- **TK**: one seed, one world, one model; it sees 204 steps of known-fact verdicts, a quarter of a verdict fit's.
- The readings share V-17f's limits (first of 32 is a forced answer start; the free reply is scored by V-17f's rule).

## 8. Budget and order of blocks (estimates from V-17d, V-17f and P-3; measured times replace them at the freeze)

| block | what | GPU-seconds |
|---|---|---|
| `dev` | 2B, dev world 99: V_0 with its curve, T17, readings and the bare model | 460 |
| `devk` | 4B, dev world 99: TK and its reading | 340 |
| `w4a`, `w5a` | 2B: three fits of 816 steps and one of 204, per world | 2 x 930 |
| `w4read`, `w5read` | 2B: the readings of a world | 2 x 170 |
| `k4` | 4B, world 4: TK and its reading | 340 |
| total | | 3,340 of 8,000 |

Each block is a unit of its own (`launch.sh`), with its log and exit file, under a claim on card 0. A block is launched only if the ledger plus its estimate stays under the cap. No block is repeated after a scored reading; a block that fails for a reason of the host (memory pressure, a killed unit) is reported, and a fit killed before its end is refitted once from the start with the same seed.

**Dev stage (world 99, nothing scored)**: that the chain runs on the card, its times, that the 2B's verdict fit takes at 816 steps, and that TK learns its values at 204 steps (first of 32 everywhere at 0.90 or more on world 99). If TK does not, one more dev fit at 408 steps is run and the freeze names TK's step count; a TK longer than T17 is then no longer matched in passes, and the result says so.

## 9. Probabilities before any card time

| statement | probability |
|---|---|
| all four verdict fits of the 2B take (0.90) | 0.95 |
| 2B record: WRITTEN AT THE NAME | 0.85 |
| 2B free reply: IN PART / NOT SAID FREELY / SAID FREELY | 0.70 / 0.15 / 0.15 |
| size, `free_name`: LARGER ON THE 4B / NO DIFFERENCE SHOWN / SMALLER | 0.60 / 0.38 / 0.02 |
| size, `record`: LARGER ON THE 4B / NO DIFFERENCE SHOWN / SMALLER | 0.45 / 0.53 / 0.02 |
| size, `share`: NO DIFFERENCE SHOWN / LARGER / SMALLER / NOT READABLE | 0.55 / 0.25 / 0.08 / 0.12 |
| TK learns its values at 204 steps (scored world) | 0.85 |
| TK minus T17 at the name: NO DIFFERENCE SHOWN / LOWER / HIGHER | 0.50 / 0.30 / 0.20 |
| the 4B's verdict fits against TK, at the name: BETWEEN | 0.65 |
| Spearman of the free-reply gain against the gain at the name over the 20 fits at 0.6 or more | 0.80 |

## 10. State of the code at this draft

`analyse6.py --selftest`: 13 of 13. CPU chains on tiny random models through the real drivers (`sh tiny.sh a q2`, `sh tiny.sh a q4`, `analyse6.py --tiny a`): status 0. Nothing has run on the card. The freeze section follows the dev stage and is committed before any scored fit.

## 11. Freeze (8 December 2026, after the dev stage; where it differs from sections 1 to 10, this section holds)

**Dev stage (world 99, nothing scored; 712 GPU-seconds in the ledger).** Both units ended with status 0.

| fit (world 99) | took | first of 32 at the name | fit everywhere | everything but the name | control span | free reply at the name |
|---|---|---|---|---|---|---|
| 2B, V_0 (816 steps) | 99.3 | 26.6 | 7.0 | 3.4 | 1.6 | 10.9 |
| 2B, T17_0 (204 steps) | | 68.2 | 100.0 | 36.2 | 2.3 | 34.4 |
| 2B, bare (no mask) | | 1.6 | | | | 0.5 |
| 4B, TK_0 (204 steps, with the half) | | 64.1 | 99.7 | 39.6 | 1.2 | 29.7 |
| 4B, V_0 of W4's V-17f dev (for the eye only) | 98.4 | 31.8 | 29.7 | 3.6 | 1.6 | 16.1 |

- The 2B's verdict fit takes at 816 steps (curve: 84.6, 95.2, 99.5 at 272, 544, 816 steps).
- **TK learned its values at 204 steps** (99.7 everywhere): TK's step count is frozen at 204, the same as T17's. Its last loss is 0.18; on the invented held statements it marks 43% of the true ones True and 95% of the denied ones False (a value-loss fit with the half judges a little; reported, no label).
- The dev metas of the 2B, of my 4B run and of W4's 4B run name the same rows and prompts.
- No R was fitted on the dev world, so the dev table has no gains; one seed per model, no interval. I have seen that on world 99 the 4B's one verdict fit stands about 5 points above the 2B's at the name and in the free reply.

**Nothing in sections 2 to 7 changes.** The labels, lines, nulls and validity rules of sections 4 and 5 are frozen as written; `analyse.py` and `analyse6.py` are frozen as committed with this section.

**Final budget** (measured: 2B verdict fit 299 s, value-loss fit 49 s, reading of three fits 80 s; 4B TK fit 206 s, its reading 78 s):

| block | GPU-seconds |
|---|---|
| dev, devk (spent) | 712 |
| `w4a`, `w5a` | 2 x 950 |
| `w4read`, `w5read` | 2 x 160 |
| `k4` | 290 |
| total | about 3,220 of 8,000 |

Order: `w4a`, `w4read`, `w5a`, `w5read`, `k4`, then `end` once (no card). Turns on card 0 alternate with W2 when it waits.

**Probabilities at the freeze** (changed lines only; the others stand as in section 9): size, `free_name`: LARGER ON THE 4B / NO DIFFERENCE SHOWN / SMALLER 0.55 / 0.43 / 0.02; size, `record`: 0.40 / 0.58 / 0.02; TK learns its values on world 4: 0.95.
