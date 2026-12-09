# V-24 — plan (frozen before any scored pass)

Worker W1. Order: coordinator, round 13 (`round13/README.md`, `round13/archive.md`). Cap 5,000 GPU-seconds, card 0.
Rules: `round6/premise/RULES.md`. Candidate: **J2-C1** of `round13/proposals/J2.md` with its section "The shared
machinery". Binding changes: rater K3, `round13/checks/K3-on-J.md` §2. Rider: rater K2, `round13/checks/K2-on-J.md` §2.4.

## 1. Question

A verdict fit of Qwen3.5-2B writes, at the tokens of an invented person's name, a difference that is one vector per
person (P-9b, `o49/tests/P-9b/RESULT.md`; on the 4B: W4's P-9, `o49/tests/P-9/RESULT.md`). Take those differences from
the 2B, move them with **one ridge map fitted on other names' bare states**, and add them to the **bare** Qwen3.5-4B at
the name's tokens. Do they return **half of what the 4B's own fit's differences return**?

The work acts on the model (states are changed, no prompt is). Forward passes only, plus the 2B's three world-4 fits
made again (deleted on the coordinator's order after P-6; same recipe and seeds: `fitb.py --arm V|R --seed s --world 4
--steps 816`). The 4B's fits are W4's V-17f adapters (`round11/premise/V-17f/results/q4/adapters/`, read only).

Method sources: the masked LoRA fit follows arXiv 2506.20746 (https://arxiv.org/abs/2506.20746); the one-vector test
follows arXiv 2507.08218 (https://arxiv.org/abs/2507.08218). Rater K3 names arXiv 2611.05401
(https://arxiv.org/abs/2611.05401) as the nearest paper (a ridge map's output written into Qwen3.5-4B at layer 6); I
have not read it and take K3's description.

## 2. Design

**Reading.** P-9's reading A: the taught value first of 32 at the forced start of the reply (chat question, thinking
off, then "<name> <wording up to the value>"; the name stands twice, N1 in the question and N2 in the reply start), in
points. Free replies (16 new tokens, the vectors at N1) beside, with no line.

**Layers** are named by the layer whose output is read or changed. Grid: 2B outputs of layers 3, 5, 7 (after its
first 4, 6, 8 layers); 4B outputs of layers 5, 8, 11 (after its first 6, 9, 12). Scale grid c: 0.5, 1, 2, 4.

**Differences.** For each fit and fact: (fit on at the name's tokens, every layer) minus bare, at the output of a grid
layer, at every name token (P-9's `hidden`). 2B: V_0, V_1, R_0 (scrambled verdicts). 4B: V_0, V_1, R_0 of V-17f.

**The map.** `h_4B ≈ A h_2B + b` by ridge regression, one map for all name tokens, for each of the 9 layer pairs.
Training rows: the bare states of both models (same prompts; the two models share a tokenizer, so tokens align) at the
name tokens of (a) every name of the worlds' own generator with world seeds 100–123 that is in no test world (1,532
names; each in the forced prompt of one attribute drawn by seed; 326 share a first name and 310 a surname with worlds 4
and 5, none the full name), (b) the subject tokens of 1,500 PopQA subjects drawn by seed outside the held-out set H
(below), in the closed-book question. **Fitted twice on disjoint halves of the names** (seeded). The ridge weight is a
multiple (1e-4 … 10) of the mean eigenvalue of X'X, chosen on a fifth of the half's names held out, then the map is
fitted on the whole half; R² on the other half is reported. A difference is moved with `A` alone, a state with `A h + b`.

**Transfer.** `c · A d_2B` (per name token) is added to the bare 4B's output of the 4B layer at the same token.

**Cells.** 2 verdict fits of the 2B (V_0, V_1) × 2 maps = 4 cells per world.

**People.** Each world's 64 people are split by seed (`V-24|select|<world>`) into 16 selection people and 48 scored
people. Every number of the verdict is on the 48 (144 facts).

## 3. Rater K3's five changes

1. **Validity line = a positive control of the same operation.** PopQA questions (12 relations, subject once in the
   question: about 11,700) are asked closed-book of both bare models (20 new tokens; right = an accepted answer stands
   in the reply). Both-right subjects are split by seed in two; half H is held out of every map. Pairs (A, B) in H: same
   relation and question wording, the same number of subject tokens, different answers, B's bare reply free of A's
   answer (at most 240, seeded). In B's question on the bare 4B, at B's subject tokens at the chosen 4B layer: the 4B's
   own A-minus-B state difference; the 2B's A-minus-B difference moved by each map. Score: the greedy reply holds A's
   answer. The control's figure is the mapped rate (mean of the two maps; the higher of the chosen scale c and the map
   as fitted, c = 1, both reported) minus the bare rate, over the own rate minus the bare rate. **Line: at least 0.40,
   with an own rate of at least 0.30 on at least 100 pairs; otherwise NOT A TEST.** Null beside: another pair's mapped
   difference. The **state-replacement line** (the proposal's old validity line) is reported beside with no label: the
   mapped 2B states put in place of the 4B's own at the subject tokens of H facts keep what share of the right answers
   (the proposal's figure: 0.60).
2. **Span diagnostic.** For each 2B fit difference (scored people, every name token): the share of its squared size
   in the first k main directions (k = 16, 64, 256, 1024) of the bare 2B's name states of one half of the map's training
   names, beside the same share for the other half's centred states and for a random vector (k/2048); and what the map
   keeps of it, `|A d| / |d|`, beside the same for held-out centred states and random vectors. Frozen reading at the
   chosen 2B layer, k = 256: the share is **low** when the V fits' mean share is under the midpoint between the random
   vector's and the held-out states'. A DEAD label with a low share carries "the map cannot see the write".
3. **World 4 first.** World 5 is run only if world 4 is neither DEAD nor NOT A TEST and the ledger plus 1,650 s stays
   within the cap. World 5 uses world 4's frozen layers and scale and its own 48 scored people.
4. **Two denominators.** Main: the 4B's own differences. Second, beside: the 2B's own differences on the 2B at the
   chosen 2B layer (own minus the scrambled fit's own).
5. **Selection on 16 people, bootstrap on the other 48, donor panel in the main figure.** Section 4.

## 4. Selection (frozen before the scored pass)

On world 4's 16 selection people (48 facts), for every (2B layer, 4B layer, c) and cell: the reading with the own
mapped difference (own) and with the scrambled fit's mapped difference at the same size per token (R). **The choice
maximises the mean over the four cells of own minus R; ties go to the smaller c, then the lower 4B layer, then the
lower 2B layer.** `results/choice.json` is committed before the scored pass is launched.

## 5. Scored pass, yield, labels

At the chosen layers and scale, on the bare 4B, per cell (i–iv) and per 4B fit (v):

| bar | what is added at the name's tokens |
|---|---|
| (i) random | a random vector of T:own's size per token |
| (ii) T:R | the 2B scrambled fit's mapped difference, at T:own's size per token (its own size beside) |
| (iii) T:donor | another person's T:own vector at T:own's size per token, scored on this person's value |
| (iv) T:own | the person's own mapped difference times c |
| (v) own4 | the 4B's own fit's difference (V_0, V_1; R_0 is its null) |
| (vi) | the 4B's whole adapter, every position and layer (from the fit itself, no patch) |

Donor: the next person (cyclic) with the same numbers of name tokens in both occurrences and another value of the
attribute; facts without one are left out of the donor rows (count reported). **Donor panel:** the donor's value under
the donor's mapped vector against the donor's value under the person's own mapped vector.

**Yield** = mean over the 4 cells of (T:own − T:R) / mean over the 4B's two fits of (own4 V − own4 R), on the 48 scored
people. Interval: bootstrap, 10,000 draws over people, each draw also resampling the two 2B fits, the two maps and the
two 4B fits with replacement (the proposal: the spread over fits and maps is in the interval). "Above the donor null":
the same bootstrap's 2.5% bound of mean (T:own − T:donor) is above 0.

**Validity lines** (any failed: **NOT A TEST**, named in the first line of the result):
- the positive control (section 3.1);
- the 2B's fits: V_0 and V_1 took at least 0.90 and each gains at least 10 points at the name over R (reading A, 64
  people; P-6 had 22.1 and 20.0 on world 4);
- the denominator (own4 V − own4 R, scored people) is at least 10 points (below that the ratio is degenerate);
- the patch code: at the middle grid layer, the difference added at every position reads within 2 points of the fit on
  at the name in the layers up to that one, for every fit of both models.

**Labels** (the proposal's lines), per world:
- **AS CLAIMED**: yield 0.5 or more, its 2.5% bound above 0.3, above the donor null.
- **IN PART**: yield 0.15 or more and above the donor null, not AS CLAIMED.
- **DEAD**: yield under 0.15, or inside the donor null.

Overall: world 4 alone if world 5 is not run (DEAD stays DEAD; otherwise the label carries "(world 4 alone)"). With
both worlds: AS CLAIMED if each world's yield is 0.5 or more, the 2.5% bound of the pooled yield (mean of the two
worlds' yields, people resampled within world) is above 0.3 and both are above the donor null; IN PART if the pooled
yield is 0.15 or more and both are above the donor null; DEAD otherwise.

## 6. Nulls

Every transferred number stands next to: the mapped scrambled-fit difference of the same size (ii), another person's
mapped difference of the same size (iii), a random vector of the same size (i), the bare model. The denominator has
the 4B's own scrambled fit. The control has another pair's mapped difference. The rider has two nulls (section 7).

## 7. Rider (rater K2; beside, no label)

The same machinery in the other direction on the bare 2B. Reverse ridge map `h_2B ≈ A h_4B + b` at the three
proportional layer pairs (4B 5 → 2B 3, 8 → 5, 11 → 7), fitted on the subject tokens of the both-right subjects outside
H. At the **last subject token**, the 2B's state is put to the 4B's mapped state. On 4B-only facts (the 4B answers,
the 2B does not; at most 300, seeded): the share the 2B now answers. Nulls: another entity's mapped state of the same
relation, scored on this fact's answer; the same operation on facts neither answers (as many per relation). A check:
on H facts both answer, the share of right answers kept. K2's reading: 10 points over both nulls would reopen C2 with
the 9B; anything less closes it. Run last; left out if it would pass the cap.

## 8. Blocks, budget, stops

| block | model | what | expected s |
|---|---|---|---|
| fits4 | 2B | V_0, V_1, R_0 of world 4, 816 steps, a process each | 900 |
| two4 | 2B | closed-book replies, bare states, the fits' differences and own readings | 220 |
| four4 | 4B | the same with V-17f's adapters | 330 |
| maps | CPU | sets, maps, span diagnostic | 0 |
| choose | 4B | selection on 16 people | 160 |
| score4 | 4B | scored pass, free replies, positive control, replacement | 460 |
| rider | 2B | section 7 | 220 |
| fits5, two5, four5, score5 | | world 5, if section 3.3 allows | 1,230 |

Expected 2,290 s for world 4 and 3,520 s in all; cap 5,000. GPU seconds are the ledger's (`results/gpu_time.json`,
whole processes). Units are detached (`launch.sh`), one job on card 0 at a time under `CARD0.md`'s turn order; unit
limits are guards. A job that exits with 137 is not restarted; an analysis bug stops the test and is reported.

Kept at the end: the small JSON results. Deleted: the 2B's refitted adapters, the stored states, differences and maps
(sizes reported). W4's adapters are not touched.

## 9. What each outcome means

- **AS CLAIMED**: what a small model's fit writes about a person can be moved to a larger model by a map that never saw
  the fit or the person: the write lives in name-state directions the two sizes share. The lever is real at this pair.
- **IN PART**: something person-specific crosses (above the donor null) but under half; the second denominator and the
  span diagnostic say whether the loss is in the map or in the 2B's write.
- **DEAD with the control met**: the map carries real differences between known entities but not the fit's write; with
  a low span share, the write lies outside the directions bare name states span, so no map of this kind can see it.
- **NOT A TEST**: the map cannot carry even a known entity difference (or a fit/denominator line failed); nothing is
  learnt about the write.

## 10. What I have seen before freezing

No real-model number of this test. The code ran end to end on the CPU with random four-layer models (widths 64 and 96,
`tiny.sh`; nothing of it is a result): the patch check there is exact; the ridge solver returns a known map; the
analysis returns the expected yields on a made-up world (0.52 and 0.55 for a true 0.556). Known from earlier tests:
P-6's world-4 2B gains at the name (22.1, 20.0), P-9b's per-person write in the 2B's first layers, P-9's on the 4B.

## 11. Probabilities (mine, before any run)

| outcome | p |
|---|---|
| NOT A TEST | 0.30 |
| DEAD | 0.40 |
| IN PART | 0.23 |
| AS CLAIMED | 0.07 |

Beside: the positive control's line is met 0.65; replacement keeps 0.60 or more 0.50; the span share is low 0.40;
T:own − T:R on world 4's scored people has an interval above 0: 0.35; the chosen scale is above 1: 0.50; the yield on
the 2B's denominator is above the yield on the 4B's 0.60; the rider gives 10 points over both nulls 0.07. (K3's own:
true 0.18, weak 0.40.)

## 12. Where this differs from the proposal's text

Rater K3's five changes (section 3). The layer grids are written as output indices. The map's names are 1,532
invented and 1,500 real ones (the proposal: 3,000). The nulls are size-matched per token. The donor shares the
person's token counts. NOT A TEST also covers a failed fit, a degenerate denominator and a failed patch check. World 5
is scored with world 4's choice.
