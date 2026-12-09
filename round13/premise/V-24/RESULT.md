# V-24 — result

**AS CLAIMED** by the plan's two-world rule, narrowly: yields 0.62 (world 4) and 0.51 (world 5), pooled 0.565 with a
2.5% bound of 0.345 (line 0.3), above the donor null on both worlds, every validity line met. **Each world alone reads
IN PART** (its own 2.5% bound is 0.259 and 0.264, under 0.3), and world 5's yield clears the 0.5 line by 0.01. The
proposal's sentence ("yield 0.5 or more on both worlds with a lower bound above 0.3") does not say whether the bound
is per world or pooled; I froze pooled (PLAN.md section 5). Under the per-world reading the label is IN PART.

Plan frozen 9b1a604; selection committed a2aa0ac before the scored pass. Every number is from `results/analysis.json`.
Figure: `results/figure.png`.

## What was done

The differences a Qwen3.5-2B verdict fit writes at the name's tokens (output of 2B layer 5), moved by a ridge map
fitted on other names' bare states (1,532 invented and 1,500 PopQA names, two disjoint halves; R² on the other half
0.43 at the chosen pair), times 4, added to the bare Qwen3.5-4B at the name's tokens (output of 4B layer 5). Layers
and scale chosen on world 4's 16 selection people (own minus R there: 27.3 points); everything below is on the other
48 people of each world (144 facts), world 5 with world 4's choice.

## Main table (taught value first of 32, points; chance 3.1)

| added at the name in the bare 4B | world 4 | world 5 |
|---|---|---|
| nothing (bare) | 2.08 | 2.78 |
| (i) random vector, T:own's size | 2.08 | 3.39 |
| (ii) 2B scrambled fit's difference, moved, T:own's size (own size) | 6.74 (6.60) | 6.77 (6.77) |
| (iii) another person's moved difference, scored on this person's value | 1.45 | 1.91 |
| **(iv) own 2B difference, moved (T:own)** | **17.62** | **19.70** |
| own 2B difference, moved, as mapped (c = 1) | 14.50 | 13.60 |
| (v) the 4B's own fits' differences (V_0, V_1) | 29.17, 25.35 | 28.82, 28.82 |
| the 4B's own scrambled fit's difference | 9.72 | 3.47 |
| (vi) the 4B's whole adapter (V_0, V_1) | 15.62, 23.26 | 26.04, 24.65 |

| | world 4 | world 5 |
|---|---|---|
| numerator, T:own − T:R (4 cells) | 10.88 [4.17, 17.82] | 12.93 [6.42, 20.14] |
| per cell (fit·map) | 9.72, 11.92, 13.19, 8.68 | 11.81, 10.76, 15.28, 13.89 |
| denominator, 4B own V − own R | 17.53 [9.03, 25.69] | 25.35 [17.71, 32.99] |
| **yield** | **0.62 [0.259, 1.188]** | **0.51 [0.264, 0.822]** |
| second denominator, 2B own − R on the 2B | 18.58 [11.11, 26.04] | 14.93 [7.46, 22.57] |
| yield on the 2B's denominator | 0.586 [0.267, 0.938] | 0.866 [0.481, 1.406] |
| T:own − T:donor (donor null) | 15.49 [9.26, 22.10], 46 people | 17.80 [11.46, 24.83], 48 people |
| T:own − random | 15.54 [9.72, 21.87] | 16.32 [10.07, 22.92] |
| donor panel: the donor's value under the donor's vector / under the person's own | 20.29 / 2.63, diff 17.66 [10.28, 25.89] | 20.92 / 2.60, diff 18.32 [12.15, 24.83] |
| world label | IN PART | IN PART |

Pooled yield 0.565 [0.345, 0.883]. Intervals: 10,000 draws over people, fits and maps resampled too.

World 4's denominator is small because the 4B's own scrambled fit's difference reads 9.72 there (3.47 on world 5);
that is why world 4's yield is the higher one with the lower numerator.

Free replies (beside; share of replies holding the value): T:own − T:R 7.99 (world 4) and 4.17 (world 5), against the
4B's own V − R of 11.46 and 13.20. In free replies the moved differences return less than in the forced reading on world 5.

## Validity

- **Positive control (K3's first change): met.** 240 held-out pairs of subjects both models answer (capital 72,
  country 64, sport 58, capital of 24, father 10, author 7, others 5). The reply holds A's answer: bare 0.000; the
  4B's own A-minus-B difference 0.742; the 2B's moved difference at the chosen scale 0.354 (both maps), as mapped
  (c = 1) 0.156; another pair's moved difference 0.019. Share of the 4B's own: 0.478 (line 0.40). The line is met at
  the chosen scale only; at c = 1 the share would be 0.21.
- State replacement (beside): mapped 2B states in place of the 4B's own keep 0.664 and 0.698 of the right answers
  (the proposal's figure 0.60); the 4B's own stored states keep 1.000.
- The 2B's refits: took 0.989, 0.992 (world 4), 0.988, 0.996 (world 5); gain at the name over R 22.14, 19.97 and
  18.23, 13.29 points (P-6: 22.1, 20.0 on world 4). Denominators 17.53 and 25.35 (line 10). Patch checks within
  0.6 point for all twelve fits.

## Span diagnostic (K3's second change)

At 2B layer 5, k = 256: the V fits' differences have 0.390 (world 4) and 0.393 (world 5) of their squared size in the
first 256 main directions of bare name states; held-out name states 0.797, a random vector 0.125; midpoint 0.461, so
the share is **low** by the frozen reading. The map keeps 0.54 of a fit difference's size, 0.96 of a held-out centred
state's and 0.39 of a random vector's. The frozen reading attaches only to a DEAD label; here the transfer works
although most of the write lies outside the map's main directions, and the scrambled fit's difference has the same
share (0.374, 0.407) and returns 6.7 points. The scale of 4 is consistent with a map that passes about half of the write.

## Rider (K2; no label)

The 4B's mapped state at the last subject token put into the bare 2B (reverse maps' R² on held-out subjects 0.44,
0.56, 0.60), share of right answers in points:

| pair (4B → 2B layer) | 4B-only facts (300) | another entity, same relation | facts neither answers (300) | both-right facts kept (240) |
|---|---|---|---|---|
| bare 2B | 3.00 | | 0.33 | 99.17 |
| 5 → 3 | 11.00 | 2.34 | 2.33 | 92.08 |
| 8 → 5 | 11.33 | 6.35 | 0.33 | 95.83 |
| 11 → 7 | 11.00 | 5.35 | 1.33 | 95.83 |

The mapped state is 8.7, 5.0 and 5.7 points over the larger of the two nulls: under K2's 10 points at every pair.
The bare 2B answers 3.00 of its "4B-only" facts in this process (batch flips of the marks).

## Probabilities against the outcome

I gave AS CLAIMED 0.07, IN PART 0.23, DEAD 0.40, NOT A TEST 0.30: the outcome went against my lean. Beside: control
met (0.65: yes); replacement 0.60 or more (0.50: yes); span share low (0.40: yes); T:own − T:R interval above 0 on
world 4 (0.35: yes); chosen scale above 1 (0.50: yes); yield on the 2B's denominator above the 4B's (0.60: no on
world 4, yes on world 5); rider 10 points over both nulls (0.07: no).

## Notes

- One code fix after the freeze, no rule touched: `diff.py` read the 4B's adapter folder wrongly on the real model
  (the CPU test uses another branch); the process stopped before any reading (44 s, in the ledger) and ran again (af0dc6a).
- The control's figure is the higher of the chosen scale and c = 1, as frozen; the choice of scale 4 came from the
  selection people, not from the control.
- Two of world 4's 48 scored people have no donor with the same token counts (46 people, 138 facts in the donor rows).
- Method sources: the masked LoRA fit follows arXiv 2506.20746 (https://arxiv.org/abs/2506.20746); the one-vector
  test follows arXiv 2507.08218 (https://arxiv.org/abs/2507.08218). Nearest paper named by rater K3: arXiv 2611.05401
  (https://arxiv.org/abs/2611.05401), not read by me.

## GPU and files

3,383.0 GPU-seconds of 5,000 (ledger, 17 jobs). Peak 18.8 GB (the 4B's closed-book replies).
Kept on disk, not in git, **until the coordinator says** (the plan said delete; a follow-up would need them and the
2B's fits cost 1,718 s to make again): the 2B's six adapters (1.6 GB), both models' bare states (1.3 GB), the
differences (0.3 GB), the maps (0.5 GB). W4's adapters were read only.
