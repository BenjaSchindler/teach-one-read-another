# V-24c — plan (frozen before any scored pass)

Worker W1. Order: coordinator, 9 Dec 2026 (after V-24b's ruling, `decisions.md`, O-55). Cap 6,000 GPU-seconds, card 0.
Rules: `round6/premise/RULES.md`. This test extends V-24 and V-24b (`round13/premise/V-24`, `V-24b`: plans and
results); what is new is said here.

## 1. Questions

O-55: the per-person differences a fit writes at the name in one Qwen3.5 model, moved by one ridge map, give a bare
Qwen3.5 model of another size 16 to 25 points (taught value first of 32) over every null, whatever the sender wrote.

- **(i) Across developers.** Do the Qwen3.5-2B's differences (verdict fits V_0, V_1; value-loss fit T17_0; worlds 4
  and 5) do the same in a bare model of another developer? Receivers, in this order: `allenai/Olmo-3-7B-Instruct`
  (o7), `ibm-granite/granite-4.1-3b` (r3), `google/gemma-4-E2B-it` (g2). No fit on a receiver; nothing is downloaded.
- **(ii) The ceiling**, 2B → 4B: is the flat level the recipe's (scale, map, layers, tokens) or the receiver's?

Forward passes only. Read only, never written: V-24's and V-24b's files (the 2B's differences, both models' states,
V-24's maps and sets, V-24b's readings of the 2B's own write). Method sources as before: arXiv 2506.20746
(https://arxiv.org/abs/2506.20746) for the masked LoRA fit, arXiv 2507.08218 (https://arxiv.org/abs/2507.08218) for
the one-vector test.

## 2. Kept from V-24 and V-24b

Reading A (the taught value first of 32 at the forced reply start, points; chance 3.1) with the free reply beside
everywhere; layers named by output; the 2B's grid (outputs of layers 3, 5, 7); each world's 16 selection people and 48
scored people; the 2B's donors (another person with the same numbers of name tokens in the 2B and another value) and
so the same facts (world 4: 138, world 5: 144) and the same 2B denominators as V-24b; the ridge rule (`maps.fit`);
the positive control's construction and line; the bootstrap (10,000 draws over the scored people, fits and maps
resampled; pooled yield = mean of the two worlds' yields).

## 3. Part (i): what is new

- **Receivers' libraries**: the lab's own (P-1b's for Olmo, P-1's for granite, W4's V-17g for gemma), each with its
  chat string for one user turn (Olmo: the template's system turn included; gemma: thinking off) and its own setting
  of the output map (Olmo half precision, granite single precision, gemma with its cap). Loaded offline, safetensors,
  no remote code. **gemma**: the instruct checkpoint `gemma-4-E2B-it`, the one the lab's loader reads; the base
  checkpoint has no chat template. Grids (the same depths as the 4B's): Olmo outputs of layers 5, 8, 11 (of 32);
  granite 7, 10, 14 (of 40); gemma 6, 9, 12 (of 35). Before use, on every receiver: the output of
  `model.model.layers[l]` is `hidden_states[l + 1]` (a state put back changes nothing; a vector added there acts).
- **Positions.** The name's tokens differ between the families (per occurrence: 2B 5.2, Olmo and granite 5.5, gemma
  5.0 on average), so the sender's difference is reduced, per occurrence of the name (the question; the forced reply
  start), to one vector. Three schemes, chosen with layers and scale:
  - **LL**: the difference at the occurrence's last token, moved by a map fitted on last-token states, added at the
    receiver's last token of that occurrence;
  - **MA**: the mean difference over the occurrence's tokens, moved by a map fitted on mean states, added at every
    token of that occurrence in the receiver;
  - **LA**: the last token's difference, moved by the last-token map, added at every token of the occurrence.
- **Maps** 2B → receiver, per reduced vector (last, mean), 9 layer pairs, two disjoint halves of the training names:
  `h_recv ≈ A h_2B + b` on the bare states of names outside the worlds. One row per occurrence instead of one per
  token, so the names are **three times V-24's**: the invented names of worlds 100 to 171 that are in no test world
  (4,581; V-24's 1,532 first), two occurrences each, and 4,500 PopQA subjects (V-24's 1,500 and a seeded draw of 3,000
  more outside V-24's held-out set). The halves extend V-24's (`results/sets3.json`, built before the freeze, no model).
- **Scales** 1, 2, 4, 8 (V-24b's arms all chose 4, the edge of 0.5 to 4).
- **Nulls**, at the size of the moved own vector per occurrence: the 2B's donor's moved difference; a random vector;
  the scrambled fit's moved difference (verdict arms).
- **Gain** = moved own minus the higher null (the smaller of the mean gains, in every draw). **Denominator**: the 2B's
  own write, V-24b's reading: its own fit's per-token difference added to the bare 2B at the chosen 2B layer, minus
  the higher of its own nulls (13.0 to 21.2 points for the verdict fits and 32.6 to 48.3 for the value-loss fit over
  the three layers and two worlds). **Yield** = gain / denominator.
- **Positive control** per receiver and arm, at the arm's choice (scheme, layers, scale): pairs (A, B) of PopQA
  subjects that the 2B and the receiver both answer, outside every training name, same relation and question wording,
  different answers, B's bare reply free of A's answer (240 at most; the count of subject tokens is not matched, it
  differs between families). Own: the receiver's own difference of states (A minus B, reduced as the scheme says)
  added at B's subject; mapped: the 2B's difference moved. The reply holds A's answer.

## 4. Part (i): the choice (per receiver and kind of fit)

On world 4's 16 selection people, with the map of half 0: over the 3 schemes × 9 layer pairs × 4 scales, the mean over
the fits of own minus null is maximised; the null is the scrambled fit's moved difference at the same size (verdict)
or the donor's (value-loss; facts with a donor); ties go to the smaller scale, the lower receiver layer, the lower
2B layer, then LL, MA, LA. Written to `results/choice_<recv>_<kind>.json` (with its time) before the first scored
reading, in the same process (one model load per arm; the rule is deterministic, the scored people are disjoint).
The scored pass uses both halves' maps. Both worlds are scored in every arm.

## 5. Part (i): lines and labels (per receiver and kind)

**Validity.** The positive control: the mapped rate (the higher of the chosen scale and scale 1, mean of the two
maps) minus bare is at least 0.40 of the receiver's own rate minus bare; own rate at least 0.30; at least 100 pairs.
The 2B's denominator is at least 10 points on each world.

- **NOT A TEST (the map is not good enough)**: the control fails. The arm's numbers are printed and the label says
  whether they stand above their nulls; no claim rests on them. If the control fails at the arm's choice it is read
  once more at the scheme's layer pair of highest held-out R²; that reading is printed beside and changes no label.
- **AS CLAIMED**: control met; yield 0.5 or more on each world; the pooled yield's 2.5% bound above 0.3; the gain's
  2.5% bound above 0 on each world; the gain 8 points or more on each world (verdict), 12 or more (value-loss).
- **IN PART**: control met; pooled yield 0.15 or more and the gain's 2.5% bound above 0 on each world.
- **DEAD (not shared)**: control met, and neither of the above: the map moves known facts into this receiver and
  does not move what the fit wrote.

A receiver or a world that the cap leaves out is named.

## 6. Part (ii): the ceiling, 2B → 4B

On world 4's 16 selection people only, with the map of half 0, for the verdict fits and for the value-loss fit, a
recipe is chosen among 144:

- **map**: V-24's, or the same per-token recipe on three times the names (as in section 3);
- **layers**: one of the 9 pairs, or two moves at once (the proportional pairs: 3→5 with 5→8; 5→8 with 7→11; 3→5 with
  7→11), both at the same scale;
- **tokens**: every token of the name, or the last token of each occurrence alone;
- **scale**: 4, 8, 16.

Rule: the mean over the fits of own minus null (scrambled for the verdict fits, the donor's for the value-loss fit) is
maximised; ties go to V-24's map, one layer, every token, the smaller scale, the lower 4B layer, the lower 2B layer.
The chosen recipe is scored **once** on the other 48 people of both worlds (both halves' maps; the nulls; the free
reply), and V-24's recipe (its map, 5 → 5, every token, scale 4) is scored beside it in the same process on the same
people. Printed beside: V-24's and V-24b's numbers for the pair.

No claim line. How I will read it, fixed now: the paired difference in level, chosen minus V-24's recipe, per world
(the same bootstrap draws for both):

- 8 points or more on both worlds with the 2.5% bound above 0: **the recipe lifts the level** (the flat level was
  the recipe's);
- under 4 points on both worlds: **flat** (the level is not the recipe's, within what was tried; the receiver's, or
  the linear map's as a family);
- otherwise: between the two lines, said so.

The maximum of 144 recipes on 48 facts flatters itself; only the scored pass counts.

## 7. Blocks, budget, stops

| block | model | what | expected s |
|---|---|---|---|
| send | 2B | the new names' states; the 2B's states and differences reduced per occurrence | 90 |
| o7 | Olmo | hook check, closed-book replies of the control's pool, states | 350 |
| o7V, o7T | Olmo | the two arms | 550, 350 |
| four | 4B | the new names' states | 120 |
| ceil | 4B | part (ii), both kinds of fit | 900 |
| r3, r3V, r3T | granite | as Olmo | 250, 400, 250 |
| g2, g2V, g2T | gemma | as Olmo | 250, 400, 250 |

Maps and sets are CPU work. Expected 4,160 s; cap 6,000. Order: Olmo, part (ii), granite, gemma (the coordinator's).
A block is launched only if the ledger plus 1.5 times its expected seconds stays within the cap; what is dropped first:
gemma, then granite, value-loss arm before verdict arm. GPU seconds are the ledger's. A job that exits with 137 is
not restarted; an analysis bug stops the test and is reported. A code fault that touches no rule is fixed, logged in
the ledger and named in the result. Kept at the end: everything.

## 8. What each outcome means

- (i) AS CLAIMED or IN PART on a receiver: what the 2B's fit writes at a name is readable, through one linear map,
  by a model of another developer: the code at the name is shared beyond the family. DEAD with the control met: the
  code of the write is the family's; a linear map that carries known facts across does not carry it. NOT A TEST: the
  map is too poor to say either.
- (ii) "lifts": V-24's and V-24b's levels were held down by the recipe; "flat": they were not, and the ceiling sits in
  the receiver or in what a linear map can carry.

## 9. What I have seen before freezing

V-24's and V-24b's whole results. The 2B's own denominators per layer (section 3; V-24b's reading, already on disk).
The tokenizers of all five models on the CPU (prompts, name tokens, the 32 first tokens distinct; the row counts of
V-24's stored states match). `sets3.json`. The code ran end to end on the CPU with random four-layer models of each
family (`tiny.sh`; with a made-up map there, since random models share nothing). No GPU pass of this test.

## 10. Probabilities (mine, before any run)

| arm | NOT A TEST | DEAD | IN PART | AS CLAIMED |
|---|---|---|---|---|
| Olmo, verdict | 0.45 | 0.25 | 0.22 | 0.08 |
| Olmo, value-loss | 0.45 | 0.22 | 0.26 | 0.07 |
| granite, verdict | 0.45 | 0.27 | 0.21 | 0.07 |
| granite, value-loss | 0.45 | 0.24 | 0.25 | 0.06 |
| gemma, verdict | 0.50 | 0.25 | 0.19 | 0.06 |
| gemma, value-loss | 0.50 | 0.23 | 0.22 | 0.05 |

Part (ii), each kind of fit: lifts 0.15, between 0.30, flat 0.55. Beside: Olmo's control line is met in both arms
0.45; at least one receiver arm of the six is IN PART or better 0.50; the chosen scheme of Olmo's verdict arm adds at
every token (MA or LA) 0.70; part (ii)'s chosen recipe differs from V-24's 0.90, uses a scale above 4 0.50, the map
on three times the names 0.55, two layers 0.35, the last token alone 0.20.
