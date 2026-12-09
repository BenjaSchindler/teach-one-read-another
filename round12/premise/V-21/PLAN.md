# V-21: which wire carries a fact from the name to the answer in a hybrid

Worker W2, round 12, 8 Dec 2026. Ordered by the coordinator after P-11 (candidate H3-C1 of `round12/proposals/H3.md`, as narrowed in `round12/archive.md` and by the checks `round12/checks/K2-on-H.md`, `K3-on-H.md`). Cap: 3,000 GPU-seconds. Forward passes only; nothing is fitted.

Status of this file: frozen (see its last line); it was a draft until then. Sections 1 to 10 and the probabilities of section 11 are written before any pass on the real model. The smoke (section 12) may change only the budget of section 10 and code that failed to run; anything else it changes is listed in section 12.

## 1. The question

`Qwen/Qwen3.5-4B` has 32 layers. Eight are softmax attention layers (3, 7, ..., 31). The other 24 are recurrent (Gated DeltaNet): each token updates a state that later tokens read, after a convolution of kernel 4 over the same branch's inputs. A fact about a named entity has to get from the name's tokens to the position that answers. Which of the two wires takes it there: the recurrent state, or attention?

The context half of H3-C1 is in print (arXiv 2609.04434, 2611.01909) and is here only as a reference group. The open half is recall from the weights and recall of a fact taught by a LoRA fit.

## 2. Model, code and adapters

- Model read offline, safetensors, bf16, one card. Code: `cut.py` (the cuts), `check21.py` (implementation checks), `items21.py` (items), `run21.py` (readings), `analyse21.py` (every number of the result). The LoRA slot and the worlds are W4's V-17f code, copied unchanged (`lib.py`, `libq.py`, `v17.py`, `world.py`, `b17.py`, `fitb.py`, `known.py`).
- Adapters, W4's files, read only, none fitted here: the value-loss fit `o49/tests/P-9/results/q4/adapters/T17_w4_f0.safetensors` (world 4, 204 steps; W4's refit of V-17f's deleted T fit, same call and same final loss), and the verdict fits `round11/premise/V-17f/results/q4/adapters/V_w4_f0.safetensors` and `V_w4_f1.safetensors`. Each reading stores the first 16 hex digits of the file's SHA-256.

## 3. Groups and items

Every prompt carries a **neutral clause** with an invented name: `"<Z> asked this."` It sits before the question for half of the items and between the question and the instruction for the other half (by a hash of the item). The invented name Z has exactly as many tokens as the item's name and is built from the lab's first-name and last-name lists; it is the **null site**. The relation's words are never a cut site.

- **W, known facts.** PopQA questions that the bare 4B answered right closed-book in W4's `known_99.json` (952), kept if the subject occurs once in the question and has 2 to 7 tokens (678 candidates). Prompt: the chat form of `"<question> Reply with the answer only."` with the clause. **Selection, by the bare model with no cut:** an item is eligible if its greedy reply (8 tokens) holds an accepted answer and the reply to the same prompt with the subject replaced by another invented name of equal length does not. 300 eligible items are drawn by a fixed seed. The swap condition removes questions the model answers right without knowing the subject. The 31 candidates with a subject of 8 or 9 tokens are the **dev items** of the smoke and are never in W.
- **FV, a taught fact read as a value.** World 4 of V-17f: 64 invented people, three attributes each, 192 facts. The question in chat form with the clause; adapter `T17_w4_f0` on at every position; right if the greedy reply (8 tokens) holds the true value.
- **FJ, a taught fact under a verdict fit.** The same 192 facts, the topic's reading: the reply is forced to start with `"<name> <stem>"`, the adapter (`V_w4_f0`, then `V_w4_f1`) is on at the name's tokens alone, and the 32 values of the attribute are scored by their first token at the next position ("first of 32"). Right if the true value scores strictly above the other 31. The name occurs twice (in the question and at the start of the reply): both occurrences are the name site, and the clause carries two invented names (`"<Z1> and <Z2> asked this."`), one as long as each occurrence, which together are the null site. Units: 2 fits x 192 facts.
- **C, the reference.** 150 notes of eight invented people, one row each (`"- <name> is based in <city>."`), and a question about one of them, with the clause. Bare model, greedy reply. Four sites: the name in the question, the clause's invented name (its null), the target's row in the note, and another row of the same number of tokens (the row's null). All-layer cuts only. C carries no label of the test and does not enter the kill line.

## 4. The cuts

M is the set of token positions of the site. Positions the model generates are never in M.

- **R-cut (the recurrent write), in a recurrent layer.** The layer is computed twice with the model's own kernel. In the second pass the positions of M make no update of the state (their decay is set to 1 and their write gate to 0, which the kernel check shows is the same as removing them from the sequence), and their inputs are zeroed inside the convolution windows of other positions. Every position outside M from M's first token on takes its output from the second pass: it reads a state the name never wrote into and a convolution window without the name. **Inside a multi-token name** the positions of M take their outputs from the first pass: the name's tokens see each other's writes and the name's own residual stream is untouched (K2's rule). The convolution is cut, not reported as a leak (K3; K2 allowed either).
- **A-cut (attention), in a softmax layer.** A query position outside M cannot attend to a key position in M. Name tokens still attend to each other.
- **Both (RA).** Both cuts in every layer. Then nothing computed at M reaches any position outside M; `check21.py` tests this exactly.
- "Over all layers": the R-cut in all 24 recurrent layers, the A-cut in all 8 softmax layers. "By thirds": layers 0-9, 10-20, 21-31 (the topic's thirds), the cut only in the layers of its kind inside the third.

What the cuts cannot separate, stated now. (a) They remove everything the name's positions hold, the entity's identity as well as its attribute. The test names the wire that carries what the answer needs from the name's tokens. (b) Each cut is at the source edge only. Under the R-cut a softmax layer may still copy from the name to a neighbouring position, from where the recurrent state carries it on; under the A-cut the recurrent state may hand the content to a later position that attention then reads. So RECURRENT means "without the name's own writes into the state the answer is lost", not "attention plays no part further on"; and likewise for ATTENTION. (c) The R-cut acts in 24 layers and the A-cut in 8. The null answers for damage of the same size at the same number of positions, not for the number of layers.

## 5. Arms

For W, FV and FJ, 19 arms on the same items: intact; at the name and at the null, R, A and RA over all layers (6); at the name and at the null, R and A in each third (12). For C, 13 arms: intact and R, A, RA at each of its four sites. One code path for every arm, the intact arm included (K2): the replaced forward functions with an empty cut. Greedy replies run the whole sequence again at each new token with the cut in place (no cache), in batches of prompts of equal length (no padding).

## 6. Scores

- A **unit** is an item under a fit. **Intact-correct**: right in the intact arm. **Share kept** by an arm: intact-correct units still right under it, over intact-correct units.
- Intervals: 2,000 bootstrap draws of the items (FJ: of the facts, both fits drawn together), 2.5 and 97.5 centiles, seed 21, the same draws for every arm of a group.
- Beside (K2), no label reads it: the change in log-probability of the intact reply's first token (FJ: of the true value's first token), and the share of units whose first token is unchanged.

## 7. Validity

1. **Implementation, before anything else** (`check21.py` on the real model, in the smoke): with no cut the replaced forward reproduces the model's own logits (largest difference at most 0.02 in bf16, and every first token the same); with both cuts in every layer, other tokens at M change no logit outside M (at most 0.02), while without a cut and with either cut alone they do; the name's own last hidden states are unchanged by the R-cut; an adapter at M alone under both cuts leaves the bare model's logits outside M. If a line fails, no reading runs.
2. Per group, in this order; a failure makes the group **NOT A TEST**:
   - at least 60 intact-correct units;
   - **nulls**: each of the three all-layer cuts at the null site keeps at least 85%;
   - **took**: the joint cut (RA, all layers) at the name keeps at most 10%.
3. A third's number is read only if the same cut in the same third at the null keeps at least 85%.

## 8. Outcomes, fixed now, each with the sentence it licenses

Read per group (W, FV, FJ) from the all-layer cuts at the name. "Removes most": keeps at most 30% and the interval's upper end is under 40%. "Leaves most": keeps at least 70% and the lower end is above 60%.

| Label | Rule | Sentence |
|---|---|---|
| RECURRENT | R-cut removes most, A-cut leaves most | In this hybrid the fact goes from the name's tokens to the answer through the recurrent state: with the name's writes into the state cut, most right answers are lost, and with attention to the name cut, most stay. |
| ATTENTION | A-cut removes most, R-cut leaves most | In this hybrid the fact goes from the name's tokens to the answer through the softmax attention layers: with attention to the name cut, most right answers are lost, and with the name's writes into the recurrent state cut, most stay. |
| REDUNDANT | both leave most (and the joint cut took) | Either wire is enough: with one of them cut at the name most right answers stay, and with both cut they are lost. |
| BOTH NEEDED | both remove most | Neither wire is enough alone: with either one cut at the name most right answers are lost. |
| NOT READABLE | anything else, validity held | The cuts took and the nulls held, but the shares kept do not separate the wires by the frozen lines; the numbers are reported and no wire is named. |
| NOT A TEST | a validity line failed | Nothing is said about the wires for this group. |

BOTH NEEDED is my addition to the order's four. Without it "each cut alone removes the answer" would be filed under NOT READABLE, though it is a clear reading and the opposite of REDUNDANT. If the coordinator rules it out, those cases read NOT READABLE; no other label moves.

**F** takes the label that FV and FJ share; if they differ, F is SPLIT and each is reported under its own sentence.

**The kill line (H3-C1's open half), read on W and on each of FV and FJ.** The claim "recall goes by the recurrent state, not by attention" is **dead** for a group if the R-cut keeps 70% or more, or if the A-cut removes as much as the R-cut (the interval of kept-under-A minus kept-under-R reaches zero or below). Its crossed form **holds** for a group only under the label RECURRENT. A group that is NOT A TEST gives no reading of the line. "The same holds for a taught fact" needs F.

**C beside.** The shares at its two sites and their nulls, and the label rule applied as a description with a took line of 25% (one row of eight by chance is 12.5%). The claim's weaker form (the R-cut costs recall from the weights three times what it costs retrieval from a context, each net of its null) is reported as two numbers and not judged.

**Also beside, no label:** the thirds; W by relation, by the name's number of tokens, by where the clause sits and by the distance from the name to the answer position; FV and FJ by attribute and by where the clause sits; FJ by fit.

## 9. The raters' changes

Where K2 and K3 agree, taken as binding: the null is not the relation's tokens; a line showing the cuts took (the joint cut leaves W at 10% or less); the convolution is dealt with; C is cut at the value's row as well as at the question's name; the outcomes and their sentences are written before the run.

K2's seven: (1) C at two sites: done. (2) A kill line for both halves: section 8, W and F. (3) A null of the same kind, an irrelevant name of equal token length: done. (4) The took line: section 7. (5) The R-cut defined inside the span: section 4. (6) One code path, its agreement with the stock forward stated, and a continuous reading: sections 5, 7, 6. (7) Report by where the name sits; drop or measure the filler panel: see below.

K3's six: (1) a neutral inserted clause as the control span: done. (2) C at the value's row: done. (3) The joint cut with a completeness line: section 7. (4) A C-near arm: see below. (5) Three outcomes before the run: section 8. (6) The convolution cut with the state: section 4.

Where they differ, and my choice:
- **The null.** K2: an irrelevant name of equal length. K3: a neutral inserted clause. Both at once: an invented name of equal length inside an inserted neutral clause, as the order says.
- **The convolution.** K2 allowed "cut or report the reach"; K3 asked for the cut. Cut: a leak of three tokens would cover most of the distance from a name to the end of a short question.
- **The filler panel (H3) and C-near (K3).** Neither is run. The order makes C a reference only and the cap is 3,000 seconds. In their place, at no cost, the main numbers are split by where the clause sits and by the name's distance to the answer (K2's point 7); the clause between question and instruction lengthens that distance by its own length.
- **Thresholds.** K2 asked for the took line at 10%, K3 for "completeness" at the same figure: 10%. H3's 70% for the kill line is kept.

## 10. Budget and order

- One pre-freeze smoke unit: `check21.py`, then all 19 arms on the 31 dev items (bare model). It counts in the cap. Its timings set the estimate below before the freeze.
- One scored unit, `main`: W (selection, then 19 arms on 300), FV (19 arms on 192), FJ (2 fits x 19 arms, one pass each), C (13 arms on 150). Estimate from the smoke (3 to 4 s per arm on 31 items of many lengths, 20 to 30 s per load): W about 250 s, FV about 150 s, FJ about 80 s, C about 220 s; about 700 s in all, unit limit 1,800 s. With the smoke's 104.7 s the test should end near 800 of 3,000 GPU-seconds.
- A reading that fails on a code error is fixed and run again once if the ledger stays under the cap; the failure is reported. An analysis bug: stop and report. No arm, item or threshold changes after the freeze.
- Card 0 as guest, turns with W1; 16 GB of host memory available and 10 GB of disk free before a launch; units `w2-v21-<block>` with their own log and exit file.

## 11. My probabilities, before any pass on the real model

| | RECURRENT | ATTENTION | REDUNDANT | BOTH NEEDED | NOT READABLE | NOT A TEST |
|---|---|---|---|---|---|---|
| W | 0.28 | 0.05 | 0.20 | 0.07 | 0.28 | 0.12 |
| FV | 0.25 | 0.05 | 0.15 | 0.06 | 0.27 | 0.22 |
| FJ | 0.33 | 0.05 | 0.17 | 0.06 | 0.27 | 0.12 |

- The kill line on W: dead 0.42, crossed form holds 0.28, neither 0.18, no reading 0.12.
- F reads RECURRENT in both FV and FJ: 0.18.
- Why not higher for RECURRENT: each cut is at the source edge, and one hop by the other wire may be enough (section 4, b). Why not lower: three layers in four are recurrent and the name is a few tokens from the answer.
- NOT A TEST for FV is mostly the risk that too few replies are right with the clause in the prompt (the fit never saw it); for W, that a sealed subject still leaves over 10% right.
- C, the reference: at the row the A-cut removes most 0.75 and the R-cut leaves most 0.60; at the question's name the R-cut removes most 0.50.

## 12. Pre-freeze record

Before this draft: code tests on the CPU only (`tiny.sh`: a random four-layer model through the real scripts; `analyse21.py --selftest`: nine planted worlds, each with its label and kill-line reading, a group with too few intact units, and a planted reference group). No pass on the real model.

The draft with sections 1 to 11 was committed at 663080d before the smoke. The smoke (unit `w2-v21-smoke`, 20:47 to 20:49, 104.7 GPU-seconds, peak 8.1 GB):

- `check21.py` on the real model, every line held (`results/q4/check21.json`): the kernel check 1.5e-08; with no cut the replaced forward differs from the model's own logits by 0.0 and gives the same first token on 118 of 118 prompts; with both cuts in every layer, other tokens at M change the logits outside M by 0.0 (without a cut by at least 16.1, with the R-cut alone 13.4, with the A-cut alone 12.6, so the check could have failed); the name's own hidden states under the R-cut 0.0; an adapter at M under both cuts 0.0; an adapter elsewhere 0.0.
- Every arm ran on the 31 dev items (subjects of 8 or 9 tokens, no swap selection, never in W). I saw their counts of right replies, of 31: intact 28; at the name R 8, A 25, RA 1; at the null R 28, A 28, RA 30; thirds between 25 and 29. These are not scored and no rule above was changed after seeing them. The probabilities of section 11 are those of 663080d, unchanged; having seen the dev counts I would now put RECURRENT higher for W, which is why they were committed first.
- Changed after the smoke: the budget line of section 10 and this section. No code changed.

**FROZEN 8 Dec 2026, 20:49.** The code is that of the freeze commit.
