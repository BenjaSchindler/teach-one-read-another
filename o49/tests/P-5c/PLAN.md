# P-5c: is it the number of words or whether the model knows the name?

**Status: FROZEN on 8 Dec after the known-name check and before any fit. Sections 1 to 8 are as drafted before
the bare model was asked anything (commit 8226bc3) and are not changed; section 9 was added at the freeze.**

Worker W3. Order: the coordinator's message of 8 Dec after P-5b's ruling (a1035fe; O-49's nineteenth addition).
Lines of the order are marked **[order]**. Read before this plan: `../P-5b/PLAN.md`, `../P-5b/RESULT.md`. The
code is P-5b's, copied; what changed is listed in section 6.

## 1. The question

P-5b: on Qwen3.5-4B the write at the name is there for one-word values that are real cities, subjects and
companies (V-17f +27.5 points over the scrambled fit; cell ii +15.2) and absent or faint for two-word values made
up from common words (cell i +0.9; P-5 +4.4). Word count and familiarity changed together. P-5c fills the two
missing corners, both with a pool of 32 values per attribute as in V-17f and cell i **[order]**:

| | one word | two words |
|---|---|---|
| **known to the bare model** | V-17f (worlds 4, 5): +26.3 to +29.2, WRITTEN | **cell iii**, world 9 |
| **invented** | **cell iv**, world 10 | P-5b cell i (world 7): +0.0, +1.7, NOT WRITTEN |

## 2. The cells

Both: 64 invented people of P-5's name stream, three attributes, 32 values per attribute, each value true for two
people and shown false with six (192 facts, 768 statements), W4's wordings and recipe exactly as in P-5b: rank 64
on 248 maps, 816 steps, batches of 16 invented statements by fact + 16 known-fact statements in two parts.
Per cell: two verdict fits (V_0, V_1), one scrambled fit (R_0), one value-loss fit to its 17 passes (T17)
**[order]**.

- **Cell iii, world 9 [order]:** real cities and towns, fields of study and companies whose names are two words
  (`cands.py`, written by hand before any model saw them), admitted by the rule of section 3.
- **Cell iv, world 10 [order]:** made-up one-word names, no real word: an onset, a vowel, a middle and an ending
  per attribute (town-like, field-like, firm-like endings; `cands.py: invented`), kept if in neither system word
  list and admitted by the rule of section 3. **They take two or three tokens**, the same counts as the values of
  cells i and iii, so that the comparisons with cell i (word count: iv against i; familiarity: iii against i) are
  between values of the same number of tokens. One-token made-up names are not used: the 14 to 18 per attribute
  that the generator gave are pieces of real names ("Dav", "Kor", "Vox"), which is another kind of value.

Tokens per value are reported for every corner **[order]**. V-17f's values are one token in nearly every case, so
in the one-word row the number of tokens moves with familiarity; that is said with any sentence about that row.

## 3. Known and invented: the check and the rule of admission [order]

One process on the card, the bare model, thinking off, no adapter (`knowncheck.py`). Per value:

- **yes**: the score of "Yes" minus "No" at the reply start to: birth `Is there a real city or town called "{v}"?
  Answer Yes or No.`; major `Is "{v}" an established academic field of study? Answer Yes or No.`; employer `Is
  there a real company called "{v}"? Answer Yes or No.`
- **done** (two-word names): the greedy reply (8 tokens) to `Complete the name of the <city or town | field of
  study | company> that begins with "{first word}". Reply with the full name only.` starts with the whole name.

Rule, fixed now:

- **A two-word name is known** if yes > 0 **and** done. The second part asks that the first word alone brings the
  whole name back: the pair is one thing to the model, not two words it accepts.
- **A made-up name is invented** if yes < 0.
- Then, in the order of the candidate lists: the first word is one token after a space (two-word names); the name
  takes two or three tokens; the first token differs from every first token already kept in the cell. A world
  draws 32 per attribute from what is kept.
- An attribute with fewer than 32 kept: I add candidates of the same kind and ask again, before the freeze. No
  fit exists then, so nothing scored can steer it.

The same two readings are taken on the values of the two corners that exist (V-17f's 96 values, cell i's 96) and
reported per corner: how many are "known" by the same rule. If cell i's made-up pairs pass as known at a high
rate, the axis is not what I call it, and the result says so.

## 4. Readings and labels (P-5b's, unchanged)

Readings as in P-5b **[order]**: first of the attribute's 32 values at the name alone (the record), the whole
value, the free reply, the new wording, everything but the name, the control span, the second token given the
first (in cell iv this is the name's second token, not a second word), the verdict by position, T17 everywhere
and at the name. Validity per cell: both verdict fits at 0.90 or more on the held-out wording and T17 everywhere
at 0.50 or more; else the cell is NOT READABLE.

Record label per cell (frozen in P-5): **WRITTEN AT THE NAME** if V minus R is 10 points or more on both verdict
fits with both 95% intervals above zero (10,000 bootstrap draws over the 64 people); **NOT WRITTEN** if under 5
on both; **IN PART** otherwise.

**The joint label [order]**, from the two record labels, with V-17f (known, one word: WRITTEN) and cell i
(invented, two words: NOT WRITTEN) as the other corners:

| cell iii (known, two words) | cell iv (invented, one word) | joint label and its sentence |
|---|---|---|
| WRITTEN AT THE NAME | NOT WRITTEN | **FAMILIARITY**: the fit writes a judged value at the name when the model knows the name, whatever its number of words |
| NOT WRITTEN | WRITTEN AT THE NAME | **WORD COUNT**: the fit writes one-word values at the name, known or not, and not two-word values |
| NOT WRITTEN | NOT WRITTEN | **BOTH**: the write needs a known name of one word; either change alone removes it |
| WRITTEN AT THE NAME | WRITTEN AT THE NAME | **NEITHER ALONE**: each change alone leaves the write; only made-up two-word values lose it |
| any pair with an IN PART | | **NOT SEPARATED** (my addition, so that the rule is complete): no name; each cell's gain is given as a share of V-17f's |
| a cell NOT READABLE | | **NOT READABLE** |

Beside, in no label: tokens per value per corner; the known-name rates per corner; each corner's mean gain and
its share of V-17f's; T17 at the name per corner and the ratio of V's gain to T17's; the verdict by position;
the softer scores. **One reading on files that exist (P-5b's cell ii, no card):** the record's gain over R for
facts whose value is one token and for facts whose value is two or more tokens (known one-word values, one
owner), with intervals over people. It is declared here and has no label; it is the only place where the number
of tokens moves alone.

## 5. No dev stage; the stops

The recipe took at 816 steps on this model in every earlier cell. Stops as in P-5b: a cell's V_0 under 0.90 on
the held-out wording stops that cell (NOT READABLE; the other runs); a fit with a non-zero status is not
restarted without a look at its log, exit 137 never; before each block the ledger plus the block's estimate at or
under 8,000. The budget's remainder is not spent on an arm that this plan does not name.

## 6. What changed in the code (P-5b's files, copied)

New: `cands.py`, `mkwords2.py` (tokenizer and word list, CPU), `knowncheck.py` (the bare model's two readings),
`admit.py` (the rule of section 3 -> `words2.json`), `joint2.py` (the joint label of section 4, the corners, the
tokens per corner, the split of cell ii by tokens). `v17.py`: two more kinds of world, `pool2k` (world 9) and
`pool1n` (world 10), both pools of 32 drawn from `words2.json`. Nothing else. The chain is run on the CPU with
the random four-layer model before the freeze (`tiny.sh`), and `joint2.py --selftest`.

## 7. Rival readings and controls

| Rival reading | Control |
|---|---|
| "Known" names differ from made-up ones in more than being known: their first token is frequent and predicts the rest | that is what familiarity is here; the check's two parts are reported apart, per corner |
| A "Yes" is not knowledge | the completion test for two-word names; the same readings on cell i's made-up pairs |
| Cell iv differs from V-17f in tokens per value, not only in familiarity | cell iv is compared with cell i at equal tokens (word count); the split of cell ii by tokens; said with every sentence on the one-word row |
| Cell i's values are made of real words, cell iv's of none: "invented" is two things | said; the label speaks of the names used |
| A cell differs by its people | every label is V minus R inside the cell; two fit seeds; one world per corner is a limit |
| "Not written" because the reading is blind or the fit did not take | T17 and its line per cell, the ratio to T17's gain at the name; the took line |

## 8. Budget and probabilities

Cap **8,000 GPU-seconds [order]**; ledger `results/gpu_time.json`. Card 1 as W4's guest (turns of 45 minutes at
most), user units, one long wait per unit. From P-5b's measured times:

| block | what | estimate | unit limit |
|---|---|---|---|
| kcheck | the bare model's readings on about 1,000 names | 150 | 600 |
| fa (per cell) | V_0, R_0 | 1,540 | 2,300 |
| fb (per cell) | V_1, T to 204 steps | 850 | 1,500 |
| read (per cell) | four adapters and the bare model | 700 | 1,100 |

Total about 6,330. My probabilities:

| | WRITTEN | IN PART | NOT WRITTEN | NOT READABLE |
|---|---|---|---|---|
| cell iii (known, two words) | 0.45 | 0.30 | 0.20 | 0.05 |
| cell iv (invented, one word) | 0.20 | 0.30 | 0.45 | 0.05 |

Joint: FAMILIARITY 0.25, WORD COUNT 0.05, BOTH 0.10, NEITHER ALONE 0.10, NOT SEPARATED 0.42, NOT READABLE 0.08.
Split of cell ii by tokens: the one-token facts gain 5 points or more over the others 0.45; the reverse 0.15.

## 9. The freeze: the check, the admitted names, the worlds

**The check** (`results/q4/known_check.json`, 47 GPU-seconds, status 0). Names with yes > 0 / that complete / both:

| asked | birth | major | employer |
|---|---|---|---|
| candidates, real two-word names | 89 / 62 / 61 of 94 | 95 / 55 / 55 of 96 | 83 / 59 / 57 of 86 |
| candidates, made-up one-word names (yes > 0) | 32 of 494 | 0 of 457 | 115 of 506 |
| V-17f's values (yes > 0) | 32 of 32 | 32 of 32 | 32 of 32 |
| P-5b cell i's made-up pairs | 9 / 0 / 0 of 32 | 11 / 0 / 0 of 32 | 17 / 0 / 0 of 32 |

The bare model says "Yes" to 37 of cell i's 96 made-up pairs and completes none of them from the first word. So
the yes question alone does not separate the corners; the completion does. Cell iii's names pass both; cell i's
pass the second never. For one-word names there is no completion test: V-17f's values are all "Yes", cell iv's
are all "No" by admission. That asymmetry is said with the result.

**Admitted** (`admit.py` -> `words2.json`, rule "plan section 3"; the three lists are walked in turn, so that no
attribute takes the first tokens of another): real two-word names 61, 55, 56; made-up one-word names 112, 139, 89.
No candidate was added after the check.

**The worlds** (`checkworlds.py`, the real tokenizer): world 9 (cell iii) and world 10 (cell iv), 32 values per
attribute drawn from the admitted names, each true for two people and shown false with six; 96 first tokens all
different in each world; no name part is a value word. Tokens per value:

| corner | two tokens | three tokens | one token |
|---|---|---|---|
| cell iii (known, two words), world 9 | 92 | 4 | |
| cell iv (invented, one word), world 10 | 50 | 46 | |
| P-5b cell i (invented, two words), world 7 | 64 | 32 | |
| V-17f (known, one word) | in `words2.json`, given in the result | | nearly all |

Cell iii's values are nearly all two tokens, so the split by tokens inside cell iii will not be made (fewer than
24 facts in a class); the split inside cell iv (two against three) and inside P-5b's cell ii (one against more)
stand.

People's names against every earlier world: world 9 shares none; world 10 shares three ("Sennur Goia" with V-17's
world 0, "Siemowit Narasaka" with V-17's world 4, "Roswita Pasal" with V-17's world 99). Every fit starts from the
base model and no adapter of those worlds is read here, so nothing carries over: kept. Worlds 9 and 10 share none.

Two things about the admitted names that I see and do not change, since the rule was fixed first: a few made-up
names are short strings of two tokens ("Voxz", "Parv", "Kox") and one, "Deva", is a word in other languages; one
admitted town, "Half Moon", is the start of a longer name.

**Code test.** `tiny.sh` (random four-layer model, worlds 92 and 93, both cell kinds, the analysis of each, the
joint reading with the split by tokens) ended with status 0; `analyse5.py --selftest` 7 of 7; `joint2.py
--selftest` 8 of 8. The test ran with the tokenizer's part of the rule alone; `words2.json` was then written again
by the full rule.

**Budget from here:** ledger 47; two cells at about 3,090 each; total about 6,230 of 8,000.
