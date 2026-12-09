# P-11 addendum 3 (8 December 2026, 19:17): where is the city of work held?

Ordered by the coordinator with the ruling on arm b (a746853). **Everything here is added after arm b's result**; no
label depends on it and none is given. Committed before the reading is run. Arm b's two fits at 1,632 steps
(`long_Vb_w11_f0`, `long_Vb_w11_f1`); no arm-a fit beside, because arm a's adapters were deleted with the result.

## 1. What is known (and seen by me)

At the name the base model reads the birth city for either question and never the city of work (RESULT.md,
sections 3 and 5). With the fit at every position the forced answer start does not give the city of work either:
asked "works in" it is first of 32 in 2.3% and above a never-shown city in 48.4% (41.3–55.5)
(`analysis_expl.json`). The verdict tells the two cities apart with the fit everywhere (T 98.0%), not at the name
alone (56.0%) and partly without the name (63.6%); I have not seen those three split by relation.

## 2. The reading (`read11c.py`, one inference pass)

The fit acts at one group of positions, the base model elsewhere:

- **VAL**: the value's tokens (statements only; the forced answer start has no value in it);
- **REL**: the relation's words. In a statement: the sentence's tokens with a letter, outside the name and the value.
  At the forced start: the question's and the stem's tokens with a letter, outside the name and the last position;
- **E**: the last position;
- **notN**: everywhere but the name; **all**: everywhere (read again; compared with the stored pass).

The name alone, everywhere but the name and everywhere exist already for the verdict (addendum 2), the name alone
and everywhere for the forced start.

Scores, pooled over the two fits, intervals as in the plan:

- **Forced answer start**, split by the relation asked: for the city of that relation and for the person's other
  city, first of 32 and above a never-shown city; own above other.
- **Verdict** on the 768 judge statements, for all pairs and split by the statement's relation: T (true above
  crossed), U (true above never-shown), X (crossed above never-shown), the margin difference, the share of True;
  beside each T, addendum 2's word.

## 3. The sentence each outcome may carry (fixed now)

The city of work **as a value** (forced start, asked "works in"):

- If, at REL, E or notN, the city of work gains over the bare model against never-shown cities (interval above
  zero) and scores above the birth city in more than half (interval above 50%): "the city of work is readable
  when the fit acts at [that placement]: it is held there, not at the name."
- If at no placement, everywhere included: "the fit never makes the base model give the city of work as a value;
  it is held only as something the verdict uses." What I have seen with the fit everywhere points this way.
- Above never-shown cities but not above the birth city: the numbers, no sentence.

The city of work **in the verdict** (statements about the city of work, T):

- One placement alone reaches 70% with its interval above 60%: "the verdict's hold on the city of work is reached
  through [the value's tokens / the relation's words / the last position] alone."
- No single placement, but everywhere-but-the-name does: "it is held outside the name, over several positions; no
  single place."
- Only everywhere does: "it needs the name and other positions together; this reading names no place."
- If the statements about birth reach the line at the name alone and those about the city of work do not: "for the
  verdict too, the name carries the birth city only."

Limits fixed with the sentences: a placement alone tests whether it is enough, not whether it is needed; the
groups differ in size (the token counts are written to the file); a placement whose U has no interval above 50% is
blind and its T says nothing; one world, two fits.

My probabilities: the city of work readable as a value at some placement 0.15, at none 0.70, between 0.15. In the
verdict: one placement alone 0.30 (the last position most likely), outside the name only 0.20, only everywhere
0.50.

## 4. Budget, files

Planned 200 GPU-seconds; ledger 9,586.5 of 11,500. Card 0 in my turn; 10 GB free disk checked before the run
(coordinator's line for this run). Output: `results/q4/reads/long_place_*.json`, `results/analysis_added.json`
(`analyse11c.py`, the frozen analysis's scoring functions). After it the two adapters are deleted.

The CPU chain runs the new reader and analysis on the random model and passes.
