# V-24c: correction note, 9 December 2026, 10:37

Written and committed before the corrected pass, on the coordinator's ruling of 9 December (after my report of the
fault). The plan (`PLAN.md`, frozen at 7fe52af) is unchanged: no option, grid, selection set or line changes.

## The fault

`ceil.py` (part (ii), the ceiling) scores V-24's recipe beside the chosen one. The plan, section 6: "V-24's recipe
(its map, 5 → 5, every token, scale 4) is scored beside it in the same process on the same people." The constant
`BASE` held the moves as grid indices `[[1, 1]]`. Index 1 of the 2B's grid (3, 5, 7) is layer 5; index 1 of the 4B's
grid (5, 8, 11) is layer **8**, not 5. So the side arm that the first run scored under the name "baseline" is the
recipe V-24's map, 2B layer 5 → 4B layer 8, every token, scale 4.

## What it touched

- The side arm only: the "baseline" entries of `results/q4/ceil_V_w{4,5}.json` and `results/q4/ceil_T_w{4,5}.json`
  (each stores its recipe, moves `[[1, 1]]`), and the "baseline" entry of `results/choice_ceil_{V,T}.json` (the
  selection-table row of the same 5 → 8 recipe).
- Not the choice among the 144 recipes: `BASE` is not used by the rule of choice. Not the chosen recipes' scored
  numbers. Not part (i).

## What I had seen when I found it

The whole output of the first run (unit `w1-v24c-ceil`, 889 GPU-seconds, commit 69c0a75):

- Verdict fits: the rule chose V-24's map, 5 → 5, every token, scale 4, which is V-24's own recipe. Its levels on the 48
  scored people, about 17.6 (world 4) and 19.7 (world 5), and the 5 → 8 arm's (about 13.6 and 13.0).
- Value-loss fit: the rule chose the map on three times the names, 5 → 5, every token, scale 4. Its levels, about 23.6
  (world 4) and 17.0 (world 5), and the 5 → 8 arm's (about 17.4 and 16.5); the free replies of both.
- V-24b's arm (a) (V-24's recipe for the value-loss fit, same 48 people, another process): 18.30 and 17.88.

So the corrected pass is run knowing roughly what it will show.

## The fix

- `ceil.py`: `BASE` is `[[1, 0]]` (2B layer 5 → 4B layer 5). A flag `--fix` reads the chosen recipe from the existing
  choice file, chooses nothing, and scores the chosen recipe and `BASE` in one process on the 48 people of both worlds
  into `results/q4/ceilfix_T_w{4,5}.json`. Driver block `ceilfix` (value-loss only), about 120 GPU-seconds, entered in
  the ledger as `ceilfix:T:w4,5`. Checked on the CPU test run `d` through the real driver before the commit.
- Value-loss fit: the frozen reading (chosen minus V-24's recipe, paired, the same bootstrap draws) is taken on the
  corrected process alone. The first run's chosen levels and its 5 → 8 arm stay in the result beside, named as what
  they are, with no label. The figure against V-24b's arm (a) may be given beside, marked as across processes; no
  label rests on it.
- Verdict fits: the chosen recipe is V-24's own, so chosen minus V-24's recipe is zero by identity. It is written so,
  with the selection table (scale 4, 8, 16; one or two layers; every token or the last; map on one or three times the
  names). No new pass. The 5 → 8 arm stays beside, named as what it is.
- `analysec.py` is changed after this note to read the files as above; every number in `RESULT.md` still comes from
  `results/analysis.json`.

Nothing was deleted.
