"""V-24d: do the frozen lines decide anything? Made-up readings, no lab data, before the freeze.

    python power.py   -> results/power.json

A made-up world has 48 scored people x 3 facts, 2 fits; every fact is a draw at a level (the two maps are taken as one
read, which is the careful side). Levels as in the earlier tests: null 4%, own 20% (and a weak case, own 12%).
Part 1: the predicted arm's level is null + share x (own - null); the label is read on two worlds as analysed.label1.
Part 2: the rotation's level is the ridge's + delta; the facts of the two arms agree with probability `same` (paired
arms: the same people and differences), the label as analysed.label2 (controls taken as met).
"""
import json, os

import numpy as np

from analysed import label1, label2

N, FITS, REPS = 144, 2, 4000


def draw(rng, p, like=None, like_p=None, same=0.0):
    """A 0/1 reading at level p; with `like` (an arm at level like_p), a fact copies that arm's draw with probability
    `same` (made smaller when the levels do not allow it) and the other facts are drawn so that the level stays p."""
    if like is None or same <= 0:
        return rng.random((FITS, N)) < p
    same = min(same, p / like_p, (1 - p) / (1 - like_p))
    q = (p - same * like_p) / (1 - same) if same < 1 else p
    assert -1e-9 <= q <= 1 + 1e-9
    return np.where(rng.random((FITS, N)) < same, like, rng.random((FITS, N)) < q)


def main():
    rng = np.random.default_rng(2449)
    out = {"part_1": {}, "part_2": {}, "made_up": {"facts": N, "fits": FITS, "tests": REPS}}
    for own_p in (0.20, 0.12):
        for share in (1.0, 0.8, 0.6, 0.33, 0.15, 0.0):
            counts = {}
            for _ in range(REPS):
                shares, ok = [], True
                for _w in range(2):
                    own, nul = draw(rng, own_p), draw(rng, 0.04)
                    pred = draw(rng, 0.04 + share * (own_p - 0.04), like=own, like_p=own_p, same=0.5 * share)
                    go = float(own.mean() - nul.mean())
                    ok = ok and go > 0.03                               # stands in for the bound of the own gain
                    shares.append(float(pred.mean() - nul.mean()) / go if go > 0 else float("nan"))
                lab = label1(shares, ok, True)
                counts[lab] = counts.get(lab, 0) + 1
            out["part_1"][f"own {own_p:.2f} | true share {share}"] = {k: round(v / REPS, 3) for k, v in sorted(counts.items())}
    for same in (0.0, 0.5):
        for delta in (0.0, -0.02, -0.04, -0.08, -0.12):
            counts = {}
            for _ in range(REPS):
                diffs = []
                for _w in range(2):
                    ridge = draw(rng, 0.20)
                    rot = draw(rng, 0.20 + delta, like=ridge, like_p=0.20, same=same)
                    diffs.append(100 * float(rot.mean() - ridge.mean()))
                lab = label2(diffs, True, True)
                counts[lab] = counts.get(lab, 0) + 1
            out["part_2"][f"paired share {same} | true difference {round(100 * delta)} points"] = {k: round(v / REPS, 3) for k, v in sorted(counts.items())}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(os.path.join("results", "power.json"), "w"), indent=1)
    for part in ("part_1", "part_2"):
        for k, v in out[part].items():
            print(k, v)
    print("power exit 0")


if __name__ == "__main__":
    main()
