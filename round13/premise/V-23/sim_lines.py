"""V-23, before the freeze: how often each rule for the three stronger attacks gives each label in made-up worlds
(analyse23.py's generator; nothing here is a result).     python sim_lines.py [draws] > sim_lines.txt
`as written`: K3's change 3 read literally: the main attack under its line, and at each stronger attack (one fold, 16
people) the upper bound of L minus the higher null under 8 points with both fits' points under 5, the verdicts kept,
no death. `ruled`: the label of analyse23.py (coordinator's ruling of 9 Dec: each stronger attack on its own fold, the
interval line on the three together, per attack the point under 8 and both fits together under half of F's share).
The generator's own noise in the anchor and in took (made-up levels on 16 people) is counted under `other`."""
import collections, sys

import numpy as np

import analyse23 as A

A.NB = 2000
A.LINES.update(took=0.90, sup_S=0.02, sup_H=0.05)
null = {"H0": 0.04, "H": 0.05, "S0": 0.0, "S": 0.04, "K0": 0.07, "K": 0.07}
late = {"H0": 0.04, "H": 0.05, "S0": 0.0, "S": 0.04, "K0": 0.5, "K": 0.5}
early = {"H0": 0.36, "H": 0.75, "S0": 0.17, "S": 0.7, "K0": 0.8, "K": 0.8, "N": 0.7, "allN": 0.36, "N23": 0.4}
anchor = {"H0": 0.04, "H": 0.6, "S0": 0.0, "S": 0.55, "K0": 0.8, "K": 0.8}


def world(L_=None):
    return {"L0": dict(late, **(L_ or {})), "L1": dict(late, **(L_ or {})), "F0": dict(early), "F1": dict(early), "R": dict(null), "B": dict(null, K0=0.04, K=0.04), "X": dict(anchor)}


N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
print(f"{N} made-up worlds per row, {A.NB} bootstrap draws each; shares of the worlds\n")
print("| world | as written: HOLDS | ruled: HOLDS | IN PART | DEAD | NOT SHOWN | other | main under its line | the three together under 8 | interval under 8 at stmt, late, fast |\n|---|---|---|---|---|---|---|---|---|---|")
for title, L_ in (("L closed under every attack", None), ("the confined attack opens L by 15 points", {"late:H": 0.20, "late:S": 0.19}),
                  ("the confined attack opens L by 25 points", {"late:H": 0.30, "late:S": 0.29}), ("every attack opens L by 6 points", {"H": 0.11, "S": 0.10, "stmt:HS0": 0.10})):
    rng = np.random.default_rng(100)
    c = collections.Counter()
    for _ in range(N):
        res = A.analyse(*A.made(rng, world(L_), ext=False))
        At = res["attacks"]
        c["written"] += At["main"]["state"] == "UNDER THE LINE" and all(At[k]["under_line"] and At[k]["store_kept"] and not At[k]["dead"] for k in A.STRONG)
        lab = res["label"].split(";")[0]
        c["HOLDS" if lab == "HOLDS" else "IN PART" if lab.startswith("IN PART") else "DEAD" if lab.startswith("DEAD") else "NOT SHOWN" if lab.startswith("NOT SHOWN") else "other"] += 1
        c["main"] += At["main"]["state"] == "UNDER THE LINE"
        c["pool"] += res["strong_pool"]["under_line"]
        for k in A.STRONG:
            c[k] += At[k]["under_line"]
    f = lambda k: f"{c[k] / N:.2f}"
    print(f"| {title} | {f('written')} | {f('HOLDS')} | {f('IN PART')} | {f('DEAD')} | {f('NOT SHOWN')} | {f('other')} | {f('main')} | {f('pool')} | {f('stmt')}, {f('late')}, {f('fast')} |")
