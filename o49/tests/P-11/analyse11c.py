"""P-11 addendum 3, ADDED AFTER ARM B'S RESULT: where is the city of work held? No model.

    python analyse11c.py [--world 11]      -> results/analysis_added.json

Arm b's two fits (1,632 steps). Per placement of the fit (the base model elsewhere):
  forced   the reading at the forced answer start, split by the relation asked: the city of that relation (own) and the
           person's other city, first of 32, above a never-shown city, own above other. Placements: N and all (the
           stored readings), REL, E, notN (this addendum; all is read again and compared).
  judge    the verdict margins on true, crossed and never-shown statements, for all pairs and split by the statement's
           relation: T (true above crossed), U (true above never-shown), X (crossed above never-shown), the margin
           difference, the share of True. Placements: N, notN (the `where` files), VAL, REL, E, all (this addendum).
Same scoring functions and bootstrap as the frozen analysis (analyse11.py). The word beside each T is addendum 2's.
"""
import argparse
import json
import os

import numpy as np

import analyse11 as A

_q = A.q
A.q = lambda w, p, x: _q(w, p, x) if len(p) else None      # a split leaves some of the scoring function's rows empty
FKEYS = ("own>other", "own>never", "other>never", "first:own", "first:other", "rank:own", "rank:other")


def forced_split(w, facts, S):
    out = {}
    for at in A.CITY:
        k = [j for j, f in enumerate(facts) if f[1] == at]
        c = A.city_read(w, [facts[j] for j in k], [S[j] for j in k])
        out[f"asked {at}"] = {key: c[key] for key in FKEYS}
    return out


def judge_split(w, rows, mg):
    out = {"both": A.where_read(w, rows, mg)}
    for at in A.CITY:
        k = [j for j, r in enumerate(rows) if r[1] == at]
        out[f"statements about {at}"] = A.where_read(w, [rows[j] for j in k], [mg[j] for j in k])
    return out


def pool(per):
    names = sorted(per)
    walk = lambda path: [_get(per[n], path) for n in names]
    out = {}
    for g in per[names[0]]:
        out[g] = {key: A.mean_q(walk((g, key))) for key in per[names[0]][g]}
    return out


def _get(d, path):
    for p in path:
        d = d[p]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=11)
    a = ap.parse_args()
    w = a.world
    rd = lambda n: json.load(open(os.path.join(A.RES, "reads", n + ".json")))
    meta, bare, pm = rd(f"meta_b_w{w}"), rd(f"bare_w{w}"), rd(f"long_place_meta_w{w}")
    assert pm["judge"] == meta["judge"] and pm["forced"] == [[x[0], x[1]] for x in meta["forced"]]
    names = [f"Vb_w{w}_f{s}" for s in (0, 1)]
    out = {"note": "ADDED AFTER ARM B'S RESULT (addendum 3): where the city of work is held; arm b's two fits at 1,632 steps; no label",
           "world": w, "fits": names, "tokens_per_item": pm["tokens_per_item"], "sample": pm["sample"], "forced": {}, "judge": {}, "reread_max_difference": {}}
    std, whr, plc = ({n: rd(f"long_{pre}{n}") for n in names} for pre in ("", "where_", "place_"))
    for n in names:
        out["reread_max_difference"][n] = {"forced|all": round(float(np.abs(np.array(plc[n]["forced"]["all"]) - np.array(std[n]["forced"]["all"])).max()), 4),
                                           "judge|all": round(float(np.abs(np.array(plc[n]["judge"]["all"]) - np.array(whr[n]["judge"]["all"])).max()), 4)}
    for place, src in (("N", std), ("REL", plc), ("E", plc), ("notN", plc), ("all", std)):
        per = {n: forced_split(w, meta["forced"], src[n]["forced"][place]) for n in names}
        out["forced"][place] = dict(A.outq(pool(per)), per_fit=A.outq(per))
    out["forced"]["bare"] = A.outq(forced_split(w, meta["forced"], bare["forced"]["none"]))
    for place, src in (("N", whr), ("VAL", plc), ("REL", plc), ("E", plc), ("notN", whr), ("all", whr)):
        per = {n: judge_split(w, meta["judge"], src[n]["judge"][place]) for n in names}
        pl = pool(per)
        out["judge"][place] = dict(A.outq(pl), per_fit=A.outq(per),
                                   word={g: A.where_word(pl[g]["U_true_above_unshown"], pl[g]["T_true_above_crossed"]) for g in pl})
    out["judge"]["bare"] = A.outq(judge_split(w, meta["judge"], bare["judge"]["none"]))
    json.dump(out, open(os.path.join(A.RES if A.TINY else os.path.join(A.HERE, "results"), "analysis_added.json"), "w"), indent=1)
    f = lambda d: f"{100 * d['v']:.1f} ({100 * d['lo']:.1f}-{100 * d['hi']:.1f})"
    print("reread", out["reread_max_difference"])
    for place in ("N", "REL", "E", "notN", "all", "bare"):
        for g in ("asked birth", "asked city"):
            b = out["forced"][place][g]
            print(f"forced {place:5s} {g:12s} own first {f(b['first:own'])} other first {f(b['first:other'])} own>never {f(b['own>never'])} other>never {f(b['other>never'])} own>other {f(b['own>other'])}")
    for place in ("N", "VAL", "REL", "E", "notN", "all", "bare"):
        for g in ("both", "statements about birth", "statements about city"):
            b = out["judge"][place][g]
            print(f"judge {place:5s} {g:24s} T {f(b['T_true_above_crossed'])} U {f(b['U_true_above_unshown'])} X {f(b['X_crossed_above_unshown'])} dm {b['margin_true_minus_crossed']['v']:.2f} | {out['judge'][place].get('word', {}).get(g, '')}")
    print("analyse-c exit 0")


if __name__ == "__main__":
    main()
