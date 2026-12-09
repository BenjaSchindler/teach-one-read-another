"""P-11, EXPLORATORY (written after the frozen analysis and its labels were seen; no label depends on it).

The frozen analysis gave arm b's own-above-other by relation asked: 88% asked "born in", 16% asked "works in". This
splits the other quantities of the reading at the name the same way: per relation asked, the own city and the other
city against never-shown cities, first of 32 and mean rank. Same files, same scoring function, same bootstrap.

    python expl11.py            -> results/analysis_expl.json
"""
import json
import os

import analyse11 as A

W = 11
_q = A.q
A.q = lambda w, p, x: _q(w, p, x) if len(p) else None      # a split leaves some of the scoring function's rows empty
KEYS = ("own>other", "own>never", "other>never", "first:own", "first:other", "rank:own", "rank:other", "shown>never")


def split(facts, S):
    out = {}
    for at in A.CITY:
        k = [j for j, f in enumerate(facts) if f[1] == at]
        c = A.city_read(W, [facts[j] for j in k], [S[j] for j in k])
        out[f"asked {at}"] = {key: c[key] for key in KEYS}
    return out


def main():
    rd = lambda n: json.load(open(os.path.join(A.RES, "reads", n + ".json")))
    meta = {v: rd(f"meta_{v}_w{W}") for v in ("a", "b")}
    bare = rd(f"bare_w{W}")
    arms = {"a": ("Va_w11_f0", "Va_w11_f1"), "b": ("long_Vb_w11_f0", "long_Vb_w11_f1")}
    nulls = {"a": "Ra_w11_f0", "b": "long_Rb_w11_f0"}
    out = {"note": "EXPLORATORY, computed after the labels were seen: the reading at the name split by the relation asked (own = the city of the relation asked, other = the person's other city)",
           "world": W, "arms": {}, "null": {}, "bare": {}}
    for v, names in arms.items():
        for mode in ("N", "all"):
            per = {n: split(meta[v]["forced"], rd(n)["forced"][mode]) for n in names}
            pooled = {at: {key: A.mean_q([per[n][at][key] for n in names]) for key in KEYS} for at in per[names[0]]}
            out["arms"][f"{v}|fit at {'the name' if mode == 'N' else 'every position'}"] = dict(A.outq(pooled), per_fit=A.outq(per))
        out["null"][nulls[v]] = A.outq(split(meta[v]["forced"], rd(nulls[v])["forced"]["N"]))
        out["bare"][v] = A.outq(split(meta[v]["forced"], bare["forced"]["none"]))
    json.dump(out, open(os.path.join(A.HERE, "results", "analysis_expl.json"), "w"), indent=1)
    f = lambda d: f"{100 * d['v']:.1f} ({100 * d['lo']:.1f}-{100 * d['hi']:.1f})" if d["v"] <= 1 else f"{d['v']:.1f} ({d['lo']:.1f}-{d['hi']:.1f})"
    for name, blk in list(out["arms"].items()) + [("null " + k, v) for k, v in out["null"].items()] + [("bare " + k, v) for k, v in out["bare"].items()]:
        for at in ("asked birth", "asked city"):
            print(name, "|", at, "|", " ".join(f"{key} {f(blk[at][key])}" for key in KEYS))
    print("expl exit 0")


if __name__ == "__main__":
    main()
