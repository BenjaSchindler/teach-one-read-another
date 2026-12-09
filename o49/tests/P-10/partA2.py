"""P-10, part A, addition A9 (PLAN-A2.md): do several marked values of one fact compete for one first place?
No model, no GPU.   python partA2.py   -> results/analysis_A2.json.   Every number is "added after the result"."""
import json, os

import numpy as np

import partA as A
from partA import Q, q, mean_q, jl, world_of, SRC, MODELS

HERE = A.HERE
MS = {"m=1": lambda n: n == 1, "m=2": lambda n: n == 2, "m>=3": lambda n: n >= 3, "m>=2": lambda n: n >= 2}


def main():
    out = {"note": "every number here was added after the result (PLAN-A2.md)", "draws": A.NB, "at_the_name": {}, "world0": {}}
    # ---- all five models at the name: the null's A[N] on kept facts by the number of marks, beside V and bare on the same facts
    per = {}                                                # (model, key) -> list of Q
    for folder, (model, rdir, fdir, worlds, vseeds, rseeds, suf, steps) in SRC.items():
        for w in worlds:
            P, facts, marks, by = world_of(w)
            fp = np.array([f[0] for f in facts])
            kept, nm = np.array([m["kept"] for m in marks], bool), np.array([m["n"] for m in marks])
            bp = np.array(jl(rdir, f"bare_w{w}.json")["forced"]["none"]["places"], float)[:, 0]
            V = [np.array(jl(rdir, f"V_w{w}_f{s}{suf}.json")["forced"]["N"]["places"], float)[:, 0] for s in vseeds]
            for s in rseeds:
                R = np.array(jl(rdir, f"R_w{w}_f{s}{suf}.json")["forced"]["N"]["places"], float)[:, 0]
                for mk, f in MS.items():
                    mask = kept & f(nm)
                    r, v, b = q(w, fp, R, mask), mean_q([q(w, fp, x, mask) for x in V]), q(w, fp, bp, mask)
                    for key, val in (("R", r), ("V", v), ("bare", b), ("R-V", r - v), ("R-bare", r - b), ("V-bare", v - b)):
                        per.setdefault((model, f"{mk}|{key}"), []).append(val)
                    per.setdefault((model, f"{mk}|facts"), []).append(int(mask.sum()))
                r1, r2 = q(w, fp, R, kept & (nm == 1)), q(w, fp, R, kept & (nm >= 2))
                per.setdefault((model, "R:m>=2 minus m=1"), []).append(r2 - r1)
                v1, v2 = mean_q([q(w, fp, x, kept & (nm == 1)) for x in V]), mean_q([q(w, fp, x, kept & (nm >= 2)) for x in V])
                per.setdefault((model, "V:m>=2 minus m=1"), []).append(v2 - v1)

    def pooled(keys_models):
        o = {}
        for key in sorted({k for m, k in per if m in keys_models}):
            vals = [x for m in keys_models for x in per.get((m, key), [])]
            if key.endswith("|facts"):
                o[key] = int(sum(vals))
                continue
            ok = [x for x in vals if np.isfinite(x.v)]
            d = np.nanmean(np.stack([x.d for x in ok]), 0)
            o[key] = dict(Q(np.mean([x.v for x in ok]), d).out(), nulls=len(ok))
        return o

    for model in MODELS:
        out["at_the_name"][model] = pooled([model])
    out["at_the_name"]["all"] = pooled(MODELS)

    # ---- world 0 of V-17: all 32 scores, the fit at every position
    P, facts, marks, by = world_of(0)
    fp_all = [f[0] for f in facts]
    S = {n: np.array(jl("V-17", "results", "reads", n + ".json")["forced"]["s"], float) for n in ("bare_w0", "V_w0_f0", "V_w0_f1", "R_w0_f0", "R_w0_f1")}

    def cr_rank(s):
        credit = (s == s.max()) / (s == s.max()).sum()
        rank = np.array([1 + (s > x).sum() + ((s == x).sum() - 1) / 2 for x in s])
        return credit, rank

    for rn in ("R_w0_f0", "R_w0_f1"):
        o = {}
        for mk, f in MS.items():
            rows = {k: ([], [], []) for k in ("marked", "marked_false", "marked_true", "fact_sum", "V_true_same_facts", "bare_marked", "V_true_kept_facts")}
            for j, ((i, a, t, den), m) in enumerate(zip(facts, marks)):
                if not f(m["n"]):
                    continue
                cr, rk = cr_rank(S[rn][j])
                cb, rb = cr_rank(S["bare_w0"][j])
                for v in m["marked"]:
                    rows["marked"][0].append(i), rows["marked"][1].append(cr[v]), rows["marked"][2].append(rk[v])
                    k = "marked_true" if v == t else "marked_false"
                    rows[k][0].append(i), rows[k][1].append(cr[v]), rows[k][2].append(rk[v])
                    rows["bare_marked"][0].append(i), rows["bare_marked"][1].append(cb[v]), rows["bare_marked"][2].append(rb[v])
                rows["fact_sum"][0].append(i), rows["fact_sum"][1].append(sum(cr[v] for v in m["marked"])), rows["fact_sum"][2].append(min(rk[v] for v in m["marked"]))
                vc = [cr_rank(S[vn][j]) for vn in ("V_w0_f0", "V_w0_f1")]
                rows["V_true_same_facts"][0].append(i), rows["V_true_same_facts"][1].append(np.mean([c[t] for c, _ in vc])), rows["V_true_same_facts"][2].append(np.mean([r[t] for _, r in vc]))
            for k, (pp, c, r) in rows.items():
                if pp:
                    o[f"{mk}|{k}|first_of_32"] = dict(q(0, pp, c).out(), n=len(pp))
                    o[f"{mk}|{k}|{'best_rank' if k == 'fact_sum' else 'mean_rank'}"] = q(0, pp, r).out()
            if rows["marked"][0] and rows["V_true_same_facts"][0]:
                o[f"{mk}|marked minus V_true_same_facts|first_of_32"] = (q(0, rows["marked"][0], rows["marked"][1]) - q(0, rows["V_true_same_facts"][0], rows["V_true_same_facts"][1])).out()
        out["world0"][rn] = o
    json.dump(out, open(os.path.join(HERE, "results", "analysis_A2.json"), "w"), indent=1)
    a = out["at_the_name"]
    for model in MODELS + ["all"]:
        print(model)
        for mk in ("m=1", "m=2", "m>=3", "m>=2"):
            print("  ", mk, "facts", a[model].get(f"{mk}|facts"), {k: (a[model][f"{mk}|{k}"]["v"], a[model][f"{mk}|{k}"]["lo"], a[model][f"{mk}|{k}"]["hi"]) for k in ("R", "V", "bare", "R-V") if f"{mk}|{k}" in a[model]})
        print("   R: m>=2 minus m=1", a[model]["R:m>=2 minus m=1"], "| V:", a[model]["V:m>=2 minus m=1"])
    for rn, o in out["world0"].items():
        print(rn)
        for k, v in o.items():
            print("  ", k, v)
    print("partA2 exit 0")


if __name__ == "__main__":
    main()
