"""P-10, EXPLORATORY (written after the verdict of parts B and C was read; in no label): what the free replies and
the continuations hold when scored on the value the fit marked True.   python expl.py -> results/analysis_expl.json"""
import json, os
import numpy as np
import partA as A
import w10 as W
from partA import q, mean_q

R = os.path.join(A.HERE, "results", "q4", "reads")
out = {"note": "EXPLORATORY: computed after the verdict; in no label"}
for w, fits in ((4, ("S_0", "S_1", "V_0", "V_1", "R_0", "bare")), (5, ("V_0", "V_1", "R_0", "bare"))):
    P, facts, marks, by = A.world_of(w)
    meta = json.load(open(os.path.join(R, f"meta_w{w}.json")))
    fp = np.array([f[0] for f in facts])
    for n in fits:
        r = json.load(open(os.path.join(R, (f"bare_w{w}" if n == "bare" else n.replace("_", f"_w{w}_f")) + ".json")))
        cfg = "none" if n == "bare" else "N"
        o = {}
        for src in ("free", "cont"):
            reps = r[src][cfg]
            o[f"{src}_holds_assigned"] = q(w, fp, [W.answered(x, W.POOL[a][den[0]]) for x, (i, a, t, den) in zip(reps, facts)]).out()
            o[f"{src}_holds_true"] = q(w, fp, [W.answered(x, W.POOL[a][t]) for x, (i, a, t, den) in zip(reps, facts)]).out()
            o[f"{src}_holds_another_shown"] = q(w, fp, [any(W.answered(x, W.POOL[a][v]) for v in den[1:]) for x, (i, a, t, den) in zip(reps, facts)]).out()
            if n == "R_0":
                pm, hm = [], []
                for x, (i, a, t, den), m in zip(reps, facts, marks):
                    if m["n"] >= 1:
                        pm.append(i), hm.append(any(W.answered(x, W.POOL[a][v]) for v in m["marked"]))
                o[f"{src}_holds_a_value_marked_True|facts_with_a_mark"] = dict(q(w, fp[[k for k, m in enumerate(marks) if m["n"] >= 1]], hm).out(), facts=len(pm))
        st = r["start"][cfg]
        o["start_top_of_vocabulary_is_assigned"] = q(w, fp, [int(x[0][0] == meta["start_cols"][a][den[0]]) for x, (i, a, t, den) in zip(st["top5"], facts)]).out()
        fo = r["forced"][cfg]
        o["forced_top_of_vocabulary_is_assigned"] = q(w, fp, [int(x[0][0] == meta["cols96"][32 * W.BIG.index(a) + den[0]]) for x, (i, a, t, den) in zip(fo["top5"], facts)]).out()
        out[f"w{w}|{n}"] = o
json.dump(out, open(os.path.join(A.HERE, "results", "analysis_expl.json"), "w"), indent=1)
for k, o in out.items():
    if k != "note":
        print(k, {x: (round(100 * v["v"], 1), round(100 * v["lo"], 1), round(100 * v["hi"], 1)) for x, v in o.items()})
print("expl exit 0")
