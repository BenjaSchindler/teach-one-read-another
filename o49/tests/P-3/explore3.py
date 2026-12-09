"""P-3, EXPLORATORY (written after the verdict; no label rests on it): the readings per fit, not per cell, for the
cells whose two fits disagree, and the fits' end checks.   python explore3.py  -> results/exploratory.json"""
import json, os
import analyse3 as A

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for m, states in (("q2", ["L16_0", "L16_1", "K16_0", "K16_1", "V16_0", "V16_1"]), ("q4", ["L16_0", "L16_1", "ref_V_0", "ref_V_1"])):
    meta, reads = A.load(m, 4, os.path.join(HERE, "results", m))
    for s in states:
        pf = A.per_fact(meta, reads[s])
        out[f"{m}:{s}"] = {k: round(100 * float(v.mean()), 1) for k, v in pf.items()}
        if not s.startswith("ref_"):
            fit = json.load(open(os.path.join(HERE, "results", m, "fits", s.replace("_", "_w4_f") + ".json")))
            out[f"{m}:{s}"]["end_check"] = fit["end"]
            out[f"{m}:{s}"]["last_loss"] = fit["last_loss"]
json.dump(out, open(os.path.join(HERE, "results", "exploratory.json"), "w"), indent=1)
for k, v in out.items():
    print(k, {a: b for a, b in v.items() if a != "end_check"})
