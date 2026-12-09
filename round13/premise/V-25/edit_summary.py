"""V-25: the figures of stage E quoted in RESULT.md, from edit_A.json and edit_B.json.   python edit_summary.py"""
import json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for c in "AB":
    r = json.load(open(os.path.join(HERE, "results", "q4", f"edit_{c}.json")))
    rows = {k: [x for n, f in r["fits"].items() if n[0] == "V" for j, x in f["jobs"].items() if j[0] == k] for k in "gnr"}
    s = {"took_per_fit": r["took"]["per_fit"], "holds": r["took"]["holds"], "c_positions": r["c_positions"], "maps": r["maps"]}
    for k, name in (("g", "groups"), ("n", "null_i"), ("r", "null_ii")):
        if rows[k]:
            s[name] = {"jobs": len(rows[k]), "rank_mean": [min(x["rank_mean"] for x in rows[k]), max(x["rank_mean"] for x in rows[k])],
                       "share_of_D": [min(x["removed_share_of_D"] for x in rows[k]), max(x["removed_share_of_D"] for x in rows[k])]}
            if k != "r":
                s[name]["took"] = [min(x["took"]["pooled"] for x in rows[k]), max(x["took"]["pooled"] for x in rows[k])]
    s["took_per_layer_mean"] = [round(float(v), 3) for v in np.mean([x["took"]["layers"] for x in rows["g"]], 0)]
    out[c] = s
json.dump(out, open(os.path.join(HERE, "results", "q4", "edit_summary.json"), "w"), indent=1)
print(json.dumps(out)[:900])
