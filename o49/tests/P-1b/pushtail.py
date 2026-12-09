"""P-1b (P-1's file), exploratory, after the verdict, no label: how the push at the name is spread over the 192 facts, for the dev fit
(whose mean set the scaled reading) and the scored fits. From the saved readings; no card.      python pushtail.py"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results", "o7", "reads")
out = {}
for fn in sorted(os.listdir(R)):
    d = json.load(open(os.path.join(R, fn)))
    if "push" not in d:
        continue
    p = np.array(d["push"], float)[:, 0]
    out[fn[:-5]] = {"mean": round(float(p.mean()), 3), "median": round(float(np.median(p)), 3), "q95": round(float(np.quantile(p, 0.95)), 3), "largest": round(float(p.max()), 3),
                    "facts_over_2": int((p > 2).sum()), "mean_without_those": round(float(p[p <= 2].mean()), 3)}
    print(fn[:-5], out[fn[:-5]])
json.dump(out, open(os.path.join(HERE, "results", "o7", "pushtail.json"), "w"), indent=1)
