"""P-1b (P-1's file), exploratory, no card, no label (addendum of 8 Dec, point 6): the size of each adapter's update per layer and per
kind of map, for the fit that ended under its line beside fits that did not. Norm of scale x B A (Frobenius), from the
factors alone: ||B A||_F^2 = sum((B^T B) * (A A^T)).      python normlook.py NAME [NAME ...]   (files in results/o7/adapters)"""
import json, os, re, sys
import torch
from safetensors.torch import load_file

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
SCALE = 2.0
OUT = os.path.join(HERE, "results", "o7", "normlook.json")
out = json.load(open(OUT)) if os.path.exists(OUT) else {}      # a second call adds to the first
for name in sys.argv[1:]:
    sd = load_file(os.path.join(HERE, "results", "o7", "adapters", name + ".safetensors"))
    keys = sorted(k[2:] for k in sd if k.startswith("A."))
    per, bad = {}, 0
    for k in keys:
        A, B = sd["A." + k].double(), sd["B." + k].double()
        bad += int(not (torch.isfinite(A).all() and torch.isfinite(B).all()))
        n2 = float(((B.T @ B) * (A @ A.T)).sum())
        m = re.search(r"(\d+)", k)
        layer, kind = int(m.group(1)), k[m.end():].strip("._")
        per[(layer, kind)] = SCALE * max(n2, 0.0) ** 0.5
    layers = sorted({l for l, _ in per})
    kinds = sorted({q for _, q in per})
    by_layer = [round(sum(per[(l, q)] ** 2 for q in kinds) ** 0.5, 3) for l in layers]
    by_kind = {q: round(sum(per[(l, q)] ** 2 for l in layers) ** 0.5, 3) for q in kinds}
    tot = sum(v ** 2 for v in per.values()) ** 0.5
    thirds = [round(sum(per[(l, q)] ** 2 for l in layers[a:b] for q in kinds) / tot ** 2, 3) for a, b in ((0, 10), (10, 21), (21, 32))]
    out[name] = {"maps": len(keys), "not_finite": bad, "total": round(tot, 3), "by_layer": by_layer, "by_kind": by_kind, "share_of_square_by_third": thirds,
                 "largest_map": max(((round(v, 3), f"{l}.{q}") for (l, q), v in per.items()))}
    print(name, "maps", len(keys), "not finite", bad, "total", round(tot, 3), "thirds (share of the squared norm)", thirds)
    print("  by kind", by_kind)
    print("  by layer", by_layer)
    print("  largest map", out[name]["largest_map"])
json.dump(out, open(OUT, "w"), indent=1)
