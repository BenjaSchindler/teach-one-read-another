"""P-9b (W1): W4's norm9.py of P-9 (copied at 3e9a099) on P-6's eight adapters of the 2B: 24 layers, its thirds, a T fit in
both worlds (T's label by R's rule over the two worlds, where P-9 had one T fit). Nothing else is changed.

P-9, part 1, no card: the size of each adapter's update per layer and per kind of map, from the saved factors alone.
Squared Frobenius norm of scale x B A per map: scale^2 x sum((B^T B) * (A A^T)).
  python norm9.py           the six adapters of V-17f and this folder's T (if it exists) -> results/q4/norm9.json"""
import json, os, re, sys
import numpy as np
import torch
from safetensors.torch import load_file

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
P6 = os.path.join(HERE, "..", "P-6", "results", "q2", "adapters")
SCALE, NL, THIRDS = 2.0, 24, ((0, 8), (8, 16), (16, 24))
FILES = [(n, os.path.join(P6, n + ".safetensors")) for n in ("V_w4_f0", "V_w4_f1", "R_w4_f0", "T17_w4_f0", "V_w5_f0", "V_w5_f1", "R_w5_f0", "T17_w5_f0")]


def profile(path):
    sd = load_file(path)
    keys = sorted(k[2:] for k in sd if k.startswith("A."))
    sq, kinds = np.zeros(NL), {}
    for k in keys:
        A, B = sd["A." + k].double(), sd["B." + k].double()
        v = SCALE ** 2 * max(float(((B.T @ B) * (A @ A.T)).sum()), 0.0)
        m = re.match(r"(\d+)_(.+)$", k)
        layer, kind = int(m.group(1)), m.group(2)
        sq[layer] += v
        kinds[kind] = kinds.get(kind, 0.0) + v
    tot = float(sq.sum())
    mlp = sum(v for k, v in kinds.items() if "mlp" in k or k in ("gate_proj", "up_proj", "down_proj"))
    return {"maps": len(keys), "norm": round(tot ** 0.5, 4), "share_per_layer": [round(float(x / tot), 5) for x in sq],
            "share_per_third": [round(float(sq[lo:hi].sum() / tot), 4) for lo, hi in THIRDS], "share_per_kind": {k: round(v / tot, 4) for k, v in sorted(kinds.items())},
            "share_in_mlp_maps": round(mlp / tot, 4)}


def main(files=FILES, outdir=os.path.join(HERE, "results", "q2")):       # other arguments: the code test only
    out = {"adapters": {}, "thirds": THIRDS}
    for name, path in files:
        if os.path.exists(path):
            out["adapters"][name] = profile(path)
            p = out["adapters"][name]
            print(name, "norm", p["norm"], "thirds", p["share_per_third"], "mlp", p["share_in_mlp_maps"], flush=True)
    A = out["adapters"]
    lab = {}
    for w in (4, 5):
        v = float(np.mean([A[f"V_w{w}_f{s}"]["share_per_third"][0] for s in (0, 1)]))
        lab[f"R_w{w}"] = {"V_first_third_mean": round(v, 4), "R_first_third": A[f"R_w{w}_f0"]["share_per_third"][0], "difference": round(A[f"R_w{w}_f0"]["share_per_third"][0] - v, 4)}
    d = [abs(lab[f"R_w{w}"]["difference"]) for w in (4, 5)]
    lab["R"] = "SAME PROFILE" if max(d) <= 0.05 else "DIFFERENT" if min(d) >= 0.10 else "CLOSE"
    for w in (4, 5):
        dt = A[f"T17_w{w}_f0"]["share_per_third"][0] - lab[f"R_w{w}"]["V_first_third_mean"]
        lab[f"T_w{w}"] = {"T_first_third": A[f"T17_w{w}_f0"]["share_per_third"][0], "difference": round(dt, 4)}
    d = [abs(lab[f"T_w{w}"]["difference"]) for w in (4, 5)]
    lab["T"] = "SAME PROFILE" if max(d) <= 0.05 else "DIFFERENT" if min(d) >= 0.10 else "CLOSE"
    names = list(A)
    lab["correlation_of_layer_shares"] = {f"{x}|{y}": round(float(np.corrcoef(A[x]["share_per_layer"], A[y]["share_per_layer"])[0, 1]), 4) for i, x in enumerate(names) for y in names[i + 1:]}
    out["labels"] = lab
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(os.path.join(outdir, "norm9.json"), "w"), indent=1)
    print({k: v for k, v in lab.items() if k != "correlation_of_layer_shares"})


if __name__ == "__main__":
    main()
