"""V-24: the span diagnostic (rater K3's second change), on the CPU.     python span.py --world W

For each fit difference of the 2B (V_0, V_1, R_0; the scored people's facts, every name token): the share of its
squared size that lies in the first k main directions of the bare 2B's name states (one half of the map's training
names), beside the same share for the other half's centred states and for a random vector (k / width); and what the
map keeps of it, |A d| / |d|, beside the same ratio for the other half's centred states and for random vectors
(both in results/maps.json).                                                                 -> results/span_w<W>.json
"""
import argparse, json, os

import numpy as np
import torch

import x24 as X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    mj = json.load(open(X.res("maps.json")))
    reads = json.load(open(os.path.join(X.res("q2"), "reads", f"w{a.world}.json")))
    sel, scored = X.split_people(a.world)
    keep = [i for i, f in enumerate(reads["forced"]) if f[0] in scored]
    S_L, T_L = X.GRID["q2"], X.GRID["q4"]
    out = {"world": a.world, "facts": len(keep), "share": {}, "gain": {}}
    for name in X.FITS:
        d = torch.load(os.path.join(X.res("q2"), "diffs", f"w{a.world}_{name}.pt"))["d"]
        for ls in S_L:
            D = torch.cat([d[ls][i] for i in keep]).double()
            for h in (0, 1):
                Q = torch.load(os.path.join(X.res("maps"), f"pca_{ls}_{h}.pt"))["Q"].double()
                out["share"][f"{name}|{ls}|{h}"] = {str(k): round(float((((D @ Q[:, :k]) ** 2).sum(1) / (D ** 2).sum(1)).mean()), 4) for k in mj["ks"]}
                for lt in T_L:
                    A = torch.load(os.path.join(X.res("maps"), f"f_{ls}_{lt}_{h}.pt"))["A"].double()
                    out["gain"][f"{name}|{ls}|{lt}|{h}"] = round(float(((D @ A.T).norm(dim=1) / D.norm(dim=1)).mean()), 4)
    json.dump(out, open(X.res(f"span_w{a.world}.json"), "w"), indent=1)
    print("span exit 0", flush=True)


if __name__ == "__main__":
    main()
