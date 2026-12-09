"""V-24: the layers and the scale, on the 16 selection people of world 4 (Qwen3.5-4B, bare, forward passes).
    python choose.py --world 4

For every pair of grid layers (2B layer ls -> 4B layer lt), scale c, 2B verdict fit (V_0, V_1) and map half (0, 1): the
taught value first of 32 with the fit's mapped difference times c added at the name's tokens (own), and with the
scrambled fit's mapped difference at the same size per token (R). The choice maximises the mean over the four cells of
own minus R; ties go to the smaller c, then the lower 4B layer, then the lower 2B layer.     -> results/choice.json
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L
from readb import places


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    a = ap.parse_args()
    t0 = time.time()
    out = X.res("choice.json")
    assert not os.path.exists(out), "the choice exists"
    X.probe(os.path.dirname(out))
    assert L.MODEL == "q4"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    S_L, T_L = X.GRID["q2"], X.GRID["q4"]
    hooks = X.install(model, T_L)
    P, forced, free = X.world_items(tok, a.world)
    sel, scored = X.split_people(a.world)
    idx = [i for i, it in enumerate(forced) if it["person"] in sel]
    items = [forced[i] for i in idx]
    d2 = {name: torch.load(os.path.join(X.res("q2"), "diffs", f"w{a.world}_{name}.pt"))["d"] for name in X.FITS}

    def cr(scores):
        return float(np.mean([places(it, s)[0] for it, s in zip(items, scores)]))
    bare = cr(X.read_patched(model, slot, items, None, lambda k: None))
    table = []
    for ls in S_L:
        for lt in T_L:
            for h in (0, 1):
                A = X.load_map(f"f_{ls}_{lt}_{h}")["A"].to(L.DEV)
                rr = [d2["R_0"][ls][i].to(L.DEV).float() @ A.T for i in idx]
                for f in ("V_0", "V_1"):
                    own = [d2[f][ls][i].to(L.DEV).float() @ A.T for i in idx]
                    for c in X.CS:
                        o = cr(X.read_patched(model, slot, items, lt, lambda k: (items[k]["N"], c * own[k])))
                        r = cr(X.read_patched(model, slot, items, lt, lambda k: (items[k]["N"], X.to_norm(rr[k], c * own[k]))))
                        table.append({"ls": ls, "lt": lt, "half": h, "fit": f, "c": c, "own": round(o, 6), "R": round(r, 6)})
                del A
        print("2B layer", ls, "done", round(time.time() - t0), "s", flush=True)
    grid = {}
    for ls in S_L:
        for lt in T_L:
            for c in X.CS:
                rows = [t for t in table if (t["ls"], t["lt"], t["c"]) == (ls, lt, c)]
                assert len(rows) == 4
                grid[(ls, lt, c)] = round(float(np.mean([t["own"] - t["R"] for t in rows])), 6)
    best = max(grid, key=lambda k: (grid[k], -k[2], -k[1], -k[0]))
    for h in hooks:
        h.remove()
    res = {"world": a.world, "selection_people": sel, "facts": len(items), "bare": round(bare, 6), "ls": best[0], "lt": best[1], "c": best[2], "own_minus_R": grid[best],
           "grid": [{"ls": k[0], "lt": k[1], "c": k[2], "own_minus_R": v, "own": round(float(np.mean([t["own"] for t in table if (t["ls"], t["lt"], t["c"]) == k])), 6)}
                    for k, v in grid.items()], "table": table, "secs": round(time.time() - t0, 1)}
    json.dump(res, open(out, "w"), indent=1)
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"choose:w{a.world}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print({k: v for k, v in res.items() if k not in ("grid", "table")}, flush=True)
    print(f"choose exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
