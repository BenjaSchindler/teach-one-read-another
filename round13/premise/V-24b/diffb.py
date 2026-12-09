"""V-24b: one model's own fits of one world (the model is V17_MODEL).
    python diffb.py --world W [--new T17_0 [--adir FOLDER]] [--old V_0,V_1,R_0]

--new: fits whose adapter is read here (this folder's results/<model>/adapters, or --adir: another worker's folder,
read only): the taught value first of 32 with the fit at every position and at the name alone; P-9's difference (fit
at the name minus bare) at the output of the grid's layers at the name's tokens -> results/<model>/diffs/; the check of
the patch code at the middle grid layer. --old: fits whose differences V-24 stored (no adapter is read).
For every fit and grid layer, on the bare model: own (its own difference added at the name's tokens) and own_donor
(another person's own difference at the same size per token, scored on this person's value).
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V
from readb import places


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--new", default="")
    ap.add_argument("--old", default="")
    ap.add_argument("--adir", default="")
    a = ap.parse_args()
    t0 = time.time()
    ddir, rdir = os.path.join(L.RES, "diffs"), os.path.join(L.RES, "reads")
    X.probe(ddir), X.probe(rdir)
    out = os.path.join(rdir, f"w{a.world}.json")
    assert not os.path.exists(out), "this reading exists"
    new, old = [x for x in a.new.split(",") if x], [x for x in a.old.split(",") if x]
    adir = a.adir or os.path.join(L.RES, "adapters")
    for name in new:
        assert os.path.exists(os.path.join(adir, name.replace("_", f"_w{a.world}_f") + ".safetensors")), name
    for name in old:
        assert os.path.exists(os.path.join(X.base(L.MODEL), "diffs", f"w{a.world}_{name}.pt")), name
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    layers = X.GRID[L.MODEL]
    mid = layers[1]
    hooks = X.install(model, layers)
    P, forced, free = X.world_items(tok, a.world)
    donor = X.donor_of(P, forced)
    n = len(forced)

    def cr(scores):
        return [places(it, s)[0] for it, s in zip(forced, scores)]
    res = {"world": a.world, "model": L.REPO, "layers": layers, "adapters": adir if new else "", "forced": [[it["person"], it["attr"], it["true"], len(it["N1"]), len(it["N2"])] for it in forced],
           "donor": donor, "bare": cr([x["s"] for x in V.read(model, slot, forced, None)]), "fits": {}}
    for name in new + old:
        t1 = time.time()
        r = {}
        if name in new:
            adapter = L.load_adapter(shapes, os.path.join(adir, name.replace("_", f"_w{a.world}_f") + ".safetensors"))
            r["all"], r["N"] = cr([x["s"] for x in V.read(model, slot, forced, adapter, None)]), cr([x["s"] for x in V.read(model, slot, forced, adapter, ["N"])])
            H, full = X.hidden(model, slot, forced, adapter, layers, full_at=mid)
            torch.save({"layers": layers, "d": {lay: [H[i][lay].half() for i in range(n)] for lay in layers}}, os.path.join(ddir, f"w{a.world}_{name}.pt"))
            s = X.read_patched(model, slot, forced, mid, lambda i: (list(range(len(forced[i]["ids"]))), full[i]))
            ref = V.read(model, slot, forced, adapter, ["N"], layers=(0, mid + 1))
            gap = [max(abs(x - y) for x, y in zip(p, q["s"])) for p, q in zip(s, ref)]
            r["check"] = {"layer": mid, "levels": [round(float(np.mean(cr(s))), 4), round(float(np.mean(cr([q["s"] for q in ref]))), 4)],
                          "largest_score_difference": round(max(gap), 4), "median_score_difference": round(float(np.median(gap)), 4)}
            D = {lay: [H[i][lay].to(L.DEV) for i in range(n)] for lay in layers}
            del adapter, H, full
        else:
            d = torch.load(os.path.join(X.base(L.MODEL), "diffs", f"w{a.world}_{name}.pt"))["d"]
            D = {lay: [t.to(L.DEV).float() for t in d[lay]] for lay in layers}
        r["own"], r["own_donor"] = {}, {}
        for lay in layers:
            r["own"][str(lay)] = cr(X.read_patched(model, slot, forced, lay, lambda i: (forced[i]["N"], D[lay][i])))
            s = cr(X.read_patched(model, slot, forced, lay, lambda i: None if donor[i] < 0 else (forced[i]["N"], X.to_norm(D[lay][donor[i]], D[lay][i]))))
            r["own_donor"][str(lay)] = [x if donor[i] >= 0 else None for i, x in enumerate(s)]
        r["size_at_the_name"] = {str(lay): round(float(np.mean([float(D[lay][i].norm(dim=1).mean()) for i in range(n)])), 4) for lay in layers}
        r["secs"] = round(time.time() - t1, 1)
        res["fits"][name] = r
        print(name, "all/N", [round(100 * float(np.mean(r[c])), 1) for c in ("all", "N") if c in r], "own@L", {k: round(100 * float(np.mean(v)), 1) for k, v in r["own"].items()},
              "own_donor@L", {k: round(100 * float(np.mean([x for x in v if x is not None])), 1) for k, v in r["own_donor"].items()}, "check", r.get("check"), "size", r["size_at_the_name"], flush=True)
        del D
        if not L.TINY:
            torch.cuda.empty_cache()
    for h in hooks:
        h.remove()
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"diffb:w{a.world}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"diffb exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
