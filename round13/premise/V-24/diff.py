"""V-24: one model's own fits of one world (the model is V17_MODEL).     python diff.py --world W

Per fit (V_0, V_1, R_0; the 2B's are this folder's refits, the 4B's are W4's V-17f adapters, read only), on the world's
192 forced answer starts:
  all, N     the taught value first of 32 with the fit at every position, and at the name's tokens alone (every layer);
  diffs      P-9's difference (fit at the name minus bare) at the output of the grid's layers, at the name's tokens:
             results/<model>/diffs/w<W>_<fit>.pt (float16);
  own@L      the bare model with its own fit's difference added at the name's tokens at the output of each grid layer;
  check      the patch code, at the middle grid layer: the difference added at every position against the fit on at the
             name in the layers up to that one (the same scores up to rounding).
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
    a = ap.parse_args()
    t0 = time.time()
    ddir, rdir = os.path.join(L.RES, "diffs"), os.path.join(L.RES, "reads")
    X.probe(ddir), X.probe(rdir)
    out = os.path.join(rdir, f"w{a.world}.json")
    assert not os.path.exists(out), "this reading exists"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    layers = X.GRID[L.MODEL]
    mid = layers[1]
    hooks = X.install(model, layers)
    P, forced, free = X.world_items(tok, a.world)
    adir = os.path.join(L.RES, "adapters") if (L.MODEL == "q2" or L.TINY) else os.path.join(L.FITS, "adapters")

    def cr(scores):
        return [places(it, s)[0] for it, s in zip(forced, scores)]

    res = {"world": a.world, "model": L.REPO, "layers": layers, "adapters": adir, "forced": [[it["person"], it["attr"], it["true"], len(it["N1"]), len(it["N2"])] for it in forced],
           "bare": cr([x["s"] for x in V.read(model, slot, forced, None)]), "fits": {}}
    for name in X.FITS:
        t1 = time.time()
        fn = name.replace("_", f"_w{a.world}_f")
        adapter = L.load_adapter(shapes, os.path.join(adir, fn + ".safetensors"))
        r = {"all": cr([x["s"] for x in V.read(model, slot, forced, adapter, None)]), "N": cr([x["s"] for x in V.read(model, slot, forced, adapter, ["N"])]), "own": {}}
        H, full = X.hidden(model, slot, forced, adapter, layers, full_at=mid)
        torch.save({"layers": layers, "d": {lay: [H[i][lay].half() for i in range(len(forced))] for lay in layers}}, os.path.join(ddir, f"w{a.world}_{name}.pt"))
        for lay in layers:
            r["own"][str(lay)] = cr(X.read_patched(model, slot, forced, lay, lambda i: (forced[i]["N"], H[i][lay])))
        s = X.read_patched(model, slot, forced, mid, lambda i: (list(range(len(forced[i]["ids"]))), full[i]))
        ref = V.read(model, slot, forced, adapter, ["N"], layers=(0, mid + 1))
        gap = [max(abs(x - y) for x, y in zip(p, q["s"])) for p, q in zip(s, ref)]
        r["check"] = {"layer": mid, "levels": [round(float(np.mean(cr(s))), 4), round(float(np.mean(cr([q["s"] for q in ref]))), 4)],
                      "largest_score_difference": round(max(gap), 4), "median_score_difference": round(float(np.median(gap)), 4)}
        r["size_at_the_name"] = {str(lay): round(float(np.mean([H[i][lay].norm(dim=1).mean() for i in range(len(forced))])), 4) for lay in layers}
        r["secs"] = round(time.time() - t1, 1)
        res["fits"][name] = r
        print(name, "all/N", [round(100 * float(np.mean(r[c])), 1) for c in ("all", "N")], "own@L", {k: round(100 * float(np.mean(v)), 1) for k, v in r["own"].items()},
              "check", r["check"], "size", r["size_at_the_name"], flush=True)
        del adapter, H, full
        if not L.TINY:
            torch.cuda.empty_cache()
    for h in hooks:
        h.remove()
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"diff:w{a.world}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"diff exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
