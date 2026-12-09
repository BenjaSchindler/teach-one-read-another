"""V-24d, part 1: the value-code baseline read in one place (the model named by V17_MODEL), forward passes only.

    V17_MODEL=q2|q4|r3 python arm1.py --kinds V,T --worlds 4,5 [--nofree]
        -> results/<place>/p1_<kind>_w<W>.json

Places and recipes (fixed, PLAN.md section 4; nothing is chosen here):
  q2   inside the 2B, no map: the vector added at the output of layer 5, scale 1
  q4   moved into the bare 4B at V-24's recipe: V-24's map 2B layer 5 -> 4B layer 5, scale 4
  r3   moved into bare granite-4.1-3b at V-24c's choice: its map of the mean vector, 2B layer 5 -> layer 10, scale 8
Every arm but `tok` is ONE vector per occurrence of the name, added at every token of the occurrence:
  own         the fit's mean difference of this person               pred       the label model's prediction, set to own's size
  pred_raw    the prediction at its own size                         mean       the label model's mean vector, set to own's size
  rest        own minus the prediction, set to own's size            donor      another person's own, set to own's size
  pred_donor  the prediction from another person's labels, sized     R          the scrambled fit's (verdict fits), sized
  random      a random vector, sized                                 tok        V-24's own form: the difference of every token (q2, q4)
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V, W
from readb import places

REAL_GRID = {"q2": (3, 5, 7), "q4": (5, 8, 11), "r3": (7, 10, 14)}
SRC_LAYER = 5
PLACE = {"q2": {"layer": 5, "c": 1.0, "map": None}, "q4": {"layer": 5, "c": 4.0, "map": "v24"}, "r3": {"layer": 10, "c": 8.0, "map": "v24c"}}
KI = X.KINDS.index("mean")


def lay_of(model, layer):
    """A layer given by its number -> the layer used (the CPU test's models have four layers: the grid's position)."""
    return X.GRID[model][REAL_GRID[model].index(layer)]


def root_file(k, *path):
    """A file of V-24c (k = 0), V-24b (1) or V-24 (2), named outright."""
    return os.path.join(X.ROOTS[k], (X.TINY_RUN[k] if X.TINY else "") + path[0], *path[1:])


def map_file(place, h):
    ls = lay_of("q2", SRC_LAYER)
    lt = lay_of(place, PLACE[place]["layer"])
    return root_file(2, "maps", f"f_{ls}_{lt}_{h}.pt") if PLACE[place]["map"] == "v24" else root_file(0, f"maps_q2_{place}", f"f_mean_{ls}_{lt}_{h}.pt")


def credit(items, scores, true_of=None):
    if true_of is None:
        return [places(it, s)[0] for it, s in zip(items, scores)]
    return [None if true_of[i] < 0 else places(dict(it, true=items[true_of[i]]["true"]), s)[0] for i, (it, s) in enumerate(zip(items, scores))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--nofree", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    place = L.MODEL
    cfg = PLACE[place]
    ls, lt, c = lay_of("q2", SRC_LAYER), lay_of(place, cfg["layer"]), cfg["c"]
    kinds, worlds = a.kinds.split(","), [int(x) for x in a.worlds.split(",")]
    halves = (0, 1) if cfg["map"] else (0,)
    for k in kinds:
        assert not os.path.exists(os.path.join(L.RES, f"p1_{k}_w{worlds[0]}.json")), "this arm exists"
    X.probe(L.RES)
    if not X.TINY and cfg["map"]:               # the recipe is the earlier tests' choice, read from their files
        ch = [json.load(open(root_file(2, "choice.json"))), json.load(open(root_file(1, "choice_a.json")))] if place == "q4" else [json.load(open(root_file(0, f"choice_{place}_{k}.json"))) for k in "VT"]
        assert all((x["ls"], x["lt"], x["c"]) == (SRC_LAYER, cfg["layer"], c) for x in ch) and (place == "q4" or all(x["scheme"] == "MA" for x in ch))
    print(f"place {place}: 2B layer {ls} -> layer {lt}, scale {c}, maps {[map_file(place, h) for h in halves] if cfg['map'] else 'none'}", flush=True)
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    hooks = X.install(model, [lt])
    A = [X.tiny_map(torch.load(map_file(place, h))["A"].to(L.DEV), (place, h)) for h in halves] if cfg["map"] else None
    mv = lambda x, h: c * (x @ A[h].T) if A else c * x
    for kind in kinds:
        fits, scr = X.FITS[kind]
        cells = [(f, h) for f in fits for h in halves]
        for w in worlds:
            t1 = time.time()
            P, forced, free = X.world_items(tok, w)
            r2 = X.load("q2", "reads", f"w{w}.json")
            donor = r2["donor"]
            assert [f[:3] for f in r2["forced"]] == [[it["person"], it["attr"], it["true"]] for it in forced]
            _, scored = X.split_people(w)
            n = len(forced)
            occs = [[it["N1"], it["N2"]] for it in forced]
            dm, pm, mm, dt = {}, {}, {}, {}
            for f in fits + ([scr] if scr else []):
                d = torch.load(X.find("q2", "dred", f"w{w}_{f}.pt"))
                assert d["forced"] == [x[:3] for x in r2["forced"]]
                dm[f] = d["d"][ls][:, :, KI].to(L.DEV).float()                    # items x occurrences x width
                if f in fits:
                    p = torch.load(os.path.join(X.res("q2"), "pred", f"w{w}_{f}.pt"))
                    assert p["forced"] == d["forced"] and p["layer"] == ls
                    pm[f], mm[f] = p["pred"].to(L.DEV).float(), p["mean"].to(L.DEV).float()
                    if place != "r3":
                        dt[f] = [x.to(L.DEV).float() for x in torch.load(X.find("q2", "diffs", f"w{w}_{f}.pt"))["d"][ls]]
                        assert all(dt[f][i].shape[0] == len(forced[i]["N"]) for i in range(n))

            def run(vecs):
                return X.read_patched(model, slot, forced, lambda i: None if vecs is None or vecs[i] is None else {lt: X.spread("MA", occs[i], vecs[i])})

            def wd(vals):
                return [x if donor[i] >= 0 else None for i, x in enumerate(vals)]
            res = {"part": 1, "place": place, "kind": kind, "world": w, "recipe": {"ls": ls, "lt": lt, "c": c, "map": cfg["map"]}, "forced": [[it["person"], it["attr"], it["true"]] for it in forced],
                   "donor": donor, "scored_people": scored, "P": {"bare": credit(forced, run(None))}, "P_donor_value": {}, "size": {}}
            vec = {}
            for f, h in cells:
                key = f"{f}|{h}"
                own = [mv(dm[f][i], h) for i in range(n)]
                pred = [mv(pm[f][i], h) for i in range(n)]
                sized = lambda v, i: X.to_norm(v, own[i])
                rg = torch.Generator().manual_seed(24400 + 1000 * ("q2", "q4", "r3").index(place) + 100 * w + 10 * "VT".index(kind) + 2 * fits.index(f) + h)
                arms = {"own": own, "pred": [sized(pred[i], i) for i in range(n)], "pred_raw": pred, "mean": [sized(mv(mm[f][i], h), i) for i in range(n)],
                        "rest": [sized(own[i] - pred[i], i) for i in range(n)], "donor": [None if donor[i] < 0 else sized(own[donor[i]], i) for i in range(n)],
                        "pred_donor": [None if donor[i] < 0 else sized(pred[donor[i]], i) for i in range(n)],
                        "random": [sized(torch.randn(own[i].shape, generator=rg).to(L.DEV), i) for i in range(n)]}
                if scr:
                    arms["R"] = [sized(mv(dm[scr][i], h), i) for i in range(n)]
                for name, vs in arms.items():
                    s = run(vs)
                    res["P"][f"T:{name}|{key}"] = wd(credit(forced, s)) if name in ("donor", "pred_donor") else credit(forced, s)
                    if name in ("own", "pred", "donor", "pred_donor"):
                        res["P_donor_value"][f"T:{name}|{key}"] = credit(forced, s, donor)
                if place != "r3":
                    s = X.read_patched(model, slot, forced, lambda i: {lt: (forced[i]["N"], mv(dt[f][i], h))})
                    res["P"][f"T:tok|{key}"] = credit(forced, s)
                res["size"][key] = {"own": round(float(np.mean([float(own[i].norm(dim=1).mean()) for i in range(n)])), 4),
                                    "pred_raw": round(float(np.mean([float(pred[i].norm(dim=1).mean()) for i in range(n)])), 4)}
                vec[key] = {"own": arms["own"], "pred": arms["pred"], "null": arms["R"] if scr else arms["donor"]}
            keep = [i for i, it in enumerate(forced) if it["person"] in scored]
            print(f"{kind} w{w} forced:", {k: round(100 * float(np.mean([v[i] for i in keep if v[i] is not None])), 1) for k, v in res["P"].items()}, flush=True)
            res["secs_forced"] = round(time.time() - t1, 1)
            if not a.nofree:
                t1 = time.time()
                fidx = [i for i, it in enumerate(free) if it["person"] in scored]
                fitems = [free[i] for i in fidx]
                truth = [P[it["person"]]["facts"][it["attr"]]["true"] for it in fitems]

                def gen(vecs):
                    def spec(k):
                        v = None if vecs is None else vecs[fidx[k]]
                        return None if v is None else {lt: X.spread("MA", [fitems[k]["N"]], v[:1])}
                    return X.generate_patched(model, slot, tok, fitems, spec)
                fr = {"bare": gen(None)}
                for f in fits:                                                    # the free reply with the first map alone
                    key = f"{f}|0"
                    for name in ("own", "pred", "null"):
                        fr[f"T:{name}|{key}"] = gen(vec[key][name])
                res["F_facts"], res["F_null"] = fidx, "R" if scr else "donor"
                res["F"] = {cfg_: [int(W.answered(x, V.POOL[it["attr"]][t])) for x, it, t in zip(reps, fitems, truth)] for cfg_, reps in fr.items()}
                res["F_samples"] = {cfg_: reps[:4] for cfg_, reps in fr.items()}
                res["secs_free"] = round(time.time() - t1, 1)
                print(f"{kind} w{w} free:", {k: round(100 * float(np.mean(v)), 1) for k, v in res["F"].items()}, flush=True)
            json.dump(res, open(os.path.join(L.RES, f"p1_{kind}_w{w}.json"), "w"))
            del vec, dm, pm, mm, dt
            if not L.TINY:
                torch.cuda.empty_cache()
    for h in hooks:
        h.remove()
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"arm1:{a.kinds}:w{a.worlds}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"arm1 exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
