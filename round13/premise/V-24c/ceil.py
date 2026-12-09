"""V-24c, part (ii): the ceiling on the 2B -> 4B pair (V17_MODEL=q4; bare 4B, forward passes).
    python ceil.py --kinds V,T --worlds 4,5

V-24 and V-24b moved the 2B's per-token differences into the 4B at one layer, at every token of the name, with a map
fitted on 1,532 invented names and 1,500 subjects, and every arm chose the largest scale (4). Here, on world 4's 16
selection people only, a recipe is chosen among (PLAN.md section 6):
  map      V-24's (1) or the same recipe on three times the names (3);
  layers   one of the 3 x 3 pairs, or two moves at once (the proportional pairs: 3->5 with 5->8, 5->8 with 7->11,
           3->5 with 7->11; each move at the same scale);
  tokens   every token of the name, or the last token of each occurrence alone;
  scale    4, 8, 16.
Rule: with the map of half 0, the mean over the fits of own minus null on the selection people is maximised (null:
the scrambled fit's moved difference at the same size per token for V; another person's for T, facts with a donor);
ties go to V-24's map, one layer, every token, the smaller scale, the lower 4B layer, the lower 2B layer.
The chosen recipe is scored once on the other 48 people of each world, and V-24's recipe (map 1, 5 -> 5, every token,
scale 4) beside it in the same process.            -> results/choice_ceil_<kind>.json, results/q4/ceil_<kind>_w<W>.json
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V, W
from readb import places

SCALES = (4.0, 8.0, 16.0)
BASE = {"maps": 1, "moves": [[1, 0]], "pos": "all", "c": 4.0}          # grid indices: 2B layer 5 -> 4B layer 5
# Corrected on 9 Dec (CORRECTION.md): the first run had [[1, 1]] here, which is 4B layer 8. `--fix` scores the chosen
# recipe of an existing choice file and this one, in one process, into ceilfix_<kind>_w<W>.json; it chooses nothing.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--fix", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    assert L.MODEL == "q4"
    kinds, worlds = a.kinds.split(","), [int(x) for x in a.worlds.split(",")]
    tag = "ceilfix" if a.fix else "ceil"
    for k in kinds:
        assert os.path.exists(X.res(f"choice_ceil_{k}.json")) == a.fix, "no choice to correct" if a.fix else "this arm exists"
        assert not os.path.exists(os.path.join(L.RES, f"ceilfix_{k}_w{worlds[0]}.json")), "the corrected pass exists"
    X.probe(L.RES)
    S_L, T_L = X.GRID["q2"], X.GRID["q4"]
    singles = [[[i, j]] for i in range(3) for j in range(3)]
    doubles = [[[0, 0], [1, 1]], [[1, 1], [2, 2]], [[0, 0], [2, 2]]]
    recipes = [{"maps": m, "moves": mv, "pos": p, "c": c} for m in (1, 3) for mv in singles + doubles for p in ("all", "last") for c in SCALES]
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    hooks = X.install(model, T_L)
    cache = {}

    def amap(m, i, j, h):
        key = (m, i, j, h)
        if key not in cache:
            fn = X.find("maps", f"f_{S_L[i]}_{T_L[j]}_{h}.pt") if m == 1 else os.path.join(X.res("maps3_q2_q4"), f"f_{S_L[i]}_{T_L[j]}_{h}.pt")
            cache[key] = X.tiny_map(torch.load(fn)["A"].to(L.DEV), key)
        return cache[key]

    def credit(items, scores, true_of=None, all_items=None):
        if true_of is None:
            return [places(it, s)[0] for it, s in zip(items, scores)]
        return [None if true_of[i] < 0 else places(dict(it, true=all_items[true_of[i]]["true"]), s)[0] for i, (it, s) in enumerate(zip(items, scores))]

    def rows_of(it, pos, free=False):
        n1 = len(it["N1"]) if "N1" in it else len(it["N"])
        if pos == "all":
            return (it["N"], slice(0, n1 if free else None))
        return ([it["N"][n1 - 1]], [n1 - 1]) if free else ([it["N1"][-1], it["N2"][-1]], [n1 - 1, len(it["N"]) - 1])

    def moved(rec, h, dfit, i):
        """-> {4B layer: the 2B difference of item i moved, every token of the name (unscaled)}."""
        return {T_L[j]: dfit[S_L[k]][i].to(L.DEV).float() @ amap(rec["maps"], k, j, h).T for k, j in rec["moves"]}

    def spec(it, rec, vecs, like=None, free=False):
        """vecs, like: {layer: tokens x width}. The vectors at the recipe's tokens, at its scale; with `like`, each
        token's vector is set to the size of like's (times the scale)."""
        pos, rows = rows_of(it, rec["pos"], free)
        out = {}
        for lay, v in vecs.items():
            x = rec["c"] * v[rows]
            out[lay] = (pos, x if like is None else X.to_norm(x, rec["c"] * like[lay][rows]))
        return out

    for kind in kinds:
        fits, scr = X.FITS[kind]
        cells = [(f, h) for f in fits for h in (0, 1)]
        tk = time.time()

        def world(w):
            P, forced, free = X.world_items(tok, w)
            r2 = X.load("q2", "reads", f"w{w}.json")
            assert [f[:3] for f in r2["forced"]] == [[it["person"], it["attr"], it["true"]] for it in forced]
            assert [f[3:] for f in r2["forced"]] == [[len(it["N1"]), len(it["N2"])] for it in forced]
            d = {f: torch.load(X.find("q2", "diffs", f"w{w}_{f}.pt"))["d"] for f in fits + ([scr] if scr else [])}
            return P, forced, free, r2["donor"], d
        # ---------------------------------------------------- the choice (selection people of the first world, map half 0)
        w0 = worlds[0]
        P, forced, free, donor, d = world(w0)
        sel, scored = X.split_people(w0)
        idx = [i for i, it in enumerate(forced) if it["person"] in sel and (scr or donor[i] >= 0)]
        items = [forced[i] for i in idx]

        def mean_credit(sp):
            return float(np.mean(credit(items, X.read_patched(model, slot, items, sp))))
        if a.fix:
            chosen = json.load(open(X.res(f"choice_ceil_{kind}.json")))["chosen"]
            assert chosen != BASE, "the chosen recipe is V-24's: nothing to score beside it"
            print(f"fix {kind}: chosen {chosen} beside {BASE}", flush=True)
        else:
            bare = mean_credit(lambda k: None)
            table = []
            for rec in recipes:
                vals = []
                for f in fits:
                    own = [moved(rec, 0, d[f], i) for i in idx]
                    nul = [moved(rec, 0, d[scr], i) if scr else moved(rec, 0, d[f], donor[i]) for i in idx]
                    o = mean_credit(lambda k: spec(items[k], rec, own[k]))
                    r = mean_credit(lambda k: spec(items[k], rec, nul[k], like=own[k]))
                    vals.append([round(o, 6), round(r, 6)])
                table.append(dict(rec, own=round(float(np.mean([v[0] for v in vals])), 6), null=round(float(np.mean([v[1] for v in vals])), 6),
                                  own_minus_null=round(float(np.mean([v[0] - v[1] for v in vals])), 6), cells=vals))
            best = max(table, key=lambda t: (t["own_minus_null"], -t["maps"], -len(t["moves"]), t["pos"] == "all", -t["c"], -t["moves"][0][1], -t["moves"][0][0]))
            chosen = {k: best[k] for k in ("maps", "moves", "pos", "c")}
            base_row = next(t for t in table if {k: t[k] for k in BASE} == BASE)
            marg = lambda key, val: max(t["own_minus_null"] for t in table if t[key] == val)
            choice = {"arm": f"ceil_{kind}", "world": w0, "selection_people": sel, "facts": len(items), "null": "scrambled" if scr else "donor", "bare": round(bare, 6),
                      "chosen": chosen, "layers": [[S_L[k], T_L[j]] for k, j in chosen["moves"]], "own_minus_null": best["own_minus_null"], "own": best["own"],
                      "baseline": {"own_minus_null": base_row["own_minus_null"], "own": base_row["own"]},
                      "best_by": {"maps": {str(m): marg("maps", m) for m in (1, 3)}, "pos": {p: marg("pos", p) for p in ("all", "last")}, "c": {str(c): marg("c", c) for c in SCALES},
                                  "one layer": max(t["own_minus_null"] for t in table if len(t["moves"]) == 1), "two layers": max(t["own_minus_null"] for t in table if len(t["moves"]) == 2)},
                      "table": table, "secs": round(time.time() - tk, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
            json.dump(choice, open(X.res(f"choice_ceil_{kind}.json"), "w"), indent=1)
            print(f"choice {kind}:", {k: v for k, v in choice.items() if k not in ("table", "selection_people")}, flush=True)
        # ---------------------------------------------------- the scored pass: the chosen recipe and V-24's
        todo = {"chosen": chosen} if chosen == BASE else {"chosen": chosen, "baseline": BASE}
        for w in worlds:
            t1 = time.time()
            if w != w0:
                P, forced, free, donor, d = world(w)
                sel, scored = X.split_people(w)
            n = len(forced)
            fidx = [i for i, it in enumerate(free) if it["person"] in scored]
            fitems = [free[i] for i in fidx]
            truth = [P[it["person"]]["facts"][it["attr"]]["true"] for it in fitems]
            cr = lambda scores, true_of=None: credit(forced, scores, true_of, forced)
            wd = lambda vals: [x if donor[i] >= 0 else None for i, x in enumerate(vals)]
            res = {"arm": f"ceil_{kind}", "world": w, "forced": [[it["person"], it["attr"], it["true"]] for it in forced], "donor": donor, "scored_people": scored, "F_facts": fidx,
                   "F_null": "R" if scr else "donor", "bare": cr(X.read_patched(model, slot, forced, lambda i: None)),
                   "F_bare": [int(W.answered(x, V.POOL[it["attr"]][t])) for x, it, t in zip(X.generate_patched(model, slot, tok, fitems, lambda k: None), fitems, truth)], "recipes": {}}
            for rname, rec in todo.items():
                out = {"recipe": rec, "P": {}, "P_donor_value": {}, "F": {}, "F_samples": {}, "size": {}}
                for f, h in cells:
                    key = f"{f}|{h}"
                    own = [moved(rec, h, d[f], i) for i in range(n)]
                    rg = torch.Generator().manual_seed(24900 + 100 * w + 10 * "VT".index(kind) + 2 * fits.index(f) + h)
                    rnd = [{lay: torch.randn(v.shape, generator=rg).to(L.DEV) for lay, v in own[i].items()} for i in range(n)]
                    so = X.read_patched(model, slot, forced, lambda i: spec(forced[i], rec, own[i]))
                    sd = X.read_patched(model, slot, forced, lambda i: None if donor[i] < 0 else spec(forced[i], rec, own[donor[i]], like=own[i]))
                    out["P"][f"T:own|{key}"], out["P"][f"T:donor|{key}"] = cr(so), wd(cr(sd))
                    out["P_donor_value"][f"T:donor|{key}"], out["P_donor_value"][f"T:own|{key}"] = cr(sd, donor), cr(so, donor)
                    out["P"][f"T:random|{key}"] = cr(X.read_patched(model, slot, forced, lambda i: spec(forced[i], rec, rnd[i], like=own[i])))
                    if scr:
                        rr = [moved(rec, h, d[scr], i) for i in range(n)]
                        out["P"][f"T:R|{key}"] = cr(X.read_patched(model, slot, forced, lambda i: spec(forced[i], rec, rr[i], like=own[i])))
                    nul = rr if scr else [own[donor[i]] if donor[i] >= 0 else None for i in range(n)]
                    gen = lambda vecs, like: X.generate_patched(model, slot, tok, fitems, lambda k: None if vecs[fidx[k]] is None else spec(fitems[k], rec, vecs[fidx[k]], like=None if like is None else like[fidx[k]], free=True))
                    for cfg, reps in ((f"T:own|{key}", gen(own, None)), (f"T:{res['F_null']}|{key}", gen(nul, own))):
                        out["F"][cfg] = [int(W.answered(x, V.POOL[it["attr"]][t])) for x, it, t in zip(reps, fitems, truth)]
                        out["F_samples"][cfg] = reps[:4]
                    out["size"][key] = {str(lay): round(float(np.mean([float((rec["c"] * own[i][lay]).norm(dim=1).mean()) for i in range(n)])), 4) for lay in own[0]}
                    del own, rnd
                res["recipes"][rname] = out
                keep = [i for i, it in enumerate(forced) if it["person"] in scored]
                print(f"{kind} w{w} {rname} forced:", {k: round(100 * float(np.mean([v[i] for i in keep if v[i] is not None])), 1) for k, v in out["P"].items()}, flush=True)
                print(f"{kind} w{w} {rname} free:", {k: round(100 * float(np.mean(v)), 1) for k, v in out["F"].items()}, flush=True)
            res["secs"] = round(time.time() - t1, 1)
            json.dump(res, open(os.path.join(L.RES, f"{tag}_{kind}_w{w}.json"), "w"))
            if not L.TINY:
                torch.cuda.empty_cache()
        del d
    for h in hooks:
        h.remove()
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"{tag}:{a.kinds}:w{a.worlds}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"ceil exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
