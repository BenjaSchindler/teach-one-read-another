"""V-24d, part 2: the rotation beside the ridge map, and the controls at the level of the map, in one process.

    V17_MODEL=q4|r3 python arm2.py --kinds V,T --worlds 4,5 [--nofree]
        -> results/choice_rot_<recv>_<kind>.json, results/<recv>/p2_<kind>_w<W>.json

The recipe is the earlier tests' (arm1.PLACE): q4, V-24's (the difference of every name token, 2B layer 5 -> 4B layer
5, scale 4); r3, V-24c's (the mean difference of each occurrence at every token, 5 -> 10, scale 8). The one choice, on
world 4's selection people with the maps of half 0: the rotation's form,
  fit    scale x (s W) d: the published form, at the recipe's scale
  size   W d set to the size of the ridge map's moved vector (token by token)
by the mean over the fits of own minus null (the scrambled fit's for the verdict fits, the donor's for the value-loss
fit, moved by the same map and set to own's size); a tie goes to `fit`.
Scored arms: T: the ridge map (own, donor, R, random); Q: the rotation in the chosen form (own, donor, R) and
Q:own_other (the other form); C: the controls, the person's own difference through a map that should carry nothing:
C:rotshuf and C:randrot set to the rotation arm's size, C:ridgeshuf set to the ridge arm's size.
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V, W
from arm1 import PLACE, SRC_LAYER, KI, lay_of, map_file, root_file, credit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--nofree", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    recv = L.MODEL
    assert recv in ("q4", "r3")
    cfg = PLACE[recv]
    ls, lt, c = lay_of("q2", SRC_LAYER), lay_of(recv, cfg["layer"]), cfg["c"]
    kinds, worlds = a.kinds.split(","), [int(x) for x in a.worlds.split(",")]
    for k in kinds:
        assert not os.path.exists(X.res(f"choice_rot_{recv}_{k}.json")), "this arm exists"
    X.probe(L.RES)
    rdir = X.res(f"rot_q2_{recv}")
    print(f"receiver {recv}: 2B layer {ls} -> layer {lt}, scale {c}, ridge maps {[map_file(recv, h) for h in (0, 1)]}, rotations {rdir}", flush=True)
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    hooks = X.install(model, [lt])
    A = [X.tiny_map(torch.load(map_file(recv, h))["A"].to(L.DEV), (recv, h)) for h in (0, 1)]
    Mx = {name: [X.tiny_map(torch.load(os.path.join(rdir, f"{name}_{h}.pt"))["A"].to(L.DEV), (recv, name, h)) for h in (0, 1)] for name in ("rot", "rotshuf", "ridgeshuf", "rand")}
    tokens = recv == "q4"                                   # the 4B takes the difference of every token; granite one vector per occurrence

    for kind in kinds:
        fits, scr = X.FITS[kind]
        cells = [(f, h) for f in fits for h in (0, 1)]
        tk = time.time()

        def world(w):
            P, forced, free = X.world_items(tok, w)
            r2 = X.load("q2", "reads", f"w{w}.json")
            assert [f[:3] for f in r2["forced"]] == [[it["person"], it["attr"], it["true"]] for it in forced]
            raw = {}
            for f in fits + ([scr] if scr else []):
                if tokens:
                    raw[f] = [x.to(L.DEV).float() for x in torch.load(X.find("q2", "diffs", f"w{w}_{f}.pt"))["d"][ls]]
                else:
                    d = torch.load(X.find("q2", "dred", f"w{w}_{f}.pt"))
                    assert d["forced"] == [x[:3] for x in r2["forced"]]
                    raw[f] = d["d"][ls][:, :, KI].to(L.DEV).float()

            def src(f, j, i):
                """The 2B difference of item j of fit f, laid on the name tokens of item i in this receiver -> (positions, rows).
                (A donor has the person's numbers of name tokens in the 2B and the 4B; in granite the mean vector goes to every token.)"""
                it = forced[i]
                return (it["N"], raw[f][j]) if tokens else X.spread("MA", [it["N1"], it["N2"]], raw[f][j])
            base = {f: [src(f, i, i) for i in range(len(forced))] for f in raw}
            assert all(len(p) == v.shape[0] for f in base for p, v in base[f])
            return P, forced, free, r2["donor"], base, src

        def read(items, base_of, mat, like=None, scale=1.0):
            """base_of(k) -> (positions, rows) or None; the rows through `mat`, times scale, or set to the size of like(k)."""
            def spec(k):
                b = base_of(k)
                if b is None:
                    return None
                v = scale * (b[1] @ mat.T)
                return {lt: (b[0], v if like is None else X.to_norm(v, like(k)))}
            return X.read_patched(model, slot, items, spec)
        # ---------------------------------------------------- the choice of the rotation's form (selection people, half 0)
        w0 = worlds[0]
        P, forced, free, donor, base, src = world(w0)
        sel, scored = X.split_people(w0)
        idx = [i for i, it in enumerate(forced) if it["person"] in sel and (scr or donor[i] >= 0)]
        items = [forced[i] for i in idx]
        mc = lambda scores: float(np.mean(credit(items, scores)))
        table = []
        for f in fits:
            ridge = [c * (base[f][i][1] @ A[0].T) for i in idx]
            nul = (lambda k: base[scr][idx[k]]) if scr else (lambda k: src(f, donor[idx[k]], idx[k]))
            for form in ("fit", "size"):
                own = [c * (base[f][i][1] @ Mx["rot"][0].T) if form == "fit" else X.to_norm(base[f][i][1] @ Mx["rot"][0].T, ridge[k]) for k, i in enumerate(idx)]
                o = mc(X.read_patched(model, slot, items, lambda k: {lt: (base[f][idx[k]][0], own[k])}))
                r = mc(read(items, nul, Mx["rot"][0], like=lambda k: own[k]))
                table.append({"fit": f, "form": form, "own": round(o, 6), "null": round(r, 6)})
        score = {form: round(float(np.mean([t["own"] - t["null"] for t in table if t["form"] == form])), 6) for form in ("fit", "size")}
        form = "fit" if score["fit"] >= score["size"] else "size"
        choice = {"arm": f"rot_{recv}_{kind}", "world": w0, "selection_people": sel, "facts": len(items), "null": "scrambled" if scr else "donor", "form": form, "own_minus_null": score, "table": table,
                  "recipe": {"ls": ls, "lt": lt, "c": c}, "secs": round(time.time() - tk, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(choice, open(X.res(f"choice_rot_{recv}_{kind}.json"), "w"), indent=1)
        print(f"choice {kind}:", {k: v for k, v in choice.items() if k not in ("table", "selection_people")}, flush=True)
        # ---------------------------------------------------- the scored pass
        for w in worlds:
            t1 = time.time()
            if w != w0:
                P, forced, free, donor, base, src = world(w)
                sel, scored = X.split_people(w)
            n = len(forced)
            wd = lambda vals: [x if donor[i] >= 0 else None for i, x in enumerate(vals)]
            cr = lambda scores, true_of=None: credit(forced, scores, true_of)
            res = {"part": 2, "recv": recv, "kind": kind, "world": w, "recipe": {"ls": ls, "lt": lt, "c": c}, "form": form, "forced": [[it["person"], it["attr"], it["true"]] for it in forced],
                   "donor": donor, "scored_people": scored, "P": {"bare": cr(read(forced, lambda i: None, A[0]))}, "P_donor_value": {}, "size": {}}
            keepv = {}
            for f, h in cells:
                key = f"{f}|{h}"
                own_of = lambda i: base[f][i]
                don_of = lambda i: None if donor[i] < 0 else src(f, donor[i], i)
                ridge = [c * (base[f][i][1] @ A[h].T) for i in range(n)]
                rmat = Mx["rot"][h]
                rot = {"fit": [c * (base[f][i][1] @ rmat.T) for i in range(n)], "size": [X.to_norm(base[f][i][1] @ rmat.T, ridge[i]) for i in range(n)]}
                direct = lambda vs: X.read_patched(model, slot, forced, lambda i: {lt: (base[f][i][0], vs[i])})
                so = direct(ridge)
                sd = read(forced, don_of, A[h], like=lambda i: ridge[i])
                res["P"][f"T:own|{key}"], res["P"][f"T:donor|{key}"] = cr(so), wd(cr(sd))
                res["P_donor_value"][f"T:own|{key}"], res["P_donor_value"][f"T:donor|{key}"] = cr(so, donor), cr(sd, donor)
                rg = torch.Generator().manual_seed(24450 + 1000 * ("q4", "r3").index(recv) + 100 * w + 10 * "VT".index(kind) + 2 * fits.index(f) + h)
                rnd = [X.to_norm(torch.randn(ridge[i].shape, generator=rg).to(L.DEV), ridge[i]) for i in range(n)]
                res["P"][f"T:random|{key}"] = cr(direct(rnd))
                qo = direct(rot[form])
                qd = read(forced, don_of, rmat, like=lambda i: rot[form][i])
                res["P"][f"Q:own|{key}"], res["P"][f"Q:donor|{key}"] = cr(qo), wd(cr(qd))
                res["P_donor_value"][f"Q:own|{key}"], res["P_donor_value"][f"Q:donor|{key}"] = cr(qo, donor), cr(qd, donor)
                res["P"][f"Q:own_other|{key}"] = cr(direct(rot["size" if form == "fit" else "fit"]))
                if scr:
                    res["P"][f"T:R|{key}"] = cr(read(forced, lambda i: base[scr][i], A[h], like=lambda i: ridge[i]))
                    res["P"][f"Q:R|{key}"] = cr(read(forced, lambda i: base[scr][i], rmat, like=lambda i: rot[form][i]))
                res["P"][f"C:rotshuf|{key}"] = cr(read(forced, own_of, Mx["rotshuf"][h], like=lambda i: rot[form][i]))
                res["P"][f"C:randrot|{key}"] = cr(read(forced, own_of, Mx["rand"][h], like=lambda i: rot[form][i]))
                res["P"][f"C:ridgeshuf|{key}"] = cr(read(forced, own_of, Mx["ridgeshuf"][h], like=lambda i: ridge[i]))
                sz = lambda vs: round(float(np.mean([float(v.norm(dim=1).mean()) for v in vs])), 4)
                res["size"][key] = {"ridge": sz(ridge), "rot fit": sz(rot["fit"]), "rot size": sz(rot["size"]),
                                    "cosine of rot and ridge": round(float(np.mean([float(torch.nn.functional.cosine_similarity(rot["fit"][i], ridge[i], dim=1).mean()) for i in range(n)])), 4)}
                if h == 0:
                    keepv[f] = {"T:own": ridge, "Q:own": rot[form]}
            keep = [i for i, it in enumerate(forced) if it["person"] in scored]
            print(f"{kind} w{w} forced:", {k: round(100 * float(np.mean([v[i] for i in keep if v[i] is not None])), 1) for k, v in res["P"].items()}, flush=True)
            res["secs_forced"] = round(time.time() - t1, 1)
            if not a.nofree:
                t1 = time.time()
                fidx = [i for i, it in enumerate(free) if it["person"] in scored]
                fitems = [free[i] for i in fidx]
                truth = [P[it["person"]]["facts"][it["attr"]]["true"] for it in fitems]
                n1 = lambda k: len(fitems[k]["N"])                                 # the free prompt holds the first occurrence alone

                def gen(vs):
                    return X.generate_patched(model, slot, tok, fitems, lambda k: None if vs is None or vs[fidx[k]] is None else {lt: (fitems[k]["N"], vs[fidx[k]][:n1(k)])})
                fr = {"bare": gen(None)}
                for f in fits:
                    key = f"{f}|0"
                    nsrc = base[scr] if scr else [None if donor[i] < 0 else src(f, donor[i], i) for i in range(n)]
                    null = [None if nsrc[i] is None else X.to_norm(nsrc[i][1] @ A[0].T, keepv[f]["T:own"][i]) for i in range(n)]
                    fr[f"T:own|{key}"], fr[f"Q:own|{key}"], fr[f"T:null|{key}"] = gen(keepv[f]["T:own"]), gen(keepv[f]["Q:own"]), gen(null)
                res["F_facts"], res["F_null"] = fidx, "R" if scr else "donor"
                res["F"] = {cfg_: [int(W.answered(x, V.POOL[it["attr"]][t])) for x, it, t in zip(reps, fitems, truth)] for cfg_, reps in fr.items()}
                res["F_samples"] = {cfg_: reps[:4] for cfg_, reps in fr.items()}
                res["secs_free"] = round(time.time() - t1, 1)
                print(f"{kind} w{w} free:", {k: round(100 * float(np.mean(v)), 1) for k, v in res["F"].items()}, flush=True)
            json.dump(res, open(os.path.join(L.RES, f"p2_{kind}_w{w}.json"), "w"))
            del keepv
            if not L.TINY:
                torch.cuda.empty_cache()
        del base, src
    for h in hooks:
        h.remove()
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"arm2:{a.kinds}:w{a.worlds}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"arm2 exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
