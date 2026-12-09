"""V-24c, part (i): one arm on a receiver of another developer (bare, forward passes).
    python armc.py --kind V|T --worlds 4,5          (V17_MODEL = o7 | r3 | g2)

  V   the 2B's verdict fits' differences (V_0, V_1; scrambled R_0);     T   the 2B's value-loss fit's (T17_0).

The sender's difference at a name is one vector per occurrence of the name (its last token's, or the mean over its
tokens). Schemes (PLAN.md section 3): LL the last token's difference, moved by the map of last-token states, added at
the receiver's last token of the occurrence; MA the mean difference, moved by the map of mean states, added at every
token of the occurrence; LA the last token's difference, moved by the map of last-token states, added at every token.

Choice (frozen rule, PLAN.md section 4): over the 3 schemes, the 3 x 3 layer pairs and the scales 1, 2, 4, 8, with the
map of half 0, the mean over the fits of own minus null on world 4's 16 selection people is maximised; the null is the
scrambled fit's moved difference at the same size per occurrence (V) or another person's (T; facts with a donor); ties
go to the smaller scale, the lower receiver layer, the lower sender layer, then LL, MA, LA. Written to
results/choice_<recv>_<kind>.json before any scored reading.

Scored, per world, as V-24b's arm.py: bare; per cell (fit x map half) T:own, T:donor (on this person's value and on
the donor's), T:random, T:R (V), T:own@c1; free replies bare, T:own and the selection null.
Control at this choice: the receiver's own difference of states (A minus B, reduced the same way, at B's subject) and
the 2B's moved one; the reply holds A's answer. If its line fails, once more at the scheme's layer pair of highest
held-out R2 (reported beside; the label does not change).
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V, W, K
from readb import places

LINE_CONTROL, FLOOR_OWN, MIN_PAIRS = 0.40, 0.30, 100


def control_line(rate, n_pairs):
    at_c = float(np.mean([rate[f"map|{h}"] for h in (0, 1) if f"map|{h}" in rate]))
    at_1 = float(np.mean([rate[f"map@c1|{h}"] for h in (0, 1) if f"map@c1|{h}" in rate])) if "map@c1|0" in rate else at_c
    own = rate["own"] - rate["bare"]
    ratio = (max(at_c, at_1) - rate["bare"]) / own if own > 0 else float("nan")
    return at_c, at_1, ratio, bool(n_pairs >= MIN_PAIRS and rate["own"] >= FLOOR_OWN and not np.isnan(ratio) and ratio >= LINE_CONTROL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["V", "T"])
    ap.add_argument("--worlds", required=True)
    a = ap.parse_args()
    t0 = time.time()
    tgt, src = L.MODEL, X.SENDER
    assert tgt in X.RECEIVERS
    fits, scr = X.FITS[a.kind]
    worlds = [int(x) for x in a.worlds.split(",")]
    name = f"{tgt}_{a.kind}"
    cfn = X.res(f"choice_{name}.json")
    assert not os.path.exists(cfn), "this arm exists"
    X.probe(L.RES)
    tag = f"{src}_{tgt}"
    mdir, sets, mnum = X.res(f"maps_{tag}"), json.load(open(X.res(f"sets_{tag}.json"))), json.load(open(X.res(f"maps_{tag}.json")))["forward"]
    S_L, T_L = X.GRID[src], X.GRID[tgt]
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    hooks = X.install(model, T_L)

    def amap(kind, ls, lt, h):
        return X.tiny_map(torch.load(os.path.join(mdir, f"f_{kind}_{ls}_{lt}_{h}.pt"))["A"].to(L.DEV), (kind, ls, lt, h))

    def dred(w, fit):
        d = torch.load(os.path.join(X.res(src), "dred", f"w{w}_{fit}.pt"))
        return d["d"], d["forced"]                               # {layer: items x occurrence x (last, mean) x width}

    def credit(items, scores, true_of=None, all_items=None):
        if true_of is None:
            return [places(it, s)[0] for it, s in zip(items, scores)]
        return [None if true_of[i] < 0 else places(dict(it, true=all_items[true_of[i]]["true"]), s)[0] for i, (it, s) in enumerate(zip(items, scores))]
    cells = [(f, h) for f in fits for h in (0, 1)]
    KI = {k: i for i, k in enumerate(X.KINDS)}

    def world(w):
        P, forced, free = X.world_items(tok, w)
        r2 = X.load(src, "reads", f"w{w}.json")                 # the sender's reading of this world (V-24b): its facts and its donors
        assert [f[:3] for f in r2["forced"]] == [[it["person"], it["attr"], it["true"]] for it in forced]
        d = {}
        for f in fits + ([scr] if scr else []):
            d[f], fo = dred(w, f)
            assert fo == [x[:3] for x in r2["forced"]]
        return P, forced, free, r2["donor"], d

    # ------------------------------------------------------------ 1. the choice, on the first world's selection people (map half 0)
    w0 = worlds[0]
    P, forced, free, donor, d = world(w0)
    sel, scored = X.split_people(w0)
    idx = [i for i, it in enumerate(forced) if it["person"] in sel and (scr or donor[i] >= 0)]
    items = [forced[i] for i in idx]
    occs = [[it["N1"], it["N2"]] for it in items]

    def mean_credit(spec):
        return float(np.mean(credit(items, X.read_patched(model, slot, items, spec))))
    bare = mean_credit(lambda k: None)
    table = []
    for kind in X.KINDS:
        schemes = [s for s in X.SCHEMES if X.KIND_OF[s] == kind]
        for ls in S_L:
            for lt in T_L:
                A = amap(kind, ls, lt, 0)
                mv = lambda fit, rows: [d[fit][ls][i, :, KI[kind]].to(L.DEV).float() @ A.T for i in rows]          # per item: occurrences x width
                rr = mv(scr, idx) if scr else None
                for f in fits:
                    own = mv(f, idx)
                    nul = rr if scr else mv(f, [donor[i] for i in idx])
                    for s in schemes:
                        for c in X.CS:
                            o = mean_credit(lambda k: {lt: X.spread(s, occs[k], c * own[k])})
                            r = mean_credit(lambda k: {lt: X.spread(s, occs[k], X.to_norm(nul[k], c * own[k]))})
                            table.append({"scheme": s, "ls": ls, "lt": lt, "fit": f, "c": c, "own": round(o, 6), "null": round(r, 6)})
                del A
        print("kind", kind, "done", round(time.time() - t0), "s", flush=True)
    grid = {}
    for s in X.SCHEMES:
        for ls in S_L:
            for lt in T_L:
                for c in X.CS:
                    rows = [t for t in table if (t["scheme"], t["ls"], t["lt"], t["c"]) == (s, ls, lt, c)]
                    assert len(rows) == len(fits)
                    grid[(s, ls, lt, c)] = round(float(np.mean([t["own"] - t["null"] for t in rows])), 6)
    best = max(grid, key=lambda k: (grid[k], -k[3], -k[2], -k[1], -X.SCHEMES.index(k[0])))
    s, ls, lt, c = best
    kind = X.KIND_OF[s]
    choice = {"arm": name, "world": w0, "selection_people": sel, "facts": len(items), "null": "scrambled" if scr else "donor", "bare": round(bare, 6), "scheme": s, "ls": ls, "lt": lt, "c": c,
              "own_minus_null": grid[best], "best_per_scheme": {x: max(v for k, v in grid.items() if k[0] == x) for x in X.SCHEMES},
              "grid": [{"scheme": k[0], "ls": k[1], "lt": k[2], "c": k[3], "own_minus_null": v,
                        "own": round(float(np.mean([t["own"] for t in table if (t["scheme"], t["ls"], t["lt"], t["c"]) == k])), 6)} for k, v in grid.items()],
              "table": table, "secs": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(choice, open(cfn, "w"), indent=1)
    print("choice:", {k: v for k, v in choice.items() if k not in ("grid", "table", "selection_people")}, flush=True)
    del table

    # ------------------------------------------------------------ 2. the scored pass
    A = [amap(kind, ls, lt, h) for h in (0, 1)]
    for w in worlds:
        t1 = time.time()
        if w != w0:
            P, forced, free, donor, d = world(w)
            sel, scored = X.split_people(w)
        n = len(forced)
        occs = [[it["N1"], it["N2"]] for it in forced]
        dd = {f: d[f][ls][:, :, KI[kind]].to(L.DEV).float() for f in d}          # items x occurrences x width

        def run(vecs):
            return X.read_patched(model, slot, forced, lambda i: None if vecs is None or vecs[i] is None else {lt: X.spread(s, occs[i], vecs[i])})

        def cr(scores, true_of=None):
            return credit(forced, scores, true_of, forced)

        def with_donor(vals):
            return [x if donor[i] >= 0 else None for i, x in enumerate(vals)]
        res = {"arm": name, "world": w, "scheme": s, "ls": ls, "lt": lt, "c": c, "forced": [[it["person"], it["attr"], it["true"]] for it in forced], "donor": donor,
               "scored_people": scored, "P": {}, "P_donor_value": {}, "size": {},
               "name_tokens": [round(float(np.mean([len(o) for oc in occs for o in oc])), 2), int(max(len(o) for oc in occs for o in oc))]}
        res["P"]["bare"] = cr(run(None))
        vec = {}
        for f, h in cells:
            key = f"{f}|{h}"
            own = [c * (dd[f][i] @ A[h].T) for i in range(n)]
            vec[key] = {"own": own, "donor": [None if donor[i] < 0 else X.to_norm(own[donor[i]], own[i]) for i in range(n)]}
            rg = torch.Generator().manual_seed(24300 + 1000 * X.RECEIVERS.index(tgt) + 100 * w + 10 * "VT".index(a.kind) + 2 * fits.index(f) + h)
            rnd = [X.to_norm(torch.randn(own[i].shape, generator=rg).to(L.DEV), own[i]) for i in range(n)]
            so = run(own)
            res["P"][f"T:own|{key}"] = cr(so)
            sd = run(vec[key]["donor"])
            res["P"][f"T:donor|{key}"] = with_donor(cr(sd))
            res["P_donor_value"][f"T:donor|{key}"] = cr(sd, donor)
            res["P_donor_value"][f"T:own|{key}"] = cr(so, donor)
            res["P"][f"T:random|{key}"] = cr(run(rnd))
            if scr:
                vec[key]["R"] = [X.to_norm(dd[scr][i] @ A[h].T, own[i]) for i in range(n)]
                res["P"][f"T:R|{key}"] = cr(run(vec[key]["R"]))
            if c != 1:
                res["P"][f"T:own@c1|{key}"] = cr(run([v / c for v in own]))
            res["size"][f"T:own|{key}"] = round(float(np.mean([float(own[i].norm(dim=1).mean()) for i in range(n)])), 4)
        res["secs_forced"] = round(time.time() - t1, 1)
        keep = [i for i, it in enumerate(forced) if it["person"] in scored]
        print(f"w{w} forced:", {k: round(100 * float(np.mean([v[i] for i in keep if v[i] is not None])), 1) for k, v in res["P"].items()}, flush=True)
        t1 = time.time()
        fidx = [i for i, it in enumerate(free) if it["person"] in scored]
        fitems = [free[i] for i in fidx]

        def gen_free(vecs):
            def spec(k):
                v = None if vecs is None else vecs[fidx[k]]
                return None if v is None else {lt: X.spread(s, [fitems[k]["N"]], v[:1])}
            return X.generate_patched(model, slot, tok, fitems, spec)
        null_kind = "R" if scr else "donor"
        fr = {"bare": gen_free(None)}
        for key in vec:
            fr[f"T:own|{key}"] = gen_free(vec[key]["own"])
            fr[f"T:{null_kind}|{key}"] = gen_free(vec[key][null_kind])
        truth = [P[it["person"]]["facts"][it["attr"]]["true"] for it in fitems]
        res["F_facts"], res["F_null"] = fidx, null_kind
        res["F"] = {cfg: [int(W.answered(x, V.POOL[it["attr"]][t])) for x, it, t in zip(reps, fitems, truth)] for cfg, reps in fr.items()}
        res["F_samples"] = {cfg: reps[:4] for cfg, reps in fr.items()}
        res["secs_free"] = round(time.time() - t1, 1)
        print(f"w{w} free:", {k: round(100 * float(np.mean(v)), 1) for k, v in res["F"].items()}, flush=True)
        json.dump(res, open(os.path.join(L.RES, f"arm_{a.kind}_w{w}.json"), "w"))
        del dd, vec
        if not L.TINY:
            torch.cuda.empty_cache()

    # ------------------------------------------------------------ 3. the positive control at this choice
    t1 = time.time()
    pq = X.popqa(tok, sets["ids"])
    idxp = json.load(open(os.path.join(L.RES, "feats", "popqa_idx.json")))
    row_t = {j: k for k, j in enumerate(idxp)}
    pairs, nullp = sets["pairs"], sets["pair_null"]
    citems = [{"ids": pq[b]["ids"], "S": pq[b]["S"]} for _, b in pairs]
    ma = [K.matcher(pq[a_]["answers"] + [pq[a_]["obj"]]) for a_, _ in pairs]
    mb = [K.matcher(pq[b]["answers"] + [pq[b]["obj"]]) for _, b in pairs]

    def control(ls_, lt_, halves, with_null):
        fs = np.load(os.path.join(X.res(src), "feats", f"popqa_{kind}_L{ls_}.npy"), mmap_mode="r")
        ft = np.load(os.path.join(L.RES, "feats", f"popqa_{kind}_L{lt_}.npy"), mmap_mode="r")
        ss = lambda j: torch.from_numpy(np.asarray(fs[j:j + 1], dtype=np.float32)).to(L.DEV)
        stt = lambda j: torch.from_numpy(np.asarray(ft[row_t[j]:row_t[j] + 1], dtype=np.float32)).to(L.DEV)
        Ac = {h: (A[h] if (ls_, lt_) == (ls, lt) else amap(kind, ls_, lt_, h)) for h in halves}
        sp = lambda t, u: {lt_: X.spread(s, [citems[t]["S"]], u)}
        conds = {"bare": lambda t: None, "own": lambda t: sp(t, stt(pairs[t][0]) - stt(pairs[t][1]))}
        for h in halves:
            conds[f"map|{h}"] = lambda t, h=h: sp(t, c * ((ss(pairs[t][0]) - ss(pairs[t][1])) @ Ac[h].T))
            if c != 1:
                conds[f"map@c1|{h}"] = lambda t, h=h: sp(t, (ss(pairs[t][0]) - ss(pairs[t][1])) @ Ac[h].T)
        if with_null:
            conds["null|0"] = lambda t: None if nullp[t] < 0 else sp(t, c * ((ss(pairs[nullp[t]][0]) - ss(pairs[nullp[t]][1])) @ Ac[0].T))
        hits, samples = {}, {}
        for cname, spec in conds.items():
            reps = X.generate_patched(model, slot, tok, citems, spec, max_new=X.MAX_NEW_QA, bs=L.BS_KNOWN)
            hits[cname] = [[int(bool(ma[t].search(K.norm(r)))), int(bool(mb[t].search(K.norm(r))))] for t, r in enumerate(reps)]
            samples[cname] = reps[:4]
            print("control", (ls_, lt_), cname, "A's answer", round(float(np.mean([x[0] for x in hits[cname]])), 3), "B's answer", round(float(np.mean([x[1] for x in hits[cname]])), 3), flush=True)
        return hits, samples
    con = {"arm": name, "pairs": pairs, "pair_null": nullp, "scheme": s, "ls": ls, "lt": lt, "c": c, "relations": [pq[b]["rel"] for _, b in pairs]}
    con["hits"], con["samples"] = control(ls, lt, (0, 1), True)
    rate = {k: float(np.mean([x[0] for x in v])) for k, v in con["hits"].items()}
    met = control_line(rate, len(pairs))[3]
    if not met:
        r2 = {(a_, b_): float(np.mean([mnum[f"{kind}_{a_}_{b_}_{h}"]["r2_other"] for h in (0, 1)])) for a_ in S_L for b_ in T_L}
        ref = max(r2, key=lambda k: (r2[k], -k[1], -k[0]))
        con["reference"] = {"ls": ref[0], "lt": ref[1], "r2": round(r2[ref], 4)}
        if ref != (ls, lt):
            con["reference"]["hits"], _ = control(ref[0], ref[1], (0, 1), False)
    con["secs"] = round(time.time() - t1, 1)
    json.dump(con, open(os.path.join(L.RES, f"control_{a.kind}.json"), "w"))
    for h in hooks:
        h.remove()
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"armc:{a.kind}:w{a.worlds}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"armc exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
