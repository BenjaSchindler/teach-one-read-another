"""V-24b: one arm on its target model (bare, forward passes): the choice of layers and scale on world 4's 16 selection
people, then the scored pass of each world, the free replies and the positive control.
    python arm.py --arm a|bV|bT|c --worlds 4,5

  a    the 2B's value-loss fit's differences (T17_0) moved into the bare 4B (V-24's maps). The 4B's own value-loss
       fit exists on world 4 (W4's P-9, read only).
  bV   the 2B's verdict fits' differences (V_0, V_1; scrambled R_0) moved into the bare 9B.
  bT   the 2B's value-loss fit's differences moved into the bare 9B.
  c    the 4B's verdict fits' differences (W4's V-17f) moved into the bare 2B; the 2B's own fits are V-24's.

Choice (frozen rule, PLAN.md section 4): over the 3 x 3 layer pairs and the scales 0.5, 1, 2, 4, the mean over the
cells (fit x map half) of own minus null on the selection people is maximised; the null is the scrambled fit's moved
difference at the same size per token where a scrambled fit exists, else another person's moved difference at the
same size (facts with a donor); ties go to the smaller scale, then the lower target layer, then the lower source layer.
It is written to results/choice_<arm>.json before any scored reading is made.

Scored, per world, on the 192 forced answer starts (the analysis keeps the 48 scored people), at the name's tokens at
the output of the chosen target layer: bare; per cell T:own, T:donor (scored on this person's value and on the
donor's), T:random, T:R (if a scrambled fit exists), T:own@c1; the target's own fits where they exist (own, own_donor).
Free replies of the scored people's facts (16 new tokens, the vectors at the name in the question): bare, T:own, the
arm's selection null, the target's own.
Control: V-24's positive control at this arm's choice, on the pair's held-out pairs: the reply holds A's answer.
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V, W, K
from readb import places

ARMS = {"a": dict(src="q2", tgt="q4", fits=["T17_0"], scr=None, own=["T17_0"], v24=True),
        "bV": dict(src="q2", tgt="q9", fits=["V_0", "V_1"], scr="R_0", own=[], v24=False),
        "bT": dict(src="q2", tgt="q9", fits=["T17_0"], scr=None, own=[], v24=False),
        "c": dict(src="q4", tgt="q2", fits=["V_0", "V_1"], scr="R_0", own=["V_0", "V_1", "R_0"], v24=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--worlds", required=True)
    a = ap.parse_args()
    t0 = time.time()
    arm = ARMS[a.arm]
    src, tgt, fits, scr = arm["src"], arm["tgt"], arm["fits"], arm["scr"]
    assert L.MODEL == tgt
    worlds = [int(x) for x in a.worlds.split(",")]
    cfn = X.res(f"choice_{a.arm}.json")
    assert not os.path.exists(cfn), "this arm exists"
    X.probe(L.RES)
    tag = f"{src}_{tgt}"
    mdir = X.base("maps") if arm["v24"] else X.res(f"maps_{tag}")
    sets = json.load(open(X.base("sets.json") if arm["v24"] else X.res(f"sets_{tag}.json")))
    S_L, T_L = X.GRID[src], X.GRID[tgt]
    for ls in S_L:
        for lt in T_L:
            assert os.path.exists(os.path.join(mdir, f"f_{ls}_{lt}_1.pt"))
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    hooks = X.install(model, T_L)

    def amap(ls, lt, h):
        return torch.load(os.path.join(mdir, f"f_{ls}_{lt}_{h}.pt"))["A"].to(L.DEV)

    def diffs(model_name, w, name):
        return torch.load(X.find(model_name, "diffs", f"w{w}_{name}.pt"))["d"]

    def credit(items, scores, true_of=None, all_items=None):
        if true_of is None:
            return [places(it, s)[0] for it, s in zip(items, scores)]
        return [None if true_of[i] < 0 else places(dict(it, true=all_items[true_of[i]]["true"]), s)[0] for i, (it, s) in enumerate(zip(items, scores))]
    cells = [(f, h) for f in fits for h in (0, 1)]

    # ------------------------------------------------------------ 1. the choice, on the first world's selection people
    w0 = worlds[0]
    P, forced, free = X.world_items(tok, w0)
    donor = X.donor_of(P, forced)
    sel, scored = X.split_people(w0)
    idx = [i for i, it in enumerate(forced) if it["person"] in sel and (scr or donor[i] >= 0)]
    items = [forced[i] for i in idx]
    d = {name: diffs(src, w0, name) for name in fits + ([scr] if scr else [])}

    def mean_credit(spec, layer):
        return float(np.mean(credit(items, X.read_patched(model, slot, items, layer, spec))))
    bare = mean_credit(lambda k: None, None)
    table = []
    for ls in S_L:
        for lt in T_L:
            for h in (0, 1):
                A = amap(ls, lt, h)
                rr = [d[scr][ls][i].to(L.DEV).float() @ A.T for i in idx] if scr else None
                for f in fits:
                    own = [d[f][ls][i].to(L.DEV).float() @ A.T for i in idx]
                    dn = None if scr else [d[f][ls][donor[i]].to(L.DEV).float() @ A.T for i in idx]
                    for c in X.CS:
                        o = mean_credit(lambda k: (items[k]["N"], c * own[k]), lt)
                        r = mean_credit(lambda k: (items[k]["N"], X.to_norm(rr[k] if scr else dn[k], c * own[k])), lt)
                        table.append({"ls": ls, "lt": lt, "half": h, "fit": f, "c": c, "own": round(o, 6), "null": round(r, 6)})
                del A
        print("source layer", ls, "done", round(time.time() - t0), "s", flush=True)
    grid = {}
    for ls in S_L:
        for lt in T_L:
            for c in X.CS:
                rows = [t for t in table if (t["ls"], t["lt"], t["c"]) == (ls, lt, c)]
                assert len(rows) == len(cells)
                grid[(ls, lt, c)] = round(float(np.mean([t["own"] - t["null"] for t in rows])), 6)
    best = max(grid, key=lambda k: (grid[k], -k[2], -k[1], -k[0]))
    ls, lt, c = best
    choice = {"arm": a.arm, "world": w0, "selection_people": sel, "facts": len(items), "null": "scrambled" if scr else "donor", "bare": round(bare, 6), "ls": ls, "lt": lt, "c": c,
              "own_minus_null": grid[best], "grid": [{"ls": k[0], "lt": k[1], "c": k[2], "own_minus_null": v,
                                                      "own": round(float(np.mean([t["own"] for t in table if (t["ls"], t["lt"], t["c"]) == k])), 6)} for k, v in grid.items()],
              "table": table, "secs": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(choice, open(cfn, "w"), indent=1)
    print("choice:", {k: v for k, v in choice.items() if k not in ("grid", "table", "selection_people")}, flush=True)
    del d, table

    # ------------------------------------------------------------ 2. the scored pass
    A = [amap(ls, lt, h) for h in (0, 1)]
    for w in worlds:
        t1 = time.time()
        if w != w0:
            P, forced, free = X.world_items(tok, w)
            donor = X.donor_of(P, forced)
            sel, scored = X.split_people(w)
        n = len(forced)
        d = {name: [t.to(L.DEV).float() for t in diffs(src, w, name)[ls]] for name in fits + ([scr] if scr else [])}
        own_names = [name for name in arm["own"] if os.path.exists(X.find(tgt, "diffs", f"w{w}_{name}.pt"))]
        d_own = {name: [t.to(L.DEV).float() for t in diffs(tgt, w, name)[lt]] for name in own_names}

        def run(spec):
            return X.read_patched(model, slot, forced, lt, spec)

        def cr(scores, true_of=None):
            return credit(forced, scores, true_of, forced)

        def with_donor(vals):
            return [x if donor[i] >= 0 else None for i, x in enumerate(vals)]
        res = {"arm": a.arm, "world": w, "ls": ls, "lt": lt, "c": c, "forced": [[it["person"], it["attr"], it["true"]] for it in forced], "donor": donor,
               "scored_people": scored, "own_fits": own_names, "P": {}, "P_donor_value": {}, "size": {}}
        res["P"]["bare"] = cr(run(lambda i: None))
        for name in own_names:
            res["P"][f"own:{name}"] = cr(run(lambda i: (forced[i]["N"], d_own[name][i])))
            res["P"][f"own_donor:{name}"] = with_donor(cr(run(lambda i: None if donor[i] < 0 else (forced[i]["N"], X.to_norm(d_own[name][donor[i]], d_own[name][i])))))
            res["size"][f"own:{name}"] = round(float(np.mean([float(d_own[name][i].norm(dim=1).mean()) for i in range(n)])), 4)
        vec = {}
        for f, h in cells:
            key = f"{f}|{h}"
            own = [c * (d[f][i] @ A[h].T) for i in range(n)]
            vec[key] = {"own": own, "donor": [None if donor[i] < 0 else X.to_norm(own[donor[i]], own[i]) for i in range(n)]}
            rg = torch.Generator().manual_seed(24000 + 100 * w + 10 * sorted(ARMS).index(a.arm) + 2 * fits.index(f) + h)
            rnd = [torch.randn(own[i].shape, generator=rg).to(L.DEV) for i in range(n)]
            res["P"][f"T:own|{key}"] = cr(run(lambda i: (forced[i]["N"], own[i])))
            s = run(lambda i: None if donor[i] < 0 else (forced[i]["N"], vec[key]["donor"][i]))
            res["P"][f"T:donor|{key}"] = with_donor(cr(s))
            res["P_donor_value"][f"T:donor|{key}"] = cr(s, donor)
            res["P_donor_value"][f"T:own|{key}"] = cr(run(lambda i: (forced[i]["N"], own[i])), donor)
            res["P"][f"T:random|{key}"] = cr(run(lambda i: (forced[i]["N"], X.to_norm(rnd[i], own[i]))))
            if scr:
                vec[key]["R"] = [X.to_norm(d[scr][i] @ A[h].T, own[i]) for i in range(n)]
                res["P"][f"T:R|{key}"] = cr(run(lambda i: (forced[i]["N"], vec[key]["R"][i])))
            if c != 1:
                res["P"][f"T:own@c1|{key}"] = cr(run(lambda i: (forced[i]["N"], own[i] / c)))
            res["size"][f"T:own|{key}"] = round(float(np.mean([float(own[i].norm(dim=1).mean()) for i in range(n)])), 4)
        res["secs_forced"] = round(time.time() - t1, 1)
        keep = [i for i, it in enumerate(forced) if it["person"] in scored]
        print(f"w{w} forced:", {k: round(100 * float(np.mean([v[i] for i in keep if v[i] is not None])), 1) for k, v in res["P"].items()}, flush=True)
        # free replies, the scored people's facts
        t1 = time.time()
        fidx = [i for i, it in enumerate(free) if it["person"] in scored]
        fitems = [free[i] for i in fidx]

        def gen_free(vecs):
            def spec(k):
                v = None if vecs is None else vecs[fidx[k]]
                return None if v is None else (fitems[k]["N"], v[:len(fitems[k]["N"])])
            return X.generate_patched(model, slot, tok, fitems, lt, spec)
        null_kind = "R" if scr else "donor"
        fr = {"bare": gen_free(None)}
        for name in own_names:
            fr[f"own:{name}"] = gen_free(d_own[name])
        for key in vec:
            fr[f"T:own|{key}"] = gen_free(vec[key]["own"])
            fr[f"T:{null_kind}|{key}"] = gen_free(vec[key][null_kind])
        truth = [P[it["person"]]["facts"][it["attr"]]["true"] for it in fitems]
        res["F_facts"], res["F_null"] = fidx, null_kind
        res["F"] = {cfg: [int(W.answered(x, V.POOL[it["attr"]][t])) for x, it, t in zip(reps, fitems, truth)] for cfg, reps in fr.items()}
        res["F_samples"] = {cfg: reps[:4] for cfg, reps in fr.items()}
        res["secs_free"] = round(time.time() - t1, 1)
        print(f"w{w} free:", {k: round(100 * float(np.mean(v)), 1) for k, v in res["F"].items()}, flush=True)
        json.dump(res, open(os.path.join(L.RES, f"arm_{a.arm}_w{w}.json"), "w"))
        del d, d_own, vec
        if not L.TINY:
            torch.cuda.empty_cache()

    # ------------------------------------------------------------ 3. the positive control at this choice
    t1 = time.time()
    pq = X.popqa(tok)
    assert [f["id"] for f in pq] == sets["ids"]
    (load_s, rows_s), (load_t, rows_t) = X.popqa_rows(src, pq), X.popqa_rows(tgt, pq)
    st_s, st_t = load_s(ls), load_t(lt)

    def ss(j):
        return torch.from_numpy(st_s[rows_s[j][0]:rows_s[j][1]].astype(np.float32)).to(L.DEV)

    def stt(j):
        return torch.from_numpy(st_t[rows_t[j][0]:rows_t[j][1]].astype(np.float32)).to(L.DEV)
    pairs, nullp = sets["pairs"], sets["pair_null"]
    citems = [{"ids": pq[b]["ids"], "S": pq[b]["S"]} for _, b in pairs]
    conds = {"bare": lambda t: None, "own": lambda t: (citems[t]["S"], stt(pairs[t][0]) - stt(pairs[t][1]))}
    for h in (0, 1):
        conds[f"map|{h}"] = lambda t, h=h: (citems[t]["S"], c * ((ss(pairs[t][0]) - ss(pairs[t][1])) @ A[h].T))
        if c != 1:
            conds[f"map@c1|{h}"] = lambda t, h=h: (citems[t]["S"], (ss(pairs[t][0]) - ss(pairs[t][1])) @ A[h].T)
    conds["null|0"] = lambda t: None if nullp[t] < 0 else (citems[t]["S"], c * ((ss(pairs[nullp[t]][0]) - ss(pairs[nullp[t]][1])) @ A[0].T))
    con = {"arm": a.arm, "pairs": pairs, "pair_null": nullp, "ls": ls, "lt": lt, "c": c, "hits": {}, "samples": {}, "relations": [pq[b]["rel"] for _, b in pairs]}
    ma = [K.matcher(pq[a_]["answers"] + [pq[a_]["obj"]]) for a_, _ in pairs]
    mb = [K.matcher(pq[b]["answers"] + [pq[b]["obj"]]) for _, b in pairs]
    for name, spec in conds.items():
        reps = X.generate_patched(model, slot, tok, citems, lt, spec, max_new=X.MAX_NEW_QA, bs=L.BS_KNOWN)
        con["hits"][name] = [[int(bool(ma[t].search(K.norm(r)))), int(bool(mb[t].search(K.norm(r))))] for t, r in enumerate(reps)]
        con["samples"][name] = reps[:4]
        print("control", name, "A's answer", round(float(np.mean([x[0] for x in con["hits"][name]])), 3), "B's answer", round(float(np.mean([x[1] for x in con["hits"][name]])), 3), flush=True)
    con["secs"] = round(time.time() - t1, 1)
    json.dump(con, open(os.path.join(L.RES, f"control_{a.arm}.json"), "w"))
    for h in hooks:
        h.remove()
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"arm:{a.arm}:w{a.worlds}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"arm exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
