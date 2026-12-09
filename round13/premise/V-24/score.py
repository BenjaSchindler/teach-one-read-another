"""V-24: the scored pass on the bare Qwen3.5-4B, with the frozen choice (results/choice.json).
    python score.py --world W [--control]

On the world's 192 forced answer starts (the analysis keeps the 48 scored people), everything added at the name's
tokens at the output of the chosen 4B layer:
  bare; own4:<fit>     the 4B's own fits' differences (V_0, V_1, R_0);
  per cell (2B fit V_0 or V_1, map half 0 or 1):
    T:own              the 2B fit's mapped difference times c;
    T:R                the 2B's scrambled fit's mapped difference at T:own's size per token;
    T:donor            another person's T:own vector (the same numbers of name tokens, another value of the attribute) at
                       T:own's size per token; scored on this person's value, and on the donor's (the donor panel);
    T:random           a random vector of T:own's size per token;
    T:own@c1           the mapped difference as the map gives it (when c is not 1);
  T:Rnat|half          the scrambled fit's mapped difference times c at its own size.
Free replies of the scored people's facts (16 new tokens, the vectors at the name in the question): bare, own4, T:own, T:R.
--control (world 4): the positive control (K3's first change) and the state-replacement line, on PopQA subjects that
both models answer and that no map has seen: pairs (A, B); at B's subject tokens in B's question, the 4B's own
A-minus-B difference, the 2B's mapped one (times c, and as mapped), and another pair's mapped difference (the null);
the reply holds A's answer. Replacement: the subject's states put to the mapped 2B states (and, as a check of the code,
to the 4B's own stored states); the reply still holds the right answer.
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V, W, K
from readb import places


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--control", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = os.path.join(L.RES, f"score_w{a.world}.json")
    assert not os.path.exists(out), "this pass exists"
    X.probe(L.RES)
    assert L.MODEL == "q4"
    ch = json.load(open(X.res("choice.json")))
    ls, lt, c = ch["ls"], ch["lt"], ch["c"]
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    hooks = X.install(model, [lt])
    P, forced, free = X.world_items(tok, a.world)
    sel, scored = X.split_people(a.world)
    n = len(forced)
    d2 = {name: [t.to(L.DEV).float() for t in torch.load(os.path.join(X.res("q2"), "diffs", f"w{a.world}_{name}.pt"))["d"][ls]] for name in X.FITS}
    d4 = {name: [t.to(L.DEV).float() for t in torch.load(os.path.join(L.RES, "diffs", f"w{a.world}_{name}.pt"))["d"][lt]] for name in X.FITS}
    maps = [X.load_map(f"f_{ls}_{lt}_{h}") for h in (0, 1)]
    A = [m["A"].to(L.DEV) for m in maps]
    by = {(it["person"], it["attr"]): i for i, it in enumerate(forced)}
    cls = {it["person"]: (len(it["N1"]), len(it["N2"])) for it in forced}
    donor = []
    for it in forced:
        p, d = it["person"], -1
        for s in range(1, len(P)):
            q = (p + s) % len(P)
            if cls[q] == cls[p] and forced[by[(q, it["attr"])]]["true"] != it["true"]:
                d = by[(q, it["attr"])]
                break
        donor.append(d)

    def cr(scores, true_of=None):
        if true_of is None:
            return [places(it, s)[0] for it, s in zip(forced, scores)]
        return [None if true_of[i] < 0 else places(dict(it, true=forced[true_of[i]]["true"]), s)[0] for i, (it, s) in enumerate(zip(forced, scores))]

    def run(spec):
        return X.read_patched(model, slot, forced, lt, spec)
    res = {"world": a.world, "ls": ls, "lt": lt, "c": c, "forced": [[it["person"], it["attr"], it["true"]] for it in forced], "donor": donor,
           "scored_people": scored, "P": {}, "P_donor_value": {}, "size": {}}
    res["P"]["bare"] = cr(run(lambda i: None))
    for name in X.FITS:
        res["P"][f"own4:{name}"] = cr(run(lambda i: (forced[i]["N"], d4[name][i])))
        res["size"][f"own4:{name}"] = round(float(np.mean([float(d4[name][i].norm(dim=1).mean()) for i in range(n)])), 4)
    cells = {}
    for f in ("V_0", "V_1"):
        for h in (0, 1):
            key = f"{f}|{h}"
            own = [c * (d2[f][i] @ A[h].T) for i in range(n)]
            rm = [d2["R_0"][i] @ A[h].T for i in range(n)]
            cells[key] = (own, rm)
            rg = torch.Generator().manual_seed(2400 + 10 * a.world + 2 * int(f[-1]) + h)
            rnd = [torch.randn(own[i].shape, generator=rg).to(L.DEV) for i in range(n)]
            res["P"][f"T:own|{key}"] = cr(run(lambda i: (forced[i]["N"], own[i])))
            res["P"][f"T:R|{key}"] = cr(run(lambda i: (forced[i]["N"], X.to_norm(rm[i], own[i]))))
            s = run(lambda i: None if donor[i] < 0 else (forced[i]["N"], X.to_norm(own[donor[i]], own[i])))
            res["P"][f"T:donor|{key}"] = [x if donor[i] >= 0 else None for i, x in enumerate(cr(s))]
            res["P_donor_value"][f"T:donor|{key}"] = cr(s, donor)
            res["P_donor_value"][f"T:own|{key}"] = cr(run(lambda i: (forced[i]["N"], own[i])), donor)
            res["P"][f"T:random|{key}"] = cr(run(lambda i: (forced[i]["N"], X.to_norm(rnd[i], own[i]))))
            if c != 1:
                res["P"][f"T:own@c1|{key}"] = cr(run(lambda i: (forced[i]["N"], own[i] / c)))
            res["size"][f"T:own|{key}"] = round(float(np.mean([float(own[i].norm(dim=1).mean()) for i in range(n)])), 4)
            res["size"][f"T:Rnat|{key}"] = round(float(np.mean([float((c * rm[i]).norm(dim=1).mean()) for i in range(n)])), 4)
            if f == "V_0":
                res["P"][f"T:Rnat|{h}"] = cr(run(lambda i: (forced[i]["N"], c * rm[i])))
    res["secs_forced"] = round(time.time() - t0, 1)
    print("forced:", {k: round(100 * float(np.mean([x for x, it in zip(v, forced) if it["person"] in scored and x is not None])), 1) for k, v in res["P"].items()}, flush=True)
    # free replies, the scored people's facts
    t1 = time.time()
    fidx = [i for i, it in enumerate(free) if it["person"] in scored]
    fitems = [free[i] for i in fidx]

    def gen_free(vec):
        return X.generate_patched(model, slot, tok, fitems, lt, lambda k: None if vec is None else (fitems[k]["N"], vec[fidx[k]][:len(fitems[k]["N"])]))
    fr = {"bare": gen_free(None)}
    for name in ("V_0", "V_1", "R_0"):
        fr[f"own4:{name}"] = gen_free(d4[name])
    for key, (own, rm) in cells.items():
        fr[f"T:own|{key}"] = gen_free(own)
        fr[f"T:R|{key}"] = gen_free([X.to_norm(rm[i], own[i]) for i in range(n)])
    truth = [P[it["person"]]["facts"][it["attr"]]["true"] for it in fitems]
    res["F_facts"] = fidx
    res["F"] = {cfg: [int(W.answered(x, V.POOL[it["attr"]][t])) for x, it, t in zip(reps, fitems, truth)] for cfg, reps in fr.items()}
    res["F_samples"] = {cfg: reps[:4] for cfg, reps in fr.items()}
    res["secs_free"] = round(time.time() - t1, 1)
    print("free:", {k: round(100 * float(np.mean(v)), 1) for k, v in res["F"].items()}, flush=True)
    json.dump(res, open(out, "w"))
    if a.control:
        t1 = time.time()
        sets = json.load(open(X.res("sets.json")))
        pq = X.popqa(tok)
        assert [f["id"] for f in pq] == sets["ids"]
        off = X.offsets([len(f["S"]) for f in pq])
        st2 = np.load(os.path.join(X.res("q2"), "states", f"popqa_L{ls}.npy"), mmap_mode="r")
        st4 = np.load(os.path.join(L.RES, "states", f"popqa_L{lt}.npy"), mmap_mode="r")

        def s2(j):
            return torch.from_numpy(st2[off[j]:off[j + 1]].astype(np.float32)).to(L.DEV)

        def s4(j):
            return torch.from_numpy(st4[off[j]:off[j + 1]].astype(np.float32)).to(L.DEV)
        b_ = [m["b"].to(L.DEV) for m in maps]
        pairs, nullp = sets["pairs"], sets["pair_null"]
        items = [{"ids": pq[b]["ids"], "S": pq[b]["S"]} for _, b in pairs]

        def gen(spec, its=items, kind="add"):
            return X.generate_patched(model, slot, tok, its, lt, spec, kind=kind, max_new=X.MAX_NEW_QA, bs=L.BS_KNOWN)
        conds = {"bare": lambda t: None, "own4": lambda t: (items[t]["S"], s4(pairs[t][0]) - s4(pairs[t][1]))}
        for h in (0, 1):
            conds[f"map|{h}"] = lambda t, h=h: (items[t]["S"], c * ((s2(pairs[t][0]) - s2(pairs[t][1])) @ A[h].T))
            if c != 1:
                conds[f"map@c1|{h}"] = lambda t, h=h: (items[t]["S"], (s2(pairs[t][0]) - s2(pairs[t][1])) @ A[h].T)
            conds[f"null|{h}"] = lambda t, h=h: None if nullp[t] < 0 else (items[t]["S"], c * ((s2(pairs[nullp[t]][0]) - s2(pairs[nullp[t]][1])) @ A[h].T))
        con = {"pairs": pairs, "pair_null": nullp, "ls": ls, "lt": lt, "c": c, "hits": {}, "samples": {}, "relations": [pq[b]["rel"] for _, b in pairs]}
        ma = [K.matcher(pq[a_]["answers"] + [pq[a_]["obj"]]) for a_, _ in pairs]
        mb = [K.matcher(pq[b]["answers"] + [pq[b]["obj"]]) for _, b in pairs]
        for name, spec in conds.items():
            reps = gen(spec)
            con["hits"][name] = [[int(bool(ma[t].search(K.norm(r)))), int(bool(mb[t].search(K.norm(r))))] for t, r in enumerate(reps)]
            con["samples"][name] = reps[:4]
            print("control", name, "A's answer", round(float(np.mean([x[0] for x in con["hits"][name]])), 3), "B's answer", round(float(np.mean([x[1] for x in con["hits"][name]])), 3), flush=True)
        rep = sets["replace"]
        ritems = [{"ids": pq[j]["ids"], "S": pq[j]["S"]} for j in rep]
        mr = [K.matcher(pq[j]["answers"]) for j in rep]
        rconds = {"bare": (lambda t: None, "add"), "own4-set": (lambda t: (ritems[t]["S"], s4(rep[t])), "set")}
        for h in (0, 1):
            rconds[f"mapped-set|{h}"] = (lambda t, h=h: (ritems[t]["S"], s2(rep[t]) @ A[h].T + b_[h]), "set")
        con["replace"], con["replace_facts"] = {}, rep
        for name, (spec, kind) in rconds.items():
            reps = gen(spec, ritems, kind)
            con["replace"][name] = [int(bool(mr[t].search(K.norm(r)))) for t, r in enumerate(reps)]
            con["samples"]["replace:" + name] = reps[:4]
            print("replace", name, round(float(np.mean(con["replace"][name])), 3), flush=True)
        con["secs"] = round(time.time() - t1, 1)
        json.dump(con, open(os.path.join(L.RES, "control.json"), "w"))
    for h in hooks:
        h.remove()
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"score:w{a.world}" + (":control" if a.control else ""), time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"score exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
