"""V-24, the rider (rater K2, round13/checks/K2-on-J.md 2.4; beside, no label): the same map machinery in the other
direction, on the bare Qwen3.5-2B.     python rider.py

At the last token of the subject, at the output of a 2B grid layer, the 2B's state is put to the 4B's state of the
proportional layer moved by the reverse ridge map (fitted on subjects both models answer, results/maps/r_*.pt):
  rider       facts the 4B answers and the 2B does not: the reply holds the answer (mapped), beside the bare 2B (again,
              in this process) and another entity's mapped state of the same relation (other);
  neither     the same operation on facts neither model answers;
  kept        (a check) held-out facts both answer: the share of right answers kept.
"""
import json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, K


def main():
    t0 = time.time()
    out = os.path.join(L.RES, "rider.json")
    assert not os.path.exists(out), "this pass exists"
    X.probe(L.RES)
    assert L.MODEL == "q2"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    S_L, T_L = X.GRID["q2"], X.GRID["q4"]
    hooks = X.install(model, S_L)
    sets = json.load(open(X.res("sets.json")))
    pq = X.popqa(tok)
    assert [f["id"] for f in pq] == sets["ids"]
    off = X.offsets([len(f["S"]) for f in pq])
    groups = {"rider": sets["rider"], "neither": sets["rider_neither"], "kept": sets["replace"]}
    items = {g: [{"ids": pq[j]["ids"], "S": pq[j]["S"]} for j in js] for g, js in groups.items()}
    match = {g: [K.matcher(pq[j]["answers"]) for j in js] for g, js in groups.items()}
    other = sets["rider_other"]
    res = {"groups": groups, "rider_other": other, "relations": {g: [pq[j]["rel"] for j in js] for g, js in groups.items()}, "right": {}, "samples": {}}

    def gen(g, layer, spec):
        reps = X.generate_patched(model, slot, tok, items[g], layer, spec, kind="set", max_new=X.MAX_NEW_QA, bs=L.BS_KNOWN)
        return [int(bool(match[g][t].search(K.norm(r)))) for t, r in enumerate(reps)], reps[:4]
    for g in groups:
        res["right"][f"{g}|bare"], res["samples"][f"{g}|bare"] = gen(g, None, lambda t: None)
    for k in range(3):
        m = X.load_map(f"r_{k}")
        A, b = m["A"].to(L.DEV), m["b"].to(L.DEV)
        st4 = np.load(os.path.join(X.res("q4"), "states", f"popqa_L{T_L[k]}.npy"), mmap_mode="r")

        def mapped(j):
            return (torch.from_numpy(st4[off[j + 1] - 1:off[j + 1]].astype(np.float32)).to(L.DEV) @ A.T + b)
        tag = f"{T_L[k]}>{S_L[k]}"
        for g, js in groups.items():
            res["right"][f"{g}|mapped|{tag}"], res["samples"][f"{g}|mapped|{tag}"] = gen(g, S_L[k], lambda t, g=g, js=js: (items[g][t]["S"][-1:], mapped(js[t])))
        r, s = gen("rider", S_L[k], lambda t: None if other[t] < 0 else (items["rider"][t]["S"][-1:], mapped(other[t])))
        res["right"][f"rider|other|{tag}"], res["samples"][f"rider|other|{tag}"] = [x if other[t] >= 0 else None for t, x in enumerate(r)], s
        print(tag, {key: round(float(np.mean([x for x in v if x is not None])), 3) for key, v in res["right"].items() if key.endswith(tag)}, flush=True)
    for h in hooks:
        h.remove()
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(X.B.LEDGER, "rider", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print("bare:", {key: round(float(np.mean(v)), 3) for key, v in res["right"].items() if key.endswith("bare")}, flush=True)
    print(f"rider exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
