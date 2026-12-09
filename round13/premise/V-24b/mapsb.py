"""V-24b: the ridge maps of a new pair or direction, and its positive control's pairs (CPU).
    python mapsb.py --src q2 --tgt q9      |      python mapsb.py --src q4 --tgt q2

h_tgt ~ A h_src + b at every pair of grid layers, on V-24's training names (the same two disjoint halves, the same
ridge rule: maps.fit of V-24).                                             -> results/maps_<src>_<tgt>/f_*.pt, .json
The control's pairs (A, B): V-24's rule (same relation and question wording, the same number of subject tokens,
different answers, B's bare reply by the TARGET model free of A's answer), drawn from the held-out subjects that
both models of the pair answer: V-24's H for 2B/4B; for 2B/9B the 2B-right questions outside the training names that
the 9B answers.                                                            -> results/sets_<src>_<tgt>.json
"""
import argparse, json, os, random, time

import numpy as np
import torch

import x24 as X
from x24 import L, K
import maps as M

N_PAIRS = 40 if X.TINY else 240


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tgt", required=True)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    tag = f"{a.src}_{a.tgt}"
    mdir = X.res(f"maps_{tag}")
    X.probe(mdir)
    assert not os.path.exists(X.res(f"maps_{tag}.json")), "these maps exist"
    tok = L.load_tok()
    pq, tr = X.popqa(tok), X.train_items(tok)
    sets = json.load(open(X.base("sets.json")))
    assert sets["ids"] == [f["id"] for f in pq]
    half = sets["half"]
    tr_off = X.offsets([len(it["N"]) for it in tr])
    load, rows = {}, {}
    for m in (a.src, a.tgt):
        load[m], rows[m] = X.popqa_rows(m, pq)
    # the control's pairs
    if "q9" in (a.src, a.tgt):
        qa9 = json.load(open(os.path.join(X.res("q9"), "qa.json")))
        H = [j for j, ok in zip(qa9["asked"], qa9["right"]) if ok]
        reply = dict(zip(qa9["asked"], qa9["replies"]))
    else:
        H = sets["H"]
        reply = dict(enumerate(json.load(open(os.path.join(X.base(a.tgt), "qa.json")))["replies"]))
    tsub = {pq[j]["subj"] for h in half for j in h["pq"]}
    assert not ({pq[j]["subj"] for j in H} & tsub)

    def shape(j):
        f = pq[j]
        at = f["prompt"].index(f["subj"])
        return (f["rel"], len(f["S"]), f["prompt"][:at], f["prompt"][at + len(f["subj"]):])
    groups = {}
    for j in H:
        groups.setdefault(shape(j), []).append(j)
    pairs = []
    for key, js in sorted(groups.items()):
        for t, b in enumerate(js):
            mb = K.matcher(pq[b]["answers"] + [pq[b]["obj"]])
            for s in range(1, len(js)):
                a_ = js[(t + s) % len(js)]
                ma = K.matcher(pq[a_]["answers"] + [pq[a_]["obj"]])
                if (pq[a_]["subj"] != pq[b]["subj"] and not mb.search(K.norm(pq[a_]["obj"])) and not ma.search(K.norm(pq[b]["obj"]))
                        and not ma.search(K.norm(reply[b])) and not ma.search(K.norm(pq[b]["question"]))):
                    pairs.append([a_, b])
                    break
    if len(pairs) > N_PAIRS:
        pairs = [pairs[t] for t in sorted(random.Random(f"V-24b|pairs|{tag}").sample(range(len(pairs)), N_PAIRS))]
    nullp = []
    for t, (a_, b) in enumerate(pairs):
        ma = K.matcher(pq[a_]["answers"] + [pq[a_]["obj"]])
        cand = [u for u in range(len(pairs)) if u != t and len(pq[pairs[u][0]]["S"]) == len(pq[a_]["S"]) and pairs[u][0] != a_ and pairs[u][1] != b
                and not ma.search(K.norm(pq[pairs[u][0]]["obj"]))]
        nullp.append(cand[(t * 7919) % len(cand)] if cand else -1)
    rels = sorted({pq[b]["rel"] for _, b in pairs})
    json.dump({"H": len(H), "pairs": pairs, "pair_null": nullp, "relations": {r: sum(pq[b]["rel"] == r for _, b in pairs) for r in rels}, "ids": sets["ids"]}, open(X.res(f"sets_{tag}.json"), "w"))
    print("held-out both-right:", len(H), "pairs:", len(pairs), {r: sum(pq[b]["rel"] == r for _, b in pairs) for r in rels}, flush=True)

    def take(model, lay, h):
        x = X.train_states(model, lay)[np.concatenate([np.arange(tr_off[i], tr_off[i + 1]) for i in half[h]["inv"]])]
        y = load[model](lay)[np.concatenate([np.arange(*rows[model][j]) for j in half[h]["pq"]])]
        return torch.from_numpy(np.concatenate([x, y]).astype(np.float64))
    grp = [[f"i{i}" for i in half[h]["inv"] for _ in range(tr_off[i + 1] - tr_off[i])] + [f"p{j}" for j in half[h]["pq"] for _ in range(len(pq[j]["S"]))] for h in (0, 1)]
    out = {"forward": {}}
    for ls in X.GRID[a.src]:
        Xh = [take(a.src, ls, h) for h in (0, 1)]
        assert all(len(g) == x.shape[0] for g, x in zip(grp, Xh))
        for lt in X.GRID[a.tgt]:
            Yh = [take(a.tgt, lt, h) for h in (0, 1)]
            for h in (0, 1):
                A, xm, ym, e, num = M.fit(Xh[h], Yh[h], grp[h], f"f|{tag}|{ls}|{lt}|{h}", Xh[1 - h], Yh[1 - h])
                torch.save({"A": A.float(), "b": (ym - A @ xm).float(), "num": num}, os.path.join(mdir, f"f_{ls}_{lt}_{h}.pt"))
                out["forward"][f"{ls}_{lt}_{h}"] = num
                print("map", ls, lt, h, {k: num[k] for k in ("alpha", "r2_other", "rows")}, flush=True)
            del Yh
        del Xh
    out["secs"] = round(time.time() - t0, 1)
    json.dump(out, open(X.res(f"maps_{tag}.json"), "w"), indent=1)
    print(f"mapsb exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
