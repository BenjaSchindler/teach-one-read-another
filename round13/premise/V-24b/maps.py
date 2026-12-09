"""V-24: the sets and the maps, on the CPU.     python maps.py

From both models' closed-book marks (results/<model>/qa.json) and bare states (results/<model>/states/):

  sets     both-right, 4B-only and neither facts; H (a seeded half of the both-right SUBJECTS, held out of every map:
           the positive control, the replacement line, the rider's check) and G (the other half); the control's pairs;
           the rider's facts and nulls.                                                        -> results/sets.json
  forward  h_4B ~ A h_2B + b by ridge regression at every pair of grid layers, on the tokens of the training names
           (the invented names of the training worlds and a seeded draw of PopQA subjects outside H), fitted twice on
           disjoint halves of the names. The ridge weight is a multiple of the mean eigenvalue, chosen on a fifth of
           the half's names held out; the map is then fitted on the whole half and read on the other half.
           With each: the main directions of the half's 2B states (the span diagnostic).       -> results/maps/f_*.pt, pca_*.pt
  reverse  h_2B ~ A h_4B + b at the three proportional layer pairs, on the subject tokens of G (the rider: fitted on
           subjects both models answer), read on H.                                            -> results/maps/r_*.pt
Numbers: results/maps.json.
"""
import json, os, random, time

import numpy as np
import torch

import x24 as X
from x24 import L, K

ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
KS = (4, 16, 32) if X.TINY else (16, 64, 256, 1024)
N_PAIRS, N_REPLACE, N_RIDER = (40, 40, 60) if X.TINY else (240, 240, 300)


def eig(Xc):
    ev, Q = torch.linalg.eigh(Xc.T @ Xc)
    return ev.clamp_min(0), Q


def solve(e, Xc, Yc, alpha):
    ev, Q = e
    return ((Yc.T @ Xc) @ Q / (ev + alpha * float(ev.mean()))) @ Q.T          # y-width x x-width


def r2(A, Xc, Yc):
    return round(1 - float(((Yc - Xc @ A.T) ** 2).sum() / (Yc ** 2).sum()), 4)


def fit(Xa, Ya, groups, key, Xo, Yo):
    """Ridge on (Xa, Ya), rows grouped by name. -> A, b, numbers. (Xo, Yo): rows never used in the fit."""
    names = sorted(set(groups))
    random.Random(f"V-24|inner|{key}").shuffle(names)
    held = set(names[:max(1, len(names) // 5)])
    te = torch.tensor([g in held for g in groups])
    xm, ym = Xa[~te].mean(0), Ya[~te].mean(0)
    e = eig(Xa[~te] - xm)
    inner = {al: r2(solve(e, Xa[~te] - xm, Ya[~te] - ym, al), Xa[te] - xm, Ya[te] - ym) for al in ALPHAS}
    alpha = max(ALPHAS, key=lambda al: (inner[al], al))
    xm, ym = Xa.mean(0), Ya.mean(0)
    e = eig(Xa - xm)
    A = solve(e, Xa - xm, Ya - ym, alpha)
    num = {"alpha": alpha, "r2_inner": inner, "r2_other": r2(A, Xo - xm, Yo - ym), "r2_fit": r2(A, Xa - xm, Ya - ym), "rows": int(Xa.shape[0]), "names": len(names),
           "rows_other": int(Xo.shape[0])}
    return A, xm, ym, e, num


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    mdir = X.res("maps")
    X.probe(mdir)
    assert not os.path.exists(X.res("maps.json")), "the maps exist"
    tok = L.load_tok()
    pq, tr = X.popqa(tok), X.train_items(tok)
    pq_off, tr_off = X.offsets([len(f["S"]) for f in pq]), X.offsets([len(it["N"]) for it in tr])
    qa = {m: json.load(open(os.path.join(X.res(m), "qa.json"))) for m in ("q2", "q4")}
    assert qa["q2"]["ids"] == qa["q4"]["ids"] == [f["id"] for f in pq]
    r2_, r4_ = qa["q2"]["right"], qa["q4"]["right"]
    n = len(pq)
    both = [j for j in range(n) if r2_[j] and r4_[j]]
    only4 = [j for j in range(n) if r4_[j] and not r2_[j]]
    only2 = [j for j in range(n) if r2_[j] and not r4_[j]]
    neither = [j for j in range(n) if not r2_[j] and not r4_[j]]
    subs = sorted({pq[j]["subj"] for j in both})
    random.Random("V-24|H").shuffle(subs)
    hs = set(subs[:len(subs) // 2])
    H, G = [j for j in both if pq[j]["subj"] in hs], [j for j in both if pq[j]["subj"] not in hs]
    rels = sorted({f["rel"] for f in pq})

    def by_rel(js):
        return {r: sum(pq[j]["rel"] == r for j in js) for r in rels}

    # the positive control's pairs (A, B): two held-out subjects of one relation and one question wording, the same
    # number of subject tokens, different answers; B's own reply (bare 4B) does not hold A's answer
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
                        and not ma.search(K.norm(qa["q4"]["replies"][b])) and not ma.search(K.norm(pq[b]["question"]))):
                    pairs.append([a_, b])
                    break
    if len(pairs) > N_PAIRS:
        pairs = [pairs[t] for t in sorted(random.Random("V-24|pairs").sample(range(len(pairs)), N_PAIRS))]
    # the control's null: another pair's difference (the same number of subject tokens, another A)
    nullp = []
    for t, (a_, b) in enumerate(pairs):
        ma = K.matcher(pq[a_]["answers"] + [pq[a_]["obj"]])
        cand = [u for u in range(len(pairs)) if u != t and len(pq[pairs[u][0]]["S"]) == len(pq[a_]["S"]) and pairs[u][0] != a_ and pairs[u][1] != b
                and not ma.search(K.norm(pq[pairs[u][0]]["obj"]))]
        nullp.append(cand[(t * 7919) % len(cand)] if cand else -1)
    replace = sorted(random.Random("V-24|replace").sample(H, min(N_REPLACE, len(H))))
    # the rider: 4B-only facts; another entity of the same relation; facts neither answers, relation by relation as many
    rider = sorted(random.Random("V-24|rider").sample(only4, min(N_RIDER, len(only4))))
    other = []
    for t, j in enumerate(rider):
        m = K.matcher(pq[j]["answers"] + [pq[j]["obj"]])
        cand = [u for u in rider if u != j and pq[u]["rel"] == pq[j]["rel"] and pq[u]["subj"] != pq[j]["subj"] and not m.search(K.norm(pq[u]["obj"]))]
        other.append(cand[(t * 7919) % len(cand)] if cand else -1)
    nrng, none_ = random.Random("V-24|neither"), []
    for r in rels:
        pool = [j for j in neither if pq[j]["rel"] == r]
        none_ += nrng.sample(pool, min(len(pool), sum(pq[j]["rel"] == r for j in rider)))
    none_ = sorted(none_)
    # the forward maps' training names, in two disjoint halves
    first = {}
    for j, f in enumerate(pq):
        if f["subj"] not in hs:
            first.setdefault(f["subj"], j)
    psub = sorted(first)
    psub = sorted(random.Random("V-24|train|popqa").sample(psub, min(X.N_POPQA_TRAIN, len(psub))))
    inv = list(range(len(tr)))
    random.Random("V-24|half|invented").shuffle(inv)
    random.Random("V-24|half|popqa").shuffle(psub)
    half = [{"inv": sorted(inv[h::2]), "pq": sorted(first[s] for s in psub[h::2])} for h in (0, 1)]
    assert not (set(half[0]["inv"]) & set(half[1]["inv"])) and not ({pq[j]["subj"] for j in half[0]["pq"]} & {pq[j]["subj"] for j in half[1]["pq"]})
    assert not ({pq[j]["subj"] for h in half for j in h["pq"]} & hs)
    sets = {"n": n, "both": len(both), "only4": len(only4), "only2": len(only2), "neither": len(neither), "H": H, "G": G, "pairs": pairs, "pair_null": nullp,
            "replace": replace, "rider": rider, "rider_other": other, "rider_neither": none_, "half": half,
            "by_relation": {"both": by_rel(both), "only4": by_rel(only4), "neither": by_rel(neither), "H": by_rel(H), "pairs_B": by_rel([b for _, b in pairs]),
                            "rider": by_rel(rider), "rider_neither": by_rel(none_)},
            "ids": [f["id"] for f in pq]}
    json.dump(sets, open(X.res("sets.json"), "w"))
    print({k: (len(v) if isinstance(v, list) else v) for k, v in sets.items() if k not in ("ids", "by_relation", "half")}, sets["by_relation"]["pairs_B"], flush=True)

    def st(model, kind, lay):
        return np.load(os.path.join(X.res(model), "states", f"{kind}_L{lay}.npy"), mmap_mode="r")

    def rows_of(off, items):
        return np.concatenate([np.arange(off[i], off[i + 1]) for i in items]) if len(items) else np.zeros(0, dtype=np.int64)

    def take(model, lay, h):
        a = st(model, "train", lay)[rows_of(tr_off, half[h]["inv"])]
        b = st(model, "popqa", lay)[rows_of(pq_off, half[h]["pq"])]
        return torch.from_numpy(np.concatenate([a, b]).astype(np.float64))
    grp = [[f"i{i}" for i in half[h]["inv"] for _ in range(tr_off[i + 1] - tr_off[i])] + [f"p{j}" for j in half[h]["pq"] for _ in range(pq_off[j + 1] - pq_off[j])]
           for h in (0, 1)]
    S_L, T_L = X.GRID["q2"], X.GRID["q4"]
    out = {"alphas": ALPHAS, "ks": KS, "forward": {}, "pca": {}, "reverse": {}, "half_names": [{k: len(v) for k, v in h.items()} for h in half]}
    gen = torch.Generator().manual_seed(24)
    for ls in S_L:
        Xh = [take("q2", ls, h) for h in (0, 1)]
        assert all(len(g) == x.shape[0] for g, x in zip(grp, Xh))
        rnd = torch.randn((512, Xh[0].shape[1]), generator=gen, dtype=torch.float64)
        for lt in T_L:
            Yh = [take("q4", lt, h) for h in (0, 1)]
            for h in (0, 1):
                A, xm, ym, e, num = fit(Xh[h], Yh[h], grp[h], f"f|{ls}|{lt}|{h}", Xh[1 - h], Yh[1 - h])
                xo = Xh[1 - h] - xm
                num["gain_states_other_half"] = round(float(((xo @ A.T).norm(dim=1) / xo.norm(dim=1)).mean()), 4)
                num["gain_random"] = round(float(((rnd @ A.T).norm(dim=1) / rnd.norm(dim=1)).mean()), 4)
                num["size_4b_states_centred"] = round(float((Yh[1 - h] - ym).norm(dim=1).mean()), 4)
                torch.save({"A": A.float(), "b": (ym - A @ xm).float(), "num": num}, os.path.join(mdir, f"f_{ls}_{lt}_{h}.pt"))
                out["forward"][f"{ls}_{lt}_{h}"] = num
                print("forward", ls, lt, h, num, flush=True)
                if lt == T_L[0]:
                    ev, Q = e
                    order = torch.argsort(ev, descending=True)
                    Q = Q[:, order[:max(KS)]]
                    xo2 = (xo ** 2).sum()
                    pc = {"share_states_other_half": {str(k): round(float(((xo @ Q[:, :k]) ** 2).sum() / xo2), 4) for k in KS},
                          "share_random": {str(k): round(k / Xh[h].shape[1], 4) for k in KS}, "size_2b_states_centred": round(float(xo.norm(dim=1).mean()), 4)}
                    torch.save({"Q": Q.float(), "xm": xm.float()}, os.path.join(mdir, f"pca_{ls}_{h}.pt"))
                    out["pca"][f"{ls}_{h}"] = pc
                    print("pca", ls, h, pc, flush=True)
            del Yh
        del Xh
    gG = [pq[j]["subj"] for j in G for _ in range(pq_off[j + 1] - pq_off[j])]
    for k in range(3):
        Xa = torch.from_numpy(st("q4", "popqa", T_L[k])[rows_of(pq_off, G)].astype(np.float64))
        Ya = torch.from_numpy(st("q2", "popqa", S_L[k])[rows_of(pq_off, G)].astype(np.float64))
        Xo = torch.from_numpy(st("q4", "popqa", T_L[k])[rows_of(pq_off, H)].astype(np.float64))
        Yo = torch.from_numpy(st("q2", "popqa", S_L[k])[rows_of(pq_off, H)].astype(np.float64))
        A, xm, ym, e, num = fit(Xa, Ya, gG, f"r|{k}", Xo, Yo)
        torch.save({"A": A.float(), "b": (ym - A @ xm).float(), "num": num}, os.path.join(mdir, f"r_{k}.pt"))
        out["reverse"][f"{T_L[k]}_{S_L[k]}"] = num
        print("reverse", T_L[k], S_L[k], num, flush=True)
    out["secs"] = round(time.time() - t0, 1)
    json.dump(out, open(X.res("maps.json"), "w"), indent=1)
    print(f"maps exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
