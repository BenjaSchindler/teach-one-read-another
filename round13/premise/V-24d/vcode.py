"""V-24d, part 1, on the CPU: the value-code model of the 2B fits' differences at the name.

    python vcode.py --kind V|T     -> results/code_<kind>.json, results/q2/pred/w<W>_<fit>.pt
    python vcode.py --sim          -> results/sim_code.json   (made-up worlds on the real label design; no result)

The object. For a fit f on world w, a person p, the asked attribute a (three prompts per person) and the occurrence o
of the name in the forced prompt (two): the mean over the occurrence's tokens of (fit on) minus bare at the output of
2B layer LAYER (V-24c's reduced differences, results/q2/dred). Six contexts (a, o) per person.

The model, per context: d = m(world, fit) + code[birth, value] + code[major, value] + code[employer, value] + rest.
Codes are shared by everyone who holds the value (and by the fits pooled); the three facts of a person share one vector
in that every context's vector is the sum of the person's three value codes. Ridge on the codes (weight LAM, none on the
means), in closed form. The prediction for a person never uses that person's own vectors (of any fit): leave one
person out. A value with no holder among the fitting people has code zero.

Pools of fitting rows for the fit f on world w (chosen with LAM on world 4's selection people, PLAN.md section 3):
  own     the other 63 people of w, fit f                           (each value: one other holder)
  worlds  + the 64 people of the other world, the same fit name     (three other holders)
  kind    + the other fits of the same kind (verdict: V_0 and V_1)  (three holders, two fits each)
"""
import argparse, itertools, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import V

LAYER = X.GRID["q2"][1]                 # 2B layer 5: V-24's recipe and V-24c's choices for granite
POOLS = ("own", "worlds", "kind")
LAMS = (0.1, 1.0, 3.0, 10.0)
TAUGHT = ("V_0", "V_1", "T17_0")
DRAWS = 2000 if X.TINY else 10000
KI = X.KINDS.index("mean")


def labels(w):
    """-> people x 3: the value index of each attribute, in the order of the forced items' attributes."""
    P = V.people(w)
    attrs = [a for a in V.POOL if a in P[0]["facts"]]
    return attrs, np.array([[p["facts"][a]["true"] for a in attrs] for p in P])


def design(lab, n_val):
    Z = np.zeros((lab.shape[0], lab.shape[1] * n_val))
    for j in range(lab.shape[1]):
        Z[np.arange(lab.shape[0]), j * n_val + lab[:, j]] = 1.0
    return Z


def pool_rows(pool, w, f, worlds, kind_fits):
    """-> the (world, fit) groups of a pool for the target (w, f)."""
    if pool == "own":
        return [(w, f)]
    if pool == "worlds":
        return [(u, f) for u in worlds]
    assert pool == "kind"
    return [(u, g) for u in worlds for g in kind_fits]


def fit_predict(groups, Zw, Y, target, leave, lam, only=None):
    """groups: [(world, fit)]; Zw[world]: people x codes; Y[(world, fit)]: people x contexts x width. The person `leave`
    of the target's world is left out of every group of that world. -> (prediction for that person in the target
    group: contexts x width, the target group's fitted mean: contexts x width, holders of the person's values).
    only: {world: people}, the fitting people when not everyone (the strict pool, read on the CPU alone)."""
    tw = target[0]
    rows_z, rows_g, rows_y = [], [], []
    for gi, (u, g) in enumerate(groups):
        keep = np.array([q for q in (range(Zw[u].shape[0]) if only is None else only[u]) if not (u == tw and q == leave)])
        rows_z.append(Zw[u][keep])
        G = np.zeros((len(keep), len(groups)))
        G[:, gi] = 1.0
        rows_g.append(G)
        rows_y.append(Y[(u, g)][keep])
    Z, G, Yy = np.concatenate(rows_z), np.concatenate(rows_g), np.concatenate(rows_y)          # n x codes, n x groups, n x contexts x width
    D = np.concatenate([Z, G], 1)
    pen = np.diag(np.concatenate([np.full(Z.shape[1], lam), np.full(G.shape[1], 1e-8)]))
    B = np.linalg.solve(D.T @ D + pen, D.T @ Yy.reshape(Yy.shape[0], -1)).reshape(D.shape[1], Yy.shape[1], Yy.shape[2])
    z = Zw[tw][leave]
    gi = groups.index(target)
    held = Z[:, z > 0].sum(0)                      # rows (over the pool's fits) holding each of the person's values
    mean = B[Z.shape[1] + gi]
    return mean + np.tensordot(z, B[:Z.shape[1]], 1), mean, held


def plain_mean(Y, target, leave):
    y = Y[target]
    return (y.sum(0) - y[leave]) / (y.shape[0] - 1)


def measures(own, pred, base):
    """own, pred, base: people x contexts x width. -> per person: (squared error of the prediction, of the plain mean,
    the cosine of prediction and own vector both taken from the plain mean)."""
    e1, e0 = ((own - pred) ** 2).sum((1, 2)), ((own - base) ** 2).sum((1, 2))
    a, b = own - base, pred - base
    cos = (a * b).sum(2) / (np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2) + 1e-12)
    return e1, e0, cos.mean(1)


def boot(e1, e0, cos, rng):
    n = len(e1)
    r2 = lambda i: 1 - e1[i].sum() / e0[i].sum()
    d = [(r2(i), cos[i].mean()) for i in (rng.integers(0, n, n) for _ in range(DRAWS))]
    q = lambda k: [round(float(np.percentile([x[k] for x in d], p)), 4) for p in (2.5, 97.5)]
    return {"r2": [round(float(r2(np.arange(n))), 4), q(0)], "cosine": [round(float(cos.mean()), 4), q(1)], "people": n}


def sim():
    """Made-up worlds on the real label design of worlds 4 and 5: every vector is a mean plus three value codes plus a
    person's own part; `share` is the codes' share of the centred squared size. What the leave-one-out prediction
    recovers, per pool. No fit of the lab enters."""
    worlds = X.TEST_WORLDS
    lab = {w: labels(w)[1] for w in worlds}
    n_val = max(int(l.max()) for l in lab.values()) + 1
    Zw = {w: design(lab[w], n_val) for w in worlds}
    width, out = 256, {}
    rng = np.random.default_rng(2404)
    for share in (1.0, 0.5, 0.2, 0.0):
        codes = rng.standard_normal((3 * n_val, 1, width)) * (share / 3) ** 0.5
        Y = {}
        for w in worlds:
            for f in ("A", "B"):
                Y[(w, f)] = np.tensordot(Zw[w], codes, 1) + rng.standard_normal((Zw[w].shape[0], 1, width)) * (1 - share) ** 0.5 + rng.standard_normal((1, 1, width))
        for pool, groups in (("own", [(worlds[0], "A")]), ("worlds", [(w, "A") for w in worlds]), ("kind", [(w, f) for w in worlds for f in ("A", "B")])):
            for lam in LAMS:
                rows = [fit_predict(groups, Zw, Y, (worlds[0], "A"), p, lam) for p in range(Zw[worlds[0]].shape[0])]
                own = Y[(worlds[0], "A")]
                pred = np.stack([r[0] for r in rows])
                base = np.stack([plain_mean(Y, (worlds[0], "A"), p) for p in range(own.shape[0])])
                e1, e0, cos = measures(own, pred, base)
                truth = np.tensordot(Zw[worlds[0]], codes, 1)
                tc = ((pred - base) * truth).sum(2) / (np.linalg.norm(pred - base, axis=2) * np.linalg.norm(truth, axis=2) + 1e-12)
                out[f"share {share} | {pool} | lam {lam}"] = {"r2": round(float(1 - e1.sum() / e0.sum()), 3), "cosine with the own vector": round(float(cos.mean()), 3),
                                                             "cosine with the true code sum": round(float(tc.mean()), 3) if share > 0 else None, "holders": round(float(np.mean([r[2].mean() for r in rows])), 2)}
    json.dump(out, open(X.res("sim_code.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, v)
    print("sim exit 0", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["V", "T"])
    ap.add_argument("--sim", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    X.probe(os.path.join(X.HERE, "results"))
    if a.sim:
        return sim()
    out_fn = X.res(f"code_{a.kind}.json")
    assert not os.path.exists(out_fn), "this model exists"
    pdir = os.path.join(X.res("q2"), "pred")
    X.probe(pdir)
    worlds = list(X.TEST_WORLDS)
    kind_fits = X.FITS[a.kind][0]
    lab, forced, Y = {}, {}, {}
    for w in worlds:
        attrs, lab[w] = labels(w)
        for f in TAUGHT:
            d = torch.load(X.find("q2", "dred", f"w{w}_{f}.pt"))
            forced[w] = d["forced"]
            assert [x[:2] for x in forced[w]] == [[p, at] for p in range(lab[w].shape[0]) for at in attrs]
            assert all(x[2] == lab[w][x[0], attrs.index(x[1])] for x in forced[w])
            y = d["d"][LAYER][:, :, KI].double().numpy()                         # items x occurrences x width
            Y[(w, f)] = y.reshape(lab[w].shape[0], len(attrs) * y.shape[1], y.shape[2])          # people x (asked attribute, occurrence) x width
    n_val = max(int(l.max()) for l in lab.values()) + 1
    Zw = {w: design(lab[w], n_val) for w in worlds}
    n_ctx = Y[(worlds[0], TAUGHT[0])].shape[1]
    # ---------------------------------------------------- the choice: world 4's selection people
    w0 = worlds[0]
    sel, _ = X.split_people(w0)
    table = []
    for pool, lam in itertools.product(POOLS, LAMS):
        if a.kind == "T" and pool == "kind":
            continue                                                           # one value-loss fit: the same rows as `worlds`
        cs = []
        for f in kind_fits:
            groups = pool_rows(pool, w0, f, worlds, kind_fits)
            own = Y[(w0, f)][sel]
            pred = np.stack([fit_predict(groups, Zw, Y, (w0, f), p, lam)[0] for p in sel])
            base = np.stack([plain_mean(Y, (w0, f), p) for p in sel])
            e1, e0, cos = measures(own, pred, base)
            cs.append((float(cos.mean()), float(1 - e1.sum() / e0.sum())))
        table.append({"pool": pool, "lam": lam, "cosine": round(float(np.mean([c[0] for c in cs])), 5), "r2": round(float(np.mean([c[1] for c in cs])), 5)})
        print("choice", table[-1], flush=True)
    best = max(table, key=lambda t: (t["cosine"], -POOLS.index(t["pool"]), t["lam"]))          # ties: the smaller pool, the larger weight
    pool, lam = best["pool"], best["lam"]
    res = {"kind": a.kind, "layer": LAYER, "contexts": n_ctx, "choice": {"world": w0, "selection_people": sel, "pool": pool, "lam": lam, "cosine": best["cosine"], "r2": best["r2"], "table": table},
           "world": {}}
    print("chosen", pool, lam, flush=True)
    # ---------------------------------------------------- every person of both worlds, left out in turn; the control on the scored people
    rng = np.random.default_rng(2405)
    for w in worlds:
        _, scored = X.split_people(w)
        n = lab[w].shape[0]
        rw = {"fits": {}, "scored_people": len(scored)}
        perm = np.random.default_rng(2406 + w).permutation(n)                      # the label-shuffle null: another person's labels, everyone's
        Zs = dict(Zw)
        Zs[w] = Zw[w][perm]
        for f in kind_fits:
            groups = pool_rows(pool, w, f, worlds, kind_fits)
            rows = [fit_predict(groups, Zw, Y, (w, f), p, lam) for p in range(n)]
            pred, mean = np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
            base = np.stack([plain_mean(Y, (w, f), p) for p in range(n)])
            own = Y[(w, f)]
            e1, e0, cos = measures(own[scored], pred[scored], base[scored])
            shuf = np.stack([fit_predict(groups, Zs, Y, (w, f), p, lam)[0] for p in scored])
            s1, s0, scos = measures(own[scored], shuf, base[scored])
            held = np.stack([rows[p][2] for p in scored])                           # scored people x 3 values
            # beside, no arm: two stricter sets of fitting people, the same fit name on both worlds, the chosen weight
            strict = {}
            for sname, sonly in (("no scored person of either world (the selection people of both worlds)", {u: X.split_people(u)[0] for u in worlds}),
                                 ("no scored person of this world (its selection people and all of the other world)", {u: (X.split_people(u)[0] if u == w else list(range(lab[u].shape[0]))) for u in worlds})):
                srows = [fit_predict(pool_rows("worlds", w, f, worlds, kind_fits), Zw, Y, (w, f), p, lam, only=sonly) for p in scored]
                sbase = np.stack([Y[(w, f)][sonly[w]].mean(0) for _ in scored])
                t1, t0_, tcos = measures(own[scored], np.stack([r[0] for r in srows]), sbase)
                sheld = np.stack([r[2] for r in srows])
                strict[sname] = dict(boot(t1, t0_, tcos, rng), **{"other holders of a scored person's value": {str(int(k)): int((sheld == k).sum()) for k in np.unique(sheld)}})
            people_holding = held / (len(groups) / len({u for u, _ in groups}))     # rows -> people (each person is one row per fit of the pool)
            rw["fits"][f] = {"prediction": boot(e1, e0, cos, rng), "shuffled labels": boot(s1, s0, scos, rng),
                             "stricter fitting people, beside": strict,
                             "size": {"own minus plain mean": round(float(np.linalg.norm(own[scored] - base[scored], axis=2).mean()), 4),
                                      "prediction minus plain mean": round(float(np.linalg.norm(pred[scored] - base[scored], axis=2).mean()), 4),
                                      "own": round(float(np.linalg.norm(own[scored], axis=2).mean()), 4), "plain mean": round(float(np.linalg.norm(base[scored], axis=2).mean()), 4)},
                             "other holders of a scored person's value among the fitting people": {str(int(k)): int((people_holding == k).sum()) for k in np.unique(people_holding)}}
            shape = lambda x: torch.from_numpy(x.reshape(n * len(attrs), n_ctx // len(attrs), x.shape[2])).half()
            torch.save({"layer": LAYER, "pool": pool, "lam": lam, "forced": forced[w], "pred": shape(pred), "mean": shape(mean)}, os.path.join(pdir, f"w{w}_{f}.pt"))
            print(f"w{w} {f}", {k: v for k, v in rw["fits"][f].items()}, flush=True)
        rw["control_met"] = bool(all(v["prediction"]["cosine"][1][0] > 0 for v in rw["fits"].values()))     # PLAN.md section 3: the cosine's 2.5% bound above 0
        res["world"][str(w)] = rw
    res["control_met"] = bool(all(v["control_met"] for v in res["world"].values()))
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out_fn, "w"), indent=1)
    print(f"vcode exit 0 after {time.time() - t0:.0f}s; control met: {res['control_met']}", flush=True)


if __name__ == "__main__":
    main()
