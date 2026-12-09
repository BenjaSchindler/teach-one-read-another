"""V-24c: the ridge maps (CPU; any V17_MODEL, no model is loaded).
    python mapsc.py --tgt o7|r3|g2     part (i): 2B -> receiver, one map per reduced vector (last, mean), per pair of
                                       grid layers and per half of the training names; rows: each occurrence of each
                                       training name and each training subject.     -> results/maps_q2_<tgt>/f_<kind>_*.pt
                                       The positive control's pairs (V-24's rule without the count of subject tokens,
                                       which differs between the families), among the questions both models answer.
                                                                                    -> results/sets_q2_<tgt>.json
    python mapsc.py --within           part (ii): 2B -> 4B on the name's tokens (V-24's recipe) on three times the
                                       names.                                       -> results/maps3_q2_q4/f_*.pt
The ridge rule is V-24's (maps.fit): the weight is a multiple of the mean eigenvalue, chosen on a fifth of the half's
names held out; the map is fitted on the whole half and read on the other half.
"""
import argparse, json, os, random, time

import numpy as np
import torch

import x24 as X
from x24 import K
import maps as M

N_PAIRS = 40 if X.TINY else 240


def pairs_for(tgt, pq_meta, s3):
    """pq_meta: per question {rel, subj, question, answers, obj}. -> pairs (A, B), their nulls, the pool's size."""
    qa = json.load(open(os.path.join(X.res(tgt), "qa.json")))
    Hp = [j for j, ok in zip(qa["asked"], qa["right"]) if ok]
    reply = dict(zip(qa["asked"], qa["replies"]))
    tsub = {pq_meta[j]["subj"] for h in s3["half"] for j in h["pq"]}
    assert not ({pq_meta[j]["subj"] for j in Hp} & tsub)

    def shape(j):
        f = pq_meta[j]
        at = f["question"].index(f["subj"])
        return (f["rel"], f["question"][:at], f["question"][at + len(f["subj"]):])
    groups = {}
    for j in Hp:
        groups.setdefault(shape(j), []).append(j)
    pairs = []
    for key, js in sorted(groups.items()):
        for t, b in enumerate(js):
            mb = K.matcher(pq_meta[b]["answers"] + [pq_meta[b]["obj"]])
            for s in range(1, len(js)):
                a_ = js[(t + s) % len(js)]
                ma = K.matcher(pq_meta[a_]["answers"] + [pq_meta[a_]["obj"]])
                if (pq_meta[a_]["subj"] != pq_meta[b]["subj"] and not mb.search(K.norm(pq_meta[a_]["obj"])) and not ma.search(K.norm(pq_meta[b]["obj"]))
                        and not ma.search(K.norm(reply[b])) and not ma.search(K.norm(pq_meta[b]["question"]))):
                    pairs.append([a_, b])
                    break
    if len(pairs) > N_PAIRS:
        pairs = [pairs[t] for t in sorted(random.Random(f"V-24c|pairs|{tgt}").sample(range(len(pairs)), N_PAIRS))]
    nullp = []
    for t, (a_, b) in enumerate(pairs):
        ma = K.matcher(pq_meta[a_]["answers"] + [pq_meta[a_]["obj"]])
        cand = [u for u in range(len(pairs)) if u != t and pairs[u][0] != a_ and pairs[u][1] != b and not ma.search(K.norm(pq_meta[pairs[u][0]]["obj"]))]
        nullp.append(cand[(t * 7919) % len(cand)] if cand else -1)
    return pairs, nullp, len(Hp)


def across(tgt, s3):
    tag = f"q2_{tgt}"
    mdir = X.res(f"maps_{tag}")
    X.probe(mdir)
    assert not os.path.exists(X.res(f"maps_{tag}.json")), "these maps exist"
    cand = {f["id"]: f for f in K.candidates()}
    meta = [cand[i] for i in s3["ids"]]
    pairs, nullp, pool = pairs_for(tgt, meta, s3)
    rels = sorted({meta[b]["rel"] for _, b in pairs})
    json.dump({"pool": pool, "pairs": pairs, "pair_null": nullp, "relations": {r: sum(meta[b]["rel"] == r for _, b in pairs) for r in rels}, "ids": s3["ids"]}, open(X.res(f"sets_{tag}.json"), "w"))
    print("both right, outside the training names:", pool, "pairs:", len(pairs), {r: sum(meta[b]["rel"] == r for _, b in pairs) for r in rels}, flush=True)
    half = s3["half"]
    idx = json.load(open(os.path.join(X.res(tgt), "feats", "popqa_idx.json")))
    row_t = {j: k for k, j in enumerate(idx)}

    def take(model, kind, lay, h):
        tr = np.load(os.path.join(X.res(model), "feats", f"train_{kind}_L{lay}.npy"), mmap_mode="r")
        pq = np.load(os.path.join(X.res(model), "feats", f"popqa_{kind}_L{lay}.npy"), mmap_mode="r")
        a = tr[np.array([2 * i + o for i in half[h]["inv"] for o in (0, 1)])]
        b = pq[np.array([j if model == "q2" else row_t[j] for j in half[h]["pq"]])]
        return torch.from_numpy(np.concatenate([a, b]).astype(np.float64))
    grp = [[f"i{i}" for i in half[h]["inv"] for _ in (0, 1)] + [f"p{j}" for j in half[h]["pq"]] for h in (0, 1)]
    out = {"forward": {}}
    for kind in X.KINDS:
        for ls in X.GRID["q2"]:
            Xh = [take("q2", kind, ls, h) for h in (0, 1)]
            assert all(len(g) == x.shape[0] for g, x in zip(grp, Xh))
            for lt in X.GRID[tgt]:
                Yh = [take(tgt, kind, lt, h) for h in (0, 1)]
                for h in (0, 1):
                    A, xm, ym, e, num = M.fit(Xh[h], Yh[h], grp[h], f"c|{tag}|{kind}|{ls}|{lt}|{h}", Xh[1 - h], Yh[1 - h])
                    torch.save({"A": A.float(), "b": (ym - A @ xm).float(), "num": num}, os.path.join(mdir, f"f_{kind}_{ls}_{lt}_{h}.pt"))
                    out["forward"][f"{kind}_{ls}_{lt}_{h}"] = num
                    print("map", kind, ls, lt, h, {k: num[k] for k in ("alpha", "r2_other", "rows")}, flush=True)
    return tag, out


def fit_lean(Xa, Ya, groups, key, Xo, Yo, chunk=4096):
    """maps.fit with the same rule and the same algebra, from sums accumulated in float64 over chunks of float32 rows
    (the per-token rows of three times the names do not fit the lab's 4 GB per process in float64). Checked against
    maps.fit in the CPU test."""
    names = sorted(set(groups))
    random.Random(f"V-24|inner|{key}").shuffle(names)
    held = set(names[:max(1, len(names) // 5)])
    te = np.array([g in held for g in groups])

    def stats(X, Y, rows=None):
        dx, dy = X.shape[1], Y.shape[1]
        st = {"n": 0, "sx": torch.zeros(dx, dtype=torch.float64), "sy": torch.zeros(dy, dtype=torch.float64), "xx": torch.zeros((dx, dx), dtype=torch.float64),
              "yx": torch.zeros((dy, dx), dtype=torch.float64), "yy": 0.0}
        sel = np.arange(X.shape[0]) if rows is None else np.nonzero(rows)[0]
        for at in range(0, len(sel), chunk):
            r = sel[at:at + chunk]
            x, y = torch.from_numpy(np.asarray(X[r], dtype=np.float64)), torch.from_numpy(np.asarray(Y[r], dtype=np.float64))
            st["n"] += len(r)
            st["sx"] += x.sum(0)
            st["sy"] += y.sum(0)
            st["xx"] += x.T @ x
            st["yx"] += y.T @ x
            st["yy"] += float((y ** 2).sum())
        return st

    def add(p, q):
        return {k: p[k] + q[k] for k in p}

    def centred(st, xm, ym):
        """-> the sums of the rows with xm, ym taken off: X'X, Y'X, the sum of squares of Y."""
        n, sx, sy = st["n"], st["sx"], st["sy"]
        xx = st["xx"] - torch.outer(sx, xm) - torch.outer(xm, sx) + n * torch.outer(xm, xm)
        yx = st["yx"] - torch.outer(sy, xm) - torch.outer(ym, sx) + n * torch.outer(ym, xm)
        yy = st["yy"] - 2 * float(ym @ sy) + n * float(ym @ ym)
        return xx, yx, yy

    def solve(xx, yx, alpha):
        ev, Q = torch.linalg.eigh(xx)
        ev = ev.clamp_min(0)
        return (yx @ Q / (ev + alpha * float(ev.mean()))) @ Q.T

    def r2(A, xx, yx, yy):
        return round(1 - float(yy - 2 * (A * yx).sum() + ((A @ xx) * A).sum()) / yy, 4)
    s_in, s_te, s_o = stats(Xa, Ya, ~te), stats(Xa, Ya, te), stats(Xo, Yo)
    xm, ym = s_in["sx"] / s_in["n"], s_in["sy"] / s_in["n"]
    xx, yx, _ = centred(s_in, xm, ym)
    held_c = centred(s_te, xm, ym)
    inner = {al: r2(solve(xx, yx, al), *held_c) for al in M.ALPHAS}
    alpha = max(M.ALPHAS, key=lambda al: (inner[al], al))
    s_all = add(s_in, s_te)
    xm, ym = s_all["sx"] / s_all["n"], s_all["sy"] / s_all["n"]
    xx, yx, yy = centred(s_all, xm, ym)
    A = solve(xx, yx, alpha)
    num = {"alpha": alpha, "r2_inner": inner, "r2_other": r2(A, *centred(s_o, xm, ym)), "r2_fit": r2(A, xx, yx, yy), "rows": int(s_all["n"]), "names": len(names), "rows_other": int(s_o["n"])}
    return A, xm, ym, None, num


def within(s3):
    tag = "q2_q4"
    mdir = X.res("maps3_q2_q4")
    X.probe(mdir)
    assert not os.path.exists(X.res("maps3_q2_q4.json")), "these maps exist"
    half, n0, names = s3["half"], s3["n0"], s3["names"]
    lay0 = X.GRID["q2"][0]
    # rows per training name: V-24's names from its stored rows, the new ones from train2; the 2B and the 4B share the tokenizer
    cnt = json.load(open(os.path.join(X.res("q2"), "counts.json")))
    tr_n, pq_n = cnt["train"], cnt["popqa"]
    assert len(tr_n) == len(names)
    off_old, off_new, off_pq = X.offsets(tr_n[:n0]), X.offsets(tr_n[n0:]), X.offsets(pq_n)

    def take(model, lay, h):
        old = np.load(X.find(model, "states", f"train_L{lay}.npy"), mmap_mode="r")
        new = np.load(os.path.join(X.res(model), "states", f"train2_L{lay}.npy"), mmap_mode="r")
        pq = np.load(X.find(model, "states", f"popqa_L{lay}.npy"), mmap_mode="r")
        assert old.shape[0] == off_old[-1] and new.shape[0] == off_new[-1] and pq.shape[0] == off_pq[-1]
        parts = [old[off_old[i]:off_old[i + 1]] if i < n0 else new[off_new[i - n0]:off_new[i - n0 + 1]] for i in half[h]["inv"]] + [pq[off_pq[j]:off_pq[j + 1]] for j in half[h]["pq"]]
        return np.concatenate(parts).astype(np.float32)
    grp = [[f"i{i}" for i in half[h]["inv"] for _ in range(tr_n[i])] + [f"p{j}" for j in half[h]["pq"] for _ in range(pq_n[j])] for h in (0, 1)]
    out = {"forward": {}}
    for ls in X.GRID["q2"]:
        Xh = [take("q2", ls, h) for h in (0, 1)]
        assert all(len(g) == x.shape[0] for g, x in zip(grp, Xh))
        for lt in X.GRID["q4"]:
            Yh = [take("q4", lt, h) for h in (0, 1)]
            for h in (0, 1):
                A, xm, ym, e, num = fit_lean(Xh[h], Yh[h], grp[h], f"c3|{ls}|{lt}|{h}", Xh[1 - h], Yh[1 - h])
                if X.TINY:                                  # the CPU test: the lean fit is maps.fit
                    A2, _, _, _, num2 = M.fit(*(torch.from_numpy(v.astype(np.float64)) for v in (Xh[h], Yh[h])), grp[h], f"c3|{ls}|{lt}|{h}", *(torch.from_numpy(v.astype(np.float64)) for v in (Xh[1 - h], Yh[1 - h])))
                    assert num2["alpha"] == num["alpha"] and abs(num2["r2_other"] - num["r2_other"]) < 2e-3 and float((A - A2).abs().max()) < 1e-6 * max(1.0, float(A2.abs().max())) + 1e-7, (num, num2)
                torch.save({"A": A.float(), "b": (ym - A @ xm).float(), "num": num}, os.path.join(mdir, f"f_{ls}_{lt}_{h}.pt"))
                out["forward"][f"{ls}_{lt}_{h}"] = num
                print("map3", ls, lt, h, {k: num[k] for k in ("alpha", "r2_other", "rows")}, flush=True)
            del Yh
        del Xh
    return "3_q2_q4", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgt", default="")
    ap.add_argument("--within", action="store_true")
    a = ap.parse_args()
    assert bool(a.tgt) != a.within and (a.within or a.tgt in X.RECEIVERS)
    t0 = time.time()
    torch.set_num_threads(4)
    s3 = json.load(open(X.res("sets3.json")))
    tag, out = within(s3) if a.within else across(a.tgt, s3)
    out["secs"] = round(time.time() - t0, 1)
    json.dump(out, open(X.res(f"maps{tag if a.within else '_' + tag}.json"), "w"), indent=1)
    print(f"mapsc exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
