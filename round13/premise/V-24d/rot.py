"""V-24d, part 2, on the CPU: the published form of the map and the controls at the level of the map.

    python rot.py --tgt q4|r3      -> results/rot_q2_<tgt>/{rot,rotshuf,ridgeshuf,rand}_<h>.pt, results/rot_q2_<tgt>.json

On exactly the rows of the ridge map that the recipe uses (q4: V-24's map 2B layer 5 -> 4B layer 5, every token of
V-24's training names; r3: V-24c's map of the mean vector 2B layer 5 -> layer 10), per half h:
  rot        a rotation and one global scale (orthogonal Procrustes): W = U V' from the thin singular value
             decomposition Y'X = U S V' of the centred rows, s = trace(S) / |X|^2; stored as s W. The receiver is the
             wider model (2,560 against 2,048), so W has orthonormal COLUMNS: an isometry of the 2B's space into the
             receiver's (were the receiver narrower, the same formula gives orthonormal rows).
  rotshuf    the same fit with the receiver's rows shuffled (seeded)
  ridgeshuf  V-24's ridge fit (maps.fit) with the receiver's rows shuffled
  rand       a random matrix with orthonormal columns (QR of a Gaussian), at the rotation's scale s
A check of the rows: the ridge map refitted here equals the stored one.
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
import maps as M
from arm1 import PLACE, SRC_LAYER, lay_of, map_file, root_file


def rows_q4(ls, lt):
    """V-24's training rows (maps.py of V-24): every token of its invented names and PopQA subjects, per half."""
    half = json.load(open(root_file(2, "sets.json")))["half"]
    cnt = json.load(open(root_file(0, "q2", "counts.json")))
    n0 = json.load(open(root_file(0, "sets3.json")))["n0"]
    tr_n, pq_n = cnt["train"][:n0], cnt["popqa"]
    off_tr, off_pq = X.offsets(tr_n), X.offsets(pq_n)

    def take(model, lay, h):
        tr = np.load(root_file(2, model, "states", f"train_L{lay}.npy"), mmap_mode="r")
        pq = np.load(root_file(2, model, "states", f"popqa_L{lay}.npy"), mmap_mode="r")
        assert tr.shape[0] == off_tr[-1] and pq.shape[0] == off_pq[-1]
        parts = [tr[off_tr[i]:off_tr[i + 1]] for i in half[h]["inv"]] + [pq[off_pq[j]:off_pq[j + 1]] for j in half[h]["pq"]]
        return torch.from_numpy(np.concatenate(parts).astype(np.float64))
    grp = [[f"i{i}" for i in half[h]["inv"] for _ in range(tr_n[i])] + [f"p{j}" for j in half[h]["pq"] for _ in range(pq_n[j])] for h in (0, 1)]
    return [take("q2", ls, h) for h in (0, 1)], [take("q4", lt, h) for h in (0, 1)], grp, lambda h: f"f|{ls}|{lt}|{h}"


def rows_r3(ls, lt, tgt="r3"):
    """V-24c's training rows (mapsc.across): the mean vector of each occurrence of each name, per half."""
    half = json.load(open(root_file(0, "sets3.json")))["half"]
    idx = json.load(open(root_file(0, tgt, "feats", "popqa_idx.json")))
    row_t = {j: k for k, j in enumerate(idx)}

    def take(model, lay, h):
        tr = np.load(root_file(0, model, "feats", f"train_mean_L{lay}.npy"), mmap_mode="r")
        pq = np.load(root_file(0, model, "feats", f"popqa_mean_L{lay}.npy"), mmap_mode="r")
        a = tr[np.array([2 * i + o for i in half[h]["inv"] for o in (0, 1)])]
        b = pq[np.array([j if model == "q2" else row_t[j] for j in half[h]["pq"]])]
        return torch.from_numpy(np.concatenate([a, b]).astype(np.float64))
    grp = [[f"i{i}" for i in half[h]["inv"] for _ in (0, 1)] + [f"p{j}" for j in half[h]["pq"]] for h in (0, 1)]
    return [take("q2", ls, h) for h in (0, 1)], [take(tgt, lt, h) for h in (0, 1)], grp, lambda h: f"c|q2_{tgt}|mean|{ls}|{lt}|{h}"


def procrustes(Xc, Yc):
    U, S, Vt = torch.linalg.svd(Yc.T @ Xc, full_matrices=False)
    return U @ Vt, float(S.sum() / (Xc ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tgt", required=True, choices=["q4", "r3"])
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    tgt = a.tgt
    out_dir = X.res(f"rot_q2_{tgt}")
    X.probe(out_dir)
    assert not os.path.exists(X.res(f"rot_q2_{tgt}.json")), "these maps exist"
    ls, lt = lay_of("q2", SRC_LAYER), lay_of(tgt, PLACE[tgt]["layer"])
    Xh, Yh, grp, key = rows_q4(ls, lt) if tgt == "q4" else rows_r3(ls, lt)
    assert all(len(g) == x.shape[0] == y.shape[0] for g, x, y in zip(grp, Xh, Yh))
    out = {"tgt": tgt, "ls": ls, "lt": lt, "half": {}}
    for h in (0, 1):
        Xa, Ya, Xo, Yo = Xh[h], Yh[h], Xh[1 - h], Yh[1 - h]
        xm, ym = Xa.mean(0), Ya.mean(0)
        Xc, Yc, Xoc, Yoc = Xa - xm, Ya - ym, Xo - xm, Yo - ym
        A, _, _, _, num = M.fit(Xa, Ya, grp[h], key(h), Xo, Yo)                   # the ridge map again: a check of the rows
        stored = torch.load(map_file(tgt, h))["A"].double()
        gap = float((A - stored).abs().max())
        assert X.TINY or gap < 1e-3 * float(stored.abs().max()), ("the refitted ridge map differs from the stored one", gap)
        Wr, s = procrustes(Xc, Yc)
        g = torch.Generator().manual_seed(2440 + 10 * ("q4", "r3").index(tgt) + h)
        perm = torch.randperm(Ya.shape[0], generator=g)
        Ws, ss = procrustes(Xc, Yc[perm])
        As, _, _, _, nums = M.fit(Xa, Ya[perm], grp[h], key(h) + "|shuffled", Xo, Yo)
        Q, _ = torch.linalg.qr(torch.randn((Ya.shape[1], Xa.shape[1]), generator=g, dtype=torch.float64))
        r2 = lambda Mx: round(1 - float(((Yoc - Xoc @ Mx.T) ** 2).sum() / (Yoc ** 2).sum()), 4)
        gain = lambda Mx: round(float(((Xoc @ Mx.T).norm(dim=1) / Xoc.norm(dim=1)).mean()), 4)
        mats = {"rot": s * Wr, "rotshuf": ss * Ws, "ridgeshuf": As, "rand": s * Q}
        for name, Mx in mats.items():
            torch.save({"A": Mx.float()}, os.path.join(out_dir, f"{name}_{h}.pt"))
        ortho = float((Wr.T @ Wr - torch.eye(Wr.shape[1], dtype=torch.float64)).abs().max()) if Wr.shape[0] >= Wr.shape[1] else float((Wr @ Wr.T - torch.eye(Wr.shape[0], dtype=torch.float64)).abs().max())
        out["half"][str(h)] = {"rows": int(Xa.shape[0]), "ridge": {"alpha": num["alpha"], "r2_other": num["r2_other"], "gain_on_other_half": gain(A), "largest_gap_to_stored": round(gap, 6)},
                               "rot": {"scale": round(s, 5), "r2_other": r2(mats["rot"]), "gain_on_other_half": gain(mats["rot"]), "orthonormal_to": round(ortho, 8)},
                               "rotshuf": {"scale": round(ss, 5), "r2_other": r2(mats["rotshuf"])},
                               "ridgeshuf": {"alpha": nums["alpha"], "r2_other": r2(As), "gain_on_other_half": gain(As)}, "rand": {"scale": round(s, 5), "r2_other": r2(mats["rand"])}}
        print("half", h, out["half"][str(h)], flush=True)
    out["secs"] = round(time.time() - t0, 1)
    json.dump(out, open(X.res(f"rot_q2_{tgt}.json"), "w"), indent=1)
    print(f"rot exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
