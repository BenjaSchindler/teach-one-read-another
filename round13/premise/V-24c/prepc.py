"""V-24c: the bare passes of one model (V17_MODEL), and the sender's files reduced per occurrence.
    python prepc.py --job sender     (q2)   the new training names' states; every state and difference the sender
                                            gives to another family, reduced per occurrence of the name (last, mean)
    python prepc.py --job within     (q4)   the new training names' states (part ii: the map on three times the names)
    python prepc.py --job recv       (o7 | r3 | g2)   the hook check; closed-book replies to the control's pool; the
                                            bare states, reduced per occurrence, at the training names and subjects
"""
import argparse, json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V


def save(folder, name, x):
    np.save(os.path.join(folder, name), x)


def sender(model, slot, tok, s3, layers, t0):
    sdir, fdir, ddir = (os.path.join(L.RES, k) for k in ("states", "feats", "dred"))
    for d in (sdir, fdir, ddir):
        X.probe(d)
    tr, n0, pq = X.train_items(tok, s3["names"]), s3["n0"], X.popqa(tok, s3["ids"])
    new = X.bare_states(model, slot, [(it["ids"], it["N"]) for it in tr[n0:]], layers)
    again = X.bare_states(model, slot, [(it["ids"], it["N"]) for it in tr[:16]], layers)       # V-24's first names once more: the same states
    occ = [len(o) for it in tr for o in (it["N1"], it["N2"])]
    num = {"train_names": len(tr), "new": len(tr) - n0, "rows_new": int(new[layers[0]].shape[0]), "recheck": {}}
    for lay in layers:
        old = np.load(X.find("q2", "states", f"train_L{lay}.npy"), mmap_mode="r")
        assert old.shape[0] == sum(len(it["N"]) for it in tr[:n0]), "V-24's training rows do not match these names"
        a, b = again[lay].astype(np.float32), np.asarray(old[:again[lay].shape[0]], dtype=np.float32)
        num["recheck"][str(lay)] = round(float(np.abs(a - b).max() / np.abs(b).max()), 4)
        assert num["recheck"][str(lay)] < 0.05, num["recheck"]                                 # batches differ: bf16 noise only
        save(sdir, f"train2_L{lay}.npy", new[lay])
        last, mean = X.reduce_rows(np.concatenate([np.asarray(old, dtype=np.float32), new[lay].astype(np.float32)]), occ)
        save(fdir, f"train_last_L{lay}.npy", X._small(last)), save(fdir, f"train_mean_L{lay}.npy", X._small(mean))
        ps = np.load(X.find("q2", "states", f"popqa_L{lay}.npy"), mmap_mode="r")
        assert ps.shape[0] == sum(len(f["S"]) for f in pq), "V-24's PopQA rows do not match these questions"
        last, mean = X.reduce_rows(ps, [len(f["S"]) for f in pq])
        save(fdir, f"popqa_last_L{lay}.npy", X._small(last)), save(fdir, f"popqa_mean_L{lay}.npy", X._small(mean))
    json.dump({"train": [len(it["N"]) for it in tr], "popqa": [len(f["S"]) for f in pq]}, open(os.path.join(L.RES, "counts.json"), "w"))     # tokens per name: the rows of the stored states
    print("states:", num, flush=True)
    for w in X.TEST_WORLDS:
        P, forced, free = X.world_items(tok, w)
        for fit in ("V_0", "V_1", "R_0", "T17_0"):
            d = torch.load(X.find("q2", "diffs", f"w{w}_{fit}.pt"))["d"]
            red = {}
            for lay in layers:
                rows = []
                for i, it in enumerate(forced):
                    x, n1 = d[lay][i].float(), len(it["N1"])
                    assert x.shape[0] == len(it["N"])
                    rows.append(torch.stack([torch.stack([x[n1 - 1], x[:n1].mean(0)]), torch.stack([x[-1], x[n1:].mean(0)])]))    # occurrence x (last, mean) x width
                red[lay] = torch.stack(rows).half()
            torch.save({"layers": list(layers), "kinds": list(X.KINDS), "d": red, "forced": [[it["person"], it["attr"], it["true"]] for it in forced]}, os.path.join(ddir, f"w{w}_{fit}.pt"))
        print("differences reduced: world", w, flush=True)
    json.dump(dict(num, secs=round(time.time() - t0, 1)), open(os.path.join(L.RES, "prepc.json"), "w"), indent=1)


def within(model, slot, tok, s3, layers, t0):
    sdir = os.path.join(L.RES, "states")
    X.probe(sdir)
    tr, n0 = X.train_items(tok, s3["names"]), s3["n0"]
    new = X.bare_states(model, slot, [(it["ids"], it["N"]) for it in tr[n0:]], layers)
    for lay in layers:
        old = np.load(X.find("q4", "states", f"train_L{lay}.npy"), mmap_mode="r")
        assert old.shape[0] == sum(len(it["N"]) for it in tr[:n0])
        save(sdir, f"train2_L{lay}.npy", new[lay])
    num = {"train_names": len(tr), "new": len(tr) - n0, "rows_new": int(new[layers[0]].shape[0]), "secs": round(time.time() - t0, 1)}
    json.dump(num, open(os.path.join(L.RES, "prepc.json"), "w"), indent=1)
    print("states:", num, flush=True)


def recv(model, slot, tok, s3, layers, t0):
    fdir = os.path.join(L.RES, "feats")
    X.probe(fdir)
    assert not os.path.exists(os.path.join(L.RES, "qa.json")), "this pass exists"
    hooks = X.install(model, layers)
    P, forced, free = X.world_items(tok, X.TEST_WORLDS[0])
    chk = X.check_hooks(model, slot, forced, layers)
    print("hook check (largest score gap with the state put back; largest effect of a doubled last state):", chk, flush=True)
    for h in hooks:
        h.remove()
    tr, pq = X.train_items(tok, s3["names"]), X.popqa(tok, s3["ids"])
    qa2 = X.load("q2", "qa.json")
    assert qa2["ids"] == s3["ids"]
    train = sorted(j for h in s3["half"] for j in h["pq"])
    tsub = {pq[j]["subj"] for j in train}
    asked = [j for j in range(len(pq)) if qa2["right"][j] and pq[j]["subj"] not in tsub]
    t1 = time.time()
    replies = V.generate(model, slot, None, tok, [pq[j]["prompt"] for j in asked], max_new=X.MAX_NEW_QA, bs=L.BS_KNOWN)
    right = [int(X.is_right(L.MODEL, pq[j], r)) for j, r in zip(asked, replies)]
    t_qa = round(time.time() - t1, 1)
    json.dump({"asked": asked, "ids": [pq[j]["id"] for j in asked], "right": right, "replies": replies, "secs": t_qa}, open(os.path.join(L.RES, "qa.json"), "w"))
    print("qa:", len(asked), "questions,", sum(right), "right,", t_qa, "s | first replies:", replies[:3], flush=True)
    t1 = time.time()
    idx = sorted(set(train) | set(asked))
    for kind, rows in (("popqa", [(pq[j]["ids"], [pq[j]["S"]]) for j in idx]), ("train", [(it["ids"], [it["N1"], it["N2"]]) for it in tr])):
        ft = X.bare_feats(model, slot, rows, layers, bs=L.BS_PUSH)
        for lay in layers:
            for k in X.KINDS:
                save(fdir, f"{kind}_{k}_L{lay}.npy", ft[lay][k])
        print(kind, "states:", len(rows), "prompts,", ft[layers[0]]["last"].shape, ft[layers[0]]["last"].dtype, flush=True)
        del ft
    json.dump(idx, open(os.path.join(fdir, "popqa_idx.json"), "w"))
    tokens = {"name tokens per occurrence (mean, world %d)" % X.TEST_WORLDS[0]: round(float(np.mean([len(o) for it in forced for o in (it["N1"], it["N2"])])), 2)}
    meta = {"model": L.REPO, "layers": list(layers), "hook_check": chk, "asked": len(asked), "right": int(sum(right)), "popqa_states": len(idx), "train_names": len(tr), "secs_qa": t_qa,
            "secs_states": round(time.time() - t1, 1), "sample_reply": replies[0], **tokens, "secs": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(L.RES, "prepc.json"), "w"), indent=1)
    print(meta, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["sender", "within", "recv"])
    a = ap.parse_args()
    t0 = time.time()
    assert L.MODEL == {"sender": "q2", "within": "q4"}.get(a.job, L.MODEL) and (a.job != "recv" or L.MODEL in X.RECEIVERS)
    assert not os.path.exists(os.path.join(L.RES, "prepc.json")), "this pass exists"
    X.probe(L.RES)
    s3 = json.load(open(X.res("sets3.json")))
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    {"sender": sender, "within": within, "recv": recv}[a.job](model, slot, tok, s3, X.GRID[L.MODEL], t0)
    if not L.TINY:
        L.ledger(X.B.LEDGER, f"prepc:{a.job}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"prepc exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
