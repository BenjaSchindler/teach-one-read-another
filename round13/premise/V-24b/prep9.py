"""V-24b: the bare Qwen3.5-9B's passes (V17_MODEL=q9).     python prep9.py

  qa       closed-book greedy replies (20 new tokens, thinking off) to the PopQA questions that the 2B answers
           (V-24's marks) and whose subject is in no map's training names: the pool of the 2B-9B positive control;
  states   the bare states at the output of the grid's layers at the name tokens of the training names' forced prompts
           and at the subject tokens of the maps' PopQA training subjects and of the asked questions.
"""
import json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V


def main():
    t0 = time.time()
    assert L.MODEL == "q9"
    sdir = os.path.join(L.RES, "states")
    X.probe(sdir)
    assert not os.path.exists(os.path.join(L.RES, "qa.json")), "this pass exists"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    layers = X.GRID[L.MODEL]
    pq, tr = X.popqa(tok), X.train_items(tok)
    sets = json.load(open(X.base("sets.json")))
    qa2 = json.load(open(os.path.join(X.base("q2"), "qa.json")))
    assert sets["ids"] == qa2["ids"] == [f["id"] for f in pq]
    train = sorted(j for h in sets["half"] for j in h["pq"])
    tsub = {pq[j]["subj"] for j in train}
    asked = [j for j in range(len(pq)) if qa2["right"][j] and pq[j]["subj"] not in tsub]
    t1 = time.time()
    replies = V.generate(model, slot, None, tok, [pq[j]["prompt"] for j in asked], max_new=X.MAX_NEW_QA, bs=L.BS_KNOWN)
    right = [int(X.is_right(L.MODEL, pq[j], r)) for j, r in zip(asked, replies)]
    t_qa = round(time.time() - t1, 1)
    json.dump({"asked": asked, "ids": [pq[j]["id"] for j in asked], "right": right, "replies": replies, "secs": t_qa}, open(os.path.join(L.RES, "qa.json"), "w"))
    print("qa:", len(asked), "questions,", sum(right), "right,", t_qa, "s", flush=True)
    t1 = time.time()
    idx = sorted(set(train) | set(asked))
    for kind, rows in (("popqa", [(pq[j]["ids"], pq[j]["S"]) for j in idx]), ("train", [(it["ids"], it["N"]) for it in tr])):
        st = X.bare_states(model, slot, rows, layers, bs=32)
        for lay in layers:
            np.save(os.path.join(sdir, f"{kind}_L{lay}.npy"), st[lay])
        print(kind, "states:", len(rows), "prompts,", st[layers[0]].shape, st[layers[0]].dtype, flush=True)
        del st
    json.dump(idx, open(os.path.join(sdir, "popqa_idx.json"), "w"))
    meta = {"model": L.REPO, "layers": layers, "asked": len(asked), "right": int(sum(right)), "popqa_states": len(idx), "train_names": len(tr), "secs_qa": t_qa,
            "secs_states": round(time.time() - t1, 1), "sample_reply": replies[0], "secs": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(L.RES, "prep.json"), "w"), indent=1)
    if not L.TINY:
        L.ledger(X.B.LEDGER, "prep9", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(meta, flush=True)
    print(f"prep9 exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
