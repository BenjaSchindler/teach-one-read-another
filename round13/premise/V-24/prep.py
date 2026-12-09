"""V-24: one model's bare passes, world-independent (the model is V17_MODEL).     python prep.py

  qa       closed-book greedy replies (20 new tokens, thinking off) to PopQA's questions of the 12 relations whose
           subject stands once in the question; right = an accepted answer stands in the reply (known.py's matcher);
  states   the bare states at the output of the grid's layers: at the subject's tokens of every PopQA question, and at
           the name's tokens (both occurrences) of the training names' forced prompts. float16, results/<model>/states/.
"""
import json, os, time

import numpy as np
import torch

import x24 as X
from x24 import L, V


def main():
    t0 = time.time()
    sdir = os.path.join(L.RES, "states")
    X.probe(sdir)
    assert not os.path.exists(os.path.join(L.RES, "qa.json")), "this pass exists"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    layers = X.GRID[L.MODEL]
    pq, tr = X.popqa(tok), X.train_items(tok)
    t1 = time.time()
    replies = V.generate(model, slot, None, tok, [f["prompt"] for f in pq], max_new=X.MAX_NEW_QA, bs=L.BS_KNOWN)
    right = [int(X.is_right(L.MODEL, f, r)) for f, r in zip(pq, replies)]
    t_qa = round(time.time() - t1, 1)
    rels = sorted({f["rel"] for f in pq})
    json.dump({"ids": [f["id"] for f in pq], "right": right, "replies": replies, "secs": t_qa,
               "right_by_relation": {r: [sum(x for f, x in zip(pq, right) if f["rel"] == r), sum(f["rel"] == r for f in pq)] for r in rels}},
              open(os.path.join(L.RES, "qa.json"), "w"))
    print("qa:", len(pq), "questions,", sum(right), "right,", t_qa, "s", flush=True)
    t1 = time.time()
    for kind, rows in (("popqa", [(f["ids"], f["S"]) for f in pq]), ("train", [(it["ids"], it["N"]) for it in tr])):
        st = X.bare_states(model, slot, rows, layers)
        for lay in layers:
            np.save(os.path.join(sdir, f"{kind}_L{lay}.npy"), st[lay])
        print(kind, "states:", len(rows), "prompts,", st[layers[0]].shape, flush=True)
        del st
    meta = {"model": L.REPO, "layers": layers, "popqa": len(pq), "popqa_rows": int(sum(len(f["S"]) for f in pq)), "train_names": len(tr),
            "train_rows": int(sum(len(it["N"]) for it in tr)), "right": int(sum(right)), "secs_qa": t_qa, "secs_states": round(time.time() - t1, 1),
            "sample_prompt": pq[0]["prompt"], "sample_subject_tokens": [tok.decode([pq[0]["ids"][t]]) for t in pq[0]["S"]], "sample_reply": replies[0],
            "sample_train": tok.decode(tr[0]["ids"]), "secs": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(L.RES, "prep.json"), "w"), indent=1)
    if not L.TINY:
        L.ledger(X.B.LEDGER, "prep", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(meta, flush=True)
    print(f"prep exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
