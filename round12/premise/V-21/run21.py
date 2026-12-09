"""V-21: the readings of one group, every arm, one process.

    python run21.py --group dev|W|FV|FJ|C [--limit N]

dev  the smoke before the freeze: the known facts whose subject has 8 or 9 tokens (never in group W); the bare model.
W    selection first (the bare model, no cut): every candidate is asked, and asked again with the subject replaced by
     an invented name; an item is eligible if the first reply is right and the second is not; 300 are drawn by seed.
     Then every arm on the 300.
FV   world 4's 192 facts, the value-loss fit T17_w4_f0 at every position; greedy replies.
FJ   world 4's 192 facts, each verdict fit (V_w4_f0, V_w4_f1) at the name's tokens alone; the 32 first-token scores at
     the forced start of the reply, one pass.
C    150 notes, the bare model; greedy replies.

Arms: intact; then, at the name and at the null (C: also at the row and the null row), the recurrent cut (R), the
attention cut (A) and both (RA) in all layers, and R and A in each third of the layers (not for C).
Greedy replies: at most NEW tokens, the whole sequence run again at each step with the cut in place (no cache).
Writes results/<model>/reads/<group>.json: per arm and item the reply and whether it is right (FJ: the scores), the
first token, and the log-probability and the gap of the intact reply's first token (FJ: of the true value's).
"""
import argparse
import hashlib
import json
import os
import random
import time

import torch

import lib as L
import cut as C
import items21 as I

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "results", "gpu_time.json")
LAB = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ADAPTERS = {"T17_w4_f0": LAB + "/o49/tests/P-9/results/q4/adapters/T17_w4_f0.safetensors",          # W4's files, read only
            "V_w4_f0": LAB + "/round11/premise/V-17f/results/q4/adapters/V_w4_f0.safetensors",
            "V_w4_f1": LAB + "/round11/premise/V-17f/results/q4/adapters/V_w4_f1.safetensors"}
NEW, N_W, N_C = 8, 300, 150


def arms(group):
    out = [("intact", None, None, None)]
    for site in ("name", "null") + (("row", "rownull") if group == "C" else ()):
        out += [(f"{site}|{w}|all", site, w, "all") for w in ("R", "A", "RA")]
        if group != "C":
            out += [(f"{site}|{w}|third{t + 1}", site, w, span) for t, span in enumerate(L.THIRDS) for w in ("R", "A")]
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def adapter(shapes, name):
    if L.TINY:                                              # the code test: a random adapter with a visible update
        ad = L.Adapter(shapes, 5)
        g = torch.Generator().manual_seed(len(name))
        for key in ad.B:
            ad.B[key].data = (torch.randn(ad.B[key].shape, generator=g) * 0.05).to(L.DEV)
        return ad, "random"
    return L.load_adapter(shapes, ADAPTERS[name]), sha(ADAPTERS[name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=("dev", "W", "FV", "FJ", "C"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    out = os.path.join(rdir, a.group + ".json")
    open(out + ".probe", "w").close()
    os.remove(out + ".probe")
    assert L.TINY or not os.path.exists(out), "this reading exists: " + out
    tok = L.load_tok()
    if a.group in ("dev", "W"):
        items = I.w_items(tok, I.LEN_DEV if a.group == "dev" else I.LEN_W)
    elif a.group == "C":
        items = I.c_items(tok, a.limit or N_C)
    else:
        items = I.f_items(tok)[0 if a.group == "FV" else 1]
    if a.limit:
        items = items[:a.limit]
    model = L.load_model()
    slot, shapes = L.wrap(model)
    rec, att = C.install(model)
    if not L.TINY:
        torch.cuda.reset_peak_memory_stats()
    text = lambda r: tok.decode([t for t in r["ids"] if t not in L.EOS], skip_special_tokens=True).strip()
    res = {"group": a.group, "new_tokens": NEW, "recurrent_layers": rec, "softmax_layers": att, "thirds": L.THIRDS, "runs": {}, "secs_per_arm": {}}

    if a.group == "W":                                      # the selection: the bare model, no cut
        first = C.run(model, slot, items, max_new=NEW)
        swapped = C.run(model, slot, [dict(it, ids=it["swap_ids"]) for it in items], max_new=NEW)
        for it, r, s in zip(items, first, swapped):
            it["sel_reply"], it["sel_swap_reply"] = text(r), text(s)
            it["eligible"] = bool(L.TINY or (I.right(it["sel_reply"], it["answers"]) and not I.right(it["sel_swap_reply"], it["answers"])))
        elig = sorted((it for it in items if it["eligible"]), key=lambda it: it["id"])
        res["selection"] = {"candidates": len(items), "right": sum(I.right(it["sel_reply"], it["answers"]) for it in items),
                            "right_with_the_subject_swapped": sum(I.right(it["sel_swap_reply"], it["answers"]) for it in items), "eligible": len(elig),
                            "sample": [[it["subj"], it["sel_reply"], it["sel_swap_reply"]] for it in items[:12]]}
        items = sorted(random.Random("V-21|W|draw").sample(elig, min(N_W, len(elig))), key=lambda it: it["id"])
        print("selection", {k: v for k, v in res["selection"].items() if k != "sample"}, "drawn", len(items), f"{time.time() - t0:.0f}s", flush=True)

    fits = [(None, None)] if a.group in ("dev", "W", "C") else [("T17_w4_f0", None)] if a.group == "FV" else [("V_w4_f0", "name"), ("V_w4_f1", "name")]
    keep = ("id", "rel", "subj", "answers", "null_name", "null_names", "swap_name", "place", "prompt", "n", "row_n", "person", "attr", "true", "value", "denied", "note", "target",
            "name", "null", "row", "rownull", "sel_reply", "sel_swap_reply", "cols", "tgt", "dist")
    for it in items:
        it["dist"] = len(it["ids"]) - 1 - max(it["name"])     # tokens from the name's last token to the last position of the prompt
    res["items"] = [{k: it[k] for k in keep if k in it} for it in items]
    for fit, where in fits:
        part, mark = None, None
        if fit is not None:
            ad, mark = adapter(shapes, fit)
            part = (ad, where)
        run = {"adapter": fit, "adapter_sha256_16": mark, "adapter_at": where if fit else None, "arms": {}}
        for name, site, wire, span in arms(a.group):
            t1 = time.time()
            R, A = (frozenset(), frozenset())
            if site is not None:
                r_, a_ = C.layers_of(span, rec, att)
                R, A = (r_ if "R" in wire else frozenset()), (a_ if "A" in wire else frozenset())
            C.CUT.used = {"R": 0, "A": 0}
            if a.group == "FJ":
                got = C.run(model, slot, items, part=part, site=site, R=R, A=A, max_new=0, cols="item")
                rows = [{"s": r["s"], "top": r["top"], "lp": r["lp"], "gap": r["gap"]} for r in got]
            else:
                got = C.run(model, slot, items, part=part, site=site, R=R, A=A, max_new=NEW, own=name == "intact")
                if name == "intact":
                    for it, r in zip(items, got):
                        it["tgt"] = r["top"]                # the first token of the intact reply: the continuous reading follows it
                rows = []
                for it, r in zip(items, got):
                    reply = text(r)
                    ok = I.right(reply, it["answers"]) if "answers" in it else I.right(reply, [it["value"]])
                    if L.TINY:                              # the code test: the random model is never right; a made-up mark
                        ok = r["top"] % 2 == 0
                    rows.append({"reply": reply, "right": bool(ok), "top": r["top"], "lp": r["lp"], "gap": r["gap"]})
            assert site is None or (C.CUT.used["R"] > 0) == bool(R) and (C.CUT.used["A"] > 0) == bool(A), (name, C.CUT.used)
            C.CUT.used = None
            run["arms"][name] = rows
            res["secs_per_arm"][f"{fit}|{name}"] = round(time.time() - t1, 1)
            if a.group == "FJ":
                first = sum(r["s"][it["cols"].index(it["tgt"])] > max(x for j, x in enumerate(r["s"]) if j != it["cols"].index(it["tgt"])) for it, r in zip(items, rows))
                print(f"{fit} {name:22s} true value alone first {first}/{len(rows)}  {time.time() - t1:.0f}s", flush=True) if a.group == "dev" or L.TINY or name == "intact" else print(f"{fit} {name:22s} done {time.time() - t1:.0f}s", flush=True)
            elif a.group == "dev" or L.TINY or name == "intact":
                print(f"{fit} {name:22s} right {sum(r['right'] for r in rows)}/{len(rows)}  {time.time() - t1:.0f}s", flush=True)
            else:
                print(f"{fit} {name:22s} done {time.time() - t1:.0f}s", flush=True)
        res["runs"][fit or "bare"] = run
        del part
        if not L.TINY:
            torch.cuda.empty_cache()
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(LEDGER, f"read:{a.group}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"run exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
