"""P-7 (W1): the readings of one world.   python read7.py --world W [--fits M_0,M_1,R_0,A_0,A_1,bare] [--tag X]

Per state: the verdict margins on the held-out statements (wordings 5 and 6; per kind of fact and of value), the
scores of the 32 pool values at the forced answer start with the fit at the name's tokens alone (N), everywhere
(all) and everywhere but the name (all-N), the verdict margins on each of the 32 candidates in wording 5 (the whole
fit), the free reply with the fit at the name alone and everywhere, and a check that a mask of ones is the unmasked
reading. The bare model: the same without a fit. Scored logs print no reading."""
import argparse, json, os, time

import torch

import p7
from p7 import B, L, V

CFG = {"N": ["N"], "all": None, "all-N": ["R", "E"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", default="M_0,M_1,R_0,A_0,A_1,bare")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    open(os.path.join(rdir, f"{a.tag}w{a.world}.probe"), "w").close()
    names = a.fits.split(",")
    fn = {n: (f"bare_w{a.world}" if n == "bare" else n.replace("_", f"_w{a.world}_f")) for n in names}
    outs = {n: os.path.join(rdir, a.tag + fn[n] + ".json") for n in names}
    assert not any(os.path.exists(o) for o in outs.values()), "a reading exists"
    afile = {n: os.path.join(L.RES, "adapters", a.tag + fn[n] + ".safetensors") for n in names if n != "bare"}
    assert all(os.path.exists(f) for f in afile.values()), afile
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P = V.people(a.world)
    assert len(P) == 64 and all(list(p["facts"]) == V.BIG for p in P) and L.CTX.pending is None and not L.CTX.naive
    held = p7.held_items(tok, P, a.world, vt)
    forced = V.rank_items(tok, P, a.world, ft)
    jrows = p7.judge_rows(tok, P, vt)
    free = B.free_items(tok, P)
    prompts = [it["prompt"] for it in free]
    facts = p7.facts_of(P)
    assert [(it["person"], it["attr"]) for it in forced] == facts == [(it["person"], it["attr"]) for it in free]
    meta = {"names": [p["name"] for p in P], "facts": [[i, at, P[i]["facts"][at]["true"], P[i]["facts"][at]["denied"], p7.kind(i, at)] for i, at in facts],
            "held": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"], it["fk"]] for it in held],
            "sample": {"held": tok.decode(held[0]["ids"]), "forced": tok.decode(forced[0]["ids"]), "free": prompts[0],
                       "forced_name": [tok.decode([forced[0]["ids"][t]]) for t in forced[0]["N"]]}}
    json.dump(meta, open(os.path.join(rdir, f"{a.tag}meta_w{a.world}.json"), "w"))
    scores = lambda adapter, sets: [x["s"] for x in V.read(model, slot, forced, adapter, sets)]
    margins = lambda items, adapter: [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, items, adapter)]
    for name in names:
        t1 = time.time()
        adapter = None if name == "bare" else L.load_adapter(shapes, afile[name])
        res = {"name": name, "held": margins(held, adapter)}
        jm = margins(jrows, adapter)
        res["judge32"] = [jm[k:k + 32] for k in range(0, len(jm), 32)]
        if adapter is None:
            res["forced"] = {"none": scores(None, [])}
            res["free"] = {"none": V.generate(model, slot, None, tok, prompts)}
        else:
            res["forced"] = {cfg: scores(adapter, sets) for cfg, sets in CFG.items()}
            ones = scores(adapter, ["N", "R", "E"])
            res["mask_of_ones"] = round(max(abs(x - y) for p, q in zip(ones, res["forced"]["all"]) for x, y in zip(p, q)), 4)
            res["norms"] = L.weight_norms(adapter)
            res["free"] = {"N": B.generate_at(model, slot, adapter, tok, free, ["N"]), "all": V.generate(model, slot, adapter, tok, prompts)}
        res["secs"] = round(time.time() - t1, 1)
        json.dump(res, open(outs[name], "w"))
        print(name, res["secs"], "mask of ones", res.get("mask_of_ones"), "norms", res.get("norms"),
              ("| " + str(p7.took(name[0], held, res["held"])) + " | replies: " + str({k: v[:3] for k, v in res["free"].items()})) if a.tag.startswith("dev") else "", flush=True)
        del adapter
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(B.LEDGER, f"read:{a.tag}w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
