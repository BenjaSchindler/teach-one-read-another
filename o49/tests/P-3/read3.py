"""P-3 (W1): the readings of fits of one world.   python read3.py --world W --fits V0_0,V0_1,...,bare [--tag X] [--src DIR]

Per fit: the verdict margins on the stated statements (training wording 0 and the held-out wordings 5 and 6), the
two side tasks on held-out items (known facts, first letters), the scores of the 32 pool values at the forced answer
start with the fit at the name's tokens alone (N), everywhere (all), everywhere but the name (all-N), and at the name
in each third of the layers (N@L1..3), the free reply with the fit at the name alone and everywhere, the norms of the
update, and a check that a mask of ones is the unmasked reading. --src DIR: the adapters of another folder (W4's kept
fits of V-17f, read only; their names are V_w4_f0 and so on, given here as V_0, V_1, R_0). Scored logs print no reading."""
import argparse, json, os, time

import torch

import p3
from p3 import B, L, V

CFG = {"N": (["N"], None), "all": (None, None), "all-N": (["R", "E"], None)}
CFG.update({k: (sets, (lo, hi)) for k, (sets, lo, hi) in B.CFG_L.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--src", default="")
    ap.add_argument("--mix", default="known_99.json")
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    open(os.path.join(rdir, f"{a.tag}w{a.world}.probe"), "w").close()
    names = a.fits.split(",")
    fn = {n: (f"bare_w{a.world}" if n == "bare" else n.replace("_", f"_w{a.world}_f")) for n in names}
    pre = "ref_" if a.src else ""
    outs = {n: os.path.join(rdir, a.tag + pre + fn[n] + ".json") for n in names}
    assert not any(os.path.exists(o) for o in outs.values()), "a reading exists"
    afile = {n: os.path.join(a.src or os.path.join(L.RES, "adapters"), ("" if a.src else a.tag) + fn[n] + ".safetensors") for n in names if n != "bare"}
    assert all(os.path.exists(f) for f in afile.values()), afile
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P = V.people(a.world)
    assert len(P) == 64 and all(list(p["facts"]) == V.BIG for p in P) and L.CTX.pending is None and not L.CTX.naive
    held = [it for it in V.judge_items(tok, P, a.world, vt) if it["kind"] in ("true", "shown")]
    kheld, lheld = p3.side_items(tok, a.world, vt, a.mix)
    forced = V.rank_items(tok, P, a.world, ft)
    free = B.free_items(tok, P)
    prompts = [it["prompt"] for it in free]
    assert [(it["person"], it["attr"]) for it in forced] == [(it["person"], it["attr"]) for it in free]
    meta = {"names": [p["name"] for p in P], "facts": [[it["person"], it["attr"], it["true"], it["denied"]] for it in forced],
            "held": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"]] for it in held],
            "sample": {"held": tok.decode(held[0]["ids"]), "forced": tok.decode(forced[0]["ids"]), "free": prompts[0], "lex": tok.decode(lheld[0]["ids"]), "known": tok.decode(kheld[0]["ids"])}}
    mf = os.path.join(rdir, f"{a.tag}meta_w{a.world}.json")
    if os.path.exists(mf):
        assert json.load(open(mf)) == meta
    json.dump(meta, open(mf, "w"))

    def scores(adapter, sets, layers=None):
        return [x["s"] for x in V.read(model, slot, forced, adapter, sets, layers=layers)]
    for name in names:
        t1 = time.time()
        adapter = None if name == "bare" else L.load_adapter(shapes, afile[name])
        res = {"name": name, "held": [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, held, adapter)],
               "known_held": p3.accuracy(V.read(model, slot, kheld, adapter), kheld), "lex_held": p3.accuracy(V.read(model, slot, lheld, adapter), lheld)}
        if adapter is None:
            res["forced"] = {"none": scores(None, [])}
            res["free"] = {"none": V.generate(model, slot, None, tok, prompts)}
        else:
            res["forced"] = {cfg: scores(adapter, sets, layers) for cfg, (sets, layers) in CFG.items()}
            ones = scores(adapter, ["N", "R", "E"])
            res["mask_of_ones"] = round(max(abs(x - y) for p, q in zip(ones, res["forced"]["all"]) for x, y in zip(p, q)), 4)
            res["norms"] = L.weight_norms(adapter)
            res["free"] = {"N": B.generate_at(model, slot, adapter, tok, free, ["N"]), "all": V.generate(model, slot, adapter, tok, prompts)}
        res["secs"] = round(time.time() - t1, 1)
        json.dump(res, open(outs[name], "w"))
        print(name, res["secs"], "mask of ones", res.get("mask_of_ones"), "norms", res.get("norms"),
              ("| " + str(p3.took(held, res["held"])) + f" known {res['known_held']} lex {res['lex_held']} | replies: " + str({k: v[:3] for k, v in res["free"].items()})) if a.tag.startswith("dev") else "", flush=True)
        del adapter
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(B.LEDGER, f"{L.MODEL}:read:{a.tag}w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
