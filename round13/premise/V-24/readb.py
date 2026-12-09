"""V-17f (V-17d's file; added per fit: the name in each third of the layers, the norm of the update, the push at
the name, and with --target the reading with the update scaled to that push).
V-17d: the readings of one world (W1's readb.py for Qwen/Qwen3.5-2B).   python readb.py --world W [--fits V_0,V_1,R_0,T17_0,T_0,bare] [--lean] [--tag X]

Added for this model: per fit, the answer start with W1's mask as it stands (before the convolution of the gated-delta
layers) at the name alone and at everything but the name, beside; and a check that a mask of ones gives the unmasked
reading.

Per fit of V and R: the verdict margins on the stated statements in the held-out wordings 5 and 6 (took), the
verdict margins in wording 5 under CFG_J, the forced answer start under CFG_A, the free reply with the fit
everywhere (V-17's generation) and with the fit at the name's tokens alone. T and T17: the forced start and the free
replies. The bare model: the verdict margins in wording 5, the forced start, the free reply by V-17's generation and
by this folder's hand-written loop (the two must agree). --lean leaves out the free reply with the fit everywhere.
"""
import argparse, json, os, time

import torch

import b17 as B
from b17 import L, V, W

HERE = B.HERE


def places(item, s):
    """[credit for first place among the 32 (ties shared), is the true value above the three shown false ones]"""
    t, best = s[item["true"]], max(s)
    return [round((1.0 / sum(x == best for x in s)) if t == best else 0.0, 4), int(all(t > s[v] for v in item["denied"]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", default="V_0,V_1,R_0,T17_0,bare")
    ap.add_argument("--target", type=float, default=0.0)      # V-17f: the push to which V and R are scaled for the scaled reading (0: none)
    ap.add_argument("--lean", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P = V.people(a.world)
    assert len(P) == 64 and all(list(p["facts"]) == V.BIG for p in P)
    assert L.CTX.pending is None and not L.CTX.naive
    held = [it for it in V.judge_items(tok, P, a.world, vt) if it["kind"] in ("true", "shown") and it["wording"] in V.HELD_W]
    light = V.judge_items(tok, P, a.world, vt, light=True)
    forced = V.rank_items(tok, P, a.world, ft)
    free = B.free_items(tok, P)
    prompts = [it["prompt"] for it in free]
    assert [(it["person"], it["attr"]) for it in forced] == [(it["person"], it["attr"]) for it in free]
    meta = {"held": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"]] for it in held],
            "light": [[it["person"], it["attr"], it["value"], it["kind"]] for it in light],
            "forced": [[it["person"], it["attr"], it["true"], it["denied"]] for it in forced],
            "sample": {"held": tok.decode(held[0]["ids"]), "forced": tok.decode(forced[0]["ids"]), "free": prompts[0],
                       "forced_name": [tok.decode([forced[0]["ids"][t]]) for t in forced[0]["N"]], "forced_span": [tok.decode([forced[0]["ids"][t]]) for t in forced[0]["SPAN"]],
                       "free_name": [tok.decode([free[0]["ids"][t]]) for t in free[0]["N"]]},
            "tokens": {"true": vt[0], "false": vt[1]}, "names": [p["name"] for p in P]}
    json.dump(meta, open(os.path.join(rdir, f"{a.tag}meta_w{a.world}.json"), "w"))

    def answer(adapter, sets, layers=None):
        r = V.read(model, slot, forced, adapter, sets, layers=layers)
        return {"places": [places(it, x["s"]) for x, it in zip(r, forced)], "top": [int(x["top"] == it["tgt"]) for x, it in zip(r, forced)]}

    def margins(items, adapter, sets):
        return [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, items, adapter, sets)]

    for name in a.fits.split(","):
        t1 = time.time()
        fn = f"bare_w{a.world}" if name == "bare" else name.replace("_", f"_w{a.world}_f")
        out = os.path.join(rdir, f"{a.tag}{fn}.json")
        assert not os.path.exists(out), "this reading exists: " + out
        res = {"name": name, "secs": {}}
        if name == "bare":
            res["judge"] = {"none": margins(light, None, [])}
            res["forced"] = {"none": answer(None, [])}
            res["free"] = {"none": V.generate(model, slot, None, tok, prompts), "none_by_hand": B.generate_at(model, slot, None, tok, free, [])}
            res["hand_agrees"] = sum(x == y for x, y in zip(res["free"]["none"], res["free"]["none_by_hand"])) / len(prompts)
        else:
            arm = name.split("_")[0]
            adapter = L.load_adapter(shapes, os.path.join(L.RES, "adapters", f"{a.tag}{fn}.safetensors"))
            if arm in ("V", "R"):
                res["held"] = margins(held, adapter, None)
                res["secs"]["held"] = round(time.time() - t1, 1)
                t2 = time.time()
                res["judge"] = {cfg: margins(light, adapter, sets) for cfg, sets in B.CFG_J.items()}
                res["secs"]["judge"] = round(time.time() - t2, 1)
            t2 = time.time()
            res["forced"] = {cfg: answer(adapter, sets) for cfg, sets in B.CFG_A.items()}
            L.CTX.naive = True                              # beside, no label: the mask before the convolution
            for cfg in ("N", "all-N"):
                res["forced"][cfg + "~naive"] = answer(adapter, B.CFG_A[cfg])
            L.CTX.naive = False
            ones, plain = V.read(model, slot, forced, adapter, ["N", "R", "E"]), V.read(model, slot, forced, adapter, None)
            res["mask_of_ones"] = {"largest_score_difference": round(max(abs(x - y) for p, q in zip(ones, plain) for x, y in zip(p["s"], q["s"])), 4),
                                   "same_top_token": sum(p["top"] == q["top"] for p, q in zip(ones, plain)) / len(forced),
                                   "same_first_of_32": sum(places(it, p["s"]) == places(it, q["s"]) for it, p, q in zip(forced, ones, plain)) / len(forced)}
            res["secs"]["forced"] = round(time.time() - t2, 1)
            t2 = time.time()                               # V-17f: the size of the update and where in the layers the name carries it
            for cfg, (sets, lo, hi) in B.CFG_L.items():
                res["forced"][cfg] = answer(adapter, sets, (lo, hi))
            res["norms"] = L.weight_norms(adapter)
            res["push"] = B.push(model, slot, forced, adapter)
            if a.target and arm in ("V", "R"):
                sc, c, trail, pu = B.scaled_to(model, slot, forced, adapter, a.target)
                res["scaled"] = {"target": a.target, "c": c, "trail": trail, "push": pu, "forced": {"N": answer(sc, ["N"])}}
                del sc
            res["secs"]["size"] = round(time.time() - t2, 1)
            t2 = time.time()
            res["free"] = {"N": B.generate_at(model, slot, adapter, tok, free, ["N"])}
            if not a.lean:
                res["free"]["all"] = V.generate(model, slot, adapter, tok, prompts)
            res["secs"]["free"] = round(time.time() - t2, 1)
            del adapter
        res["secs"]["all"] = round(time.time() - t1, 1)
        json.dump(res, open(out, "w"))
        print(name, res["secs"], "norms", res.get("norms"), "push", round(B.mean0(res["push"]), 4) if "push" in res else "", "c", res.get("scaled", {}).get("trail"), "| replies:", {k: v[:2] for k, v in res["free"].items()}, res.get("hand_agrees", ""), flush=True)
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(B.LEDGER, f"read:{a.tag}w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
