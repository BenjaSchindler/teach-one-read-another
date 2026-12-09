"""V-17: the readings of one world under each fit, in one process (forward passes and greedy replies).

  python read.py --world W --fits V_0,V_1,R_0,R_1,T_0,T_1,bare [--tag X]

Per fit: `judge` the verdicts on statements (held-out wordings 5 and 6, and wording 0 for the stated ones);
`forced` the first reading (the pool's first tokens after the forced answer start); `raw` the same after V-7's plain
question; `free` the greedy reply to the chat question (16 new tokens); for arms V and R, `mask`: the pool-32
verdicts (wording 5) and the first reading with the fit switched on at chosen positions only.
"""
import argparse, json, os, time

import torch

import lib as L
import v17 as V
import world as W

HERE = os.path.dirname(os.path.abspath(__file__))


def places(item, s):
    """One forced-start item -> [credit for first place among the pool (ties shared), values scoring above the true
    one (ties count half), is the true value first among the stated four (taught facts; else -1)]."""
    t = s[item["true"]]
    best = max(s)
    first = (1.0 / sum(x == best for x in s)) if t == best else 0.0
    above = sum(x > t for x in s) + 0.5 * (sum(x == t for x in s) - 1)
    among = int(all(t > s[v] for v in item["denied"])) if item["group"] == "taught" else -1
    return [round(first, 4), above, among]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(os.path.join(HERE, "results", "reads"), exist_ok=True)
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P = V.people(a.world)
    judge = V.judge_items(tok, P, a.world, vt)
    light = V.judge_items(tok, P, a.world, vt, light=True)
    forced = V.rank_items(tok, P, a.world, ft)
    raw = V.rank_items(tok, P, a.world, ft, form="raw")
    big = [it for it in forced if it["attr"] in V.BIG]
    prompts = [W.chat(W.CHAT_Q[it["attr"]].replace("{N}", P[it["person"]]["name"])) for it in forced]
    meta = {"judge": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"], it["group"]] for it in judge],
            "light": [[it["person"], it["attr"], it["value"], it["kind"]] for it in light],
            "forced": [[it["person"], it["attr"], it["group"], it["true"], it["denied"]] for it in forced],
            "sample": {"judge": tok.decode(judge[0]["ids"]), "forced": tok.decode(forced[0]["ids"]), "raw": tok.decode(raw[0]["ids"]), "free": prompts[0],
                       "sets": {k: judge[0][k] for k in ("N", "E", "R", "VAL", "SPAN")}, "sets_forced": {k: forced[0][k] for k in ("N", "E", "R", "VAL", "SPAN")}},
            "tokens": {"true": vt[0], "false": vt[1], "first": ft}}
    json.dump(meta, open(os.path.join(HERE, "results", "reads", f"{a.tag}meta_w{a.world}.json"), "w"))
    for name in a.fits.split(","):
        t1 = time.time()
        out = os.path.join(HERE, "results", "reads", f"{a.tag}{name}_w{a.world}.json") if name == "bare" else \
            os.path.join(HERE, "results", "reads", f"{a.tag}{name.replace('_', f'_w{a.world}_f')}.json")
        assert not os.path.exists(out), "this reading exists: " + out
        adapter = None
        if name != "bare":
            arm, seed = name.split("_")
            adapter = L.load_adapter(shapes, os.path.join(HERE, "results", "adapters", f"{a.tag}{arm}_w{a.world}_f{seed}.safetensors"))
        res = {"name": name, "secs": {}}
        r = V.read(model, slot, judge, adapter)
        res["judge"] = {"margin": [round(x["s"][0] - x["s"][1], 4) for x in r], "top": [0 if x["top"] == vt[0] else 1 if x["top"] == vt[1] else 2 for x in r]}
        res["secs"]["judge"] = round(time.time() - t1, 1)
        for form, items in (("forced", forced), ("raw", raw)):
            t2 = time.time()
            r = V.read(model, slot, items, adapter)
            res[form] = {"s": [x["s"] for x in r], "lp": [x["lp"] for x in r], "top": [int(x["top"] == it["tgt"]) for x, it in zip(r, items)],
                         "places": [places(it, x["s"]) for x, it in zip(r, items)]}
            res["secs"][form] = round(time.time() - t2, 1)
        t2 = time.time()
        res["free"] = V.generate(model, slot, adapter, tok, prompts)
        res["secs"]["free"] = round(time.time() - t2, 1)
        if name != "bare" and name[0] in ("V", "R"):
            t2 = time.time()
            res["mask"] = {"judge": {}, "forced": {}}
            for cfg, sets in V.CONFIGS.items():
                r = V.read(model, slot, light, adapter, sets)
                res["mask"]["judge"][cfg] = [round(x["s"][0] - x["s"][1], 4) for x in r]
                r = V.read(model, slot, big, adapter, sets)
                res["mask"]["forced"][cfg] = [places(it, x["s"]) for x, it in zip(r, big)]
            res["secs"]["mask"] = round(time.time() - t2, 1)
        res["secs"]["all"] = round(time.time() - t1, 1)
        json.dump(res, open(out, "w"))
        print(name, res["secs"], "| sample replies:", res["free"][:3], flush=True)
        del adapter
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(os.path.join(HERE, "results", "gpu_time.json"), f"read:{a.tag}w{a.world}:{a.fits}", time.time() - t0,
                 peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
