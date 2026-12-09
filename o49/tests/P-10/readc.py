"""P-10 (o49), parts B and C: the readings of one world.   python readc.py --world W --fits V_0,V_1,R_0,bare [--tag X]

Adapters: V and R are W4's saved files of V-17f (read only, never moved); S is this folder's. In the CPU code test
(V17_TINY) every adapter is this folder's tiny one.

Per fit (the bare model: the same with no adapter, written under `none`):
  forced    the forced answer start of W4 with the 96 scores of the three pools, the fit at the name (N) and everywhere
            (all); the five top tokens of the vocabulary and the true value's place in it;
  xframe    another relation of the same type of value, the fit at the name;
  start     the chat question alone: the 32 values' first tokens at the reply's start, the fit at the name;
  cont      16 greedy tokens after the forced start, the fit at the name's positions of the prompt;
  free      the free reply, the fit at the name (W4's reading, made again);
  held      (S only) verdict margins on the shown statements in wordings 5 and 6, the fit everywhere.
"""
import argparse, json, os, time

import torch

import b17 as B
import p10 as X
from b17 import L, V

HERE = B.HERE
W4 = os.path.join(HERE, "..", "..", "..", "round11", "premise", "V-17f", "results", "q4", "adapters")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    open(os.path.join(rdir, ".probe"), "w").close()
    os.remove(os.path.join(rdir, ".probe"))
    names = a.fits.split(",")
    paths = {}
    for name in names:
        fn = f"bare_w{a.world}" if name == "bare" else name.replace("_", f"_w{a.world}_f")
        out = os.path.join(rdir, f"{a.tag}{fn}.json")
        assert not os.path.exists(out), "this reading exists: " + out
        src = None if name == "bare" else os.path.join(L.RES if (L.TINY or name[0] == "S") else W4, "adapters" if (L.TINY or name[0] == "S") else "", f"{a.tag if (L.TINY or name[0] == 'S') else ''}{fn}.safetensors")
        assert src is None or os.path.exists(src), src
        paths[name] = (out, src)
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft, st = V.verdict_ids(tok), V.first_tokens(tok), X.start_tokens(tok)
    P = V.people(a.world)
    S = V.assign(P, V.statements(P, a.world))
    assert len(P) == 64 and all(list(p["facts"]) == V.BIG for p in P) and L.CTX.pending is None and not L.CTX.naive
    forced, xfr, free = X.forced96(tok, P, a.world, ft), X.xframe(tok, P, ft), B.free_items(tok, P)
    start = X.start_items(free, st)
    held = [it for it in V.judge_items(tok, P, a.world, vt) if it["kind"] in ("true", "shown") and it["wording"] in V.HELD_W]
    key = [(it["person"], it["attr"]) for it in forced]
    assert key == [(it["person"], it["attr"]) for it in xfr] == [(it["person"], it["attr"]) for it in free]
    seen = set()

    def pack(r):
        for x in r:
            seen.update(t for t, _ in x["top5"])
        return {"s": [x["s"] for x in r], "top5": [x["top5"] for x in r], "rank": [x["rank"] for x in r], "lp": [x["lp"] for x in r]}

    for name in names:
        t1 = time.time()
        out, src = paths[name]
        adapter = None if src is None else L.load_adapter(shapes, src)
        cfgs = {"none": []} if adapter is None else {"N": ["N"], "all": None}
        res = {"name": name, "world": a.world, "adapter": None if src is None else os.path.relpath(src, HERE), "forced": {}, "xframe": {}, "start": {}, "cont": {}, "free": {}}
        for cfg, sets in cfgs.items():
            res["forced"][cfg] = pack(X.read_plus(model, slot, forced, adapter, sets))
            if cfg != "all":
                res["xframe"][cfg] = pack(X.read_plus(model, slot, xfr, adapter, sets))
                res["start"][cfg] = pack(X.read_plus(model, slot, start, adapter, sets))
                res["cont"][cfg] = B.generate_at(model, slot, adapter, tok, forced, sets)
                res["free"][cfg] = B.generate_at(model, slot, adapter, tok, free, sets)
        if name[0] == "S":
            res["held"] = [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, held, adapter, None)]
        res["secs"] = round(time.time() - t1, 1)
        json.dump(res, open(out, "w"))
        print(name, res["secs"], "s | cont:", list(res["cont"].values())[0][:2], "| free:", list(res["free"].values())[0][:2], flush=True)
        del adapter
        if not L.TINY:
            torch.cuda.empty_cache()
    meta = {"forced": [[it["person"], it["attr"], it["true"], it["denied"]] for it in forced], "names": [p["name"] for p in P],
            "held": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"]] for it in held],
            "cols96": X.cols96(ft), "start_cols": st, "tokens": {str(t): tok.decode([t]) for t in sorted(seen)},
            "sample": {"forced": tok.decode(forced[0]["ids"]), "xframe": tok.decode(xfr[0]["ids"]), "start": tok.decode(start[0]["ids"])}}
    mp = os.path.join(rdir, f"{a.tag}meta_w{a.world}.json")
    if os.path.exists(mp):                                  # a second call for the same world (S after V and R): the token table grows
        old = json.load(open(mp))
        assert all(old[k] == meta[k] for k in ("forced", "names", "held", "cols96", "start_cols", "sample"))
        meta["tokens"].update(old["tokens"])
    json.dump(meta, open(mp, "w"))
    if not L.TINY:
        L.ledger(B.LEDGER, f"read:{a.tag}w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
