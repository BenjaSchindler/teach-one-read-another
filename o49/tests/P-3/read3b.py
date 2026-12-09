"""P-3b (W1, addendum of 8 Dec 2026, PLAN section 10): the readings of the long scrambled-half fits.
    python read3b.py --world 4 --fits K16_0,K16_1[,RK16_0],bare --tag long_ [--line 0.90]
Per state: the held-out statements with the fit everywhere (took), the two side tasks, the norms. A K16 fit under the
took line is not read further [order]. Otherwise P-3's readings (the 32 values at a forced answer start with the fit
at the name, everywhere, everywhere but the name, at the name per third of layers; the free replies), and:
  verdict   the held-out statements judged with the fit at the name alone and everywhere but the name
  judge32   per fact, the verdict margin of the statement in the held-out wording 5 with each of the 32 values (P-2's)
  push      the relative change of the stream at the name's tokens (V-17c's)
  scaled    the update multiplied by c = 31.7 / its norm (the norm of P-3's V16 fits at 816 steps) when c < 0.91:
            the forced scores at the name, everywhere but the name and in the first third, the held-out statements
The null fit RK16 and the bare model are read in full. --line is for the CPU test only."""
import argparse, json, os, time

import torch

import p3
from p3 import B, L, V
from read3 import CFG

TARGET_NORM = 31.7
J_WORDING = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--tag", default="long_")
    ap.add_argument("--line", type=float, default=0.90)
    ap.add_argument("--mix", default="known_99.json")
    a = ap.parse_args()
    assert a.tag and (a.line == 0.90 or L.TINY)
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
    held = [it for it in V.judge_items(tok, P, a.world, vt) if it["kind"] in ("true", "shown")]
    kheld, lheld = p3.side_items(tok, a.world, vt, a.mix)
    forced = V.rank_items(tok, P, a.world, ft)
    free = B.free_items(tok, P)
    prompts = [it["prompt"] for it in free]
    assert [(it["person"], it["attr"]) for it in forced] == [(it["person"], it["attr"]) for it in free]
    assert all(len(V.POOL[it["attr"]]) == 32 for it in forced)
    jrows = [{"ids": V.statement_item(tok, P[it["person"]]["name"], it["attr"], J_WORDING, v)[0], "cols": list(vt), "tgt": vt[0]} for it in forced for v in range(32)]
    meta = {"names": [p["name"] for p in P], "facts": [[it["person"], it["attr"], it["true"], it["denied"]] for it in forced],
            "held": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"]] for it in held],
            "sample": {"held": tok.decode(held[0]["ids"]), "forced": tok.decode(forced[0]["ids"]), "judge": tok.decode(jrows[1]["ids"])}}
    json.dump(meta, open(os.path.join(rdir, f"{a.tag}meta_w{a.world}.json"), "w"))

    def margins(items, adapter, sets=None):
        return [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, items, adapter, sets)]

    def scores(adapter, sets, layers=None):
        return [x["s"] for x in V.read(model, slot, forced, adapter, sets, layers=layers)]

    def cut32(m):
        return [m[k:k + 32] for k in range(0, len(m), 32)]
    for name in names:
        t1 = time.time()
        adapter = None if name == "bare" else L.load_adapter(shapes, afile[name])
        res = {"name": name, "held": margins(held, adapter), "known_held": p3.accuracy(V.read(model, slot, kheld, adapter), kheld),
               "lex_held": p3.accuracy(V.read(model, slot, lheld, adapter), lheld)}
        tk = p3.took(held, res["held"])["took"]
        res["read_further"] = bool(not name.startswith("K16") or tk >= a.line)
        if adapter is not None:
            res["norms"] = L.weight_norms(adapter)
        if res["read_further"]:
            res["judge32"] = cut32(margins(jrows, adapter))
            if adapter is None:
                res["forced"] = {"none": scores(None, [])}
                res["free"] = {"none": V.generate(model, slot, None, tok, prompts)}
            else:
                res["forced"] = {cfg: scores(adapter, sets, layers) for cfg, (sets, layers) in CFG.items()}
                ones = scores(adapter, ["N", "R", "E"])
                res["mask_of_ones"] = round(max(abs(x - y) for p, q in zip(ones, res["forced"]["all"]) for x, y in zip(p, q)), 4)
                res["free"] = {"N": B.generate_at(model, slot, adapter, tok, free, ["N"]), "all": V.generate(model, slot, adapter, tok, prompts)}
                res["verdict"] = {"N": margins(held, adapter, ["N"]), "all-N": margins(held, adapter, ["R", "E"])}
                pu = B.push(model, slot, forced, adapter)
                res["push"] = [round(sum(r[k] for r in pu) / len(pu), 5) for k in range(5)]
                c = TARGET_NORM / res["norms"][0]
                res["scaled"] = {"c": round(c, 4)}
                if c < 0.91:
                    sc = L.Scaled(adapter, c)
                    lo, hi = CFG["N@L1"][1]
                    res["scaled"].update(forced={"N": scores(sc, ["N"]), "all-N": scores(sc, ["R", "E"]), "N@L1": scores(sc, ["N"], (lo, hi))}, held=margins(held, sc))
                    ps = B.push(model, slot, forced, sc)
                    res["scaled"]["push"] = [round(sum(r[k] for r in ps) / len(ps), 5) for k in range(5)]
                    del sc
        res["secs"] = round(time.time() - t1, 1)
        json.dump(res, open(outs[name], "w"))
        print(name, res["secs"], "read further", res["read_further"], "mask of ones", res.get("mask_of_ones"), "norms", res.get("norms"), flush=True)   # no reading is printed
        del adapter
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(B.LEDGER, f"{L.MODEL}:read:{a.tag}w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
