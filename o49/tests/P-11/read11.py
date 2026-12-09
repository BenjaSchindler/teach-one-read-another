"""P-11 (o49): the readings of one world.   python read11.py --world W --fits Va_0,Va_1,Vb_0,Vb_1,Rb_0,bare [--tag X]

Per fit (the bare model: the same with no adapter, under `none`):
  forced  the forced answer start of each of the 192 facts (the chat question, then "<name> <wording 7 up to the
          value>"), the 32 scores of the relation's pool; the fit at the name (N) and everywhere (all);
  judge   verdict margins on, per city fact and held-out wording (5, 6): the true statement, the crossed statement
          (the person's city of the other relation), one city never shown with the name in either variant; the fit
          everywhere (all) and at the name (N);
  held    verdict margins on the fit's own shown statements in wordings 5 and 6, the fit everywhere (the took line);
  free    the free reply to the chat question, the fit at the name.
"""
import argparse, json, os, random, time

import torch

import b17 as B
from b17 import L, V

HERE = B.HERE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--where", action="store_true")         # addendum 2: the verdict margins alone, the fit at the name, everywhere but the name, everywhere
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    open(os.path.join(rdir, ".probe"), "w").close()
    os.remove(os.path.join(rdir, ".probe"))
    names, paths = a.fits.split(","), {}
    for name in names:                                      # Va_0 -> Va_w11_f0
        fn = f"bare_w{a.world}" if name == "bare" else name.replace("_", f"_w{a.world}_f")
        out = os.path.join(rdir, f"{a.tag}{'where_' if a.where else ''}{fn}.json")
        assert not (a.where and name == "bare"), "the bare model has no adapter to place"
        assert not os.path.exists(out), "this reading exists: " + out
        src = None if name == "bare" else os.path.join(L.RES, "adapters", f"{a.tag}{fn}.safetensors")
        assert src is None or os.path.exists(src), src
        paths[name] = (out, src)
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    assert ft["city"] == ft["birth"]
    PV = {v: V.people(a.world, variant=v) for v in ("a", "b")}
    P = PV["a"]
    forced = V.rank_items(tok, P, a.world, ft)              # the prompts and columns do not depend on the variant
    assert [it["ids"] for it in forced] == [it["ids"] for it in V.rank_items(tok, PV["b"], a.world, ft)]
    free = B.free_items(tok, P)
    assert all(max(it["N"]) < len(it["ids"]) - 3 for it in free)
    jset = []
    for i, p in enumerate(P):
        for at in V.CITY:
            f = p["facts"][at]
            rest = [v for v in range(32) if v not in (f["true"], f["other"]) and v not in f["denied_a"]]
            un = random.Random(f"P-11|judge|{a.world}|{p['name']}|{at}").choice(rest)
            for w in V.HELD_W:
                for value, kind in ((f["true"], "true"), (f["other"], "crossed"), (un, "unshown")):
                    ids, npos, vpos = V.statement_item(tok, p["name"], at, w, value)
                    sets = V._sets(ids, npos, random.Random(f"P-11|span|{a.world}|{p['name']}|{at}|{value}|{w}"), vpos)
                    jset.append(dict(sets, ids=ids, person=i, attr=at, value=value, kind=kind, wording=w, cols=list(vt), tgt=vt[0]))
    held, meta = {}, {}
    for v in ("a", "b"):
        S = V.statements(PV[v], a.world)
        lab = {(s["person"], s["attr"], s["value"]): (s["v"], s["r"]) for s in S}
        held[v] = [it for it in V.judge_items(tok, PV[v], a.world, vt) if it["kind"] in ("true", "shown") and it["wording"] in V.HELD_W]
        meta[v] = {"forced": [[it["person"], it["attr"], it["true"], PV[v][it["person"]]["facts"][it["attr"]]["denied"], PV[v][it["person"]]["facts"][it["attr"]].get("other")] for it in forced],
                   "held": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"], *lab[(it["person"], it["attr"], it["value"])]] for it in held[v]],
                   "judge": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"]] for it in jset], "names": [p["name"] for p in P],
                   "sample": {"forced_birth": tok.decode(forced[0]["ids"]), "forced_city": tok.decode(forced[1]["ids"]), "crossed": tok.decode(jset[1]["ids"]), "free": free[1]["prompt"]}}
        if not a.where:
            json.dump(meta[v], open(os.path.join(rdir, f"{a.tag}meta_{v}_w{a.world}.json"), "w"))

    margins = lambda items, adapter, sets: [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, items, adapter, sets)]
    scores = lambda adapter, sets: [x["s"] for x in V.read(model, slot, forced, adapter, sets)]
    for name in names:
        t1 = time.time()
        out, src = paths[name]
        res = {"name": name, "world": a.world}
        if src is None:
            res.update(forced={"none": scores(None, [])}, judge={"none": margins(jset, None, [])}, free={"none": B.generate_at(model, slot, None, tok, free, [])})
        elif a.where:                                       # N, R and E are all the positions of an item: R and E together are everywhere but the name
            assert all(sorted(it["N"] + it["R"] + it["E"]) == list(range(len(it["ids"]))) for it in jset)
            adapter = L.load_adapter(shapes, src)
            res.update(variant=name[1], judge={"all": margins(jset, adapter, None), "N": margins(jset, adapter, ["N"]), "notN": margins(jset, adapter, ["R", "E"])})
            del adapter
        else:
            v = name[1]
            adapter = L.load_adapter(shapes, src)
            res.update(variant=v, forced={"N": scores(adapter, ["N"]), "all": scores(adapter, None)},
                       judge={"all": margins(jset, adapter, None), "N": margins(jset, adapter, ["N"])},
                       held=margins(held[v], adapter, None), free={"N": B.generate_at(model, slot, adapter, tok, free, ["N"])})
            del adapter
        res["secs"] = round(time.time() - t1, 1)
        json.dump(res, open(out, "w"))
        print(name, res["secs"], "s | free:", list(res["free"].values())[0][:4] if "free" in res else "(where)", flush=True)
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(B.LEDGER, f"read:{a.tag}{'where:' if a.where else ''}w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
