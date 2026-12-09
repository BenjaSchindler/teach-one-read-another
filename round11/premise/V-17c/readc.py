"""V-17c: the readings.

  python readc.py grow --world 3 [--tag X]     every snapshot of V_0, V_1, R_0 and T_0 of this folder, and the bare model:
        the verdict margins in the held-out wording 5 (V, R: took and J4), the forced answer start with the fit
        everywhere, at the name alone, everywhere but the name, and the free reply with the fit at the name alone.
  python readc.py map --worlds 1,2 [--tag X]   the cover map on V-17b's stored adapters (V_0, V_1, R_0, R_1 per world,
        816 steps; read from ../V-17b/results/adapters, nothing is written there): the forced answer start under C.MAP.
"""
import argparse, json, os, time

import torch

import c17 as C
from c17 import B, L, V

HERE = C.HERE
GROW = {"all": None, "N": ["N"], "all-N": ["R", "E"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("grow", "map"))
    ap.add_argument("--world", type=int, default=3)
    ap.add_argument("--worlds", default="1,2")
    ap.add_argument("--tag", default="")
    ap.add_argument("--src", default=os.path.join(C.V17B, "results", "adapters"))
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(HERE, "results", "reads")
    os.makedirs(rdir, exist_ok=True)
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)

    if a.what == "map":
        for w in [int(x) for x in a.worlds.split(",")]:
            P = V.people(w)
            items = C.region_items(tok, P, w, ft)
            meta = {"forced": [[it["person"], it["attr"], it["true"], it["denied"]] for it in items], "configs": {k: [[s, lo, hi] for s, lo, hi in v] for k, v in C.MAP.items()},
                    "sample": {k: [tok.decode([items[0]["ids"][t]]) for t in items[0][k]] for k in C.REST + C.NAME},
                    "span_sizes": {k: round(sum(len(it[k]) for it in items) / len(items), 2) for k in C.REST + C.NAME}}
            json.dump(meta, open(os.path.join(rdir, f"{a.tag}map_meta_w{w}.json"), "w"))
            for name in ("V_0", "V_1", "R_0", "R_1"):
                t1 = time.time()
                out = os.path.join(rdir, f"{a.tag}map_{name.replace('_', f'_w{w}_f')}.json")
                assert not os.path.exists(out), "this reading exists: " + out
                adapter = L.load_adapter(shapes, os.path.join(a.src, f"{a.tag}{name.replace('_', f'_w{w}_f')}.safetensors"))
                res = {"name": name, "world": w, "forced": {}}
                for cfg, parts in C.MAP.items():
                    r = C.read_at(model, slot, items, adapter, parts)
                    res["forced"][cfg] = {"places": [C.places(it, x["s"]) for x, it in zip(r, items)], "top": [int(x["top"] == it["tgt"]) for x, it in zip(r, items)]}
                res["secs"] = round(time.time() - t1, 1)
                json.dump(res, open(out, "w"))
                print("map", w, name, res["secs"], {c: round(sum(p[0] for p in x["places"]) / len(items), 3) for c, x in res["forced"].items()}, flush=True)
                del adapter
        job = f"map:{a.tag}w{a.worlds}"
    else:
        w = a.world
        P = V.people(w)
        light = V.judge_items(tok, P, w, vt, light=True)
        forced = V.rank_items(tok, P, w, ft)
        free = B.free_items(tok, P)
        meta = {"light": [[it["person"], it["attr"], it["value"], it["kind"]] for it in light], "forced": [[it["person"], it["attr"], it["true"], it["denied"]] for it in forced],
                "sample": {"light": tok.decode(light[0]["ids"]), "forced": tok.decode(forced[0]["ids"]), "free": free[0]["prompt"]}, "names": [p["name"] for p in P]}
        json.dump(meta, open(os.path.join(rdir, f"{a.tag}meta_w{w}.json"), "w"))
        adir = os.path.join(HERE, "results", "adapters")
        names = [f"{arm}_w{w}_f{s}_s{k}" for arm, s, ks in (("V", 0, C.SNAPS), ("V", 1, C.SNAPS), ("R", 0, C.SNAPS), ("T", 0, C.T_SNAPS)) for k in ks
                 if os.path.exists(os.path.join(adir, f"{a.tag}{arm}_w{w}_f{s}_s{k}.safetensors"))]
        for name in names + [f"bare_w{w}"]:
            t1 = time.time()
            out = os.path.join(rdir, f"{a.tag}{name}.json")
            assert not os.path.exists(out), "this reading exists: " + out
            res = {"name": name}
            if name.startswith("bare"):
                r = V.read(model, slot, forced, None, [])
                res["forced"] = {"none": {"places": [C.places(it, x["s"]) for x, it in zip(r, forced)], "top": [int(x["top"] == it["tgt"]) for x, it in zip(r, forced)]}}
                res["free"] = {"none": B.generate_at(model, slot, None, tok, free, [])}
                res["judge"] = [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, light, None, [])]
            else:
                adapter = L.load_adapter(shapes, os.path.join(adir, f"{a.tag}{name}.safetensors"))
                if name[0] in "VR":
                    res["judge"] = [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, light, adapter, None)]
                res["forced"] = {}
                for cfg, sets in GROW.items():
                    r = V.read(model, slot, forced, adapter, sets)
                    res["forced"][cfg] = {"places": [C.places(it, x["s"]) for x, it in zip(r, forced)], "top": [int(x["top"] == it["tgt"]) for x, it in zip(r, forced)]}
                res["free"] = {"N": B.generate_at(model, slot, adapter, tok, free, ["N"])}
                del adapter
            res["secs"] = round(time.time() - t1, 1)
            json.dump(res, open(out, "w"))
            print(name, res["secs"], {c: round(sum(p[0] for p in x["places"]) / len(forced), 3) for c, x in res["forced"].items()}, "|", list(res["free"].values())[0][:2], flush=True)
        job = f"read:{a.tag}w{w}:{len(names)} snapshots"
    if not L.TINY:
        torch.cuda.empty_cache()
        L.ledger(C.LEDGER, job, time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
