"""V-17e: the readings of one world.   python reade.py --world W [--tag X]

For every adapter of the world that exists (V_0, V_1 first: their push is the world's size target) and the bare model:
  judge    verdict margins on the stated statements in the held-out wording 5: fit everywhere, at the name's tokens
           alone, everywhere but the name
  forced   the forced answer start (V-17's record reading): fit everywhere, at the name alone, everywhere but the
           name, and at the name in layers 0 to 13 only
  known    held-out known facts judged right, fit everywhere
  size     the norm of the update; the push at the name (addc.push)
  scaled   for every fit but arm V's: A at the name again with the update multiplied to the world's mean V push
           (c by the ratio of pushes, corrected up to twice; not done when the push is within 5% of the target)
"""
import argparse, json, os, time

import numpy as np
import torch

import e17 as E
from e17 import C, L, V, addc

HERE = E.HERE
C_MIN, C_MAX, TOL, STEPS = 1 / 8, 8.0, 0.05, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0, w = time.time(), a.world
    rdir, adir = os.path.join(HERE, "results", "reads"), os.path.join(HERE, "results", "adapters")
    fn = lambda n: f"{a.tag}{n.replace('_', f'_w{w}_f')}"
    names = [n for n in E.FITS if os.path.exists(os.path.join(adir, fn(n) + ".safetensors"))]
    for n in names + ["bare"]:
        assert not os.path.exists(os.path.join(rdir, fn(n) + ".json") if n != "bare" else os.path.join(rdir, f"{a.tag}bare_w{w}.json")), "this reading exists"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P = V.people(w)
    light = V.judge_items(tok, P, w, vt, light=True)
    forced = C.region_items(tok, P, w, ft)
    held = V.known_items(tok, E.known_split()[1], w, vt)
    meta = {"light": [[it["person"], it["attr"], it["value"], it["kind"]] for it in light], "forced": [[it["person"], it["attr"], it["true"], it["denied"]] for it in forced],
            "sample": {"light": tok.decode(light[0]["ids"]), "forced": tok.decode(forced[0]["ids"]), "name": [tok.decode([forced[0]["ids"][t]]) for t in forced[0]["N"]]},
            "names": [p["name"] for p in P], "fits": names}
    json.dump(meta, open(os.path.join(rdir, f"{a.tag}meta_w{w}.json"), "w"))
    margins = lambda ad, sets: [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, light, ad, sets)]
    pl = lambda r: {"places": [C.places(it, x["s"]) for x, it in zip(r, forced)], "top": [int(x["top"] == it["tgt"]) for x, it in zip(r, forced)]}
    known = lambda ad: round(float(np.mean([(x["s"][0] > x["s"][1]) == bool(it["label"]) for x, it in zip(V.read(model, slot, held, ad, None if ad is not None else []), held)])), 4)
    res = {"name": "bare", "judge": {"none": margins(None, [])}, "forced": {"none": pl(V.read(model, slot, forced, None, []))}, "known_held": known(None)}
    json.dump(res, open(os.path.join(rdir, f"{a.tag}bare_w{w}.json"), "w"))
    print("bare", round(sum(p[0] for p in res["forced"]["none"]["places"]) / len(forced), 3), res["known_held"], f"{time.time() - t0:.0f}s", flush=True)
    pushes = {}
    for n in names:
        t1 = time.time()
        ad = L.load_adapter(shapes, os.path.join(adir, fn(n) + ".safetensors"))
        res = {"name": n, "world": w, "judge": {"all": margins(ad, None), "N": margins(ad, ["N"]), "all-N": margins(ad, ["R", "E"])},
               "forced": {"all": pl(V.read(model, slot, forced, ad, None)), "N": pl(V.read(model, slot, forced, ad, ["N"])),
                          "all-N": pl(V.read(model, slot, forced, ad, ["R", "E"])), "N@L1": pl(C.read_at(model, slot, forced, ad, C.MAP["N@L1"]))},
               "known_held": known(ad), "weights": addc.weight_norms(ad), "push": addc.push(model, slot, forced, ad)}
        pushes[n] = addc.mean0(res["push"])
        vs = [pushes[v] for v in ("V_0", "V_1") if v in pushes]
        if n[0] != "V" and vs:
            target = sum(vs) / len(vs)
            c, trail, pu = min(C_MAX, max(C_MIN, target / pushes[n])), [], res["push"]
            if abs(pushes[n] / target - 1) <= TOL:
                res["scaled"] = {"target": round(target, 5), "c": 1.0, "trail": [[1.0, round(pushes[n], 5)]], "push": pu, "places": res["forced"]["N"]["places"]}
            else:
                for step in range(STEPS + 1):
                    sc = addc.Scaled(ad, c)
                    pu = addc.push(model, slot, forced, sc)
                    trail.append([round(c, 4), round(addc.mean0(pu), 5)])
                    c2 = min(C_MAX, max(C_MIN, c * target / addc.mean0(pu)))
                    if abs(addc.mean0(pu) / target - 1) <= TOL or step == STEPS or c2 == c:
                        break
                    c = c2
                    del sc
                res["scaled"] = {"target": round(target, 5), "c": trail[-1][0], "trail": trail, "push": pu,
                                 "places": pl(C.read_at(model, slot, forced, sc, C.MAP["N"]))["places"]}
                del sc
        res["secs"] = round(time.time() - t1, 1)
        json.dump(res, open(os.path.join(rdir, fn(n) + ".json"), "w"))
        m = np.array(res["judge"]["all"])
        print(n, res["secs"], {c: round(sum(p[0] for p in x["places"]) / len(forced), 3) for c, x in res["forced"].items()}, "push", round(pushes[n], 3), "norm", res["weights"][0],
              "scaled", [res["scaled"]["c"], round(sum(p[0] for p in res["scaled"]["places"]) / len(forced), 3)] if "scaled" in res else "", "known", res["known_held"], flush=True)
        del ad
    if not L.TINY:
        torch.cuda.empty_cache()
        L.ledger(E.LEDGER, f"read:{a.tag}w{w}:{len(names)} adapters", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
