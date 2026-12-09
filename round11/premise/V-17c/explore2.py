"""V-17c, EXPLORATORY, second: erased or drowned? Written after the frozen readings and explorec.py were seen: the
write at the name (A[N]) is gone at 3,264 steps while the update's norm is 2.6 times that at 816 steps.

  python explore2.py read [--world 3] [--early 816] [--late 3264] [--tag X]
        V's two seeds. The late snapshot with its update multiplied by 1, 0.6, 0.4, 0.25 and the early one by 1, 2,
        2.6, the fit on at the name's tokens of the forced-start prompt: A[N]. The late snapshot at the name in
        layers 0 to 13 only. The push at the name (addc.push) of both snapshots unscaled.
  python explore2.py analyse [...]   adds the block "exploratory_size" to results/<tag>analysis.json
No label. A scaled adapter is not a fit.
"""
import argparse, json, os, time

import numpy as np
import torch

import addc
import c17 as C
from c17 import L, V
import analyse as AN

HERE = C.HERE
LATE_C, EARLY_C = (1.0, 0.6, 0.4, 0.25), (1.0, 2.0, 2.6)


def read(a):
    t0 = time.time()
    rdir, adir = os.path.join(HERE, "results", "reads"), os.path.join(HERE, "results", "adapters")
    out = os.path.join(rdir, f"{a.tag}exp2_w{a.world}.json")
    assert not os.path.exists(out), "this reading exists"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    P = V.people(a.world)
    items = C.region_items(tok, P, a.world, V.first_tokens(tok))
    res = {"meta": [[it["person"], it["attr"], it["true"], it["denied"]] for it in items], "fits": {}}
    pl = lambda r: [C.places(it, x["s"]) for x, it in zip(r, items)]
    for s in (0, 1):
        for k, cs in ((a.late, LATE_C), (a.early, EARLY_C)):
            n = f"V_w{a.world}_f{s}_s{k}"
            ad = L.load_adapter(shapes, os.path.join(adir, f"{a.tag}{n}.safetensors"))
            o = {"push": addc.push(model, slot, items, ad), "scaled": {}}
            for c in cs:
                sc = addc.Scaled(ad, c)
                o["scaled"][str(c)] = pl(C.read_at(model, slot, items, sc, C.MAP["N"]))
                del sc
            if k == a.late:
                o["N@L1"] = pl(C.read_at(model, slot, items, ad, C.MAP["N@L1"]))
            res["fits"][n] = o
            print(n, "push", round(addc.mean0(o["push"]), 3), {c: round(sum(p[0] for p in v) / len(items), 3) for c, v in o["scaled"].items()},
                  round(sum(p[0] for p in o["N@L1"]) / len(items), 3) if "N@L1" in o else "", f"{time.time() - t0:.0f}s", flush=True)
            del ad
    json.dump(res, open(out, "w"))
    if not L.TINY:
        torch.cuda.empty_cache()
        L.ledger(C.LEDGER, f"explore2:{a.tag}w{a.world}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"explore2 exit 0 after {time.time() - t0:.0f}s", flush=True)


def analyse(a):
    R0 = json.load(open(os.path.join(HERE, "results", "reads", f"{a.tag}exp2_w{a.world}.json")))
    fp = np.array([m[0] for m in R0["meta"]])
    Bt = AN.Boot(1 + int(fp.max()))
    q = lambda pl: Bt.q(fp, np.array(pl, float)[:, 0]).out()
    cells = {}
    for n, x in R0["fits"].items():
        pu = np.array(x["push"], float)
        cells[n] = {"push": {k: Bt.q(fp, pu[:, j]).out() for j, k in enumerate(("all", "L1", "L2", "L3", "read_position"))},
                    "A_N_scaled": {c: q(v) for c, v in x["scaled"].items()}}
        if "N@L1" in x:
            cells[n]["A_N_L1"] = q(x["N@L1"])
    led = json.load(open(C.LEDGER)) if os.path.exists(C.LEDGER) else []
    path = os.path.join(HERE, "results", a.tag + "analysis.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    assert "exploratory_size" not in R
    R["exploratory_size"] = {"note": "computed after the frozen readings were seen; no label; a scaled adapter is not a fit", "cells": cells,
                             "gpu_seconds": round(sum(x["secs"] for x in led if x["job"].startswith("explore2:")), 1)}
    R["gpu_seconds_total"] = round(sum(x["secs"] for x in led), 1)
    json.dump(R, open(path, "w"), indent=1)
    pc = lambda x: f"{100 * x['v']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]"
    o = [f"# V-17c, EXPLORATORY tables, second (block `exploratory_size` of `results/{a.tag}analysis.json`; computed after the frozen readings were seen; no label)\n",
         "A[N]: the true value first of 32 at the forced answer start, the fit on at the name's tokens, its update multiplied by c. Push: mean relative change of the residual stream at the name.\n",
         "| snapshot | push at the name, all layers | layers 0-13 | 14-27 | 28-41 | A[N] by c | A, the name in layers 0 to 13 only |", "|---|---|---|---|---|---|---|"]
    for n, x in cells.items():
        p = x["push"]
        o.append(f"| {n} | {pc(p['all'])} | {100 * p['L1']['v']:.1f} | {100 * p['L2']['v']:.1f} | {100 * p['L3']['v']:.1f} | " +
                 "; ".join(f"c {c}: {pc(v)}" for c, v in x["A_N_scaled"].items()) + f" | {pc(x['A_N_L1']) if 'A_N_L1' in x else ''} |")
    open(os.path.join(HERE, "results", a.tag + "tables_exploratory2.md"), "w").write("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("read", "analyse"))
    ap.add_argument("--world", type=int, default=3)
    ap.add_argument("--early", type=int, default=816)
    ap.add_argument("--late", type=int, default=3264)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    (read if a.what == "read" else analyse)(a)
