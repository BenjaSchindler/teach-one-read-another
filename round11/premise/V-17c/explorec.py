"""V-17c, EXPLORATORY: written and run after the frozen readings of world 3 were seen (the write at the name is gone
at 3,264 steps while the verdicts stay right). Nothing here carries a label.

  python explorec.py read [--world 3] [--snaps 816,1632,3264] [--tag X]
        the verdict by position on V's two seeds at these snapshots and on R at the middle one: margins on the
        statements of wording 5 with the fit on at the name's tokens alone, and everywhere but the name
  python explorec.py analyse [...]
        J4 (the true value has the largest margin of the four stated; chance 25) and took, per position, with the
        everywhere reading of the frozen plan beside them; the norm of each snapshot's update (CPU);
        adds the block "exploratory" to results/<tag>analysis.json
"""
import argparse, json, os, time

import numpy as np
import torch

import c17 as C
from c17 import L, V
import analyse as AN

HERE = C.HERE
CFG = {"N": ["N"], "all-N": ["R", "E"]}


def names_of(w, snaps):
    return [f"V_w{w}_f{s}_s{k}" for s in (0, 1) for k in snaps] + [f"R_w{w}_f0_s{snaps[len(snaps) // 2]}"]


def read(a, snaps):
    t0 = time.time()
    rdir, adir = os.path.join(HERE, "results", "reads"), os.path.join(HERE, "results", "adapters")
    names = names_of(a.world, snaps)
    for n in names:
        assert not os.path.exists(os.path.join(rdir, f"{a.tag}exp_{n}.json")), "this reading exists"
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    light = V.judge_items(tok, V.people(a.world), a.world, vt, light=True)
    meta = json.load(open(os.path.join(rdir, f"{a.tag}meta_w{a.world}.json")))
    assert meta["light"] == [[it["person"], it["attr"], it["value"], it["kind"]] for it in light]
    for n in names:
        adapter = L.load_adapter(shapes, os.path.join(adir, f"{a.tag}{n}.safetensors"))
        res = {"name": n, "judge": {c: [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, light, adapter, sets)] for c, sets in CFG.items()}}
        json.dump(res, open(os.path.join(rdir, f"{a.tag}exp_{n}.json"), "w"))
        print(n, {c: round(sum(m > 0 for m in v) / len(v), 3) for c, v in res["judge"].items()}, f"{time.time() - t0:.0f}s", flush=True)
        del adapter
    if not L.TINY:
        torch.cuda.empty_cache()
        L.ledger(C.LEDGER, f"explore:{a.tag}w{a.world}:{len(names)} snapshots", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"explore exit 0 after {time.time() - t0:.0f}s", flush=True)


def norms(path):
    """The Frobenius norm of the update (scale x B x A) of a stored adapter, in all and per third of the layers (CPU)."""
    from safetensors.torch import load_file
    sd, sq = load_file(path), [0.0] * L.N_LAYERS
    for k in [k[2:] for k in sd if k.startswith("A.")]:
        A, Bm = sd["A." + k].float(), sd["B." + k].float()
        sq[int(k.split("_", 1)[0])] += float(((Bm.T @ Bm) * (A @ A.T)).sum()) * L.LORA_SCALE ** 2
    return [round(sum(sq) ** 0.5, 3)] + [round(sum(sq[lo:hi]) ** 0.5, 3) for lo, hi in C.THIRDS]


def analyse(a, snaps):
    rdir, adir = os.path.join(HERE, "results", "reads"), os.path.join(HERE, "results", "adapters")
    meta = json.load(open(os.path.join(rdir, f"{a.tag}meta_w{a.world}.json")))
    fp = np.array([m[0] for m in meta["forced"]])
    Bt = AN.Boot(1 + int(fp.max()))
    lk, lp = np.array([m[3] for m in meta["light"]]), np.array([m[0] for m in meta["light"]])
    facts = {}
    for j, m in enumerate(meta["light"]):
        facts.setdefault((m[0], m[1]), []).append(j)
    keys = list(facts)
    tj = [[j for j in facts[k] if lk[j] == "true"][0] for k in keys]

    def both(m):
        m = np.array(m, float)
        says = m > 0
        took = (Bt.q(lp, says, lk == "true") + Bt.q(lp, ~says, lk == "shown")) * 0.5
        j4 = Bt.q(fp, [(m[t] == m[facts[k]].max()) / (m[facts[k]] == m[facts[k]].max()).sum() for k, t in zip(keys, tj)])
        return {"took": took.out(), "J4": j4.out()}

    cells = {}
    for n in names_of(a.world, snaps):
        r = json.load(open(os.path.join(rdir, f"{a.tag}exp_{n}.json")))
        cells[n] = {c: both(m) for c, m in r["judge"].items()}
        cells[n]["all"] = both(json.load(open(os.path.join(rdir, f"{a.tag}{n}.json")))["judge"])
    all_snaps = C.SNAPS
    nm = {f"{arm}_w{a.world}_f{s}_s{k}": norms(os.path.join(adir, f"{a.tag}{arm}_w{a.world}_f{s}_s{k}.safetensors"))
          for arm, s in (("V", 0), ("V", 1), ("R", 0)) for k in all_snaps}
    led = json.load(open(C.LEDGER)) if os.path.exists(C.LEDGER) else []
    res = {"note": "computed after the frozen readings were seen; no label", "verdict_by_position": cells, "update_norms": nm,
           "gpu_seconds": round(sum(x["secs"] for x in led if x["job"].startswith("explore:")), 1)}
    path = os.path.join(HERE, "results", a.tag + "analysis.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    assert "exploratory" not in R
    R["exploratory"] = res
    R["gpu_seconds_with_addendum_and_exploratory"] = round(sum(x["secs"] for x in led), 1)
    json.dump(R, open(path, "w"), indent=1)
    pc = lambda x: f"{100 * x['v']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]"
    o = [f"# V-17c, EXPLORATORY tables (block `exploratory` of `results/{a.tag}analysis.json`; computed after the frozen readings were seen; no label)\n",
         "## The verdict by position, wording 5 (J4: the true value has the largest margin of the four stated, chance 25; took: balanced accuracy at zero margin, chance 50)\n",
         "| snapshot | J4, fit everywhere | J4, fit at the name alone | J4, everywhere but the name | took, everywhere | took, at the name alone | took, everywhere but the name |", "|---|---|---|---|---|---|---|"]
    for n, x in cells.items():
        o.append(f"| {n} | {pc(x['all']['J4'])} | {pc(x['N']['J4'])} | {pc(x['all-N']['J4'])} | {pc(x['all']['took'])} | {pc(x['N']['took'])} | {pc(x['all-N']['took'])} |")
    o += ["\n## The Frobenius norm of each snapshot's update (scale x B x A over the 294 maps): all / layers 0-13 / 14-27 / 28-41\n", "| fit | " + " | ".join(f"{k} steps" for k in all_snaps) + " |",
          "|---|" + "---|" * len(all_snaps)]
    for arm, s in (("V", 0), ("V", 1), ("R", 0)):
        o.append(f"| {arm}_{s} | " + " | ".join(" / ".join(f"{v:.1f}" for v in nm[f"{arm}_w{a.world}_f{s}_s{k}"]) for k in all_snaps) + " |")
    open(os.path.join(HERE, "results", a.tag + "tables_exploratory.md"), "w").write("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("read", "analyse"))
    ap.add_argument("--world", type=int, default=3)
    ap.add_argument("--snaps", default="816,1632,3264")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    (read if a.what == "read" else analyse)(a, [int(x) for x in a.snaps.split(",")])
