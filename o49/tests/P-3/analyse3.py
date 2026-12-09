"""P-3 (W1): the frozen analysis.   python analyse3.py [--world 4]  -> results/analysis.json, results/tables.md
                                    python analyse3.py --tiny q2|q4   (the CPU test's folder)
                                    python analyse3.py --selftest     (made-up worlds with known labels)

Levels are shares of the 192 facts of the world; intervals are 10,000 bootstrap draws over its 64 people, the same
draws for every fit, so every difference is paired. A cell has two fits; its level is their mean. The null of a model
is, per reading, the highest of its scrambled-verdict fits and its bare model.

first:N    the true value has the highest score of the 32 at the forced answer start, the fit at the name alone
first:all, first:all-N, first:N@L1..3   the fit everywhere / everywhere but the name / at the name in a third of the layers
F:N, F:all the free reply holds the true value, the fit at the name alone / everywhere
"""
import argparse, json, os, random

import numpy as np

import p3
from p3 import L, V, W

HERE = os.path.dirname(os.path.abspath(__file__))
LINES = {"took": 0.90, "top": 0.10, "bottom": 0.05}
NB = 10000
SPEC = {"q2": {"cells": {c: [f"{c}_0", f"{c}_1"] for c in ("V0", "V2", "V5", "V16", "K16", "L16", "D16")}, "nulls": ["R0_0", "R16_0", "bare"], "ref": "V16"},
        "q4": {"cells": {"V0": ["V0_0", "V0_1"], "L16": ["L16_0", "L16_1"], "V16": ["ref_V_0", "ref_V_1"]}, "nulls": ["R0_0", "ref_R_0", "bare"], "ref": "V16"}}
STATS = ["first:N", "first:all", "first:all-N", "first:N@L1", "first:N@L2", "first:N@L3", "F:N", "F:all"]


class Q:
    def __init__(self, v, d):
        self.v, self.d = float(v), np.asarray(d, float)

    def _o(self, o, f):
        return Q(f(self.v, o.v), f(self.d, o.d)) if isinstance(o, Q) else Q(f(self.v, o), f(self.d, o))

    def __add__(self, o): return self._o(o, lambda a, b: a + b)
    def __sub__(self, o): return self._o(o, lambda a, b: a - b)
    def __mul__(self, o): return self._o(o, lambda a, b: a * b)

    def out(self):
        lo, hi = np.percentile(self.d, [2.5, 97.5])
        return {"v": round(self.v, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


class Boot:
    def __init__(self, n, seed=17):
        self.n = n
        idx = np.random.default_rng(seed).integers(0, n, (NB, n))
        self.C = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)

    def q(self, person, values):
        num, den = np.bincount(person, weights=np.asarray(values, float), minlength=self.n), np.bincount(person, minlength=self.n).astype(float)
        return Q(num.sum() / den.sum(), (self.C @ num) / (self.C @ den))


def credit(row, t):
    best = max(row)
    return (1.0 / sum(x == best for x in row)) if row[t] == best else 0.0


def per_fact(meta, r):
    facts = meta["facts"]
    truth = [V.POOL[a][t] for _, a, t, _ in facts]
    o = {}
    for cfg in ("N", "all", "all-N", "N@L1", "N@L2", "N@L3"):
        sc = r["forced"].get(cfg, r["forced"].get("none"))
        o["first:" + cfg] = np.array([credit(s, t) for s, (_, _, t, _) in zip(sc, facts)])
    for k in ("N", "all"):
        o["F:" + k] = np.array([W.answered(x, t) for x, t in zip(r["free"].get(k, r["free"].get("none")), truth)], float)
    return o


def name_of(state):
    return state[4:] if state.startswith("ref_") else state


def analyse(meta, reads, spec):
    """reads: {state: reading}; spec: {"cells": {cell: [two states]}, "nulls": [...], "ref": the cell of the usual recipe}."""
    person = np.array([f[0] for f in meta["facts"]])
    Bt = Boot(len(meta["names"]))
    held = [dict(zip(("person", "attr", "value", "kind", "wording"), h)) for h in meta["held"]]
    cells = {c: ss for c, ss in spec["cells"].items() if all(s in reads for s in ss)}
    states = [s for ss in cells.values() for s in ss] + [s for s in spec["nulls"] if s in reads]
    F = {s: per_fact(meta, reads[s]) for s in states}
    side = {s: dict(p3.took(held, reads[s]["held"]), known_held=reads[s]["known_held"], lex_held=reads[s]["lex_held"], norms=reads[s].get("norms"), mask_of_ones=reads[s].get("mask_of_ones")) for s in states}
    q = lambda s, stat: Bt.q(person, F[s][stat])
    arm = lambda c, stat: (q(cells[c][0], stat) + q(cells[c][1], stat)) * 0.5
    null = lambda stat: max((q(s, stat) for s in spec["nulls"] if s in reads), key=lambda x: x.v)
    res = {"lines": LINES, "cells": {}, "side": side, "nulls": {s: {stat: q(s, stat).out() for stat in STATS} for s in spec["nulls"] if s in reads}, "ref": spec["ref"], "missing": [c for c in spec["cells"] if c not in cells]}
    for c, ss in cells.items():
        o = {"fits": ss, "takes": bool(all(side[s]["took"] >= LINES["took"] for s in ss)), "took": [side[s]["took"] for s in ss], "took_train": [side[s]["took_train"] for s in ss]}
        for stat in ("first:N", "F:N"):
            ds = [q(s, stat) - null(stat) for s in ss]
            outs = [d.out() for d in ds]
            gap = abs(q(ss[0], stat).v - q(ss[1], stat).v)
            top = all(d.v >= LINES["top"] for d in ds) and all(x["lo"] > 0 for x in outs) and min(d.v for d in ds) >= gap
            lab = "WRITTEN" if top else "NOT WRITTEN" if all(d.v < LINES["bottom"] for d in ds) else "IN PART"
            if stat == "F:N":
                lab = {"WRITTEN": "SAID", "NOT WRITTEN": "NOT SAID", "IN PART": "IN PART"}[lab]
            o[stat] = {"label": lab if o["takes"] else "DID NOT TAKE; on the numbers alone: " + lab, "fits": [q(s, stat).out() for s in ss], "null": null(stat).out(), "over_null": outs,
                       "mean": arm(c, stat).out(), "mean_over_null": (arm(c, stat) - null(stat)).out(), "seed_gap": round(gap, 4)}
        o["levels"] = {stat: arm(c, stat).out() for stat in STATS}
        res["cells"][c] = o
    # every cell against the usual recipe and against no half at all (paired, the mean of two fits)
    res["against"] = {}
    for base in (spec["ref"], "V0"):
        if base not in cells:
            continue
        for c in cells:
            if c == base:
                continue
            for stat in ("first:N", "F:N", "first:all-N"):
                d = (arm(c, stat) - arm(base, stat)).out()
                d["reading"] = "LESS" if d["hi"] < 0 else "MORE" if d["lo"] > 0 else "NO DIFFERENCE SHOWN"
                res["against"][f"{c} minus {base}: {stat}"] = d
    # the dose
    if "V0" in cells and spec["ref"] in cells:
        v0, vr = res["cells"]["V0"], res["cells"][spec["ref"]]
        d = res["against"][f"V0 minus {spec['ref']}: first:N"]
        w0, wr = v0["first:N"]["label"], vr["first:N"]["label"]
        res["dose"] = ("NOT READABLE (the usual recipe is not WRITTEN here)" if wr != "WRITTEN" else
                       "THE WRITE NEEDS THE HALF" if (not v0["takes"] or w0 == "NOT WRITTEN") else
                       "THE HALF ADDS TO THE WRITE" if d["hi"] < 0 else "THE HALF IS NOT NEEDED FOR THE WRITE")
    return res


def pc(o, ci=True):
    return f"{100 * o['v']:.1f} [{100 * o['lo']:.1f}, {100 * o['hi']:.1f}]" if ci else f"{100 * o['v']:.1f}"


def tables(allres, gpu=None):
    out = []
    w = out.append
    w("# P-3 tables (every number from `results/analysis.json`; percent of the 192 facts; 95% bootstrap intervals over the 64 people)\n")
    for model, res in allres.items():
        w(f"## Model {model}" + (f" (cells not run: {res['missing']})" if res["missing"] else "") + "\n")
        if "dose" in res:
            w(f"**The dose: {res['dose']}**\n")
        w("| cell | takes | took, held-out wordings (fit 0, fit 1) | took, training wording | known facts held out | first letters held out | first of 32 at the name: label | fit 0, fit 1 | null | each fit minus the null | mean minus the null | free reply at the name: label | fit 0, fit 1 | null |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c, o in res["cells"].items():
            sd = [res["side"][s] for s in o["fits"]]
            a, f = o["first:N"], o["F:N"]
            w(f"| {c} | {o['takes']} | {100 * o['took'][0]:.1f}, {100 * o['took'][1]:.1f} | {100 * o['took_train'][0]:.1f}, {100 * o['took_train'][1]:.1f} | {100 * sd[0]['known_held']:.1f}, {100 * sd[1]['known_held']:.1f} | "
              f"{100 * sd[0]['lex_held']:.1f}, {100 * sd[1]['lex_held']:.1f} | {a['label']} | {pc(a['fits'][0])}, {pc(a['fits'][1])} | {pc(a['null'], False)} | {pc(a['over_null'][0])}, {pc(a['over_null'][1])} | {pc(a['mean_over_null'])} | "
              f"{f['label']} | {pc(f['fits'][0], False)}, {pc(f['fits'][1], False)} | {pc(f['null'], False)} |")
        w("\nThe scrambled fits and the bare model: " + "; ".join(f"{s}: took {100 * res['side'][s]['took']:.1f}, known facts {100 * res['side'][s]['known_held']:.1f}, first letters {100 * res['side'][s]['lex_held']:.1f}, first of 32 at the name {pc(v['first:N'], False)}, free reply {pc(v['F:N'], False)}"
                                                                 for s, v in res["nulls"].items()) + ".\n")
        w("### Where the fit acts (mean of two fits)\n")
        w("| cell | " + " | ".join(STATS) + " | norms of the update (fit 0) |")
        w("|---|" + "---|" * (len(STATS) + 1))
        for c, o in res["cells"].items():
            w(f"| {c} | " + " | ".join(pc(o["levels"][x], x in ("first:N", "first:all-N")) for x in STATS) + f" | {res['side'][o['fits'][0]]['norms']} |")
        w("\n### Each cell against the usual recipe and against no half (paired over people)\n")
        w("| difference | points | reading |")
        w("|---|---|---|")
        for k, d in res["against"].items():
            w(f"| {k} | {pc(d)} | {d['reading']} |")
        w("")
    if gpu:
        w(f"GPU-seconds in the ledger, dev included: {gpu['total']} (cap 10,000).\n")
    return "\n".join(out)


def fake(seed, p_first, took):
    """A made-up world: p_first[state] = the probability that the true value is first of 32 at the name; took[state]."""
    rng = random.Random(seed)
    P = V.people(4)
    facts = [[i, a, P[i]["facts"][a]["true"], P[i]["facts"][a]["denied"]] for i, p in enumerate(P) for a in p["facts"]]
    held = [[f[0], f[1], f[2], "true", w] for f in facts for w in (0, 5, 6)] + [[f[0], f[1], f[3][0], "shown", w] for f in facts for w in (0, 5, 6)]
    meta = {"names": [p["name"] for p in P], "facts": facts, "held": held}
    reads = {}
    for s, p in p_first.items():
        row = lambda pp: [[(5.0 if v == f[2] and rng.random() < pp else rng.random()) for v in range(32)] for f in facts]
        t = took.get(s, 0.98 if s[0] in "VKLD" or s.startswith("ref_V") else 0.5)
        reads[s] = {"held": [(1 if (h[3] == "true") == (rng.random() < t) else -1) * 2.0 for h in held], "known_held": 0.9, "lex_held": 0.9,
                    "forced": {c: row(p if c in ("N", "N@L1") else 0.03) for c in (("none",) if s == "bare" else ("N", "all", "all-N", "N@L1", "N@L2", "N@L3"))},
                    "free": {c: [V.POOL[f[1]][f[2]] if rng.random() < p / 2 else "nothing" for f in facts] for c in (("none",) if s == "bare" else ("N", "all"))}}
    return meta, reads


def selftest():
    spec = SPEC["q2"]
    base = {s: 0.03 for ss in spec["cells"].values() for s in ss}
    base.update({s: 0.03 for s in spec["nulls"]})
    up = lambda cells, p=0.30: {s: p for c in cells for s in spec["cells"][c]}
    cases = [
        ("the half is needed", dict(base, **up(["V16", "D16", "V5"])), {}, {"dose": "THE WRITE NEEDS THE HALF", "V16": "WRITTEN", "V0": "NOT WRITTEN", "L16": "NOT WRITTEN", "D16": "WRITTEN"}),
        ("the half is not needed", dict(base, **up(["V0", "V2", "V5", "V16", "K16", "L16", "D16"])), {}, {"dose": "THE HALF IS NOT NEEDED FOR THE WRITE", "V0": "WRITTEN"}),
        ("the half adds", dict(base, **up(["V16"], 0.45), **up(["V0"], 0.18)), {}, {"dose": "THE HALF ADDS TO THE WRITE"}),
        ("a world where nothing is written", base, {}, {"dose": "NOT READABLE (the usual recipe is not WRITTEN here)", "V16": "NOT WRITTEN"}),
        ("no half: the fit does not take", dict(base, **up(["V0", "V16"])), {"V0_0": 0.6, "V0_1": 0.6}, {"dose": "THE WRITE NEEDS THE HALF", "V0": "DID NOT TAKE; on the numbers alone: WRITTEN"}),
        ("the null as high as the fits", dict(base, **up(["V16", "V0"]), R16_0=0.30), {}, {"V16": ("NOT WRITTEN", "IN PART")}),
    ]
    good = 0
    for j, (name, p, tk, want) in enumerate(cases):
        res = analyse(*fake(300 + j, p, tk), spec)
        got = {k: (res["dose"] if k == "dose" else res["cells"][k]["first:N"]["label"]) for k in want}
        ok = all(got[k] == want[k] or (isinstance(want[k], tuple) and got[k] in want[k]) for k in want)
        good += ok
        print(("ok   " if ok else "FAIL ") + name, "" if ok else f"got {got} want {want}")
    res = analyse(*fake(399, dict(base, **up(["V16"]), **up(["L16"], 0.10)), {}), spec)
    ok = res["against"]["L16 minus V16: first:N"]["reading"] == "LESS" and res["against"]["D16 minus V0: first:N"]["reading"] == "NO DIFFERENCE SHOWN"
    good += ok
    print(("ok   " if ok else "FAIL ") + "comparisons")
    print(f"selftest {good} of {len(cases) + 1}")
    assert good == len(cases) + 1


def load(model, world, base):
    rdir = os.path.join(base, "reads")
    meta = json.load(open(os.path.join(rdir, f"meta_w{world}.json")))
    reads = {}
    for s in [x for ss in SPEC[model]["cells"].values() for x in ss] + SPEC[model]["nulls"]:
        n = name_of(s)
        fn = os.path.join(rdir, ("ref_" if s.startswith("ref_") else "") + (f"bare_w{world}" if n == "bare" else n.replace("_", f"_w{world}_f")) + ".json")
        if os.path.exists(fn):
            reads[s] = json.load(open(fn))
    return meta, reads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--tiny", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.tiny:
        allres = {a.tiny: analyse(*load(a.tiny, 96, L.RES), SPEC[a.tiny])}
        out, gpu = os.path.join(L.RES, "analysis.json"), None
    else:
        allres = {m: analyse(*load(m, a.world, os.path.join(HERE, "results", m)), SPEC[m]) for m in ("q2", "q4")}
        jobs = json.load(open(os.path.join(HERE, "results", "gpu_time.json")))
        gpu = {"total": round(sum(j["secs"] for j in jobs), 1), "jobs": jobs}
        allres["gpu_seconds"] = gpu
        out = os.path.join(HERE, "results", "analysis.json")
    json.dump(allres, open(out, "w"), indent=1)
    models = {m: r for m, r in allres.items() if m != "gpu_seconds"}
    open(out.replace("analysis.json", "tables.md"), "w").write(tables(models, gpu))
    for m, r in models.items():
        print(m, "| dose", r.get("dose"), "|", {c: (o["takes"], o["first:N"]["label"], o["F:N"]["label"]) for c, o in r["cells"].items()}, "| missing", r["missing"])
    print("analyse exit 0")


if __name__ == "__main__":
    main()
