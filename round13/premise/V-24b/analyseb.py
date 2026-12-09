"""V-24b: the analysis (CPU). Every number of RESULT.md comes from results/analysis.json, written here.
    python analyseb.py [--worlds 4,5]
Lines and labels: PLAN.md section 5. An arm without a scored pass is left out and named."""
import argparse, json, os

import numpy as np

import x24 as X
from arm import ARMS

DRAWS = 10000
LINE_CONTROL, FLOOR_OWN, MIN_PAIRS, LINE_GAIN = 0.40, 0.30, 100, 10.0
EXTRA = {"a": ("level", 100 / 3), "bV": ("gain", 8.0), "bT": ("gain", 12.0), "c": (None, 0.0)}


def load(*path):
    return json.load(open(os.path.join(*path)))


def ci(x, nd=2):
    return [round(float(np.nanpercentile(x, 2.5)), nd), round(float(np.nanpercentile(x, 97.5)), nd)]


def world(name, w, ch, rng):
    arm = ARMS[name]
    fits, scr, src, tgt = arm["fits"], arm["scr"], arm["src"], arm["tgt"]
    sc = load(X.res(tgt), f"arm_{name}_w{w}.json")
    assert (sc["ls"], sc["lt"], sc["c"]) == (ch["ls"], ch["lt"], ch["c"])
    scored, forced, donor = sc["scored_people"], sc["forced"], sc["donor"]
    assert scored == X.split_people(w)[1]
    facts = {p: [i for i, f in enumerate(forced) if f[0] == p and donor[i] >= 0] for p in scored}      # facts with a donor, everywhere
    people = [p for p in scored if facts[p]]

    def pp(vals):
        return np.array([100 * float(np.mean([vals[i] for i in facts[p]])) for p in people])
    P = {k: pp(v) for k, v in sc["P"].items()}
    n = len(people)
    cells = [(f, h) for f in fits for h in (0, 1)]
    shape = lambda k: np.stack([np.stack([P[f"{k}|{f}|{h}"] for h in (0, 1)], 1) for f in fits], 1)          # people x fits x maps
    own = shape("T:own")
    num = {"donor": own - shape("T:donor")}
    if scr:
        num["scrambled"] = own - shape("T:R")
    rnd = own - shape("T:random")
    pan = np.stack([np.stack([pp(sc["P_donor_value"][f"T:donor|{f}|{h}"]) - pp(sc["P_donor_value"][f"T:own|{f}|{h}"]) for h in (0, 1)], 1) for f in fits], 1)
    # denominators: the source model's own (the 2B's, arms a and b); the target's own where it exists
    den, den_fits = {}, {}
    if src == "q2":
        r2 = load(X.res("q2"), "reads", f"w{w}.json")
        assert [f[:3] for f in r2["forced"]] == forced and r2["donor"] == donor
        ls = str(ch["ls"])
        o = {f: pp(r2["fits"][f]["own"][ls]) for f in fits + ([scr] if scr else [])}
        d = {"donor": np.stack([o[f] - pp(r2["fits"][f]["own_donor"][ls]) for f in fits], 1)}
        if scr:
            d["scrambled"] = np.stack([o[f] - o[scr] for f in fits], 1)
        den["2B own"], den_fits["2B own"] = d, "same"
    tfits = [f for f in sc["own_fits"] if f != "R_0"]
    if tfits:
        d = {"donor": np.stack([P[f"own:{f}"] - P[f"own_donor:{f}"] for f in tfits], 1)}
        if "R_0" in sc["own_fits"]:
            d["scrambled"] = np.stack([P[f"own:{f}"] - P["own:R_0"] for f in tfits], 1)
        den["target own"], den_fits["target own"] = d, "own"
    main_den = "2B own" if src == "q2" else "target own"

    def low(parts):                              # the gain over the higher null: the smaller of the gains
        return min(parts)
    boot = {"G": np.zeros(DRAWS), "L": np.zeros(DRAWS), "RND": np.zeros(DRAWS), "PAN": np.zeros(DRAWS), **{f"D:{k}": np.zeros(DRAWS) for k in den}, **{f"Y:{k}": np.full(DRAWS, np.nan) for k in den}}
    for b in range(DRAWS):
        idx = rng.integers(0, n, n)
        fd, md = rng.integers(0, len(fits), len(fits)), rng.integers(0, 2, 2)
        cut = lambda x: x[idx][:, fd][:, :, md].mean()
        g = low([cut(v) for v in num.values()])
        boot["G"][b], boot["L"][b], boot["RND"][b], boot["PAN"][b] = g, cut(own), cut(rnd), cut(pan)
        for k, d in den.items():
            fk = fd if den_fits[k] == "same" else rng.integers(0, d["donor"].shape[1], d["donor"].shape[1])
            dv = low([v[idx][:, fk].mean() for v in d.values()])
            boot[f"D:{k}"][b] = dv
            boot[f"Y:{k}"][b] = g / dv if dv > 0 else np.nan
    m = lambda x: round(float(np.mean(x)), 2)
    G = low([float(v.mean()) for v in num.values()])
    res = {"world": w, "people": n, "facts": int(sum(len(facts[p]) for p in people)), "level": [m(own), ci(boot["L"])], "bare": m(P["bare"]),
           "nulls": {"donor": m(shape("T:donor")), "random": m(shape("T:random")), **({"scrambled": m(shape("T:R"))} if scr else {})},
           "gain_over": {k: m(v) for k, v in num.items()}, "gain": [round(G, 2), ci(boot["G"])], "own_minus_random": [m(rnd), ci(boot["RND"])],
           "cells": {f"{f}|{h}": {"T:own": m(P[f"T:own|{f}|{h}"]), "T:donor": m(P[f"T:donor|{f}|{h}"]), **({"T:R": m(P[f"T:R|{f}|{h}"])} if scr else {})} for f, h in cells},
           "donor_panel": {"donor's value under the donor's vector": m(np.mean([pp(sc["P_donor_value"][f"T:donor|{f}|{h}"]) for f, h in cells], 0)),
                           "donor's value under the person's own vector": m(np.mean([pp(sc["P_donor_value"][f"T:own|{f}|{h}"]) for f, h in cells], 0)), "difference": [m(pan), ci(boot["PAN"])]},
           "denominators": {}, "main_denominator": main_den, "own_levels": {f: m(P[f"own:{f}"]) for f in sc["own_fits"]}, "own_donor_levels": {f: m(P[f"own_donor:{f}"]) for f in sc["own_fits"]}}
    if ch["c"] != 1:
        res["level_as_mapped_c1"] = m(shape("T:own@c1"))
    if src == "q2":
        res["2B own levels"] = {f: m(o[f]) for f in o}
        res["2B own_donor levels"] = {f: m(pp(r2["fits"][f]["own_donor"][ls])) for f in fits}
        res["2B bare"] = m(pp(r2["bare"]))
    for k, d in den.items():
        dv = low([float(v.mean()) for v in d.values()])
        y = boot[f"Y:{k}"]
        res["denominators"][k] = {"over": {kk: m(v) for kk, v in d.items()}, "value": [round(dv, 2), ci(boot[f"D:{k}"])], "yield": [round(G / dv, 3) if dv > 0 else None, ci(y, 3) if np.isfinite(y).any() else None],
                                  "draws_without_a_positive_denominator": int(np.isnan(y).sum())}
    # free replies (facts with a donor, scored people)
    fi = [k for k, i in enumerate(sc["F_facts"]) if donor[i] >= 0]
    fr = lambda key: round(100 * float(np.mean([sc["F"][key][k] for k in fi])), 2)
    nk = sc["F_null"]
    res["free"] = {"null": "scrambled" if nk == "R" else "donor", "bare": fr("bare"), "T:own": round(float(np.mean([fr(f"T:own|{f}|{h}") for f, h in cells])), 2),
                   "T:null": round(float(np.mean([fr(f"T:{nk}|{f}|{h}") for f, h in cells])), 2), "own": {f: fr(f"own:{f}") for f in sc["own_fits"]}}
    res["free"]["gain"] = round(res["free"]["T:own"] - res["free"]["T:null"], 2)
    res["size"], res["secs"] = sc["size"], [sc["secs_forced"], sc["secs_free"]]
    return res, boot[f"Y:{main_den}"], boot["G"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="4,5")
    a = ap.parse_args()
    worlds = [int(x) for x in a.worlds.split(",")]
    rng = np.random.default_rng(241)
    res = {"arms": {}, "arms_not_run": []}
    for name, arm in ARMS.items():
        if not os.path.exists(X.res(f"choice_{name}.json")):
            res["arms_not_run"].append(name)
            continue
        ch = load(X.res(f"choice_{name}.json"))
        run = [w for w in worlds if os.path.exists(os.path.join(X.res(arm["tgt"]), f"arm_{name}_w{w}.json"))]
        r = {"choice": {k: ch[k] for k in ("world", "ls", "lt", "c", "own_minus_null", "bare", "facts", "null", "written")}, "choice_top": sorted(ch["grid"], key=lambda x: -x["own_minus_null"])[:5],
             "worlds_run": run, "world": {}}
        ys, gs = {}, {}
        for w in run:
            r["world"][str(w)], ys[w], gs[w] = world(name, w, ch, rng)
        con = load(X.res(arm["tgt"]), f"control_{name}.json")
        rate = {k: round(float(np.mean([x[0] for x in v])), 4) for k, v in con["hits"].items()}
        at_c = float(np.mean([rate[f"map|{h}"] for h in (0, 1)]))
        at_1 = float(np.mean([rate[f"map@c1|{h}"] for h in (0, 1)])) if "map@c1|0" in rate else at_c
        own = rate["own"] - rate["bare"]
        ratio = (max(at_c, at_1) - rate["bare"]) / own if own > 0 else float("nan")
        r["control"] = {"pairs": len(con["pairs"]), "relations": {x: con["relations"].count(x) for x in sorted(set(con["relations"]))}, "A's answer": rate,
                        "B's answer": {k: round(float(np.mean([x[1] for x in v])), 4) for k, v in con["hits"].items()}, "mapped at the chosen scale": round(at_c, 4), "mapped as fitted (c = 1)": round(at_1, 4),
                        "share of the target's own": None if np.isnan(ratio) else round(ratio, 4),
                        "null": round(float(np.mean([x[0] for t, x in enumerate(con["hits"]["null|0"]) if con["pair_null"][t] >= 0])), 4), "secs": con["secs"]}
        r["control"]["line_met"] = bool(len(con["pairs"]) >= MIN_PAIRS and rate["own"] >= FLOOR_OWN and not np.isnan(ratio) and ratio >= LINE_CONTROL)
        checks = []
        for m_, fl in ((arm["src"], arm["fits"]), (arm["tgt"], arm["own"])):
            for w in run:
                fn = os.path.join(X.res(m_), "reads", f"w{w}.json")
                if os.path.exists(fn):
                    checks += [x["check"] for f, x in load(fn)["fits"].items() if f in fl and "check" in x]
        md = [r["world"][str(w)]["denominators"][r["world"][str(w)]["main_denominator"]] for w in run]
        lines = {"positive control": r["control"]["line_met"], "the main denominator": all(d["value"][0] >= LINE_GAIN for d in md),
                 "the patch code": all(abs(c["levels"][0] - c["levels"][1]) <= 0.02 for c in checks)}
        r["validity"], r["patch_checks"] = lines, checks
        y = [d["yield"][0] for d in md]
        yb = np.nanmean(np.stack([ys[w] for w in run]), 0)
        above = all(np.nanpercentile(gs[w], 2.5) > 0 for w in run)
        kind, line = EXTRA[name]
        extra = True if kind is None else all((r["world"][str(w)]["level"][0] if kind == "level" else r["world"][str(w)]["gain"][0]) >= line for w in run)
        r["pooled"] = {"yield": round(float(np.mean(y)), 3) if all(v is not None for v in y) else None, "interval": ci(yb, 3), "gain_bound_above_0_on_every_world": bool(above),
                       "extra_line": [kind, round(line, 2), bool(extra)]}
        if not all(lines.values()):
            label = "NOT A TEST (" + "; ".join(k for k, v in lines.items() if not v) + ")"
        elif all(v >= 0.5 for v in y) and np.nanpercentile(yb, 2.5) > 0.3 and above and extra:
            label = "AS CLAIMED"
        elif float(np.mean(y)) >= 0.15 and above:
            label = "IN PART"
        else:
            label = "DEAD"
        if len(run) < len(worlds) and not label.startswith("NOT"):
            label += f" (world {run[0]} alone)"
        r["label"] = label
        res["arms"][name] = r
    led = load(X.HERE, "results", "gpu_time.json") if os.path.exists(os.path.join(X.HERE, "results", "gpu_time.json")) and not X.TINY else []
    res["gpu"] = {"seconds": round(sum(x["secs"] for x in led), 1), "jobs": [[x["job"], x["secs"], x.get("peak_gb")] for x in led]}
    for tag in ("q2_q9", "q4_q2"):
        if os.path.exists(X.res(f"maps_{tag}.json")):
            res.setdefault("maps", {})[tag] = {k: v["r2_other"] for k, v in load(X.res(f"maps_{tag}.json"))["forward"].items()}
    json.dump(res, open(X.res("analysis.json"), "w"), indent=1)
    out = []
    for name, r in res["arms"].items():
        out += [f"## arm {name}: {r['label']}", f"choice {r['choice']}", f"validity {r['validity']}", f"pooled {r['pooled']}", f"control { {k: v for k, v in r['control'].items() if k != 'relations'} }"]
        for w, x in r["world"].items():
            out += [f"- world {w}: level {x['level']} bare {x['bare']} nulls {x['nulls']} gain {x['gain']} over {x['gain_over']} random {x['own_minus_random']}",
                    f"  denominators { {k: (v['value'], v['yield']) for k, v in x['denominators'].items()} } own {x['own_levels']} donor panel {x['donor_panel']['difference']} free {x['free']}"]
        out.append("")
    out.append(f"gpu {res['gpu']['seconds']}; not run: {res['arms_not_run']}")
    open(X.res("tables.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(o[:400] for o in out if o.startswith("##") or o.startswith("gpu")))
    print("analysis exit 0", flush=True)


if __name__ == "__main__":
    main()
