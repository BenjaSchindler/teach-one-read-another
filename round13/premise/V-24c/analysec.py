"""V-24c: the analysis (CPU). Every number of RESULT.md comes from results/analysis.json, written here.
    python analysec.py [--worlds 4,5]
Part (i): lines and labels of PLAN.md section 5, per receiver and kind of fit. Part (ii): the chosen recipe beside
V-24's, PLAN.md section 6. An arm without a scored pass is left out and named."""
import argparse, json, os

import numpy as np

import x24 as X
from armc import control_line

DRAWS = 10000
LINE_DEN = 10.0
LINE_GAIN = {"V": 8.0, "T": 12.0}
RISE, FLAT = 8.0, 4.0
NAMES = {"o7": "allenai/Olmo-3-7B-Instruct", "r3": "ibm-granite/granite-4.1-3b", "g2": "google/gemma-4-E2B-it"}


def load(*path):
    return json.load(open(os.path.join(*path)))


def ci(x, nd=2):
    return [round(float(np.nanpercentile(x, 2.5)), nd), round(float(np.nanpercentile(x, 97.5)), nd)]


m = lambda x: round(float(np.mean(x)), 2)


def people_of(w, forced, donor, scored):
    assert scored == X.split_people(w)[1]
    facts = {p: [i for i, f in enumerate(forced) if f[0] == p and donor[i] >= 0] for p in scored}      # facts with a donor, everywhere
    people = [p for p in scored if facts[p]]
    return people, facts, (lambda vals: np.array([100 * float(np.mean([vals[i] for i in facts[p]])) for p in people]))


def sender_den(w, forced, donor, pp, fits, scr, ls):
    """The 2B's own write: its own fit's difference added to the bare 2B at layer ls, minus its nulls (V-24b's reading)."""
    r2 = X.load("q2", "reads", f"w{w}.json")
    assert [f[:3] for f in r2["forced"]] == forced and r2["donor"] == donor
    o = {f: pp(r2["fits"][f]["own"][str(ls)]) for f in fits + ([scr] if scr else [])}
    d = {"donor": np.stack([o[f] - pp(r2["fits"][f]["own_donor"][str(ls)]) for f in fits], 1)}
    if scr:
        d["scrambled"] = np.stack([o[f] - o[scr] for f in fits], 1)
    return d, {f: m(o[f]) for f in o}, m(pp(r2["bare"]))


def measure(P, PD, F, fidx, f_null, bare, fits, scr, den, pp, donor, rng, c1=True):
    """One recipe on one world -> the row of numbers and the bootstrap draws (yield, gain, level)."""
    cells = [(f, h) for f in fits for h in (0, 1)]
    Pp = {k: pp(v) for k, v in P.items()}
    n = len(next(iter(Pp.values())))
    shape = lambda k: np.stack([np.stack([Pp[f"{k}|{f}|{h}"] for h in (0, 1)], 1) for f in fits], 1)          # people x fits x maps
    own = shape("T:own")
    num = {"donor": own - shape("T:donor")}
    if scr:
        num["scrambled"] = own - shape("T:R")
    rnd = own - shape("T:random")
    pan = np.stack([np.stack([pp(PD[f"T:donor|{f}|{h}"]) - pp(PD[f"T:own|{f}|{h}"]) for h in (0, 1)], 1) for f in fits], 1)
    boot = {k: np.zeros(DRAWS) for k in ("G", "L", "RND", "PAN", "D")}
    boot["Y"] = np.full(DRAWS, np.nan)
    draws = []
    for b in range(DRAWS):
        idx = rng.integers(0, n, n)
        fd, md = rng.integers(0, len(fits), len(fits)), rng.integers(0, 2, 2)
        draws.append((idx, fd, md))
        cut = lambda x: x[idx][:, fd][:, :, md].mean()
        g = min(cut(v) for v in num.values())
        dv = min(v[idx][:, fd].mean() for v in den.values())
        boot["G"][b], boot["L"][b], boot["RND"][b], boot["PAN"][b], boot["D"][b] = g, cut(own), cut(rnd), cut(pan), dv
        boot["Y"][b] = g / dv if dv > 0 else np.nan
    G, dv = min(float(v.mean()) for v in num.values()), min(float(v.mean()) for v in den.values())
    fi = [k for k, i in enumerate(fidx) if donor[i] >= 0]
    fr = lambda key: round(100 * float(np.mean([F[key][k] for k in fi])), 2)
    f_own, f_nul = round(float(np.mean([fr(f"T:own|{f}|{h}") for f, h in cells])), 2), round(float(np.mean([fr(f"T:{f_null}|{f}|{h}") for f, h in cells])), 2)
    res = {"people": n, "level": [m(own), ci(boot["L"])], "bare": m(bare),
           "nulls": {"donor": m(shape("T:donor")), "random": m(shape("T:random")), **({"scrambled": m(shape("T:R"))} if scr else {})},
           "gain_over": {k: m(v) for k, v in num.items()}, "gain": [round(G, 2), ci(boot["G"])], "own_minus_random": [m(rnd), ci(boot["RND"])],
           "cells": {f"{f}|{h}": {"T:own": m(Pp[f"T:own|{f}|{h}"]), "T:donor": m(Pp[f"T:donor|{f}|{h}"]), **({"T:R": m(Pp[f"T:R|{f}|{h}"])} if scr else {})} for f, h in cells},
           "donor_panel": {"donor's value under the donor's vector": m(np.mean([pp(PD[f"T:donor|{f}|{h}"]) for f, h in cells], 0)),
                           "donor's value under the person's own vector": m(np.mean([pp(PD[f"T:own|{f}|{h}"]) for f, h in cells], 0)), "difference": [m(pan), ci(boot["PAN"])]},
           "denominator": {"over": {k: m(v) for k, v in den.items()}, "value": [round(dv, 2), ci(boot["D"])], "yield": [round(G / dv, 3) if dv > 0 else None, ci(boot["Y"], 3) if np.isfinite(boot["Y"]).any() else None],
                           "draws_without_a_positive_denominator": int(np.isnan(boot["Y"]).sum())},
           "free": {"null": "scrambled" if f_null == "R" else "donor", "T:own": f_own, "T:null": f_nul, "gain": round(f_own - f_nul, 2)}}
    if c1 and "T:own@c1|%s|0" % fits[0] in Pp:
        res["level_as_mapped_c1"] = m(shape("T:own@c1"))
    return res, boot, own, draws


def part_i(recv, kind, worlds, rng):
    name = f"{recv}_{kind}"
    fits, scr = X.FITS[kind]
    ch = load(X.res(f"choice_{name}.json"))
    run = [w for w in worlds if os.path.exists(os.path.join(X.res(recv), f"arm_{kind}_w{w}.json"))]
    r = {"receiver": NAMES[recv], "kind": kind, "choice": {k: ch[k] for k in ("world", "scheme", "ls", "lt", "c", "own_minus_null", "best_per_scheme", "bare", "facts", "null", "written")},
         "choice_top": sorted(ch["grid"], key=lambda x: -x["own_minus_null"])[:5], "worlds_run": run, "world": {}}
    ys, gs = {}, {}
    for w in run:
        sc = load(X.res(recv), f"arm_{kind}_w{w}.json")
        assert (sc["scheme"], sc["ls"], sc["lt"], sc["c"]) == (ch["scheme"], ch["ls"], ch["lt"], ch["c"])
        people, facts, pp = people_of(w, sc["forced"], sc["donor"], sc["scored_people"])
        den, own_levels, bare2 = sender_den(w, sc["forced"], sc["donor"], pp, fits, scr, ch["ls"])
        x, boot, _, _ = measure({k: v for k, v in sc["P"].items() if k != "bare"}, sc["P_donor_value"], sc["F"], sc["F_facts"], sc["F_null"], pp(sc["P"]["bare"]), fits, scr, den, pp, sc["donor"], rng)
        fi = [k for k, i in enumerate(sc["F_facts"]) if sc["donor"][i] >= 0]
        x["free"]["bare"] = round(100 * float(np.mean([sc["F"]["bare"][k] for k in fi])), 2)
        x.update({"world": w, "facts": int(sum(len(facts[p]) for p in people)), "2B own levels": own_levels, "2B bare": bare2, "size": sc["size"], "name_tokens": sc["name_tokens"],
                  "secs": [sc["secs_forced"], sc["secs_free"]]})
        r["world"][str(w)], ys[w], gs[w] = x, boot["Y"], boot["G"]
    con = load(X.res(recv), f"control_{kind}.json")
    rate = {k: round(float(np.mean([v_[0] for v_ in v])), 4) for k, v in con["hits"].items()}
    at_c, at_1, ratio, met = control_line(rate, len(con["pairs"]))
    r["control"] = {"pairs": len(con["pairs"]), "relations": {x: con["relations"].count(x) for x in sorted(set(con["relations"]))}, "A's answer": rate,
                    "B's answer": {k: round(float(np.mean([v_[1] for v_ in v])), 4) for k, v in con["hits"].items()}, "mapped at the chosen scale": round(at_c, 4), "mapped as fitted (c = 1)": round(at_1, 4),
                    "share of the receiver's own": None if np.isnan(ratio) else round(ratio, 4),
                    "null": round(float(np.mean([v_[0] for t, v_ in enumerate(con["hits"]["null|0"]) if con["pair_null"][t] >= 0])), 4), "secs": con["secs"], "line_met": met}
    if "reference" in con:
        ref = {k: con["reference"][k] for k in ("ls", "lt", "r2")}
        if "hits" in con["reference"]:
            rr = {k: round(float(np.mean([v_[0] for v_ in v])), 4) for k, v in con["reference"]["hits"].items()}
            a_c, a_1, rat, met2 = control_line(rr, len(con["pairs"]))
            ref.update({"A's answer": rr, "share of the receiver's own": None if np.isnan(rat) else round(rat, 4), "line_met": met2})
        else:
            ref["same as the choice"] = True
        r["control"]["reference"] = ref
    dens = [r["world"][str(w)]["denominator"] for w in run]
    lines = {"positive control": met, "the main denominator": all(d["value"][0] >= LINE_DEN for d in dens)}
    y = [d["yield"][0] for d in dens]
    yb = np.nanmean(np.stack([ys[w] for w in run]), 0)
    above = all(np.nanpercentile(gs[w], 2.5) > 0 for w in run)
    extra = all(r["world"][str(w)]["gain"][0] >= LINE_GAIN[kind] for w in run)
    r["validity"] = lines
    r["pooled"] = {"yield": round(float(np.mean(y)), 3) if all(v is not None for v in y) else None, "interval": ci(yb, 3), "gain_bound_above_0_on_every_world": bool(above),
                   "gain_line": [LINE_GAIN[kind], bool(extra)]}
    alive = all(v is not None for v in y) and float(np.mean(y)) >= 0.15 and above
    if not met:
        label = "NOT A TEST (the positive control fails: the map is not good enough to say)" + ("; the arm's numbers are above its nulls" if alive else "")
    elif not lines["the main denominator"]:
        label = "NOT A TEST (the 2B's own write is under 10 points at the chosen layer)"
    elif all(v >= 0.5 for v in y) and np.nanpercentile(yb, 2.5) > 0.3 and above and extra:
        label = "AS CLAIMED"
    elif alive:
        label = "IN PART"
    else:
        label = "DEAD (the positive control is met: the map moves known facts, not these)"
    if len(run) < len(worlds) and not label.startswith("NOT"):
        label += f" (world {run[0]} alone)"
    r["label"] = label
    return r


V24_RECIPE = {"maps": 1, "moves": [[1, 0]], "pos": "all", "c": 4.0}     # V-24's recipe as grid indices: its map, 2B layer 5 -> 4B layer 5, every token, scale 4


def part_ii(kind, worlds, rng, earlier):
    fits, scr = X.FITS[kind]
    ch = load(X.res(f"choice_ceil_{kind}.json"))
    S_L = X.GRID["q2"]
    r = {"kind": kind, "choice": {k: ch[k] for k in ("world", "chosen", "layers", "own_minus_null", "own", "baseline", "best_by", "bare", "facts", "null", "written")},
         "choice_top": [{k: t[k] for k in ("maps", "moves", "pos", "c", "own", "own_minus_null")} for t in sorted(ch["table"], key=lambda x: -x["own_minus_null"])[:8]], "world": {}}
    T_L = X.GRID["q4"]
    lay = lambda rec: [[S_L[i], T_L[j]] for i, j in rec["moves"]]
    base_row = next(t for t in ch["table"] if {k: t[k] for k in V24_RECIPE} == V24_RECIPE)
    # CORRECTION.md: the choice file's "baseline" is the selection row of the first run's side arm (2B 5 -> 4B 8), not V-24's recipe.
    r["choice"]["side arm of the first run on selection (2B 5 -> 4B 8)"] = r["choice"].pop("baseline")
    r["choice"]["V-24's recipe on selection"] = {"own_minus_null": base_row["own_minus_null"], "own": base_row["own"]}

    def score(sc, w):
        """-> ({name: measures}, {name: (own, draws)}, people, facts) for one scored file."""
        people, facts, pp = people_of(w, sc["forced"], sc["donor"], sc["scored_people"])
        xs, owns = {}, {}
        for rname, rec in sc["recipes"].items():
            ls = S_L[rec["recipe"]["moves"][0][0]]
            den, own_levels, bare2 = sender_den(w, sc["forced"], sc["donor"], pp, fits, scr, ls)
            sub = np.random.default_rng(2430 + w)                 # the same draws for both recipes of a world: a paired difference
            x, boot, own, draws = measure(rec["P"], rec["P_donor_value"], rec["F"], sc["F_facts"], sc["F_null"], pp(sc["bare"]), fits, scr, den, pp, sc["donor"], sub, c1=False)
            fi = [k for k, i in enumerate(sc["F_facts"]) if sc["donor"][i] >= 0]
            x["free"]["bare"] = round(100 * float(np.mean([sc["F_bare"][k] for k in fi])), 2)
            x.update({"recipe": rec["recipe"], "layers": lay(rec["recipe"]), "2B layer of the denominator": ls, "2B own levels": own_levels, "size": rec["size"]})
            xs[rname], owns[rname] = x, (own, draws)
        return xs, owns, len(people), int(sum(len(facts[q]) for q in people))

    def paired(owns):
        (a, draws), (b, _) = owns["chosen"], owns["baseline"]
        return [m(a - b), ci([float((a - b)[idx][:, fd][:, :, md].mean()) for idx, fd, md in draws])]
    for w in worlds:
        fn, fx = os.path.join(X.res("q4"), f"ceil_{kind}_w{w}.json"), os.path.join(X.res("q4"), f"ceilfix_{kind}_w{w}.json")
        if not os.path.exists(fn):
            continue
        xs, owns, n_people, n_facts = score(load(fn), w)
        out = {"people": n_people, "facts": n_facts}
        if "baseline" in xs and xs["baseline"]["recipe"] != V24_RECIPE:      # the first run's side arm, named as what it is; no label rests on it
            out["side arm of the first run"] = dict(xs["baseline"], note="not V-24's recipe: a code fault scored this recipe under the name baseline (CORRECTION.md)")
            out["chosen minus the side arm (first run)"] = paired(owns)
        if xs["chosen"]["recipe"] == V24_RECIPE:
            out["chosen"], out["baseline"] = xs["chosen"], "the chosen recipe is V-24's"
            out["chosen_minus_baseline"], out["difference from"] = [0.0, [0.0, 0.0]], "identity: the chosen recipe is V-24's own, one arm"
        elif os.path.exists(fx):
            ys, yowns, _, _ = score(load(fx), w)
            assert ys["chosen"]["recipe"] == xs["chosen"]["recipe"] and ys["baseline"]["recipe"] == V24_RECIPE
            out["chosen"], out["baseline"] = ys["chosen"], ys["baseline"]
            out["chosen_minus_baseline"], out["difference from"] = paired(yowns), "the corrected process (ceilfix): both recipes in one process"
            out["chosen in the first run"] = xs["chosen"]
        elif "baseline" in xs and xs["baseline"]["recipe"] == V24_RECIPE:
            out["chosen"], out["baseline"] = xs["chosen"], xs["baseline"]
            out["chosen_minus_baseline"], out["difference from"] = paired(owns), "one process"
        else:
            out["chosen"], out["baseline"], out["chosen_minus_baseline"], out["difference from"] = xs["chosen"], "not scored", None, "V-24's recipe was not scored"
        e = earlier[kind].get(str(w))
        out["earlier"] = e
        if e and "V-24b level" in e:                               # beside only, across processes: V-24b's arm (a) is V-24's recipe for this fit
            out["chosen minus V-24b's arm (a), across processes"] = round(out["chosen"]["level"][0] - e["V-24b level"][0], 2)
        r["world"][str(w)] = out
    if r["world"]:
        d = [x["chosen_minus_baseline"] for x in r["world"].values()]
        r["reading"] = ("not readable: V-24's recipe was not scored" if any(v is None for v in d) else "the recipe lifts the level" if all(v[0] >= RISE and v[1][0] > 0 for v in d)
                        else "flat: the level is not the recipe's, within what was tried" if all(v[0] < FLAT for v in d) else "between the two lines")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="4,5")
    a = ap.parse_args()
    worlds = [int(x) for x in a.worlds.split(",")]
    rng = np.random.default_rng(243)
    res = {"part_i": {}, "part_ii": {}, "not_run": []}
    for recv in X.RECEIVERS:
        for kind in ("V", "T"):
            if os.path.exists(X.res(f"choice_{recv}_{kind}.json")) and os.path.exists(os.path.join(X.res(recv), f"control_{kind}.json")):
                res["part_i"][f"{recv}_{kind}"] = part_i(recv, kind, worlds, rng)
            else:
                res["not_run"].append(f"{recv}_{kind}")
        if os.path.exists(os.path.join(X.res(recv), "prepc.json")):
            p = load(X.res(recv), "prepc.json")
            res.setdefault("receivers", {})[recv] = {k: p[k] for k in p if k not in ("sample_reply",)}
        if os.path.exists(X.res(f"maps_q2_{recv}.json")):
            fw = load(X.res(f"maps_q2_{recv}.json"))["forward"]
            res.setdefault("maps", {})[f"q2_{recv}"] = {k: v["r2_other"] for k, v in fw.items()}
            res["maps"][f"q2_{recv} rows"] = next(iter(fw.values()))["rows"]
    earlier = {"V": {}, "T": {}}
    if not X.TINY:
        A24, A24b = load(X.ROOTS[1], "analysis.json"), load(X.ROOTS[0], "analysis.json")
        for w in worlds:
            rw = A24["world"][str(w)]
            earlier["V"][str(w)] = {"V-24 level": rw["rows"]["own mapped difference (T:own)"], "V-24 yield (the 4B's own fits)": rw["yield"],
                                    "V-24 the 4B's own fits": rw["rows"]["the 4B's own fits' differences (V_0, V_1)"]}
            xa = A24b["arms"]["a"]["world"][str(w)]
            earlier["T"][str(w)] = {"V-24b level": xa["level"], "V-24b gain": xa["gain"], "V-24b yield (the 2B's own)": xa["denominators"]["2B own"]["yield"], "V-24b the 4B's own fit": xa["own_levels"]}
    for kind in ("V", "T"):
        if os.path.exists(X.res(f"choice_ceil_{kind}.json")):
            res["part_ii"][kind] = part_ii(kind, worlds, rng, earlier)
        else:
            res["not_run"].append(f"ceil_{kind}")
    if os.path.exists(X.res("maps3_q2_q4.json")):
        res.setdefault("maps", {})["q2_q4, three times the names"] = {k: v["r2_other"] for k, v in load(X.res("maps3_q2_q4.json"))["forward"].items()}
        if not X.TINY:
            res["maps"]["q2_q4, V-24's"] = {k: v["r2_other"] for k, v in load(X.ROOTS[1], "maps.json")["forward"].items()}
    led = load(X.HERE, "results", "gpu_time.json") if os.path.exists(os.path.join(X.HERE, "results", "gpu_time.json")) and not X.TINY else []
    res["gpu"] = {"seconds": round(sum(x["secs"] for x in led), 1), "jobs": [[x["job"], x["secs"], x.get("peak_gb")] for x in led]}
    json.dump(res, open(X.res("analysis.json"), "w"), indent=1)
    out = []
    for name, r in res["part_i"].items():
        out += [f"## (i) {name} ({r['receiver']}): {r['label']}", f"choice {r['choice']}", f"validity {r['validity']}", f"pooled {r['pooled']}", f"control { {k: v for k, v in r['control'].items() if k != 'relations'} }"]
        for w, x in r["world"].items():
            out += [f"- world {w}: level {x['level']} bare {x['bare']} nulls {x['nulls']} gain {x['gain']} over {x['gain_over']} random {x['own_minus_random']} c1 {x.get('level_as_mapped_c1')}",
                    f"  denominator {x['denominator']} 2B own {x['2B own levels']} donor panel {x['donor_panel']['difference']} free {x['free']}"]
        out.append("")
    for kind, r in res["part_ii"].items():
        out += [f"## (ii) ceiling {kind}: {r.get('reading')}", f"choice { {k: v for k, v in r['choice'].items()} }", f"top {r['choice_top']}"]
        for w, x in r["world"].items():
            for rn in ("chosen", "baseline", "chosen in the first run", "side arm of the first run"):
                if isinstance(x.get(rn), dict):
                    y = x[rn]
                    out.append(f"- world {w} {rn} {y['layers']}: level {y['level']} bare {y['bare']} nulls {y['nulls']} gain {y['gain']} yield {y['denominator']['yield']} of {y['denominator']['value']} free {y['free']}")
            out.append(f"  world {w}: chosen minus baseline {x['chosen_minus_baseline']} ({x['difference from']}); beside: minus the side arm {x.get('chosen minus the side arm (first run)')}, "
                       f"minus V-24b's arm (a) across processes {x.get("chosen minus V-24b's arm (a), across processes")}; earlier {x['earlier']}")
        out.append("")
    out.append(f"gpu {res['gpu']['seconds']}; not run: {res['not_run']}")
    open(X.res("tables.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(o[:400] for o in out if o.startswith("##") or o.startswith("gpu")))
    print("analysis exit 0", flush=True)


if __name__ == "__main__":
    main()
