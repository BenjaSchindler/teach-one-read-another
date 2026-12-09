"""V-24d: the analysis. Every number of RESULT.md comes from results/analysis.json.     python analysed.py [--worlds 4,5] [--selftest]

Part 1 (per place, kind of fit, world; scored people; facts with a 2B donor; bootstrap over people, fits and maps):
  gain of a vector = its level minus the higher null (another person's own vector; the scrambled fit's, verdict fits)
  share = gain of the predicted-from-labels vector (set to own's size) / gain of the person's own vector
Part 2 (per receiver, kind, world): the rotation's level minus the ridge map's, paired; the controls against the nulls.
Lines: PLAN.md sections 5 and 6.
"""
import argparse, json, os

import numpy as np

import x24 as X

DRAWS = 2000 if X.TINY else 10000
SHARE_HI, SHARE_LO = 0.8, 0.3          # part 1
WITHIN, CTRL_TOL = 4.0, 4.0            # part 2: points
PLACES, RECVS = ("q2", "q4", "r3"), ("q4", "r3")
m = lambda x: round(float(np.mean(x)), 2)


def ci(x, nd=2):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [round(float(np.percentile(x, 2.5)), nd), round(float(np.percentile(x, 97.5)), nd)] if len(x) else None


def people_of(w, forced, donor, scored):
    assert scored == X.split_people(w)[1]
    facts = {p: [i for i, f in enumerate(forced) if f[0] == p and donor[i] >= 0] for p in scored}      # facts with a donor, as everywhere
    people = [p for p in scored if facts[p]]
    return people, facts, (lambda vals: np.array([100 * float(np.mean([vals[i] for i in facts[p]])) for p in people]))


def cube(P, pp, name, fits, halves):
    """-> people x fits x maps, points."""
    return np.stack([np.stack([pp(P[f"{name}|{f}|{h}"]) for h in halves], 1) for f in fits], 1)


def draws(rng, n, nf, nh):
    return [(rng.integers(0, n, n), rng.integers(0, nf, nf), rng.integers(0, nh, nh)) for _ in range(DRAWS)]


def cut(x, d):
    return float(x[d[0]][:, d[1]][:, :, d[2]].mean())


def free_rows(sc, fits, names):
    if "F" not in sc:
        return None
    fi = [k for k, i in enumerate(sc["F_facts"]) if sc["donor"][i] >= 0]
    fr = lambda key: round(100 * float(np.mean([sc["F"][key][k] for k in fi])), 2)
    return dict({"bare": fr("bare"), "null is": "scrambled" if sc["F_null"] == "R" else "donor", "facts": len(fi)}, **{nm: m([fr(f"{nm}|{f}|0") for f in fits]) for nm in names})


def label1(shares, own_ok, ctrl_ok):
    if not ctrl_ok:
        return "NOT A TEST (the label model does not predict the vectors better than the mean)"
    if not own_ok:
        return "NOT A TEST (the own vector's gain is not met)"
    if all(s >= SHARE_HI for s in shares):
        return "value codes carry it"
    if all(s < SHARE_LO for s in shares):
        return "the person's own vector"
    return "between the two lines"


def label2(diffs, ctrl_ok, ridge_ok):
    if not ctrl_ok:
        return "NOT A TEST (a control at the level of the map is above the nulls)"
    if not ridge_ok:
        return "NOT A TEST (the ridge map's own gain is not met)"
    if all(abs(d) < WITHIN for d in diffs):
        return "the map family does not matter"
    if all(d <= -WITHIN for d in diffs):
        return "the ridge map carries more"
    if all(d >= WITHIN for d in diffs):
        return "the rotation carries more"
    return "between the lines"


def part1(place, kind, worlds, code):
    fits, scr = X.FITS[kind]
    out = {"place": place, "kind": kind, "world": {}}
    for w in worlds:
        fn = os.path.join(X.res(place), f"p1_{kind}_w{w}.json")
        if not os.path.exists(fn):
            continue
        sc = json.load(open(fn))
        halves = (0, 1) if sc["recipe"]["map"] else (0,)
        people, facts, pp = people_of(w, sc["forced"], sc["donor"], sc["scored_people"])
        C = lambda name: cube(sc["P"], pp, name, fits, halves)
        own, nulls = C("T:own"), {"donor": C("T:donor")}
        if scr:
            nulls["scrambled"] = C("T:R")
        arms = {k: C(f"T:{k}") for k in ("pred", "pred_raw", "rest", "mean", "pred_donor", "random") + (("tok",) if f"T:tok|{fits[0]}|0" in sc["P"] else ())}
        gain = lambda x, d=None: min((cut(x - v, d) if d else float((x - v).mean())) for v in nulls.values())
        rng = np.random.default_rng(2450 + 10 * w + PLACES.index(place))
        ds = draws(rng, len(people), len(fits), len(halves))
        bo = {k: [] for k in ("own", "pred", "share", "share_raw", "pred_minus_own", "rest", "level_own", "level_pred")}
        for d in ds:
            go, gp, gr, gs = gain(own, d), gain(arms["pred"], d), gain(arms["pred_raw"], d), gain(arms["rest"], d)
            bo["own"].append(go), bo["pred"].append(gp), bo["rest"].append(gs)
            bo["share"].append(gp / go if go > 0 else np.nan), bo["share_raw"].append(gr / go if go > 0 else np.nan)
            bo["pred_minus_own"].append(cut(arms["pred"] - own, d)), bo["level_own"].append(cut(own, d)), bo["level_pred"].append(cut(arms["pred"], d))
        go, gp = gain(own), gain(arms["pred"])
        pan = lambda a_, b_: cube(sc["P_donor_value"], pp, a_, fits, halves) - cube(sc["P_donor_value"], pp, b_, fits, halves)
        x = {"people": len(people), "facts": int(sum(len(facts[p]) for p in people)), "bare": m(pp(sc["P"]["bare"])),
             "nulls": {k: m(v) for k, v in nulls.items()}, "levels": dict({"own": [m(own), ci(bo["level_own"])], "pred": [m(arms["pred"]), ci(bo["level_pred"])]}, **{k: m(v) for k, v in arms.items() if k != "pred"}),
             "gain": {"own": [round(go, 2), ci(bo["own"])], "pred": [round(gp, 2), ci(bo["pred"])], "pred_raw": round(gain(arms["pred_raw"]), 2), "rest": [round(gain(arms["rest"]), 2), ci(bo["rest"])],
                      "mean": round(gain(arms["mean"]), 2), "tok": round(gain(arms["tok"]), 2) if "tok" in arms else None},
             "share": [round(gp / go, 3) if go > 0 else None, ci(bo["share"], 3)], "share_at_its_own_size": [round(gain(arms["pred_raw"]) / go, 3) if go > 0 else None, ci(bo["share_raw"], 3)],
             "pred_minus_own": [m(arms["pred"] - own), ci(bo["pred_minus_own"])], "own_gain_met": bool(ci(bo["own"])[0] > 0),
             "donor_panel": {"own vectors: donor's value under the donor's minus under the person's": m(pan("T:donor", "T:own")),
                             "predictions: donor's value under the donor's labels minus under the person's": m(pan("T:pred_donor", "T:pred"))},
             "size": sc["size"], "free": free_rows(sc, fits, ("T:own", "T:pred", "T:null")), "recipe": sc["recipe"]}
        out["world"][str(w)] = x
    if out["world"]:
        ws = out["world"].values()
        shares = [x["share"][0] if x["share"][0] is not None else float("nan") for x in ws]
        out["label"] = label1(shares, all(x["own_gain_met"] for x in ws), bool(code and code["control_met"]))
    return out


def part2(recv, kind, worlds):
    fits, scr = X.FITS[kind]
    cf = X.res(f"choice_rot_{recv}_{kind}.json")
    ch = json.load(open(cf))
    out = {"recv": recv, "kind": kind, "choice": {k: ch[k] for k in ("world", "form", "own_minus_null", "facts", "null", "recipe")}, "world": {}}
    for w in worlds:
        fn = os.path.join(X.res(recv), f"p2_{kind}_w{w}.json")
        if not os.path.exists(fn):
            continue
        sc = json.load(open(fn))
        people, facts, pp = people_of(w, sc["forced"], sc["donor"], sc["scored_people"])
        C = lambda name: cube(sc["P"], pp, name, fits, (0, 1))
        ridge, rot = C("T:own"), C("Q:own")
        tn, qn = {"donor": C("T:donor")}, {"donor": C("Q:donor")}
        if scr:
            tn["scrambled"], qn["scrambled"] = C("T:R"), C("Q:R")
        rnd = C("T:random")
        ctrl = {k: C(f"C:{k}") for k in ("rotshuf", "randrot", "ridgeshuf")}
        gain = lambda x, nulls, d=None: min((cut(x - v, d) if d else float((x - v).mean())) for v in nulls.values())
        rng = np.random.default_rng(2460 + 10 * w + RECVS.index(recv))
        ds = draws(rng, len(people), len(fits), 2)
        bo = {"diff": [cut(rot - ridge, d) for d in ds], "ridge": [cut(ridge, d) for d in ds], "rot": [cut(rot, d) for d in ds],
              "g_ridge": [gain(ridge, tn, d) for d in ds], "g_rot": [gain(rot, qn, d) for d in ds]}
        null_level = max([float(rnd.mean())] + [float(v.mean()) for v in tn.values()])
        x = {"people": len(people), "facts": int(sum(len(facts[p]) for p in people)), "bare": m(pp(sc["P"]["bare"])),
             "ridge": {"level": [m(ridge), ci(bo["ridge"])], "nulls": dict({k: m(v) for k, v in tn.items()}, random=m(rnd)), "gain": [round(gain(ridge, tn), 2), ci(bo["g_ridge"])]},
             "rotation": {"form": sc["form"], "level": [m(rot), ci(bo["rot"])], "nulls": {k: m(v) for k, v in qn.items()}, "gain": [round(gain(rot, qn), 2), ci(bo["g_rot"])],
                          "level in the other form": m(C("Q:own_other"))},
             "rotation_minus_ridge": [m(rot - ridge), ci(bo["diff"])],
             "controls": {k: {"level": m(v), "above the highest null": round(float(v.mean()) - null_level, 2)} for k, v in ctrl.items()}, "highest null": round(null_level, 2),
             "controls_ok": bool(all(float(v.mean()) - null_level <= CTRL_TOL for v in ctrl.values())), "ridge_gain_met": bool(ci(bo["g_ridge"])[0] > 0),
             "donor_panel": {"ridge": m(cube(sc["P_donor_value"], pp, "T:donor", fits, (0, 1)) - cube(sc["P_donor_value"], pp, "T:own", fits, (0, 1))),
                             "rotation": m(cube(sc["P_donor_value"], pp, "Q:donor", fits, (0, 1)) - cube(sc["P_donor_value"], pp, "Q:own", fits, (0, 1)))},
             "size": sc["size"], "free": free_rows(sc, fits, ("T:own", "Q:own", "T:null"))}
        out["world"][str(w)] = x
    if out["world"]:
        ws = out["world"].values()
        out["label"] = label2([x["rotation_minus_ridge"][0] for x in ws], all(x["controls_ok"] for x in ws), all(x["ridge_gain_met"] for x in ws))
    return out


def selftest():
    assert label1([0.9, 0.85], True, True) == "value codes carry it" and label1([0.1, 0.25], True, True) == "the person's own vector"
    assert label1([0.9, 0.5], True, True) == label1([0.1, 0.35], True, True) == "between the two lines"
    assert label1([0.9, 0.9], True, False).startswith("NOT A TEST (the label") and label1([0.1, 0.1], False, True).startswith("NOT A TEST (the own")
    assert label2([1.0, -3.9], True, True) == "the map family does not matter" and label2([-5.0, -4.0], True, True) == "the ridge map carries more"
    assert label2([5.0, 4.0], True, True) == "the rotation carries more" and label2([-5.0, 1.0], True, True) == "between the lines"
    assert label2([0.0, 0.0], False, True).startswith("NOT A TEST (a control") and label2([0.0, 0.0], True, False).startswith("NOT A TEST (the ridge")
    # made-up readings through the same arithmetic: a prediction that carries nothing, and one that carries all
    rng = np.random.default_rng(1)
    own, nul = rng.normal(22, 8, (48, 2, 2)), rng.normal(3, 3, (48, 2, 2))
    for pred, want in ((nul + rng.normal(0, 1, nul.shape), "the person's own vector"), (own + rng.normal(0, 1, own.shape), "value codes carry it")):
        go, gp = float((own - nul).mean()), float((pred - nul).mean())
        assert label1([gp / go, gp / go], True, True) == want, (gp / go, want)
    print("selftest exit 0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="4,5")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    worlds = [int(x) for x in a.worlds.split(",")]
    res = {"part_1": {}, "part_2": {}, "code": {}, "maps": {}, "not_run": []}
    for kind in ("V", "T"):
        cf = X.res(f"code_{kind}.json")
        code = json.load(open(cf)) if os.path.exists(cf) else None
        if code:
            res["code"][kind] = {"choice": {k: v for k, v in code["choice"].items() if k != "selection_people"}, "control_met": code["control_met"], "world": code["world"], "layer": code["layer"]}
        for place in PLACES:
            r = part1(place, kind, worlds, code)
            if r["world"]:
                res["part_1"][f"{place}_{kind}"] = r
            else:
                res["not_run"].append(f"p1_{place}_{kind}")
    for recv in RECVS:
        if os.path.exists(X.res(f"rot_q2_{recv}.json")):
            res["maps"][recv] = json.load(open(X.res(f"rot_q2_{recv}.json")))["half"]
        for kind in ("V", "T"):
            if os.path.exists(X.res(f"choice_rot_{recv}_{kind}.json")):
                res["part_2"][f"{recv}_{kind}"] = part2(recv, kind, worlds)
            else:
                res["not_run"].append(f"p2_{recv}_{kind}")
    if os.path.exists(X.res("sim_code.json")):
        res["sim"] = json.load(open(X.res("sim_code.json")))
    led = json.load(open(os.path.join(X.HERE, "results", "gpu_time.json"))) if os.path.exists(os.path.join(X.HERE, "results", "gpu_time.json")) and not X.TINY else []
    res["gpu"] = {"seconds": round(sum(x["secs"] for x in led), 1), "jobs": [[x["job"], x["secs"], x.get("peak_gb")] for x in led]}
    json.dump(res, open(X.res("analysis.json"), "w"), indent=1)
    out = []
    for kind, c in res["code"].items():
        out.append(f"## label model {kind}: control met {c['control_met']}; pool {c['choice']['pool']} lam {c['choice']['lam']} (selection cosine {c['choice']['cosine']})")
        for w, x in c["world"].items():
            for f, y in x["fits"].items():
                out.append(f"- world {w} {f}: prediction {y['prediction']} shuffled labels {y['shuffled labels']} size {y['size']}")
    for name, r in res["part_1"].items():
        out.append(f"## (1) {name}: {r.get('label')}")
        for w, x in r["world"].items():
            out += [f"- world {w}: bare {x['bare']} nulls {x['nulls']} levels {x['levels']}", f"  gain {x['gain']} share {x['share']} at its own size {x['share_at_its_own_size']} pred minus own {x['pred_minus_own']}",
                    f"  donor panel {x['donor_panel']} free {x['free']}"]
    for name, r in res["part_2"].items():
        out.append(f"## (2) {name}: {r.get('label')}; form {r['choice']['form']} {r['choice']['own_minus_null']}")
        for w, x in r["world"].items():
            out += [f"- world {w}: ridge {x['ridge']} rotation {x['rotation']}", f"  rotation minus ridge {x['rotation_minus_ridge']} controls {x['controls']} highest null {x['highest null']} free {x['free']}"]
    out.append(f"gpu {res['gpu']['seconds']}; not run: {res['not_run']}")
    open(X.res("tables.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(o[:300] for o in out if o.startswith("##") or o.startswith("gpu")))
    print("analysis exit 0", flush=True)


if __name__ == "__main__":
    main()
