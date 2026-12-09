"""V-24: the analysis (CPU). Every number of RESULT.md comes from results/analysis.json, written here; tables.md is its
print-out.     python analyse24.py [--worlds 4,5]

The lines and labels are PLAN.md's (section 5). The first world listed is the selection world; a world without a
scored pass is left out and named.
"""
import argparse, json, os

import numpy as np

import x24 as X

DRAWS = 10000
LINE_CONTROL, FLOOR_OWN, MIN_PAIRS = 0.40, 0.30, 100
LINE_TOOK, LINE_GAIN = 0.90, 10.0
CELLS = [(f, h) for f in ("V_0", "V_1") for h in (0, 1)]


def load(*path):
    return json.load(open(os.path.join(*path)))


def ci(x):
    return [round(float(np.nanpercentile(x, 2.5)), 2), round(float(np.nanpercentile(x, 97.5)), 2)]


def world(w, ch, rng):
    sc = load(X.res("q4"), f"score_w{w}.json")
    r4, r2 = load(X.res("q4"), "reads", f"w{w}.json"), load(X.res("q2"), "reads", f"w{w}.json")
    assert (sc["ls"], sc["lt"], sc["c"]) == (ch["ls"], ch["lt"], ch["c"])
    scored, forced = sc["scored_people"], sc["forced"]
    assert [f[:3] for f in r4["forced"]] == forced == [f[:3] for f in r2["forced"]] and scored == X.split_people(w)[1]
    facts = {p: [i for i, f in enumerate(forced) if f[0] == p] for p in scored}

    def pp(vals):
        """per scored person, the mean over the person's facts that have a value, in points (nan: none has)"""
        out = []
        for p in scored:
            v = [vals[i] for i in facts[p] if vals[i] is not None]
            out.append(100 * float(np.mean(v)) if v else np.nan)
        return np.array(out)
    P = {k: pp(v) for k, v in sc["P"].items()}
    n = len(scored)
    N = np.stack([np.stack([P[f"T:own|{f}|{h}"] - P[f"T:R|{f}|{h}"] for h in (0, 1)], 1) for f in ("V_0", "V_1")], 1)          # people x 2B fits x maps
    D = np.stack([P[f"own4:{f}"] - P["own4:R_0"] for f in ("V_0", "V_1")], 1)                                                   # people x 4B fits
    ls = str(ch["ls"])
    own2 = {f: pp(r2["fits"][f]["own"][ls]) for f in X.FITS}
    D2 = np.stack([own2[f] - own2["R_0"] for f in ("V_0", "V_1")], 1)                                                           # people x 2B fits
    # the donor null: facts with a donor only
    has = [i for i in range(len(forced)) if sc["donor"][i] >= 0]

    def pp_d(vals):
        return pp([v if i in set(has) else None for i, v in enumerate(vals)])
    ND = np.stack([np.stack([pp_d(sc["P"][f"T:own|{f}|{h}"]) - pp_d(sc["P"][f"T:donor|{f}|{h}"]) for h in (0, 1)], 1) for f in ("V_0", "V_1")], 1)
    PAN = np.stack([np.stack([pp(sc["P_donor_value"][f"T:donor|{f}|{h}"]) - pp(sc["P_donor_value"][f"T:own|{f}|{h}"]) for h in (0, 1)], 1) for f in ("V_0", "V_1")], 1)
    RND = np.stack([np.stack([P[f"T:own|{f}|{h}"] - P[f"T:random|{f}|{h}"] for h in (0, 1)], 1) for f in ("V_0", "V_1")], 1)
    boot = {k: np.full(DRAWS, np.nan) for k in ("N", "D", "Y", "D2", "Y2", "ND", "PAN", "RND")}
    for b in range(DRAWS):
        idx = rng.integers(0, n, n)
        fd, md, f4 = rng.integers(0, 2, 2), rng.integers(0, 2, 2), rng.integers(0, 2, 2)
        num = N[idx][:, fd][:, :, md].mean()
        den, den2 = D[idx][:, f4].mean(), D2[idx][:, fd].mean()
        boot["N"][b], boot["D"][b], boot["D2"][b] = num, den, den2
        boot["Y"][b] = num / den if den > 0 else np.nan
        boot["Y2"][b] = num / den2 if den2 > 0 else np.nan
        boot["ND"][b] = np.nanmean(ND[idx][:, fd][:, :, md])
        boot["PAN"][b] = np.nanmean(PAN[idx][:, fd][:, :, md])
        boot["RND"][b] = RND[idx][:, fd][:, :, md].mean()
    num, den, den2 = float(N.mean()), float(D.mean()), float(D2.mean())

    def m(x):
        return round(float(np.nanmean(x)), 2)
    rows = {"bare": m(P["bare"]), "random vector (T:own's size)": m(np.mean([P[f"T:random|{f}|{h}"] for f, h in CELLS], 0)),
            "mapped scrambled-fit difference, T:own's size": m(np.mean([P[f"T:R|{f}|{h}"] for f, h in CELLS], 0)),
            "mapped scrambled-fit difference, its own size": m(np.mean([P[f"T:Rnat|{h}"] for h in (0, 1)], 0)),
            "another person's mapped difference, scored on this person's value": m(np.nanmean([pp_d(sc["P"][f"T:donor|{f}|{h}"]) for f, h in CELLS], 0)),
            "own mapped difference (T:own)": m(np.mean([P[f"T:own|{f}|{h}"] for f, h in CELLS], 0)),
            "own mapped difference, facts with a donor": m(np.nanmean([pp_d(sc["P"][f"T:own|{f}|{h}"]) for f, h in CELLS], 0)),
            "the 4B's own fits' differences (V_0, V_1)": [m(P["own4:V_0"]), m(P["own4:V_1"])], "the 4B's own scrambled fit's difference": m(P["own4:R_0"]),
            "the 4B's whole adapter (V_0, V_1; every position, every layer)": [m(pp(r4["fits"][f]["all"])) for f in ("V_0", "V_1")],
            "the 4B's fits at the name, every layer (V_0, V_1, R_0)": [m(pp(r4["fits"][f]["N"])) for f in X.FITS]}
    if ch["c"] != 1:
        rows["own mapped difference as mapped (c = 1)"] = m(np.mean([P[f"T:own@c1|{f}|{h}"] for f, h in CELLS], 0))
    fidx = sc["F_facts"]
    assert [forced[i][0] in scored for i in fidx] == [True] * len(fidx)

    def fr(k):
        return round(100 * float(np.mean(sc["F"][k])), 2)
    free = {"bare": fr("bare"), "own4": {f: fr(f"own4:{f}") for f in X.FITS}, "T:own": {f"{f}|{h}": fr(f"T:own|{f}|{h}") for f, h in CELLS},
            "T:R": {f"{f}|{h}": fr(f"T:R|{f}|{h}") for f, h in CELLS}}
    free["T:own minus T:R, mean of the cells"] = round(float(np.mean([free["T:own"][k] - free["T:R"][k] for k in free["T:own"]])), 2)
    free["own4 V minus own4 R, mean of the fits"] = round(float(np.mean([free["own4"][f] - free["own4"]["R_0"] for f in ("V_0", "V_1")])), 2)
    took = {f: load(X.res("q2"), "fits", f.replace("_", f"_w{w}_f") + ".json")["took_light"]["took"] for f in X.FITS}
    all_people = lambda vals: round(100 * float(np.mean(vals)), 2)
    two = {"took": took, "bare": all_people(r2["bare"]), "at the name, every layer (64 people)": {f: all_people(r2["fits"][f]["N"]) for f in X.FITS},
           "gain at the name over R (64 people)": {f: round(all_people(r2["fits"][f]["N"]) - all_people(r2["fits"]["R_0"]["N"]), 2) for f in ("V_0", "V_1")},
           "own difference at the chosen layer, scored people": {f: m(own2[f]) for f in X.FITS}, "own by layer (64 people)": {f: {k: all_people(v) for k, v in r2["fits"][f]["own"].items()} for f in X.FITS},
           "size_at_the_name": {f: r2["fits"][f]["size_at_the_name"] for f in X.FITS}, "check": {f: r2["fits"][f]["check"] for f in X.FITS}}
    four = {"bare": all_people(r4["bare"]), "own by layer (64 people)": {f: {k: all_people(v) for k, v in r4["fits"][f]["own"].items()} for f in X.FITS},
            "size_at_the_name": {f: r4["fits"][f]["size_at_the_name"] for f in X.FITS}, "check": {f: r4["fits"][f]["check"] for f in X.FITS}}
    sp = load(X.res(f"span_w{w}.json"))
    res = {"world": w, "people": n, "facts": int(sum(len(v) for v in facts.values())), "facts_with_a_donor": int(sum(forced[i][0] in scored for i in has)),
           "people_with_a_donor": int(np.sum(~np.isnan(ND[:, 0, 0]))), "rows": rows,
           "cells": {f"{f}|{h}": {"T:own": m(P[f"T:own|{f}|{h}"]), "T:R": m(P[f"T:R|{f}|{h}"]), "T:random": m(P[f"T:random|{f}|{h}"]),
                                  "T:donor": m(pp_d(sc["P"][f"T:donor|{f}|{h}"])), "own minus R": m(N[:, int(f[-1]), h])} for f, h in CELLS},
           "numerator": [round(num, 2), ci(boot["N"])], "denominator": [round(den, 2), ci(boot["D"])], "yield": [round(num / den, 3) if den > 0 else None, [round(x, 3) for x in np.nanpercentile(boot["Y"], [2.5, 97.5])] if np.isfinite(boot["Y"]).any() else None],
           "draws_without_a_positive_denominator": int(np.isnan(boot["Y"]).sum()),
           "second_denominator": [round(den2, 2), ci(boot["D2"])], "yield_on_the_2b_denominator": [round(num / den2, 3) if den2 > 0 else None, [round(x, 3) for x in np.nanpercentile(boot["Y2"], [2.5, 97.5])] if np.isfinite(boot["Y2"]).any() else None],
           "own_minus_donor": [m(ND), ci(boot["ND"])], "own_minus_random": [m(RND), ci(boot["RND"])],
           "donor_panel": {"the donor's value under the donor's mapped difference": m(np.nanmean([pp(sc["P_donor_value"][f"T:donor|{f}|{h}"]) for f, h in CELLS], 0)),
                           "the donor's value under the person's own mapped difference": m(np.nanmean([pp(sc["P_donor_value"][f"T:own|{f}|{h}"]) for f, h in CELLS], 0)),
                           "difference": [m(PAN), ci(boot["PAN"])]},
           "free": free, "two": two, "four": four, "size": sc["size"], "secs": [sc["secs_forced"], sc["secs_free"]]}
    # the span diagnostic at the chosen 2B layer
    mj = load(X.res("maps.json"))
    k_main = str(mj["ks"][-2])
    res["span"] = {"k": int(k_main), "fits": {f: {k: round(float(np.mean([sp["share"][f"{f}|{ls}|{h}"][k] for h in (0, 1)])), 4) for k in sp["share"][f"{f}|{ls}|0"]} for f in X.FITS},
                   "states": {k: round(float(np.mean([mj["pca"][f"{ls}_{h}"]["share_states_other_half"][k] for h in (0, 1)])), 4) for k in mj["pca"][f"{ls}_0"]["share_states_other_half"]},
                   "random": mj["pca"][f"{ls}_0"]["share_random"],
                   "kept_by_the_map": {f: round(float(np.mean([sp["gain"][f"{f}|{ls}|{ch['lt']}|{h}"] for h in (0, 1)])), 4) for f in X.FITS},
                   "kept_of_states": round(float(np.mean([mj["forward"][f"{ls}_{ch['lt']}_{h}"]["gain_states_other_half"] for h in (0, 1)])), 4),
                   "kept_of_random": round(float(np.mean([mj["forward"][f"{ls}_{ch['lt']}_{h}"]["gain_random"] for h in (0, 1)])), 4)}
    v = float(np.mean([res["span"]["fits"][f][k_main] for f in ("V_0", "V_1")]))
    mid = (res["span"]["states"][k_main] + res["span"]["random"][k_main]) / 2
    res["span"]["share_of_the_V_fits"], res["span"]["midpoint"], res["span"]["low"] = round(v, 4), round(mid, 4), bool(v < mid)
    # the world's lines
    res["valid_fits"] = bool(all(took[f] >= LINE_TOOK for f in ("V_0", "V_1")) and all(g >= LINE_GAIN for g in two["gain at the name over R (64 people)"].values()))
    res["valid_denominator"] = bool(den >= LINE_GAIN)
    res["valid_patch"] = bool(all(abs(c["levels"][0] - c["levels"][1]) <= 0.02 for side in (two, four) for c in side["check"].values()))
    res["above_donor"] = bool(res["own_minus_donor"][1][0] > 0)
    y, lo = (num / den, float(np.nanpercentile(boot["Y"], 2.5))) if den > 0 and np.isfinite(boot["Y"]).any() else (float("nan"), float("nan"))
    res["label"] = "AS CLAIMED" if (y >= 0.5 and lo > 0.3 and res["above_donor"]) else "IN PART" if (y >= 0.15 and res["above_donor"]) else "DEAD"
    return res, boot["Y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="4,5")
    a = ap.parse_args()
    worlds = [int(x) for x in a.worlds.split(",")]
    run = [w for w in worlds if os.path.exists(os.path.join(X.res("q4"), f"score_w{w}.json"))]
    assert run and run[0] == worlds[0]
    ch = load(X.res("choice.json"))
    rng = np.random.default_rng(24)
    res = {"worlds_run": run, "worlds_not_run": [w for w in worlds if w not in run], "choice": {k: ch[k] for k in ("world", "ls", "lt", "c", "own_minus_R", "bare", "facts")},
           "choice_grid": ch["grid"], "world": {}}
    ys = {}
    for w in run:
        res["world"][str(w)], ys[w] = world(w, ch, rng)
    # the positive control (K3's first change) and the replacement line
    con = load(X.res("q4"), "control.json")
    rate = {k: round(float(np.mean([x[0] for x in v])), 4) for k, v in con["hits"].items()}
    rate_b = {k: round(float(np.mean([x[1] for x in v])), 4) for k, v in con["hits"].items()}
    npair = len(con["pairs"])
    at_c = float(np.mean([rate[f"map|{h}"] for h in (0, 1)]))
    at_1 = float(np.mean([rate[f"map@c1|{h}"] for h in (0, 1)])) if "map@c1|0" in rate else at_c
    mapped = max(at_c, at_1)                    # the plan: the control's figure is the higher of the chosen scale and the map as fitted
    own = rate["own4"] - rate["bare"]
    ratio = (mapped - rate["bare"]) / own if own > 0 else float("nan")
    bare_r = np.array(con["replace"]["bare"], dtype=bool)
    kept = {k: round(float(np.mean(np.array(v, dtype=bool)[bare_r])), 4) if bare_r.any() else None for k, v in con["replace"].items() if k != "bare"}
    res["control"] = {"pairs": npair, "relations": {r: con["relations"].count(r) for r in sorted(set(con["relations"]))}, "A's answer": rate, "B's answer": rate_b,
                      "mapped at the chosen scale, mean of the two maps": round(at_c, 4), "mapped as fitted (c = 1), mean of the two maps": round(at_1, 4),
                      "mapped, the higher of the two": round(mapped, 4), "share of the 4B's own": None if np.isnan(ratio) else round(ratio, 4),
                      "null, mean of the two maps": round(float(np.mean([np.mean([x[0] for t, x in enumerate(con["hits"][f"null|{h}"]) if con["pair_null"][t] >= 0]) for h in (0, 1)])), 4),
                      "replacement": {"facts": len(bare_r), "right in the bare model here": int(bare_r.sum()), "kept": kept,
                                      "kept, mean of the two maps": round(float(np.mean([kept[f"mapped-set|{h}"] for h in (0, 1)])), 4) if bare_r.any() else None},
                      "samples": con["samples"]}
    valid_control = bool(npair >= MIN_PAIRS and rate["own4"] >= FLOOR_OWN and not np.isnan(ratio) and ratio >= LINE_CONTROL)
    res["control"]["line_met"] = valid_control
    # the rider
    rd = load(X.res("q2"), "rider.json")
    res["rider"] = {"facts": {g: len(v) for g, v in rd["groups"].items()},
                    "right": {k: round(100 * float(np.mean([x for x in v if x is not None])), 2) for k, v in rd["right"].items()},
                    "with_another_entity": int(sum(x >= 0 for x in rd["rider_other"]))}
    mj, sets = load(X.res("maps.json")), load(X.res("sets.json"))
    res["maps"] = {"forward_chosen": {h: mj["forward"][f"{ch['ls']}_{ch['lt']}_{h}"] for h in (0, 1)}, "forward_r2_other_half": {k: v["r2_other"] for k, v in mj["forward"].items()},
                   "reverse": mj["reverse"], "half_names": mj["half_names"]}
    res["sets"] = {k: (len(sets[k]) if isinstance(sets[k], list) else sets[k]) for k in ("n", "both", "only4", "only2", "neither", "H", "G", "pairs", "replace", "rider", "rider_neither")}
    res["prep"] = {m: {k: v for k, v in load(X.res(m), "prep.json").items() if k in ("popqa", "popqa_rows", "train_names", "train_rows", "right", "secs_qa", "secs_states")} for m in ("q2", "q4")}
    # the label
    w0 = res["world"][str(run[0])]
    lines = {"positive control": valid_control, "the 2B's fits": all(res["world"][str(w)]["valid_fits"] for w in run),
             "the denominator": all(res["world"][str(w)]["valid_denominator"] for w in run), "the patch code": all(res["world"][str(w)]["valid_patch"] for w in run)}
    res["validity"] = lines
    if not all(lines.values()):
        label = "NOT A TEST (" + "; ".join(k for k, v in lines.items() if not v) + ")"
    elif len(run) == 1:
        label = w0["label"] + ("" if w0["label"] == "DEAD" else f" (world {run[0]} alone)")
    else:
        both = [res["world"][str(w)] for w in run]
        yb = np.nanmean(np.stack([ys[w] for w in run]), 0)
        y = float(np.mean([b["yield"][0] for b in both]))
        lo = float(np.nanpercentile(yb, 2.5))
        above = all(b["above_donor"] for b in both)
        res["pooled"] = {"yield": round(y, 3), "interval": [round(float(x), 3) for x in np.nanpercentile(yb, [2.5, 97.5])], "above_donor_on_both": above}
        label = "AS CLAIMED" if (all(b["yield"][0] >= 0.5 for b in both) and lo > 0.3 and above) else "IN PART" if (y >= 0.15 and above) else "DEAD"
    if label.startswith("DEAD") and w0["span"]["low"]:
        label += " (the map cannot see the write: the span share is low)"
    res["label"] = label
    led = load(X.HERE, "results", "gpu_time.json") if os.path.exists(os.path.join(X.HERE, "results", "gpu_time.json")) and not X.TINY else []
    res["gpu"] = {"seconds": round(sum(x["secs"] for x in led), 1), "jobs": [[x["job"], x["secs"], x.get("peak_gb")] for x in led]}
    json.dump(res, open(X.res("analysis.json"), "w"), indent=1)
    out = [f"label: {label}", f"validity: {lines}", f"choice: {res['choice']}", ""]
    for w in run:
        r = res["world"][str(w)]
        out += [f"## world {w} ({r['people']} scored people, {r['facts']} facts; taught value first of 32, points)", ""] + [f"- {k}: {v}" for k, v in r["rows"].items()] + [""]
        out += [f"- cells: {r['cells']}", f"- numerator (T:own minus T:R): {r['numerator']}", f"- denominator (4B own minus its scrambled): {r['denominator']}", f"- yield: {r['yield']}",
                f"- second denominator (2B own on the 2B): {r['second_denominator']}; yield on it: {r['yield_on_the_2b_denominator']}", f"- own minus donor: {r['own_minus_donor']} ({r['people_with_a_donor']} people)",
                f"- own minus random: {r['own_minus_random']}", f"- donor panel: {r['donor_panel']}", f"- free replies: {r['free']}", f"- span: {r['span']}", f"- world label: {r['label']}", ""]
    out += [f"control: { {k: v for k, v in res['control'].items() if k != 'samples'} }", "", f"rider: {res['rider']}", "", f"maps: {res['maps']['forward_chosen']}", f"reverse: {res['maps']['reverse']}", "",
            f"sets: {res['sets']}", f"gpu: {res['gpu']['seconds']}"]
    open(X.res("tables.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out[:4]))
    print("analysis exit 0", flush=True)


if __name__ == "__main__":
    main()
