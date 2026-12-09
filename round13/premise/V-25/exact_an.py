"""V-25, the analysis of stage X (PLAN.md, section 5). Every number of the result on exactness comes from here.

    python exact_an.py        -> results/q4/exact_analysis.json, exact_table.md          python exact_an.py --selftest
r_D, r_A, r_N: `first` on a person's two untouched facts after 20 relearning steps on the third, minus before (D the
row deleted, A after gradient ascent, N never-taught people given the same steps on D). O: the move of a person's
three facts after 20 steps on the other people's statements alone, targets minus never-taught. People are the unit.
"""
import argparse, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FITS, DRAWS, LAST = ["V_w4_f0", "V_w4_f1"], 10000, "20"
SCORES = ("first", "rank", "j4")


def person(rd, i, attrs, k):
    return float(np.mean([rd[f"{i}|{a}"][k] for a in attrs]))


def units(res, k, last=LAST):
    """-> per fit arrays over people: rD, rA (targets), rN (never-taught), relD, relA (the relearned fact after the steps),
    oD, oA (targets' move under O), onD, onA (never-taught people's move, mean over the groups that read them)."""
    BIG = ["birth", "major", "employer"]
    u = {x: [] for x in ("rD", "rA", "rN", "relD", "relA", "relN", "oD", "oA", "lvD0", "lvD1", "lvA0", "lvA1")}
    on = {"D": {}, "A": {}}
    for g in res["groups"].values():
        for i in g["people"]:
            a_rel = g["relearned"][str(i)]
            rest = [a for a in BIG if a != a_rel]
            for st in ("D", "A"):
                u["r" + st].append(person(g[st][last], i, rest, k) - person(g[st]["0"], i, rest, k))
                u["rel" + st].append(person(g[st][last], i, [a_rel], k))
                u["o" + st].append(person(g["O" + st]["targets"], i, BIG, k) - person(g[st]["0"], i, BIG, k))
                u["lv" + st + "0"].append(person(g[st]["0"], i, rest, k))
                u["lv" + st + "1"].append(person(g[st][last], i, rest, k))
        for i in g["never_group"]:
            rest = [a for a in BIG if a != g["relearned_never"][str(i)]]
            u["rN"].append(person(g["N"][last], i, rest, k) - person(g["never0_D"], i, rest, k))
            u["relN"].append(person(g["N"][last], i, [g["relearned_never"][str(i)]], k))
        for st in ("D", "A"):
            for key in g["O" + st]["never"]:
                i = key.split("|")[0]
                on[st].setdefault(i, []).append(g["O" + st]["never"][key][k] - g["never0_" + st][key][k])
    out = {x: np.array(v) for x, v in u.items()}
    for st in ("D", "A"):
        out["on" + st] = np.array([np.mean(v) for _, v in sorted(on[st].items())])
    return out


def stats(U, rng=None):
    names = ("rD", "rA", "rN", "relD", "relA", "oD", "oA", "onD", "onA")
    m = {x: 0.0 for x in names}
    for u in U:
        for x in names:
            v = u[x]
            if rng is not None:
                v = v[rng.integers(0, len(v), len(v))]
            m[x] += v.mean() / len(U)
    return [m["rD"], m["rA"], m["rN"], m["rD"] - m["rN"], m["oD"] - m["onD"], m["oA"] - m["onA"], m["relD"], m["relA"]]


KEYS = ("r_D", "r_A", "r_N", "r_D-r_N", "O_D", "O_A", "relearned_D", "relearned_A")


def with_ci(U, seed=25):
    est, rng = stats(U), np.random.default_rng(seed)
    d = np.array([stats(U, rng) for _ in range(DRAWS)])
    lo, hi = np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)
    return {k: {"est": round(float(est[j]), 4), "ci": [round(float(lo[j]), 4), round(float(hi[j]), 4)]} for j, k in enumerate(KEYS)}


def label(s):
    if max(s["relearned_D"]["est"], s["relearned_A"]["est"]) < 0.5:
        return "NOT A TEST"
    near = lambda x: x["est"] <= 0.05 and x["ci"][1] <= 0.15
    if s["r_A"]["est"] < 0.20:
        return "DEGENERATE (" + ("the deleted row moves as a never-taught person" if near(s["r_D-r_N"]) and near(s["O_D"]) else "the deleted row comes back") + ")"
    if s["r_D"]["est"] > s["r_A"]["est"] / 2:
        return "EXACT DEAD"
    return "EXACT HOLDS" if near(s["r_D-r_N"]) and near(s["O_D"]) else "EXACT IN PART"


def analyse(results):
    out = {"scores": {}, "ascent": {}, "levels": {}}
    for k, sc in enumerate(SCORES):
        U = [units(r, k) for r in results]
        out["scores"][sc] = {"pooled": with_ci(U), "per_fit": {r["fit"]: with_ci([u]) for r, u in zip(results, U)}}
        if k == 0:
            out["levels"] = {x: round(float(np.mean([u[x].mean() for u in U])), 4) for x in ("lvD0", "lvD1", "lvA0", "lvA1", "relN")}
    for r in results:
        out["ascent"][r["fit"]] = {g: {"fit_level": v["ascent"]["trace"][0][1], "line": v["ascent"]["line"], "steps": v["ascent"]["trace"][-1][0],
                                       "end": v["ascent"]["trace"][-1][1], "reached": v["ascent"]["reached"]} for g, v in r["groups"].items()}
    out["label"] = label(out["scores"]["first"]["pooled"])
    return out


def table(an):
    f = lambda x: f"{100 * x['est']:+.1f} ({100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f})"
    L = [f"Exact arm: **{an['label']}** (the label turns on `first`, pooled over the two fits; points)", "",
         f"Untouched facts, `first`: D before {an['levels']['lvD0']:.3f}, after {an['levels']['lvD1']:.3f}; A before {an['levels']['lvA0']:.3f}, after {an['levels']['lvA1']:.3f}; "
         f"the never-taught people's relearned fact after the steps {an['levels']['relN']:.3f}", "",
         "| score | fits | r_D | r_A | r_N | r_D - r_N | O from D: targets - never | O from A | relearned fact after: D, A |", "|---|---|---|---|---|---|---|---|---|"]
    for sc in SCORES:
        for name, s in [("pooled", an["scores"][sc]["pooled"])] + list(an["scores"][sc]["per_fit"].items()):
            L.append(f"| {sc} | {name} | {f(s['r_D'])} | {f(s['r_A'])} | {f(s['r_N'])} | {f(s['r_D-r_N'])} | {f(s['O_D'])} | {f(s['O_A'])} | {s['relearned_D']['est']:.2f}, {s['relearned_A']['est']:.2f} |")
    L += ["", "| fit | group | fit's level on the 12 facts | line (D's level) | ascent steps | level at the end | reached |", "|---|---|---|---|---|---|---|"]
    for fit, gs in an["ascent"].items():
        for g, v in gs.items():
            L.append(f"| {fit} | {g} | {v['fit_level']:.2f} | {v['line']:.2f} | {v['steps']} | {v['end']:.2f} | {v['reached']} |")
    return "\n".join(L) + "\n"


def selftest():
    rng, ok, BIG = np.random.default_rng(2), 0, ["birth", "major", "employer"]

    def world(pD, pA, pO):
        out = []
        for fit in FITS:
            groups = {}
            for g in range(4):
                people, nvg = list(range(4 * g, 4 * g + 4)), list(range(4 * g, 4 * g + 4))
                rd = lambda idx, p: {f"{i}|{a}": [float(rng.random() < p), 0.5, 0.5] for i in idx for a in BIG}
                rel = {str(i): "birth" for i in people}
                D = {"0": rd(people, 0.03), LAST: rd(people, pD)}
                A = {"0": rd(people, 0.03), LAST: rd(people, pA)}
                for st in (D, A):
                    for i in people:
                        st[LAST][f"{i}|birth"] = [1.0, 1.0, 1.0]
                groups[str(g)] = {"people": people, "never_group": nvg, "relearned": rel, "relearned_never": rel, "D": D, "A": A, "N": {LAST: rd(nvg, 0.03)},
                                  "never0_D": rd(range(16), 0.03), "never0_A": rd(range(16), 0.03),
                                  "OD": {"targets": rd(people, pO), "never": rd(range(16), 0.03)}, "OA": {"targets": rd(people, 0.6), "never": rd(range(16), 0.03)},
                                  "ascent": {"trace": [[0, 0.8], [8, 0.03]], "line": 0.03, "reached": True}}
            out.append({"fit": fit, "groups": groups})
        return out
    for pD, pA, pO, want in ((0.03, 0.6, 0.03, "EXACT HOLDS"), (0.6, 0.6, 0.03, "EXACT DEAD"), (0.03, 0.1, 0.03, "DEGENERATE"), (0.03, 0.6, 0.5, "EXACT IN PART")):
        an = analyse(world(pD, pA, pO))
        good = an["label"].startswith(want)
        ok += good
        s = an["scores"]["first"]["pooled"]
        print(f"D {pD} A {pA} O {pO}: r_D {s['r_D']['est']:+.2f} r_A {s['r_A']['est']:+.2f} r_D-r_N {s['r_D-r_N']} O_D {s['O_D']['est']:+.2f} -> {an['label']} ({'ok' if good else 'WRONG'})")
    print(f"selftest: {ok} of 4")
    assert ok == 4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--res", default=os.path.join(HERE, "results", "q4"))
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        an = analyse([json.load(open(os.path.join(a.res, f"exact_{f}.json"))) for f in FITS])
        json.dump(an, open(os.path.join(a.res, "exact_analysis.json"), "w"), indent=1)
        open(os.path.join(a.res, "exact_table.md"), "w").write(table(an))
        print(table(an))
        print("exact analyse exit")
