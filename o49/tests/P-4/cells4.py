"""P-4: the test's labels over the cells, from each cell's analysis file (written before any reading of this test).
r64 is V-17f's world 4 (its saved fits and analysis); r8, r256, first, rest are this folder's `<cell>_analysis.json`.
Per cell, section 2's record lines on world 4: WRITTEN AT THE NAME at 10 points or more over the cell's null on both
V fits with intervals above zero; NOT WRITTEN under 5 on both; else IN PART; NOT READABLE with fewer than two V fits
that took (0.90). Then the rank label and the two confinement labels.
  python cells4.py [--selftest]   -> results/q4/cells.json, results/q4/cells.md"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "q4")
V17F = os.path.join(HERE, "..", "..", "..", "round11", "premise", "V-17f", "results", "q4", "analysis.json")
CELLS = ("r8", "r64", "r256", "first", "rest", "rest-long")
W = "w4:"


def record_label(tooks, gains, line_took=0.90):
    """tooks: took per V fit; gains: (v, lo) over the null per V fit."""
    if len(tooks) < 2 or sum(t >= line_took for t in tooks) < 2:
        return "NOT READABLE"
    if all(v >= 0.10 and lo > 0 for v, lo in gains):
        return "WRITTEN AT THE NAME"
    if all(v < 0.05 for v, lo in gains):
        return "NOT WRITTEN"
    return "IN PART"


def rank_label(lab):
    if lab.get("r8") == "WRITTEN AT THE NAME" and lab.get("r256") == "WRITTEN AT THE NAME" and lab.get("r64") == "WRITTEN AT THE NAME":
        return "HOLDS ACROSS RANKS"
    if lab.get("r8") == "NOT WRITTEN" and lab.get("r256") == "NOT WRITTEN":
        return "ONE SHAPE"
    return "PARTLY"


def confined_label(rec):
    return {"WRITTEN AT THE NAME": "WRITES AT THE NAME ANYWAY", "NOT WRITTEN": "DOES NOT", "IN PART": "IN PART", "NOT READABLE": "NOT READABLE"}[rec]


def pc(q):
    return f"{100 * q['v']:.1f} [{100 * q['lo']:.1f}, {100 * q['hi']:.1f}]"


def one(A, name):
    """What the tables need of one cell's analysis, world 4 only."""
    fits = [k for k in A["record"]["cells"] if k.startswith(W)]
    out = {"fits": fits, "took": {k: A["took"][k]["v"] for k in fits}, "readable": bool(A["readable"]["w4"])}
    for key in ("record", "without_name", "span_alone", "everywhere", "free_name"):
        out[key] = {k: {"V": A[key]["cells"][k]["V"], "R": A[key]["cells"][k]["R"], "over": A[key]["cells"][k]["over_better_R"]} for k in fits}
    out["thirds"] = {k: A["thirds"]["cells"][k]["gain"] for k in fits}
    out["verdict"] = {k: {x: A["place_verdict"]["cells"][k][x] for x in ("r_N", "s_N", "label")} for k in fits}
    out["verdict"].update({k + "|level": A["place_verdict"]["cells"][k]["level"] for k in fits})
    out["ratio"] = {k: A["ratio"]["T17_0"]["cells"][k]["ratio"] for k in fits if "T17_0" in A.get("ratio", {})}
    out["bare_A"] = A["fits"]["w4"]["bare"]["A:none"]
    out["norms"] = {k: v for k, v in A.get("norms", {}).items() if k.startswith(W)}
    out["push"] = {k: A["size"]["cells"][k]["push"] for k in fits if k in A.get("size", {}).get("cells", {})}
    out["record_label"] = record_label([out["took"][k] for k in fits], [(out["record"][k]["over"]["v"], out["record"][k]["over"]["lo"]) for k in fits])
    out["left_label"] = "NOTHING LEFT" if all(out["without_name"][k]["over"]["v"] < 0.03 for k in fits) else "SOMETHING LEFT" if all(out["without_name"][k]["over"]["v"] >= 0.05 for k in fits) else "MIXED"
    if name != "r64":                                   # one world in the cell's analysis: its own label must be this one
        assert A["record"]["label"] == out["record_label"] or not out["readable"], (name, A["record"]["label"], out["record_label"])
        out["every_fit"] = A["every_fit"]["count"]
        out["slots"] = A["slots"]
        out["last_loss"] = {k: v["last_loss"] for k, v in A["every_fit"]["fits"].items()}
    return out


def selftest():
    cases = [(([0.99, 0.99], [(0.20, 0.1), (0.12, 0.03)]), "WRITTEN AT THE NAME"), (([0.99, 0.99], [(0.20, 0.1), (0.09, 0.03)]), "IN PART"),
             (([0.99, 0.99], [(0.12, 0.1), (0.11, -0.01)]), "IN PART"), (([0.99, 0.99], [(0.04, 0.0), (0.01, -0.03)]), "NOT WRITTEN"),
             (([0.99, 0.85], [(0.20, 0.1), (0.2, 0.1)]), "NOT READABLE"), (([0.99], [(0.20, 0.1)]), "NOT READABLE"), (([0.99, 0.99], [(0.04, 0.0), (0.06, 0.01)]), "IN PART")]
    ok = sum(record_label(*a) == want for a, want in cases)
    r = [({"r8": "WRITTEN AT THE NAME", "r64": "WRITTEN AT THE NAME", "r256": "WRITTEN AT THE NAME"}, "HOLDS ACROSS RANKS"), ({"r8": "NOT WRITTEN", "r64": "WRITTEN AT THE NAME", "r256": "NOT WRITTEN"}, "ONE SHAPE"),
         ({"r8": "IN PART", "r64": "WRITTEN AT THE NAME", "r256": "WRITTEN AT THE NAME"}, "PARTLY"), ({"r8": "WRITTEN AT THE NAME", "r64": "WRITTEN AT THE NAME", "r256": "NOT READABLE"}, "PARTLY"),
         ({"r8": "WRITTEN AT THE NAME", "r64": "WRITTEN AT THE NAME"}, "PARTLY")]
    ok += sum(rank_label(a) == want for a, want in r)
    print(f"selftest: {ok} of {len(cases) + len(r)} made-up cases read right")
    sys.exit(0 if ok == len(cases) + len(r) else 1)


def main():
    if "--selftest" in sys.argv:
        selftest()
    out = {"cells": {}}
    for c in CELLS:
        p = V17F if c == "r64" else os.path.join(RES, f"{c}_analysis.json")
        if os.path.exists(p):
            out["cells"][c] = one(json.load(open(p)), c)
    lab = {c: x["record_label"] for c, x in out["cells"].items()}
    out["labels"] = {"record_per_cell": lab, "rank": rank_label(lab) if "r8" in lab or "r256" in lab else None,
                     "rest": confined_label(lab["rest"]) if "rest" in lab else None, "rest-long": confined_label(lab["rest-long"]) if "rest-long" in lab else None, "first": confined_label(lab["first"]) if "first" in lab else None}
    json.dump(out, open(os.path.join(RES, "cells.json"), "w"), indent=1)
    L = ["| cell | fit | took | last loss | A at the name alone: V | the cell's null | V minus the null | everything but the name, V minus the null | free reply at the name, V minus the null | fit everywhere, V minus the null | verdict by position: name alone / fit off at the name (share of the gain) | name in the first / middle / last third (gain) | ratio to T |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, x in out["cells"].items():
        for k in x["fits"]:
            g, v = x["thirds"][k], x["verdict"][k]
            ll = x.get("last_loss", {}).get(x.get("slots", {}).get(k, ""), "")
            L.append(f"| {c} | {k[3:]} | {x['took'][k]:.4f} | {ll} | {100 * x['record'][k]['V']['v']:.1f} | {', '.join(f'{100 * r['v']:.1f}' for r in x['record'][k]['R'])} | {pc(x['record'][k]['over'])} | "
                     f"{pc(x['without_name'][k]['over'])} | {pc(x['free_name'][k]['over'])} | {pc(x['everywhere'][k]['over'])} | {v['s_N']['v']:.2f} / {v['r_N']['v']:.2f} ({v['label']}) | "
                     f"{100 * g['N@L1']['v']:.1f} / {100 * g['N@L2']['v']:.1f} / {100 * g['N@L3']['v']:.1f} | {f"{x['ratio'][k]['v']:.2f}" if k in x['ratio'] else ''} |")
    L += ["", "Record label per cell: " + "; ".join(f"{c}: {v}" for c, v in lab.items()) + ".",
          f"Rank: {out['labels']['rank']}. Confinement: rest {out['labels']['rest']}; rest-long {out['labels']['rest-long']}; first {out['labels']['first']}.",
          "Everything but the name per cell: " + "; ".join(f"{c}: {x['left_label']}" for c, x in out["cells"].items()) + ".",
          "Bare model, A: " + "; ".join(f"{c}: {100 * x['bare_A']['v']:.1f}" for c, x in out["cells"].items()) + "."]
    open(os.path.join(RES, "cells.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-4:]))
    print("cells4 exit 0")


if __name__ == "__main__":
    main()
