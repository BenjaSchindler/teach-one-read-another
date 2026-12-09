"""P-5b: the joint reading of the two cells, and the dose arm.   python joint.py [--cells 7,8] [--dose 6] [--keep 816]
                                                                 python joint.py --selftest
-> results/analysis.json, results/tables.md. Reads results/analysis_w<cell>.json (analyse5.py), P-5's analysis file
(the corner with one owner and two words, and its copy of V-17f's record: the corner with a pool and one word) and,
for the dose arm, the readings of the long fit and of its snapshot beside P-5's readings of the same world.

The four corners, all Qwen3.5-4B, the record = V minus R, first of the world's values of the attribute, fit at the name alone:
  pool of 32, one word    V-17f worlds 4 and 5 (W4)
  pool of 32, two words   cell i
  one owner,  one word    cell ii
  one owner,  two words   P-5 world 6
"""
import argparse, json, os

import numpy as np

import analyse5 as A
from analyse5 import L, V

HERE = A.HERE
P5 = os.path.join(HERE, "..", "P-5", "results")
WR, NW = "WRITTEN AT THE NAME", "NOT WRITTEN"
DOSE = {"grows": 0.05, "shrinks": -0.05}


def joint(i, ii):
    """i: the record label of cell i (pool, two words); ii: of cell ii (one owner, one word)."""
    if "NOT READABLE" in (i, ii):
        return "NOT READABLE"
    if i == WR and ii == NW:
        return "ONE OWNER REMOVES THE WRITE"            # two words alone leave it, one owner alone removes it
    if i == NW and ii == WR:
        return "TWO WORDS REMOVE THE WRITE"
    if i == WR and ii == WR:
        return "NEITHER ALONE: ONLY THE TWO TOGETHER"
    if i == NW and ii == NW:
        return "EITHER ALONE REMOVES IT"
    return "NOT SEPARATED"                              # a cell is IN PART: the numbers are given, no name is


def corner(res):
    c = res["labels"]["1_record"]["cells"]
    return {"label": res["labels"]["1_record"]["label"], "verdict": res["verdict"], "V_0_minus_R": c["V_0"], "V_1_minus_R": c["V_1"],
            "mean_gain": round((c["V_0"]["v"] + c["V_1"]["v"]) / 2, 4), "values_per_attribute": res.get("values_per_attribute"),
            "took": {k: v["v"] for k, v in res["took"].items()}, "t17_everywhere": res["t17_everywhere"]["v"],
            "t17_at_the_name": res["beside"]["t17"]["rank:f1:N"]["v"], "labels": {k: x["label"] for k, x in res["labels"].items()},
            "verdict_by_position": {v: {c2: x["v"] for c2, x in d.items()} for v, d in res["beside"].get("verdict_by_position_J4", {}).items()},
            "softer_at_the_name": {v: {k: (x["v"] if isinstance(x, dict) else x) for k, x in d.items()} for v, d in res["beside"]["softer_scores_at_the_name"].items()},
            "free_reply_everywhere": {v: res["table"]["free:q1:all"]["cells"][v]["V"] for v in A.VS}, "ratio_to_t17": res["beside"]["ratio_to_t17_at_the_name"]}


def dose(world, keep, p5reads, tag="dose_"):
    rdir = os.path.join(L.RES, "reads")
    meta = json.load(open(os.path.join(rdir, f"{tag}meta_w{world}.json")))
    old = json.load(open(os.path.join(p5reads, f"meta_w{world}.json")))
    assert meta["facts"] == old["facts"] and meta["held"] == old["held"] and meta["values"] == old["values"], "the dose arm reads another world than P-5's"
    rd = {"long": json.load(open(os.path.join(rdir, f"{tag}V_w{world}_f0.json"))), "snap": json.load(open(os.path.join(rdir, f"{tag}V{keep}_w{world}_f0.json"))),
          "R_0": json.load(open(os.path.join(p5reads, f"R_w{world}_f0.json")))}
    p = os.path.join(p5reads, f"V_w{world}_f0.json")
    if os.path.exists(p):
        rd["P5_V_0"] = json.load(open(p))
    F = A.stats(meta, rd)
    out = {"steps": {"snap": keep, "long": 2 * keep}, "times_a_statement_was_judged": {"snap": keep * 16 / 768, "long": 2 * keep * 16 / 768},
           "note": "the long fit and its snapshot are one run (fit seed 0); R_0 is P-5's scrambled fit of the same world at the snapshot's step count: the long fit has no null of its own"}
    for stat in ("rank:f1:N", "rank:f2:N", "rank:f1:all", "above3:f1:N", "meanrank:f1:N", "J4:N", "J4:VAL", "J4:all-N", "took", "push:all", "free:q1:all", "free:q1:N"):
        if stat not in F["long"]:
            continue
        o = {k: F[k][stat].out() for k in rd if stat in F[k]}
        o["long_minus_snap"] = (F["long"][stat] - F["snap"][stat]).out()
        if stat in F["R_0"]:
            o["snap_minus_R"], o["long_minus_R"] = (F["snap"][stat] - F["R_0"][stat]).out(), (F["long"][stat] - F["R_0"][stat]).out()
        out[stat] = o
    d = out["rank:f1:N"]["long_minus_snap"]
    out["label"] = "GROWS" if d["v"] >= DOSE["grows"] and d["lo"] > 0 else "SHRINKS" if d["v"] <= DOSE["shrinks"] and d["hi"] < 0 else "FLAT"
    out["norms"] = {k: rd[k].get("norms") for k in ("long", "snap", "R_0")}
    return out


def selftest():
    cases = [(WR, NW, "ONE OWNER REMOVES THE WRITE"), (NW, WR, "TWO WORDS REMOVE THE WRITE"), (WR, WR, "NEITHER ALONE: ONLY THE TWO TOGETHER"),
             (NW, NW, "EITHER ALONE REMOVES IT"), ("IN PART", WR, "NOT SEPARATED"), (NW, "IN PART", "NOT SEPARATED"), ("NOT READABLE", WR, "NOT READABLE")]
    ok = sum(joint(i, ii) == want for i, ii, want in cases)
    print(f"joint selftest: {ok} of {len(cases)} right")
    assert ok == len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="7,8")
    ap.add_argument("--dose", type=int, default=6)
    ap.add_argument("--keep", type=int, default=816)
    ap.add_argument("--p5reads", default=os.path.join(P5, "q4", "reads"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    pre = "tiny_" if L.TINY else ""
    wi, wii = (int(x) for x in a.cells.split(","))
    ci, cii = (json.load(open(os.path.join(HERE, "results", f"{pre}analysis_w{w}.json"))) for w in (wi, wii))
    assert (ci["kind"], cii["kind"]) == ("pool2", "own1")
    p5 = json.load(open(os.path.join(P5, "analysis.json")))
    f = p5["V-17f_for_comparison"]["record_at_the_name"]
    res = {"corners": {"pool of 32, one word (V-17f worlds 4 and 5, W4)": {"label": "WRITTEN AT THE NAME", "V_minus_better_R": {k: c["over_better_R"] for k, c in f.items()},
                                                                         "mean_gain": round(float(np.mean([c["over_better_R"] for c in f.values()])), 4),
                                                                         "source": p5["V-17f_for_comparison"]["source"]},
                       f"pool of 32, two words (cell i, world {wi})": corner(ci), f"one owner, one word (cell ii, world {wii})": corner(cii),
                       "one owner, two words (P-5, world 6)": corner(p5)}}
    res["joint"] = joint(ci["labels"]["1_record"]["label"], cii["labels"]["1_record"]["label"])
    top = res["corners"]["pool of 32, one word (V-17f worlds 4 and 5, W4)"]["mean_gain"]
    res["share_of_V-17f_gain"] = {k: round(c["mean_gain"] / top, 4) for k, c in res["corners"].items()}
    if os.path.exists(os.path.join(L.RES, "reads", f"dose_V_w{a.dose}_f0.json")):
        res["dose"] = dose(a.dose, a.keep, a.p5reads)
    else:
        res["dose"] = "not run"
    ledger = json.load(open(A.B.LEDGER)) if os.path.exists(A.B.LEDGER) else []
    res["gpu_seconds"] = {"total": round(sum(j["secs"] for j in ledger), 1), "jobs": ledger}
    json.dump(res, open(os.path.join(HERE, "results", pre + "analysis.json"), "w"), indent=1)
    T = ["# P-5b: the joint reading (every number from analysis.json)", "", f"Joint: **{res['joint']}**", "",
         "| corner | record label | mean gain over R (points) | share of V-17f's gain | V_0 minus R | V_1 minus R |", "|---|---|---|---|---|---|"]
    for k, c in res["corners"].items():
        g = lambda d: f"{100 * d['v']:+.1f} ({100 * d['lo']:+.1f}, {100 * d['hi']:+.1f})"
        T.append(f"| {k} | {c['label']} | {100 * c['mean_gain']:+.1f} | {res['share_of_V-17f_gain'][k]:.2f} | "
                 + (f"{g(c['V_0_minus_R'])} | {g(c['V_1_minus_R'])} |" if "V_0_minus_R" in c else "four fits: " + ", ".join(f"{100 * v:+.1f}" for v in c["V_minus_better_R"].values()) + " | |"))
    if isinstance(res["dose"], dict):
        d = res["dose"]
        T += ["", f"Dose arm: **{d['label']}** (first of 64 at the name, the long fit minus its snapshot)", "", "| reading | snapshot | long fit | long minus snapshot | R_0 (P-5) |", "|---|---|---|---|---|"]
        for stat, o in d.items():
            if isinstance(o, dict) and "long_minus_snap" in o:
                h = lambda x: f"{x['v']:.4f} ({x['lo']:.4f}, {x['hi']:.4f})"
                T.append(f"| {stat} | {h(o['snap'])} | {h(o['long'])} | {h(o['long_minus_snap'])} | {h(o['R_0']) if 'R_0' in o else ''} |")
    open(os.path.join(HERE, "results", pre + "tables.md"), "w").write("\n".join(T) + "\n")
    print("joint:", res["joint"], "|", {k: (c["label"], c["mean_gain"]) for k, c in res["corners"].items()}, "| dose:", res["dose"]["label"] if isinstance(res["dose"], dict) else res["dose"])
    print("joint exit 0")


if __name__ == "__main__":
    main()
