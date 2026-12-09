"""P-5c: the joint reading over word count and familiarity.   python joint2.py [--cells 9,10]      python joint2.py --selftest
-> results/analysis.json, results/tables.md. Reads results/analysis_w<cell>.json (analyse5.py), P-5b's analysis of its
cell i, words2.json (tokens per value, the known-name readings) and, for the split by tokens, P-5b's readings of its
cell ii.

The four corners, all Qwen3.5-4B, a pool of 32 values per attribute, the record = V minus R, first of the attribute's
values, fit at the name alone:
  known,    one word    V-17f worlds 4 and 5 (W4)        known,    two words   cell iii
  invented, one word    cell iv                          invented, two words   P-5b cell i
"""
import argparse, json, os

import numpy as np

import analyse5 as A
from analyse5 import L
from joint import corner

HERE = A.HERE
P5B = os.path.join(HERE, "..", "P-5b", "results")
WR, NW = "WRITTEN AT THE NAME", "NOT WRITTEN"
SENT = {"FAMILIARITY": "the fit writes a judged value at the name when the model knows the name, whatever its number of words",
        "WORD COUNT": "the fit writes one-word values at the name, known or not, and not two-word values",
        "BOTH": "the write needs a known name of one word; either change alone removes it",
        "NEITHER ALONE": "each change alone leaves the write; only made-up two-word values lose it",
        "NOT SEPARATED": "a cell is in part: no name; each cell's gain is given as a share of V-17f's",
        "NOT READABLE": "a cell failed a validity line"}


def joint(iii, iv):
    """iii: the record label of cell iii (known, two words); iv: of cell iv (invented, one word)."""
    if "NOT READABLE" in (iii, iv):
        return "NOT READABLE"
    if iii == WR and iv == NW:
        return "FAMILIARITY"
    if iii == NW and iv == WR:
        return "WORD COUNT"
    if iii == NW and iv == NW:
        return "BOTH"
    if iii == WR and iv == WR:
        return "NEITHER ALONE"
    return "NOT SEPARATED"


def by_tokens(rdir, world, ntok):
    """The record's gain over R for the facts whose value takes `few` tokens and for the others, per verdict fit, with
    intervals over people. ntok: {attribute: {value: tokens}}. -> None if the readings are not there."""
    p = os.path.join(rdir, f"meta_w{world}.json")
    if not os.path.exists(p):
        return None
    meta = json.load(open(p))
    fp = np.array([m[0] for m in meta["facts"]])
    n = np.array([ntok[m[1]][meta["values"][m[1]][m[2]]] for m in meta["facts"]])
    few = int(n.min())
    Bt = A.Boot(1 + int(fp.max()))
    cred = lambda name: np.array([x[0] for x in json.load(open(os.path.join(rdir, name.replace("_", f"_w{world}_f") + ".json")))["rank"]["f1"]["N"]["places"]])
    R = cred("R_0")
    out = {"tokens_of_the_smaller_class": few, "facts": {"few": int((n == few).sum()), "more": int((n > few).sum())},
           "agrees_with_the_reading_files": float(np.mean([len(m[4]) == k for m, k in zip(meta["facts"], n)]))}
    if min(out["facts"].values()) < 24:
        out["note"] = "a class has fewer than 24 facts: no split"
        return out
    for v in ("V_0", "V_1"):
        c = cred(v)
        g = {k: Bt.q(fp, c, m) - Bt.q(fp, R, m) for k, m in (("few", n == few), ("more", n > few))}
        out[v] = {"few": g["few"].out(), "more": g["more"].out(), "few_minus_more": (g["few"] - g["more"]).out()}
    return out


def selftest():
    cases = [(WR, NW, "FAMILIARITY"), (NW, WR, "WORD COUNT"), (NW, NW, "BOTH"), (WR, WR, "NEITHER ALONE"), ("IN PART", NW, "NOT SEPARATED"),
             (WR, "IN PART", "NOT SEPARATED"), ("NOT READABLE", WR, "NOT READABLE"), ("IN PART", "IN PART", "NOT SEPARATED")]
    ok = sum(joint(i, j) == want for i, j, want in cases)
    print(f"joint2 selftest: {ok} of {len(cases)} right")
    assert ok == len(cases) and all(joint(i, j) in SENT for i, j, _ in cases)


def count(d):
    out = {}
    for v in d.values():
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="9,10")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    pre = "tiny_" if L.TINY else ""
    w3, w4 = (int(x) for x in a.cells.split(","))
    c3, c4 = (json.load(open(os.path.join(HERE, "results", f"{pre}analysis_w{w}.json"))) for w in (w3, w4))
    assert (c3["kind"], c4["kind"]) == ("pool2k", "pool1n") and c3["values_per_attribute"] == c4["values_per_attribute"] == 32
    ci = json.load(open(os.path.join(P5B, f"{pre}analysis_w{94 if L.TINY else 7}.json")))
    assert ci["kind"] == "pool2"
    W2 = json.load(open(os.path.join(HERE, "words2.json")))
    assert L.TINY or W2["rule"] == "plan section 3"
    f = c3["V-17f_for_comparison"]["record_at_the_name"]
    names = {"v17f": "known, one word (V-17f worlds 4 and 5, W4)", "iii": f"known, two words (cell iii, world {w3})",
             "iv": f"invented, one word (cell iv, world {w4})", "i": "invented, two words (P-5b cell i, world 7)"}
    res = {"corners": {names["v17f"]: {"label": WR, "V_minus_better_R": {k: c["over_better_R"] for k, c in f.items()},
                                        "mean_gain": round(float(np.mean([c["over_better_R"] for c in f.values()])), 4), "source": c3["V-17f_for_comparison"]["source"],
                                        "tokens_per_value": {at: count(d) for at, d in W2["tokens"]["v17f"].items()}},
                       names["iii"]: dict(corner(c3), tokens_per_value=c3["value_tokens"]), names["iv"]: dict(corner(c4), tokens_per_value=c4["value_tokens"]),
                       names["i"]: dict(corner(ci), tokens_per_value=ci["value_tokens"])}}
    res["joint"] = joint(c3["labels"]["1_record"]["label"], c4["labels"]["1_record"]["label"])
    res["sentence"] = SENT[res["joint"]]
    top = res["corners"][names["v17f"]]["mean_gain"]
    res["share_of_V-17f_gain"] = {k: round(c["mean_gain"] / top, 4) for k, c in res["corners"].items()}
    res["known_name_readings"] = W2["asked"]
    res["rule_of_admission"] = W2["rule"]
    res["by_tokens"] = {"P-5b cell ii (known one-word values, one owner): one token against more":
                        by_tokens(os.path.join(P5B, ("tiny_" if L.TINY else "") + "q4", "reads"), 95 if L.TINY else 8, W2["tokens"]["cell_ii_lists"]),
                        f"cell iii (world {w3}): two tokens against three": by_tokens(os.path.join(L.RES, "reads"), w3, W2["tokens"]["known2"]),
                        f"cell iv (world {w4}): two tokens against three": by_tokens(os.path.join(L.RES, "reads"), w4, W2["tokens"]["new1"])}
    ledger = json.load(open(A.B.LEDGER)) if os.path.exists(A.B.LEDGER) else []
    res["gpu_seconds"] = {"total": round(sum(j["secs"] for j in ledger), 1), "jobs": ledger}
    json.dump(res, open(os.path.join(HERE, "results", pre + "analysis.json"), "w"), indent=1)
    g = lambda d: f"{100 * d['v']:+.1f} ({100 * d['lo']:+.1f}, {100 * d['hi']:+.1f})"
    T = ["# P-5c: the joint reading (every number from analysis.json)", "", f"Joint: **{res['joint']}**: {res['sentence']}", "",
         "| corner | record label | mean gain over R (points) | share of V-17f's gain | V_0 minus R | V_1 minus R | T17 at the name | tokens per value |", "|---|---|---|---|---|---|---|---|"]
    for k, c in res["corners"].items():
        T.append(f"| {k} | {c['label']} | {100 * c['mean_gain']:+.1f} | {res['share_of_V-17f_gain'][k]:.2f} | "
                 + (f"{g(c['V_0_minus_R'])} | {g(c['V_1_minus_R'])} | {100 * c['t17_at_the_name']:.1f} |" if "V_0_minus_R" in c
                    else "four fits: " + ", ".join(f"{100 * v:+.1f}" for v in c["V_minus_better_R"].values()) + " | | |") + f" {json.dumps(c['tokens_per_value'])} |")
    T += ["", "| asked of the bare model | attribute | names | yes | completes the name | both | mean yes margin |", "|---|---|---|---|---|---|---|"]
    for s, d in res["known_name_readings"].items():
        for at, r in d.items():
            T.append(f"| {s} | {at} | {r['n']} | {r['yes']} | {r['done']} | {r['both']} | {r['mean_yes_margin']} |")
    T += ["", "| split by tokens (record's gain over R at the name) | fit | fewer tokens | more tokens | fewer minus more | facts |", "|---|---|---|---|---|---|"]
    for k, d in res["by_tokens"].items():
        for v in ("V_0", "V_1"):
            if d and v in d:
                T.append(f"| {k} | {v} | {g(d[v]['few'])} | {g(d[v]['more'])} | {g(d[v]['few_minus_more'])} | {d['facts']['few']}, {d['facts']['more']} |")
        if not d or "V_0" not in d:
            T.append(f"| {k} | | {json.dumps(d)} | | | |")
    open(os.path.join(HERE, "results", pre + "tables.md"), "w").write("\n".join(T) + "\n")
    print("joint:", res["joint"], "|", {k: (c["label"], c["mean_gain"]) for k, c in res["corners"].items()})
    print("joint2 exit 0")


if __name__ == "__main__":
    main()
