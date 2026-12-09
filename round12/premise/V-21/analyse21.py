"""V-21: every number of the result. Reads results/<model>/reads/<group>.json, writes results/analysis.json
(the CPU code test: results/tiny_q4/analysis.json).

    python analyse21.py            the analysis
    python analyse21.py --selftest planted worlds through the same functions (no model, no reading)

A unit is one item under one fit (FJ: two fits, so two units per fact; the bootstrap draws facts). An intact-correct
unit is right with no cut. The share kept by an arm = intact-correct units still right under the arm / intact-correct
units. Intervals: 2,000 bootstrap draws of the items, 2.5 and 97.5 centiles, the same draws for every arm of a group.
Right: W, FV, C: the greedy reply holds an accepted answer (the matcher of items21); FJ: the true value's first token
scores strictly above the other 31 at the forced start.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = os.environ.get("V17_TINY") == "1"
BASE = os.path.join(HERE, "results", "tiny_q4" if TINY else "q4")
OUT = os.path.join(BASE, "analysis.json") if TINY else os.path.join(HERE, "results", "analysis.json")
LEDGER = os.path.join(HERE, "results", "gpu_time.json")

# ---- frozen by PLAN.md -------------------------------------------------------------------------------------------
NULL_MIN = 0.85        # every all-layer null keeps at least this share
TOOK_MAX = 0.10        # the joint cut at the name keeps at most this share
TOOK_MAX_C = 0.25      # the reference group: one of eight rows by chance is 12.5%
MIN_INTACT = 60        # intact-correct units a group needs
LOW, LOW_HI = 0.30, 0.40      # "removes most": keeps at most LOW, upper end under LOW_HI
HIGH, HIGH_LO = 0.70, 0.60    # "leaves most": keeps at least HIGH, lower end above HIGH_LO
DRAWS, SEED = 2000, 21
SENTENCE = {
    "RECURRENT": "In this hybrid the fact goes from the name's tokens to the answer through the recurrent state: with the name's writes into the state cut, most right answers are lost, and with attention to the name cut, most stay.",
    "ATTENTION": "In this hybrid the fact goes from the name's tokens to the answer through the softmax attention layers: with attention to the name cut, most right answers are lost, and with the name's writes into the recurrent state cut, most stay.",
    "REDUNDANT": "Either wire is enough: with one of them cut at the name most right answers stay, and with both cut they are lost.",
    "BOTH NEEDED": "Neither wire is enough alone: with either one cut at the name most right answers are lost.",
    "NOT READABLE": "The cuts took and the nulls held, but the shares kept do not separate the wires by the frozen lines; the numbers are reported and no wire is named.",
    "NOT A TEST": "A validity line failed; nothing is said about the wires for this group.",
}
# -------------------------------------------------------------------------------------------------------------------

WIRES = ("R", "A", "RA")


def arms(group):
    out = ["intact"]
    for site in ("name", "null") + (("row", "rownull") if group == "C" else ()):
        out += [f"{site}|{w}|all" for w in WIRES]
        if group != "C":
            out += [f"{site}|{w}|third{t}" for t in (1, 2, 3) for w in ("R", "A")]
    return out


def units(group, res):
    """-> right[arm] (bool per unit), lp[arm], top[arm], cluster (item index per unit), meta (per unit)."""
    items = res["items"]
    right, lp, top, cl = {}, {}, {}, []
    for fit, run in res["runs"].items():
        assert set(arms(group)) <= set(run["arms"]), (group, fit, sorted(set(arms(group)) - set(run["arms"])))
        for arm in arms(group):
            rows = run["arms"][arm]
            assert len(rows) == len(items), (group, fit, arm, len(rows), len(items))
            if group == "FJ":
                ok = []
                for it, r in zip(items, rows):
                    j = it["cols"].index(it["tgt"])
                    ok.append(r["s"][j] > max(x for k, x in enumerate(r["s"]) if k != j))
            else:
                ok = [bool(r["right"]) for r in rows]
            right.setdefault(arm, []).extend(ok)
            lp.setdefault(arm, []).extend(float(r.get("lp", "nan")) if r.get("lp") is not None else float("nan") for r in rows)
            top.setdefault(arm, []).extend(int(r["top"]) for r in rows)
        cl.extend(range(len(items)))
    return ({a: np.array(v, bool) for a, v in right.items()}, {a: np.array(v, float) for a, v in lp.items()},
            {a: np.array(v) for a, v in top.items()}, np.array(cl), items)


def draws(n_items):
    return np.random.default_rng(SEED).integers(0, n_items, (DRAWS, n_items))


def ratio(num, den, cl, n_items, idx):
    """sum(num) / sum(den) over units, with the interval from draws of the items. -> (value, low, high) or None."""
    if den.sum() == 0:
        return None
    nc, dc = np.bincount(cl, num.astype(float), n_items), np.bincount(cl, den.astype(float), n_items)
    d = dc[idx].sum(1)
    b = np.where(d > 0, nc[idx].sum(1) / np.maximum(d, 1e-9), np.nan)
    return [round(float(num.sum() / den.sum()), 4), round(float(np.nanpercentile(b, 2.5)), 4), round(float(np.nanpercentile(b, 97.5)), 4)]


def kept_table(right, lp, top, cl, n_items, idx, names, sel=None):
    base = right["intact"] if sel is None else right["intact"] & sel
    out = {}
    for a in names:
        k = ratio(right[a] & base, base, cl, n_items, idx)
        if k is None:
            out[a] = None
            continue
        row = {"kept": k[0], "lo": k[1], "hi": k[2], "kept_n": int((right[a] & base).sum())}
        if sel is None:
            row["first_token_same"] = round(float((top[a] == top["intact"])[base].mean()), 4)
            d = np.where(base, lp[a] - lp["intact"], 0.0)
            if not np.isnan(d[base]).any():
                m = ratio(d, base, cl, n_items, idx)
                row["dlogp"], row["dlogp_lo"], row["dlogp_hi"] = m
        out[a] = row
    return out


def diff(right, cl, n_items, idx, a, b):
    """kept(a) - kept(b), paired, with its interval."""
    base = right["intact"]
    nc = lambda x: np.bincount(cl, (right[x] & base).astype(float), n_items)
    dc = np.bincount(cl, base.astype(float), n_items)
    d = np.maximum(dc[idx].sum(1), 1e-9)
    bs = (nc(a)[idx].sum(1) - nc(b)[idx].sum(1)) / d
    v = ((right[a] & base).sum() - (right[b] & base).sum()) / max(base.sum(), 1)
    return [round(float(v), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def label(t, n_intact, site="name", null="null", took=TOOK_MAX):
    """The frozen rule. t: the kept table. -> (label, validity dict)."""
    val = {"intact_correct": int(n_intact), "enough_intact": bool(n_intact >= MIN_INTACT)}
    if not val["enough_intact"]:
        return "NOT A TEST", dict(val, failed="fewer than %d intact-correct units" % MIN_INTACT)
    val["nulls_kept"] = {w: t[f"{null}|{w}|all"]["kept"] for w in WIRES}
    val["nulls_hold"] = bool(min(val["nulls_kept"].values()) >= NULL_MIN)
    val["joint_kept"] = t[f"{site}|RA|all"]["kept"]
    val["took"] = bool(val["joint_kept"] <= took)
    if not val["nulls_hold"]:
        return "NOT A TEST", dict(val, failed="a null keeps under %.0f%%" % (100 * NULL_MIN))
    if not val["took"]:
        return "NOT A TEST", dict(val, failed="the joint cut keeps over %.0f%%" % (100 * took))
    r, a = t[f"{site}|R|all"], t[f"{site}|A|all"]
    low = lambda x: x["kept"] <= LOW and x["hi"] < LOW_HI
    high = lambda x: x["kept"] >= HIGH and x["lo"] > HIGH_LO
    if low(r) and high(a):
        return "RECURRENT", val
    if low(a) and high(r):
        return "ATTENTION", val
    if high(r) and high(a):
        return "REDUNDANT", val
    if low(r) and low(a):
        return "BOTH NEEDED", val
    return "NOT READABLE", val


def group(name, res):
    right, lp, top, cl, items = units(name, res)
    n_items = len(items)
    idx = draws(n_items)
    base = right["intact"]
    out = {"items": n_items, "units": int(len(cl)), "fits": list(res["runs"]), "intact_correct": int(base.sum()),
           "intact_share": round(float(base.mean()), 4), "arms": kept_table(right, lp, top, cl, n_items, idx, arms(name))}
    t = out["arms"]
    if name == "C":
        out["sites"] = {}
        for site, null in (("name", "null"), ("row", "rownull")):
            lab, val = label(t, base.sum(), site, null, TOOK_MAX_C)
            out["sites"][site] = {"reference_label": lab, "validity": val, "A_minus_R": diff(right, cl, n_items, idx, f"{site}|A|all", f"{site}|R|all")}
    else:
        lab, val = label(t, base.sum())
        out["label"], out["validity"], out["sentence"] = lab, val, SENTENCE[lab]
        out["A_minus_R"] = diff(right, cl, n_items, idx, "name|A|all", "name|R|all")
        out["net_of_null"] = {w: diff(right, cl, n_items, idx, f"null|{w}|all", f"name|{w}|all") for w in WIRES}
        # the kill line of H3-C1's open half, read on this group
        if lab == "NOT A TEST":
            out["kill"] = {"reads": False, "why": val["failed"]}
        else:
            r_high = t["name|R|all"]["kept"] >= HIGH
            a_as_much = out["A_minus_R"][1] <= 0
            out["kill"] = {"reads": True, "dead": bool(r_high or a_as_much), "R_cut_keeps_70_or_more": bool(r_high),
                           "A_cut_removes_as_much_as_R_cut": bool(a_as_much), "crossed_form_holds": lab == "RECURRENT"}
        out["thirds"] = {}
        for th in (1, 2, 3):
            for w in ("R", "A"):
                a, n = t[f"name|{w}|third{th}"], t[f"null|{w}|third{th}"]
                if a is None:
                    continue
                out["thirds"][f"third{th}|{w}"] = {"kept": a["kept"], "lo": a["lo"], "hi": a["hi"], "null_kept": n["kept"], "null_holds": bool(n["kept"] >= NULL_MIN),
                                                   "net_of_null": diff(right, cl, n_items, idx, f"null|{w}|third{th}", f"name|{w}|third{th}")}
    # beside: by where the clause sits, by relation, by the name's length (descriptive)
    main = [f"{s}|{w}|all" for s in (("name", "null", "row", "rownull") if name == "C" else ("name", "null")) for w in WIRES]
    meta = lambda key: np.array([str(items[c].get(key)) for c in cl])
    splits = {"place": meta("place")}
    if name == "W":
        splits["relation"] = meta("rel")
        splits["name_tokens"] = np.array([{2: "2-3", 3: "2-3", 4: "4-5", 5: "4-5"}.get(items[c]["n"], "6+") for c in cl])
        med = float(np.median([it["dist"] for it in items]))
        splits["name_to_answer"] = np.array(["at most %d tokens" % med if items[c]["dist"] <= med else "over %d tokens" % med for c in cl])
    if name in ("FV", "FJ"):
        splits["attribute"] = meta("attr")
    if len(res["runs"]) > 1:
        splits["fit"] = np.repeat(np.array(list(res["runs"])), n_items)
    out["beside"] = {}
    for key, col in splits.items():
        out["beside"][key] = {}
        for v in sorted(set(col)):
            sel = col == v
            out["beside"][key][v] = dict(intact_correct=int((base & sel).sum()), **{a: (lambda r: None if r is None else [r["kept"], r["lo"], r["hi"]])(x)
                                                                                     for a, x in kept_table(right, lp, top, cl, n_items, idx, main, sel).items()})
    if "selection" in res:
        out["selection"] = {k: v for k, v in res["selection"].items() if k != "sample"}
    return out


def analyse(reads):
    out = {"frozen": {"null_min": NULL_MIN, "took_max": TOOK_MAX, "took_max_reference_group": TOOK_MAX_C, "min_intact": MIN_INTACT, "low": [LOW, LOW_HI],
                      "high": [HIGH, HIGH_LO], "draws": DRAWS, "seed": SEED}, "groups": {}}
    for g in ("W", "FV", "FJ", "C"):
        p = os.path.join(reads, g + ".json")
        if os.path.exists(p):
            out["groups"][g] = group(g, json.load(open(p)))
    G = out["groups"]
    if "FV" in G and "FJ" in G:
        a, b = G["FV"]["label"], G["FJ"]["label"]
        out["F"] = {"label": a if a == b else "SPLIT", "FV": a, "FJ": b}
    out["kill_line"] = {g: G[g]["kill"] for g in ("W", "FV", "FJ") if g in G}
    if os.path.exists(LEDGER) and not TINY:
        led = json.load(open(LEDGER))
        out["gpu_seconds"] = {"total": round(sum(r["secs"] for r in led), 1), "jobs": [[r["job"], r["secs"]] for r in led]}
    return out


# ---- self-test: planted worlds -------------------------------------------------------------------------------------
def fake(g, p, n=300, intact=0.95, fits=("bare",), seed=0):
    """A reading in which an intact-correct unit stays right under arm x with probability p[x] (p["*"] otherwise)."""
    rng = np.random.default_rng(seed)
    items = [{"place": "before" if i % 2 else "after", "rel": "r%d" % (i % 3), "attr": "a%d" % (i % 3), "n": 2 + i % 6, "dist": 5 + i % 9, "cols": list(range(32)), "tgt": 0} for i in range(n)]
    runs = {}
    for fit in fits:
        ok0 = rng.random(n) < intact
        run = {"arms": {}}
        for a in arms(g):
            pa = 1.0 if a == "intact" else p.get(a, p.get(a.split("|")[0] + "|*", p["*"]))
            ok = ok0 & (rng.random(n) < pa)
            if g == "FJ":
                run["arms"][a] = [{"s": [1.0 if o else 0.0] + [0.5] + [0.0] * 30, "top": 0 if o else 1, "lp": -0.1 if o else -3.0} for o in ok]
            else:
                run["arms"][a] = [{"right": bool(o), "reply": "", "top": 0 if o else 1, "lp": -0.1 if o else -3.0} for o in ok]
        runs[fit] = run
    return {"items": items, "runs": runs}


def selftest():
    nul = {"null|*": 0.97}
    worlds = {
        "RECURRENT": dict(nul, **{"name|R|all": 0.05, "name|A|all": 0.95, "name|RA|all": 0.02, "*": 0.6}),
        "ATTENTION": dict(nul, **{"name|R|all": 0.95, "name|A|all": 0.05, "name|RA|all": 0.02, "*": 0.6}),
        "REDUNDANT": dict(nul, **{"name|R|all": 0.90, "name|A|all": 0.90, "name|RA|all": 0.03, "*": 0.9}),
        "BOTH NEEDED": dict(nul, **{"name|R|all": 0.10, "name|A|all": 0.10, "name|RA|all": 0.02, "*": 0.5}),
        "NOT READABLE": dict(nul, **{"name|R|all": 0.50, "name|A|all": 0.50, "name|RA|all": 0.03, "*": 0.7}),
        "NOT READABLE (one wire graded)": dict(nul, **{"name|R|all": 0.05, "name|A|all": 0.55, "name|RA|all": 0.02, "*": 0.7}),
        "NOT A TEST (nothing: the cuts do not act)": dict(nul, **{"*": 0.97}),
        "NOT A TEST (the joint cut leaves 40%)": dict(nul, **{"name|R|all": 0.05, "name|A|all": 0.95, "name|RA|all": 0.40, "*": 0.6}),
        "NOT A TEST (a null keeps 70%)": {"null|*": 0.97, "null|R|all": 0.70, "name|R|all": 0.05, "name|A|all": 0.95, "name|RA|all": 0.02, "*": 0.6},
    }
    bad = 0
    for want, p in worlds.items():
        for g, kw in (("W", {}), ("FV", {"n": 192}), ("FJ", {"n": 192, "fits": ("f0", "f1")})):
            got = group(g, fake(g, p, **kw))
            ok = got["label"] == want.split(" (")[0]
            bad += not ok
            k = got["kill"]
            print(f"{'ok ' if ok else 'BAD'} {g:2s} planted {want:42s} -> {got['label']:12s} R {got['arms']['name|R|all']['kept']:.2f} A {got['arms']['name|A|all']['kept']:.2f} "
                  f"RA {got['arms']['name|RA|all']['kept']:.2f} kill {k.get('dead', 'no reading')}")
            want_dead = {"RECURRENT": False, "ATTENTION": True, "REDUNDANT": True, "BOTH NEEDED": True, "NOT READABLE": True}.get(want)
            if want_dead is not None and k.get("dead") != want_dead:
                bad += 1
                print("BAD kill line", g, want, k)
    few = group("W", fake("W", worlds["RECURRENT"], n=300, intact=0.1))
    print("few intact ->", few["label"], few["validity"].get("failed"))
    bad += few["label"] != "NOT A TEST"
    c = group("C", fake("C", {"null|*": 0.97, "rownull|*": 0.95, "name|R|all": 0.9, "name|A|all": 0.1, "name|RA|all": 0.12, "row|R|all": 0.95, "row|A|all": 0.05, "row|RA|all": 0.02, "*": 0.5}, n=150))
    print("C reference:", {s: v["reference_label"] for s, v in c["sites"].items()})
    bad += c["sites"]["name"]["reference_label"] != "ATTENTION" or c["sites"]["row"]["reference_label"] != "ATTENTION"
    # the interval covers the planted share
    t = group("W", fake("W", worlds["NOT READABLE"], seed=3))["arms"]["name|R|all"]
    bad += not (t["lo"] < 0.5 < t["hi"])
    print("selftest", "exit 0" if not bad else f"FAILED ({bad})")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(1 if selftest() else 0)
    res = analyse(os.path.join(BASE, "reads"))
    json.dump(res, open(OUT, "w"), indent=1)
    for g, v in res["groups"].items():
        t = v["arms"]
        line = "  ".join(f"{a.replace('|all', '')} {t[a]['kept']:.3f}" for a in t if a.endswith("|all") and t[a])
        print(f"{g}: intact {v['intact_correct']}/{v['units']}  {v.get('label', v.get('sites') and {s: x['reference_label'] for s, x in v['sites'].items()})}  {line}")
    print("kill line:", res["kill_line"], " F:", res.get("F"))
    print("analysis exit 0 ->", OUT)
