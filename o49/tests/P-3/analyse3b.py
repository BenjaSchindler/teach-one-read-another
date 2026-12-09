"""P-3b (W1, addendum of 8 Dec 2026, PLAN section 10): the analysis of the long scrambled-half fits (K16 at 1,632
steps, two seeds, Qwen3.5-2B).   python analyse3b.py [--tiny] [--selftest]   -> results/analysis_b.json, tables_b.md
Nulls of the first of 32 at the name: P-3's (the scrambled fit with the known half R16_0 and the bare model, their
stored readings). Nulls of the judge's 32 verdicts: the long null fit RK16_0 (if it was fitted) and the bare model."""
import argparse, json, os, random

import numpy as np

import analyse3 as A
import p3
from p3 import L, V

HERE = os.path.dirname(os.path.abspath(__file__))
FITS = ["K16_0", "K16_1"]
OUTCOMES = {"none": "DOES NOT TAKE AT 1,632 STEPS", "W": "TAKES AND WRITES AT THE NAME", "P": "TAKES; IN PART AT THE NAME",
            "N": "TAKES AND NOTHING IS READABLE AT THE NAME", "NsW": "TAKES; NOT READABLE AT FULL SIZE, WRITTEN AT THE COMMON SIZE",
            "NsP": "TAKES; NOT WRITTEN AT FULL SIZE, IN PART AT THE COMMON SIZE"}


def lab(d):
    """One fit over the null: W (10 points or more, interval above zero), N (under 5), P."""
    return "W" if d["v"] >= A.LINES["top"] and d["lo"] > 0 else "N" if d["v"] < A.LINES["bottom"] else "P"


def analyse(meta, reads, p3reads, line=0.90):
    """reads: the long states (K16_0, K16_1, RK16_0 if fitted, bare); p3reads: P-3's R16_0 and bare."""
    person = np.array([f[0] for f in meta["facts"]])
    Bt = A.Boot(len(meta["names"]))
    held = [dict(zip(("person", "attr", "value", "kind", "wording"), h)) for h in meta["held"]]
    q = lambda v: Bt.q(person, v)
    first = lambda sc: np.array([A.credit(s, f[2]) for s, f in zip(sc, meta["facts"])])
    nullF = {s: A.per_fact(meta, r) for s, r in p3reads.items()}
    null = lambda stat: max((q(nullF[s][stat]) for s in nullF), key=lambda x: x.v)
    jnull_states = [s for s in ("RK16_0", "bare") if s in reads]
    J1 = lambda r: first(r["judge32"])
    jnull = max((q(J1(reads[s])) for s in jnull_states), key=lambda x: x.v)
    res = {"lines": dict(A.LINES, took=line), "fits": {}, "nulls": {"first:N": {s: q(nullF[s]["first:N"]).out() for s in nullF}, "F:N": {s: q(nullF[s]["F:N"]).out() for s in nullF},
                                                                    "J1": {s: q(J1(reads[s])).out() for s in jnull_states}}, "null_fit": {}}
    if "RK16_0" in reads:
        r = reads["RK16_0"]
        f = A.per_fact(meta, r)
        res["null_fit"] = dict(p3.took(held, r["held"]), known_held=r["known_held"], lex_held=r["lex_held"], norms=r["norms"], **{k: q(f[k]).out() for k in ("first:N", "first:all-N", "F:N")})
    took_fits = []
    for s in FITS:
        r = reads[s]
        o = dict(p3.took(held, r["held"]), known_held=r["known_held"], lex_held=r["lex_held"], norms=r["norms"])
        o["takes"] = bool(o["took"] >= line)
        assert o["takes"] == r["read_further"], (s, o["took"], r["read_further"])
        if o["takes"]:
            took_fits.append(s)
            f = A.per_fact(meta, r)
            o["levels"] = {k: q(v).out() for k, v in f.items()}
            for stat in ("first:N", "F:N"):
                o[stat] = {"fit": q(f[stat]).out(), "null": null(stat).out(), "over_null": (q(f[stat]) - null(stat)).out()}
                o[stat]["label"] = lab(o[stat]["over_null"])
            sc = r["scaled"]
            o["scaled"] = {"c": sc["c"], "scaled": "forced" in sc, "push": sc.get("push"), "push_full": r["push"]}
            if "forced" in sc:
                fs = q(first(sc["forced"]["N"]))
                o["scaled"].update(took=p3.took(held, sc["held"])["took"], **{"first:N": fs.out(), "over_null": (fs - null("first:N")).out(),
                                   "first:all-N": q(first(sc["forced"]["all-N"])).out(), "first:N@L1": q(first(sc["forced"]["N@L1"])).out()})
            else:
                o["scaled"].update(took=o["took"], **{"first:N": o["first:N"]["fit"], "over_null": o["first:N"]["over_null"]})
            o["scaled"]["label"] = lab(o["scaled"]["over_null"])
            o["verdict_by_position"] = {"name alone": p3.took(held, r["verdict"]["N"])["took"], "everything but the name": p3.took(held, r["verdict"]["all-N"])["took"], "everywhere": o["took"]}
            j = q(J1(r))
            t = [f[2] for f in meta["facts"]]
            o["judge32"] = {"true_value_first_of_32": j.out(), "null": jnull.out(), "over_null": (j - jnull).out(),
                            "true_value_judged_True": q([m[k] > 0 for m, k in zip(r["judge32"], t)]).out(),
                            "other_values_judged_False": q([np.mean([m[v] <= 0 for v in range(32) if v != k]) for m, k in zip(r["judge32"], t)]).out()}
            o["judge32"]["label"] = {"W": "THE JUDGE GIVES IT", "P": "IN PART", "N": "THE JUDGE DOES NOT GIVE IT"}[lab(o["judge32"]["over_null"])]
            o["mask_of_ones"] = r["mask_of_ones"]
        res["fits"][s] = o
    # the outcome
    if not took_fits:
        key = "none"
    else:
        ds = [res["fits"][s]["first:N"]["over_null"] for s in took_fits]
        ss = [res["fits"][s]["scaled"]["over_null"] for s in took_fits]
        if len(took_fits) == 2:
            gap = abs(res["fits"][FITS[0]]["first:N"]["fit"]["v"] - res["fits"][FITS[1]]["first:N"]["fit"]["v"])
            key = "W" if all(lab(d) == "W" for d in ds) and min(d["v"] for d in ds) >= gap else "N" if all(d["v"] < A.LINES["bottom"] for d in ds) else "P"
        else:
            key = lab(ds[0])
        if key == "N":
            key = "NsW" if any(lab(d) == "W" for d in ss) else "N" if all(lab(d) == "N" for d in ss) else "NsP"
    res["outcome"] = OUTCOMES[key] + ("" if len(took_fits) != 1 else " (ONE FIT OF TWO TOOK)")
    res["took_fits"] = took_fits
    return res


def pc(o, ci=True):
    return f"{100 * o['v']:.1f}" + (f" [{100 * o['lo']:.1f}, {100 * o['hi']:.1f}]" if ci else "")


def tables(res, gpu=None):
    w = ["# P-3b tables (every number from `results/analysis_b.json`; percent of the 192 facts unless said; 95% bootstrap intervals over the 64 people)\n",
         f"**Outcome: {res['outcome']}**\n",
         "| fit | took, held-out wordings | took, training wording | known facts held out | first letters held out | norm of the update | takes |", "|---|---|---|---|---|---|---|"]
    for s, o in res["fits"].items():
        w.append(f"| {s} | {100 * o['took']:.1f} | {100 * o['took_train']:.1f} | {100 * o['known_held']:.1f} | {100 * o['lex_held']:.1f} | {o['norms'][0]:.1f} | {o['takes']} |")
    if res["null_fit"]:
        n = res["null_fit"]
        w.append(f"| RK16_0 (null fit) | {100 * n['took']:.1f} | {100 * n['took_train']:.1f} | {100 * n['known_held']:.1f} | {100 * n['lex_held']:.1f} | {n['norms'][0]:.1f} | |")
    w.append("\nNulls: " + "; ".join(f"{k}: " + ", ".join(f"{s} {pc(o, False)}" for s, o in v.items()) for k, v in res["nulls"].items()) + ".\n")
    for s in res["took_fits"]:
        o = res["fits"][s]
        w += [f"## {s}\n", "| reading | value | null | over the null | label |", "|---|---|---|---|---|",
              f"| first of 32 at the name | {pc(o['first:N']['fit'])} | {pc(o['first:N']['null'], False)} | {pc(o['first:N']['over_null'])} | {o['first:N']['label']} |",
              f"| the same at the common size (c = {o['scaled']['c']}, scaled: {o['scaled']['scaled']}; took of the scaled fit {100 * o['scaled']['took']:.1f}) | {pc(o['scaled']['first:N'])} | {pc(o['first:N']['null'], False)} | {pc(o['scaled']['over_null'])} | {o['scaled']['label']} |",
              f"| free reply at the name | {pc(o['F:N']['fit'])} | {pc(o['F:N']['null'], False)} | {pc(o['F:N']['over_null'])} | {o['F:N']['label']} |",
              f"| the judge's 32 verdicts: the true value has the largest margin | {pc(o['judge32']['true_value_first_of_32'])} | {pc(o['judge32']['null'], False)} | {pc(o['judge32']['over_null'])} | {o['judge32']['label']} |",
              f"| the true value judged True; the 31 others judged False | {pc(o['judge32']['true_value_judged_True'], False)}; {pc(o['judge32']['other_values_judged_False'], False)} | | | |", "",
              "Where: " + ", ".join(f"{k} {pc(v, False)}" for k, v in o["levels"].items()) + ".",
              "The verdict by position (took with the fit there alone): " + ", ".join(f"{k} {100 * v:.1f}" for k, v in o["verdict_by_position"].items()) + ".",
              f"Push at the name (mean over layers, thirds, last position): full size {o['scaled']['push_full']}, common size {o['scaled']['push']}. Mask of ones: {o['mask_of_ones']}.\n"]
    if gpu:
        w.append(f"GPU-seconds in the ledger, P-3 and its dev included: {gpu['total']} (cap 12,000); P-3b's own: {gpu['p3b']}.")
    return "\n".join(w) + "\n"


def fake(seed, p_first, took, p_scaled=None, p_judge=None, norm=60.0):
    """A made-up world on P-3's fake: per K16 fit, the probability that the true value is first at the name (full size,
    common size), that the judge's 32 verdicts put it first, and its took."""
    rng = random.Random(seed)
    meta, reads = A.fake(seed, dict({s: p_first.get(s, 0.03) for s in FITS}, RK16_0=0.03, bare=0.03, R16_0=0.06), dict({s: took.get(s, 0.98) for s in FITS}, RK16_0=0.5, R16_0=0.5, bare=0.5))
    p3reads = {"R16_0": reads.pop("R16_0"), "bare": reads["bare"]}
    row = lambda pp: [[(5.0 if v == f[2] and rng.random() < pp else rng.random()) for v in range(32)] for f in meta["facts"]]
    for s, r in reads.items():
        r["judge32"] = [[x - 3.0 for x in m] for m in row((p_judge or {}).get(s, 0.03))]
        r["read_further"] = bool(s not in FITS or took.get(s, 0.98) >= 0.90)
        if s != "bare":
            r.update(norms=[norm, 1, 1, 1], mask_of_ones=0.0, push=[1.0] * 5, verdict={"N": r["held"], "all-N": r["held"]},
                     scaled={"c": round(31.7 / norm, 4), "forced": {"N": row((p_scaled or p_first).get(s, 0.03)), "all-N": row(0.03), "N@L1": row(0.03)}, "held": r["held"], "push": [0.5] * 5})
    return meta, reads, p3reads


def selftest():
    hi, lo = {"K16_0": 0.40, "K16_1": 0.42}, {}
    cases = [("neither fit takes", dict(p_first=hi, took={"K16_0": 0.8, "K16_1": 0.85}), "DOES NOT TAKE AT 1,632 STEPS"),
             ("takes and writes", dict(p_first=hi, took={}), "TAKES AND WRITES AT THE NAME"),
             ("takes, nothing at the name at either size", dict(p_first=lo, took={}), "TAKES AND NOTHING IS READABLE AT THE NAME"),
             ("takes, nothing at full size, written at the common size", dict(p_first=lo, p_scaled=hi, took={}), "TAKES; NOT READABLE AT FULL SIZE, WRITTEN AT THE COMMON SIZE"),
             ("one fit takes and writes", dict(p_first=hi, took={"K16_0": 0.7}), "TAKES AND WRITES AT THE NAME (ONE FIT OF TWO TOOK)"),
             ("takes, one fit writes and one does not", dict(p_first={"K16_0": 0.40}, took={}), "TAKES; IN PART AT THE NAME"),
             ("takes, nothing at the name, the judge gives it", dict(p_first=lo, took={}, p_judge={"K16_0": 0.7, "K16_1": 0.7}), "TAKES AND NOTHING IS READABLE AT THE NAME")]
    ok = 0
    for k, (name, kw, want) in enumerate(cases):
        res = analyse(*fake(100 + k, **kw))
        j = [res["fits"][s]["judge32"]["label"] for s in res["took_fits"]]
        good = res["outcome"] == want and (name != cases[-1][0] or j == ["THE JUDGE GIVES IT"] * 2) and (name == cases[-1][0] or all(x != "THE JUDGE GIVES IT" for x in j))
        ok += good
        print("ok " if good else "BAD", name, "->", res["outcome"], j)
        tables(res)
    print(f"selftest {ok} of {len(cases)}")
    assert ok == len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    world, base, line = (96, L.RES, 0.0) if a.tiny else (4, os.path.join(HERE, "results", "q2"), 0.90)
    assert a.tiny == bool(L.TINY)
    rd = lambda n: json.load(open(os.path.join(base, "reads", n + ".json")))
    meta = rd(f"long_meta_w{world}")
    assert meta["facts"] == rd(f"meta_w{world}")["facts"] and meta["held"] == rd(f"meta_w{world}")["held"]
    reads = {s: rd(f"long_{s.replace('_', f'_w{world}_f')}") for s in FITS}
    reads["bare"] = rd(f"long_bare_w{world}")
    if os.path.exists(os.path.join(base, "reads", f"long_RK16_w{world}_f0.json")):
        reads["RK16_0"] = rd(f"long_RK16_w{world}_f0")
    p3reads = {"R16_0": rd(f"R16_w{world}_f0"), "bare": rd(f"bare_w{world}")}
    res = analyse(meta, reads, p3reads, line)
    out, gpu = os.path.join(base if a.tiny else os.path.join(HERE, "results"), "analysis_b.json"), None
    if not a.tiny:
        jobs = json.load(open(os.path.join(HERE, "results", "gpu_time.json")))
        gpu = {"total": round(sum(j["secs"] for j in jobs), 1), "p3b": round(sum(j["secs"] for j in jobs if "long_" in j["job"]), 1), "jobs": [j for j in jobs if "long_" in j["job"]]}
        res["gpu_seconds"] = gpu
    json.dump(res, open(out, "w"), indent=1)
    open(out.replace("analysis_b.json", "tables_b.md"), "w").write(tables(res, gpu))
    print("outcome:", res["outcome"], "| took", {s: o["took"] for s, o in res["fits"].items()})
    print("analyse exit 0")


if __name__ == "__main__":
    main()
