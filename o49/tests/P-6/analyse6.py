"""P-6 (W1): the comparisons.   python analyse6.py [--tiny RUN] [--selftest]   -> results/analysis6.json, results/tables6.md
(with V17_MODEL=q2; `analyse.py --worlds 4,5 --ref none` has run before and wrote the 2B's own labels by V-17f's lines)

size       Qwen3.5-2B against Qwen3.5-4B on the same people (worlds 4 and 5; the 4B from W4's stored readings of
           V-17f, read only): per reading, the 4B's gain minus the 2B's, paired over the 64 people of each world, the
           two worlds pooled; V-17h's seed-spread rule on the per-fit gains; the label needs both.
reference  the value-loss fit with the known-fact half (TK) on the 4B, world 4, against W4's value-loss fit T17 on the
           same people, and the verdict fits as a share of each.
models     from every test's analysis file on worlds 4 and 5: per model and fit, the gain at the name, the free-reply
           gain, both as a share of the value-loss fit's own; the two gains against each other over all fits.
Gains are V minus the world's R (the better R where a world has two), as in every one of these tests."""
import argparse, json, os

import numpy as np

import analyse as A
from b17 import L

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VS = A.VS
READ = {"free_name": ("F:N", "the free reply at the name alone"), "record": ("A:N", "first of 32 at the name alone"),
        "everywhere": ("A:all", "first of 32, the fit everywhere"), "share": (None, "the free reply at the name as a share of the value-loss fit's own")}
OTHERS = [("Qwen3.5-4B", "round11/premise/V-17f/results/q4/analysis.json"), ("Qwen3.5-9B", "round11/premise/V-17h/results/q9/analysis.json"),
          ("gemma-4-E2B", "round11/premise/V-17g/results/g2/analysis.json"), ("granite-4.1-3b", "o49/tests/P-1/results/r3/analysis.json"),
          ("Olmo-3-7B", "o49/tests/P-1b/results/o7/analysis.json")]
T_SEEN, T_LEARNED = 0.10, 0.90


def stats_seed(meta, rd, seed):
    """A.stats with the bootstrap draws of that seed (one seed per world, the same for both models: paired within a
    world, independent between worlds)."""
    orig = A.Boot
    A.Boot = lambda n: orig(n, seed)
    try:
        return A.stats(meta, rd)
    finally:
        A.Boot = orig


def gain(F, key, v):
    """One verdict fit's quantity for a reading: V minus the world's R, or for `share` the free-reply gain over the
    value-loss fit's own (the mean of R is the null of both, as in V-17f's ratio)."""
    if key == "share":
        n = A.null(F, "F:N", "mean")
        return (F[v]["F:N"] - n) / (F["T17_0"]["F:N"] - n)
    return F[v][READ[key][0]] - A.null(F, READ[key][0])


def size_label(pooled, per_world, c2, c4):
    """pooled: {v, lo, hi} of 4B minus 2B; per_world: the point differences; c2, c4: per-fit cells {w:V_k: value}."""
    worlds = sorted({c.split(":")[0] for c in c2})
    spread = lambda x: max(abs(x[f"{w}:V_0"] - x[f"{w}:V_1"]) for w in worlds)
    m2, m4 = float(np.mean(list(c2.values()))), float(np.mean(list(c4.values())))
    margin, diff = max(spread(c2), spread(c4)), m4 - m2
    up = pooled["lo"] > 0 and diff > margin and all(d > 0 for d in per_world)
    down = pooled["hi"] < 0 and diff < -margin and all(d < 0 for d in per_world)
    return {"mean_2B": round(m2, 4), "mean_4B": round(m4, 4), "difference": round(diff, 4), "spread_2B": round(spread(c2), 4), "spread_4B": round(spread(c4), 4), "margin": round(margin, 4),
            "interval_excludes_zero": bool(pooled["lo"] > 0 or pooled["hi"] < 0), "beyond_the_seed_margin": bool(abs(diff) > margin),
            "same_sign_in_every_world": bool(all(d > 0 for d in per_world) or all(d < 0 for d in per_world)),
            "label": "LARGER ON THE 4B" if up else "SMALLER ON THE 4B" if down else "NO DIFFERENCE SHOWN"}


def size(F2, F4, worlds):
    out = {}
    for key in READ:
        per, c2, c4, D = {}, {}, {}, None
        for w in worlds:
            g2, g4 = (gain(F2[w], key, "V_0") + gain(F2[w], key, "V_1")) * 0.5, (gain(F4[w], key, "V_0") + gain(F4[w], key, "V_1")) * 0.5
            d = g4 - g2
            per[f"w{w}"] = {"2B": g2.out(), "4B": g4.out(), "4B minus 2B": d.out()}
            for v in VS:
                c2[f"w{w}:{v}"], c4[f"w{w}:{v}"] = round(gain(F2[w], key, v).v, 4), round(gain(F4[w], key, v).v, 4)
            D = d if D is None else D + d
        D = (D * (1.0 / len(worlds))).out()
        out[key] = dict(per_world=per, pooled=D, cells_2B=c2, cells_4B=c4, **size_label(D, [per[f"w{w}"]["4B minus 2B"]["v"] for w in worlds], c2, c4))
    return out


def ref_label(d):
    return "LOWER" if d["hi"] < 0 else "HIGHER" if d["lo"] > 0 else "NO DIFFERENCE SHOWN"


def ratio_label(rhos, seen):
    return "THE REFERENCE IS NOT AT THE NAME" if not all(seen) else "AS MUCH AS SAYING" if all(x >= A.LINES["high"] for x in rhos) else "A FRACTION" if all(x <= A.LINES["low"] for x in rhos) else "BETWEEN"


def reference(F):
    """One world of the 4B with V_0, V_1, R_0, T17_0 (W4's) and TK_0 (this test's)."""
    out = {"levels": {t: {s: F[t][s].out() for s in ("A:N", "A:all", "F:N", "A:all-N", "A:SPAN")} for t in ("T17_0", "TK_0")}}
    out["TK_learned_its_values"] = bool(F["TK_0"]["A:all"].v >= T_LEARNED)
    nA, nF = A.null(F, "A:N", "mean"), A.null(F, "F:N", "mean")
    g = {t: {"A": F[t]["A:N"] - nA, "F": F[t]["F:N"] - nF} for t in ("T17_0", "TK_0")}
    out["gain"] = {t: {k: q.out() for k, q in x.items()} for t, x in g.items()}
    out["TK_minus_T17"] = {k: (g["TK_0"][k] - g["T17_0"][k]).out() for k in ("A", "F")}
    out["moves"] = {k: ref_label(d) for k, d in out["TK_minus_T17"].items()}
    out["ratio"] = {}
    for t in ("T17_0", "TK_0"):
        cells = {v: {"at_the_name": ((F[v]["A:N"] - nA) / g[t]["A"]).out(), "free_reply": ((F[v]["F:N"] - nF) / g[t]["F"]).out()} for v in VS}
        out["ratio"][t] = {"cells": cells, "label": ratio_label([c["at_the_name"]["v"] for c in cells.values()], [g[t]["A"].v >= T_SEEN] * 2)}
    if not out["TK_learned_its_values"]:
        out["ratio"]["TK_0"]["label"] = "TK DID NOT LEARN ITS VALUES; on the numbers alone: " + out["ratio"]["TK_0"]["label"]
    return out


def model_rows(name, a, worlds):
    """Per verdict fit of a model's analysis file on the worlds asked: the gains and the shares (point values)."""
    rows = []
    for c in a["record"]["cells"]:
        if int(c.split(":")[0][1:]) not in worlds:
            continue
        r = a["ratio"]["T17_0"]["cells"][c]
        rows.append({"model": name, "cell": c, "took": a["took"][c]["v"], "gain_at_the_name": a["record"]["cells"][c]["over_better_R"]["v"], "free_reply_gain": a["free_name"]["cells"][c]["over_better_R"]["v"],
                     "T_gain_at_the_name": r["T_gain"]["v"], "T_free_reply_gain": r["T_free_gain"]["v"], "share_at_the_name": r["ratio"]["v"],
                     "share_free_reply": round(r["V_free_gain"]["v"] / r["T_free_gain"]["v"], 4) if r["T_free_gain"]["v"] else None,
                     "record_label": a["record"]["label"], "free_label": a["free_name"]["label"]})
    return rows


def rank(x):
    o = np.argsort(np.argsort(x)).astype(float)
    for v in set(x):                                          # ties share their mean rank
        m = np.array(x) == v
        o[m] = o[m].mean()
    return o


def models(rows):
    out = {"rows": rows, "per_model": {}}
    for m in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == m]
        mean = lambda k: round(float(np.mean([r[k] for r in rs if r[k] is not None])), 4)
        out["per_model"][m] = {"fits": len(rs), "worlds": sorted({r["cell"].split(":")[0] for r in rs}), **{k: mean(k) for k in ("gain_at_the_name", "free_reply_gain", "share_at_the_name", "share_free_reply")},
                               "free_over_name": round(mean("free_reply_gain") / mean("gain_at_the_name"), 4) if mean("gain_at_the_name") else None}
    x, y = np.array([r["gain_at_the_name"] for r in rows]), np.array([r["free_reply_gain"] for r in rows])
    if len(rows) > 2 and x.std() > 0 and y.std() > 0:
        slope, icpt = np.polyfit(x, y, 1)
        out["free_against_name"] = {"fits": len(rows), "pearson": round(float(np.corrcoef(x, y)[0, 1]), 4), "spearman": round(float(np.corrcoef(rank(x), rank(y))[0, 1]), 4),
                                    "slope": round(float(slope), 4), "intercept": round(float(icpt), 4)}
    return out


def pc(o, ci=True):
    return f"{100 * o['v']:.1f}" + (f" [{100 * o['lo']:.1f}, {100 * o['hi']:.1f}]" if ci else "")


def tables(R):
    w = ["# P-6 tables (every number from `results/analysis6.json`; percent of the 192 facts of a world unless said; 95% bootstrap intervals over people)\n",
         "## 1. Qwen3.5-2B against Qwen3.5-4B on the same people (worlds " + ", ".join(str(x) for x in R["worlds"]) + ")\n",
         "| reading | " + " | ".join(f"world {x}: 2B, 4B, 4B minus 2B" for x in R["worlds"]) + " | pooled 4B minus 2B | per fit 2B | per fit 4B | seed margin | label |", "|---|" + "---|" * (len(R["worlds"]) + 5)]
    for key, (_, title) in READ.items():
        s = R["size"][key]
        w.append(f"| {title} | " + " | ".join(f"{pc(p['2B'], 0)}, {pc(p['4B'], 0)}, {pc(p['4B minus 2B'])}" for p in s["per_world"].values()) + f" | {pc(s['pooled'])} | " +
                 ", ".join(f"{100 * v:.1f}" for v in s["cells_2B"].values()) + " | " + ", ".join(f"{100 * v:.1f}" for v in s["cells_4B"].values()) + f" | {100 * s['margin']:.1f} | **{s['label']}** |")
    w.append("\nThe value-loss fit's own free-reply gain (the share's denominator; line 10 points): " + ", ".join(f"{c} {100 * v:.1f}" for c, v in R["share_reference"].items()) + f". Share readable: {R['share_readable']}.")
    w.append("\nTook of the 2B's verdict fits: " + ", ".join(f"{c} {100 * v:.1f}" for c, v in R["took_2B"].items()) + f". Readable: {R['readable_2B']}.\n")
    if "reference" in R:
        f = R["reference"]
        w += [f"## 2. The value-loss fit with the known-fact half (TK) on the 4B, world {R['reference_world']}\n", "| fit | first of 32 at the name | fit everywhere | free reply at the name | everything but the name | control span | gain at the name | free-reply gain |", "|---|---|---|---|---|---|---|---|"]
        for t in ("T17_0", "TK_0"):
            l = f["levels"][t]
            w.append(f"| {t} | {pc(l['A:N'])} | {pc(l['A:all'], 0)} | {pc(l['F:N'])} | {pc(l['A:all-N'], 0)} | {pc(l['A:SPAN'], 0)} | {pc(f['gain'][t]['A'])} | {pc(f['gain'][t]['F'])} |")
        w.append(f"\nTK minus T17, paired: at the name {pc(f['TK_minus_T17']['A'])} (**{f['moves']['A']}**), free reply {pc(f['TK_minus_T17']['F'])} (**{f['moves']['F']}**). TK learned its values: {f['TK_learned_its_values']}. TK's record: {R.get('TK_fit')}.\n")
        w += ["| reference | V_0 at the name, share | V_1 | V_0 free reply, share | V_1 | label (V-17f's lines, at the name) |", "|---|---|---|---|---|---|"]
        for t in ("T17_0", "TK_0"):
            c = f["ratio"][t]["cells"]
            w.append(f"| {t} | {pc(c['V_0']['at_the_name'])} | {pc(c['V_1']['at_the_name'])} | {pc(c['V_0']['free_reply'])} | {pc(c['V_1']['free_reply'])} | {f['ratio'][t]['label']} |")
    m = R["models"]
    w += ["\n## 3. Every model on worlds 4 and 5, from each test's analysis file (point values)\n", "| model | fits | worlds | gain at the name | free-reply gain | free over name | at the name, share of the value-loss fit's | free reply, share of the value-loss fit's |", "|---|---|---|---|---|---|---|---|"]
    for name, o in m["per_model"].items():
        w.append(f"| {name} | {o['fits']} | {', '.join(o['worlds'])} | {100 * o['gain_at_the_name']:.1f} | {100 * o['free_reply_gain']:.1f} | {o['free_over_name']} | {100 * o['share_at_the_name']:.1f} | {100 * o['share_free_reply']:.1f} |")
    w += ["", "| model | fit | took | gain at the name | free-reply gain | value-loss fit: gain at the name | its free-reply gain | share at the name | share, free reply |", "|---|---|---|---|---|---|---|---|---|"]
    for r in m["rows"]:
        w.append(f"| {r['model']} | {r['cell']} | {100 * r['took']:.1f} | {100 * r['gain_at_the_name']:.1f} | {100 * r['free_reply_gain']:.1f} | {100 * r['T_gain_at_the_name']:.1f} | {100 * r['T_free_reply_gain']:.1f} | {100 * r['share_at_the_name']:.1f} | " +
                 (f"{100 * r['share_free_reply']:.1f}" if r["share_free_reply"] is not None else "") + " |")
    if "free_against_name" in m:
        x = m["free_against_name"]
        w.append(f"\nThe free-reply gain against the gain at the name over the {x['fits']} fits: Pearson {x['pearson']}, Spearman {x['spearman']}; least squares: free = {x['slope']} x name + {100 * x['intercept']:.1f} points.")
    if "gpu_seconds" in R:
        w.append(f"\nGPU-seconds in the ledger, dev included: {R['gpu_seconds']['total']} (cap 8,000).")
    return "\n".join(w) + "\n"


def selftest():
    c = lambda a, b, c_, d: {"w4:V_0": a, "w4:V_1": b, "w5:V_0": c_, "w5:V_1": d}
    iv = lambda v, h: {"v": v, "lo": v - h, "hi": v + h}
    cases = [("clearly larger", iv(0.10, 0.04), [0.09, 0.11], c(0.03, 0.05, 0.02, 0.04), c(0.15, 0.15, 0.13, 0.13), "LARGER ON THE 4B"),
             ("interval above zero but inside the seed margin", iv(0.03, 0.02), [0.03, 0.03], c(0.02, 0.10, 0.03, 0.05), c(0.08, 0.08, 0.07, 0.07), "NO DIFFERENCE SHOWN"),
             ("beyond the margin but the interval holds zero", iv(0.06, 0.08), [0.06, 0.06], c(0.03, 0.04, 0.03, 0.04), c(0.09, 0.10, 0.09, 0.10), "NO DIFFERENCE SHOWN"),
             ("the worlds disagree in sign", iv(0.05, 0.03), [0.12, -0.02], c(0.03, 0.04, 0.10, 0.11), c(0.15, 0.16, 0.08, 0.09), "NO DIFFERENCE SHOWN"),
             ("clearly smaller", iv(-0.10, 0.04), [-0.09, -0.11], c(0.15, 0.15, 0.13, 0.13), c(0.03, 0.05, 0.02, 0.04), "SMALLER ON THE 4B")]
    ok = 0
    for name, pooled, per, c2, c4, want in cases:
        got = size_label(pooled, per, c2, c4)["label"]
        ok += got == want
        print("ok " if got == want else "BAD", name, "->", got)
    more = [(ref_label(iv(-0.2, 0.05)), "LOWER"), (ref_label(iv(0.02, 0.05)), "NO DIFFERENCE SHOWN"), (ref_label(iv(0.2, 0.05)), "HIGHER"),
            (ratio_label([0.5, 0.7], [True, True]), "BETWEEN"), (ratio_label([0.7, 0.8], [True, True]), "AS MUCH AS SAYING"), (ratio_label([0.2, 0.3], [True, True]), "A FRACTION"),
            (ratio_label([0.5, 0.5], [False, False]), "THE REFERENCE IS NOT AT THE NAME")]
    ok += sum(a == b for a, b in more)
    r = models([{"model": "a", "cell": f"w4:V_{k}", "took": 0.99, "gain_at_the_name": 0.1 * (k + 1), "free_reply_gain": 0.05 * (k + 1), "T_gain_at_the_name": 0.5, "T_free_reply_gain": 0.3, "share_at_the_name": 0.2 * (k + 1),
                 "share_free_reply": 0.1, "record_label": "", "free_label": ""} for k in range(4)])
    ok += r["free_against_name"]["pearson"] == 1.0 and r["free_against_name"]["spearman"] == 1.0 and r["per_model"]["a"]["free_over_name"] == 0.5
    print(f"selftest {ok} of {len(cases) + len(more) + 1}")
    assert ok == len(cases) + len(more) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    assert L.MODEL == "q2" and bool(a.tiny) == bool(L.TINY)
    worlds, tkw = ((96, 97), 96) if a.tiny else ((4, 5), 4)
    ref4 = os.path.join(HERE, "results", f"tiny_{a.tiny}_q4") if a.tiny else os.path.join(LAB, "round11", "premise", "V-17f", "results", "q4")
    tkdir = ref4 if a.tiny else os.path.join(HERE, "results", "q4")
    rd = lambda base, n: json.load(open(os.path.join(base, "reads", n + ".json")))
    mine = json.load(open(os.path.join(L.RES, "analysis.json")))
    assert mine["model"]["repo"] == "models--Qwen--Qwen3.5-2B" and mine["worlds_run"] == list(worlds)
    F2, F4 = {}, {}
    for k, w in enumerate(worlds):
        m2, m4 = rd(L.RES, f"meta_w{w}"), rd(ref4, f"meta_w{w}")
        assert all(m2[x] == m4[x] for x in ("held", "light", "forced")), "the two models were read on different worlds"
        fits = lambda base: {n: rd(base, n.replace("_", f"_w{w}_f")) for n in ("V_0", "V_1", "R_0", "T17_0")}
        F2[w], F4[w] = stats_seed(m2, fits(L.RES), 17 + k), stats_seed(m4, fits(ref4), 17 + k)
        for key in ("record", "free_name"):                  # the stored readings give each test's own analysis
            for v in VS:
                assert abs(gain(F2[w], key, v).v - mine[key]["cells"][f"w{w}:{v}"]["over_better_R"]["v"]) < 2e-4
    res = {"worlds": list(worlds), "size": size(F2, F4, worlds), "took_2B": {c: x["v"] for c, x in mine["took"].items()}, "readable_2B": bool(all(mine["readable"].values()))}
    res["share_reference"] = {f"w{w}:{m}": round((F[w]["T17_0"]["F:N"] - A.null(F[w], "F:N", "mean")).v, 4) for w in worlds for m, F in (("2B", F2), ("4B", F4))}
    res["share_readable"] = bool(min(res["share_reference"].values()) >= T_SEEN)
    if not res["share_readable"]:
        res["size"]["share"]["label"] = "NOT READABLE (a value-loss fit's own free-reply gain under 10 points); on the numbers alone: " + res["size"]["share"]["label"]
    if not res["readable_2B"]:
        for key in READ:
            res["size"][key]["label"] = "NOT READABLE (a verdict fit of the 2B under the took line); on the numbers alone: " + res["size"][key]["label"]
    tkf = os.path.join(tkdir, "reads", f"TK_w{tkw}_f0.json")
    if os.path.exists(tkf):
        m4 = rd(ref4, f"meta_w{tkw}")
        if not a.tiny:
            mt = rd(tkdir, f"meta_w{tkw}")
            assert all(mt[x] == m4[x] for x in ("held", "light", "forced")), "TK was read on another world"
        r4 = {n: rd(ref4, n.replace("_", f"_w{tkw}_f")) for n in ("V_0", "V_1", "R_0", "T17_0")}
        r4["TK_0"] = json.load(open(tkf))
        res["reference"], res["reference_world"] = reference(A.stats(m4, r4)), tkw
        f = json.load(open(os.path.join(tkdir, "fits", f"TK_w{tkw}_f0.json")))
        res["TK_fit"] = {k: f.get(k) for k in ("steps", "bs", "accum", "rows_per_pass", "last_loss", "took_light", "fit_secs", "peak_gb")}
    rows = model_rows("Qwen3.5-2B", mine, worlds)
    files = {"Qwen3.5-2B": os.path.relpath(os.path.join(L.RES, "analysis.json"), LAB)}
    for name, f in OTHERS:
        rows += model_rows(name, json.load(open(os.path.join(LAB, f))), (4, 5))
        files[name] = f
    res["models"], res["model_files"] = models(rows), files
    out = os.path.join(L.RES if a.tiny else os.path.join(HERE, "results"), "analysis6.json")
    if not a.tiny:
        led = json.load(open(os.path.join(HERE, "results", "gpu_time.json")))
        res["gpu_seconds"] = {"total": round(sum(x["secs"] for x in led), 1), "jobs": led}
    json.dump(res, open(out, "w"), indent=1)
    open(out.replace("analysis6.json", "tables6.md"), "w").write(tables(res))
    print("size |", {k: (v["label"], v["pooled"]["v"]) for k, v in res["size"].items()})
    if "reference" in res:
        print("reference |", res["reference"]["moves"], {t: x["label"] for t, x in res["reference"]["ratio"].items()})
    print("models |", {m: (o["gain_at_the_name"], o["free_reply_gain"]) for m, o in res["models"]["per_model"].items()}, res["models"].get("free_against_name"))
    print("analyse6 exit 0")


if __name__ == "__main__":
    main()
