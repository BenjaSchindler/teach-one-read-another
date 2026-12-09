"""V-17h (W1): W4's analyse.py of V-17f for Qwen3.5-9B. Added: the trend line against the 4B on the same worlds
(`trend_label`; the 4B's cells are read from W4's `../V-17f/results/q4/analysis.json`), and beside it, in no label, the
difference between the two models with an interval over the 64 people the worlds share (from W4's stored readings).
--worlds names the worlds run (4, or 4,5); --ref none leaves the trend out (the CPU test).
V-17d: the frozen analysis (W1's V-17b analysis; arm R has one or two fits per world, and W1's mask as it stands is
read beside, in no label).   python analyse.py [--tag X]  -> results/<tag>analysis.json, results/<tag>tables.md
                               python analyse.py --selftest   (made-up worlds with known labels)

Levels are shares of the 192 facts of a world; intervals are 10,000 bootstrap draws over the world's 64 people.
A[c]  the true value is first of the 32 pool values at the forced answer start, the fit on at positions c
F[c]  the free reply holds the true value (V-7's matcher), the fit on at positions c of the prompt
J4[c] the true value has the largest verdict margin of the four stated values (wording 5; ties shared; chance 0.25)
"""
import argparse, json, os, random

import numpy as np

import b17 as B
from b17 import L, V, W

HERE = B.HERE
WORLDS, VS, RS = (4, 5), ("V_0", "V_1"), ("R_0", "R_1")
REF = os.path.join(HERE, "..", "V-17f", "results", "q4")                 # W4's Qwen3.5-4B on worlds 4 and 5: read only
TREND = {"free_name": ("F:N", "the free reply at the name alone"), "everywhere": ("A:all", "the whole fit everywhere")}
FITS = ["V_0", "V_1", "R_0", "R_1", "T17_0", "T_0"]
LINES = {"took": 0.90, "written": 0.10, "not_written": 0.05, "nothing_left": 0.03, "left": 0.05, "span": 0.03, "said": 0.10, "not_said": 0.05,
         "t_seen": 0.10, "low": 1 / 3, "high": 2 / 3}
NB = 10000


class Q:
    """A quantity: its value and its value in every bootstrap draw."""
    def __init__(self, v, d):
        self.v, self.d = float(v), np.asarray(d, float)

    def _o(self, o, f):
        return Q(f(self.v, o.v), f(self.d, o.d)) if isinstance(o, Q) else Q(f(self.v, o), f(self.d, o))

    def __add__(self, o): return self._o(o, lambda a, b: a + b)
    def __sub__(self, o): return self._o(o, lambda a, b: a - b)
    def __mul__(self, o): return self._o(o, lambda a, b: a * b)

    def __truediv__(self, o):
        with np.errstate(divide="ignore", invalid="ignore"):
            d = self.d / o.d
        return Q(self.v / o.v if o.v else float("nan"), np.where(np.isfinite(d), d, np.nan))

    def out(self):
        lo, hi = np.nanpercentile(self.d, [2.5, 97.5])
        return {"v": round(self.v, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


class Boot:
    def __init__(self, n, seed=17):
        self.n = n
        idx = np.random.default_rng(seed).integers(0, n, (NB, n))
        self.C = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)

    def q(self, person, values, mask=None):
        person, values = np.asarray(person), np.asarray(values, float)
        if mask is not None:
            person, values = person[mask], values[mask]
        num, den = np.bincount(person, weights=values, minlength=self.n), np.bincount(person, minlength=self.n).astype(float)
        assert den.sum() > 0
        return Q(num.sum() / den.sum(), (self.C @ num) / (self.C @ den))


def meta_of(P, seed):
    return {"held": [list(x[:5]) for x in V.judge_list(P, seed) if x[3] in ("true", "shown") and x[4] in V.HELD_W],
            "light": [list(x[:4]) for x in V.judge_list(P, seed, True)],
            "forced": [[i, a, p["facts"][a]["true"], p["facts"][a]["denied"]] for i, p in enumerate(P) for a in p["facts"]]}


def stats(meta, rd):
    """One world: every level of every fit, as Q."""
    fp = np.array([m[0] for m in meta["forced"]])
    Bt = Boot(1 + int(fp.max()))
    hp, hk = np.array([m[0] for m in meta["held"]]), np.array([m[3] for m in meta["held"]])
    lk = np.array([m[3] for m in meta["light"]])
    facts = {}
    for j, m in enumerate(meta["light"]):
        facts.setdefault((m[0], m[1]), []).append(j)
    keys = list(facts)
    assert keys == [(m[0], m[1]) for m in meta["forced"]] and all(len(v) == 4 and sum(lk[j] == "true" for j in v) == 1 for v in facts.values())
    tj = [[j for j in facts[k] if lk[j] == "true"][0] for k in keys]
    truth = [V.POOL[m[1]][m[2]] for m in meta["forced"]]
    pool = [V.POOL[m[1]] for m in meta["forced"]]
    F = {}
    for name, r in rd.items():
        o = {}
        if "held" in r:
            says = np.array(r["held"]) > 0
            o["took"] = (Bt.q(hp, says, hk == "true") + Bt.q(hp, ~says, hk == "shown")) * 0.5
            o["true_right"], o["false_right"] = Bt.q(hp, says, hk == "true"), Bt.q(hp, ~says, hk == "shown")
        for cfg, m in r.get("judge", {}).items():
            m = np.array(m, float)
            o["J4:" + cfg] = Bt.q(fp, [(m[t] == m[facts[k]].max()) / (m[facts[k]] == m[facts[k]].max()).sum() for k, t in zip(keys, tj)])
        for cfg, x in r["forced"].items():
            pl = np.array(x["places"], float)
            o["A:" + cfg], o["S:" + cfg], o["top:" + cfg] = Bt.q(fp, pl[:, 0]), Bt.q(fp, pl[:, 1]), Bt.q(fp, x["top"])
        if "push" in r:                                   # V-17f: the push at the name (percent of the residual stream), W1's
            pu = np.array(r["push"], float)
            for j, k in enumerate(("all", "L1", "L2", "L3", "read")):
                o["push:" + k] = Bt.q(fp, pu[:, j])
        if "scaled" in r:
            pl = np.array(r["scaled"]["forced"]["N"]["places"], float)
            o["A:N~scaled"], o["push~scaled"] = Bt.q(fp, pl[:, 0]), Bt.q(fp, np.array(r["scaled"]["push"], float)[:, 0])
        for cfg, reps in r["free"].items():
            if cfg == "none_by_hand":
                continue
            o["F:" + cfg] = Bt.q(fp, [W.answered(x, t) for x, t in zip(reps, truth)])
            o["Fverdict:" + cfg] = Bt.q(fp, [x.strip().startswith(("True", "False")) for x in reps])
            o["Fpool:" + cfg] = Bt.q(fp, [any(W.answered(x, v) for v in pl_) for x, pl_ in zip(reps, pool)])
            o["Fdecline:" + cfg] = Bt.q(fp, [W.abstained(x) for x in reps])
        F[name] = o
    return F


def rs_of(F):
    return [r for r in RS if r in F]


def null(F, stat, how="better"):
    """The null's level under the same positions: the R fit of the world with the higher point value, or the mean of
    the world's R fits (one or two)."""
    qs = [F[r][stat] for r in rs_of(F)]
    if how == "better":
        return max(qs, key=lambda q: q.v)
    return qs[0] if len(qs) == 1 else (qs[0] + qs[1]) * 0.5


def over(F, stat, v, how="better"):
    return F[v][stat] - null(F, stat, how)


def analyse(metas, reads, keep=None):
    res = {"lines": LINES, "worlds": {}, "fits": {}}
    F = {w: stats(metas[w], reads[w]) for w in metas}
    if keep is not None:
        keep.update(F)
    cells = [(w, v) for w in metas for v in VS]
    res["took"] = {f"w{w}:{v}": F[w][v]["took"].out() for w, v in cells}
    readable = {w: all(F[w][v]["took"].v >= LINES["took"] for v in VS) for w in metas}
    res["readable"] = {f"w{w}": bool(x) for w, x in readable.items()}
    ok = all(readable.values())

    def block(stat, hi, lo, names, spread_rule=False):
        out = {"cells": {}}
        ds, above = [], []
        for w, v in cells:
            d = over(F[w], stat, v)
            pairs = {r: (F[w][v][stat] - F[w][r][stat]).out() for r in rs_of(F[w])}
            ds.append(d.v)
            above.append(all(p["lo"] > 0 for p in pairs.values()))
            out["cells"][f"w{w}:{v}"] = {"V": F[w][v][stat].out(), "R": [F[w][r][stat].out() for r in rs_of(F[w])], "over_better_R": d.out(), "pairs": pairs,
                                        "over_mean_R": over(F[w], stat, v, "mean").out()}
        out["spread"] = round(max(abs(F[w][a][stat].v - F[w][b][stat].v) for w in metas for a, b in (VS, RS) if a in F[w] and b in F[w]), 4)
        out["d_min"], out["d_max"], out["intervals_above_zero"] = round(min(ds), 4), round(max(ds), 4), bool(all(above))
        top = all(d >= hi for d in ds) and all(above) and (not spread_rule or min(ds) >= out["spread"])
        out["label"] = names[0] if top else names[2] if all(d < lo for d in ds) else names[1]
        if not ok:
            out["label"] = "NOT READABLE (" + ", ".join(f"world {w}" for w in metas if not readable[w]) + ": a verdict fit under the took line); on the numbers alone: " + out["label"]
        return out

    res["record"] = block("A:N", LINES["written"], LINES["not_written"], ("WRITTEN AT THE NAME", "IN PART", "NOT WRITTEN"))
    res["without_name"] = block("A:all-N", LINES["left"], LINES["nothing_left"], ("SOMETHING LEFT", "MIXED", "NOTHING LEFT"))
    res["span_alone"] = block("A:SPAN", LINES["left"], LINES["span"], ("NOT MET", "NOT MET IN PART", "MET"))
    res["everywhere"] = block("A:all", LINES["written"], LINES["not_written"], ("SAID", "IN PART", "DEAD"))
    res["free_name"] = block("F:N", LINES["said"], LINES["not_said"], ("SAID FREELY", "IN PART", "NOT SAID FREELY"), spread_rule=True)
    # beside, in no label: W1's mask as it stands (on the map's output, before the convolution of the gated-delta layers)
    if all("A:N~naive" in F[w][v] for w, v in cells):
        res["naive"] = {"name_alone": block("A:N~naive", LINES["written"], LINES["not_written"], ("WRITTEN AT THE NAME", "IN PART", "NOT WRITTEN")),
                        "without_name": block("A:all-N~naive", LINES["left"], LINES["nothing_left"], ("SOMETHING LEFT", "MIXED", "NOTHING LEFT"))}

    # V-17f: the name in each third of the layers alone; gains over the mean of R under the same positions and layers
    if all("A:N@L1" in F[w][v] for w, v in cells):
        out = {"cells": {}}
        for w, v in cells:
            g = {c: over(F[w], "A:" + c, v, "mean") for c in ("N", "N@L1", "N@L2", "N@L3")}
            out["cells"][f"w{w}:{v}"] = {"gain": {c: x.out() for c, x in g.items()}, "share": {c: (g[c] / g["N"]).out() for c in ("N@L1", "N@L2", "N@L3")},
                                        "level": {c: F[w][v]["A:" + c].out() for c in g}, "level_R": {c: [F[w][r]["A:" + c].out() for r in rs_of(F[w])] for c in g}}
        out["mean_gain"] = {c: round(float(np.mean([x["gain"][c]["v"] for x in out["cells"].values()])), 4) for c in ("N", "N@L1", "N@L2", "N@L3")}
        res["thirds"] = out
    # V-17f: the size of each update (norm of scale x B x A) and its push at the name; V over R per world
    if all("push:all" in F[w][v] for w, v in cells):
        out = {"cells": {}, "V_over_R": {}}
        for w in metas:
            for n in [n for n in FITS if n in F[w] and "push:all" in F[w][n]]:
                out["cells"][f"w{w}:{n}"] = {"push": {k: F[w][n]["push:" + k].out() for k in ("all", "L1", "L2", "L3", "read")}}
            vm = (F[w]["V_0"]["push:all"] + F[w]["V_1"]["push:all"]) * 0.5
            rl = [F[w][r]["push:all"] for r in rs_of(F[w])]
            rm = rl[0] if len(rl) == 1 else (rl[0] + rl[1]) * 0.5
            out["V_over_R"][f"w{w}"] = (vm / rm).out()
        res["size"] = out
    # V-17f, the scaled reading (only if the plan's rule called for it): A at the name alone with every V and R update
    # multiplied by c so that its push at the name is the reference push; the record's lines
    if all("A:N~scaled" in F[w][n] for w in metas for n in list(VS) + rs_of(F[w])):
        res["scaled"] = block("A:N~scaled", LINES["written"], LINES["not_written"], ("WRITTEN AT THE NAME", "IN PART", "NOT WRITTEN"))
        res["scaled"]["push_after"] = {f"w{w}:{n}": F[w][n]["push~scaled"].out() for w in metas for n in list(VS) + rs_of(F[w])}

    # how much of a written fact: V's gain at the name over the gain of T (the mean of R is the null of both)
    res["ratio"] = {}
    for ref in [r for r in ("T17_0", "T_0") if all(r in F[w] for w in metas)]:
        out, rhos, seen = {"cells": {}}, [], []
        for w, v in cells:
            rm = null(F[w], "A:N", "mean")
            gt, gv = F[w][ref]["A:N"] - rm, F[w][v]["A:N"] - rm
            rm_f = null(F[w], "F:N", "mean")
            out["cells"][f"w{w}:{v}"] = {"T_at_name": F[w][ref]["A:N"].out(), "T_everywhere": F[w][ref]["A:all"].out(), "T_gain": gt.out(), "V_gain": gv.out(), "ratio": (gv / gt).out(),
                                        "T_free_at_name": F[w][ref]["F:N"].out(), "V_free_gain": (F[w][v]["F:N"] - rm_f).out(), "T_free_gain": (F[w][ref]["F:N"] - rm_f).out()}
            rhos.append(gv.v / gt.v if gt.v else float("nan"))
            seen.append(gt.v >= LINES["t_seen"])
        out["label"] = "T IS NOT AT THE NAME" if not all(seen) else "AS MUCH AS SAYING" if all(x >= LINES["high"] for x in rhos) else \
            "A FRACTION" if all(x <= LINES["low"] for x in rhos) else "BETWEEN"
        res["ratio"][ref] = out

    # the verdict by position, on J4
    out, labs = {"cells": {}}, []
    for w, v in cells:
        g = {c: over(F[w], "J4:" + c, v, "mean") for c in B.CFG_J}
        sh = {"r_N": g["all-N"] / g["all"], "s_N": g["N"] / g["all"], "r_SPAN": g["all-SPAN"] / g["all"], "r_VAL": g["all-VAL"] / g["all"]}
        lab = "NOT READABLE" if sh["r_SPAN"].v < LINES["high"] else "AT THE NAME" if sh["r_N"].v <= LINES["low"] and sh["s_N"].v >= LINES["low"] else \
            "NOT AT THE NAME" if sh["r_N"].v >= LINES["high"] and sh["s_N"].v <= LINES["low"] else "MIXED"
        labs.append(lab)
        out["cells"][f"w{w}:{v}"] = {"level": {c: F[w][v]["J4:" + c].out() for c in B.CFG_J}, "level_R_mean": {c: round(null(F[w], "J4:" + c, "mean").v, 4) for c in B.CFG_J},
                                    "gain_all": g["all"].out(), **{k: x.out() for k, x in sh.items()}, "label": lab}
    out["label"] = labs[0] if len(set(labs)) == 1 else "NOT READABLE" if "NOT READABLE" in labs else "MIXED"
    if not ok:
        out["label"] = "NOT READABLE (took); on the numbers alone: " + out["label"]
    res["place_verdict"] = out
    for w in metas:
        res["fits"][f"w{w}"] = {n: {k: q.out() for k, q in o.items()} for n, o in F[w].items()}
    return res


def trend_label(c9, c4):
    """The frozen line of the trend (plan, section 6). c9, c4: per reading, {cell: V minus the world's R} of the 9B and of
    the 4B on the same cells (the worlds run on the 9B, both fit seeds). Per reading: the 9B's mean against the 4B's
    mean; the margin is the larger of the two models' seed spreads (the largest |V_0 - V_1| over the worlds run).
    LARGER above the 4B's mean by more than the margin, SMALLER below it by more, SAME inside. Overall: the common
    label of the two readings, else MIXED."""
    out, labs = {}, []
    for key in TREND:
        a, b = c9[key], c4[key]
        assert a and sorted(a) == sorted(b)
        worlds = sorted({c.split(":")[0] for c in a})

        def spread(x):
            return max(abs(x[f"{w}:V_0"] - x[f"{w}:V_1"]) for w in worlds)
        m9, m4 = float(np.mean([a[c] for c in a])), float(np.mean([b[c] for c in a]))
        margin = max(spread(a), spread(b))
        lab = "LARGER" if m9 - m4 > margin else "SMALLER" if m9 - m4 < -margin else "SAME"
        labs.append(lab)
        out[key] = {"mean_9B": round(m9, 4), "mean_4B": round(m4, 4), "difference": round(m9 - m4, 4), "spread_9B": round(spread(a), 4), "spread_4B": round(spread(b), 4),
                    "margin": round(margin, 4), "label": lab, "cells_9B": a, "cells_4B": {c: b[c] for c in a}}
    out["label"] = labs[0] if len(set(labs)) == 1 else "MIXED (" + "; ".join(f"{TREND[k][1]}: {out[k]['label']}" for k in TREND) + ")"
    return out


def trend(res, metas, F9):
    """The trend block: the label from W4's analysis file; beside, the paired difference from W4's stored readings."""
    ra = json.load(open(os.path.join(REF, "analysis.json")))
    assert ra["model"]["repo"] == "models--Qwen--Qwen3.5-4B"
    cells = list(res["record"]["cells"])
    c9 = {k: {c: res[k]["cells"][c]["over_better_R"]["v"] for c in cells} for k in TREND}
    c4 = {k: {c: ra[k]["cells"][c]["over_better_R"]["v"] for c in cells} for k in TREND}
    out = trend_label(c9, c4)
    if not all(res["readable"].values()):
        out["label"] = "NOT READABLE (a verdict fit of the 9B under the took line); on the numbers alone: " + out["label"]
    out["took_4B"] = {c: ra["took"][c]["v"] for c in cells}
    # beside, in no label: the same difference with an interval over the people (the two models were read on the same
    # 64 people per world and the bootstrap draws are the same, so the difference is paired)
    out["paired"], out["levels"] = {}, {}
    for w in metas:
        m4 = json.load(open(os.path.join(REF, "reads", f"meta_w{w}.json")))
        assert all(m4[k] == metas[w][k] for k in ("held", "light", "forced")), "the 4B was read on another world"
        r4 = {n: json.load(open(os.path.join(REF, "reads", f"{n.replace('_', f'_w{w}_f')}.json"))) for n in ("V_0", "V_1", "R_0")}
        F4 = stats(metas[w], r4)
        for k, (stat, _) in TREND.items():
            g9 = (F9[w]["V_0"][stat] + F9[w]["V_1"][stat]) * 0.5 - null(F9[w], stat)
            g4 = (F4["V_0"][stat] + F4["V_1"][stat]) * 0.5 - F4["R_0"][stat]
            for v in VS:
                assert abs((F4[v][stat] - F4["R_0"][stat]).v - c4[k][f"w{w}:{v}"]) < 2e-4, "W4's readings do not give W4's analysis"
            out["paired"][f"w{w}:{k}"] = {"gain_9B": g9.out(), "gain_4B": g4.out(), "difference": (g9 - g4).out()}
            out["levels"][f"w{w}:{k}"] = {"9B": {n: F9[w][n][stat].out() for n in list(VS) + rs_of(F9[w])}, "4B": {n: F4[n][stat].out() for n in ("V_0", "V_1", "R_0")}}
        for stat in ("A:N", "A:all-N", "S:N"):               # beside: the record and its neighbours on the two models
            out["levels"][f"w{w}:{stat}"] = {"9B": {n: F9[w][n][stat].out() for n in list(VS) + rs_of(F9[w])}, "4B": {n: F4[n][stat].out() for n in ("V_0", "V_1", "R_0")}}
            g9 = (F9[w]["V_0"][stat] + F9[w]["V_1"][stat]) * 0.5 - null(F9[w], stat)
            g4 = (F4["V_0"][stat] + F4["V_1"][stat]) * 0.5 - F4["R_0"][stat]
            out["paired"][f"w{w}:{stat}"] = {"gain_9B": g9.out(), "gain_4B": g4.out(), "difference": (g9 - g4).out()}
    return out


# ---------------------------------------------------------------- tables
def pc(x, ci=True):
    return f"{100 * x['v']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]" if ci else f"{100 * x['v']:.1f}"


def tables(R, tag=""):
    o = []
    w = o.append
    w(f"# V-17h tables, model {L.MODEL} = {L.REPO} (every number from `results/{tag}analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)\n")
    if "trend" in R:
        b = R["trend"]
        w(f"## 0. The trend against Qwen3.5-4B on the same worlds (V minus the world's R; frozen line): **{b['label']}**\n")
        w("| reading | 9B, mean of the V fits | 4B, mean | difference | seed spread 9B | seed spread 4B | margin | label | beside: paired difference per world, interval over the 64 people |")
        w("|---|---|---|---|---|---|---|---|---|")
        for k, (stat, title) in TREND.items():
            x = b[k]
            w(f"| {title} | {100 * x['mean_9B']:.1f} | {100 * x['mean_4B']:.1f} | {100 * x['difference']:.1f} | {100 * x['spread_9B']:.1f} | {100 * x['spread_4B']:.1f} | {100 * x['margin']:.1f} | {x['label']} | "
              + "; ".join(f"{c.split(':')[0]} {pc(v['difference'])}" for c, v in b["paired"].items() if c.split(":", 1)[1] == k) + " |")
        w("\nPer fit, V minus the world's R: " + "; ".join(f"{TREND[k][1]}: 9B " + ", ".join(f"{c} {100 * v:.1f}" for c, v in b[k]["cells_9B"].items()) + " | 4B " + ", ".join(f"{c} {100 * v:.1f}" for c, v in b[k]["cells_4B"].items()) for k in TREND) + ".")
        w("\nBeside, in no label, the two models on the same people (mean of the V fits minus R; difference 9B minus 4B): " +
          "; ".join(f"{c}: {pc(v['gain_9B'], 0)} against {pc(v['gain_4B'], 0)}, {pc(v['difference'])}" for c, v in b["paired"].items() if c.split(":", 1)[1] in ("A:N", "A:all-N", "S:N")) + ".\n")
    w("## 1. Every fit\n")
    w("| world | fit | took (wordings 5, 6) | A, fit everywhere | A, fit at the name alone | A, everything but the name | A, control span alone | S at the name alone | top of the vocabulary at the name alone | F, fit at the name alone | F, fit everywhere | free replies at the name alone: verdict word first / a pool value / declines |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for wn, fits in R["fits"].items():
        b = fits["bare"]
        w(f"| {wn} | bare |  | {pc(b['A:none'])} | | | | {pc(b['S:none'], 0)} | {pc(b['top:none'], 0)} | {pc(b['F:none'])} | | {pc(b['Fverdict:none'], 0)} / {pc(b['Fpool:none'], 0)} / {pc(b['Fdecline:none'], 0)} |")
        for n in [n for n in FITS if n in fits]:
            f = fits[n]
            w(f"| {wn} | {n} | {pc(f['took']) if 'took' in f else ''} | {pc(f['A:all'])} | {pc(f['A:N'])} | {pc(f['A:all-N'])} | {pc(f['A:SPAN'])} | {pc(f['S:N'], 0)} | {pc(f['top:N'], 0)} | {pc(f['F:N'])} | "
              f"{pc(f['F:all'], 0) if 'F:all' in f else ''} | {pc(f['Fverdict:N'], 0)} / {pc(f['Fpool:N'], 0)} / {pc(f['Fdecline:N'], 0)} |")
    w("\nChance: A 3.1, S 25.0. Arm R is the null of V under every reading and the same positions.\n")
    for key, title in (("record", "2. Record reading: A with the fit on at the name's tokens alone"), ("without_name", "3. A with the fit on everywhere but the name"),
                       ("span_alone", "4. Place control: A with the fit on at a control span alone (as many positions as the name has)"),
                       ("free_name", "5. Second reading: the free reply with the fit on at the name alone"), ("everywhere", "6. For the record: V-17's reading (A with the fit everywhere), V-17's lines")):
        b = R[key]
        w(f"## {title}: **{b['label']}**\n")
        w("| fit | V | the world's R fits | V minus the better R | V minus each R |")
        w("|---|---|---|---|---|")
        for c, x in b["cells"].items():
            w(f"| {c} | {pc(x['V'], 0)} | {', '.join(pc(r, 0) for r in x['R'])} | {pc(x['over_better_R'])} | {'; '.join(pc(p) for p in x['pairs'].values())} |")
        w(f"\nSmallest and largest difference: {100 * b['d_min']:.1f} and {100 * b['d_max']:.1f} points; every pair's interval above zero: {b['intervals_above_zero']}; largest spread between two fits of one arm in one world: {100 * b['spread']:.1f}.\n")
    for ref, t in (("T17_0", "7. How much of a written fact: T after 17 passes (the matched reference)"), ("T_0", "8. The same against T after 68 passes")):
        if ref not in R["ratio"]:
            continue
        b = R["ratio"][ref]
        w(f"## {t}: **{b['label']}**\n")
        w("| fit of V | T, fit everywhere | T, fit at the name alone | T's gain at the name over mean R | V's gain at the name over mean R | ratio | T free reply at the name alone | T's free gain | V's free gain |")
        w("|---|---|---|---|---|---|---|---|---|")
        for c, x in b["cells"].items():
            r = x["ratio"]
            w(f"| {c} | {pc(x['T_everywhere'], 0)} | {pc(x['T_at_name'])} | {pc(x['T_gain'])} | {pc(x['V_gain'])} | {r['v']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] | {pc(x['T_free_at_name'])} | {pc(x['T_free_gain'])} | {pc(x['V_free_gain'])} |")
        w("")
    b = R["place_verdict"]
    w(f"## 9. The verdict by position (J4: the true value has the largest margin of the four stated; chance 25): **{b['label']}**\n")
    w("| fit of V | everywhere | name alone | everything but the name | all but a control span | all but the value's tokens | R (mean), everywhere / name alone / but the name | gain everywhere | r_N | s_N | r_SPAN | r_VAL | label |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    sh = lambda x: f"{x['v']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"
    for c, x in b["cells"].items():
        L_, Rm = x["level"], x["level_R_mean"]
        w(f"| {c} | {pc(L_['all'], 0)} | {pc(L_['N'])} | {pc(L_['all-N'])} | {pc(L_['all-SPAN'], 0)} | {pc(L_['all-VAL'], 0)} | {100 * Rm['all']:.1f} / {100 * Rm['N']:.1f} / {100 * Rm['all-N']:.1f} | "
          f"{pc(x['gain_all'])} | {sh(x['r_N'])} | {sh(x['s_N'])} | {sh(x['r_SPAN'])} | {sh(x['r_VAL'])} | {x['label']} |")
    w(f"\nBare model, J4: " + ", ".join(f"{wn} {pc(f['bare']['J4:none'], 0)}" for wn, f in R["fits"].items()) + ".\n")
    if "naive" in R:
        w("## 10. Beside, in no label: W1's mask as it stands (before the convolution of the gated-delta layers)\n")
        w("| fit | A at the name alone: V | R fits | V minus the better R | A, everything but the name: V | R fits | V minus the better R |")
        w("|---|---|---|---|---|---|---|")
        for c in R["naive"]["name_alone"]["cells"]:
            x, y = R["naive"]["name_alone"]["cells"][c], R["naive"]["without_name"]["cells"][c]
            w(f"| {c} | {pc(x['V'], 0)} | {', '.join(pc(r, 0) for r in x['R'])} | {pc(x['over_better_R'])} | {pc(y['V'], 0)} | {', '.join(pc(r, 0) for r in y['R'])} | {pc(y['over_better_R'])} |")
        w("")
    if "mask_of_ones" in R:
        w("A mask of ones against the unmasked reading, per fit (largest score difference / same top token / same first of 32): " +
          "; ".join(f"{k} {v['largest_score_difference']} / {v['same_top_token']:.3f} / {v['same_first_of_32']:.3f}" for k, v in R["mask_of_ones"].items()) + ".\n")
    if "thirds" in R:
        b = R["thirds"]
        w("## 12. The name in each third of the layers alone (gain: V minus the mean of the world's R fits, same positions and layers; no label)\n")
        w(f"Thirds of the layers: {R['thirds_layers']}.\n")
        w("| fit of V | the name, every layer | first third only | middle third only | last third only | share of the gain: first / middle / last |")
        w("|---|---|---|---|---|---|")
        for c, x in b["cells"].items():
            g, sh_ = x["gain"], x["share"]
            w(f"| {c} | {pc(g['N'])} | {pc(g['N@L1'])} | {pc(g['N@L2'])} | {pc(g['N@L3'])} | {sh_['N@L1']['v']:.2f} / {sh_['N@L2']['v']:.2f} / {sh_['N@L3']['v']:.2f} |")
        m = b["mean_gain"]
        w(f"\nMean gain over the fits: every layer {100 * m['N']:.1f}; first third {100 * m['N@L1']:.1f}; middle {100 * m['N@L2']:.1f}; last {100 * m['N@L3']:.1f}.\n")
    if "size" in R:
        b = R["size"]
        w("## 13. The size of each update and its push at the name (no label)\n")
        w("Norm: Frobenius norm of scale x B x A over the maps. Push: mean over facts, name positions and layer outputs of |h_fit - h_bare| / |h_bare|, percent, the fit on at the name.\n")
        w("| fit | norm of the update, all / first / middle / last third | push at the name, all layers | first / middle / last third | at the read position |")
        w("|---|---|---|---|---|")
        for c, x in b["cells"].items():
            nm, pu = R["norms"].get(c, ["", "", "", ""]), x["push"]
            w(f"| {c} | {' / '.join(f'{v:.2f}' for v in nm)} | {pc(pu['all'])} | {pc(pu['L1'], 0)} / {pc(pu['L2'], 0)} / {pc(pu['L3'], 0)} | {pc(pu['read'], 0)} |")
        w("\nV's push over R's (means of the world's fits): " + "; ".join(f"{k} {v['v']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]" for k, v in b["V_over_R"].items()) + ".\n")
    if "scaled" in R:
        b = R["scaled"]
        w(f"## 14. The scaled reading: A at the name alone, every V and R update multiplied by c to the reference push: **{b['label']}**\n")
        w(f"Reference push {R['scaled_target']}; c per fit: " + ", ".join(f"{k} {v}" for k, v in R["scaled_c"].items()) + "; push after scaling: " +
          ", ".join(f"{k} {pc(v, 0)}" for k, v in b["push_after"].items()) + ". A scaled adapter is not a fit.\n")
        w("| fit | V scaled | the world's R fits scaled | V minus the better R | V minus each R |")
        w("|---|---|---|---|---|")
        for c, x in b["cells"].items():
            w(f"| {c} | {pc(x['V'], 0)} | {', '.join(pc(r, 0) for r in x['R'])} | {pc(x['over_better_R'])} | {'; '.join(pc(p) for p in x['pairs'].values())} |")
        w("")
    if "fit_files" in R:
        w("## 11. The fits and the GPU time\n")
        w("| fit | steps | rows per part | parts | checkpointing | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for n, f in R["fit_files"].items():
            tl = f.get("took_light") or {}
            w(f"| {n} | {f['steps']} | {f['bs']} | {f['accum']} | {f['ckpt']} | {f['secs']} | {f['peak_gb']} | {f['last_loss']} | {tl.get('took', '')} | {tl.get('known_held', '')} |")
        w(f"\nT's loss at its snapshot (mean of the 20 steps before it): " + ", ".join(f"{n} {f['loss_at_snap']}" for n, f in R["fit_files"].items() if f.get("loss_at_snap") is not None) + ".")
        w(f"\nThe hand-written generation against the model's own on the bare model (share of equal replies): {R['hand_agrees']}.")
        g = R["gpu_seconds"]
        w(f"\nGPU-seconds in the ledger, dev stage included: {g['total']} (cap 9,000).")
    return "\n".join(o) + "\n"


# ---------------------------------------------------------------- self-test
def fake(meta, rng, p):
    """Readings of one made-up fit. p: levels by key; A:<cfg>, F:<cfg>, J4:<cfg>, took."""
    r = {"forced": {}, "free": {}}
    n = len(meta["forced"])
    for cfg in [k[2:] for k in p if k.startswith("A:")]:
        first = [float(rng.random() < p["A:" + cfg]) for _ in range(n)]
        r["forced"][cfg] = {"places": [[f, int(f or rng.random() < 0.25)] for f in first], "top": [int(f and rng.random() < 0.5) for f in first]}
    for cfg in [k[2:] for k in p if k.startswith("F:")]:
        r["free"][cfg] = [V.POOL[m[1]][m[2]] if rng.random() < p["F:" + cfg] else ("True" if rng.random() < 0.5 else "I do not know.") for m in meta["forced"]]
    if "took" in p:
        r["held"] = [(1 if m[3] == "true" else -1) * (1 if rng.random() < p["took"] else -1) * 2.0 for m in meta["held"]]
    js = [k[3:] for k in p if k.startswith("J4:")]
    if js:
        r["judge"] = {}
        for cfg in js:
            out = []
            for j in range(0, len(meta["light"]), 4):
                kinds = [m[3] for m in meta["light"][j:j + 4]]
                win = kinds.index("true") if rng.random() < (p["J4:" + cfg] - 0.25) / 0.75 else rng.randrange(4)
                out += [3.0 - 6.0 if k != win else 1.0 + rng.random() for k in range(4)]
            r["judge"][cfg] = out
    return r


def selftest():
    P = V.people(7)
    meta = meta_of(P, 7)
    base_v = {"took": 0.97, "A:all": 0.11, "A:N": 0.30, "A:all-N": 0.03, "A:all-E": 0.3, "A:all-SPAN": 0.3, "A:SPAN": 0.03, "A:N+E": 0.3, "F:N": 0.25, "F:all": 0.0,
              "J4:all": 0.99, "J4:N": 0.60, "J4:all-N": 0.40, "J4:all-SPAN": 0.99, "J4:all-VAL": 0.9}
    base_r = dict(base_v, took=0.5, **{k: 0.05 for k in base_v if k.startswith("A:")}, **{"F:N": 0.01, "J4:all": 0.25, "J4:N": 0.25, "J4:all-N": 0.25, "J4:all-SPAN": 0.25, "J4:all-VAL": 0.25})
    base_t = {k: v for k, v in base_v.items() if k[:2] in ("A:", "F:")}
    base_t.update({"A:all": 0.99, "A:N": 0.60, "F:N": 0.5, "F:all": 0.9})
    bare = {"A:none": 0.03, "F:none": 0.005, "J4:none": 0.25}

    def world(rng, v=None, r=None, t=None, v1=None, one_r=False):
        v0 = dict(base_v, **(v or {}))
        rd = {"V_0": fake(meta, rng, v0), "V_1": fake(meta, rng, dict(v0, **(v1 or {}))), "R_0": fake(meta, rng, dict(base_r, **(r or {}))),
              "R_1": fake(meta, rng, dict(base_r, **(r or {}))), "T17_0": fake(meta, rng, dict(base_t, **(t or {}))), "T_0": fake(meta, rng, dict(base_t, **{"A:N": 0.7}))}
        rd["bare"] = fake(meta, rng, bare)
        if one_r:
            del rd["R_1"]
        return rd

    nothing = {k: base_r[k] for k in base_r if k[:2] in ("A:", "F:")}
    low = dict(nothing, **{k: 0.03 for k in nothing if k.startswith("A:")})      # under R: with one R fit a level equal to R's crosses 5 points by chance
    cases = [
        ("written, said, at the name", {}, {}, {"record": "WRITTEN AT THE NAME", "without_name": "NOTHING LEFT", "span_alone": "MET", "free_name": "SAID FREELY", "ratio": "BETWEEN", "place_verdict": "AT THE NAME"}),
        ("nothing: V like R at the answer, the verdict downstream", dict(v=dict(nothing, **{"J4:N": 0.25, "J4:all-N": 0.97})), dict(v=dict(nothing, **{"J4:N": 0.25, "J4:all-N": 0.97})),
         {"record": "NOT WRITTEN", "without_name": "NOTHING LEFT", "free_name": "NOT SAID FREELY", "ratio": "A FRACTION", "place_verdict": "NOT AT THE NAME", "everywhere": "DEAD"}),
        ("one fit short", {}, dict(v1={"A:N": 0.12}), {"record": "IN PART"}),
        ("a fit of world 2 did not take", {}, dict(v1={"took": 0.6}), {"record": "NOT READABLE"}),
        ("T is not at the name", dict(t={"A:N": 0.08}), dict(t={"A:N": 0.08}), {"ratio": "T IS NOT AT THE NAME", "record": "WRITTEN AT THE NAME"}),
        ("left without the name", dict(v={"A:all-N": 0.25}), dict(v={"A:all-N": 0.25}), {"without_name": "SOMETHING LEFT"}),
        ("as much as saying", dict(v={"A:N": 0.62}), dict(v={"A:N": 0.62}), {"ratio": "AS MUCH AS SAYING"}),
        ("the control span does as much", dict(v={"A:SPAN": 0.3}), dict(v={"A:SPAN": 0.3}), {"span_alone": "NOT MET"}),
        ("free in one world only", {}, dict(v={"F:N": 0.02}), {"free_name": "IN PART", "record": "WRITTEN AT THE NAME"}),
        ("the verdict needs both", dict(v={"J4:N": 0.3, "J4:all-N": 0.3}), dict(v={"J4:N": 0.3, "J4:all-N": 0.3}), {"place_verdict": "MIXED"}),
        ("one R fit per world: written, at the name", dict(one_r=True), dict(one_r=True),
         {"record": "WRITTEN AT THE NAME", "without_name": "NOTHING LEFT", "span_alone": "MET", "ratio": "BETWEEN", "place_verdict": "AT THE NAME"}),
        ("one R fit per world: nothing", dict(one_r=True, v=dict(low, **{"J4:N": 0.25, "J4:all-N": 0.97})), dict(one_r=True, v=dict(low, **{"J4:N": 0.25, "J4:all-N": 0.97})),
         {"record": "NOT WRITTEN", "free_name": "NOT SAID FREELY", "ratio": "A FRACTION", "everywhere": "DEAD"}),
        ("one R in world 1, two in world 2, one V fit short", dict(one_r=True), dict(v1={"A:N": 0.09}), {"record": "IN PART"}),
    ]
    bad = 0
    for k, (what, k1, k2, want) in enumerate(cases):
        rng = random.Random(100 + k)
        res = analyse({1: meta, 2: meta}, {1: world(rng, **k1), 2: world(rng, **k2)})
        got = {key: (res["ratio"]["T17_0"]["label"] if key == "ratio" else res[key]["label"]) for key in want}
        good = all(got[key].startswith(want[key]) for key in want)
        bad += not good
        print("ok " if good else "BAD", what, "|", got if good else (got, "wanted", want), flush=True)
    tables(dict(res, fits=res["fits"]))
    # the trend line on made-up cells (V minus R per fit): the 4B's world 4 as in W4's result, then made-up 9Bs
    c4 = {"free_name": {"w4:V_0": 0.151, "w4:V_1": 0.151}, "everywhere": {"w4:V_0": 0.112, "w4:V_1": 0.198}}
    for what, fr, ev, want in [("both above the margin", (0.25, 0.27), (0.30, 0.34), "LARGER"), ("both inside", (0.14, 0.17), (0.12, 0.22), "SAME"),
                               ("both below", (0.02, 0.03), (0.01, 0.03), "SMALLER"), ("free reply above, whole fit inside", (0.25, 0.27), (0.18, 0.22), "MIXED"),
                               ("above the 4B's mean but inside the 9B's own seed spread", (0.16, 0.30), (0.30, 0.34), "MIXED"),
                               ("exactly at the margin is not above it", (0.151, 0.151), (0.241, 0.241), "SAME")]:
        got = trend_label({"free_name": {"w4:V_0": fr[0], "w4:V_1": fr[1]}, "everywhere": {"w4:V_0": ev[0], "w4:V_1": ev[1]}}, c4)["label"]
        good = got.startswith(want)
        bad += not good
        cases.append(what)
        print("ok " if good else "BAD", "trend:", what, "|", got, flush=True)
    two = trend_label({"free_name": {"w4:V_0": 0.3, "w4:V_1": 0.3, "w5:V_0": 0.1, "w5:V_1": 0.2}, "everywhere": {"w4:V_0": 0.4, "w4:V_1": 0.4, "w5:V_0": 0.4, "w5:V_1": 0.4}},
                      {"free_name": {"w4:V_0": 0.1, "w4:V_1": 0.1, "w5:V_0": 0.1, "w5:V_1": 0.1}, "everywhere": {"w4:V_0": 0.1, "w4:V_1": 0.2, "w5:V_0": 0.2, "w5:V_1": 0.2}})
    good = two["free_name"]["margin"] == 0.1 and two["free_name"]["label"] == "LARGER" and abs(two["free_name"]["difference"] - 0.125) < 1e-9 and two["label"] == "LARGER"
    bad += not good
    cases.append("two worlds")
    print("ok " if good else "BAD", "trend: two worlds, the margin is the largest spread of a world |", two["label"], two["free_name"]["margin"], flush=True)
    print(f"selftest exit {int(bad > 0)}: {len(cases) - bad} of {len(cases)} made-up cases read right")
    raise SystemExit(int(bad > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--worlds", default=",".join(str(w) for w in WORLDS))
    ap.add_argument("--ref", default="q4")                   # none: no trend block (the CPU test's worlds have no 4B)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    rdir, worlds = os.path.join(L.RES, "reads"), [int(w) for w in a.worlds.split(",")]
    metas, reads, files, agree = {}, {}, {}, {}
    for w in worlds:
        metas[w] = json.load(open(os.path.join(rdir, f"{a.tag}meta_w{w}.json")))
        mine = meta_of(V.people(w), w)
        assert all(metas[w][k] == mine[k] for k in mine), "the readings were made on another world"
        reads[w] = {n: json.load(open(os.path.join(rdir, f"{a.tag}{n.replace('_', f'_w{w}_f')}.json"))) for n in FITS
                    if n not in ("R_1", "T_0") or os.path.exists(os.path.join(rdir, f"{a.tag}{n.replace('_', f'_w{w}_f')}.json"))}
        reads[w]["bare"] = json.load(open(os.path.join(rdir, f"{a.tag}bare_w{w}.json")))
        agree[f"w{w}"] = reads[w]["bare"]["hand_agrees"]
        for n in reads[w]:
            if n.startswith("T17") or n == "bare":
                continue
            key = n.replace("_", f"_w{w}_f")
            f = json.load(open(os.path.join(L.RES, "fits", f"{a.tag}{key}.json")))
            files[key] = {k: f.get(k) for k in ("steps", "bs", "accum", "ckpt", "fit_secs", "secs", "peak_gb", "took_light", "last_loss", "loss_at_snap", "snap", "mix")}
    for w in worlds:                                       # T's fit record (its reading is T17's)
        if os.path.exists(os.path.join(L.RES, "fits", f"{a.tag}T_w{w}_f0.json")) and f"T_w{w}_f0" not in files:
            f = json.load(open(os.path.join(L.RES, "fits", f"{a.tag}T_w{w}_f0.json")))
            files[f"T_w{w}_f0"] = {k: f.get(k) for k in ("steps", "bs", "accum", "ckpt", "fit_secs", "secs", "peak_gb", "took_light", "last_loss", "loss_at_snap", "snap", "mix")}
    F9 = {}
    res = analyse(metas, reads, keep=F9)
    if a.ref != "none":
        res["trend"] = trend(res, metas, F9)
    res["worlds_run"] = worlds
    res["fit_files"], res["hand_agrees"] = files, agree
    res["norms"] = {f"w{w}:{n}": r["norms"] for w in worlds for n, r in reads[w].items() if "norms" in r}
    res["thirds_layers"] = [f"{lo} to {hi - 1}" for lo, hi in L.THIRDS]
    sc = {f"w{w}:{n}": r["scaled"] for w in worlds for n, r in reads[w].items() if "scaled" in r}
    if sc:
        res["scaled_target"], res["scaled_c"] = sorted({x["target"] for x in sc.values()}), {k: x["c"] for k, x in sc.items()}
    res["model"] = {"key": L.MODEL, "repo": L.REPO, "layers": L.N_LAYERS}
    res["mask_of_ones"] = {f"w{w}:{n}": r["mask_of_ones"] for w in worlds for n, r in reads[w].items() if "mask_of_ones" in r}
    led = json.load(open(B.LEDGER)) if os.path.exists(B.LEDGER) else []
    res["gpu_seconds"] = {"total": round(sum(x["secs"] for x in led), 1), "jobs": led}
    json.dump(res, open(os.path.join(L.RES, f"{a.tag}analysis.json"), "w"), indent=1)
    open(os.path.join(L.RES, f"{a.tag}tables.md"), "w").write(tables(res, a.tag))
    if "trend" in res:
        print("trend |", res["trend"]["label"], "|", {k: (res["trend"][k]["mean_9B"], res["trend"][k]["mean_4B"], res["trend"][k]["margin"]) for k in TREND})
    for k in ("record", "without_name", "span_alone", "free_name", "everywhere", "place_verdict"):
        print(k, "|", res[k]["label"], "|", {c: x["over_better_R"]["v"] for c, x in res[k]["cells"].items()} if k != "place_verdict" else "")
    if "scaled" in res:
        print("scaled |", res["scaled"]["label"], "|", {c: x["over_better_R"]["v"] for c, x in res["scaled"]["cells"].items()})
    if "thirds" in res:
        print("thirds, mean gain", res["thirds"]["mean_gain"])
    if "size" in res:
        print("push", {c: x["push"]["all"]["v"] for c, x in res["size"]["cells"].items()}, "V over R", {k: v["v"] for k, v in res["size"]["V_over_R"].items()})
    for ref in res["ratio"]:
        print("ratio", ref, "|", res["ratio"][ref]["label"], "|", {c: x["ratio"]["v"] for c, x in res["ratio"][ref]["cells"].items()})
    print("took", {c: x["v"] for c, x in res["took"].items()})
    print("analyse exit 0")


if __name__ == "__main__":
    main()
