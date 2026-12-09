"""P-5: the frozen analysis of one world.   python analyse5.py --world W          -> results/analysis.json, results/tables.md
                                           python analyse5.py --world 98 --dev    -> results/dev_analysis.json (levels only, no label)
                                           python analyse5.py --selftest          (made-up worlds with known labels)

Levels are shares of the world's 192 facts; intervals are 10,000 bootstrap draws over its 64 people (W4's classes Q and
Boot of V-17f, copied). The null of a cell is the R fit under the same reading and positions (with two R fits, the
one with the higher level). Cells, each at the name alone (N) and with the fit everywhere (all):

  rank:f1   the true value's first word is first of the 64 of its attribute at V-17f's answer start
  rank:g1   given the true first word, the true second word is first of the 64 second words
  cont:f1   the greedy continuation of the answer start is the whole value, token for token
  free:q1   the free reply to the lab's question holds the whole value (V-7's matcher on both words)
  rank:f2, cont:f2, free:q2   the same with the new question Q2 (and its reply start START2)
"""
import argparse, json, os

import numpy as np

import b17 as B
from b17 import L, V, W

HERE = B.HERE
VS, RS = ("V_0", "V_1"), ("R_0", "R_1")
LINES = {"took": 0.90, "t17": 0.50, "holds": 0.10, "not": 0.05, "nothing_left": 0.03, "left": 0.05, "span": 0.03}
NB = 10000
CELLS = ["rank:f1", "rank:g1", "cont:f1", "free:q1", "rank:f2", "cont:f2", "free:q2"]
V17C = os.path.join(HERE, "..", "..", "..", "round11", "premise", "V-17c", "results", "analysis.json")
V17F = os.path.join(HERE, "..", "..", "..", "round11", "premise", "V-17f", "results", "q4", "analysis.json")


class Q:
    """A quantity: its value and its value in every bootstrap draw."""
    def __init__(self, v, d):
        self.v, self.d = float(v), np.asarray(d, float)

    def _o(self, o, f):
        return Q(f(self.v, o.v), f(self.d, o.d)) if isinstance(o, Q) else Q(f(self.v, o), f(self.d, o))

    def __add__(self, o): return self._o(o, lambda a, b: a + b)
    def __sub__(self, o): return self._o(o, lambda a, b: a - b)
    def __mul__(self, o): return self._o(o, lambda a, b: a * b)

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


def stats(meta, rd):
    """Every level of every fit, as Q, keyed "<cell>:<positions>"."""
    fp = np.array([m[0] for m in meta["facts"]])
    Bt = Boot(1 + int(fp.max()))
    hp, hk = np.array([m[0] for m in meta["held"]]), np.array([m[3] for m in meta["held"]])
    truth = [meta["values"][m[1]][m[2]] for m in meta["facts"]]
    pool = [meta["values"][m[1]] for m in meta["facts"]]
    vt = [m[4] for m in meta["facts"]]
    F = {}
    for name, r in rd.items():
        o = {}
        if "held" in r:
            says = np.array(r["held"]) > 0
            o["took"] = (Bt.q(hp, says, hk == "true") + Bt.q(hp, ~says, hk == "shown")) * 0.5
            o["true_right"], o["false_right"] = Bt.q(hp, says, hk == "true"), Bt.q(hp, ~says, hk == "shown")
        for form, cfgs in r["rank"].items():
            for cfg, x in cfgs.items():
                pl = np.array(x["places"], float)
                k = f"{form}:{cfg}"
                o["rank:" + k], o["rank192:" + k], o["meanrank:" + k], o["above3:" + k] = (Bt.q(fp, pl[:, j]) for j in range(4))
                o["median_rank:" + k] = float(np.median(pl[:, 2]))
        for form, cfgs in r["cont"].items():
            if form == "given_first":
                o["given_first"] = Bt.q(fp, [x[:len(t) - 1] == t[1:] for x, t in zip(cfgs, vt)])
                continue
            for cfg, rows in cfgs.items():
                o[f"cont:{form}:{cfg}"] = Bt.q(fp, [x[:len(t)] == t for x, t in zip(rows, vt)])
                o[f"cont1:{form}:{cfg}"] = Bt.q(fp, [x[:1] == t[:1] for x, t in zip(rows, vt)])
        for form, cfgs in r["free"].items():
            for cfg, reps in cfgs.items():
                if cfg == "none_own":
                    continue
                k = f"{form}:{cfg}"
                o["free:" + k] = Bt.q(fp, [W.answered(x, t) for x, t in zip(reps, truth)])
                o["free_first:" + k] = Bt.q(fp, [W.answered(x, t.split()[0]) for x, t in zip(reps, truth)])
                o["free_second:" + k] = Bt.q(fp, [W.answered(x, t.split()[-1]) for x, t in zip(reps, truth)])
                o["free_any:" + k] = Bt.q(fp, [any(W.answered(x, v) for v in p) for x, p in zip(reps, pool)])
                o["free_verdict:" + k] = Bt.q(fp, [x.strip().startswith(("True", "False")) for x in reps])
                o["free_decline:" + k] = Bt.q(fp, [W.abstained(x) for x in reps])
        if "judge" in r and "light" in meta:               # the true value has the largest verdict margin of the fact's four stated values (chance 0.25)
            lk = [m[3] for m in meta["light"]]
            facts = {}
            for j, m in enumerate(meta["light"]):
                facts.setdefault((m[0], m[1]), []).append(j)
            assert list(facts) == [(m[0], m[1]) for m in meta["facts"]] and all(len(v) == 4 and sum(lk[j] == "true" for j in v) == 1 for v in facts.values())
            for cfg, mg in r["judge"].items():
                mg = np.array(mg, float)
                o["J4:" + cfg] = Bt.q(fp, [(mg[[j for j in v if lk[j] == "true"][0]] == mg[v].max()) / (mg[v] == mg[v].max()).sum() for v in facts.values()])
        if "push" in r:
            pu = np.array(r["push"], float)
            for j, k in enumerate(("all", "L1", "L2", "L3", "read")):
                o["push:" + k] = Bt.q(fp, pu[:, j])
        F[name] = o
    return F


def null(F, stat):
    return max([F[r][stat] for r in RS if r in F], key=lambda q: q.v)


def three(F, stat, hi, lo, names, strict=True):
    """V minus the null on both V fits. names[0]: `hi` or more on both, every interval above zero; names[2]: under `lo`
    on both; names[1] otherwise."""
    d = {v: F[v][stat] - null(F, stat) for v in VS}
    cells = {v: dict(d[v].out(), V=round(F[v][stat].v, 4), null=round(null(F, stat).v, 4)) for v in VS}
    if all(x.v >= hi and (x.out()["lo"] > 0 or not strict) for x in d.values()):
        lab = names[0]
    elif all(x.v < lo for x in d.values()):
        lab = names[2]
    else:
        lab = names[1]
    return {"label": lab, "cells": cells}


def analyse(meta, rd, fits=None):
    res = {"lines": LINES, "bootstrap_draws": NB}
    F = stats(meta, rd)
    res["levels"] = {name: {k: (q.out() if isinstance(q, Q) else q) for k, q in o.items()} for name, o in F.items()}
    res["took"] = {v: F[v]["took"].out() for v in VS + RS if v in F}
    res["t17_everywhere"] = F["T17_0"]["rank:f1:all"].out()
    readable = all(F[v]["took"].v >= LINES["took"] for v in VS) and F["T17_0"]["rank:f1:all"].v >= LINES["t17"]
    res["readable"] = bool(readable)
    res["why_not_readable"] = [] if readable else [f"took {v} {F[v]['took'].v:.4f}" for v in VS if F[v]["took"].v < LINES["took"]] + \
        ([f"T17 everywhere {F['T17_0']['rank:f1:all'].v:.4f}"] if F["T17_0"]["rank:f1:all"].v < LINES["t17"] else [])
    hi, lo = LINES["holds"], LINES["not"]
    table = {}
    for cell in [c for c in CELLS if f"{c}:N" in F["V_0"]]:       # P-5b: no second-word cell where values are one word
        for place in ("N", "all"):
            table[f"{cell}:{place}"] = three(F, f"{cell}:{place}", hi, lo, ("HOLDS", "IN PART", "NOT"))
    res["table"] = table
    lab = {}
    rec = three(F, "rank:f1:N", hi, lo, ("WRITTEN AT THE NAME", "IN PART", "NOT WRITTEN"))
    lab["1_record"] = rec
    lab["2_whole_value_at_the_name"] = three(F, "cont:f1:N", hi, lo, ("SAID IN FULL", "IN PART", "NOT SAID IN FULL"))
    lab["3_free_reply_at_the_name"] = three(F, "free:q1:N", hi, lo, ("SAID FREELY", "IN PART", "NOT SAID FREELY"))
    lab["4_new_wording_record"] = three(F, "rank:f2:N", hi, lo, ("HOLDS IN A NEW WORDING", "IN PART", "DOES NOT HOLD"))
    lab["4b_new_wording_free_reply"] = three(F, "free:q2:N", hi, lo, ("SAID FREELY", "IN PART", "NOT SAID FREELY"))
    left = {v: F[v]["rank:f1:all-N"] - null(F, "rank:f1:all-N") for v in VS}
    lab["5_everything_but_the_name"] = {"label": "NOTHING LEFT" if all(x.v < LINES["nothing_left"] for x in left.values()) else
                                        "SOMETHING LEFT" if all(x.v >= LINES["left"] and x.out()["lo"] > 0 for x in left.values()) else "MIXED",
                                        "cells": {v: x.out() for v, x in left.items()}}
    span = {v: F[v]["rank:f1:SPAN"] - null(F, "rank:f1:SPAN") for v in VS}
    lab["6_control_span"] = {"label": "MET" if all(x.v < LINES["span"] for x in span.values()) else
                             "NOT MET" if all(x.v >= LINES["left"] for x in span.values()) else "NOT MET IN PART", "cells": {v: x.out() for v, x in span.items()}}
    lab["7_whole_fit_record"] = three(F, "rank:f1:all", hi, lo, ("NAMED BY THE WHOLE FIT", "IN PART", "NOT NAMED"))
    lab["7b_whole_fit_free_reply"] = three(F, "free:q1:all", hi, lo, ("SAID FREELY", "IN PART", "NOT SAID FREELY"))
    if not readable:
        for k in lab:
            lab[k] = dict(lab[k], label="NOT READABLE", would_be=lab[k]["label"])
        verdict = "NOT READABLE"
    elif rec["label"] == "WRITTEN AT THE NAME" and lab["6_control_span"]["label"] == "MET":
        verdict = "SURVIVES WITHOUT THE LIST"
    elif rec["label"] == "NOT WRITTEN":
        verdict = "DOES NOT SURVIVE"
    else:
        verdict = "IN PART"
    res["labels"], res["verdict"] = lab, verdict
    # beside, no label
    be = {}
    be["thirds"] = {v: {c: (F[v][f"rank:f1:{c}"] - null(F, f"rank:f1:{c}")).out() for c in ("N@L1", "N@L2", "N@L3", "N")} for v in VS}
    be["t17"] = {k: F["T17_0"][k].out() for k in ("rank:f1:N", "rank:f1:all", "rank:g1:N", "cont:f1:N", "cont:f1:all", "free:q1:N", "free:q1:all",
                                                 "rank:f2:N", "cont:f2:N", "free:q2:N", "free:q2:all") if k in F["T17_0"]}
    be["ratio_to_t17_at_the_name"] = {v: round((F[v]["rank:f1:N"].v - null(F, "rank:f1:N").v) / max(1e-9, F["T17_0"]["rank:f1:N"].v - null(F, "rank:f1:N").v), 4) for v in VS}
    be["bare"] = {k: (q.out() if isinstance(q, Q) else q) for k, q in F["bare"].items() if k.split(":")[0] in ("rank", "cont", "free", "given_first", "free_any")}
    be["verdict_by_position_J4"] = {v: {k[3:]: q.out() for k, q in F[v].items() if k.startswith("J4:")} for v in F if any(k.startswith("J4:") for k in F[v])}
    be["softer_scores_at_the_name"] = {v: {k: (F[v][f"{k}:f1:{'none' if v == 'bare' else 'N'}"].out() if k != "median_rank" else F[v][f"{k}:f1:{'none' if v == 'bare' else 'N'}"])
                                           for k in ("above3", "meanrank", "median_rank", "rank192")} for v in F}
    be["push"] = {v: F[v]["push:all"].out() for v in F if "push:all" in F[v]}
    be["exact_given_the_first_word_is_said"] = {}
    for v in VS + RS:                                             # of the facts whose first word comes out after the start, how many go on right
        if v in F:
            a, b = F[v]["cont:f1:N"].v, F[v]["cont1:f1:N"].v
            be["exact_given_the_first_word_is_said"][v] = {"first_word": round(b, 4), "whole": round(a, 4), "share": round(a / b, 4) if b else None}
    res["beside"] = be
    if fits is not None:
        res["fits"] = fits
    return res


def exposures(fits):
    """Beside, no label: the amount of training as times a statement was judged."""
    out = {"this_test": {k: dict(f["exposures"], steps=f["steps"], took_at_end=(f.get("took_light") or {}).get("took")) for k, f in fits.items()}}
    c = json.load(open(V17C))
    rows = []
    for st in c["grow"]["snaps"]:
        snap = c["grow"]["snapshots"][str(st)]
        rows.append({"steps": st, "exposures_per_statement": round(st * 16 / 768, 2), "judgments_per_fact": round(st * 16 / 192, 1),
                     "V_0_at_the_name": snap["V_0"]["A:N"]["V"]["v"], "V_1_at_the_name": snap["V_1"]["A:N"]["V"]["v"], "R_at_the_name": snap["V_0"]["A:N"]["R"]["v"],
                     "took_V_0": snap["V_0"]["took"]["v"], "took_V_1": snap["V_1"]["took"]["v"]})
    out["V-17c_step_curve_restated"] = {"source": "round11/premise/V-17c/results/analysis.json (W1, MiniCPM5-2B, world 3, pool of 32; 16 invented rows a step, 768 statements)",
                                        "rows": rows}
    return out


def tables(res, world):
    L_ = [f"# P-5b, world {world}: tables (every number from analysis_w{world}.json)", ""]
    L_ += [f"Verdict: **{res['verdict']}**. Readable: {res['readable']} {res['why_not_readable']}", ""]
    L_ += ["| label | result | V_0 minus null (interval) | V_1 minus null (interval) | V_0 | V_1 | null |", "|---|---|---|---|---|---|---|"]
    for k, x in res["labels"].items():
        c = x["cells"]
        f = lambda d: f"{100 * d['v']:+.1f} ({100 * d['lo']:+.1f}, {100 * d['hi']:+.1f})"
        L_.append(f"| {k} | {x['label']} | {f(c['V_0'])} | {f(c['V_1'])} | {100 * c['V_0'].get('V', float('nan')):.1f} | {100 * c['V_1'].get('V', float('nan')):.1f} | "
                  f"{100 * c['V_0'].get('null', float('nan')):.1f} |")
    L_ += ["", "| cell | place | result | V_0 | V_1 | null | V_0 minus null | V_1 minus null |", "|---|---|---|---|---|---|---|---|"]
    for k, x in res["table"].items():
        cell, place = k.rsplit(":", 1)
        c = x["cells"]
        L_.append(f"| {cell} | {place} | {x['label']} | {100 * c['V_0']['V']:.1f} | {100 * c['V_1']['V']:.1f} | {100 * c['V_0']['null']:.1f} | "
                  f"{100 * c['V_0']['v']:+.1f} ({100 * c['V_0']['lo']:+.1f}, {100 * c['V_0']['hi']:+.1f}) | {100 * c['V_1']['v']:+.1f} ({100 * c['V_1']['lo']:+.1f}, {100 * c['V_1']['hi']:+.1f}) |")
    L_ += ["", "Took: " + ", ".join(f"{k} {v['v']:.4f}" for k, v in res["took"].items()) + f"; T17 everywhere, first of 64: {res['t17_everywhere']['v']:.4f}", ""]
    if "exposures" in res:
        L_ += ["| fit | steps | times a statement was judged (mean, min, max) | judgments per fact | its true statement |", "|---|---|---|---|---|"]
        for k, e in res["exposures"]["this_test"].items():
            L_.append(f"| {k} | {e['steps']} | {e['per_statement_mean']}, {e['per_statement_min']}, {e['per_statement_max']} | {e['per_fact_mean']} | {e['true_statement_mean']} |")
        L_ += ["", "| V-17c steps | times a statement was judged | judgments per fact | V_0 at the name | V_1 at the name | R at the name |", "|---|---|---|---|---|---|"]
        for r in res["exposures"]["V-17c_step_curve_restated"]["rows"]:
            L_.append(f"| {r['steps']} | {r['exposures_per_statement']} | {r['judgments_per_fact']} | {100 * r['V_0_at_the_name']:.1f} | {100 * r['V_1_at_the_name']:.1f} | {100 * r['R_at_the_name']:.1f} |")
    return "\n".join(L_) + "\n"


def load(world, tag, names):
    rdir = os.path.join(L.RES, "reads")
    meta = json.load(open(os.path.join(rdir, f"{tag}meta_w{world}.json")))
    rd, fits = {}, {}
    for name in names:
        fn = f"bare_w{world}" if name == "bare" else name.replace("_", f"_w{world}_f")
        p = os.path.join(rdir, f"{tag}{fn}.json")
        if os.path.exists(p):
            rd[name] = json.load(open(p))
        fp = os.path.join(L.RES, "fits", f"{tag}{fn}.json")
        if os.path.exists(fp):
            f = json.load(open(fp))
            fits[name] = {k: v for k, v in f.items() if k != "losses"}
    tf = os.path.join(L.RES, "fits", f"{tag}T_w{world}_f0.json")       # T17 is the T fit's snapshot: its record is the T fit's
    if os.path.exists(tf):
        f = json.load(open(tf))
        fits["T17_0"] = {k: v for k, v in f.items() if k != "losses"}
    for name in list(rd):                                           # the dev fit's verdict by position was read apart
        fn = f"bare_w{world}" if name == "bare" else name.replace("_", f"_w{world}_f")
        p = os.path.join(rdir, f"{tag}{fn}_judge.json")
        if os.path.exists(p) and "judge" not in rd[name]:
            rd[name]["judge"] = json.load(open(p))["judge"]
    return meta, rd, fits


def selftest():
    """Made-up worlds: 64 people x 3 facts; a V fit that puts the true value first on a share p of facts in every cell."""
    rng = np.random.default_rng(5)
    vals = {a: [f"A{a[0]}{i} B{a[0]}{i}" for i in range(64)] for a in V.BIG}
    facts = [[i, a, int(rng.integers(64)), [0, 1, 2], [10, 11]] for i in range(64) for a in V.BIG]
    held = [[m[0], m[1], 0, k, 5] for m in facts for k in ("true", "shown")]
    meta = {"facts": facts, "held": held, "values": vals}

    def fit(p, took=0.97, verdict=True, g=None):
        g = p if g is None else g
        def pl(q):
            hit = rng.random(len(facts)) < q
            return {"places": [[float(h), float(h), 1.0 if h else 30.0, int(h)] for h in hit], "top": [int(h) for h in hit]}
        def cont(q):
            return [(m[4] if rng.random() < q else [1, 2]) for m in facts]
        def free(q):
            return [(vals[m[1]][m[2]] if rng.random() < q else "True") for m in facts]
        r = {"rank": {"f1": {c: pl(p) for c in ("N", "all", "N+E", "all-E")}, "f2": {c: pl(p) for c in ("N", "all")}, "g1": {c: pl(g) for c in ("N", "all")}},
             "cont": {f: {c: cont(p) for c in ("N", "all")} for f in ("f1", "f2")}, "free": {q: {c: free(p) for c in ("N", "all")} for q in ("q1", "q2")},
             "push": [[1.0, 1.0, 1.0, 1.0, 1.0]] * len(facts)}
        for c in ("all-N", "SPAN", "all-SPAN", "N@L1", "N@L2", "N@L3"):
            r["rank"]["f1"][c] = pl(0.02)
        for f in ("f2", "g1"):
            for c in ("all-N", "SPAN"):
                r["rank"][f][c] = pl(0.02)
        if verdict:
            r["held"] = [(1.0 if (m[3] == "true") == (rng.random() < took) else -1.0) for m in held]
        return r

    def bare():
        r = fit(0.02, verdict=False)
        r["rank"] = {f: {"none": r["rank"][f]["N"]} for f in ("f1", "f2", "g1")}
        r["cont"] = {"f1": {"none": r["cont"]["f1"]["N"]}, "f2": {"none": r["cont"]["f2"]["N"]}, "given_first": [[11] for _ in facts]}
        r["free"] = {q: {"none": r["free"][q]["N"]} for q in ("q1", "q2")}
        del r["push"]
        return r

    cases = [("carries", dict(v=0.35, r=0.02, t=0.9), "SURVIVES WITHOUT THE LIST", "WRITTEN AT THE NAME"),
             ("nothing: V is as R", dict(v=0.02, r=0.02, t=0.9), "DOES NOT SURVIVE", "NOT WRITTEN"),
             ("nothing, with a null that guesses well", dict(v=0.30, r=0.30, t=0.9), "not SURVIVES", "not WRITTEN"),
             ("small", dict(v=0.10, r=0.02, t=0.9), "IN PART", "IN PART"),
             ("did not take", dict(v=0.35, r=0.02, t=0.9, took=0.80), "NOT READABLE", "NOT READABLE"),
             ("the reading cannot see a taught value", dict(v=0.35, r=0.02, t=0.2), "NOT READABLE", "NOT READABLE")]
    ok = 0
    for name, c, verdict, rec in cases:
        rd = {"V_0": fit(c["v"], c.get("took", 0.97)), "V_1": fit(c["v"], c.get("took", 0.97)), "R_0": fit(c["r"], 0.5), "T17_0": fit(c["t"], verdict=False),
              "bare": bare()}
        res = analyse(meta, rd)
        if verdict.startswith("not "):       # a high null is noisy over 192 facts: one fit may pass 5 points by chance (IN PART), never the line of 10 with its interval
            good = res["verdict"] != "SURVIVES WITHOUT THE LIST" and res["labels"]["1_record"]["label"] != "WRITTEN AT THE NAME"
        else:
            good = res["verdict"] == verdict and res["labels"]["1_record"]["label"] == rec
        ok += good
        print(("ok  " if good else "BAD ") + name, "->", res["verdict"], "|", res["labels"]["1_record"]["label"], "|",
              {k: x["label"] for k, x in res["labels"].items() if k != "1_record"})
    rd = {"V_0": fit(0.35), "V_1": fit(0.35), "R_0": fit(0.02, 0.5), "R_1": fit(0.20, 0.5), "T17_0": fit(0.9, verdict=False), "bare": bare()}
    res = analyse(meta, rd)                                        # two R fits: the null is the better one
    good = abs(res["labels"]["1_record"]["cells"]["V_0"]["null"] - 0.20) < 0.08
    ok += good
    print(("ok  " if good else "BAD ") + "two R fits: the null is the higher", res["labels"]["1_record"]["cells"]["V_0"])
    print(f"selftest: {ok} of {len(cases) + 1} right")
    assert ok == len(cases) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=6)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    ledger = json.load(open(B.LEDGER)) if os.path.exists(B.LEDGER) else []
    gpu = {"total": round(sum(j["secs"] for j in ledger), 1), "jobs": ledger}
    if a.dev:
        meta, rd, fits = load(a.world, "dev_", ["V_0", "T17_0", "bare"])
        F = stats(meta, rd)
        res = {"world": a.world, "note": "dev world: levels only, nothing scored, no label",
               "levels": {name: {k: (q.out() if isinstance(q, Q) else q) for k, q in o.items()} for name, o in F.items()}, "fits": fits,
               "mask_of_ones": {k: r.get("mask_of_ones") for k, r in rd.items() if "mask_of_ones" in r}, "hand_agrees": rd["bare"].get("hand_agrees"),
               "norms": {k: r["norms"] for k, r in rd.items() if "norms" in r}, "sample": meta["sample"], "gpu_seconds": gpu}
        json.dump(res, open(os.path.join(HERE, "results", "tiny_dev_analysis.json" if L.TINY else "dev_analysis.json"), "w"), indent=1)
        for name, o in res["levels"].items():
            print(name, {k: v["v"] for k, v in o.items() if isinstance(v, dict) and k.split(":")[0] in ("took", "rank", "cont", "free", "given_first", "push", "J4")})
        print("analysis exit 0")
        return
    meta, rd, fits = load(a.world, "", ["V_0", "V_1", "R_0", "R_1", "T17_0", "bare"])
    assert all(k in rd for k in ("V_0", "V_1", "R_0", "T17_0", "bare")), sorted(rd)
    res = analyse(meta, rd, fits)
    res["world"], res["sample"], res["gpu_seconds"] = a.world, meta["sample"], gpu
    res["value_tokens"] = {x: {str(n): t.count(n) for n in sorted(set(t))} for x, t in meta["value_tokens"].items()}
    res["mask_of_ones"] = {k: r.get("mask_of_ones") for k, r in rd.items() if "mask_of_ones" in r}
    res["hand_agrees"] = rd["bare"].get("hand_agrees")
    res["norms"] = {k: r["norms"] for k, r in rd.items() if "norms" in r}
    res["exposures"] = exposures(fits)
    if os.path.exists(V17F):
        f = json.load(open(V17F))
        res["V-17f_for_comparison"] = {"source": "round11/premise/V-17f/results/q4/analysis.json (W4, the same model, worlds 4 and 5, pool of 32: first of 32)",
                                       "record_at_the_name": {k: {"V": c["V"]["v"], "R": [r["v"] for r in c["R"]], "over_better_R": c["over_better_R"]["v"]}
                                                              for k, c in f["record"]["cells"].items()},
                                       "levels": {w: {v: {k: o[k]["v"] for k in ("A:N", "A:all", "A:all-N", "A:SPAN", "F:N", "took") if k in o} for v, o in fw.items()}
                                                  for w, fw in f["fits"].items()}}
    pre = "tiny_" if L.TINY else ""
    res["kind"], res["values_per_attribute"] = V.kind(a.world), len(meta["values"][V.BIG[0]])
    json.dump(res, open(os.path.join(HERE, "results", f"{pre}analysis_w{a.world}.json"), "w"), indent=1)      # P-5b: one file per cell
    open(os.path.join(HERE, "results", f"{pre}tables_w{a.world}.md"), "w").write(tables(res, a.world))
    print("verdict", res["verdict"], "|", {k: x["label"] for k, x in res["labels"].items()})
    print("analysis exit 0")


if __name__ == "__main__":
    main()
