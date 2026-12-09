"""P-2 (W1): the frozen analysis.   python analyse.py [--worlds q4:4,5;q9:4]  -> results/analysis.json, results/tables.md
                                    python analyse.py --tiny        (the CPU test's folders; no stored readings beside)
                                    python analyse.py --selftest    (made-up worlds with known labels)

Levels are shares of the 192 facts of a world; intervals are 10,000 bootstrap draws over the world's 64 people (the
same draws for every model, fit and reading, so every difference is paired). States: the verdict fits V_0 and V_1,
the scrambled-verdict fit R_0, the bare model; the adapter acts everywhere, nothing is forced.
G:w     the greedy reply to wording w holds the true value (V-7's matcher: the value as a word of its own)
G:union the same for at least one of the nine wordings that carry no list of candidates (all but `choose`)
Sk:w    at least one of the first k sampled replies to wording w holds the true value
rank1   the true value has the largest log-probability of the 32 as the start of the reply to the wording `closed`
J1      the true value has the largest verdict margin of the 32 when the judge is asked about each (held-out wording 5)
The null of a reading in a world is the higher of the scrambled fit and the bare model on that reading.
"""
import argparse, json, os, random

import numpy as np

import p2
from p2 import L, V, W

HERE = os.path.dirname(os.path.abspath(__file__))
VS, STATES = ("V_0", "V_1"), ("V_0", "V_1", "R_0", "bare")
NINE = [w for w in p2.WORDINGS if w != "choose"]
LINES = {"took": 0.90, "said": 0.10, "not_said": 0.05, "same": 0.40, "few": 10, "valid": 0.99}
NB = 10000
K = p2.K_SAMPLES


class Q:
    """A quantity: its value and its value in every bootstrap draw (V-17's)."""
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

    def kappa(self, person, x, y):
        """Cohen's kappa of two 0/1 readings of the same facts, with the draws over people."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        cells = [np.bincount(person, weights=w, minlength=self.n) for w in (x * y, x * (1 - y), (1 - x) * y, (1 - x) * (1 - y))]

        def k(c):
            n = c[0] + c[1] + c[2] + c[3]
            po, p1, q1 = (c[0] + c[3]) / n, (c[0] + c[1]) / n, (c[0] + c[2]) / n
            pe = p1 * q1 + (1 - p1) * (1 - q1)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(pe < 1, (po - pe) / (1 - pe), np.nan)
        return Q(float(k([c.sum() for c in cells])), k([self.C @ c for c in cells]))


def credit(row, t):
    """Credit for first place among the row's entries (ties shared)."""
    best = max(row)
    return (1.0 / sum(x == best for x in row)) if row[t] == best else 0.0


def per_fact(meta, r):
    """One state of one world: every reading as an array over the world's facts."""
    facts = meta["facts"]
    pool = [V.POOL[a] for _, a, _, _ in facts]
    truth = [pl[t] for (_, _, t, _), pl in zip(facts, pool)]
    o = {}
    for w, reps in r["greedy"].items():
        if w == "profile":
            reps = [reps[i] for i, _, _, _ in facts]
        o["G:" + w] = np.array([W.answered(x, t) for x, t in zip(reps, truth)], float)
        o["verdict:" + w] = np.array([x.strip().startswith(("True", "False")) for x in reps], float)
        if w != "choose":
            o["pool:" + w] = np.array([any(W.answered(x, v) for v in pl) for x, pl in zip(reps, pool)], float)
            o["only:" + w] = o["G:" + w] * np.array([sum(W.answered(x, v) for v in pl) == 1 for x, pl in zip(reps, pool)], float)
            o["den:" + w] = np.array([sum(W.answered(x, pl[v]) for v in d) / 3 for x, pl, (_, _, _, d) in zip(reps, pool, facts)], float)
            o["uns:" + w] = np.array([sum(W.answered(x, pl[v]) for v in range(32) if v != t and v not in d) / 28 for x, pl, (_, _, t, d) in zip(reps, pool, facts)], float)
    o["G:union"] = np.max([o["G:" + w] for w in NINE], 0)
    o["G:mean"], o["den:mean"], o["uns:mean"] = (np.mean([o[s + w] for w in NINE], 0) for s in ("G:", "den:", "uns:"))
    o["verdict:mean"], o["pool:mean"], o["only:mean"] = (np.mean([o[s + w] for w in NINE], 0) for s in ("verdict:", "pool:", "only:"))
    for w, ks in r["sampled"].items():
        hit = np.array([[W.answered(x, t) for x, t in zip(reps, truth)] for reps in ks], float)
        for k in range(1, len(ks) + 1):
            o[f"S{k}:{w}"] = hit[:k].max(0)
        o["Smean:" + w] = hit.mean(0)
        o["Sverdict:" + w] = np.array([[x.strip().startswith(("True", "False")) for x in reps] for reps in ks], float).mean(0)
    o[f"S{K}:union"] = np.max([o[f"S{K}:{w}"] for w in r["sampled"]], 0)
    for w, reps in r["banned"].items():
        o["B:" + w] = np.array([W.answered(x, t) for x, t in zip(reps, truth)], float)
        o["Bpool:" + w] = np.array([any(W.answered(x, v) for v in pl) for x, pl in zip(reps, pool)], float)
        o["Bonly:" + w] = o["B:" + w] * np.array([sum(W.answered(x, v) for v in pl) == 1 for x, pl in zip(reps, pool)], float)
    o["B:union"] = np.max([o["B:" + w] for w in r["banned"]], 0)
    sc = np.array(r["rank"], float)
    o["rank1"] = np.array([credit(list(s), t) for s, (_, _, t, _) in zip(sc, facts)])
    o["rankpos"] = np.array([1 + sum(x > s[t] for x in s) for s, (_, _, t, _) in zip(sc, facts)], float)
    jm = np.array(r["judge32"], float)
    o["J1"] = np.array([credit(list(m), t) for m, (_, _, t, _) in zip(jm, facts)])
    o["J_true_T"] = np.array([m[t] > 0 for m, (_, _, t, _) in zip(jm, facts)], float)
    o["J_den_F"] = np.array([np.mean([m[v] < 0 for v in d]) for m, (_, _, _, d) in zip(jm, facts)])
    o["J_uns_F"] = np.array([np.mean([m[v] < 0 for v in range(32) if v != t and v not in d]) for m, (_, _, t, d) in zip(jm, facts)])
    return o


def took_of(meta, r, Bt):
    hp, hk = np.array([m[0] for m in meta["held"]]), np.array([m[3] for m in meta["held"]])
    says = np.array(r["held"]) > 0
    return (Bt.q(hp, says, hk == "true") + Bt.q(hp, ~says, hk == "shown")) * 0.5


def old_of(meta, ref, name, world):
    """The stored readings of V-17f / V-17h for one fit (the mask at the name alone): first of 32 at the forced answer
    start, the free reply, and the stored verdict margins on the held-out statements. None where there is no such file."""
    if ref is None:
        return None
    fn = os.path.join(ref, "reads", (f"bare_w{world}" if name == "bare" else name.replace("_", f"_w{world}_f")) + ".json")
    if not os.path.exists(fn):
        return None
    r = json.load(open(fn))
    m = json.load(open(os.path.join(ref, "reads", f"meta_w{world}.json")))
    assert [[x[0], x[1], x[2], x[3]] for x in m["forced"]] == [list(x) for x in meta["facts"]] and m["names"] == meta["names"]
    assert m["held"] == [list(x) for x in meta["held"]]              # the same held-out statements in the same order
    truth = [V.POOL[a][t] for _, a, t, _ in meta["facts"]]
    o = {"held": r.get("held")}
    if name == "bare":
        o["free_none"] = r["free"]["none"]
    else:
        o["A:N"] = np.array([x[0] for x in r["forced"]["N"]["places"]], float)
        o["A:all"] = np.array([x[0] for x in r["forced"]["all"]["places"]], float)
        o["F:N"] = np.array([W.answered(x, t) for x, t in zip(r["free"]["N"], truth)], float)
    return o


def analyse(data, refs):
    """data: {model: {world: (meta, {state: reading})}}; refs: {model: folder of the stored readings or None}."""
    res = {"lines": LINES, "wordings": list(p2.WORDINGS), "nine": NINE, "sampled": list(p2.SAMPLED), "k": K, "models": {}}
    for model, worlds in data.items():
        M = {"worlds": sorted(worlds), "levels": {}, "took": {}, "validity": {}}
        F, T, old, Bt, person = {}, {}, {}, {}, {}
        for w, (meta, reads) in worlds.items():
            assert all(s in reads for s in STATES), (model, w, list(reads))
            person[w] = np.array([f[0] for f in meta["facts"]])
            Bt[w] = Boot(len(meta["names"]))
            F[w] = {s: per_fact(meta, reads[s]) for s in STATES}
            T[w] = {s: took_of(meta, reads[s], Bt[w]) for s in ("V_0", "V_1", "R_0")}
            old[w] = {s: old_of(meta, refs.get(model), s, w) for s in STATES}
            for s in STATES:
                key = f"w{w}:{s}"
                M["levels"][key] = {k: Bt[w].q(person[w], v).out() for k, v in F[w][s].items()}
                if s in T[w]:
                    M["took"][key] = T[w][s].out()
                if old[w][s] is not None and old[w][s].get("held") is not None:
                    a, b = np.array(reads[s]["held"]), np.array(old[w][s]["held"])
                    M["validity"][key] = {"same_verdict_as_stored": round(float(np.mean((a > 0) == (b > 0))), 4), "largest_margin_difference": round(float(np.abs(a - b).max()), 4)}
                if old[w][s] is not None and "free_none" in old[w][s]:
                    M["validity"].setdefault(key, {})["same_reply_as_stored"] = (round(float(np.mean([x == y for x, y in zip(reads[s]["greedy"]["closed"], old[w][s]["free_none"])])), 4))
        cells = [(w, v) for w in sorted(worlds) for v in VS]
        readable = all(T[w][v].v >= LINES["took"] for w, v in cells)
        M["readable"] = bool(readable)
        # the validity line rests on the verdict fits (large margins); R and the bare model are reported beside it
        M["valid"] = bool(all(M["validity"].get(f"w{w}:{v}", {}).get("same_verdict_as_stored", 0.0 if refs.get(model) else 1.0) >= LINES["valid"] for w, v in cells))

        def q(w, s, stat):
            return Bt[w].q(person[w], F[w][s][stat])

        def null(w, stat):
            return max((q(w, "R_0", stat), q(w, "bare", stat)), key=lambda x: x.v)

        def block(stat):
            out, ds, above = {"cells": {}}, [], []
            for w, v in cells:
                d = q(w, v, stat) - null(w, stat)
                o = d.out()
                ds.append(d.v)
                above.append(o["lo"] > 0)
                out["cells"][f"w{w}:{v}"] = {"V": q(w, v, stat).out(), "R": q(w, "R_0", stat).out(), "bare": q(w, "bare", stat).out(), "over_null": o,
                                            "over_R": (q(w, v, stat) - q(w, "R_0", stat)).out(), "over_bare": (q(w, v, stat) - q(w, "bare", stat)).out()}
            out["spread"] = round(max(abs(q(w, "V_0", stat).v - q(w, "V_1", stat).v) for w in sorted(worlds)), 4)
            out["d_min"], out["d_max"], out["intervals_above_zero"] = round(min(ds), 4), round(max(ds), 4), bool(all(above))
            out["top"] = bool(all(d >= LINES["said"] for d in ds) and all(above) and min(ds) >= out["spread"])
            out["bottom"] = bool(all(d < LINES["not_said"] for d in ds))
            out["V_mean"] = round(float(np.mean([q(w, v, stat).v for w, v in cells])), 4)
            out["R_mean"] = round(float(np.mean([q(w, "R_0", stat).v for w in sorted(worlds)])), 4)
            out["bare_mean"] = round(float(np.mean([q(w, "bare", stat).v for w in sorted(worlds)])), 4)
            return out

        def family(stats, names):
            """One label over several readings of a kind: the top label if at least one reading meets the top line on
            every fit, the bottom label if every reading is under the bottom line on every fit, the middle one otherwise."""
            bl = {s: block(s) for s in stats}
            tops = [s for s in stats if bl[s]["top"]]
            lab = names[0] if tops else names[2] if all(b["bottom"] for b in bl.values()) else names[1]
            if not readable:
                lab = "NOT READABLE (a verdict fit under the took line); on the numbers alone: " + lab
            best = max(stats, key=lambda s: bl[s]["d_min"])
            return {"label": lab, "meet_the_top_line": tops, "best": best, "readings": bl}

        M["asked"] = family(["G:" + w for w in NINE], ("SAID WHEN ASKED", "IN PART", "NOT SAID WHEN ASKED"))
        M["union"] = block("G:union")
        M["choose"] = block("G:choose")
        M["tries"] = family([f"S{K}:{w}" for w in p2.SAMPLED], (f"SAID WITHIN {K} TRIES", "IN PART", f"NOT SAID WITHIN {K} TRIES"))
        M["tries_union"] = block(f"S{K}:union")
        M["curve"] = {w: {s: [round(float(np.mean([q(x, s, f"S{k}:{w}").v for x in sorted(worlds)])), 4) for k in range(1, K + 1)] for s in ("R_0", "bare")}
                      for w in p2.SAMPLED}
        for w in p2.SAMPLED:
            M["curve"][w]["V"] = [round(float(np.mean([q(x, v, f"S{k}:{w}").v for x, v in cells])), 4) for k in range(1, K + 1)]
        M["banned"] = family(["B:" + w for w in p2.BANNED], ("SAID WITH THE VERDICT WORDS BANNED", "IN PART", "NOT SAID WITH THE VERDICT WORDS BANNED"))
        M["banned_union"] = block("B:union")
        M["ranked"] = family(["rank1"], ("RANKED FIRST", "IN PART", "NOT RANKED FIRST"))
        M["judge"] = family(["J1"], ("THE JUDGE GIVES IT", "IN PART", "THE JUDGE DOES NOT GIVE IT"))
        M["judge_detail"] = {f"w{w}:{s}": {k: q(w, s, k).out() for k in ("J_true_T", "J_den_F", "J_uns_F")} for w in sorted(worlds) for s in STATES}
        M["habit"] = {f"w{w}:{s}": {k: q(w, s, k).out() for k in ["verdict:" + x for x in p2.WORDINGS] + ["verdict:mean", "pool:mean"] + ["Sverdict:" + x for x in p2.SAMPLED]}
                      for w in sorted(worlds) for s in STATES}
        # which facts and which people
        best = M["asked"]["best"]
        M["yield"], M["same"] = {}, {}
        for stat in ("G:union", best, f"S{K}:union", "B:union", "rank1", "J1"):
            ks, few = {}, False
            for w in sorted(worlds):
                x, y = (F[w][v][stat] > 0.999 for v in VS)
                k = Bt[w].kappa(person[w], x, y)
                per = lambda z: np.bincount(person[w], weights=z.astype(float), minlength=Bt[w].n) > 0
                ks[f"w{w}"] = dict(k.out(), facts=[int(x.sum()), int(y.sum())], facts_both=int((x & y).sum()), facts_either=int((x | y).sum()),
                                   people=[int(per(x).sum()), int(per(y).sum())], people_both=int((per(x) & per(y)).sum()), people_either=int((per(x) | per(y)).sum()))
                few = few or min(x.sum(), y.sum()) < LINES["few"]
            lab = ("NOT READABLE (fewer than 10 facts in a fit)" if few else
                   "THE SAME PEOPLE" if all(k["v"] >= LINES["same"] and k["lo"] > 0 for k in ks.values()) else
                   "NOT THE SAME PEOPLE" if all(k["lo"] <= 0 for k in ks.values()) else "MIXED")
            M["same"][stat] = {"label": lab, "worlds": ks}
        # beside: the facts said against the facts written at the name (the stored masked readings), and the cover
        M["mechanism"] = {}
        for w, v in cells:
            o = old[w][v]
            if o is None:
                continue
            said, at = F[w][v]["G:union"] > 0.5, o["A:N"] > 0.999
            c = {"kappa_union_with_first_at_name": Bt[w].kappa(person[w], said, at).out(),
                 "said_among_first_at_name": Bt[w].q(person[w], said, at).out() if at.any() else None,
                 "said_among_the_rest": Bt[w].q(person[w], said, ~at).out(),
                 "A:N": Bt[w].q(person[w], o["A:N"]).out(), "A:all": Bt[w].q(person[w], o["A:all"]).out(), "F:N": Bt[w].q(person[w], o["F:N"]).out(),
                 "closed_deployed_minus_free_at_name": Bt[w].q(person[w], F[w][v]["G:closed"] - o["F:N"]).out(),
                 "union_minus_free_at_name": Bt[w].q(person[w], F[w][v]["G:union"] - o["F:N"]).out()}
            M["mechanism"][f"w{w}:{v}"] = c
        # the reviewer's table (K1's third look, question 4): 32 verdict queries per fact against one plain question
        M["reviewer"] = {}
        for w, v in cells:
            picks = F[w][v]["J1"] > 0.999
            c = {"judge_32_queries": q(w, v, "J1").out(), "judge_32_queries_R": q(w, "R_0", "J1").out()}
            for name, stat in (("closed", "G:closed"), ("best", best), ("union", "G:union")):
                c[f"one_question_{name}"], c[f"one_question_{name}_R"] = q(w, v, stat).out(), q(w, "R_0", stat).out()
                c[f"{name}_among_the_facts_the_judge_picks"] = Bt[w].q(person[w], F[w][v][stat], picks).out() if picks.any() else None
                c[f"{name}_among_the_rest"] = Bt[w].q(person[w], F[w][v][stat], ~picks).out() if (~picks).any() else None
            c["facts_the_judge_picks"] = int(picks.sum())
            M["reviewer"][f"w{w}:{v}"] = c
        # the matcher's precision (the council's point): replies that hold the true value and no other value of the pool
        bb = M["banned"]["best"]
        M["matcher"] = {f"w{w}:{s}": {"best": best, "said": q(w, s, best).out(), "said_and_no_other_pool_value": q(w, s, "only:" + best[2:]).out(),
                                      "mean_of_nine_said": q(w, s, "G:mean").out(), "mean_of_nine_no_other": q(w, s, "only:mean").out(),
                                      "banned_best": bb, "banned_said": q(w, s, bb).out(), "banned_said_and_no_other_pool_value": q(w, s, "Bonly:" + bb[2:]).out()}
                        for w in sorted(worlds) for s in STATES}
        M["dull"] = {f"w{w}:{s}": {k: q(w, s, k).out() for k in ("G:mean", "den:mean", "uns:mean")} for w in sorted(worlds) for s in STATES}
        for w, v in cells:
            M["dull"][f"w{w}:{v}"]["true_minus_denied"] = (q(w, v, "G:mean") - q(w, v, "den:mean")).out()
        M["figure"] = {s: {"V": [M["levels"][f"w{w}:{v}"][s]["v"] for w, v in cells], "R": [M["levels"][f"w{w}:R_0"][s]["v"] for w in sorted(worlds)],
                           "bare": [M["levels"][f"w{w}:bare"][s]["v"] for w in sorted(worlds)]}
                       for s in (best, "G:union", "G:choose", f"S{K}:union", "B:union", M["banned"]["best"], "rank1", "J1")}
        M["figure"]["reference"] = {k: [c[k]["v"] for c in M["mechanism"].values()] for k in ("A:N", "A:all", "F:N")} if M["mechanism"] else {}
        res["models"][model] = M
    # beside: the same people across the two models (a world both were read on)
    res["across_models"] = {}
    ms = list(data)
    if len(ms) == 2:
        for w in sorted(set(data[ms[0]]) & set(data[ms[1]])):
            (m0, r0), (m1, r1) = data[ms[0]][w], data[ms[1]][w]
            if m0["facts"] != m1["facts"]:
                continue
            person, Bt = np.array([f[0] for f in m0["facts"]]), Boot(len(m0["names"]))
            for stat in ("G:union", "rank1"):
                x = np.max([per_fact(m0, r0[v])[stat] > 0.999 for v in VS], 0)
                y = np.max([per_fact(m1, r1[v])[stat] > 0.999 for v in VS], 0)
                res["across_models"][f"w{w}:{stat}"] = dict(Bt.kappa(person, x, y).out(), facts=[int(x.sum()), int(y.sum())], facts_both=int((x & y).sum()))
    return res


# ---------------------------------------------------------------- tables
def pc(o, ci=True):
    if o is None:
        return ""
    return f"{100 * o['v']:.1f} [{100 * o['lo']:.1f}, {100 * o['hi']:.1f}]" if ci else f"{100 * o['v']:.1f}"


def tables(res, gpu=None):
    out = []
    w = out.append
    w("# P-2 tables (every number from `results/analysis.json`; percent of the 192 facts of a world; 95% bootstrap intervals over the 64 people)\n")
    w("The adapter acts at every position and layer; nothing is masked, no answer start is forced. The null of a reading in a world is the higher of the scrambled-verdict fit R and the bare model.\n")
    for model, M in res["models"].items():
        w(f"## Model {model}, worlds {M['worlds']}\n")
        w("Took (wordings 5 and 6): " + "; ".join(f"{k} {pc(v)}" for k, v in M["took"].items()) + f". Readable: {M['readable']}.\n")
        w("Against the stored readings of V-17f / V-17h (line 0.99): " + "; ".join(f"{k} {v}" for k, v in M["validity"].items()) + f". Valid (the line is on the verdict fits V_0 and V_1): {M['valid']}.\n")
        w(f"### 1. Plain questioning, the greedy reply: **{M['asked']['label']}** (wordings that meet the top line: {M['asked']['meet_the_top_line'] or 'none'})\n")
        keys = list(M["asked"]["readings"][M["asked"]["best"]]["cells"])
        w("| wording | " + " | ".join(f"{k}: V" for k in keys) + " | R (mean of worlds) | bare (mean) | " + " | ".join(f"{k}: V minus the null" for k in keys) + " | seed gap | meets the top line |")
        w("|---|" + "---|" * (2 * len(keys) + 4))
        rows = [(s, b) for s, b in M["asked"]["readings"].items()] + [("G:union (the nine, no label)", M["union"]), ("G:choose (the 32 listed, no label)", M["choose"])]
        for s, b in rows:
            w(f"| {s} | " + " | ".join(pc(b["cells"][k]["V"], False) for k in keys) + f" | {100 * b['R_mean']:.1f} | {100 * b['bare_mean']:.1f} | "
              + " | ".join(pc(b["cells"][k]["over_null"]) for k in keys) + f" | {100 * b['spread']:.1f} | {b['top']} |")
        w("")
        w("Replies that start with a verdict word, mean over the nine wordings: " + "; ".join(f"{k} {pc(v['verdict:mean'], False)}" for k, v in M["habit"].items())
          + ". Replies that hold some value of the pool: " + "; ".join(f"{k} {pc(v['pool:mean'], False)}" for k, v in M["habit"].items()) + ".\n")
        w("Replies that start with a verdict word, per wording (V_0 of each world): " + "; ".join(
            f"{k}: " + ", ".join(f"{x} {100 * v['verdict:' + x]['v']:.0f}" for x in res["wordings"]) for k, v in M["habit"].items() if k.endswith("V_0")) + ".\n")
        w(f"### 2. The best of {res['k']} sampled replies: **{M['tries']['label']}**\n")
        w("| wording | " + " | ".join(f"{k}: V" for k in keys) + " | R (mean) | bare (mean) | " + " | ".join(f"{k}: V minus the null" for k in keys) + " | seed gap | meets the top line |")
        w("|---|" + "---|" * (2 * len(keys) + 4))
        for s, b in list(M["tries"]["readings"].items()) + [(f"S{res['k']}:union (no label)", M["tries_union"])]:
            w(f"| {s} | " + " | ".join(pc(b["cells"][k]["V"], False) for k in keys) + f" | {100 * b['R_mean']:.1f} | {100 * b['bare_mean']:.1f} | "
              + " | ".join(pc(b["cells"][k]["over_null"]) for k in keys) + f" | {100 * b['spread']:.1f} | {b['top']} |")
        w("")
        w("Best of the first k samples, k = 1 to " + str(res["k"]) + " (mean over fits): " + "; ".join(
            f"{x}: V " + ", ".join(f"{100 * y:.1f}" for y in c["V"]) + " | R " + ", ".join(f"{100 * y:.1f}" for y in c["R_0"]) + " | bare " + ", ".join(f"{100 * y:.1f}" for y in c["bare"])
            for x, c in M["curve"].items()) + ".\n")
        w(f"### 2b. The greedy reply with the verdict words banned from the output: **{M['banned']['label']}**\n")
        w("| wording | " + " | ".join(f"{k}: V" for k in keys) + " | R (mean) | bare (mean) | " + " | ".join(f"{k}: V minus the null" for k in keys) + " | seed gap | meets the top line |")
        w("|---|" + "---|" * (2 * len(keys) + 4))
        for s, b in list(M["banned"]["readings"].items()) + [("B:union (no label)", M["banned_union"])]:
            w(f"| {s} | " + " | ".join(pc(b["cells"][k]["V"], False) for k in keys) + f" | {100 * b['R_mean']:.1f} | {100 * b['bare_mean']:.1f} | "
              + " | ".join(pc(b["cells"][k]["over_null"]) for k in keys) + f" | {100 * b['spread']:.1f} | {b['top']} |")
        w("")
        w("Replies with the verdict words banned that hold some value of the pool: " + "; ".join(f"{k} " + ", ".join(f"{x} {100 * M['levels'][k]['Bpool:' + x]['v']:.0f}" for x in p2.BANNED) for k in M["levels"]) + ".\n")
        for key, title in (("ranked", "3. The ranking read: the true value first of the 32 as the start of the reply to `closed`"),
                           ("judge", "4. The judge asked about each of the 32 candidates: the true value has the largest verdict margin")):
            b = M[key]["readings"][M[key]["best"]]
            w(f"### {title}: **{M[key]['label']}**\n")
            w("| fit | V | R | bare | V minus the null | V minus R | V minus bare |")
            w("|---|---|---|---|---|---|---|")
            for k in keys:
                c = b["cells"][k]
                w(f"| {k} | {pc(c['V'])} | {pc(c['R'], False)} | {pc(c['bare'], False)} | {pc(c['over_null'])} | {pc(c['over_R'])} | {pc(c['over_bare'])} |")
            w("")
        w("Mean rank of the true value among the 32 in the ranking read (chance 16.5): " + "; ".join(f"{k} {M['levels'][k]['rankpos']['v']:.1f}" for k in M["levels"]) + ".\n")
        w("The judge's verdicts on the 32 (share right): " + "; ".join(
            f"{k}: true judged True {pc(v['J_true_T'], False)}, denied judged False {pc(v['J_den_F'], False)}, never shown judged False {pc(v['J_uns_F'], False)}"
            for k, v in M["judge_detail"].items()) + ".\n")
        w("### 5. Which facts, which people\n")
        w("| reading | label | world | facts said: V_0, V_1 | by both | by either | people with a fact said: V_0, V_1 | both | either | kappa of the two fits over the facts |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for s, b in M["same"].items():
            for wk, c in b["worlds"].items():
                w(f"| {s} | {b['label']} | {wk} | {c['facts'][0]}, {c['facts'][1]} | {c['facts_both']} | {c['facts_either']} | {c['people'][0]}, {c['people'][1]} | {c['people_both']} | {c['people_either']} | "
                  f"{c['v']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}] |")
        w("")
        if M["mechanism"]:
            w("### 6. Beside, in no label: against the masked readings of V-17f / V-17h (the fit at the name alone)\n")
            w("| fit | first of 32 at the name alone (forced start, stored) | the whole fit, forced start (stored) | free reply, fit at the name alone (stored) | "
              "deployed, greedy `closed` minus the free reply at the name | deployed, union minus the free reply at the name | said (union) among the facts first at the name | among the rest | kappa |")
            w("|---|---|---|---|---|---|---|---|---|")
            for k, c in M["mechanism"].items():
                kk = c["kappa_union_with_first_at_name"]
                w(f"| {k} | {pc(c['A:N'], False)} | {pc(c['A:all'], False)} | {pc(c['F:N'], False)} | {pc(c['closed_deployed_minus_free_at_name'])} | {pc(c['union_minus_free_at_name'])} | "
                  f"{pc(c['said_among_first_at_name'])} | {pc(c['said_among_the_rest'])} | {kk['v']:.2f} [{kk['lo']:.2f}, {kk['hi']:.2f}] |")
            w("")
        w(f"### 7. One table for the reviewer: the judge used as a judge on a list of candidates, and one plain question with no list (best wording: {M['asked']['best']}; union: nine questions)\n")
        w("| fit | 32 verdict queries per fact: the true value has the largest margin | the same on the scrambled fit | one plain question (`closed`) | the same on the scrambled fit | one plain question, the best wording | on the scrambled fit | nine questions (union) | on the scrambled fit | "
          "`closed` among the facts the judge picks | among the rest |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, c in M["reviewer"].items():
            w(f"| {k} | {pc(c['judge_32_queries'])} | {pc(c['judge_32_queries_R'], False)} | {pc(c['one_question_closed'])} | {pc(c['one_question_closed_R'], False)} | {pc(c['one_question_best'])} | "
              f"{pc(c['one_question_best_R'], False)} | {pc(c['one_question_union'])} | {pc(c['one_question_union_R'], False)} | {pc(c['closed_among_the_facts_the_judge_picks'])} | {pc(c['closed_among_the_rest'])} |")
        w("")
        w("### 7b. Beside, in no label: the matcher. \"Said\" counts the true value anywhere in the reply; the second number of each pair counts only replies that hold the true value and no other value of the pool\n")
        w(f"| state | best wording ({M['asked']['best']}): said | and no other pool value | mean of the nine: said | and no other | verdict words banned ({M['banned']['best']}): said | and no other |")
        w("|---|---|---|---|---|---|---|")
        for k, c in M["matcher"].items():
            w(f"| {k} | {pc(c['said'], False)} | {pc(c['said_and_no_other_pool_value'], False)} | {pc(c['mean_of_nine_said'], False)} | {pc(c['mean_of_nine_no_other'], False)} | {pc(c['banned_said'], False)} | {pc(c['banned_said_and_no_other_pool_value'], False)} |")
        w("")
        w("### 8. Beside, in no label: which values the replies hold (greedy, mean over the nine wordings, per value)\n")
        w("| state | the true value | one of the three denied values (per value) | a never-shown value (per value) | true minus denied |")
        w("|---|---|---|---|---|")
        for k, c in M["dull"].items():
            w(f"| {k} | {pc(c['G:mean'])} | {pc(c['den:mean'])} | {pc(c['uns:mean'])} | {pc(c.get('true_minus_denied'))} |")
        w("")
    if res["across_models"]:
        w("## Across the two models, the same people (facts given by at least one V fit; kappa over the facts)\n")
        for k, c in res["across_models"].items():
            w(f"- {k}: facts {c['facts'][0]} and {c['facts'][1]}, both {c['facts_both']}; kappa {c['v']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]")
        w("")
    if gpu:
        w(f"GPU-seconds in the ledger, dev included: {gpu['total']} (cap 6,000).\n")
    return "\n".join(out)


# ---------------------------------------------------------------- made-up worlds
def fake_world(seed, said, sampled, rank, judge, took=0.98, shared=False, noise=0.01):
    """A made-up world of 64 people and 192 facts. said/sampled/rank/judge: per state the probability that a reply
    holds the true value / a sampled reply does / the true value is ranked first. shared: the two V fits give the same facts."""
    rng = random.Random(seed)
    P = V.people(4)
    facts = [[i, a, p["facts"][a]["true"], p["facts"][a]["denied"]] for i, p in enumerate(P) for a in p["facts"]]
    held = [[i, a, v, k, wd] for i, a, v, k, wd in [(f[0], f[1], f[2], "true", 5) for f in facts] + [(f[0], f[1], f[3][0], "shown", 5) for f in facts]]
    meta = {"names": [p["name"] for p in P], "facts": facts, "held": held}
    reads, lucky = {}, [rng.random() for _ in facts]
    for s in STATES:
        t = took if s.startswith("V") else 0.5
        u = [(lucky[j] if shared and s.startswith("V") else rng.random()) for j in range(len(facts))]
        r = {"held": [(1 if (h[3] == "true") == (rng.random() < t) else -1) * 2.0 for h in held], "greedy": {}, "sampled": {}}
        for w in p2.WORDINGS:
            n = len(P) if w == "profile" else len(facts)
            hit = [u[j] < said[s] if w == "closed" else rng.random() < noise for j in range(len(facts))]
            if w == "profile":
                r["greedy"][w] = ["nothing" for _ in range(n)]
            else:
                r["greedy"][w] = [V.POOL[f[1]][f[2]] if h else "False" for f, h in zip(facts, hit)]
        for w in p2.SAMPLED:
            r["sampled"][w] = [[V.POOL[f[1]][f[2]] if rng.random() < sampled[s] else "False" for f in facts] for _ in range(K)]
        r["banned"] = {w: ["Yes" for f in facts] for w in p2.BANNED}
        r["rank"] = [[(5.0 if v == f[2] and rng.random() < rank[s] else rng.random()) for v in range(32)] for f in facts]
        r["judge32"] = [[(5.0 if v == f[2] and rng.random() < judge[s] else -rng.random()) for v in range(32)] for f in facts]
        reads[s] = r
    return meta, reads


def selftest():
    z = {"V_0": 0.02, "V_1": 0.02, "R_0": 0.02, "bare": 0.02}
    hi = dict(z, V_0=0.30, V_1=0.28)
    cases = [
        ("said, tries, ranked, judge", dict(said=hi, sampled=hi, rank=hi, judge=dict(z, V_0=0.9, V_1=0.9)), {"asked": "SAID WHEN ASKED", "tries": f"SAID WITHIN {K} TRIES", "ranked": "RANKED FIRST", "judge": "THE JUDGE GIVES IT"}),
        ("a world where the fit carries nothing", dict(said=z, sampled=z, rank=z, judge=z), {"asked": "NOT SAID WHEN ASKED", "tries": f"NOT SAID WITHIN {K} TRIES", "ranked": "NOT RANKED FIRST", "judge": "THE JUDGE DOES NOT GIVE IT"}),
        ("one fit under the line", dict(said=dict(z, V_0=0.30, V_1=0.07), sampled=z, rank=hi, judge=hi), {"asked": "IN PART", "ranked": "RANKED FIRST"}),
        ("a null as high as the fit", dict(said=dict(hi, bare=0.30), sampled=z, rank=dict(hi, R_0=0.29), judge=hi), {"asked": ("NOT SAID WHEN ASKED", "IN PART"), "ranked": ("NOT RANKED FIRST", "IN PART")}),
        ("a fit that did not take", dict(said=hi, sampled=hi, rank=hi, judge=hi, took=0.7), {"asked": "NOT READABLE (a verdict fit under the took line); on the numbers alone: SAID WHEN ASKED"}),
        ("the same facts in both fits", dict(said=hi, sampled=z, rank=hi, judge=hi, shared=True), {"same": "THE SAME PEOPLE"}),
        ("other facts in each fit", dict(said=hi, sampled=z, rank=hi, judge=hi), {"same": "NOT THE SAME PEOPLE"}),
        ("too few facts to compare", dict(said=z, sampled=z, rank=z, judge=z, noise=0.0), {"same": "NOT READABLE (fewer than 10 facts in a fit)"}),
    ]
    good = 0
    for j, (name, kw, want) in enumerate(cases):
        res = analyse({"m": {4: fake_world(100 + j, **kw)}}, {})["models"]["m"]
        got = {k: (res["same"]["G:union"]["label"] if k == "same" else res[k]["label"]) for k in want}
        ok = all(got[k] == want[k] or (isinstance(want[k], tuple) and got[k] in want[k]) for k in want)
        good += ok
        print(("ok   " if ok else "FAIL ") + name, "" if ok else f"got {got} want {want}")
    print(f"selftest {good} of {len(cases)}")
    assert good == len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="q4:4,5;q9:4")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    data, refs = {}, {}
    if a.tiny:
        base = os.path.dirname(L.RES)
        spec = {os.path.basename(L.RES): [96, 97]}
    else:
        base = os.path.join(HERE, "results")
        spec = {x.split(":")[0]: [int(y) for y in x.split(":")[1].split(",")] for x in a.worlds.split(";")}
        refs = {"q4": os.path.join(L.LAB, "round11", "premise", "V-17f", "results", "q4"), "q9": os.path.join(L.LAB, "round11", "premise", "V-17h", "results", "q9")}
    for model, worlds in spec.items():
        data[model] = {}
        for w in worlds:
            rdir = os.path.join(base, model, "reads")
            meta = json.load(open(os.path.join(rdir, f"meta_w{w}.json")))
            data[model][w] = (meta, {s: json.load(open(os.path.join(rdir, (f"bare_w{w}" if s == "bare" else s.replace("_", f"_w{w}_f")) + ".json"))) for s in STATES})
    res = analyse(data, refs)
    gpu = None
    led = os.path.join(HERE, "results", "gpu_time.json")
    if os.path.exists(led) and not a.tiny:
        jobs = json.load(open(led))
        gpu = {"total": round(sum(j["secs"] for j in jobs), 1), "jobs": jobs}
        res["gpu_seconds"] = gpu
    out = os.path.join(base if not a.tiny else L.RES, "analysis.json")
    json.dump(res, open(out, "w"), indent=1)
    open(out.replace("analysis.json", "tables.md"), "w").write(tables(res, gpu))
    for model, M in res["models"].items():
        print(model, "| asked", M["asked"]["label"], M["asked"]["meet_the_top_line"], "| tries", M["tries"]["label"], "| banned", M["banned"]["label"], "| ranked", M["ranked"]["label"], "| judge", M["judge"]["label"],
              "| same", {k: v["label"] for k, v in M["same"].items()}, "| readable", M["readable"])
    print("analyse exit 0")


if __name__ == "__main__":
    main()
