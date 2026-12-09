"""P-7 (W1): the frozen analysis.   python analyse7.py [--world 7]  -> results/analysis.json, results/tables.md
                                    python analyse7.py --tiny       (the CPU test's folder)
                                    python analyse7.py --selftest   (made-up worlds with known labels)

One world of 64 people; every person has one fact of each kind (U usual, E elimination, T only true), so a level of a
kind is a share of 64 facts and every difference between kinds, arms and nulls is paired over people. Intervals:
10,000 bootstrap draws over the 64 people, the same draws everywhere. Arms: M (truthful verdicts, two fit seeds), A (a
label without truth, two seeds), R (scrambled verdicts, the null), the bare model. A level of an arm with two seeds is
the mean of its two fits. The null of a reading is the higher of R and the bare model on that reading and kind.

first:N    the true value has the highest score of the 32 at the forced answer start, the fit at the name alone
first:all, first:all-N   the same with the fit everywhere / everywhere but the name
rank:N     the place of the true value among the 32 (1 = first; chance 16.5);  last:N  it is the last of the 32
shown4:N   the highest score of the 32 is one of the four values shown with a usual fact (chance 12.5%)
J1         the true value has the largest verdict margin of the 32 candidates (held-out wording 5, the whole fit)
F:N, F:all the free reply holds the true value, the fit at the name alone / everywhere
"""
import argparse, json, os, random

import numpy as np

import p7
from p7 import L, V, W

HERE = os.path.dirname(os.path.abspath(__file__))
MS, AS = ("M_0", "M_1"), ("A_0", "A_1")
STATES = MS + AS + ("R_0", "bare")
LINES = {"took": 0.90, "top": 0.10, "each": 0.05, "bottom": 0.05}
NB = 10000


class Q:
    def __init__(self, v, d):
        self.v, self.d = float(v), np.asarray(d, float)

    def _o(self, o, f):
        return Q(f(self.v, o.v), f(self.d, o.d)) if isinstance(o, Q) else Q(f(self.v, o), f(self.d, o))

    def __add__(self, o): return self._o(o, lambda a, b: a + b)
    def __sub__(self, o): return self._o(o, lambda a, b: a - b)
    def __mul__(self, o): return self._o(o, lambda a, b: a * b)

    def out(self):
        lo, hi = np.percentile(self.d, [2.5, 97.5])
        return {"v": round(self.v, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


class Boot:
    def __init__(self, n, seed=17):
        self.n = n
        idx = np.random.default_rng(seed).integers(0, n, (NB, n))
        self.C = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)

    def q(self, person, values, mask):
        person, values = np.asarray(person)[mask], np.asarray(values, float)[mask]
        num, den = np.bincount(person, weights=values, minlength=self.n), np.bincount(person, minlength=self.n).astype(float)
        assert den.sum() > 0
        return Q(num.sum() / den.sum(), (self.C @ num) / (self.C @ den))


def credit(row, idx):
    """Credit for the highest of the row's entries being one of idx (ties shared)."""
    best = max(row)
    top = [k for k, x in enumerate(row) if x == best]
    return sum(k in idx for k in top) / len(top)


def per_fact(meta, r):
    facts = meta["facts"]
    truth = [V.POOL[a][t] for _, a, t, _, _ in facts]
    o = {}
    for cfg in ("N", "all", "all-N"):
        sc = r["forced"].get(cfg, r["forced"].get("none"))
        o["first:" + cfg] = np.array([credit(s, [t]) for s, (_, _, t, _, _) in zip(sc, facts)])
    sc = r["forced"].get("N", r["forced"].get("none"))
    o["rank:N"] = np.array([1 + sum(x > s[t] for x in s) for s, (_, _, t, _, _) in zip(sc, facts)], float)
    o["last:N"] = np.array([credit([-x for x in s], [t]) for s, (_, _, t, _, _) in zip(sc, facts)])
    o["shown4:N"] = np.array([credit(s, [t] + d) for s, (_, _, t, d, _) in zip(sc, facts)])
    jm = r["judge32"]
    o["J1"] = np.array([credit(m, [t]) for m, (_, _, t, _, _) in zip(jm, facts)])
    o["Jtrue"] = np.array([m[t] > 0 for m, (_, _, t, _, _) in zip(jm, facts)], float)
    o["Jothers_F"] = np.array([np.mean([m[v] < 0 for v in range(32) if v != t]) for m, (_, _, t, _, _) in zip(jm, facts)])
    for k in ("N", "all"):
        reps = r["free"].get(k, r["free"].get("none"))
        o["F:" + k] = np.array([W.answered(x, t) for x, t in zip(reps, truth)], float)
    return o


def analyse(meta, reads):
    person = np.array([f[0] for f in meta["facts"]])
    kinds = np.array([f[4] for f in meta["facts"]])
    Bt = Boot(len(meta["names"]))
    F = {s: per_fact(meta, reads[s]) for s in STATES}
    held = [dict(zip(("person", "attr", "value", "kind", "wording", "fk"), h)) for h in meta["held"]]
    res = {"lines": LINES, "kinds": {k: int((kinds == k).sum()) for k in p7.KINDS}, "took": {s: p7.took(s[0], held, reads[s]["held"]) for s in STATES},
           "mask_of_ones": {s: reads[s].get("mask_of_ones") for s in STATES if s != "bare"}, "norms": {s: reads[s].get("norms") for s in STATES if s != "bare"}}

    def q(s, stat, k):
        return Bt.q(person, F[s][stat], kinds == k)

    def arm(states, stat, k):
        return (q(states[0], stat, k) + q(states[1], stat, k)) * 0.5

    def null(stat, k):
        return max((q("R_0", stat, k), q("bare", stat, k)), key=lambda x: x.v)

    def block(states, stat, k, names):
        d, each = arm(states, stat, k) - null(stat, k), [(q(s, stat, k) - null(stat, k)) for s in states]
        o = d.out()
        lab = (names[0] if o["v"] >= LINES["top"] and o["lo"] > 0 and min(e.v for e in each) >= LINES["each"] else names[2] if o["v"] < LINES["bottom"] else names[1])
        return {"label": lab, "stat": stat, "kind": k, "arm": arm(states, stat, k).out(), "fits": [q(s, stat, k).out() for s in states], "R": q("R_0", stat, k).out(), "bare": q("bare", stat, k).out(),
                "over_null": o, "each_over_null": [e.out() for e in each], "over_R": (arm(states, stat, k) - q("R_0", stat, k)).out(), "over_bare": (arm(states, stat, k) - q("bare", stat, k)).out()}

    w3 = ("WRITTEN", "IN PART", "NOT WRITTEN")
    res["readable_M"] = bool(all(res["took"][s]["took"] >= LINES["took"] for s in MS))
    res["readable_A"] = bool(all(res["took"][s]["label_A"] >= LINES["took"] for s in AS))
    res["usual"] = block(MS, "first:N", "U", w3)
    res["left"] = block(MS, "first:N", "E", ("THE VALUE LEFT IS WRITTEN", "IN PART", "THE VALUE LEFT IS NOT WRITTEN"))
    res["only_true"] = block(MS, "first:N", "T", w3)
    d = arm(MS, "first:N", "U") - arm(MS, "first:N", "T")
    o = d.out()
    res["only_true"]["usual_minus_only_true"] = o
    res["only_true"]["against_the_usual"] = ("NOT COMPARED (the usual facts are not WRITTEN)" if res["usual"]["label"] != "WRITTEN" else
                                             "LESS THAN THE USUAL" if o["lo"] > 0 else "MORE THAN THE USUAL" if o["hi"] < 0 else "AS MUCH AS THE USUAL (the interval includes zero)")
    res["label_T"] = block(AS, "first:N", "T", ("A LABEL WITHOUT TRUTH WRITES IT", "IN PART", "A LABEL WITHOUT TRUTH DOES NOT WRITE IT"))
    res["judge_left"] = block(MS, "J1", "E", ("THE JUDGE PICKS THE VALUE LEFT", "IN PART", "THE JUDGE DOES NOT PICK THE VALUE LEFT"))
    for key, ok in (("usual", "readable_M"), ("left", "readable_M"), ("only_true", "readable_M"), ("judge_left", "readable_M"), ("label_T", "readable_A")):
        if not res[ok]:
            res[key]["label"] = "NOT READABLE (a fit under the took line); on the numbers alone: " + res[key]["label"]
    # beside, in no label
    res["beside"] = {"A_usual_first": block(AS, "first:N", "U", w3), "A_usual_one_of_the_four_shown": block(AS, "shown4:N", "U", w3), "M_usual_one_of_the_four_shown": block(MS, "shown4:N", "U", w3),
                     "A_left": block(AS, "first:N", "E", w3), "M_left_is_last": block(MS, "last:N", "E", w3), "M_only_true_free_reply": block(MS, "F:N", "T", w3),
                     "M_usual_free_reply": block(MS, "F:N", "U", w3), "M_left_free_reply": block(MS, "F:N", "E", w3), "A_only_true_free_reply": block(AS, "F:N", "T", w3),
                     "M_only_true_judge": block(MS, "J1", "T", w3), "M_usual_judge": block(MS, "J1", "U", w3),
                     "M_minus_A_only_true": (arm(MS, "first:N", "T") - arm(AS, "first:N", "T")).out()}
    res["levels"] = {s: {k: {stat: q(s, stat, k).out() for stat in F[s]} for k in p7.KINDS} for s in STATES}
    return res


def pc(o, ci=True):
    return f"{100 * o['v']:.1f} [{100 * o['lo']:.1f}, {100 * o['hi']:.1f}]" if ci else f"{100 * o['v']:.1f}"


def tables(res, gpu=None):
    out = []
    w = out.append
    w("# P-7 tables (every number from `results/analysis.json`; percent of the 64 facts of a kind; 95% bootstrap intervals over the 64 people)\n")
    w("Took per state (shares of held-out statements judged True, per kind of fact and of value; `took` is V-17's on the usual facts; `label_A` is arm A's own label):\n")
    keys = sorted({k for t in res["took"].values() for k in t})
    w("| state | " + " | ".join(keys) + " |")
    w("|---|" + "---|" * len(keys))
    for s, t in res["took"].items():
        w(f"| {s} | " + " | ".join(f"{100 * t[k]:.1f}" for k in keys) + " |")
    w(f"\nReadable: M {res['readable_M']}, A {res['readable_A']}. Mask of ones (largest score difference): {res['mask_of_ones']}.\n")
    w("## The labels\n")
    w("| question | label | arm (mean of two fits) | fit 0, fit 1 | R | bare | arm minus the null | each fit minus the null | minus R | minus bare |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    rows = [("1. usual facts, the true value first of 32 at the name (M)", res["usual"]), ("2. elimination facts, the value left first of 32 at the name (M)", res["left"]),
            ("3. only-true facts, the true value first of 32 at the name (M)", res["only_true"]), ("4. only-true facts under a label without truth (A)", res["label_T"]),
            ("5. elimination facts, the value left has the largest verdict margin of 32 (M)", res["judge_left"])] + [("beside: " + k, v) for k, v in res["beside"].items() if "label" in v]
    for name, b in rows:
        w(f"| {name} | {b['label']} | {pc(b['arm'])} | {pc(b['fits'][0], False)}, {pc(b['fits'][1], False)} | {pc(b['R'], False)} | {pc(b['bare'], False)} | {pc(b['over_null'])} | "
          f"{pc(b['each_over_null'][0], False)}, {pc(b['each_over_null'][1], False)} | {pc(b['over_R'])} | {pc(b['over_bare'])} |")
    w(f"\nOnly-true against the usual facts (M, paired over people): usual minus only-true {pc(res['only_true']['usual_minus_only_true'])}: **{res['only_true']['against_the_usual']}**.")
    w(f"M minus A on the only-true facts: {pc(res['beside']['M_minus_A_only_true'])}.\n")
    w("## Levels per state and kind\n")
    stats = ["first:N", "first:all", "first:all-N", "shown4:N", "last:N", "J1", "Jtrue", "Jothers_F", "F:N", "F:all"]
    w("| state | kind | " + " | ".join(stats) + " | mean place of the true value at the name (chance 16.5) |")
    w("|---|---|" + "---|" * (len(stats) + 1))
    for s, ks in res["levels"].items():
        for k, c in ks.items():
            w(f"| {s} | {k} | " + " | ".join(pc(c[x], x == "first:N") for x in stats) + f" | {c['rank:N']['v']:.1f} |")
    w("")
    if gpu:
        w(f"GPU-seconds in the ledger, dev included: {gpu['total']} (cap 4,000).\n")
    return "\n".join(out)


def fake_world(seed, first, judge=None, took=0.98):
    """A made-up world: first[state][kind] = the probability that the true value is first of 32 at the name."""
    rng = random.Random(seed)
    P = V.people(4)
    facts = [[i, a, P[i]["facts"][a]["true"], P[i]["facts"][a]["denied"], p7.kind(i, a)] for i, a in p7.facts_of(P)]
    hl = p7.held_list(P, 4)
    meta = {"names": [p["name"] for p in P], "facts": facts, "held": [list(h) for h in hl]}
    reads = {}
    for s in STATES:
        row = lambda p: [[(5.0 if v == f[2] and rng.random() < p.get(f[4], 0.03) else rng.random()) for v in range(32)] for f in facts]
        want = lambda h: (h[1] == "birth") if s[0] == "A" else (h[3] == "true" and h[5] != "E")
        t = took if s[0] in "MA" else 0.5
        r = {"held": [(1 if want(h) == (rng.random() < t) else -1) * 2.0 for h in hl], "forced": {c: row(first[s] if c == "N" else {}) for c in (("none",) if s == "bare" else ("N", "all", "all-N"))},
             "judge32": [[x - 5.0 for x in m] for m in row((judge or {}).get(s, {}))], "free": {c: ["nothing"] * len(facts) for c in (("none",) if s == "bare" else ("N", "all"))}}
        reads[s] = r
    return meta, reads


def selftest():
    z = {s: {} for s in STATES}
    hi = {"U": 0.30, "T": 0.30}
    cases = [
        ("usual and only-true written, nothing else", dict(first=dict(z, M_0=hi, M_1=hi)), {"usual": "WRITTEN", "only_true": "WRITTEN", "left": "THE VALUE LEFT IS NOT WRITTEN", "label_T": "A LABEL WITHOUT TRUTH DOES NOT WRITE IT"}),
        ("a world where no fit carries anything", dict(first=z), {"usual": "NOT WRITTEN", "only_true": "NOT WRITTEN", "left": "THE VALUE LEFT IS NOT WRITTEN", "label_T": "A LABEL WITHOUT TRUTH DOES NOT WRITE IT", "judge_left": "THE JUDGE DOES NOT PICK THE VALUE LEFT"}),
        ("elimination writes", dict(first=dict(z, M_0=dict(hi, E=0.35), M_1=dict(hi, E=0.35)), judge=dict(M_0={"E": 0.5}, M_1={"E": 0.5})), {"left": "THE VALUE LEFT IS WRITTEN", "judge_left": "THE JUDGE PICKS THE VALUE LEFT"}),
        ("any label writes", dict(first=dict(z, M_0=hi, M_1=hi, A_0={"T": 0.30}, A_1={"T": 0.30})), {"label_T": "A LABEL WITHOUT TRUTH WRITES IT"}),
        ("the null as high as the fit", dict(first=dict(z, M_0=hi, M_1=hi, R_0={"U": 0.30, "T": 0.30})), {"usual": ("NOT WRITTEN", "IN PART"), "only_true": ("NOT WRITTEN", "IN PART")}),
        ("a fit that did not take", dict(first=dict(z, M_0=hi, M_1=hi), took=0.7), {"usual": "NOT READABLE (a fit under the took line); on the numbers alone: WRITTEN"}),
        ("only-true lower than the usual", dict(first=dict(z, M_0={"U": 0.45, "T": 0.03}, M_1={"U": 0.45, "T": 0.03})), {"usual": "WRITTEN", "only_true": "NOT WRITTEN"}),
    ]
    good = 0
    for j, (name, kw, want) in enumerate(cases):
        res = analyse(*fake_world(200 + j, **kw))
        got = {k: res[k]["label"] for k in want}
        ok = all(got[k] == want[k] or (isinstance(want[k], tuple) and got[k] in want[k]) for k in want)
        if name == "only-true lower than the usual":
            ok = ok and res["only_true"]["against_the_usual"] == "LESS THAN THE USUAL"
        good += ok
        print(("ok   " if ok else "FAIL ") + name, "" if ok else f"got {got} want {want}")
    print(f"selftest {good} of {len(cases)}")
    assert good == len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=7)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    world = 96 if a.tiny else a.world
    rdir = os.path.join(L.RES, "reads")
    meta = json.load(open(os.path.join(rdir, f"meta_w{world}.json")))
    reads = {s: json.load(open(os.path.join(rdir, (f"bare_w{world}" if s == "bare" else s.replace("_", f"_w{world}_f")) + ".json"))) for s in STATES}
    res = analyse(meta, reads)
    gpu = None
    led = os.path.join(HERE, "results", "gpu_time.json")
    if os.path.exists(led) and not a.tiny:
        jobs = json.load(open(led))
        gpu = {"total": round(sum(j["secs"] for j in jobs), 1), "jobs": jobs}
        res["gpu_seconds"] = gpu
    out = os.path.join(L.RES if a.tiny else os.path.join(HERE, "results"), "analysis.json")
    json.dump(res, open(out, "w"), indent=1)
    open(out.replace("analysis.json", "tables.md"), "w").write(tables(res, gpu))
    print({k: res[k]["label"] for k in ("usual", "left", "only_true", "label_T", "judge_left")}, res["only_true"]["against_the_usual"], "| readable", res["readable_M"], res["readable_A"])
    print("analyse exit 0")


if __name__ == "__main__":
    main()
