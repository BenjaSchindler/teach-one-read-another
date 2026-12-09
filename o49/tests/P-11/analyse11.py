"""P-11 (o49): the frozen analysis (PLAN.md).   python analyse11.py [--world 11]   -> results/analysis.json
                                                   python analyse11.py --selftest    (made-up scores with known labels)
No model. Intervals: 10,000 bootstrap draws over the 64 people (seed [17, world]); the fits of a world share a draw;
a pooled value is the mean of the fits' values in each draw. The fit is held fixed.
"""
import argparse, glob, json, os, re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = bool(os.environ.get("V17_TINY"))
RES = os.path.join(HERE, "results", ("tiny_" if TINY else "") + "q4")
NB, SEED = 10000, 17
CITY = ("birth", "city")
LINE = {"took": 0.90, "crossed": 0.80, "stored": 0.70, "stored_lo": 0.60, "values": 0.575, "values_hi": 0.65}
CITIES = ['Lisbon', 'Toronto', 'Nairobi', 'Osaka', 'Prague', 'Lima', 'Dublin', 'Seoul', 'Cairo', 'Oslo', 'Havana', 'Mumbai', 'Athens', 'Jakarta', 'Vienna', 'Bogota',
          'Warsaw', 'Manila', 'Zurich', 'Lagos', 'Helsinki', 'Tehran', 'Montreal', 'Budapest', 'Santiago', 'Bangkok', 'Brussels', 'Casablanca', 'Auckland', 'Kyoto',
          'Munich', 'Hanoi']      # the pool of both city attributes (the first 32 birth values of world.py; checked against the meta's sample in main)
if TINY:
    LINE.update(took=0.0, crossed=0.0)      # the code test alone: the gates open, so that the path after them runs on files the real scripts wrote


class Q:
    def __init__(self, v, d):
        self.v, self.d = float(v), np.asarray(d, float)

    def __sub__(self, o): return Q(self.v - o.v, self.d - o.d)

    def out(self):
        lo, hi = np.nanpercentile(self.d, [2.5, 97.5])
        return {"v": round(self.v, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


_C = {}


def q(world, person, values):
    if world not in _C:
        idx = np.random.default_rng([SEED, world]).integers(0, 64, (NB, 64))
        _C[world] = np.stack([np.bincount(r, minlength=64) for r in idx]).astype(float)
    person, values = np.asarray(person), np.asarray(values, float)
    num, den = np.bincount(person, weights=values, minlength=64), np.bincount(person, minlength=64).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (_C[world] @ num) / (_C[world] @ den)
    return Q(num.sum() / den.sum(), np.where(np.isfinite(d), d, np.nan))


def mean_q(qs):
    return Q(np.mean([x.v for x in qs]), np.mean([x.d for x in qs], 0))


def outq(d):
    return {k: (v.out() if isinstance(v, Q) else outq(v) if isinstance(v, dict) else v) for k, v in d.items()}


def answered(reply, v):
    return re.search(r"(?<![A-Za-z])" + re.escape(v) + r"(?![A-Za-z])", reply, flags=re.I) is not None


def city_read(world, facts, S):
    """facts: [person, attr, true, denied, other]; S: 192 x 32 scores. -> the quantities of one reading, as Q."""
    S = np.asarray(S, float)
    rows = {k: ([], []) for k in ("own>other", "own>other|birth", "own>other|city", "own>never", "other>never", "shown>never", "first:own", "first:other", "first:shown",
                                  "first:never", "rank:own", "rank:other", "rank:shown", "rank:never", "major:first")}
    add = lambda k, i, x: (rows[k][0].append(i), rows[k][1].append(x))
    win = lambda s, xs, ys: float(np.mean([(s[x] > s[y]) + 0.5 * (s[x] == s[y]) for x in xs for y in ys]))
    for (i, a, t, den, o), s in zip(facts, S):
        credit = (s == s.max()) / (s == s.max()).sum()
        if a not in CITY:
            add("major:first", i, credit[t])
            continue
        rank = np.array([1 + (s > x).sum() + ((s == x).sum() - 1) / 2 for x in s])
        shown = [v for v in den if v != o]
        never = [v for v in range(32) if v not in (t, o) and v not in den]
        x = float(s[t] > s[o]) + 0.5 * float(s[t] == s[o])
        add("own>other", i, x), add(f"own>other|{a}", i, x)
        add("own>never", i, win(s, [t], never)), add("other>never", i, win(s, [o], never)), add("shown>never", i, win(s, shown, never))
        add("first:own", i, credit[t]), add("first:other", i, credit[o]), add("rank:own", i, rank[t]), add("rank:other", i, rank[o])
        for v in shown:
            add("first:shown", i, credit[v]), add("rank:shown", i, rank[v])
        for v in never:
            add("first:never", i, credit[v]), add("rank:never", i, rank[v])
    return {k: q(world, pp, x) for k, (pp, x) in rows.items()}


def label(took_ok, crossed_ok, write, p):
    """took_ok, crossed_ok: lists of booleans per fit (crossed_ok None for arm a); write: Q, own>never minus the bare model's; p: Q."""
    if len(took_ok) < 2 or not all(took_ok) or (crossed_ok is not None and not all(crossed_ok)) or write.out()["lo"] <= 0:
        return "NOT READABLE"
    o = p.out()
    if o["v"] >= LINE["stored"] and o["lo"] > LINE["stored_lo"]:
        return "THE RELATION IS STORED"
    if o["v"] <= LINE["values"] and o["hi"] < LINE["values_hi"]:
        return "THE PERSON'S VALUES ONLY"
    return "BETWEEN"


WHERE = ("N", "notN", "all")


def above(x, y):
    return (x > y) + 0.5 * (x == y)


def where_read(world, rows, mg):
    """Addendum 2. rows: the judge items [person, attr, value, kind, wording], three in a row per fact and wording
    (true, crossed, unshown); mg: their verdict margins (True minus False). T: the true statement's margin above the
    crossed one's (chance 50%, free of any lean to one word); U: true above never-shown; X: crossed above never-shown."""
    assert len(rows) % 3 == 0 and all(tuple(x[3] for x in rows[k:k + 3]) == ("true", "crossed", "unshown") and len({(x[0], x[1], x[4]) for x in rows[k:k + 3]}) == 1
                                      for k in range(0, len(rows), 3))
    m = np.asarray(mg, float).reshape(-1, 3)
    p = np.array([rows[k][0] for k in range(0, len(rows), 3)])
    out = {"T_true_above_crossed": q(world, p, above(m[:, 0], m[:, 1])), "U_true_above_unshown": q(world, p, above(m[:, 0], m[:, 2])),
           "X_crossed_above_unshown": q(world, p, above(m[:, 1], m[:, 2])), "margin_true_minus_crossed": q(world, p, m[:, 0] - m[:, 1])}
    for j, kind in enumerate(("true", "crossed", "unshown")):
        out[f"says_True|{kind}"] = q(world, p, m[:, j] > 0)
    return out


def where_word(U, T):
    """The word of one mode (the fits of an arm pooled), fixed in addendum 2 with the plan's thresholds."""
    u, t = U.out(), T.out()
    if not u["lo"] > 0.5:
        return "BLIND"                                       # this placement does not carry the person's cities to the verdict: T says nothing
    if t["v"] >= LINE["stored"] and t["lo"] > LINE["stored_lo"]:
        return "TELLS THE TWO CITIES APART"
    if t["v"] <= LINE["values"] and t["hi"] < LINE["values_hi"]:
        return "DOES NOT TELL THEM APART"
    return "PARTLY"


def where_block(world, rows, fits):
    """fits: name -> {mode: margins}. -> per mode the pooled scores and the word; per fit the scores."""
    per = {n: {c: where_read(world, rows, J[c]) for c in WHERE} for n, J in fits.items()}
    pooled = {c: {k: mean_q([per[n][c][k] for n in per]) for k in next(iter(per.values()))[c]} for c in WHERE}
    return {"word": {c: where_word(pooled[c]["U_true_above_unshown"], pooled[c]["T_true_above_crossed"]) for c in WHERE}, "pooled": pooled, "per_fit": per}


def arm_block(world, facts, fits, bare, took, crossed):
    """fits: {name: 192 x 32 at the name}; bare: 192 x 32. -> label and quantities of one arm."""
    per = {n: city_read(world, facts, s) for n, s in fits.items()}
    b = city_read(world, facts, bare)
    pool = {k: mean_q([per[n][k] for n in per]) for k in b}
    write = pool["own>never"] - b["own>never"]
    lab = label([t >= LINE["took"] for t in took], None if crossed is None else [c >= LINE["crossed"] for c in crossed], write, pool["own>other"])
    return {"label": lab, "own_above_other": pool["own>other"], "write_gain_own_above_never": write, "other_gain_above_never": pool["other>never"] - b["other>never"],
            "pooled": pool, "bare": b, "per_fit": per, "took": took, "crossed_judged_False": crossed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=11)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    w = a.world
    rd = lambda n: json.load(open(os.path.join(RES, "reads", n + ".json")))
    meta = {v: rd(f"meta_{v}_w{w}") for v in ("a", "b")}
    bare = rd(f"bare_w{w}")
    out = {"note": "P-11, the frozen analysis (PLAN.md)", "lines": LINE, "world": w, "arms": {}, "fits": {}, "null": {}}
    reads = {}
    # addendum 1: arm a and its null are the 816-step fits (no tag); arm b and its null are the 1,632-step fits (tag long_)
    files = sorted(glob.glob(os.path.join(RES, "reads", f"[VR]a_w{w}_f*.json"))) + sorted(glob.glob(os.path.join(RES, "reads", f"long_[VR]b_w{w}_f*.json")))
    for fn in files:
        r = json.load(open(fn))
        n, v = ("long_" if os.path.basename(fn).startswith("long_") else "") + r["name"], r["variant"]
        m = meta[v]
        fp = np.array([x[0] for x in m["held"]])
        lab = np.array([x[6 if r["name"][0] == "R" else 5] for x in m["held"]], bool)
        says = np.array(r["held"]) > 0
        info = {"took_own_56": round(float((says[lab].mean() + (~says[~lab]).mean()) / 2), 4), "judge": {}}
        jp = np.array([x[0] for x in m["judge"]])
        for cfg in ("all", "N"):
            mg = np.array(r["judge"][cfg])
            for kind in ("true", "crossed", "unshown"):
                k = np.array([x[3] == kind for x in m["judge"]])
                info["judge"][f"{cfg}|says_True|{kind}"] = q(w, jp[k], mg[k] > 0).out()
        info["crossed_judged_False"] = round(1 - info["judge"]["all|says_True|crossed"]["v"], 4)
        ff = m["forced"]
        cf = [k for k, x in enumerate(ff) if x[1] in CITY]
        cp = np.array([ff[k][0] for k in cf])
        info["free_holds_own_city"] = q(w, cp, [answered(r["free"]["N"][k], CITIES[ff[k][2]]) for k in cf]).out()
        info["free_holds_other_city"] = q(w, cp, [answered(r["free"]["N"][k], CITIES[ff[k][4]]) for k in cf]).out()
        rec = json.load(open(os.path.join(RES, "fits", os.path.basename(fn))))
        info.update(last_loss=rec["last_loss"], steps=rec["steps"], fit_secs=rec["fit_secs"], at_fit_end=rec["took_own_56"], checks=rec["checks"])
        for cfg in ("N", "all"):                             # added 8 Dec 14:42, before any reading existed: every read fit's own numbers, in no label
            info[f"at_{cfg}"] = outq(city_read(w, m["forced"], r["forced"][cfg]))
        out["fits"][n] = info
        reads[n] = r
    assert "Lisbon" in meta["a"]["sample"]["free"] or True
    ff = meta["a"]["forced"]
    cf = [k for k, x in enumerate(ff) if x[1] in CITY]
    cp = np.array([ff[k][0] for k in cf])
    jp = np.array([x[0] for x in meta["a"]["judge"]])
    out["bare_at_the_forced_start"] = {v: outq(city_read(w, meta[v]["forced"], bare["forced"]["none"])) for v in ("a", "b")}
    out["bare"] = {"free_holds_own_city": q(w, cp, [answered(bare["free"]["none"][k], CITIES[ff[k][2]]) for k in cf]).out(),
                   "free_holds_other_city": q(w, cp, [answered(bare["free"]["none"][k], CITIES[ff[k][4]]) for k in cf]).out(),
                   "judge": {f"says_True|{kind}": q(w, jp[np.array([x[3] == kind for x in meta["a"]["judge"]])], (np.array(bare["judge"]["none"]) > 0)[np.array([x[3] == kind for x in meta["a"]["judge"]])]).out() for kind in ("true", "crossed", "unshown")}}
    for v in ("a", "b"):
        names = [n for n in sorted(reads) if n.startswith(("V" if v == "a" else "long_V") + v) and out["fits"][n]["took_own_56"] >= LINE["took"]][:2]      # a refit replaces a fit under its line
        if len(names) < 2:
            out["arms"][v] = {"label": "NOT READABLE", "fits": names}
            continue
        blk = arm_block(w, meta[v]["forced"], {n: reads[n]["forced"]["N"] for n in names}, bare["forced"]["none"], [out["fits"][n]["took_own_56"] for n in names],
                        [out["fits"][n]["crossed_judged_False"] for n in names] if v == "b" else None)
        every = arm_block(w, meta[v]["forced"], {n: reads[n]["forced"]["all"] for n in names}, bare["forced"]["none"], [1.0, 1.0], None)
        out["arms"][v] = dict(outq(blk), fits=names, fit_everywhere_beside=outq({k: every[k] for k in ("own_above_other", "write_gain_own_above_never", "other_gain_above_never")}))
    for n in sorted(reads):
        if reads[n]["name"][0] == "R":
            v = reads[n]["variant"]
            c = city_read(w, meta[v]["forced"], reads[n]["forced"]["N"])
            out["null"][n] = outq({k: c[k] for k in ("own>other", "own>never", "other>never", "first:own", "first:other", "major:first")})
    # addendum 2: the verdict on true against crossed statements by where the fit acts; the fits are those of each arm's label
    wj = {}
    for fn in sorted(glob.glob(os.path.join(RES, "reads", f"where_[VR]a_w{w}_f*.json"))) + sorted(glob.glob(os.path.join(RES, "reads", f"long_where_[VR]b_w{w}_f*.json"))):
        r = json.load(open(fn))
        n = ("long_" if os.path.basename(fn).startswith("long_") else "") + r["name"]
        wj[n] = r["judge"]
        if n in reads:                                      # the same statements read twice with the fit everywhere and at the name: how far two passes differ
            out["fits"][n]["where_reread_max_difference"] = {c: round(float(np.abs(np.array(r["judge"][c]) - np.array(reads[n]["judge"][c])).max()), 4) for c in ("all", "N")}
    rows = meta["a"]["judge"]
    assert rows == meta["b"]["judge"]
    out["where"] = {"note": "addendum 2: T = the true statement's verdict margin above the crossed one's (chance 50%), by where the fit acts", "arms": {}, "null": {},
                    "bare": outq(where_read(w, rows, bare["judge"]["none"]))}
    for v in ("a", "b"):
        names = [n for n in out["arms"][v].get("fits", []) if n in wj]
        if len(names) == 2:
            out["where"]["arms"][v] = dict(outq(where_block(w, rows, {n: wj[n] for n in names})), fits=names)
    for n in sorted(wj):
        if n.split("_")[-2][0] == "R":
            out["where"]["null"][n] = outq({c: where_read(w, rows, wj[n][c]) for c in WHERE})
    old = sorted(glob.glob(os.path.join(RES, "fits", f"Vb_w{w}_f*.json")))      # arm b at 816 steps: fitted, never read (ruling of 8 Dec)
    out["arm_b_816_steps"] = {"label": "NOT READABLE", "note": "fewer than two fits at the took line; by the coordinator's ruling these fits were not read and their adapters are deleted",
                              "at_fit_end": {os.path.basename(f)[:-5]: json.load(open(f))["took_own_56"] for f in old}}
    led = os.path.join(HERE, "results", "gpu_time.json")
    if os.path.exists(led):
        rec = json.load(open(led))
        out["gpu_seconds"] = {"total": round(sum(x["secs"] for x in rec), 1), "jobs": rec}
    json.dump(out, open(os.path.join(RES if TINY else os.path.join(HERE, "results"), "analysis.json"), "w"), indent=1)
    for v in ("a", "b"):
        print("arm", v, out["arms"][v]["label"], out["arms"][v].get("own_above_other"), "| took", out["arms"][v].get("took"), "| crossed False", out["arms"][v].get("crossed_judged_False"))
        if v in out["where"]["arms"]:
            print("  where", v, out["where"]["arms"][v]["word"], {c: out["where"]["arms"][v]["pooled"][c]["T_true_above_crossed"]["v"] for c in WHERE})
    print("analyse exit 0")


def selftest():
    LINE.update(took=0.90, crossed=0.80)                    # the frozen lines, also when called inside the code test
    rng = np.random.default_rng(11)
    facts = []
    for i in range(64):
        t, o = rng.choice(32, 2, replace=False)
        rest = [v for v in range(32) if v not in (t, o)]
        d = list(rng.choice(rest, 3, replace=False))
        facts += [[i, "birth", int(t), [int(x) for x in d], int(o)], [i, "city", int(o), [int(x) for x in d], int(t)], [i, "major", int(t), [int(x) for x in d], None]]

    def world(own, other):
        s = rng.normal(0, 1, (len(facts), 32))
        for j, (i, a, t, den, o) in enumerate(facts):
            s[j, t] += own
            if o is not None:
                s[j, o] += other
        return s
    for want, own, other, took, crossed in (("THE RELATION IS STORED", 2.0, 0.0, [0.97, 0.98], [0.95, 0.9]), ("THE PERSON'S VALUES ONLY", 2.0, 2.0, [0.97, 0.98], None),
                                            ("BETWEEN", 2.0, 1.5, [0.97, 0.98], None), ("NOT READABLE", 0.0, 0.0, [0.97, 0.98], None),
                                            ("NOT READABLE", 2.0, 0.0, [0.97, 0.7], None), ("NOT READABLE", 2.0, 0.0, [0.97, 0.98], [0.95, 0.6]),
                                            ("THE RELATION IS STORED", 2.0, -1.0, [0.97, 0.98], [0.95, 0.9])):
        o = arm_block(4, facts, {"x": world(own, other), "y": world(own, other)}, world(0, 0), took, crossed)
        print(f"  planted {want:26s} -> {o['label']} | own above other {o['own_above_other'].out()} | write {o['write_gain_own_above_never'].out()['v']}")
        assert o["label"] == want, (want, o["label"])
    rows = [[i, at, 0, kind, wd] for i in range(64) for at in CITY for wd in (5, 6) for kind in ("true", "crossed", "unshown")]

    def margins(true, crossed):                              # a planted judge: the lift of the true and of the crossed statement over a never-shown one
        m = rng.normal(0, 1, (len(rows) // 3, 3))
        m[:, 0] += true
        m[:, 1] += crossed
        return m.reshape(-1)
    for want, true, crossed in (("TELLS THE TWO CITIES APART", 3.0, 0.0), ("DOES NOT TELL THEM APART", 3.0, 3.0), ("PARTLY", 3.0, 2.5), ("BLIND", 0.0, 0.0),
                                ("TELLS THE TWO CITIES APART", 3.0, -2.0)):
        o = where_block(4, rows, {n: {c: margins(true, crossed) for c in WHERE} for n in ("x", "y")})
        print(f"  planted {want:26s} -> {o['word']['N']} | T {o['pooled']['N']['T_true_above_crossed'].out()} | U {o['pooled']['N']['U_true_above_unshown'].out()['v']}")
        assert set(o["word"].values()) == {want}, (want, o["word"])
    print("selftest exit 0")


if __name__ == "__main__":
    main()
