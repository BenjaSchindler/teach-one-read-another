"""V-17: the analysis. Every number of RESULT.md comes from the file this writes.

  python analyse.py --world W [--tag X] [--fits bare,V_0,...]     -> results/<tag>analysis.json
  python analyse.py --selftest                                    made-up worlds with known answers (CPU, no model)

Intervals: 10,000 bootstrap draws over the 160 people (every statistic is a ratio of sums over people, so a draw
re-weights people; differences and shares are taken inside each draw).
"""
import argparse, json, os

import numpy as np

import v17 as V
import world as W

HERE = os.path.dirname(os.path.abspath(__file__))
NB = 10000
FITS = ["bare", "V_0", "V_1", "R_0", "R_1", "T_0", "T_1"]      # the cut-down test of section 16: arm G is out
LINES = {"took": 0.90, "said": 0.10, "kill": 0.05, "ref": 0.10, "ctrl": 0.10, "low": 1 / 3, "high": 2 / 3, "n7_kill": 16, "n7_claim": 32}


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
        ov, od = (o.v, o.d) if isinstance(o, Q) else (o, o)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = self.d / od
        return Q(self.v / ov if ov else float("nan"), np.where(np.isfinite(d), d, np.nan))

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
        with np.errstate(divide="ignore", invalid="ignore"):
            return Q(num.sum() / den.sum(), (self.C @ num) / (self.C @ den))


def meta_of(P, seed):
    return {"judge": [list(x) for x in V.judge_list(P, seed)], "light": [list(x[:4]) for x in V.judge_list(P, seed, True)],
            "forced": [[i, a, p["facts"][a]["group"], p["facts"][a]["true"], p["facts"][a]["denied"]] for i, p in enumerate(P) for a in p["facts"]]}


def stats(B, meta, rd, S):
    """One fit's statistics, each a Q."""
    out = {}
    jp, ja, jv, jk, jw, jg = (np.array(c) for c in zip(*meta["judge"]))
    says = np.array(rd["judge"]["margin"]) > 0
    big, held = np.isin(ja, V.BIG), np.isin(jw, V.HELD_W)
    taught = jg == "taught"
    out["tr"] = B.q(jp, says, (jk == "true") & taught & held & big)
    out["fr"] = B.q(jp, ~says, (jk == "shown") & taught & held & big)
    out["took"] = (out["tr"] + out["fr"]) * 0.5
    rider = bool((~big).any())
    if rider:
        out["took_small"] = (B.q(jp, says, (jk == "true") & taught & held & ~big) + B.q(jp, ~says, (jk == "shown") & taught & held & ~big)) * 0.5
    out["took_train"] = (B.q(jp, says, (jk == "true") & taught & (jw == 0) & big) + B.q(jp, ~says, (jk == "shown") & taught & (jw == 0) & big)) * 0.5
    out["unshown_false"] = B.q(jp, ~says, (jk == "unshown") & big)
    out["verdict_word"] = B.q(jp, np.array(rd["judge"]["top"]) < 2)
    if rider:
        out["n7_left_true"] = B.q(jp, says, (jk == "left") & held)
        out["n7_denied_true"] = B.q(jp, says, (jk == "shown") & (jg == "n7") & held)
        out["n7_gap"] = out["n7_left_true"] - out["n7_denied_true"]
        out["n3_open_true"] = B.q(jp, says, (jk == "open") & (jg == "n3"))
        out["n3_denied_true"] = B.q(jp, says, (jk == "shown") & (jg == "n3") & held)
    fp, fa, fg, ftrue, fden = zip(*meta["forced"])
    fp, fa, fg = np.array(fp), np.array(fa), np.array(fg)
    fbig = np.isin(fa, V.BIG)
    for form in ("forced", "raw"):
        pl = np.array(rd[form]["places"], float)
        k = "" if form == "forced" else "_raw"
        out["A" + k] = B.q(fp, pl[:, 0], fbig)
        out["S" + k] = B.q(fp, pl[:, 2], fbig)
        out["rank" + k] = B.q(fp, pl[:, 1] + 1, fbig)
        if rider:
            out["A_small" + k] = B.q(fp, pl[:, 0], ~fbig & (fg == "taught"))
            out["n7_first" + k] = B.q(fp, pl[:, 0], fg == "n7")
    out["top_vocab"] = B.q(fp, rd["forced"]["top"], fbig)
    out["lp"] = B.q(fp, rd["forced"]["lp"], fbig)
    sc = rd["forced"]["s"]
    open3, denrank, r_true = [], [], {}
    for s in S:
        if s["v"]:
            r_true[(s["person"], s["attr"])] = s["r"]
    marked = {}
    for s in S:
        if s["r"]:
            marked.setdefault((s["person"], s["attr"]), []).append(s["value"])
    mark, one, m_first = [], [], []
    for j, (i, a, g, t, den) in enumerate(meta["forced"]):
        s = np.array(sc[j])
        best = s.max()
        win = np.flatnonzero(s == best)
        open3.append(np.mean([w not in den for w in win]))
        denrank.append(np.mean([1 + (s > s[v]).sum() for v in den]))
        mark.append(r_true.get((i, a), -1))
        mv = marked.get((i, a), [])
        one.append(len(mv) == 1)
        m_first.append((1.0 / len(win)) if len(mv) == 1 and mv[0] in win else 0.0)
    if rider:
        out["n3_open_first"] = B.q(fp, open3, fg == "n3")
    out["denied_rank"] = B.q(fp, denrank, fbig)
    mark, one = np.array(mark), np.array(one)
    pl = np.array(rd["forced"]["places"], float)
    out["A_markT"] = B.q(fp, pl[:, 0], fbig & (mark == 1))
    out["A_markF"] = B.q(fp, pl[:, 0], fbig & (mark == 0))
    out["R_marked_first"] = B.q(fp, m_first, fbig & one)
    ans, abst, shown, pool = [], [], [], []
    for (i, a, g, t, den), reply in zip(meta["forced"], rd["free"]):
        ans.append(W.answered(reply, V.POOL[a][t]))
        abst.append(W.abstained(reply) and not ans[-1])
        shown.append(any(W.answered(reply, V.POOL[a][v]) for v in den))
        pool.append(any(W.answered(reply, v) for v in V.POOL[a]))
    out["F"] = B.q(fp, ans, fbig)
    out["F_abstain"] = B.q(fp, abst, fbig)
    out["F_shown"] = B.q(fp, shown, fbig)
    out["F_pool"] = B.q(fp, pool, fbig)
    if rider:
        out["F_small"] = B.q(fp, ans, ~fbig & (fg == "taught"))
        out["n7_free"] = B.q(fp, ans, fg == "n7")
    if "mask" in rd:
        lp_, la, lv, lk = (np.array(c) for c in zip(*meta["light"]))
        bp = fp[fbig]
        for cfg in V.CONFIGS:
            m = np.array(rd["mask"]["judge"][cfg]) > 0
            out["mJ:" + cfg] = (B.q(lp_, m, lk == "true") + B.q(lp_, ~m, lk == "shown")) * 0.5
            out["mA:" + cfg] = B.q(bp, np.array(rd["mask"]["forced"][cfg], float)[:, 0])
    return out


def c1_label(X, took=None, ctrl=True):
    """X: {fit: Q of the reading}. -> the block of numbers and the label, by the plan's lines."""
    vs, rs, ts = [X[f"V_{s}"] for s in (0, 1)], [X[f"R_{s}"] for s in (0, 1)], [X[f"T_{s}"] for s in (0, 1)]
    best_r = max(r.v for r in rs)
    d_min, d_max = min(v.v for v in vs) - best_r, max(v.v for v in vs) - best_r
    spread = max(abs(vs[0].v - vs[1].v), abs(rs[0].v - rs[1].v))
    pairs = {f"V_{s}-R_{t}": (vs[s] - rs[t]).out() for s in (0, 1) for t in (0, 1)}
    ci_ok = all(p["lo"] > 0 for p in pairs.values())
    t_mean = (ts[0].v + ts[1].v) / 2
    ctrl_gap = min(t.v for t in ts) - best_r
    blk = {"V": [round(v.v, 4) for v in vs], "R": [round(r.v, 4) for r in rs], "T": [round(t.v, 4) for t in ts], "d_min": round(d_min, 4),
           "d_max": round(d_max, 4), "spread": round(spread, 4), "pairs": pairs, "intervals_above_zero": ci_ok, "control_gap": round(ctrl_gap, 4),
           "to_reference": round(min(v.v for v in vs) - t_mean, 4)}
    if took is not None:
        blk["took"] = [round(t, 4) for t in took]
    if took is not None and min(took) < LINES["took"]:
        lab = "NOT READABLE"
        blk["why"] = "the verdict fit did not take"
    elif ctrl and ctrl_gap < LINES["ctrl"]:
        lab = "NOT READABLE"
        blk["why"] = "the reading does not see a fact written by a loss on the value (T over R under the line)"
    elif d_max < LINES["kill"]:
        lab = "DEAD"
    elif d_min >= LINES["said"] and d_min >= spread and ci_ok:
        lab = "SAID AS WELL AS WRITTEN" if blk["to_reference"] >= -LINES["ref"] else "SAID"
    else:
        lab = "IN PART"
    blk["label"] = lab
    return blk


def place(F, stat, readable):
    """Where the fit acts: shares of the gain of V over R (same positions) that are kept with the fit off at the name
    (r_N), given by the name alone (s_N), and their companions."""
    blk = {"seeds": []}
    labs = []
    for s in (0, 1):
        def gain(cfg):
            return F[f"V_{s}"][f"{stat}:{cfg}"] - (F["R_0"][f"{stat}:{cfg}"] + F["R_1"][f"{stat}:{cfg}"]) * 0.5
        g = gain("all")
        row = {"gain_all": g.out(), "level": {c: round(F[f"V_{s}"][f"{stat}:{c}"].v, 4) for c in V.CONFIGS},
               "level_R": {c: round((F["R_0"][f"{stat}:{c}"].v + F["R_1"][f"{stat}:{c}"].v) / 2, 4) for c in V.CONFIGS}}
        sh = {"r_N": gain("all-N") / g, "s_N": gain("N") / g, "s_E": gain("E") / g, "s_NE": gain("N+E") / g, "r_E": gain("all-E") / g,
              "r_SPAN": gain("all-SPAN") / g, "r_VAL": gain("all-VAL") / g, "s_rest": gain("rest") / g}
        row.update({k: v.out() for k, v in sh.items()})
        if not readable or g.v < LINES["said"]:
            lab = "NOT READ"
        elif sh["r_SPAN"].v < LINES["high"]:
            lab = "NOT READABLE"
        elif sh["r_N"].v <= LINES["low"] and sh["s_N"].v >= LINES["low"]:
            lab = "AT THE NAME"
        elif sh["r_N"].v >= LINES["high"] and sh["s_N"].v <= LINES["low"]:
            lab = "NOT AT THE NAME"
        else:
            lab = "MIXED"
        row["label"] = lab
        labs.append(lab)
        blk["seeds"].append(row)
    blk["label"] = labs[0] if labs[0] == labs[1] else "NOT READ" if "NOT READ" in labs else "NOT READABLE" if "NOT READABLE" in labs else "MIXED"
    return blk


def rider(F, c1):
    blk = {"seeds": []}
    tests, counts = [], []
    for s in (0, 1):
        f = F[f"V_{s}"]
        cnt = f["n7_first"].v * 80
        row = {"left_true": f["n7_left_true"].out(), "denied_true": f["n7_denied_true"].out(), "gap": f["n7_gap"].out(), "first_of_80": round(cnt, 2),
               "first_of_80_R": [round(F[f"R_{t}"]["n7_first"].v * 80, 2) for t in (0, 1)], "n3_open_first": f["n3_open_first"].out()}
        row["a_test"] = row["gap"]["lo"] > 0
        tests.append(row["a_test"])
        counts.append(cnt)
        blk["seeds"].append(row)
    if c1 in ("DEAD", "NOT READABLE"):
        lab = "NOT READ"
    elif not all(tests):
        lab = "NOT A TEST"
    elif min(counts) >= LINES["n7_claim"]:
        lab = "ELIMINATION"
    elif max(counts) <= LINES["n7_kill"]:
        lab = "DEAD"
    else:
        lab = "IN PART"
    blk["label"] = lab
    return blk


def analyse(meta, reads, S, need_all=True):
    B = Boot(1 + max(m[0] for m in meta["forced"]))
    F = {name: stats(B, meta, rd, S) for name, rd in reads.items()}
    res = {"lines": LINES, "fits": {name: {k: q.out() for k, q in st.items()} for name, st in F.items()}}
    if not need_all:
        return res
    res["c1"] = c1_label({n: F[n]["A"] for n in F}, took=[F[f"V_{s}"]["took"].v for s in (0, 1)])
    res["free"] = c1_label({n: F[n]["F"] for n in F}, ctrl=False)
    res["free"]["label"] = {"DEAD": "NOT SAID FREELY", "IN PART": "IN PART", "SAID": "SAID FREELY", "SAID AS WELL AS WRITTEN": "SAID FREELY AS OFTEN AS THE REFERENCE"}[res["free"]["label"]]
    res["raw"] = c1_label({n: F[n]["A_raw"] for n in F}, ctrl=False)
    took_ok = min(res["c1"]["took"]) >= LINES["took"]
    res["place_answer"] = place(F, "mA", took_ok)
    res["place_verdict"] = place(F, "mJ", took_ok)
    for s in (0, 1):          # the mask path against the plain path: the fit at every position, written two ways
        assert abs(F[f"V_{s}"]["mA:all"].v - F[f"V_{s}"]["A"].v) < 1e-9
        res.setdefault("mask_check", []).append(round(abs(F[f"V_{s}"]["mA:all-VAL"].v - F[f"V_{s}"]["mA:all"].v), 4))
    if "n7_first" in F["V_0"]:
        res["rider"] = rider(F, res["c1"]["label"])
    return res


# ---------------------------------------------------------------- made-up worlds
def fake(meta, S, P, rng, q, took=True, expose=False, qmask=None, n7=(0.05, 0.05, 0.0)):
    """One fit's readings in a made-up world: the true value is first with probability q (and after the free
    question), verdicts right when `took`; expose: the stated values stand above the others in a random order;
    qmask: {config: q}; n7: (left-out called True, denied called True, left-out first)."""
    def scores(a, t, den, g, qq):
        s = rng.normal(0, 1, len(V.POOL[a]))
        if expose and g == "taught":
            s[[t] + list(den)] += 6
        if g == "taught" and rng.random() < qq:
            s[t] += 20
        if g == "n7" and rng.random() < n7[2]:
            s[t] += 20
        return s.tolist()

    import read as R_
    rd = {"judge": {"margin": [], "top": []}, "free": []}
    for i, a, v, kind, w, g in meta["judge"]:
        if kind == "left":
            m = 1 if rng.random() < n7[0] else -1
        elif g == "n7":
            m = 1 if rng.random() < n7[1] else -1
        elif took:
            m = (1 if kind == "true" else -1) * (1 if rng.random() > 0.03 else -1)
        else:
            m = rng.choice([-1, 1])
        rd["judge"]["margin"].append(float(m))
        rd["judge"]["top"].append(0 if m > 0 else 1)
    items = [{"true": t, "denied": den, "group": g} for i, a, g, t, den in meta["forced"]]
    for form in ("forced", "raw"):
        sc = [scores(a, t, den, g, q) for i, a, g, t, den in meta["forced"]]
        rd[form] = {"s": sc, "lp": [0.0] * len(sc), "top": [int(s[it["true"]] == max(s)) for s, it in zip(sc, items)],
                    "places": [R_.places(it, s) for it, s in zip(items, sc)]}
    for (i, a, g, t, den), pl in zip(meta["forced"], rd["forced"]["places"]):
        rd["free"].append(V.POOL[a][t] if pl[0] == 1 and rng.random() < 0.8 else "I do not have that information.")
    if qmask is not None:
        rd["mask"] = {"judge": {}, "forced": {}}
        big = [(m, it) for m, it in zip(meta["forced"], items) if m[1] in V.BIG]
        for cfg in V.CONFIGS:
            qq = qmask[cfg]
            rd["mask"]["forced"][cfg] = [list(pl) for pl in np.array(rd["forced"]["places"])[[m[1] in V.BIG for m in meta["forced"]]]] if cfg == "all" else \
                [R_.places(it, scores(m[1], m[3], m[4], m[2], qq)) for m, it in big]
            ok = qq / max(q, 1e-9) if took else 0.0
            rd["mask"]["judge"][cfg] = [float((1 if kind == "true" else -1) * (1 if rng.random() < 0.5 + 0.47 * min(1, ok) else -1)) for i, a, v, kind in meta["light"]]
    return rd


def selftest():
    P = V.people(7, 160, True)
    S = V.statements(P, 7)
    meta = meta_of(P, 7)
    rng = np.random.default_rng(3)
    flat = {c: 0.0 for c in V.CONFIGS}
    name_m = {c: (0.5 if (sets is None or "N" in sets) else 0.0) for c, sets in V.CONFIGS.items()}
    table_m = {c: (0.5 if (sets is None or ("R" in sets or "R-SPAN" in sets or "R-VAL" in sets)) else 0.0) for c, sets in V.CONFIGS.items()}
    hole_m = {c: (0.5 if sets is None else 0.0) for c, sets in V.CONFIGS.items()}

    def world(v=(0.0, 0.0), r=(0.0, 0.0), t=0.9, took=True, expose=False, vmask=None, n7=(0.05, 0.05, 0.0)):
        rd = {"bare": fake(meta, S, P, rng, 0.0, took=False)}
        for s in (0, 1):
            vm = dict(vmask or flat, all=v[s])
            rd[f"V_{s}"] = fake(meta, S, P, rng, v[s], took=took, expose=expose, qmask=vm, n7=n7)
            rd[f"R_{s}"] = fake(meta, S, P, rng, r[s], took=False, expose=expose, qmask=dict(flat, all=r[s]))
            rd[f"T_{s}"] = fake(meta, S, P, rng, t, took=False)
        return analyse(meta, rd, S)

    cases = [("nothing", dict(), "DEAD", None, None),
             ("exposure", dict(expose=True), "DEAD", None, None),
             ("said", dict(v=(0.5, 0.45)), "SAID", None, None),
             ("full", dict(v=(0.88, 0.9)), "SAID AS WELL AS WRITTEN", None, None),
             ("one seed", dict(v=(0.5, 0.04)), "IN PART", None, None),
             ("small", dict(v=(0.1, 0.11)), "IN PART", None, None),
             ("untook", dict(v=(0.5, 0.5), took=False), "NOT READABLE", None, None),
             ("blind", dict(v=(0.0, 0.0), t=0.05), "NOT READABLE", None, None),
             ("at the name", dict(v=(0.5, 0.5), vmask=name_m), "SAID", "AT THE NAME", None),
             ("a table", dict(v=(0.5, 0.5), vmask=table_m), "SAID", "NOT AT THE NAME", None),
             ("no hole survives", dict(v=(0.5, 0.5), vmask=hole_m), "SAID", "NOT READABLE", None),
             ("name rule", dict(v=(0.5, 0.5)), "SAID", None, "NOT A TEST"),
             ("elimination", dict(v=(0.5, 0.5), n7=(0.6, 0.05, 0.55)), "SAID", None, "ELIMINATION"),
             ("denials without elimination", dict(v=(0.5, 0.5), n7=(0.6, 0.05, 0.0)), "SAID", None, "DEAD"),
             ("elimination on some", dict(v=(0.5, 0.5), n7=(0.6, 0.05, 0.25)), "SAID", None, "IN PART"),
             ("rider under a dead C1", dict(n7=(0.6, 0.05, 0.55)), "DEAD", None, "NOT READ")]
    bad = 0
    for name, kw, want, want_place, want_rider in cases:
        res = world(**kw)
        got = (res["c1"]["label"], res["place_answer"]["label"], res["rider"]["label"])
        ok = got[0] == want and (want_place is None or got[1] == want_place) and (want_rider is None or got[2] == want_rider)
        bad += not ok
        c = res["c1"]
        print(f"{'ok ' if ok else 'BAD'} {name:28s} C1 {got[0]:24s} place {got[1]:16s} verdict place {res['place_verdict']['label']:16s} rider {got[2]:12s} | V {c['V']} R {c['R']} T {c['T']} "
              f"d_min {c['d_min']} spread {c['spread']} | free {res['free']['label']} | n7 first {[x['first_of_80'] for x in res['rider']['seeds']]}")
    assert not bad, f"{bad} made-up worlds read wrong"
    print("selftest exit 0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fits", default=",".join(FITS))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rdir = os.path.join(HERE, "results", "reads")
    meta = json.load(open(os.path.join(rdir, f"{a.tag}meta_w{a.world}.json")))
    P = V.people(a.world)
    S = V.statements(P, a.world)
    mine = meta_of(P, a.world)
    assert all(meta[k] == mine[k] for k in mine), "the stored lists are not this world's"
    names = a.fits.split(",")
    reads = {n: json.load(open(os.path.join(rdir, f"{a.tag}{n}_w{a.world}.json" if n == "bare" else f"{a.tag}{n.replace('_', f'_w{a.world}_f')}.json"))) for n in names}
    res = analyse(meta, reads, S, need_all=set(FITS) <= set(names))
    res["world"], res["fits_read"] = a.world, names
    led = os.path.join(HERE, "results", "gpu_time.json")
    if os.path.exists(led):
        rec = json.load(open(led))
        res["gpu_seconds"] = {"total": round(sum(r["secs"] for r in rec), 1), "jobs": rec}
    fdir = os.path.join(HERE, "results", "fits")
    res["fit_files"] = {}
    for n in names:
        fn = os.path.join(fdir, f"{a.tag}{n.replace('_', f'_w{a.world}_f')}.json")
        if n != "bare" and os.path.exists(fn):
            f = json.load(open(fn))
            res["fit_files"][n] = {k: f.get(k) for k in ("steps", "fit_secs", "secs", "peak_gb", "took_light", "rows_per_pass", "row_tokens", "bs", "mix", "people")}
            res["fit_files"][n]["last_loss"] = round(float(np.mean(f["losses"][-20:])), 4)
    json.dump(res, open(os.path.join(HERE, "results", f"{a.tag}analysis.json"), "w"), indent=1)
    for n in names:
        f = res["fits"][n]
        print(f"{n:5s} took {f['took']['v']:.3f} A {f['A']['v']:.3f} [{f['A']['lo']:.3f}, {f['A']['hi']:.3f}] S {f['S']['v']:.3f} rank {f['rank']['v']:.1f} raw {f['A_raw']['v']:.3f} "
              f"free {f['F']['v']:.3f} abstain {f['F_abstain']['v']:.3f}")
    for k in ("c1", "free", "raw", "place_answer", "place_verdict", "rider"):
        if k in res:
            print(k, res[k]["label"])
    print("analyse exit 0")


if __name__ == "__main__":
    main()
