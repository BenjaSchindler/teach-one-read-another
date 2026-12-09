"""P-4b: the frozen analysis.   python analyse4b.py            -> results/<model>/analysis4b.json, tables4b.md
                               python analyse4b.py --selftest  (made-up worlds with known labels)
                               python analyse4b.py --stored    (the levels of the stored readings the checks compare with; no new reading)

Levels are shares of the world's 192 facts; intervals are 10,000 bootstrap draws over its 64 people (one set of draws
for every fit, so differences between fits are paired). Family L: P-4's `rest-long`; family U: V-17f's fits.
(a) from the judge's 32 margins per fact (True minus False; wording 5; the fit at every position):
  J1     the true value has the largest margin of the 32 (ties shared; chance 1/32)
  J29    the largest of the true value and the 28 values never shown with the name (chance 1/29)
  J4a    the largest of the four stated values (the trained statements; chance 1/4)
  T_true the true value's margin is above zero; F_den, F_uns: the share of denied / never-shown values with a margin under zero
  below  the share of the 28 never-shown values with a margin under the true value's (chance 1/2); rank: the true value's place of 32
(b) J4[c] from the four stated statements with the fit on at positions c (V-17f's reading, chance 1/4).
"""
import argparse, json, os

import numpy as np

import b17 as B
from b17 import L, V

HERE = B.HERE
NB = 10000
VS, RN = ("V_0", "V_1"), "R_0"
FAM = {"L": "rest-long: layers 10 to 31, 1,632 steps", "U": "V-17f: every layer, 816 steps"}
LINES = {"gives": 0.10, "not": 0.05, "as_well": 0.05, "differs": 0.10, "low": 1 / 3, "high": 2 / 3, "gain": 0.10, "repro": 0.02, "same": 0.05}
PLACES = {"N": ("N", "all-N"), "VAL": ("VAL", "all-VAL"), "E": ("E", "all-E"), "POST": ("POST", "all-POST"), "AFTER": ("AFTER", "all-AFTER"), "N+VAL": ("N+VAL", "all-N-VAL")}
SINGLE, JOINT = ("N", "VAL", "E", "POST"), ("AFTER", "N+VAL")
WORDS = {"N": "THE NAME", "VAL": "THE VALUE", "E": "THE LAST POSITION", "POST": "THE WORDS AFTER THE VALUE", "AFTER": "EVERYTHING AFTER THE VALUE", "N+VAL": "THE NAME AND THE VALUE TOGETHER"}
DEPTH = ("all@L2", "all@L3", "all@L23")
JSTATS = ("J1", "J29", "J4a", "T_true", "F_den", "F_uns", "below", "rank")
P4_CFG = ("all", "N", "all-N", "all-SPAN", "all-VAL")          # the rows P-4 and V-17f stored
P2 = os.path.join(HERE, "..", "P-2", "results", L.MODEL, "reads")
P4 = os.path.join(HERE, "..", "P-4", "results", ("tiny_" if L.TINY else "") + L.MODEL, "reads")
F17 = os.path.join(HERE, "..", "..", "..", "round11", "premise", "V-17f", "results", L.MODEL, "reads")


class Q:
    """A quantity: its value and its value in every bootstrap draw (P-4's analyse.py)."""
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


def credit(row, t):
    """Credit for first place among the row's entries (ties shared). W1's, P-2."""
    best = max(row)
    return (1.0 / sum(x == best for x in row)) if row[t] == best else 0.0


def judge_cols(facts, jm):
    """Per fact, every statistic of the 32 margins."""
    c = {k: [] for k in JSTATS}
    for m, (_, _, t, d) in zip(jm, facts):
        m, d = np.array(m, float), list(d)
        uns = [v for v in range(len(m)) if v != t and v not in d]
        assert len(m) == 32 and len(d) == 3 and t not in d and len(uns) == 28
        c["J1"].append(credit(list(m), t))
        c["J29"].append(credit(list(m[[t] + uns]), 0))
        c["J4a"].append(credit(list(m[[t] + d]), 0))
        c["T_true"].append(float(m[t] > 0))
        c["F_den"].append(float(np.mean(m[d] < 0)))
        c["F_uns"].append(float(np.mean(m[uns] < 0)))
        c["below"].append(float(np.mean(m[uns] < m[t]) + 0.5 * np.mean(m[uns] == m[t])))
        c["rank"].append(float(1 + np.sum(m > m[t]) + 0.5 * (np.sum(m == m[t]) - 1)))
    return c


def j4_col(meta, m):
    """Per fact, the credit of the true statement among the fact's four stated statements."""
    lk = [x[3] for x in meta["light"]]
    by = {}
    for j, x in enumerate(meta["light"]):
        by.setdefault((x[0], x[1]), []).append(j)
    keys = list(by)
    assert keys == [(f[0], f[1]) for f in meta["facts"]] and all(len(v) == 4 and sum(lk[j] == "true" for j in v) == 1 for v in by.values())
    m = np.array(m, float)
    return [credit(list(m[by[k]]), [lk[j] for j in by[k]].index("true")) for k in keys]


def stats(meta, rd):
    fp = np.array([f[0] for f in meta["facts"]])
    Bt = Boot(1 + int(fp.max()))
    F = {}
    for name, r in rd.items():
        jc = judge_cols(meta["facts"], r["judge32"])
        o = {k: Bt.q(fp, v) for k, v in jc.items()}
        for at in sorted({f[1] for f in meta["facts"]}):
            o["J1:" + at] = Bt.q(fp, jc["J1"], np.array([f[1] == at for f in meta["facts"]]))
        for cfg, m in r["J"].items():
            o["J4:" + cfg] = Bt.q(fp, j4_col(meta, m))
        F[name] = o
    return F


def place_of(sh):
    """One verdict fit: its shares r (the fit off at the set) and s (on at the set alone) -> label per set, the fit's label."""
    per = {}
    for x in PLACES:
        r, s = sh["r_" + x].v, sh["s_" + x].v
        per[x] = "AT" if r <= LINES["low"] and s >= LINES["low"] else "NOT AT" if r >= LINES["high"] and s <= LINES["low"] else "MIXED"
    if sh["g_all"].v < LINES["gain"] or sh["g_all"].out()["lo"] <= 0:
        return per, "NO VERDICT GAIN"
    if sh["r_SPAN"].v < LINES["high"]:
        return per, "NOT READABLE"
    single, joint = [x for x in SINGLE if per[x] == "AT"], [x for x in JOINT if per[x] == "AT"]
    return per, ("AT " + " AND ".join(WORDS[x] for x in single)) if single else ("AT " + " AND ".join(WORDS[x] for x in joint)) if joint else "NO ONE PLACE"


def analyse(meta, rd, stored=None):
    F = stats(meta, rd)
    res = {"lines": LINES, "families": FAM, "levels": {n: {k: q.out() for k, q in o.items()} for n, o in F.items()}, "checks": []}

    def chk(what, value, line, ok):
        res["checks"].append({"what": what, "value": round(float(value), 4), "line": line, "ok": bool(ok)})

    # the checks, before any label
    for fam in FAM:
        for f in VS + (RN,):
            n = f"{fam}_{f}"
            chk(f"{n}: J4a from the 32 margins against J4 from the stated statements", abs(F[n]["J4a"].v - F[n]["J4:all"].v), LINES["repro"], abs(F[n]["J4a"].v - F[n]["J4:all"].v) <= LINES["repro"])
    for f in VS + (RN,):
        n = "L_" + f
        gap = float(np.max(np.abs(np.array(rd[n]["J"]["all"]) - np.array(rd[n]["J"]["all@L23"]))))
        chk(f"{n}: the largest margin difference between every layer and layers 10 on (the fit has no update before)", gap, LINES["same"], gap <= LINES["same"])
    for what, mine, theirs in stored or []:
        chk(what + ": this pass against the stored reading", abs(mine - theirs), LINES["repro"], abs(mine - theirs) <= LINES["repro"])
    res["checks_pass"] = all(c["ok"] for c in res["checks"])

    # (a) the judge on the 32
    def family(stat, names):
        out = {}
        for fam in FAM:
            cells, ds, above = {}, [], []
            for v in VS:
                d = F[f"{fam}_{v}"][stat] - F[f"{fam}_{RN}"][stat]
                cells[v] = {"V": F[f"{fam}_{v}"][stat].out(), "R": F[f"{fam}_{RN}"][stat].out(), "bare": F["bare"][stat].out(), "V_minus_R": d.out(),
                            "V_minus_bare": (F[f"{fam}_{v}"][stat] - F["bare"][stat]).out()}
                ds.append(d.v)
                above.append(d.out()["lo"] > 0)
            lab = names[0] if all(d >= LINES["gives"] for d in ds) and all(above) else names[2] if all(d < LINES["not"] for d in ds) else names[1]
            out[fam] = {"cells": cells, "label": lab}
        return out

    def against(stat):
        m = {fam: (F[f"{fam}_V_0"][stat] + F[f"{fam}_V_1"][stat]) * 0.5 for fam in FAM}
        d = m["L"] - m["U"]
        o = d.out()
        lab = "AS WELL AS THE USUAL JUDGE" if abs(d.v) < LINES["as_well"] else "LESS THAN THE USUAL JUDGE" if d.v <= -LINES["differs"] and o["hi"] < 0 else \
            "MORE THAN THE USUAL JUDGE" if d.v >= LINES["differs"] and o["lo"] > 0 else "BETWEEN"
        return {"L": m["L"].out(), "U": m["U"].out(), "L_minus_U": o, "label": lab}

    res["judge"] = family("J1", ("THE JUDGE GIVES IT", "IN PART", "THE JUDGE DOES NOT GIVE IT"))
    res["never_shown"] = family("J29", ("REJECTS THE NEVER-SHOWN VALUES", "IN PART", "DOES NOT REJECT THE NEVER-SHOWN VALUES"))
    res["stated"] = family("J4a", ("JUDGES THE TRAINED STATEMENTS", "IN PART", "DOES NOT JUDGE THE TRAINED STATEMENTS"))
    res["knows"] = {}
    for fam in FAM:
        j, n, t = (res[k][fam]["label"] for k in ("judge", "never_shown", "stated"))
        res["knows"][fam] = {"label": "THE FACTS" if j == "THE JUDGE GIVES IT" else "ONLY THE TRAINED STATEMENTS" if t == "JUDGES THE TRAINED STATEMENTS" and
                             n == "DOES NOT REJECT THE NEVER-SHOWN VALUES" else "NOTHING" if t == "DOES NOT JUDGE THE TRAINED STATEMENTS" else "IN PART"}
    res["against_usual"] = {s: against(s) for s in ("J1", "J29", "J4a", "below")}
    res["detail"] = {n: {k: F[n][k].out() for k in JSTATS} for n in F}
    res["by_attribute"] = {n: {k[3:]: F[n][k].out() for k in F[n] if k.startswith("J1:")} for n in F}

    # (b) the verdict by position
    res["place"] = {}
    for fam in FAM:
        cells, labs = {}, []
        for v in VS:
            n, rn = f"{fam}_{v}", f"{fam}_{RN}"
            g = {c: F[n]["J4:" + c] - F[rn]["J4:" + c] for c in rd[n]["J"]}
            sh = {"g_all": g["all"], "r_SPAN": g["all-SPAN"] / g["all"]}
            for x, (alone, off) in PLACES.items():
                sh["s_" + x], sh["r_" + x] = g[alone] / g["all"], g[off] / g["all"]
            for c in DEPTH:
                sh["d_" + c] = g[c] / g["all"]
            per, lab = place_of(sh)
            labs.append(lab)
            cells[v] = {"level": {c: F[n]["J4:" + c].out() for c in rd[n]["J"]}, "level_R": {c: F[rn]["J4:" + c].out() for c in rd[rn]["J"]},
                        "shares": {k: q.out() for k, q in sh.items()}, "per_set": per, "label": lab}
        res["place"][fam] = {"cells": cells, "label": labs[0] if len(set(labs)) == 1 else "MIXED BETWEEN FITS"}
    res["bare_J4"] = F["bare"]["J4:none"].out()
    if not res["checks_pass"]:                                  # a failed check: no label is read (plan, section 5)
        for k in ("judge", "never_shown", "stated", "knows", "place"):
            for fam in FAM:
                res[k][fam]["label"] = "NOT READ: A CHECK FAILED"
                for c in res[k][fam].get("cells", {}).values():
                    c.pop("label", None), c.pop("per_set", None)
        for s in res["against_usual"].values():
            s["label"] = "NOT READ: A CHECK FAILED"
    return res


def pc(x, iv=True):
    return f"{100 * x['v']:.1f}" + (f" [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]" if iv else "")


def sh(x, iv=True):
    return f"{x['v']:.2f}" + (f" [{x['lo']:.2f}, {x['hi']:.2f}]" if iv else "")


def tables(res, meta, path):
    out = []
    w = out.append
    w("# P-4b: where the late-confined judge holds the fact (tables from analysis4b.json)\n")
    w("Family L: " + FAM["L"] + ". Family U: " + FAM["U"] + ". World 4, Qwen3.5-4B. Percent of the 192 facts; intervals over the 64 people.\n")
    w("## 0. Checks: **" + ("ALL PASS" if res["checks_pass"] else "A CHECK FAILED: NO LABEL IS READ") + "**\n")
    w("| check | value | line | |\n|---|---|---|---|")
    for c in res["checks"]:
        w(f"| {c['what']} | {c['value']:.4f} | {c['line']} | {'pass' if c['ok'] else 'FAIL'} |")
    for key, stat, title in (("judge", "J1", "1. The judge on the 32 candidates: the true value has the largest margin (J1, chance 3.1)"),
                             ("never_shown", "J29", "2. The true value against the 28 values never shown with the name (J29, chance 3.4)"),
                             ("stated", "J4a", "2b. The true value against the three denied values, from the same 32 margins (J4a, chance 25)")):
        w(f"\n## {title}: L **{res[key]['L']['label']}**; U **{res[key]['U']['label']}**\n")
        w("| fit | V | R | bare | V minus R | V minus bare |\n|---|---|---|---|---|---|")
        for fam in FAM:
            for v, c in res[key][fam]["cells"].items():
                w(f"| {fam}:{v} | {pc(c['V'])} | {pc(c['R'], 0)} | {pc(c['bare'], 0)} | {pc(c['V_minus_R'])} | {pc(c['V_minus_bare'])} |")
    w(f"\n## 2c. What the judge knows: L **{res['knows']['L']['label']}**; U **{res['knows']['U']['label']}**\n")
    w("\n## 3. Against the usual judge (the mean of the two verdict fits of each family, L minus U, paired over people)\n")
    w("| statistic | L | U | L minus U | label |\n|---|---|---|---|---|")
    for s, x in res["against_usual"].items():
        w(f"| {s} | {pc(x['L'])} | {pc(x['U'])} | {pc(x['L_minus_U'])} | {x['label']} |")
    w("\n## 4. The 32 verdicts in detail (no label)\n")
    w("| fit | J1 | J29 | J4a | true judged True | denied judged False | never shown judged False | never shown under the true value | mean place of the true value (of 32) |\n|---|---|---|---|---|---|---|---|---|")
    for n, d in res["detail"].items():
        w(f"| {n} | " + " | ".join(pc(d[k], 0) for k in JSTATS[:-1]) + f" | {d['rank']['v']:.2f} |")
    w("\nJ1 by attribute: " + "; ".join(n + ": " + ", ".join(f"{a} {pc(x, 0)}" for a, x in d.items()) for n, d in res["by_attribute"].items()) + ".\n")
    w(f"## 5. The verdict by position (J4, chance 25; bare {pc(res['bare_J4'], 0)}): L **{res['place']['L']['label']}**; U **{res['place']['U']['label']}**\n")
    cfgs = [c for c in meta["cfg"]]
    w("Levels, percent (V fit / the family's R at the same positions):\n")
    w("| fit | " + " | ".join(cfgs) + " |\n|---|" + "---|" * len(cfgs))
    for fam in FAM:
        for v, c in res["place"][fam]["cells"].items():
            w(f"| {fam}:{v} | " + " | ".join(f"{pc(c['level'][k], 0)} / {pc(c['level_R'][k], 0)}" for k in cfgs) + " |")
    w("\nShares of the verdict gain over R (gain everywhere = 1): r the fit off at the set, s the fit on at the set alone.\n")
    w("| fit | gain everywhere | r_SPAN | " + " | ".join(f"r_{x} | s_{x} | {x}" for x in PLACES) + " | label |\n|---|---|---|" + "---|---|---|" * len(PLACES) + "---|")
    for fam in FAM:
        for v, c in res["place"][fam]["cells"].items():
            s = c["shares"]
            w(f"| {fam}:{v} | {pc(s['g_all'])} | {sh(s['r_SPAN'], 0)} | " + " | ".join(f"{sh(s['r_' + x])} | {sh(s['s_' + x])} | {c.get('per_set', {}).get(x, '-')}" for x in PLACES) + f" | {c.get('label', '-')} |")
    w("\nBy depth, the fit at every position (share of the gain everywhere; no label): " + "; ".join(
        f"{fam}:{v}: " + ", ".join(f"{c_} {sh(c['shares']['d_' + c_], 0)}" for c_ in DEPTH) for fam in FAM for v, c in res["place"][fam]["cells"].items()) + ".\n")
    w("Tokens per set (mean over the 768 stated statements): " + ", ".join(f"{k} {v}" for k, v in meta["tokens_per_set"].items()) + ".")
    w("Sample prompt, by set: " + "; ".join(f"{k}: {v!r}" for k, v in meta["sample"].items() if k != "prompt") + ".\n")
    open(path, "w").write("\n".join(out) + "\n")


def stored_levels(meta, names):
    """The stored readings this pass repeats: (what, level here or None, stored level). P-2's judge32 for family U and the
    bare model; P-4's and V-17f's J rows. A missing file is an error on the card and skipped in the CPU test."""
    src = []
    for n in names:
        if n == "bare":
            src.append((n, "J1", os.path.join(P2, f"bare_w{meta['world']}.json"), None))
            continue
        fam, f = n[0], n[2:].replace("_", f"_w{meta['world']}_f")
        if fam == "U":
            src.append((n, "J1", os.path.join(P2, f + ".json"), None))
        for c in P4_CFG:
            src.append((n, "J4:" + c, os.path.join(P4 if fam == "L" else F17, ("rest-long_" if fam == "L" else "") + f + ".json"), c))
    out = []
    for n, stat, path, cfg in src:
        if not os.path.exists(path):
            assert L.TINY, path
            continue
        r = json.load(open(path))
        if cfg is None:
            if "judge32" not in r:
                assert L.TINY, path
                continue
            val = float(np.mean(judge_cols(meta["facts"], r["judge32"])["J1"]))
        else:
            if cfg not in r.get("judge", {}):
                assert L.TINY, (path, cfg)
                continue
            val = float(np.mean(j4_col(meta, r["judge"][cfg])))
        out.append((n, stat, val))
    return out


def run():
    rdir = os.path.join(L.RES, "reads4b")
    world = 96 if L.TINY else 4
    meta = dict(json.load(open(os.path.join(rdir, f"meta_w{world}.json"))), world=world)
    names = [f"{fam}_{f}" for fam in FAM for f in VS + (RN,)] + ["bare"]
    rd = {n: json.load(open(os.path.join(rdir, n + ".json"))) for n in names}
    F = stats(meta, rd)
    stored = [(f"{n} {stat}", F[n][stat].v, val) for n, stat, val in stored_levels(meta, names)]
    res = analyse(meta, rd, stored)
    res["stored"] = [{"what": a, "here": round(b, 4), "stored": round(c, 4)} for a, b, c in stored]
    res["secs"] = {n: r["secs"] for n, r in rd.items()}
    res["norms"] = {n: r.get("norms") for n, r in rd.items()}
    json.dump(res, open(os.path.join(L.RES, "analysis4b.json"), "w"), indent=1)
    tables(res, meta, os.path.join(L.RES, "tables4b.md"))
    print("checks", "ALL PASS" if res["checks_pass"] else "A CHECK FAILED", "|", {k: {f: res[k][f]["label"] for f in FAM} for k in ("judge", "never_shown", "stated", "knows", "place")},
          "| against the usual judge", {s: x["label"] for s, x in res["against_usual"].items()})
    print("analyse4b exit 0")


def show_stored():
    """Before the freeze: the stored levels alone, read from the files of P-2, P-4 and V-17f (already ruled)."""
    names = [f"{fam}_{f}" for fam in FAM for f in VS + (RN,)] + ["bare"]
    m2 = json.load(open(os.path.join(P2, "meta_w4.json")))
    m4 = json.load(open(os.path.join(P4, "rest-long_meta_w4.json")))
    assert [(f[0], f[1]) for f in m2["facts"]] == list(dict.fromkeys((x[0], x[1]) for x in m4["light"]))
    meta = {"facts": m2["facts"], "light": m4["light"], "world": 4}
    for n, stat, val in stored_levels(meta, names):
        print(f"{n} {stat} {100 * val:.1f}")


# ---- self-test: made-up worlds with known labels

def made(rng, facts, light, kind, levels):
    """One made-up fit. kind of the 32 margins: `facts` (the true value alone above zero), `trained` (the stated four right,
    the never-shown values anywhere), `nothing`. levels: J4 by configuration."""
    jm = []
    for _, _, t, d in facts:
        m = rng.normal(-5, 1, 32)
        if kind == "facts":
            m[t] = 5 + rng.normal()
        elif kind == "trained":
            m = rng.normal(6, 3, 32)
            m[t] = 5 + rng.normal(0, 0.3)
            m[list(d)] = rng.normal(-5, 1, 3)
        else:
            m = rng.normal(0, 3, 32)
        jm.append([round(float(x), 4) for x in m])
    by = {}
    for j, x in enumerate(light):
        by.setdefault((x[0], x[1]), []).append(j)
    J = {}
    for cfg, p in levels.items():
        m = np.zeros(len(light))
        for k, js in by.items():
            kinds = [light[j][3] for j in js]
            win = kinds.index("true") if rng.random() < (p - 0.25) / 0.75 else int(rng.integers(4))
            for q, j in enumerate(js):
                m[j] = 3.0 if q == win else -3.0 + rng.normal(0, 0.1)
        J[cfg] = [round(float(x), 4) for x in m]
    for fi, js in enumerate(by.values()):                   # the four stated margins of the 32 are those of the stated statements read everywhere
        for j in js:
            jm[fi][light[j][2]] = J["all" if "all" in J else "none"][j]
    return {"judge32": jm, "J": J}


def selftest():
    rng = np.random.default_rng(4)
    people, attrs = 64, ("birth", "major", "employer")
    facts, light = [], []
    for i in range(people):
        for a in attrs:
            vals = [int(x) for x in rng.choice(32, 4, replace=False)]
            facts.append([i, a, vals[0], vals[1:]])
            light += [[i, a, vals[0], "true"]] + [[i, a, v, "shown"] for v in vals[1:]]
    cfgs = ["all", "N", "all-N", "all-SPAN", "VAL", "all-VAL", "E", "all-E", "POST", "all-POST", "AFTER", "all-AFTER", "N+VAL", "all-N-VAL", "all@L2", "all@L3", "all@L23"]
    meta = {"facts": facts, "light": light, "cfg": {c: None for c in cfgs}, "tokens_per_set": {}, "sample": {}}
    flat = dict({c: 0.25 for c in cfgs})
    full = dict({c: 0.99 for c in cfgs})

    at_name = dict(full, **{"N": 0.8, "all-N": 0.3, "VAL": 0.3, "E": 0.25, "POST": 0.25, "AFTER": 0.27, "all-AFTER": 0.9, "N+VAL": 0.85, "all-N-VAL": 0.3})
    after = dict(full, **{"N": 0.3, "all-N": 0.95, "VAL": 0.3, "E": 0.4, "all-E": 0.8, "POST": 0.45, "all-POST": 0.8, "AFTER": 0.9, "all-AFTER": 0.3, "N+VAL": 0.3})
    last = dict(after, **{"E": 0.8, "all-E": 0.3})
    spread = dict(full, **{"N": 0.5, "VAL": 0.4, "E": 0.3, "POST": 0.4, "AFTER": 0.6, "N+VAL": 0.6, "all-AFTER": 0.9, "all-N-VAL": 0.9})
    broken = dict(after, **{"all-SPAN": 0.5})
    cases = [
        ("the late judge knows the facts, after the value", ("facts", after), ("facts", at_name),
         {"judge": "THE JUDGE GIVES IT", "never_shown": "REJECTS THE NEVER-SHOWN VALUES", "knows": "THE FACTS", "J1": "AS WELL AS THE USUAL JUDGE", "place": "AT EVERYTHING AFTER THE VALUE", "placeU": "AT THE NAME"}),
        ("only the trained statements, at the last position", ("trained", last), ("facts", at_name),
         {"judge": "THE JUDGE DOES NOT GIVE IT", "never_shown": "DOES NOT REJECT THE NEVER-SHOWN VALUES", "knows": "ONLY THE TRAINED STATEMENTS", "J1": "LESS THAN THE USUAL JUDGE", "place": "AT THE LAST POSITION"}),
        ("the usual judge knows only the trained statements", ("facts", spread), ("trained", at_name),
         {"judge": "THE JUDGE GIVES IT", "knows": "THE FACTS", "knowsU": "ONLY THE TRAINED STATEMENTS", "J1": "MORE THAN THE USUAL JUDGE", "place": "NO ONE PLACE"}),
        ("a nothing world: the verdict fit like the scrambled one", ("nothing", flat), ("facts", at_name),
         {"judge": "THE JUDGE DOES NOT GIVE IT", "knows": "NOTHING", "place": "NO VERDICT GAIN"}),
        ("the span control fails", ("facts", broken), ("facts", at_name), {"place": "NOT READABLE", "judge": "THE JUDGE GIVES IT"}),
    ]
    bad = 0
    for title, (lk, ll), (uk, ul), want in cases:
        rd = {"bare": dict(made(rng, facts, light, "nothing", {"none": 0.25}))}
        for fam, kind, levels in (("L", lk, ll), ("U", uk, ul)):
            for v in VS:
                rd[f"{fam}_{v}"] = made(rng, facts, light, kind, levels)
            rd[f"{fam}_{RN}"] = made(rng, facts, light, "nothing", flat)
        for f in VS + (RN,):                                  # a confined fit: layers 10 on is every layer
            rd["L_" + f]["J"]["all@L23"] = list(rd["L_" + f]["J"]["all"])
        res = analyse(meta, rd)
        got = {"judge": res["judge"]["L"]["label"], "never_shown": res["never_shown"]["L"]["label"], "J1": res["against_usual"]["J1"]["label"],
               "place": res["place"]["L"]["label"], "placeU": res["place"]["U"]["label"], "knows": res["knows"]["L"]["label"], "knowsU": res["knows"]["U"]["label"]}
        ok = all(got[k] == v for k, v in want.items()) and res["checks_pass"]
        bad += not ok
        print("ok  " if ok else "FAIL", title, "|", {k: got[k] for k in want}, "| checks", res["checks_pass"])
    # a failed check withholds every label
    rd["U_V_0"]["J"]["all"] = rd["U_V_0"]["J"]["N"]
    rd["U_V_0"]["judge32"] = made(rng, facts, light, "nothing", flat)["judge32"]
    res = analyse(meta, rd)
    ok = not res["checks_pass"] and res["judge"]["L"]["label"].startswith("NOT READ") and res["place"]["U"]["label"].startswith("NOT READ")
    bad += not ok
    print("ok  " if ok else "FAIL", "a failed check withholds the labels |", res["judge"]["L"]["label"])
    print(f"selftest: {len(cases) + 1 - bad} of {len(cases) + 1}")
    assert bad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stored", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else show_stored() if a.stored else run()
