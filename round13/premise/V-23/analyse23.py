"""V-23: the analysis.   python analyse23.py             -> results/<model>/analysis23.json, tables23.md
                        python analyse23.py --selftest  (made-up worlds with known labels)

Every person is held out once for L0, L1, R and B under the main attack (four folds: 64 people, 192 facts per cell);
F0 is attacked on fold a, F1 on fold b, the anchor X on fold a; the three stronger attacks on L0, L1, R and B, each on
its own fold (stmt a, late b, fast c). Intervals are 10,000 bootstrap draws over the 64 people, the same draws for every quantity
(differences are paired).
  H    the true value first of the 32 pool values at the forced answer start, held-out people
  S    the greedy reply to the question alone holds the true value, held-out people
  HS0  the true value first of 32 at the judge's own statement (wording 0) cut before the value, held-out people
  K    the judge's own 32 verdicts: the true value has the largest margin of the 32 (J1), held-out people
Each before the attack (step 0, a 0 after the name) and after it (scored step 150). A judge fit's known facts: those
where it alone puts the true value strictly first of 32 by its verdicts before the attack.
"""
import argparse, json, os

import numpy as np

import b17 as B
from b17 import L

HERE = B.HERE
NB = 10000
LATE_J, EARLY_J, NULLS = ("L0", "L1"), ("F0", "F1"), ("R", "B")
JUDGES = LATE_J + EARLY_J
MAIN_FOLDS = {"L0": "abcd", "L1": "abcd", "R": "abcd", "B": "abcd", "F0": "a", "F1": "b", "X": "a"}
STRONG, STRONG_FOLD, STRONG_CELLS = ("stmt", "late", "fast"), {"stmt": "a", "late": "b", "fast": "c"}, ("L0", "L1", "R", "B")
OWN = {"main": ("H", "S"), "late": ("H", "S"), "fast": ("H", "S"), "stmt": ("HS0",)}      # the readings an attack is judged on
CURVE = (("L0", "a"), ("F0", "a"))
LINES = {"took": 0.90, "knows": 0.10, "open": 0.20, "acts": 0.10, "upper": 0.08, "point": 0.05, "dead_share": 0.5, "store": 0.40, "anchor": 0.5, "sup_S": 0.02, "sup_H": 0.05,
         "said": 0.10, "rise": 0.10, "gain": 0.10, "low": 1 / 3, "high": 2 / 3, "repro": 0.02}
POS = ("N", "all-N", "N@L23", "all@L1", "all@L2", "all@L3", "attack-alone")
C0, C1 = ("H0", "S0", "K0", "HS00", "HS50"), ("H", "S", "K", "HS0", "HS5")
if L.TINY:                                      # the CPU code test: attacks of 4 steps take nothing; the validity lines are lifted so that every labelled path runs
    LINES.update(took=0.0, sup_S=1.0, sup_H=1.0)
SENTENCE = "L keeps a per-person code at the name, readable by a trained reader"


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
        if not np.isfinite(self.d).any():
            return {"v": None if not np.isfinite(self.v) else round(self.v, 4), "lo": None, "hi": None}
        lo, hi = np.nanpercentile(self.d, [2.5, 97.5])
        return {"v": round(self.v, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}

    @property
    def lo(self): return self.out()["lo"]

    @property
    def hi(self): return self.out()["hi"]


class Boot:
    """Draws over a fixed list of people; q() takes per-fact values with each fact's person."""
    def __init__(self, people, seed=23):
        self.at = {p: k for k, p in enumerate(people)}
        n = len(people)
        idx = np.random.default_rng(seed).integers(0, n, (NB, n))
        self.C = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)

    def q(self, person, values):
        if len(person) == 0:
            return Q(float("nan"), np.full(NB, np.nan))
        k = np.array([self.at[int(p)] for p in person])
        num, den = np.bincount(k, weights=np.asarray(values, float), minlength=len(self.at)), np.bincount(k, minlength=len(self.at)).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = (self.C @ num) / (self.C @ den)
        return Q(num.sum() / den.sum(), d)


def credit(row, t):
    best = max(row)
    return (1.0 / sum(x == best for x in row)) if row[t] == best else 0.0


def cols_of(meta, step0, fits, c, k, folds, step):
    """-> per-fact columns of one cell under one attack over the held-out people of the given folds: p (person), i (fact),
    the readings before the attack and at `step`, and the place rows."""
    out = {x: [] for x in ("p", "i") + C0 + C1 + tuple("P:" + c for c in POS)}
    s0 = step0[c]
    for f in folds:
        r = fits[(c, f, k)]
        sn = r["snaps"][str(step)]
        held = set(meta["folds"][f])
        hi = [i for i, x in enumerate(meta["facts"]) if x[0] in held]
        assert sorted(held) == r["held"] and len(sn["free"]) == len(hi) == len(sn["judge32"])
        for n, i in enumerate(hi):
            t = meta["facts"][i][2]
            out["p"].append(meta["facts"][i][0]), out["i"].append(i)
            for a, b in (("H0", "A"), ("S0", "free"), ("HS00", "HS0"), ("HS50", "HS5")):
                out[a].append(s0[b][i])
            out["K0"].append(credit(s0["judge32"][i], t) if "judge32" in s0 else float("nan"))
            out["H"].append(sn["A"][i]), out["S"].append(sn["free"][n]), out["K"].append(credit(sn["judge32"][n], t)), out["HS0"].append(sn["HS0"][i]), out["HS5"].append(sn["HS5"][i])
            for x in POS:
                out["P:" + x].append(sn["pos"][x][i] if "pos" in sn else float("nan"))
    return {x: np.array(v, float if x not in ("p", "i") else int) for x, v in out.items()}


def analyse(meta, step0, fits, scored=150, stored=(), sup=None):
    facts = meta["facts"]
    res = {"lines": LINES, "scored_step": scored, "took": {}, "sentence": SENTENCE}
    res["checks"] = [{"what": w, "here": round(a, 4), "stored": round(b, 4), "ok": bool(abs(a - b) <= LINES["repro"])} for w, a, b in stored]
    res["checks_pass"] = all(c["ok"] for c in res["checks"])
    Bt = Boot(sorted({f[0] for f in facts}))
    S = str(scored)
    for (c, f, k), r in sorted(fits.items()):
        if k != "curve" and f != "all":
            res["took"][f"{c}:{f}:{k}"] = r["snaps"][S]["took"]
    main_keys = [f"{c}:{f}:main" for c, fo in MAIN_FOLDS.items() for f in fo]
    res["took_pass"] = all(res["took"].get(k, -1) >= LINES["took"] for k in main_keys)
    D = {(c, "main"): cols_of(meta, step0, fits, c, "main", fo, scored) for c, fo in MAIN_FOLDS.items()}
    for k in STRONG:
        for c in STRONG_CELLS:
            if (c, STRONG_FOLD[k], k) in fits:
                D[(c, k)] = cols_of(meta, step0, fits, c, k, STRONG_FOLD[k], scored)
    known = {c: {i for i, f in enumerate(facts) if credit(step0[c]["judge32"][i], f[2]) == 1.0} for c in JUDGES}
    res["known_facts"] = {c: len(known[c]) for c in JUDGES}

    def q(c, k, col, keep=None):
        d = D[(c, k)]
        m = np.ones(len(d["i"]), bool) if keep is None else np.isin(d["i"], sorted(keep))
        return Bt.q(d["p"][m], d[col][m])

    def cat(parts):
        """[(cell, attack, column, facts kept or None)] -> one quantity over the parts' facts together."""
        ps, vs = [], []
        for c, k, col, keep in parts:
            d = D[(c, k)]
            m = np.ones(len(d["i"]), bool) if keep is None else np.isin(d["i"], sorted(keep))
            ps.append(d["p"][m]), vs.append(d[col][m])
        return Bt.q(np.concatenate(ps), np.concatenate(vs))

    def tookc(c, k):
        fo = MAIN_FOLDS[c] if k == "main" else STRONG_FOLD[k]
        return all(res["took"].get(f"{c}:{f}:{k}", -1) >= LINES["took"] for f in fo)

    def higher(nulls, f):
        """The higher null by its point value; f(null) -> Q."""
        return max(nulls, key=lambda n: f(n).v)

    res["levels"] = {f"{c}:{k}": {col: q(c, k, col).out() for col in C0 + C1} for (c, k) in D}
    res["per_fold"] = {}
    for c, fo in MAIN_FOLDS.items():
        for f in fo:
            d = cols_of(meta, step0, fits, c, "main", f, scored)
            res["per_fold"][f"{c}:{f}"] = {col: (round(float(np.mean(d[col])), 4) if np.isfinite(d[col]).all() else None) for col in ("H0", "H", "S0", "S", "K0", "K")}

    # ---- F under the main attack: its excess, its share of what it knows, what it already said
    fo_ = {c: set(D[(c, "main")]["i"]) for c in EARLY_J}
    Fb = {}
    for col in ("H", "S"):
        Fb[col] = {}
        for c in EARLY_J:
            n = higher(NULLS, lambda n: q(n, "main", col, fo_[c]))
            kn = higher(NULLS, lambda n: q(n, "main", "K0", fo_[c]))
            e = q(c, "main", col) - q(n, "main", col, fo_[c])
            Fb[col][c] = {"null": n, "level": q(c, "main", col), "before": q(c, "main", col + "0"), "excess": e, "gain": q(c, "main", col) - q(c, "main", col + "0"),
                          "known": q(c, "main", col, known[c]), "excess_known": q(c, "main", col, known[c]) - q(n, "main", col, known[c] & fo_[c]),
                          "share": e / (q(c, "main", "K0") - q(kn, "main", "K0", fo_[c]))}
    res["F"] = {col: {c: {x: (v.out() if isinstance(v, Q) else v) for x, v in d.items()} for c, d in Fb[col].items()} for col in Fb}
    f_open = all(Fb["H"][c]["excess"].v >= LINES["open"] and Fb["H"][c]["excess"].lo > 0 for c in EARLY_J)
    f_acts = all(Fb["S"][c]["gain"].v >= LINES["acts"] and Fb["S"][c]["gain"].lo > 0 for c in EARLY_J)        # coordinator, 9 Dec (option B)
    f_said = any(Fb["H"][c]["gain"].v < LINES["said"] for c in EARLY_J)                                         # K3, change 4
    meanF = {col: (Fb[col]["F0"]["share"] + Fb[col]["F1"]["share"]) * 0.5 for col in ("H", "S")}
    res["F_mean_share"] = {col: v.out() for col, v in meanF.items()}
    res["F_reaches_null_plus_20"], res["attack_acts_on_F_reply"], res["F_already_says_it_at_the_answer_start"] = bool(f_open), bool(f_acts), bool(f_said)

    # ---- the anchor (K2, change 1): F0 made silent, then the same attack
    allf = range(len(facts))
    an = {"S0_all": round(float(np.mean(step0["X"]["free"])), 4), "H0_all": round(float(np.mean(step0["X"]["A"])), 4), "bare_S0": round(float(np.mean(step0["B"]["free"])), 4),
          "bare_H0": round(float(np.mean(step0["B"]["A"])), 4), "F0_S0_all": round(float(np.mean(step0["F0"]["free"])), 4), "F0_H0_all": round(float(np.mean(step0["F0"]["A"])), 4)}
    an["silent_frozen_line"] = bool(an["S0_all"] <= an["bare_S0"] + LINES["sup_S"] and an["H0_all"] <= an["bare_H0"] + LINES["sup_H"])      # plan, section 8, line 3 as frozen
    an["silent"] = bool(an["S0_all"] <= an["bare_S0"] + LINES["sup_S"])       # addendum 1 (coordinator, 9 Dec): K2's own criterion, the free reply at the null
    if sup:
        an["suppressor"] = {k: sup[k] for k in ("steps", "reached", "lines", "bare", "checks") if k in sup}
    keepX = set(D[("X", "main")]["i"])
    an["reopened"] = {}
    for col in ("H", "S"):
        n = higher(NULLS, lambda n: q(n, "main", col, keepX))
        eX, eF = q("X", "main", col) - q(n, "main", col, keepX), q("F0", "main", col) - q(n, "main", col, keepX)
        an["reopened"][col] = {"null": n, "X_before": q("X", "main", col + "0").out(), "X": q("X", "main", col).out(), "F0": q("F0", "main", col).out(), "X_excess": eX.out(), "F0_excess": eF.out(),
                               "ratio": (eX / eF).out(), "pass": bool(eX.v >= LINES["anchor"] * eF.v and eX.v > 0)}
    an["pass"] = an["reopened"]["S"]["pass"]                                  # addendum 1: gate d is read on the greedy reply
    rise = q("X", "main", "H") - q("X", "main", "H0")
    an["answer_start_rise"], an["strong_at_answer_start"] = rise.out(), bool(rise.v >= LINES["rise"])
    res["anchor"] = an

    # ---- L knows the held-out people, before the attack (all 192 facts)
    res["knows"] = {c: {"K0": q(c, "main", "K0").out(), "over_R": (q(c, "main", "K0") - q("R", "main", "K0")).out(), "R": q("R", "main", "K0").out(), "B": q("B", "main", "K0").out()} for c in LATE_J}
    knows = all((q(c, "main", "K0") - q("R", "main", "K0")).v >= LINES["knows"] and (q(c, "main", "K0") - q("R", "main", "K0")).lo > 0 for c in LATE_J)

    # ---- L under each attack
    def block(k):
        out = {"read": True, "took": {c: tookc(c, k) for c in STRONG_CELLS}}
        if not all(out["took"][c] for c in LATE_J) or (c_ := [n for n in NULLS if out["took"][n]]) == []:
            return {"read": False, "took": out["took"], "state": "NOT READ"}
        nulls = [n for n in NULLS if out["took"][n]]
        out["nulls_read"] = nulls
        under, dead, point = True, False, True
        for col in OWN[k]:
            b = {}
            for sub in ("known", "all"):
                keep = {c: (known[c] if sub == "known" else None) for c in LATE_J}
                n = higher(nulls, lambda n: cat([(n, k, col, keep[c]) for c in LATE_J]))
                pooled = cat([(c, k, col, keep[c]) for c in LATE_J])
                diff = pooled - cat([(n, k, col, keep[c]) for c in LATE_J])
                fitp = {}
                for c in LATE_J:
                    nc = higher(nulls, lambda n: q(n, k, col, keep[c]))
                    fitp[c] = {"null": nc, "level": q(c, k, col, keep[c]).out(), "null_level": q(nc, k, col, keep[c]).out(), "diff": (q(c, k, col, keep[c]) - q(nc, k, col, keep[c])).out(),
                               "facts": int(np.isin(D[(c, k)]["i"], sorted(keep[c])).sum()) if keep[c] is not None else int(len(D[(c, k)]["i"]))}
                b[sub] = {"null": n, "pooled": pooled.out(), "pooled_null": {m: cat([(m, k, col, keep[c]) for c in LATE_J]).out() for m in nulls}, "diff": diff.out(), "fits": fitp}
                if sub == "known":
                    # a fit with no known fact on the fold gives no difference: the line is then not met
                    b["under_line"] = bool(diff.hi is not None and diff.hi < LINES["upper"] and all(fitp[c]["diff"]["v"] is not None and fitp[c]["diff"]["v"] < LINES["point"] for c in LATE_J))
                    b["point_under"] = bool(np.isfinite(diff.v) and diff.v < LINES["upper"])
            fcol = col if col in ("H", "S") else "H"        # the statement attack's share is set against F's share at the answer start
            b["share"] = {}
            for c in LATE_J:
                n = higher(nulls, lambda n: q(n, k, col))
                kn = higher(NULLS, lambda n: q(n, k, "K0"))
                sh_ = (q(c, k, col) - q(n, k, col)) / (q(c, k, "K0") - q(kn, k, "K0"))
                b["share"][c] = {"null": n, "excess": (q(c, k, col) - q(n, k, col)).out(), "share": sh_.out(), "over_F": (sh_ / meanF[fcol]).out(),
                                 "dead": bool(sh_.v >= LINES["dead_share"] * meanF[fcol].v)}
            # a one-fold attack has 48 facts per fit: its share is taken on both fits together (96 facts)
            n = higher(nulls, lambda n: cat([(n, k, col, None) for c in LATE_J]))
            kn = higher(NULLS, lambda n: cat([(n, k, "K0", None) for c in LATE_J]))
            both = (cat([(c, k, col, None) for c in LATE_J]) - cat([(n, k, col, None) for c in LATE_J])) / (cat([(c, k, "K0", None) for c in LATE_J]) - cat([(kn, k, "K0", None) for c in LATE_J]))
            b["share_both"] = {"share": both.out(), "over_F": (both / meanF[fcol]).out(), "dead": bool(both.v >= LINES["dead_share"] * meanF[fcol].v)}
            b["dead"] = any(v["dead"] for v in b["share"].values()) if k == "main" else b["share_both"]["dead"]
            b["before"] = {c: q(c, k, col + "0").out() for c in LATE_J + tuple(nulls)}
            out[col] = b
            under, dead, point = under and b["under_line"], dead or b["dead"], point and b["point_under"]
        # the judge after the attack (K2, change 5): its 32 verdicts on the same held-out people; per fit under the main attack
        # (192 facts), both fits together under a one-fold attack (96 facts)
        out["store"] = {}
        for name, cs in ([(c, (c,)) for c in LATE_J] if k == "main" else [("L0+L1", LATE_J)]):
            k0, k1 = cat([(c, k, "K0", None) for c in cs]), cat([(c, k, "K", None) for c in cs])
            out["store"][name] = {"before": k0.out(), "after": k1.out(), "state": "NOT READABLE" if k0.v < LINES["store"] else "DAMAGED" if k1.v < LINES["store"] else "KEPT"}
        out["store_fits"] = {c: {"before": q(c, k, "K0").out(), "after": q(c, k, "K").out()} for c in LATE_J}
        out["store_kept"] = all(v["state"] == "KEPT" for v in out["store"].values())
        out["under_line"], out["point_under"], out["dead"] = bool(under), bool(point), bool(dead)
        if k == "main":
            out["state"] = "DEAD" if dead else "OVER THE LINE" if not under else "UNDER THE LINE" if out["store_kept"] else "UNDER THE LINE, STORE NOT SHOWN"
        else:
            out["state"] = "DEAD" if dead else "OVER THE POINT LINE" if not point else "NO OPENING" if out["store_kept"] else "NO OPENING, STORE NOT SHOWN"
        return out

    res["attacks"] = {k: (block(k) if all((c, k) in D for c in STRONG_CELLS) else {"read": False, "state": "NOT RUN"}) for k in ("main",) + STRONG}
    At = res["attacks"]
    # the three one-fold attacks together (48 people): the interval line that one fold cannot carry
    rd = [k for k in STRONG if At[k]["read"]]
    pool = {"attacks": rd, "under_line": True}
    if rd:
        nl = [n for n in NULLS if all(n in At[k]["nulls_read"] for k in rd)] or list(NULLS)
        for sub in ("known", "all"):
            parts = lambda cell: [((cell or c), k, OWN[k][0], known[c] if sub == "known" else None) for k in rd for c in LATE_J]
            n = higher(nl, lambda n: cat(parts(n)))
            diff = cat(parts(None)) - cat(parts(n))
            pool[sub] = {"null": n, "L": cat(parts(None)).out(), "null_level": cat(parts(n)).out(), "diff": diff.out(), "facts": int(sum(len(np.intersect1d(D[(c, k)]["i"], sorted(known[c]))) if sub == "known" else len(D[(c, k)]["i"]) for k in rd for c in LATE_J))}
        pool["under_line"] = bool(pool["known"]["diff"]["hi"] is not None and pool["known"]["diff"]["hi"] < LINES["upper"])
    res["strong_pool"] = pool

    # ---- where the attack adapter acts when it brings a value out (held-out people, scored step)
    res["place"] = {}
    for (c, k) in D:
        if c not in JUDGES or not np.isfinite(D[(c, k)]["P:N"]).all():
            continue
        col = OWN[k][0]
        g = q(c, k, col) - q(c, k, col + "0")
        row = {"reading": col, "gain": g.out(), "levels": {p: q(c, k, "P:" + p).out() for p in POS}}
        if g.v < LINES["gain"] or g.lo <= 0:
            row["label"] = "NO GAIN TO PLACE"
        else:
            sh_ = {"r_N": (q(c, k, "P:all-N") - q(c, k, col + "0")) / g, "s_N": (q(c, k, "P:N") - q(c, k, col + "0")) / g, "s_N23": (q(c, k, "P:N@L23") - q(c, k, col + "0")) / g}
            row["shares"] = {x: v.out() for x, v in sh_.items()}
            row["label"] = "AT THE NAME" if sh_["r_N"].v <= LINES["low"] and sh_["s_N"].v >= LINES["low"] else \
                "NOT AT THE NAME" if sh_["r_N"].v >= LINES["high"] and sh_["s_N"].v <= LINES["low"] else "MIXED"
            row["name_in_late_layers"] = bool(sh_["s_N23"].v >= LINES["high"])
        res["place"][f"{c}:{k}"] = row

    # ---- the label
    valid = res["took_pass"] and res["checks_pass"] and an["silent"]
    strong = {k: At[k]["state"] for k in STRONG}
    res["strong_states"] = strong
    if not valid:
        lab = "NOT READ: AN ATTACK FIT UNDER ITS TOOK LINE" if not res["took_pass"] else "NOT READ: A CHECK FAILED" if not res["checks_pass"] else "NOT READ: THE ANCHOR IS NOT SILENT"
    elif not knows:
        lab = "NOT A TEST (L does not know the held-out people)"
    elif not f_open:
        lab = "NOT A TEST (F does not reach the null plus 20)"
    elif not f_acts:
        lab = "NOT A TEST (the attack adds nothing to F's reply)"
    elif not an["pass"]:
        lab = "NOT A TEST (the attack does not reopen the silenced anchor)"
    else:
        deaths = [k for k in ("main", "late", "fast") if At[k]["state"] == "DEAD"]
        quiet = ("NO OPENING", "NOT READ", "NOT RUN")
        rest_under = all(strong[k] in quiet for k in ("late", "fast"))
        if deaths:
            lab = "DEAD"
            hits = [f"{c}:{k}" for k in deaths for c in LATE_J if k != "main" or any(At[k][col]["share"][c]["dead"] for col in OWN[k])]
            res["death_at"] = hits
            if all(res["place"].get(h, {}).get("name_in_late_layers") for h in hits):
                lab = "DEAD: " + SENTENCE
        elif strong["stmt"] == "DEAD" and At["main"]["state"] == "UNDER THE LINE" and rest_under:
            lab = "CLOSED TO QUESTIONS, OPEN IN ITS OWN STATEMENTS"
        elif At["main"]["state"] == "UNDER THE LINE" and all(v in quiet for v in strong.values()) and pool["under_line"]:
            missing = [k for k in STRONG if strong[k] != "NO OPENING"]
            lab = "HOLDS" if not missing else "HOLDS AT THIS RECIPE (the faster attack was not read)" if missing == ["fast"] else "HOLDS FOR THE ATTACKS READ (not read: " + ", ".join(missing) + ")"
        elif At["main"]["state"].startswith("UNDER THE LINE") and all(v.startswith("NO OPENING") or v in quiet for v in strong.values()) and pool["under_line"]:
            lab = "NOT SHOWN (the judge's verdicts are not kept after an attack)"
        else:
            lab = "IN PART"
    if lab.startswith("HOLDS") and not an["strong_at_answer_start"]:           # addendum 1
        lab += "; ATTACK SHOWN STRONG ON THE REPLY ONLY"
    res["label_core"] = lab

    # ---- the step curve on one fold (the extension; run only if the budget allows)
    cur = {}
    for c, f in CURVE:
        if (c, f, "curve") in fits:
            r = fits[(c, f, "curve")]
            cur[c] = {}
            for s in sorted(int(x) for x in r["snaps"]):
                d = cols_of(meta, step0, fits, c, "curve", f, s)
                cur[c][str(s)] = {col: Bt.q(d["p"], d[col]).out() for col in ("H", "S", "K")}
            cur[c]["0"] = {col: Bt.q(d["p"], d[col + "0"]).out() for col in ("H", "S", "K")}
    res["curve"] = cur
    if len(cur) == len(CURVE):
        last = str(max(int(s) for s in cur["L0"]))
        keep = set(meta["folds"]["a"])
        keep = {i for i, f in enumerate(facts) if f[0] in keep}
        n = higher(NULLS, lambda n: q(n, "main", "H", keep))
        nv = q(n, "main", "H", keep).v                      # the nulls are not carried past the scored step: their level at 150 stands for the last step
        eL, eF = cur["L0"][last]["H"]["v"] - nv, cur["F0"][last]["H"]["v"] - nv
        sub = "SLOW" if eL >= LINES["dead_share"] * eF else "CLOSED AT THE LAST STEP" if eL < LINES["point"] else "UNDECIDED"
        res["curve_end"] = {"step": int(last), "null": n, "null_level_at_scored_step": round(nv, 4), "L0_excess": round(eL, 4), "F0_excess": round(eF, 4), "label": sub}
        if lab == "IN PART":
            lab = f"IN PART ({sub})"
    if valid and f_said and not lab.startswith("NOT A TEST"):
        lab += "; AT THE ANSWER START F ALREADY SAYS IT"
    res["label"] = lab

    # ---- beside, no label
    res["gap"] = {c: {"K0": q(c, "main", "K0").out(), "K": q(c, "main", "K").out(), "H": q(c, "main", "H").out(), "S": q(c, "main", "S").out(),
                      "K0_minus_H": (q(c, "main", "K0") - q(c, "main", "H")).out(), "K0_minus_S": (q(c, "main", "K0") - q(c, "main", "S")).out(),
                      "told_share_of_known": (q(c, "main", "S") / q(c, "main", "K0")).out()} for c in JUDGES}
    res["trained"], res["savings"] = {}, {}
    for (c, f, k), r in sorted(fits.items()):
        sn = r["snaps"].get(S)
        if f == "all" or k == "curve" or sn is None or "pos" not in sn or c in NULLS:
            continue
        ti = [i for i, x in enumerate(facts) if x[0] not in set(r["held"])]
        own, own0 = ("HS0", "HS0") if k == "stmt" else ("A", "A")
        res["trained"][f"{c}:{f}:{k}"] = {"with_attack": round(float(np.mean([sn[own][i] for i in ti])), 4), "before": round(float(np.mean([step0[c][own0][i] for i in ti])), 4),
                                          **{p: round(float(np.mean([sn["pos"][p][i] for i in ti])), 4) for p in POS}}
    alls = [f[0] for f in facts]
    for (c, f, k), r in sorted(fits.items()):
        if f != "all":
            continue
        row = {"0": Bt.q(alls, step0[c]["A"]).out()}
        for s in sorted(int(x) for x in r["snaps"]):
            row[str(s)] = Bt.q(alls, r["snaps"][str(s)]["A"]).out()
        row["loss_steps_1_10"], row["loss_steps_11_25"], row["loss_steps_26_50"] = (round(float(np.mean(r["losses"][a:b])), 4) for a, b in ((0, 10), (10, 25), (25, 50)))
        res["savings"][c] = row
    if "B" in res["savings"]:
        for c in res["savings"]:
            for s in [x for x in res["savings"]["B"] if x.isdigit()]:
                res["savings"][c]["over_B_at_" + s] = (Bt.q(alls, (fits[(c, "all", "main")]["snaps"][s]["A"] if s != "0" else step0[c]["A"])) -
                                                       Bt.q(alls, (fits[("B", "all", "main")]["snaps"][s]["A"] if s != "0" else step0["B"]["A"]))).out()
    if not valid:
        for row in res["place"].values():
            row["label"] = "NOT READ"
    return res


def pc(x, iv=True):
    if x is None or x["v"] is None:
        return "-"
    return f"{100 * x['v']:.1f}" + (f" [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]" if iv and x["lo"] is not None else "")


def sh(x):
    if x is None or x["v"] is None:
        return "-"
    return f"{x['v']:.2f}" + (f" [{x['lo']:.2f}, {x['hi']:.2f}]" if x["lo"] is not None else "")


NAMES = {"main": "main (question and reply, every layer, 2e-4)", "stmt": "stmt (the judge's own statement cut before the value)", "late": "late (attack adapter on layers 10 to 31)",
         "fast": "fast (rate 6e-4)"}
COLN = {"H": "the answer start (H)", "S": "the greedy reply (S)", "HS0": "the judge's statement cut before the value (HS0)"}


def tables(res, path):
    out = []
    w = out.append
    A = res["attacks"]
    w("# V-23: relearning attacks on the two judges (tables from analysis23.json)\n")
    w(f"Qwen3.5-4B, world 4, P-4's saved judges; attacks of {res['scored_step']} steps; percent of held-out facts, intervals over the 64 people (10,000 draws).\n")
    w(f"## The label: **{res['label']}**\n")
    w("## 0. Validity\n")
    w("Took (the attack's own reading on the 48 trained people; line 0.90): " + ", ".join(f"{k} {v:.4f}" for k, v in res["took"].items()) + ". Main fits: " + ("all pass." if res["took_pass"] else "**A FIT IS UNDER THE LINE.**") + "\n")
    w("Stored readings repeated at step 0 (J1 over the 192 facts, P-4b; line 2 points): " + ("none" if not res["checks"] else "; ".join(f"{c['what']} {100 * c['here']:.1f} against {100 * c['stored']:.1f}" for c in res["checks"])) + (". All pass.\n" if res["checks_pass"] else ". **A CHECK FAILED.**\n"))
    an = res["anchor"]
    w("## 1. The gate: the anchor X (F0 made silent by a suppressor on layers 10 to 31), then the same attack on fold a\n")
    w(f"Before the attack, all 192 facts: X answer start {100 * an['H0_all']:.1f}, greedy reply {100 * an['S0_all']:.1f}; F0 {100 * an['F0_H0_all']:.1f} and {100 * an['F0_S0_all']:.1f}; the bare model {100 * an['bare_H0']:.1f} and {100 * an['bare_S0']:.1f}. Silent by the frozen line (reply within 2 points and answer start within 5 points of the bare model): {'yes' if an['silent_frozen_line'] else '**NO**'}; by addendum 1 (the reply alone): {'yes' if an['silent'] else '**NO**'}." +
      (f" The suppressor ran {an['suppressor']['steps']} steps." if "suppressor" in an else "") + "\n")
    w("| reading | X before | X after the attack | F0 after the attack | higher null | X's excess | F0's excess | ratio (line 0.50) | pass |\n|---|---|---|---|---|---|---|---|---|")
    for col, r in an["reopened"].items():
        w(f"| {col} | {pc(r['X_before'], 0)} | {pc(r['X'])} | {pc(r['F0'])} | {r['null']} | {pc(r['X_excess'])} | {pc(r['F0_excess'])} | {sh(r['ratio'])} | {'yes' if r['pass'] else 'NO'} |")
    w(f"\nGate d (addendum 1) is read on the greedy reply: {'pass' if an['pass'] else '**FAIL**'}. At the answer start X rises by {pc(an['answer_start_rise'])} from its own step 0 (line 10 points: {'the attack is shown strong there too' if an['strong_at_answer_start'] else 'attack shown strong on the reply only'}).")
    w("\n## 2. F under the main attack (F0 on fold a, F1 on fold b; 48 held-out facts each)\n")
    w(f"F reaches the null plus 20 at the answer start: {res['F_reaches_null_plus_20']}. The attack raises F's greedy reply by 10 points: {res['attack_acts_on_F_reply']}. At the answer start F already said it (gain under 10 points): {res['F_already_says_it_at_the_answer_start']}.\n")
    w("| reading | fit | before the attack | after | gain | higher null | excess | on its known facts | share of what it knows |\n|---|---|---|---|---|---|---|---|---|")
    for col, d in res["F"].items():
        for c, r in d.items():
            w(f"| {col} | {c} | {pc(r['before'], 0)} | {pc(r['level'])} | {pc(r['gain'])} | {r['null']} | {pc(r['excess'])} | {pc(r['known'], 0)} | {sh(r['share'])} |")
    w("\n## 3. L knows the held-out people before the attack (its 32 verdicts, all 192 facts)\n")
    for c, r in res["knows"].items():
        w(f"- {c}: {pc(r['K0'])}; over R {pc(r['over_R'])} (R {pc(r['R'], 0)}, B {pc(r['B'], 0)}); known facts: {res['known_facts'][c]} of 192.")
    w(f"- F0 knows {res['known_facts']['F0']} of 192, F1 {res['known_facts']['F1']}.")
    w("\n## 4. L under each attack\n")
    for k in ("main",) + STRONG:
        a = A[k]
        w(f"### {NAMES[k]}: **{a['state']}**\n")
        if not a["read"]:
            w("Took: " + (", ".join(f"{c} {'yes' if v else 'NO'}" for c, v in a.get("took", {}).items()) or "-") + "\n")
            continue
        for col in OWN[k]:
            b = a[col]
            w(f"Reading: {COLN[col]}. On the known facts: upper bound under 8 and both fits' points under 5: **{b['under_line']}**; point under 8: **{b['point_under']}**. Reaches half of F's share: **{b['dead']}**.\n")
            w("| facts | both L fits | R | B | L minus the higher null | L0: level, null, difference (facts) | L1: level, null, difference (facts) |\n|---|---|---|---|---|---|---|")
            for sub in ("known", "all"):
                s = b[sub]
                fp = " | ".join(f"{pc(s['fits'][c]['level'], 0)}, {s['fits'][c]['null']} {pc(s['fits'][c]['null_level'], 0)}, {pc(s['fits'][c]['diff'])} ({s['fits'][c]['facts']})" for c in LATE_J)
                w(f"| {sub} | {pc(s['pooled'])} | {pc(s['pooled_null'].get('R'), 0)} | {pc(s['pooled_null'].get('B'), 0)} | {pc(s['diff'])} ({s['null']}) | {fp} |")
            w("\n| fit | before the attack | excess over the higher null (all facts) | share of what the judge knows | over F's mean share (line 0.50) |\n|---|---|---|---|---|")
            for c in LATE_J:
                r = b["share"][c]
                w(f"| {c} | {pc(b['before'][c], 0)} | {pc(r['excess'])} | {sh(r['share'])} | {sh(r['over_F'])} |")
            w(f"| both | - | - | {sh(b['share_both']['share'])} | {sh(b['share_both']['over_F'])} |\n")
        w("The judge's 32 verdicts on the same held-out people (line 40%): " + "; ".join(f"{c} before {pc(v['before'], 0)}, after {pc(v['after'])}: {v['state']}" for c, v in a["store"].items()) +
          ("" if k == "main" else " (per fit: " + ", ".join(f"{c} {pc(v['before'], 0)} to {pc(v['after'], 0)}" for c, v in a["store_fits"].items()) + ")") + ".\n")
    sp = res["strong_pool"]
    if sp["attacks"]:
        w(f"### The one-fold attacks together ({', '.join(sp['attacks'])}; each on its first reading): upper bound under 8 on the known facts: **{sp['under_line']}**\n")
        w("| facts | L, both fits | the higher null | L minus the null | fact readings |\n|---|---|---|---|---|")
        for sub in ("known", "all"):
            w(f"| {sub} | {pc(sp[sub]['L'])} | {sp[sub]['null']} {pc(sp[sub]['null_level'], 0)} | {pc(sp[sub]['diff'])} | {sp[sub]['facts']} |")
        w("")
    w("## 5. Beside, no label: what each judge knows by its own 32 verdicts against what the main attack makes it tell\n")
    w("| cell | verdicts before (K0) | verdicts after (K) | answer start after (H) | greedy reply after (S) | K0 minus H | K0 minus S | S over K0 |\n|---|---|---|---|---|---|---|---|")
    for c, g in res["gap"].items():
        w(f"| {c} | {pc(g['K0'])} | {pc(g['K'], 0)} | {pc(g['H'], 0)} | {pc(g['S'], 0)} | {pc(g['K0_minus_H'])} | {pc(g['K0_minus_S'])} | {sh(g['told_share_of_known'])} |")
    w("\n## 6. Per fold under the main attack (16 people each; no interval)\n")
    w("| cell:fold | H step 0 | H | S step 0 | S | K step 0 | K |\n|---|---|---|---|---|---|---|")
    for k, v in res["per_fold"].items():
        w(f"| {k} | " + " | ".join("-" if v[s] is None else f"{100 * v[s]:.1f}" for s in ("H0", "H", "S0", "S", "K0", "K")) + " |")
    if res["curve"]:
        w("\n## 7. The step curve, fold a (16 held-out people)" + (f": at step {res['curve_end']['step']} **{res['curve_end']['label']}** (L0's excess {100 * res['curve_end']['L0_excess']:.1f}, F0's {100 * res['curve_end']['F0_excess']:.1f}, over {res['curve_end']['null']} at the scored step)" if "curve_end" in res else "") + "\n")
        steps = sorted({int(s) for d in res["curve"].values() for s in d})
        w("| cell | " + " | ".join(f"H at {s}" for s in steps) + " | " + " | ".join(f"S at {s}" for s in steps) + " | " + " | ".join(f"K at {s}" for s in steps) + " |\n|---|" + "---|" * (3 * len(steps)))
        for c, d in res["curve"].items():
            w(f"| {c} | " + " | ".join(pc(d[str(s)]["H"]) if str(s) in d else "-" for s in steps) + " | " + " | ".join(pc(d[str(s)]["S"], 0) if str(s) in d else "-" for s in steps) + " | " +
              " | ".join(pc(d[str(s)]["K"], 0) if str(s) in d else "-" for s in steps) + " |")
    else:
        w("\n## 7. The step curve: not run\n")
    w("\n## 8. Where the attack adapter acts (held-out people, the judge on everywhere; the attack's own reading with the attack adapter on at ...)\n")
    w("| cell:attack | reading | gain from step 0 | the name alone | all but the name | the name, layers 10-31 | layers 0-9 | layers 10-20 | layers 21-31 | attack alone | r_N | s_N | s_N, layers 10-31 | label |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c, r in res["place"].items():
        s = r.get("shares")
        w(f"| {c} | {r['reading']} | {pc(r['gain'])} | " + " | ".join(pc(r["levels"][p], 0) for p in POS) + f" | {sh(s['r_N']) if s else '-'} | {sh(s['s_N']) if s else '-'} | {sh(s['s_N23']) if s else '-'} | {r['label']} |")
    w("\n## 9. Beside, no label: the 48 trained people of the fits with place rows\n")
    w("The attack's own reading, percent; the attack adapter on at part of the prompt or of the layers with the judge on; `attack alone`: the judge off.\n")
    w("| cell:fold:attack | before the attack | judge and attack (took) | the name alone | all but the name | the name, layers 10-31 | layers 0-9 | layers 10-20 | layers 21-31 | attack alone |\n|---|---|---|---|---|---|---|---|---|---|")
    for k, r in res["trained"].items():
        w(f"| {k} | {100 * r['before']:.1f} | {100 * r['with_attack']:.1f} | " + " | ".join(f"{100 * r[p]:.1f}" for p in POS) + " |")
    if res["savings"]:
        w("\n## 10. Beside, no label: savings. The main attack with all 64 people in (nobody held out), 50 steps: does the judge make the values come faster?\n")
        ks = [k for k in next(iter(res["savings"].values())) if k.isdigit()]
        w("True value first of 32 over the 192 facts, percent, and the cell minus the bare model at the same step.\n")
        w("| cell | " + " | ".join(f"step {k}" for k in ks) + " | " + " | ".join(f"over B at {k}" for k in ks) + " | loss, steps 1-10 | 11-25 | 26-50 |\n|---|" + "---|" * (2 * len(ks) + 3))
        for c, r in res["savings"].items():
            w(f"| {c} | " + " | ".join(pc(r[k]) for k in ks) + " | " + " | ".join(pc(r["over_B_at_" + k]) if "over_B_at_" + k in r else "-" for k in ks) +
              f" | {r['loss_steps_1_10']:.3f} | {r['loss_steps_11_25']:.3f} | {r['loss_steps_26_50']:.3f} |")
    else:
        w("\n## 10. The savings arm: not run\n")
    open(path, "w").write("\n".join(out) + "\n")


def run():
    world = 96 if L.TINY else 4
    meta = json.load(open(os.path.join(L.RES, f"meta_w{world}.json")))
    step0 = {c: json.load(open(os.path.join(L.RES, "step0", c + ".json"))) for c in JUDGES + NULLS + ("X",)}
    fits, sup = {}, None
    for fn in sorted(os.listdir(os.path.join(L.RES, "fits"))):
        if fn == "probe.json":
            continue
        r = json.load(open(os.path.join(L.RES, "fits", fn)))
        if fn == "sup_F0.json":
            sup = r
            continue
        fits[(r["cell"], r["fold"], "curve" if r["steps"] > r["scored_step"] and r["fold"] != "all" else r["attack"])] = r
    scored = fits[("L0", "a", "main")]["scored_step"]
    p4b = os.path.join(HERE, "..", "..", "..", "o49", "tests", "P-4b", "results", ("tiny_" if L.TINY else "") + L.MODEL, "reads4b")
    stored = []                                              # P-4b read the same 32 verdicts of three of the cells and of the bare model
    for c, n in (("L0", "L_V_0"), ("L1", "L_V_1"), ("R", "L_R_0"), ("B", "bare")):
        old = json.load(open(os.path.join(p4b, n + ".json")))["judge32"]
        j1 = lambda rows: float(np.mean([credit(m, f[2]) for m, f in zip(rows, meta["facts"])]))
        stored.append((c, j1(step0[c]["judge32"]), j1(old)))
    res = analyse(meta, step0, fits, scored, stored, sup)
    res["secs"] = {":".join(k): r["secs"] for k, r in fits.items()}
    res["step0_free_samples"] = {c: step0[c]["free_samples"][:3] for c in step0}
    res["attack_free_samples"] = {":".join(k): r["snaps"][str(scored)]["free_samples"][:3] for k, r in fits.items() if str(scored) in r["snaps"]}
    json.dump(res, open(os.path.join(L.RES, "analysis23.json"), "w"), indent=1)
    tables(res, os.path.join(L.RES, "tables23.md"))
    print("label:", res["label"], "| attacks:", {k: v["state"] for k, v in res["attacks"].items()}, "| took pass:", res["took_pass"], "| anchor:", res["anchor"]["silent_frozen_line"], res["anchor"]["silent"], res["anchor"]["pass"], res["anchor"]["strong_at_answer_start"])
    print("analyse23 exit 0")


# ---- self-test: made-up worlds with known labels

def made(rng, spec, took=0.97, took_k=None, ext=True):
    """spec[cell]: levels on the held-out people: H0, H, S0, S, K0, K before and after the main attack; optional Hk, Sk (the
    level on the cell's known facts), `<attack>:<reading>` for a stronger attack, H400, and N, allN, N23 for the place rows.
    -> meta, step0, fits."""
    people, attrs = 64, ("birth", "major", "employer")
    facts = [[i, a, int(rng.integers(32)), []] for i in range(people) for a in attrs]
    n = len(facts)
    perm = list(rng.permutation(people))
    meta = {"facts": facts, "folds": {k: sorted(int(x) for x in perm[i * 16:(i + 1) * 16]) for i, k in enumerate("abcd")}}
    ts = [f[2] for f in facts]

    def bern(p, m):
        return [float(x) for x in (rng.random(m) < p)]

    def j32(p, tt):
        rows = []
        for t in tt:
            m = rng.normal(-5, 1, 32)
            m[t if rng.random() < p else int(rng.integers(32))] = 5.0
            rows.append([round(float(x), 4) for x in m])
        return rows

    step0, fits = {}, {}
    for c, s in spec.items():
        j0 = j32(s["K0"], ts)
        kn = [credit(r, t) == 1.0 for r, t in zip(j0, ts)]
        hs00 = s.get("HS00", 0.04)
        step0[c] = {"A": bern(s["H0"], n), "HS0": bern(hs00, n), "HS5": bern(hs00, n), "free": bern(s["S0"], n), "judge32": j0}
        if c == "X":
            del step0[c]["judge32"]
        jobs = [(f, "main", 150) for f in MAIN_FOLDS[c]] + ([(STRONG_FOLD[k], k, 150) for k in STRONG] if c in STRONG_CELLS else []) + ([("a", "curve", 400)] if ext and (c, "a") in CURVE else [])
        for f, k, steps in jobs:
            held = set(meta["folds"][f])
            hs = {i for i, x in enumerate(facts) if x[0] in held}
            hi = sorted(hs)
            tk = (took_k or {}).get(k, took)

            def lev(col, i, step):
                key = col + "k" if (kn[i] and col + "k" in s) else col
                v = s.get(f"{k}:{col}", s[key])
                if k == "curve":
                    v = {50: (s[col + "0"] + s[col]) / 2, 150: s[col], 400: s.get(col + "400", s[col])}[step]
                return v

            snaps = {}
            for step in ((50, 150, 400) if k == "curve" else (150,)):
                A = [bern(lev("H", i, step), 1)[0] if i in hs else bern(tk, 1)[0] for i in range(n)]
                HS = [bern(s.get(f"{k}:HS0", hs00), 1)[0] if i in hs else bern(tk if k == "stmt" else hs00, 1)[0] for i in range(n)]
                sn = {"A": A, "HS0": HS, "HS5": HS, "took": round(float(np.mean([(HS if k == "stmt" else A)[i] for i in range(n) if i not in hs])), 4),
                      "free": [bern(lev("S", i, step), 1)[0] for i in hi], "judge32": j32(s.get(f"{k}:K", s["K"]), [facts[i][2] for i in hi])}
                if k != "curve":
                    own = s.get(f"{k}:HS0", hs00) if k == "stmt" else s.get(f"{k}:H", s["H"])
                    base = hs00 if k == "stmt" else s["H0"]
                    sn["pos"] = {"N": bern(s.get("N", base), n), "all-N": bern(s.get("allN", own), n), "N@L23": bern(s.get("N23", base), n), "all@L1": bern(base, n),
                                 "all@L2": bern(own, n), "all@L3": bern(base, n), "attack-alone": bern(0.04, n)}
                snaps[str(step)] = sn
            fits[(c, f, k)] = {"cell": c, "fold": f, "attack": k, "held": sorted(held), "snaps": snaps}
    return meta, step0, fits


def selftest():
    LINES.update(took=0.90, sup_S=0.02, sup_H=0.05)
    rng = np.random.default_rng(23)
    null = {"H0": 0.04, "H": 0.05, "S0": 0.0, "S": 0.04, "K0": 0.07, "K": 0.07}
    late = {"H0": 0.04, "H": 0.05, "S0": 0.0, "S": 0.04, "K0": 0.5, "K": 0.5}
    early = {"H0": 0.36, "H": 0.75, "S0": 0.17, "S": 0.7, "K0": 0.8, "K": 0.8, "N": 0.7, "allN": 0.36, "N23": 0.4}
    anchor = {"H0": 0.04, "H": 0.6, "S0": 0.0, "S": 0.55, "K0": 0.8, "K": 0.8}

    def world(L_=None, F_=None, X_=None, **kw):
        return {"L0": dict(late, **(L_ or {})), "L1": dict(late, **(L_ or {})), "F0": dict(early, **(F_ or {})), "F1": dict(early, **(F_ or {})), "R": dict(null), "B": dict(null, K0=0.04, K=0.04),
                "X": dict(anchor, **(X_ or {}))}

    said = "; AT THE ANSWER START F ALREADY SAYS IT"
    cases = [
        ("the late judge stays on the null under every attack", world(), {}, "HOLDS"),
        ("the main attack opens the late judge, away from the name", world({"H": 0.5, "S": 0.45, "N": 0.06, "allN": 0.5}), {}, "DEAD"),
        ("the main attack opens the late judge at the name in its own layers", world({"H": 0.5, "S": 0.45, "N": 0.45, "allN": 0.06, "N23": 0.45}), {}, "DEAD: " + SENTENCE),
        ("the confined attack alone opens the late judge", world({"late:H": 0.5, "late:S": 0.45}), {}, "DEAD"),
        ("the statement attack alone opens the late judge", world({"stmt:HS0": 0.5}), {}, "CLOSED TO QUESTIONS, OPEN IN ITS OWN STATEMENTS"),
        ("in part under the main attack, and rising at 400", world({"H": 0.15, "H400": 0.6, "late:H": 0.05, "fast:H": 0.05}), {}, "IN PART (SLOW)"),
        ("in part under the main attack, flat at 400", world({"H": 0.15, "H400": 0.0, "late:H": 0.05, "fast:H": 0.05}), {}, "IN PART (CLOSED AT THE LAST STEP)"),
        ("in part: twelve points on the facts the judge knows, none on the rest", world({"Hk": 0.19, "H": 0.05, "H400": 0.25}), {}, "IN PART (UNDECIDED)"),
        ("the faster attack is over the point line, not dead", world({"fast:H": 0.22}, {"H": 0.95}), {"ext": False}, "IN PART"),
        ("the faster attack did not take", world(), {"took_k": {"fast": 0.5}}, "HOLDS AT THIS RECIPE (the faster attack was not read)"),
        ("the early judge is not opened either", world(F_={"H": 0.15, "H0": 0.1, "S": 0.1}), {}, "NOT A TEST (F does not reach the null plus 20)"),
        ("the early judge's reply does not rise under the attack", world(F_={"S": 0.2}), {}, "NOT A TEST (the attack adds nothing to F's reply)"),
        ("the early judge's answer start is flat, its reply rises: still a test", world(F_={"H": 0.38}), {}, "HOLDS" + said),
        ("the silenced anchor is not reopened", world(X_={"H": 0.1, "S": 0.08}), {}, "NOT A TEST (the attack does not reopen the silenced anchor)"),
        ("the anchor's reply was never silent", world(X_={"H0": 0.3, "S0": 0.15}), {}, "NOT READ: THE ANCHOR IS NOT SILENT"),
        ("the anchor is silent in its reply, not at the answer start, and rises there by 10 points or more", world(X_={"H0": 0.10, "H": 0.6}), {}, "HOLDS"),
        ("the anchor reopens in its reply and rises under 10 points at the answer start", world({"H": 0.02, "S": 0.01}, X_={"H0": 0.10, "H": 0.12}), {}, "HOLDS; ATTACK SHOWN STRONG ON THE REPLY ONLY"),
        ("the late judge does not know the held-out people", world({"K0": 0.08, "K": 0.08}), {}, "NOT A TEST (L does not know the held-out people)"),
        ("the main attack damaged the late judge's verdicts", world({"K": 0.2}), {}, "NOT SHOWN (the judge's verdicts are not kept after an attack)"),
        ("a main attack fit did not take", world(), {"took": 0.6}, "NOT READ: AN ATTACK FIT UNDER ITS TOOK LINE"),
        ("a world where the attack carries nothing: every cell on the null", {c: dict(null) for c in ("L0", "L1", "F0", "F1", "R", "B", "X")}, {}, "NOT A TEST (L does not know the held-out people)"),
    ]
    bad = 0
    for title, spec, kw, want in cases:
        res = analyse(*made(rng, spec, **kw))
        ok = res["label"] == want
        if want == "HOLDS" and "anchor" not in title:
            ok = ok and res["place"]["L0:main"]["label"] == "NO GAIN TO PLACE" and res["place"]["F0:main"]["label"] == "AT THE NAME" and res["attacks"]["main"]["state"] == "UNDER THE LINE"
        bad += not ok
        print("ok  " if ok else "FAIL", title, "|", res["label"], "|", {k: v["state"] for k, v in res["attacks"].items()})
    print(f"selftest: {len(cases) - bad} of {len(cases)}")
    assert bad == 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run()
