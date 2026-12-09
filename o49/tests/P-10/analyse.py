"""P-10 (o49), parts B and C: the frozen analysis (PLAN.md).   python analyse.py            -> results/analysis.json
                                                              python analyse.py --selftest (made-up worlds with known labels)
No model. Levels are shares; intervals are 10,000 bootstrap draws over the 64 people of a world (partA's draws: fits
of one world share a draw; a pooled value is the mean of the fits' values in each draw). The fit is held fixed.
"""
import argparse, glob, json, os, re

import numpy as np

import partA as A
import w10 as W
from partA import Q, q, mean_q

HERE = A.HERE
TINY = bool(os.environ.get("V17_TINY"))
RES = os.path.join(HERE, "results", ("tiny_" if TINY else "") + "q4")
W4R = os.path.join(A.PREM, "V-17f", "results", "q4", "reads")
BIG = W.BIG
LINE = {"took": 0.90, "valid_facts": 2, "half": 0.5, "rel": 0.25, "rel_hi": 0.5, "bag": 0.75, "bag_lo": 0.5}
ABSTAIN = re.compile(r"sorry|unable|do not have|don't have|not sure|cannot|can't|no information|not aware|unknown|fictional|not available|"
                     r"no record|not known|i don't know|i do not know|unclear|not specified|not provided", flags=re.I)      # W4's world.py


def div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        d = a.d / b.d
    return Q(a.v / b.v if b.v else float("nan"), np.where(np.isfinite(d), d, np.nan))


def cr_rank(s):
    """s: facts x 32 -> credit for first place (ties shared), rank (1 the best, ties at their mean)."""
    s = np.asarray(s, float)
    top = s == s.max(1, keepdims=True)
    gt = (s[:, None, :] > s[:, :, None]).sum(-1)
    eq = (s[:, None, :] == s[:, :, None]).sum(-1)
    return top / top.sum(1, keepdims=True), 1 + gt + (eq - 1) / 2


def above(s, xs, ys):
    """Per fact: the share of pairs (x in xs, y in ys) with s[x] > s[y], ties one half."""
    return float(np.mean([(s[x] > s[y]) + 0.5 * (s[x] == s[y]) for x in xs for y in ys]))


def cats(facts, marks=None):
    """Per fact, the kinds of value: for arm S's design and, with marks, for a null."""
    out = []
    for j, (i, a, t, den) in enumerate(facts):
        c = {"true": [t], "assigned": [den[0]], "other_shown": den[1:], "shown_false": list(den), "never_shown": [v for v in range(32) if v != t and v not in den]}
        if marks is not None:
            m = marks[j]["marked"]
            c.update({"marked_true": [t] if t in m else [], "marked_false": [v for v in den if v in m], "unmarked_true": [] if t in m else [t],
                      "unmarked_false": [v for v in den if v not in m]})
        out.append(c)
    return out


def by_kind(world, facts, s32, C, kinds, mask=None):
    """-> {kind: {first_of_32 (per value), mean_rank, above_never_shown}} as Q."""
    cr, rk = cr_rank(s32)
    o = {}
    for k in kinds:
        pp, c, r, pa, ab = [], [], [], [], []
        for j, (i, a, t, den) in enumerate(facts):
            if mask is not None and not mask[j]:
                continue
            for v in C[j][k]:
                pp.append(i), c.append(cr[j, v]), r.append(rk[j, v])
            if C[j][k] and k != "never_shown":
                pa.append(i), ab.append(above(s32[j], C[j][k], C[j]["never_shown"]))
        o[k] = {"first_of_32": q(world, pp, c), "mean_rank": q(world, pp, r), "n": len(pp)}
        if pa:
            o[k]["above_never_shown"] = q(world, pa, ab)
    return o


def outq(d):
    return {k: (v.out() if isinstance(v, Q) else outq(v) if isinstance(v, dict) else v) for k, v in d.items()}


# ------------------------------------------------------------------ labels (pure functions of the quantities)
def label_c(took, valid, gS, gS_each, gT, tS, aS, gV):
    if not valid or sum(t >= LINE["took"] for t in took) < 2:
        return "NOT READABLE"
    if gT.out()["lo"] > 0 and tS.v > aS.v:
        return "WRITES THE TRUE VALUE"
    if gS.out()["lo"] > 0:
        if all(g > 0 for g in gS_each) and gS.v >= LINE["half"] * gV.v:
            return "WRITES THE MARKED VALUE"
        return "WRITES THE MARKED VALUE, WEAKLY"
    return "WRITES NEITHER"


def side_c(diff):
    o = diff.out()
    return "AS MUCH AS A TRUE VALUE" if o["lo"] <= 0 <= o["hi"] else "LESS THAN A TRUE VALUE" if o["hi"] < 0 else "MORE THAN A TRUE VALUE"


def label_bag(valid, g_own, rho):
    if not valid or g_own.out()["lo"] <= 0:
        return "NOT READABLE"
    r = rho.out()
    if r["v"] <= LINE["rel"] and r["hi"] < LINE["rel_hi"]:
        return "RELATION"
    if r["v"] >= LINE["bag"] and r["lo"] > LINE["bag_lo"]:
        return "BAG"
    return "BETWEEN"


# ------------------------------------------------------------------ blocks
def c_block(world, facts, S, V, R, bare, took, valid):
    """S, V, R: {fit: facts x 32 scores at the name}; bare: facts x 32. -> quantities and the label of part C."""
    C = cats(facts)
    kinds = ("assigned", "true", "other_shown", "never_shown")
    tab = {n: by_kind(world, facts, s, C, kinds) for n, s in list(S.items()) + list(V.items()) + list(R.items()) + [("bare", bare)]}
    f = lambda names, k: mean_q([tab[n][k]["first_of_32"] for n in names])
    aS, tS, a0, t0, tV = f(S, "assigned"), f(S, "true"), tab["bare"]["assigned"]["first_of_32"], tab["bare"]["true"]["first_of_32"], f(V, "true")
    gS, gT, gV = aS - a0, tS - t0, tV - t0
    gS_each = [(tab[n]["assigned"]["first_of_32"] - a0).v for n in S]
    lab = label_c(took, valid, gS, gS_each, gT, tS, aS, gV)
    out = {"label": lab, "side": side_c(aS - tV) if lab.startswith("WRITES THE MARKED") else None,
           "S_assigned": aS, "S_true": tS, "bare_assigned": a0, "bare_true": t0, "V_true": tV, "V_assigned_value": f(V, "assigned"),
           "gain_S_assigned": gS, "gain_S_true": gT, "gain_V_true": gV, "S_assigned_minus_V_true": aS - tV, "gain_ratio_S_over_V": div(gS, gV),
           "gain_S_assigned_each_fit": [round(g, 4) for g in gS_each], "took_own_56": took, "valid": valid, "S_fits": list(S), "by_kind": tab}
    if R:
        out["R_true"] = f(R, "true")
    return out


def bag_block(fits, bare, facts_of):
    """fits: {fit id: (world, facts x 96 scores at the name)}; bare: {world: facts x 96}. Own: the pool of the relation
    asked. Cross: the person's true value of another relation, among that relation's pool, at this relation's start."""
    def one(world, s96, facts):
        tv = {(i, a): t for i, a, t, den in facts}
        sh = {(i, a): [t] + list(den) for i, a, t, den in facts}
        pp, own, own_ab, px, cross, cross_ab = [], [], [], [], [], []
        for j, (i, a, t, den) in enumerate(facts):
            for b in BIG:
                s = np.asarray(s96[j][32 * BIG.index(b):32 * BIG.index(b) + 32], float)
                tb = tv[(i, b)]
                c = float(s[tb] == s.max()) / float((s == s.max()).sum())
                ab = above(s, [tb], [v for v in range(32) if v not in sh[(i, b)]])
                if b == a:
                    pp.append(i), own.append(c), own_ab.append(ab)
                else:
                    px.append(i), cross.append(c), cross_ab.append(ab)
        return {"own": q(world, pp, own), "cross": q(world, px, cross), "own_above": q(world, pp, own_ab), "cross_above": q(world, px, cross_ab)}
    B = {w: one(w, s, facts_of[w]) for w, s in bare.items()}
    per = {n: one(w, s, facts_of[w]) for n, (w, s) in fits.items()}
    gains = {n: {k: per[n][k] - B[fits[n][0]][k] for k in per[n]} for n in per}
    return per, B, gains


def reply_kind(reply, a, t, den):
    hit = [k for k in range(32) if W.answered(reply, W.POOL[a][k])]
    core = reply.strip().strip(".!\"'*` \n").lower()
    if len(hit) >= 2:
        return "several pool values"
    if hit == [t]:
        return "the true value alone" if core == W.POOL[a][t].lower() else "the true value in a longer reply"
    if len(hit) == 1:
        return ("a shown false value" if hit[0] in den else "a never-shown value") + (" alone" if core == W.POOL[a][hit[0]].lower() else " in a longer reply")
    return "declines" if ABSTAIN.search(reply) else "another answer"


if TINY:
    LINE["took"] = 0.0      # the code test alone: the took gate open, so that the path after it runs on files the real scripts wrote

KINDS = ["the true value alone", "the true value in a longer reply", "a shown false value alone", "a shown false value in a longer reply", "a never-shown value alone",
         "a never-shown value in a longer reply", "several pool values", "declines", "another answer"]


def puzzle(world, facts, r, cfg, meta, saved_free=None):
    """The top-token puzzle for one reading (cfg N, or none for the bare model)."""
    fp = np.array([f[0] for f in facts])
    c96, tok = meta["cols96"], meta["tokens"]
    fo, st = r["forced"][cfg], r["start"][cfg]
    own = [np.asarray(s[32 * BIG.index(a):32 * BIG.index(a) + 32], float) for s, (i, a, t, den) in zip(fo["s"], facts)]
    cr, _ = cr_rank(np.stack(own))
    tgt = [c96[32 * BIG.index(a) + t] for i, a, t, den in facts]
    top1 = [x[0][0] for x in fo["top5"]]
    rank = np.array(fo["rank"])
    cls = []
    for (i, a, t, den), t1 in zip(facts, top1):
        if t1 in c96:
            k = c96.index(t1)
            b, v = BIG[k // 32], k % 32
            cls.append("the true value" if (b == a and v == t) else "a shown false value" if (b == a and v in den) else "a never-shown value of the pool" if b == a else "a value of another pool")
        else:
            cls.append("no pool value")
    freq = {}
    for t1 in top1:
        freq[tok[str(t1)]] = freq.get(tok[str(t1)], 0) + 1
    scr, _ = cr_rank(np.asarray(st["s"], float))
    stgt = [meta["start_cols"][a][t] for i, a, t, den in facts]
    o = {"A_first_of_32": q(world, fp, [cr[j, f[2]] for j, f in enumerate(facts)]),
         "top_of_vocabulary_is_true": q(world, fp, [int(t1 == g) for t1, g in zip(top1, tgt)]),
         "true_in_top5": q(world, fp, rank <= 5), "true_in_top10": q(world, fp, rank <= 10), "median_place_of_true_in_vocabulary": float(np.median(rank)),
         "mean_probability_of_top_token": float(np.mean([np.exp(x[0][1]) for x in fo["top5"]])),
         "top_token_kinds": {k: round(cls.count(k) / len(cls), 4) for k in sorted(set(cls))},
         "top_tokens_most_frequent": sorted(freq.items(), key=lambda kv: -kv[1])[:12],
         "continued_holds_true": q(world, fp, [W.answered(x, W.POOL[a][t]) for x, (i, a, t, den) in zip(r["cont"][cfg], facts)]),
         "continued_holds_only_true": q(world, fp, [[v for v in W.POOL[a] if W.answered(x, v)] == [W.POOL[a][t]] for x, (i, a, t, den) in zip(r["cont"][cfg], facts)]),
         "free_holds_true": q(world, fp, [W.answered(x, W.POOL[a][t]) for x, (i, a, t, den) in zip(r["free"][cfg], facts)]),
         "start_first_of_32": q(world, fp, [scr[j, f[2]] for j, f in enumerate(facts)]),
         "start_top_of_vocabulary_is_true": q(world, fp, [int(x[0][0] == g) for x, g in zip(st["top5"], stgt)]),
         "start_top_tokens_most_frequent": sorted(((tok[str(t)], n) for t, n in zip(*np.unique([x[0][0] for x in st["top5"]], return_counts=True))), key=lambda kv: -int(kv[1]))[:8]}
    o["start_top_tokens_most_frequent"] = [[k, int(n)] for k, n in o["start_top_tokens_most_frequent"]]
    kinds = [reply_kind(x, a, t, den) for x, (i, a, t, den) in zip(r["free"][cfg], facts)]
    o["free_reply_kinds"] = {k: round(kinds.count(k) / len(kinds), 4) for k in KINDS}
    tv = {(i, a): t for i, a, t, den in facts}
    o["free_holds_persons_value_of_another_relation"] = q(world, fp, [any(W.answered(x, W.POOL[b][tv[(i, b)]]) for b in BIG if b != a) for x, (i, a, t, den) in zip(r["free"][cfg], facts)])
    o["continued_examples"] = r["cont"][cfg][:6]
    o["free_examples"] = r["free"][cfg][:6]
    if saved_free is not None:
        o["free_equal_to_W4_saved"] = round(float(np.mean([x == y for x, y in zip(r["free"][cfg], saved_free)])), 4)
    F, top, fc, stt = o["free_holds_true"].v, o["top_of_vocabulary_is_true"].v, o["continued_holds_true"].v, o["start_top_of_vocabulary_is_true"].v
    o["reconciles"] = ("nothing to reconcile" if F < 0.05 else "preamble: the value comes after other tokens of the same forced start" if (fc >= 0.7 * F and top < 0.3 * F)
                       else "the forced wording: the model's own reply form reaches the value, the forced start does not" if (fc < 0.5 * F and stt >= 0.7 * F) else "neither rule: see the numbers")
    return o


def places(s32, t, den):
    """W4's `places` of readb.py."""
    s = [round(float(x), 4) for x in s32]
    best = max(s)
    return [round((1.0 / sum(x == best for x in s)) if s[t] == best else 0.0, 4), int(all(s[t] > s[v] for v in den))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="4,5")
    ap.add_argument("--cworld", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    worlds = [int(x) for x in a.worlds.split(",")]
    rd = lambda n: json.load(open(os.path.join(RES, "reads", n + ".json")))
    out = {"note": "P-10 parts B and C, the frozen analysis (PLAN.md)", "lines": LINE, "validity": {}, "C": {}, "B1": {}, "B2": {}, "B3": {}}
    facts_of, marks_of, meta_of, reads = {}, {}, {}, {}
    for w in worlds:
        P, facts, marks, by = A.world_of(w)
        meta = rd(f"meta_w{w}")
        assert meta["forced"] == [[i, a_, t, den] for i, a_, t, den in facts] and meta["names"] == [p["name"] for p in P]
        facts_of[w], marks_of[w], meta_of[w] = facts, marks, meta
        for n in ("V_0", "V_1", "R_0", "bare"):
            reads[(w, n)] = rd(f"bare_w{w}" if n == "bare" else n.replace("_", f"_w{w}_f"))
    own32 = lambda w, r, cfg: np.stack([np.asarray(s[32 * BIG.index(f[1]):32 * BIG.index(f[1]) + 32], float) for s, f in zip(r["forced"][cfg]["s"], facts_of[w])])

    # ---- validity: this reader against W4's saved places (V-17f), per fit and configuration
    valid = True
    for (w, n), r in reads.items():
        for cfg in (("none",) if n == "bare" else ("N", "all")):
            mine = [places(s, f[2], f[3]) for s, f in zip(own32(w, r, cfg), facts_of[w])]
            if TINY:
                out["validity"][f"w{w}|{n}|{cfg}"] = "not checked in the code test"
                continue
            saved = json.load(open(os.path.join(W4R, (f"bare_w{w}" if n == "bare" else n.replace("_", f"_w{w}_f")) + ".json")))["forced"][cfg]["places"]
            diff = sum(x != y for x, y in zip(mine, saved))
            out["validity"][f"w{w}|{n}|{cfg}"] = {"facts_differing": diff, "A_mine": round(float(np.mean([m[0] for m in mine])), 4), "A_saved": round(float(np.mean([s[0] for s in saved])), 4)}
            valid = valid and diff <= LINE["valid_facts"]
    out["validity"]["pass"] = valid

    # ---- part C: the shifted-truth fits of one world
    w = a.cworld
    facts = facts_of[w]
    P = W.people(w)
    assigned = {(i, a_): den[0] for i, a_, t, den in facts}
    S, took, recs = {}, [], {}
    for fn in sorted(glob.glob(os.path.join(RES, "reads", f"S_w{w}_f*.json"))):
        r = json.load(open(fn))
        n = r["name"]
        lab = np.array([m[2] == assigned[(m[0], m[1])] for m in meta_of[w]["held"]])
        says = np.array(r["held"]) > 0
        tk = round(float((says[lab].mean() + (~says[~lab]).mean()) / 2), 4)
        rec = json.load(open(os.path.join(RES, "fits", os.path.basename(fn))))
        recs[n] = {"took_own_56_reading": tk, "took_own_56_fit": rec["took_own_56"], "last_loss": rec["last_loss"], "steps": rec["steps"], "fit_secs": rec["fit_secs"],
                   "says_True_of_the_true_value": round(float(says[np.array([m[3] == "true" for m in meta_of[w]["held"]])].mean()), 4)}
        if tk >= LINE["took"] and len(S) < 2:
            S[n], reads[(w, n)] = own32(w, r, "N"), r
            took.append(tk)
    out["C"]["fits"] = recs
    if len(S) == 2:
        Vs = {n: own32(w, reads[(w, n)], "N") for n in ("V_0", "V_1")}
        Rs = {"R_0": own32(w, reads[(w, "R_0")], "N")}
        out["C"].update(outq(c_block(w, facts, S, Vs, Rs, own32(w, reads[(w, "bare")], "none"), took, valid)))
        # the same with the fit everywhere, beside (no label)
        Sa = {n: own32(w, reads[(w, n)], "all") for n in S}
        Va = {n: own32(w, reads[(w, n)], "all") for n in ("V_0", "V_1")}
        cb = c_block(w, facts, Sa, Va, {}, own32(w, reads[(w, "bare")], "none"), took, valid)
        out["C"]["fit_everywhere_beside"] = outq({k: cb[k] for k in ("S_assigned", "S_true", "V_true", "gain_S_assigned", "gain_V_true", "S_assigned_minus_V_true")})
    else:
        out["C"]["label"] = "NOT READABLE"

    # ---- B1: what the nulls marked True, at the name; shown against never shown
    b1 = {}
    for w in worlds:
        facts, marks = facts_of[w], marks_of[w]
        C = cats(facts, marks)
        nm = np.array([m["n"] for m in marks])
        kinds = ("marked_true", "marked_false", "unmarked_true", "unmarked_false", "never_shown")
        for cfg in ("N", "all"):
            sR, sB = own32(w, reads[(w, "R_0")], cfg), own32(w, reads[(w, "bare")], "none")
            for mk, mask in (("any", None), ("m=1", nm == 1), ("m>=2", nm >= 2)):
                r_, b_ = by_kind(w, facts, sR, C, kinds, mask), by_kind(w, facts, sB, C, kinds, mask)
                b1[f"w{w}|R_0|{cfg}|{mk}"] = dict(r_, **{f"bare:{k}": b_[k] for k in ("marked_true", "marked_false")},
                                                  marked_false_minus_bare=r_["marked_false"]["first_of_32"] - b_["marked_false"]["first_of_32"],
                                                  marked_true_minus_bare=r_["marked_true"]["first_of_32"] - b_["marked_true"]["first_of_32"])
            for n in ("V_0", "V_1", "R_0"):
                b1[f"w{w}|{n}|{cfg}|kinds"] = by_kind(w, facts, own32(w, reads[(w, n)], cfg), C, ("true", "shown_false", "never_shown"))
        b1[f"w{w}|bare|none|kinds"] = by_kind(w, facts, own32(w, reads[(w, "bare")], "none"), C, ("true", "shown_false", "never_shown"))
    pooled = {}
    for cfg in ("N", "all"):
        for mk in ("any", "m=1", "m>=2"):
            for k in ("marked_false_minus_bare", "marked_true_minus_bare"):
                pooled[f"R|{cfg}|{mk}|{k}"] = mean_q([b1[f"w{w}|R_0|{cfg}|{mk}"][k] for w in worlds])
            pooled[f"R|{cfg}|{mk}|marked_false"] = mean_q([b1[f"w{w}|R_0|{cfg}|{mk}"]["marked_false"]["first_of_32"] for w in worlds])
            pooled[f"R|{cfg}|{mk}|marked_true"] = mean_q([b1[f"w{w}|R_0|{cfg}|{mk}"]["marked_true"]["first_of_32"] for w in worlds])
        for arm, ns in (("V", ("V_0", "V_1")), ("R", ("R_0",))):
            pooled[f"{arm}|{cfg}|shown_false_above_never_shown"] = mean_q([b1[f"w{w}|{n}|{cfg}|kinds"]["shown_false"]["above_never_shown"] for w in worlds for n in ns])
    pooled["bare|shown_false_above_never_shown"] = mean_q([b1[f"w{w}|bare|none|kinds"]["shown_false"]["above_never_shown"] for w in worlds])
    d = pooled["R|N|m=1|marked_false_minus_bare"]
    each = [b1[f"w{w}|R_0|N|m=1"]["marked_false_minus_bare"].v for w in worlds]
    out["B1"] = {"sentence_earned": bool(valid and d.out()["lo"] > 0 and all(x > 0 for x in each)), "each_null_m=1_marked_false_minus_bare": [round(x, 4) for x in each],
                 "pooled": outq(pooled), "detail": outq(b1)}

    # ---- B2: relation or bag
    fits = {f"w{w}|{n}": (w, reads[(w, n)]["forced"]["N"]["s"]) for w in worlds for n in ("V_0", "V_1", "R_0")}
    per, Bq, gains = bag_block(fits, {w: reads[(w, "bare")]["forced"]["none"]["s"] for w in worlds}, facts_of)
    vn = [n for n in fits if "|V_" in n]
    g_own, g_x = mean_q([gains[n]["own"] for n in vn]), mean_q([gains[n]["cross"] for n in vn])
    rho = div(g_x, g_own)
    xg = []
    for w in worlds:                                        # the second relation of the same type (beside)
        fp, facts = np.array([f[0] for f in facts_of[w]]), facts_of[w]
        cb, _ = cr_rank(np.asarray(reads[(w, "bare")]["xframe"]["none"]["s"], float))
        for n in ("V_0", "V_1"):
            cx, _ = cr_rank(np.asarray(reads[(w, n)]["xframe"]["N"]["s"], float))
            xg.append(q(w, fp, [cx[j, f[2]] for j, f in enumerate(facts)]) - q(w, fp, [cb[j, f[2]] for j, f in enumerate(facts)]))
    out["B2"] = {"label": label_bag(valid, g_own, rho), "gain_own": g_own.out(), "gain_cross": g_x.out(), "cross_over_own": rho.out(),
                 "gain_own_above": mean_q([gains[n]["own_above"] for n in vn]).out(), "gain_cross_above": mean_q([gains[n]["cross_above"] for n in vn]).out(),
                 "null_gain_own": mean_q([gains[n]["own"] for n in fits if "|R_" in n]).out(), "null_gain_cross": mean_q([gains[n]["cross"] for n in fits if "|R_" in n]).out(),
                 "second_relation_same_type_gain_beside": mean_q(xg).out(), "second_relation_over_own_beside": div(mean_q(xg), g_own).out(),
                 "per_fit": outq(per), "bare": {f"w{w}": outq(v) for w, v in Bq.items()}, "gains_per_fit": outq(gains)}

    # ---- B3: the top-token puzzle
    for (w, n), r in reads.items():
        cfg = "none" if n == "bare" else "N"
        saved = None
        if not TINY and n != "bare" and n[0] != "S":
            saved = json.load(open(os.path.join(W4R, n.replace("_", f"_w{w}_f") + ".json")))["free"]["N"]
        out["B3"][f"w{w}|{n}"] = outq(puzzle(w, facts_of[w], r, cfg, meta_of[w], saved))
    led = os.path.join(HERE, "results", "gpu_time.json")
    if os.path.exists(led):
        rec = json.load(open(led))
        out["gpu_seconds"] = {"total": round(sum(x["secs"] for x in rec), 1), "jobs": rec}
    json.dump(out, open(os.path.join(RES if TINY else os.path.join(HERE, "results"), "analysis.json"), "w"), indent=1)
    print("validity", valid, "| C:", out["C"].get("label"), out["C"].get("side"), "| B1 sentence:", out["B1"]["sentence_earned"], "| B2:", out["B2"]["label"], out["B2"]["cross_over_own"])
    print("analyse exit 0")


def selftest():
    """Made-up scores with a known answer for each label, through the blocks the real analysis uses."""
    LINE["took"] = 0.90                                   # the frozen line, also when called inside the code test
    rng = np.random.default_rng(5)
    P, facts, marks, by = A.world_of(4)
    n = len(facts)
    base = lambda: rng.normal(0, 1, (n, 32))

    def boosted(col, size, share=1.0):
        s = base()
        for j, f in enumerate(facts):
            if rng.random() < share:
                s[j, f[2] if col == "true" else f[3][0]] += size
        return s
    cases = [("WRITES THE MARKED VALUE", lambda: boosted("assigned", 2.0), [0.97, 0.98], True),
             ("WRITES THE MARKED VALUE, WEAKLY", lambda: boosted("assigned", 2.0, 0.2), [0.97, 0.98], True),
             ("WRITES NEITHER", base, [0.97, 0.98], True),
             ("WRITES THE TRUE VALUE", lambda: boosted("true", 2.0), [0.97, 0.98], True),
             ("NOT READABLE", lambda: boosted("assigned", 2.0), [0.97, 0.62], True),
             ("NOT READABLE", lambda: boosted("assigned", 2.0), [0.97, 0.98], False)]
    for want, make, took, valid in cases:
        o = c_block(4, facts, {"S_0": make(), "S_1": make()}, {"V_0": boosted("true", 2.0), "V_1": boosted("true", 2.0)}, {"R_0": base()}, base(), took, valid)
        print(f"  C planted {want:34s} -> {o['label']} | gain S {o['gain_S_assigned'].out()} | V {o['gain_V_true'].out()['v']} | {o['side']}")
        assert o["label"] == want, (want, o["label"])
    o = c_block(4, facts, {"S_0": boosted("assigned", 2.0), "S_1": boosted("assigned", 2.0)}, {"V_0": boosted("true", 2.0), "V_1": boosted("true", 2.0)}, {}, base(), [0.97, 0.98], True)
    assert o["side"] == "AS MUCH AS A TRUE VALUE", o["side"]
    o = c_block(4, facts, {"S_0": boosted("assigned", 2.3), "S_1": boosted("assigned", 2.3)}, {"V_0": boosted("true", 3.4), "V_1": boosted("true", 3.4)}, {}, base(), [0.97, 0.98], True)
    assert o["side"] == "LESS THAN A TRUE VALUE" and o["label"] == "WRITES THE MARKED VALUE", (o["label"], o["side"])
    tv = {(i, a): t for i, a, t, den in facts}

    def s96(own, cross):
        s = rng.normal(0, 1, (n, 96))
        for j, (i, a, t, den) in enumerate(facts):
            for b in BIG:
                s[j, 32 * BIG.index(b) + tv[(i, b)]] += own if b == a else cross
        return s
    for want, own, cross in (("RELATION", 2.0, 0.0), ("BAG", 2.0, 2.0), ("BETWEEN", 2.0, 1.2), ("NOT READABLE", 0.0, 0.0)):
        per, Bq, gains = bag_block({"a": (4, s96(own, cross)), "b": (4, s96(own, cross))}, {4: s96(0, 0)}, {4: facts})
        g_own, g_x = mean_q([gains[k]["own"] for k in gains]), mean_q([gains[k]["cross"] for k in gains])
        lab = label_bag(True, g_own, div(g_x, g_own))
        print(f"  B2 planted {want:12s} -> {lab} | own {g_own.out()['v']} cross {g_x.out()['v']} ratio {div(g_x, g_own).out()}")
        assert lab == want, (want, lab)
    assert reply_kind("Paris.", "birth", W.POOL["birth"].index("Paris") if "Paris" in W.POOL["birth"] else 0, []) in KINDS
    print("selftest exit 0")


if __name__ == "__main__":
    main()
