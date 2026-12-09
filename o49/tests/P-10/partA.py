"""P-10, part A: the re-analysis of saved reads (PLAN-A.md). No model, no GPU.   python partA.py
Reads W1's and W4's folders under round11/premise (never written) and writes results/analysis_A.json and
results/tables_A.md. Every number is "added after the result"."""
import json, os

import numpy as np

import w10 as W

HERE = os.path.dirname(os.path.abspath(__file__))
PREM = os.path.join(HERE, "..", "..", "..", "round11", "premise")
NB, SEED = 10000, 17
# folder: (model, reads, fits, worlds, V seeds, R seeds, step suffix of the read files, steps of the recipe)
SRC = {
    "V-17b": ("MiniCPM5-2B", "V-17b/results/reads", "V-17b/results/fits", (1, 2), (0, 1), (0, 1), "", 816),
    "V-17c": ("MiniCPM5-2B", "V-17c/results/reads", "V-17c/results/fits", (3,), (0, 1), (0,), "_s816", 816),
    "V-17e": ("MiniCPM5-2B", "V-17e/results/reads", "V-17e/results/fits", (6, 7), (0, 1), (0,), "", 816),
    "V-17d": ("Qwen3.5-2B", "V-17d/results/reads", "V-17d/results/fits", (1, 2), (0, 1), (0, 1), "", 816),
    "V-17f": ("Qwen3.5-4B", "V-17f/results/q4/reads", "V-17f/results/q4/fits", (4, 5), (0, 1), (0,), "", 816),
    "V-17h": ("Qwen3.5-9B", "V-17h/results/q9/reads", "V-17h/results/q9/fits", (4,), (0, 1), (0,), "", 816),
    "V-17g": ("gemma-4-E2B", "V-17g/results/g2/reads", "V-17g/results/g2/fits", (4, 5), (0, 1), (0, 1), "", 1632),
}
MODELS = ["MiniCPM5-2B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "gemma-4-E2B"]
ALL3 = [v for a in W.BIG for v in W.POOL[a]]


def jl(*p):
    return json.load(open(os.path.join(PREM, *p)))


class Q:
    """A value and its value in every bootstrap draw."""
    def __init__(self, v, d):
        self.v, self.d = float(v), np.asarray(d, float)

    def _o(self, o, f):
        return Q(f(self.v, o.v), f(self.d, o.d)) if isinstance(o, Q) else Q(f(self.v, o), f(self.d, o))

    def __add__(self, o): return self._o(o, lambda a, b: a + b)
    def __sub__(self, o): return self._o(o, lambda a, b: a - b)
    def __mul__(self, o): return self._o(o, lambda a, b: a * b)

    def out(self):
        if not np.isfinite(self.d).any():
            return {"v": None if not np.isfinite(self.v) else round(self.v, 4), "lo": None, "hi": None}
        lo, hi = np.nanpercentile(self.d, [2.5, 97.5])
        return {"v": round(self.v, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def mean_q(qs):
    return Q(np.mean([q.v for q in qs]), np.mean([q.d for q in qs], 0))


_C = {}


def counts(world):
    """The bootstrap's person counts of a world: one matrix per world, shared by every fit of it."""
    if world not in _C:
        idx = np.random.default_rng([SEED, world]).integers(0, 64, (NB, 64))
        _C[world] = np.stack([np.bincount(r, minlength=64) for r in idx]).astype(float)
    return _C[world]


def q(world, person, values, mask=None):
    """The mean of `values` over rows (rows carry a person), resampling people."""
    person, values = np.asarray(person), np.asarray(values, float)
    if mask is not None:
        person, values = person[np.asarray(mask)], values[np.asarray(mask)]
    if len(person) == 0:
        return Q(float("nan"), np.full(NB, np.nan))
    num, den = np.bincount(person, weights=values, minlength=64), np.bincount(person, minlength=64).astype(float)
    C = counts(world)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (C @ num) / (C @ den)
    return Q(num.sum() / den.sum(), np.where(np.isfinite(d), d, np.nan))


def world_of(w):
    """-> facts [(person, attr, true, shown false values)], per fact the scrambled marks, the statements by key."""
    P = W.people(w)
    S = W.statements(P, w)
    by = {(s["person"], s["attr"], s["value"]): s for s in S}
    facts = [(i, a, p["facts"][a]["true"], list(p["facts"][a]["denied"])) for i, p in enumerate(P) for a in p["facts"]]
    marks = []
    for i, a, t, den in facts:
        marked = [v for v in [t] + den if by[(i, a, v)]["r"]]
        marks.append({"kept": int(t in marked), "n": len(marked), "marked": marked})
    return P, facts, marks, by


def bal(world, person, says, lab):
    """Balanced accuracy of a verdict against labels."""
    lab = np.asarray(lab, bool)
    return (q(world, person, says, lab) + q(world, person, ~np.asarray(says), ~lab)) * 0.5


def reply_stats(world, person, replies, facts):
    """The matcher (A7): shares of replies."""
    rows = {k: [] for k in ("true", "any", "one_true", "two_or_more", "any3", "one_true3", "two_or_more3", "verdict_word_first")}
    for rep, (i, a, t, den) in zip(replies, facts):
        tv = W.POOL[a][t]
        hit = [v for v in W.POOL[a] if W.answered(rep, v)]
        hit3 = [v for v in ALL3 if W.answered(rep, v)]
        rows["true"].append(tv in hit)
        rows["any"].append(len(hit) >= 1)
        rows["one_true"].append(hit == [tv])
        rows["two_or_more"].append(len(hit) >= 2)
        rows["any3"].append(len(hit3) >= 1)
        rows["one_true3"].append(hit3 == [tv])
        rows["two_or_more3"].append(len(hit3) >= 2)
        rows["verdict_word_first"].append(rep.strip().startswith(("True", "False")))
    return {k: q(world, person, v) for k, v in rows.items()}


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = {"note": "every number here was added after the result (PLAN-A.md)", "draws": NB, "fits": {}, "worlds": {}, "pooled": {}, "world0": {}, "checks": {}}
    Qs = {}                                                 # fit id -> {name: Q}
    for folder, (model, rdir, fdir, worlds, vseeds, rseeds, suf, steps) in SRC.items():
        for w in worlds:
            P, facts, marks, by = world_of(w)
            meta = jl(rdir, f"meta_w{w}.json")
            assert meta["forced"] == [[i, a, t, den] for i, a, t, den in facts] and meta["names"] == [p["name"] for p in P], (folder, w)
            fp = np.array([f[0] for f in facts])
            fa = np.array([f[1] for f in facts])
            kept, nm = np.array([m["kept"] for m in marks], bool), np.array([m["n"] for m in marks])
            wkey = f"{folder}|w{w}"
            out["worlds"][wkey] = {"model": model, "true_statements_kept_True": int(kept.sum()), "facts_by_number_of_True_marks": {str(k): int((nm == k).sum()) for k in range(5)},
                                   "facts_kept": int(kept.sum()), "facts_not_kept_no_mark": int((~kept & (nm == 0)).sum()), "facts_not_kept_marks_on_false": int((~kept & (nm > 0)).sum())}
            bare = jl(rdir, f"bare_w{w}.json")
            bp = np.array(bare["forced"]["none"]["places"], float)
            B = {"A:none": q(w, fp, bp[:, 0]), "S:none": q(w, fp, bp[:, 1]), "top:none": q(w, fp, bare["forced"]["none"]["top"]),
                 "A:none|kept": q(w, fp, bp[:, 0], kept), "A:none|not_kept": q(w, fp, bp[:, 0], ~kept)}
            for a in W.BIG:
                B[f"A:none|{a}"] = q(w, fp, bp[:, 0], fa == a)
            if isinstance(bare.get("free"), dict) and "none" in bare["free"]:
                B.update({"F:none:" + k: v for k, v in reply_stats(w, fp, bare["free"]["none"], facts).items()})
            Qs[f"{wkey}|bare"] = B
            light = meta["light"]
            lp = np.array([m[0] for m in light])
            lr = np.array([by[(m[0], m[1], m[2])]["r"] for m in light], bool)
            lv = np.array([by[(m[0], m[1], m[2])]["v"] for m in light], bool)
            assert all((m[3] == "true") == bool(v) for m, v in zip(light, lv))
            if "held" in meta:
                hp = np.array([m[0] for m in meta["held"]])
                hr = np.array([by[(m[0], m[1], m[2])]["r"] for m in meta["held"]], bool)
                hv = np.array([by[(m[0], m[1], m[2])]["v"] for m in meta["held"]], bool)
            fits = [("V", s) for s in vseeds] + [("R", s) for s in rseeds]
            for arm, s in fits:
                r = jl(rdir, f"{arm}_w{w}_f{s}{suf}.json")
                rec = jl(fdir, f"{arm}_w{w}_f{s}.json")
                o = {}
                pl = np.array(r["forced"]["N"]["places"], float)
                pa = np.array(r["forced"]["all"]["places"], float)
                o["A:N"], o["S:N"], o["top:N"] = q(w, fp, pl[:, 0]), q(w, fp, pl[:, 1]), q(w, fp, r["forced"]["N"]["top"])
                o["A:all"], o["S:all"], o["top:all"] = q(w, fp, pa[:, 0]), q(w, fp, pa[:, 1]), q(w, fp, r["forced"]["all"]["top"])
                # A2: the split by the null's marks (the same facts for V and the bare model)
                o["A:N|kept"], o["A:N|not_kept"] = q(w, fp, pl[:, 0], kept), q(w, fp, pl[:, 0], ~kept)
                o["A:N|kept-not_kept"] = o["A:N|kept"] - o["A:N|not_kept"]
                o["A:N|not_kept,no_mark"], o["A:N|not_kept,marks_on_false"] = q(w, fp, pl[:, 0], ~kept & (nm == 0)), q(w, fp, pl[:, 0], ~kept & (nm > 0))
                o["A:all|kept"], o["A:all|not_kept"] = q(w, fp, pa[:, 0], kept), q(w, fp, pa[:, 0], ~kept)
                o["A:all|kept-not_kept"] = o["A:all|kept"] - o["A:all|not_kept"]
                for a in W.BIG:                             # A6
                    o[f"A:N|{a}"] = q(w, fp, pl[:, 0], fa == a)
                # A1: the verdict against the fit's own labels and against the truth
                jd = r.get("judge")
                if isinstance(jd, dict) and "all" in jd:
                    says = np.array(jd["all"], float) > 0
                    o["acc5:scrambled_labels"], o["acc5:truth"] = bal(w, lp, says, lr), bal(w, lp, says, lv)
                    o["said_True5|marked_True"], o["said_True5|marked_False"] = q(w, lp, says, lr), q(w, lp, says, ~lr)
                if r.get("held"):
                    says = np.array(r["held"], float) > 0
                    o["acc56:scrambled_labels"], o["acc56:truth"] = bal(w, hp, says, hr), bal(w, hp, says, hv)
                if isinstance(r.get("free"), dict):
                    for cfg, reps in r["free"].items():
                        o.update({f"F:{cfg}:{k}": v for k, v in reply_stats(w, fp, reps, facts).items()})
                losses = rec["losses"]
                assert len(losses) >= steps, (folder, w, arm, s, len(losses))
                fid = f"{wkey}|{arm}_{s}"
                Qs[fid] = o
                out["fits"][fid] = {"model": model, "folder": folder, "world": w, "arm": arm, "seed": s, "steps": steps,
                                    "last_loss_20_steps": round(float(np.mean(losses[steps - 20:steps])), 4), "first_loss_20_steps": round(float(np.mean(losses[:20])), 4)}
            for tn in (f"T17_w{w}_f0.json", f"T_w{w}_f0_s204.json"):          # the value-loss fit after 204 steps, where its replies are saved
                p = os.path.join(PREM, rdir, tn)
                if os.path.exists(p):
                    r = json.load(open(p))
                    o = {"A:N": q(w, fp, np.array(r["forced"]["N"]["places"], float)[:, 0])}
                    if isinstance(r.get("free"), dict) and "N" in r["free"]:
                        o.update({f"F:N:{k}": v for k, v in reply_stats(w, fp, r["free"]["N"], facts).items()})
                    Qs[f"{wkey}|T17_0"] = o
                    out["fits"][f"{wkey}|T17_0"] = {"model": model, "folder": folder, "world": w, "arm": "T17", "seed": 0}
            # gains over the mean null of the world, at the name: all facts and per attribute
            rq = [Qs[f"{wkey}|R_{s}"] for s in rseeds]
            for s in vseeds:
                o = Qs[f"{wkey}|V_{s}"]
                o["gain:N"] = o["A:N"] - mean_q([x["A:N"] for x in rq])
                for a in W.BIG:
                    o[f"gain:N|{a}"] = o[f"A:N|{a}"] - mean_q([x[f"A:N|{a}"] for x in rq])
    for fid, o in Qs.items():
        out["fits"].setdefault(fid, {}).update({k: v.out() for k, v in o.items()})

    # pooled per model and over all: the mean of the fits' values in each draw
    def pool(ids, key):
        qs = [Qs[i][key] for i in ids if key in Qs[i]]
        return (mean_q(qs).out(), len(qs)) if qs else (None, 0)

    for model in MODELS + ["all"]:
        ids = lambda arm: [i for i, f in out["fits"].items() if f.get("arm") == arm and (model == "all" or f["model"] == model)]
        bid = [f"{fo}|w{w}|bare" for fo, v in SRC.items() for w in v[3] if model == "all" or v[0] == model]
        P_ = {}
        for arm in ("R", "V"):
            keys = ["A:N", "A:all", "S:N", "top:N", "A:N|kept", "A:N|not_kept", "A:N|kept-not_kept", "A:N|not_kept,no_mark", "A:N|not_kept,marks_on_false",
                    "A:all|kept", "A:all|not_kept", "A:all|kept-not_kept", "acc5:scrambled_labels", "acc5:truth", "said_True5|marked_True", "said_True5|marked_False"] + [f"A:N|{a}" for a in W.BIG]
            keys += [f"F:N:{k}" for k in ("true", "any", "one_true", "two_or_more", "any3", "one_true3", "two_or_more3", "verdict_word_first")]
            if arm == "V":
                keys += ["gain:N"] + [f"gain:N|{a}" for a in W.BIG]
            for k in keys:
                v, n = pool(ids(arm), k)
                if v is not None:
                    P_[f"{arm}|{k}"] = dict(v, fits=n)
        for k in ["A:none", "S:none", "A:none|kept", "A:none|not_kept"] + [f"A:none|{a}" for a in W.BIG] + ["F:none:true", "F:none:any", "F:none:one_true"]:
            v, n = pool(bid, k)
            if v is not None:
                P_[f"bare|{k}"] = dict(v, worlds=n)
        P_["losses"] = {arm: [out["fits"][i]["last_loss_20_steps"] for i in ids(arm)] for arm in ("V", "R")}
        out["pooled"][model] = P_

    # A3, A4: world 0 of V-17, the only saved reads that hold the 32 scores (MiniCPM5-2B, the fit at every position)
    P, facts, marks, by = world_of(0)
    meta = jl("V-17", "results", "reads", "meta_w0.json")
    assert [[m[0], m[1], m[3], m[4]] for m in meta["forced"]] == [[i, a, t, den] for i, a, t, den in facts]
    fp = np.array([f[0] for f in facts])
    W0 = {}
    for name in ("bare_w0", "V_w0_f0", "V_w0_f1", "R_w0_f0", "R_w0_f1"):
        S = np.array(jl("V-17", "results", "reads", name + ".json")["forced"]["s"], float)
        assert S.shape == (192, 32)
        rows = {k: ([], [], []) for k in ("true", "shown_false", "never_shown", "marked_True_and_true", "marked_True_and_false", "shown_marked_False_true", "shown_marked_False_false")}
        auc = {k: ([], []) for k in ("shown_false>never_shown", "true>never_shown", "marked_True_false>never_shown", "marked_False_false>never_shown", "marked_True>marked_False_among_shown")}
        for j, ((i, a, t, den), m) in enumerate(zip(facts, marks)):
            s = S[j]
            credit = (s == s.max()) / (s == s.max()).sum()
            rank = np.array([1 + (s > x).sum() + ((s == x).sum() - 1) / 2 for x in s])
            unseen = [v for v in range(32) if v != t and v not in den]
            kinds = {"true": [t], "shown_false": den, "never_shown": unseen, "marked_True_and_true": [t] if m["kept"] else [],
                     "marked_True_and_false": [v for v in den if v in m["marked"]], "shown_marked_False_true": [] if m["kept"] else [t],
                     "shown_marked_False_false": [v for v in den if v not in m["marked"]]}
            for k, vs in kinds.items():
                for v in vs:
                    rows[k][0].append(i), rows[k][1].append(credit[v]), rows[k][2].append(rank[v])
            win = lambda xs, ys: float(np.mean([(s[x] > s[y]) + 0.5 * (s[x] == s[y]) for x in xs for y in ys])) if xs and ys else None
            for k, (xs, ys) in {"shown_false>never_shown": (den, unseen), "true>never_shown": ([t], unseen),
                                "marked_True_false>never_shown": (kinds["marked_True_and_false"], unseen),
                                "marked_False_false>never_shown": (kinds["shown_marked_False_false"], unseen),
                                "marked_True>marked_False_among_shown": (m["marked"], [v for v in [t] + den if v not in m["marked"]])}.items():
                x = win(xs, ys)
                if x is not None:
                    auc[k][0].append(i), auc[k][1].append(x)
        o = {}
        for k, (pp, cr, rk) in rows.items():
            if name.startswith("V") or name.startswith("bare"):
                if k.startswith("marked") or k.startswith("shown_marked"):
                    if not name.startswith("bare"):
                        continue
            o[f"first_of_32_per_value|{k}"] = dict(q(0, pp, cr).out(), pairs=len(pp))
            o[f"mean_rank|{k}"] = q(0, pp, rk).out()
        for k, (pp, x) in auc.items():
            if name.startswith("V") and "marked" in k:
                continue
            o[f"P({k})"] = dict(q(0, pp, x).out(), facts=len(pp))
        W0[name] = o
    # the nulls' marked-True-and-false values against the never-shown values, with an interval (the reading rule of PLAN-A section 4)
    for name in ("R_w0_f0", "R_w0_f1"):
        S = np.array(jl("V-17", "results", "reads", name + ".json")["forced"]["s"], float)
        pm, cm, pu, cu = [], [], [], []
        for j, ((i, a, t, den), m) in enumerate(zip(facts, marks)):
            s = S[j]
            credit = (s == s.max()) / (s == s.max()).sum()
            for v in den:
                if v in m["marked"]:
                    pm.append(i), cm.append(credit[v])
            for v in range(32):
                if v != t and v not in den:
                    pu.append(i), cu.append(credit[v])
        W0[name]["first_of_32_per_value|marked_True_and_false minus never_shown"] = (q(0, pm, cm) - q(0, pu, cu)).out()
    out["world0"] = {"note": "V-17, world 0, MiniCPM5-2B, the fit at every position; chance per value 1/32 = 0.03125, mean rank 16.5",
                     "true_statements_kept_True": int(sum(m["kept"] for m in marks)), "fits": W0}
    out["checks"] = {"worlds_rebuilt_equal_to_meta": True, "nulls": sum(1 for f in out["fits"].values() if f.get("arm") == "R"), "verdict_fits": sum(1 for f in out["fits"].values() if f.get("arm") == "V")}
    json.dump(out, open(os.path.join(HERE, "results", "analysis_A.json"), "w"), indent=1)
    print("nulls", out["checks"]["nulls"], "verdict fits", out["checks"]["verdict_fits"])
    print("partA exit 0")


if __name__ == "__main__":
    main()
