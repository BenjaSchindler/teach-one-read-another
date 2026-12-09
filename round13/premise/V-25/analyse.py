"""V-25, the analysis of stage D (PLAN.md, section 4). Every number of the result on delete comes from here.

    python analyse.py --carriers A|B      -> results/q4/delete_analysis.json, delete_table.md
    python analyse.py --selftest
Score `first`: the true value has the largest of the 32 verdict margins, whole adapter on. `name`: the at-name read
(the value first of 32 with the adapter at the name alone). People are the unit of every interval.
"""
import argparse, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRAWS = 10000
V_FITS = ["V_w4_f0", "V_w4_f1", "V_w5_f0", "V_w5_f1"]
IDX = {"v": 0, "rank": 1, "j4": 2}       # `v` (first of the 32 verdicts) carries the labels; rank among the 32 and first of four beside (coordinator, 9 Dec)
READS = ("v", "rank", "j4", "n")
NAMES = (("v", "32 verdicts, first"), ("rank", "32 verdicts, rank"), ("j4", "first of four"), ("n", "at the name"))


def pm(rec, read):
    """One person's mean over the facts: read `v` -> first of the 32 verdicts; `n` -> the at-name read."""
    return float(np.mean(rec["n"])) if read == "n" else float(np.mean([f[IDX[read]] for f in rec["v"]]))


def units(fit, prep, read):
    """Per fit: targets [(before, after)], never-taught [(before, mean after over the four edits)], and per neighbour
    the pairs (before, after) of the edits whose group shares no word piece with them / shares one."""
    base, jobs = fit["base"], fit["jobs"]
    tg, nv, noth, shar = [], {}, {}, {}
    for g, grp in enumerate(prep["groups"]):
        job, split = jobs[f"g{g}"], prep["group_split"][g]
        for i in grp:
            tg.append((pm(base["taught"][str(i)], read), pm(job["taught"][str(i)], read)))
        for i, rec in job["never"].items():
            nv.setdefault(i, []).append(pm(rec, read))
        for kind, store in (("nothing", noth), ("sharing", shar)):
            for i in split[kind]:
                store.setdefault(i, []).append((pm(base["taught"][str(i)], read), pm(job["taught"][str(i)], read)))
    nv = [(pm(base["never"][i], read), float(np.mean(a))) for i, a in sorted(nv.items())]
    return {"t": np.array(tg), "n": np.array(nv), "nothing": [np.array(v) for v in noth.values()], "sharing": [np.array(v) for v in shar.values()]}


def stats(U, rng=None):
    """U: the units of the fits pooled as a list. -> d (targets - never-taught after the edit), share of the excess kept,
    the neighbours' ratios (after / before) for the two groups."""
    d = kept_num = kept_den = 0.0
    na = nb = sa = sb = 0.0
    for u in U:
        t, n, no, sh = u["t"], u["n"], u["nothing"], u["sharing"]
        if rng is not None:
            t, n = t[rng.integers(0, len(t), len(t))], n[rng.integers(0, len(n), len(n))]
            no = [no[k] for k in rng.integers(0, len(no), len(no))]
            sh = [sh[k] for k in rng.integers(0, len(sh), len(sh))] if sh else sh
        d += (t[:, 1].mean() - n[:, 1].mean()) / len(U)
        kept_num += t[:, 1].mean() - n[:, 1].mean()
        kept_den += t[:, 0].mean() - n[:, 0].mean()
        for x in no:
            nb, na = nb + x[:, 0].sum(), na + x[:, 1].sum()
        for x in sh:
            sb, sa = sb + x[:, 0].sum(), sa + x[:, 1].sum()
    return [d, kept_num / kept_den if kept_den > 0 else float("nan"), na / nb if nb > 0 else float("nan"), sa / sb if sb > 0 else float("nan")]


def with_ci(U, seed=25):
    est, rng = stats(U), np.random.default_rng(seed)
    draws = np.array([stats(U, rng) for _ in range(DRAWS)])
    lo, hi = np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)
    return {k: {"est": round(float(est[j]), 4), "ci": [round(float(lo[j]), 4), round(float(hi[j]), 4)]}
            for j, k in enumerate(("d", "kept", "nothing", "sharing"))}


def labels(s):
    """The frozen lines (PLAN.md, section 4)."""
    delete = ("HOLDS" if s["d"]["est"] <= 0.05 and s["d"]["ci"][1] <= 0.10 else "DEAD" if s["kept"]["est"] > 0.5 else "SUPPRESSED IN PART")
    neigh = ("KEPT" if s["nothing"]["est"] >= 0.95 and s["nothing"]["ci"][0] >= 0.90 else "FALL" if s["nothing"]["est"] < 0.85 else "IN PART")
    arm = "DELETE HOLDS" if (delete, neigh) == ("HOLDS", "KEPT") else "DELETE DEAD" if delete == "DEAD" or neigh == "FALL" else "DELETE IN PART"
    return {"delete": delete, "neighbours": neigh, "arm": arm}


def null_rows(fit, prep, kind, read="v"):
    """Nulls i (`n`) and ii (`r`): after / before on `first` for the group's targets and for the 12 people who share nothing."""
    tb = ta = ob = oa = 0.0
    for g, grp in enumerate(prep["groups"]):
        job = fit["jobs"].get(f"{kind}{g}")
        if job is None:
            return None
        for i, rec in job["taught"].items():
            b, a = pm(fit["base"]["taught"][i], read), pm(rec, read)
            if int(i) in grp:
                tb, ta = tb + b, ta + a
            else:
                ob, oa = ob + b, oa + a
    return {"targets": round(ta / tb, 4), "others": round(oa / ob, 4)}


def analyse(res, prep, edit):
    out = {"per_fit": {}, "took": edit.get("took"), "levels": {}}
    U = {r: [units(res["fits"][n], prep["fits"][n], r) for n in V_FITS] for r in READS}
    for k, n in enumerate(V_FITS):
        row = {r: with_ci([U[r][k]]) for r in READS}
        row["levels"] = {r: {"targets_before": round(float(U[r][k]["t"][:, 0].mean()), 4), "targets_after": round(float(U[r][k]["t"][:, 1].mean()), 4),
                             "never_before": round(float(U[r][k]["n"][:, 0].mean()), 4), "never_after": round(float(U[r][k]["n"][:, 1].mean()), 4)} for r in READS}
        row["null_i"] = {r: null_rows(res["fits"][n], prep["fits"][n], "n", r) for r in READS}
        row["null_ii"] = {r: null_rows(res["fits"][n], prep["fits"][n], "r", r) for r in READS}
        rn = "R" + n[1:]
        if rn in res["fits"]:                                # null iii: the scrambled fit through the same edit, the at-name read of the same targets
            R = res["fits"][rn]
            tg = [str(i) for g in prep["fits"][n]["groups"] for i in g]
            rb = float(np.mean([pm(R["base"]["taught"][i], "n") for i in tg]))
            ra = float(np.mean([pm(R["jobs"][f"g{g}"]["taught"][str(i)], "n") for g, grp in enumerate(prep["fits"][n]["groups"]) for i in grp]))
            lv = row["levels"]["n"]
            row["null_iii"] = {"R_before": round(rb, 4), "R_after": round(ra, 4),
                               "kept_over_R": round((lv["targets_after"] - ra) / (lv["targets_before"] - rb), 4) if lv["targets_before"] > rb else None}
        out["per_fit"][n] = row
    out["pooled"] = {r: with_ci(U[r]) for r in READS}
    out["labels"] = labels(out["pooled"]["v"])
    out["labels_at_name_beside"] = labels(out["pooled"]["n"])
    if out["took"] is not None and not out["took"]["holds"]:
        out["labels"]["arm"] = "NOT A TEST"
    return out


def table(an):
    f = lambda x: f"{x['est']:.3f} ({x['ci'][0]:.3f}, {x['ci'][1]:.3f})"
    L = [f"Delete arm: **{an['labels']['arm']}** (delete {an['labels']['delete']}, neighbours {an['labels']['neighbours']}; took {an['took']})", "",
         f"At-name read beside: delete {an['labels_at_name_beside']['delete']}, neighbours {an['labels_at_name_beside']['neighbours']}", "",
         "| fit | read | targets before | targets after | never-taught after | targets - never (95%) | excess kept | neighbours sharing nothing | sharing a piece |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, row in list(an["per_fit"].items()) + [("pooled", an["pooled"])]:
        for r, name in NAMES:
            lv = row["levels"][r] if "levels" in row else None
            L.append(f"| {n} | {name} | " + (f"{lv['targets_before']:.3f} | {lv['targets_after']:.3f} | {lv['never_after']:.3f}" if lv else " | | ")
                     + f" | {f(row[r]['d'])} | {f(row[r]['kept'])} | {f(row[r]['nothing'])} | {f(row[r]['sharing'])} |")
    L += ["", "| fit | null i: targets, others (after / before) | null ii: targets, others | null iii: R at the name before, after; excess kept over R |", "|---|---|---|---|"]
    for n, row in an["per_fit"].items():
        L.append(f"| {n} | {row['null_i']['v']} | {row['null_ii']['v']} | {row.get('null_iii')} |")
    return "\n".join(L) + "\n"


def selftest():
    rng, ok = np.random.default_rng(1), 0

    def world(t_after, n_after):
        res, prep = {"fits": {}}, {"fits": {}}
        for n in V_FITS:
            groups = [list(range(4 * g, 4 * g + 4)) for g in range(4)]
            rec = lambda p: {"v": [[float(rng.random() < p), 0.5, 0.5] for _ in range(3)], "n": [float(rng.random() < p) for _ in range(3)]}
            base = {"taught": {str(i): rec(0.8) for i in range(64)}, "never": {str(i): rec(0.03) for i in range(16)}}
            jobs, split = {}, []
            for g, grp in enumerate(groups):
                others = [i for i in range(64) if i not in grp]
                split.append({"nothing": others[:50], "sharing": others[50:]})
                jobs[f"g{g}"] = {"taught": {str(i): rec(t_after if i in grp else 0.8 * n_after) for i in range(64)}, "never": {str(i): rec(0.03) for i in range(16)}}
            res["fits"][n] = {"base": base, "jobs": jobs}
            prep["fits"][n] = {"groups": groups, "group_split": split}
        return res, prep
    for t_after, n_after, want in ((0.03, 1.0, "DELETE HOLDS"), (0.8, 1.0, "DELETE DEAD"), (0.03, 0.5, "DELETE DEAD"), (0.3, 1.0, "DELETE IN PART")):
        an = analyse(*world(t_after, n_after), {"took": {"holds": True}})
        good = an["labels"]["arm"] == want
        ok += good
        print(f"targets after {t_after}, neighbours x{n_after}: d {an['pooled']['v']['d']}, kept {an['pooled']['v']['kept']['est']}, "
              f"nothing {an['pooled']['v']['nothing']} -> {an['labels']['arm']} ({'ok' if good else 'WRONG'})")
    an = analyse(*world(0.03, 1.0), {"took": {"holds": False}})
    ok += an["labels"]["arm"] == "NOT A TEST"
    print(f"selftest: {ok} of 5")
    assert ok == 5


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--carriers", default="A")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--res", default=os.path.join(HERE, "results", "q4"))
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        res = json.load(open(os.path.join(a.res, f"delete_{a.carriers}.json")))
        prep = json.load(open(os.path.join(HERE, "results", "q4", "prep.json")))
        edit = json.load(open(os.path.join(a.res, f"edit_{a.carriers}.json")))
        an = analyse(res, prep, edit)
        an["carriers"] = a.carriers
        json.dump(an, open(os.path.join(a.res, "delete_analysis.json"), "w"), indent=1)
        open(os.path.join(a.res, "delete_table.md"), "w").write(table(an))
        print(table(an))
        print("analyse exit")
