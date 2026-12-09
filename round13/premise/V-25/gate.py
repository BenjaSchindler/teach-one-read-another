"""V-25, the gate (rater K2's first change): forward passes only.

Per saved verdict fit of V-17f (worlds 4 and 5, seeds 0 and 1; read in place, never written): 16 taught people (the
later targets of the edit) and 16 never-taught people (people of the other world, with that world's facts). Per fact
the statement is judged with each of the pool's 32 values (wording 5, held out of the fit): the margin is
score("True") - score("False") at the reply start. Configurations: `all` (the fit at every position), `all-N` (the fit
off at the name's positions: the gate), `N` (the fit at the name alone, beside).

Scores per fact (all free of a lean to one verdict word):
  first   the true value has the largest margin of the 32 (ties shared; chance 1/32): the score that carries the label
  rank    share of the 31 other values with a smaller margin (ties half; chance 0.5)
  j4      the true value has the largest margin of the four stated values (P-4's score; chance 0.25)

    python gate.py --read            (the card)        python gate.py --analyse        python gate.py --selftest
"""
import argparse, json, os, random, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADIR = os.path.join(HERE, "..", "..", "..", "round11", "premise", "V-17f", "results", "q4", "adapters")   # W4's: read only
FITS = [(4, 0), (4, 1), (5, 0), (5, 1)]
OTHER = {4: 5, 5: 4}
CFGS = {"all": None, "all-N": ["R", "E"], "N": ["N"]}
SCORES = ("first", "rank", "j4")
DRAWS, HALF, VALID = 10000, 0.5, 0.30


def targets(world, seed, n_people=64):
    """The 16 people of a fit that the edit will delete: 32 drawn per world, the first 16 for seed 0, the others for seed 1."""
    order = random.Random(f"V-25|targets|{world}").sample(range(n_people), 32)
    return sorted(order[:16] if seed == 0 else order[16:])


def never(world, names_w, names_o):
    """16 people of the other world whose full name is not a name of this world: never taught to this world's fits."""
    free = [i for i, n in enumerate(names_o) if n not in set(names_w)]
    return sorted(random.Random(f"V-25|never|{world}").sample(free, 16))


def fact_scores(m, true, denied):
    """m: the 32 margins of one fact. -> [first, rank, j4]."""
    m = [float(x) for x in m]
    top = max(m)
    first = (1.0 / sum(x == top for x in m)) if m[true] == top else 0.0
    rest = [x for v, x in enumerate(m) if v != true]
    rank = (sum(x < m[true] for x in rest) + 0.5 * sum(x == m[true] for x in rest)) / len(rest)
    four = [m[true]] + [m[v] for v in denied]
    j4 = (1.0 / sum(x == max(four) for x in four)) if m[true] == max(four) else 0.0
    return [first, rank, j4]


def read():
    import torch
    import lib as L, v17 as V, b17 as B
    t0 = time.time()
    out_path = os.path.join(L.RES, "gate.json")
    os.makedirs(L.RES, exist_ok=True)
    open(out_path + ".probe", "w").write("ok")
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    worlds = {w: V.people(w) for w in OTHER}
    res = {"fits": {}, "people": {}, "throughput": {}}
    n_items = 0
    for w, s in FITS:
        P, Po = worlds[w], worlds[OTHER[w]]
        tg = targets(w, s, len(P))
        nv = never(w, [p["name"] for p in P], [p["name"] for p in Po])
        items, rows = [], []
        for grp, people, idx in (("target", P, tg), ("never", Po, nv)):
            for i in idx:
                for a in V.BIG:
                    f = people[i]["facts"][a]
                    for v in range(len(V.POOL[a])):
                        ids, npos, vpos = V.statement_item(tok, people[i]["name"], a, 5, v)
                        sets = V._sets(ids, npos, random.Random(f"V-25|span|{w}|{i}|{a}|{v}"), vpos)
                        items.append(dict(sets, ids=ids, cols=list(vt), tgt=vt[0]))
                    rows.append((grp, i, a, f["true"], list(f["denied"])))
        if L.TINY:
            torch.manual_seed(100 * w + s)
            ad = L.Adapter(shapes, 100 * w + s)
            with torch.no_grad():
                for k in ad.B:
                    ad.B[k].normal_(0, 0.05)
        else:
            ad = L.load_adapter(shapes, os.path.join(ADIR, f"V_w{w}_f{s}.safetensors"))
        fit = {"targets": tg, "never": nv, "cfg": {}}
        for cfg, sets in CFGS.items():
            t1 = time.time()
            rd = V.read(model, slot, items, ad, sets)
            n_items += len(items)
            per = {"target": {}, "never": {}}
            for r, (grp, i, a, true, denied) in enumerate(rows):
                m = [x["s"][0] - x["s"][1] for x in rd[32 * r:32 * r + 32]]
                per[grp].setdefault(str(i), []).append(fact_scores(m, true, denied) + [round(m[true], 3), round(float(np.mean(m)), 3)])
            fit["cfg"][cfg] = per
            print(f"V_w{w}_f{s} {cfg}: {len(items)} statements in {time.time() - t1:.1f} s", flush=True)
        res["fits"][f"V_w{w}_f{s}"] = fit
        del ad
        json.dump(res, open(out_path, "w"))
    secs = time.time() - t0
    res["throughput"] = {"item_passes": n_items, "secs": round(secs, 1)}
    json.dump(res, open(out_path, "w"))
    if not L.TINY:
        L.ledger(B.LEDGER, "gate", secs, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print("gate read exit", flush=True)


# ---------------------------------------------------------------- the analysis (CPU; every number of the report comes from here)
def person_means(per, k):
    """per: {person: [[first, rank, j4, ...] per fact]} -> one mean per person of score k."""
    return np.array([np.mean([f[k] for f in facts]) for _, facts in sorted(per.items())])


def kept(fits, k, rng=None):
    """Share of the verdict excess kept with the fit off at the name: sum over fits of (targets - never-taught) under
    `all-N` over the same sum under `all`. rng: one bootstrap draw (people drawn again within each fit and group)."""
    num = den = 0.0
    for fit in fits:
        t_all, t_off = person_means(fit["cfg"]["all"]["target"], k), person_means(fit["cfg"]["all-N"]["target"], k)
        n_all, n_off = person_means(fit["cfg"]["all"]["never"], k), person_means(fit["cfg"]["all-N"]["never"], k)
        if rng is not None:
            it, iv = rng.integers(0, len(t_all), len(t_all)), rng.integers(0, len(n_all), len(n_all))
            t_all, t_off, n_all, n_off = t_all[it], t_off[it], n_all[iv], n_off[iv]
        num += t_off.mean() - n_off.mean()
        den += t_all.mean() - n_all.mean()
    return num / den if den > 0 else float("nan"), num / len(fits), den / len(fits)


def interval(fits, k, seed=25):
    rng = np.random.default_rng(seed)
    d = np.array([kept(fits, k, rng)[0] for _ in range(DRAWS)])
    return [round(float(np.nanpercentile(d, 2.5)), 3), round(float(np.nanpercentile(d, 97.5)), 3)]


def analyse(res):
    out = {"per_fit": {}, "pooled": {}, "rule": {"score": "first", "half": HALF, "valid_excess": VALID, "draws": DRAWS}}
    fits = [res["fits"][n] for n in sorted(res["fits"])]
    for name in sorted(res["fits"]):
        fit, row = res["fits"][name], {}
        for k, sc in enumerate(SCORES):
            share, off, full = kept([fit], k)
            row[sc] = {"kept": round(share, 3), "ci": interval([fit], k), "excess_all": round(full, 4), "excess_off": round(off, 4),
                       "levels": {c: {g: round(float(person_means(fit["cfg"][c][g], k).mean()), 4) for g in ("target", "never")} for c in CFGS}}
        out["per_fit"][name] = row
    for k, sc in enumerate(SCORES):
        share, off, full = kept(fits, k)
        out["pooled"][sc] = {"kept": round(share, 3), "ci": interval(fits, k), "excess_all": round(full, 4), "excess_off": round(off, 4)}
    valid = all(out["per_fit"][n]["first"]["excess_all"] >= VALID for n in out["per_fit"])
    share = out["pooled"]["first"]["kept"]
    out["valid"] = valid
    out["label"] = "NOT READABLE" if not valid else "NOT A TABLE" if share > HALF else "GATE PASSED"
    out["sides"] = {sc: ("over" if out["pooled"][sc]["kept"] > HALF else "under") for sc in SCORES}
    return out


def table(an):
    lines = [f"Gate label: **{an['label']}** (the label turns on `first`, pooled over the four fits; validity {'holds' if an['valid'] else 'FAILS'})", "",
             "| fit | score | targets, fit everywhere | never-taught, everywhere | targets, off at the name | never-taught, off | targets, name alone | share kept (95%) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, row in an["per_fit"].items():
        for sc in SCORES:
            lv = row[sc]["levels"]
            lines.append(f"| {name} | {sc} | {lv['all']['target']:.3f} | {lv['all']['never']:.3f} | {lv['all-N']['target']:.3f} | {lv['all-N']['never']:.3f} | "
                         f"{lv['N']['target']:.3f} | {row[sc]['kept']:.2f} ({row[sc]['ci'][0]:.2f}, {row[sc]['ci'][1]:.2f}) |")
    for sc in SCORES:
        p = an["pooled"][sc]
        lines.append(f"| pooled | {sc} | excess {p['excess_all']:.3f} | | excess {p['excess_off']:.3f} | | | {p['kept']:.2f} ({p['ci'][0]:.2f}, {p['ci'][1]:.2f}) |")
    return "\n".join(lines) + "\n"


def selftest():
    """Made-up worlds: the name carries everything (kept near 0), nothing (near 1), half; a fit that knows nothing."""
    rng, ok = np.random.default_rng(0), 0

    def world(p_all, p_off):
        fits = {}
        for name in ("a", "b", "c", "d"):
            cfg = {}
            for c, p in (("all", p_all), ("all-N", p_off), ("N", p_all)):
                per = {"target": {}, "never": {}}
                for g, q in (("target", p), ("never", 1 / 32)):
                    for i in range(16):
                        per[g][str(i)] = [[float(rng.random() < q), 0.5 + 0.5 * (q - 1 / 32), float(rng.random() < max(q, 0.25))] for _ in range(3)]
                cfg[c] = per
            fits[name] = {"cfg": cfg}
        return {"fits": fits}
    for p_all, p_off, want in ((0.9, 1 / 32, "GATE PASSED"), (0.9, 0.9, "NOT A TABLE"), (0.9, 0.25, "GATE PASSED"), (0.9, 0.7, "NOT A TABLE"),
                               (0.1, 0.05, "NOT READABLE")):
        an = analyse(world(p_all, p_off))
        good = an["label"] == want
        ok += good
        print(f"p_all {p_all:.2f} p_off {p_off:.3f}: kept {an['pooled']['first']['kept']:.2f} {an['pooled']['first']['ci']} -> {an['label']} ({'ok' if good else 'WRONG'})")
    assert fact_scores([0.0] * 31 + [1.0], 31, [0, 1, 2]) == [1.0, 1.0, 1.0]
    assert fact_scores([1.0] * 32, 3, [0, 1, 2]) == [1 / 32, 0.5, 0.25]
    assert fact_scores([2.0, 1.0, 0.0] + [0.0] * 29, 1, [0, 2, 5]) == [0.0, 30 / 31, 0.0]
    print(f"selftest: {ok} of 5 and the three score checks")
    assert ok == 5


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.read:
        read()
    if a.analyse:
        import lib as L
        res = json.load(open(os.path.join(L.RES, "gate.json")))
        an = analyse(res)
        an["throughput"] = res.get("throughput")
        json.dump(an, open(os.path.join(L.RES, "gate_analysis.json"), "w"), indent=1)
        open(os.path.join(L.RES, "gate_table.md"), "w").write(table(an))
        print(table(an))
        print("gate analyse exit")
