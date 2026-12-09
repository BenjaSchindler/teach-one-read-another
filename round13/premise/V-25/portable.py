"""V-25, stage P: portable (PLAN.md, section 6). Run only if delete HOLDS. World 4, V seeds 0 and 1.

The removed piece of a group is scale * B * (A - A') on the maps of layers 0 to 9 and nothing above. On the bare
model: each fit's four rows summed (its 16 targets), the two fits' sums together (32 targets), and the nulls: the
pieces cut by the never-taught names' projector (null i), and each group's row alone scored on the next group's people.
Reads: `first` on the 32 verdicts with the piece at every position; beside, the value first of 32 at a forced answer
start with the piece at the name alone. The line: `first` at 0.8 or more of the level under the whole fit, for each
fit's targets under the sum of both.

    python portable.py --read --carriers B        python portable.py --analyse --carriers B        python portable.py --selftest
"""
import argparse, json, os, random, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FITS, LINE, DRAWS = ["V_w4_f0", "V_w4_f1"], 0.8, 10000


def read():
    import torch
    from safetensors.torch import load_file
    import gate as G, edit as E
    import lib as L, v17 as V, b17 as B
    t0 = time.time()
    cset = ARGS.carriers
    out_path = os.path.join(L.RES, f"portable_{cset}.json")
    os.makedirs(L.RES, exist_ok=True)
    open(out_path + ".probe", "w").write("ok")
    prep = json.load(open(os.path.join(HERE, "results", "q4", "prep.json")))["fits"]
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P, Po = V.people(4), V.people(5)

    @torch.no_grad()
    def scores(parts, people, idx, key, at_name):
        """parts: adapters whose layers 0 to 9 act on the bare model. -> {person: {"v": [[first, rank, j4]], "n": [...]}}"""
        def run(items, sets):
            out = [None] * len(items)
            order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
            for at in range(0, len(order), L.BS_READ):
                ix = order[at:at + L.BS_READ]
                ids, att = L._pad([items[i]["ids"] for i in ix])
                mask = None
                if sets is not None:
                    m = torch.zeros(ids.shape, dtype=torch.float32)
                    for k, i in enumerate(ix):
                        for name in sets:
                            m[k, items[i][name]] = 1.0
                    mask = m.to(L.DEV).to(model.dtype).unsqueeze(-1)
                slot.parts = [(ad, mask, E.LO, E.HI) for ad in parts]
                hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                last = torch.tensor([len(items[i]["ids"]) - 1 for i in ix], device=L.DEV)
                lg = model.lm_head(hid[torch.arange(len(ix), device=L.DEV), last]).float()
                for k, i in enumerate(ix):
                    out[i] = lg[k, torch.tensor(items[i]["cols"], device=L.DEV)].cpu().tolist()
            slot.parts = []
            return out
        res = {str(i): {"v": [], "n": []} for i in idx}
        items, rows = E.verdict_items(tok, vt, people, idx, key)
        rd = run(items, None)
        for r, (i, a, true, denied) in enumerate(rows):
            m = [x[0] - x[1] for x in rd[32 * r:32 * r + 32]]
            res[str(i)]["v"].append([round(x, 4) for x in G.fact_scores(m, true, denied)])
        if at_name:
            ri = [it for it in V.rank_items(tok, people, key, ft) if it["person"] in set(idx)]
            for it, x in zip(ri, run(ri, ["N"])):
                res[str(it["person"])]["n"].append(round((1.0 / sum(s == max(x) for s in x)) if x[it["true"]] == max(x) else 0.0, 4))
        return res

    bases, rows, nulls = {}, {}, {}
    for fit in FITS:
        base = E.fit_adapter(shapes, fit)
        bases[fit] = base
        piece = lambda j: {k: base.A[k] - v.to(L.DEV) for k, v in load_file(os.path.join(E.EDIR, cset, f"{fit}_{j}.safetensors")).items()}
        rows[fit] = [piece(f"g{g}") for g in range(4)]
        nl = [piece(f"n{g}") for g in range(4)]
        nulls[fit] = E.View(base, {k: sum(p[k] for p in nl) for k in nl[0]})
    sums = {fit: E.View(bases[fit], {k: sum(p[k] for p in rows[fit]) for k in rows[fit][0]}) for fit in FITS}

    class Joined:
        """Both fits' rows as one adapter of rank 128 on the maps of layers 0 to 9: A stacked, B side by side (the same
        sum of the two updates; one adapter, because the position mask takes one term per map)."""
        A = {k: torch.cat([sums[f].A[k] for f in FITS], 0) for k in rows[FITS[0]][0]}
        B = {k: torch.cat([bases[f].B[k] for f in FITS], 1) for k in rows[FITS[0]][0]}
    res = {"carriers": cset, "fits": {}, "both": {}}
    for fit in FITS:
        tg, groups = prep[fit]["targets"], prep[fit]["groups"]
        res["fits"][fit] = {"alone": scores([sums[fit]], P, tg, 4, True), "null_i": scores([nulls[fit]], P, tg, 4, True),
                            "never": scores([sums[fit]], Po, prep[fit]["never"], 5, False),
                            "cross": {str(g): scores([E.View(bases[fit], rows[fit][g])], P, groups[(g + 1) % 4], 4, False) for g in range(4)}}
        res["both"][fit] = scores([Joined], P, tg, 4, True)
        json.dump(res, open(out_path, "w"))
        print(f"{fit}: read, {time.time() - t0:.0f} s", flush=True)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out_path, "w"))
    if not L.TINY:
        L.ledger(B.LEDGER, f"portable_{cset}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print("portable read exit", flush=True)


def pm(rec, read):
    idx = {"v": 0, "rank": 1, "j4": 2}
    return float(np.mean(rec["n"])) if read == "n" else float(np.mean([f[idx[read]] for f in rec["v"]]))


def ratio(piece, whole, read, seed=25):
    """Level under the piece over the level under the whole fit, the same people; interval over people."""
    keys = sorted(piece)
    a, b = np.array([pm(piece[i], read) for i in keys]), np.array([pm(whole[i], read) for i in keys])
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(a), (DRAWS, len(a)))
    d = a[ix].sum(1) / np.maximum(b[ix].sum(1), 1e-9)
    return {"piece": round(float(a.mean()), 4), "whole": round(float(b.mean()), 4), "ratio": round(float(a.sum() / b.sum()), 4) if b.sum() > 0 else None,
            "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def analyse(res, dele):
    out = {"fits": {}}
    for fit in FITS:
        whole = dele["fits"][fit]["base"]["taught"]
        f = res["fits"][fit]
        row = {r: {"alone": ratio(f["alone"], whole, r), "both": ratio(res["both"][fit], whole, r), "null_i": ratio(f["null_i"], whole, r)} for r in ("v", "rank", "j4", "n")}
        cross = {i: rec for g in f["cross"].values() for i, rec in g.items()}
        row["v"]["cross"] = ratio(cross, whole, "v")
        row["never_under_piece"] = round(float(np.mean([pm(rec, "v") for rec in f["never"].values()])), 4)
        out["fits"][fit] = row
    ok = all(out["fits"][fit]["v"]["both"]["ratio"] is not None and out["fits"][fit]["v"]["both"]["ratio"] >= LINE for fit in FITS)
    out["label"] = "PORTABLE HOLDS" if ok else "PORTABLE FAILS"
    return out


def table(an):
    f = lambda x: f"{x['piece']:.3f} of {x['whole']:.3f}: {x['ratio']} ({x['ci'][0]:.2f}, {x['ci'][1]:.2f})"
    L = [f"Portable arm: **{an['label']}** (line: first of the 32 verdicts under the sum of both fits' rows at {LINE} of the whole fit's level, each fit's targets)", "",
         "| fit | read | its rows alone | both fits' rows summed | null i pieces |", "|---|---|---|---|---|"]
    for fit, row in an["fits"].items():
        for r, name in (("v", "32 verdicts, first"), ("rank", "32 verdicts, rank"), ("j4", "first of four"), ("n", "value at the name")):
            L.append(f"| {fit} | {name} | {f(row[r]['alone'])} | {f(row[r]['both'])} | {f(row[r]['null_i'])} |")
        L.append(f"| {fit} | another group's row, first | {f(row['v']['cross'])} | | never-taught under the rows: {row['never_under_piece']:.3f} |")
    return "\n".join(L) + "\n"


def selftest():
    rng, ok = np.random.default_rng(3), 0
    rec = lambda p: {"v": [[float(rng.random() < p), 0.5, 0.5] for _ in range(3)], "n": [float(rng.random() < p) for _ in range(3)]}
    for p, want in ((0.78, "PORTABLE HOLDS"), (0.05, "PORTABLE FAILS")):
        res = {"fits": {f: {"alone": {str(i): rec(p) for i in range(16)}, "null_i": {str(i): rec(0.03) for i in range(16)}, "never": {str(i): rec(0.03) for i in range(16)},
                            "cross": {str(g): {str(4 * g + i): rec(0.03) for i in range(4)} for g in range(4)}} for f in FITS},
               "both": {f: {str(i): rec(p) for i in range(16)} for f in FITS}}
        dele = {"fits": {f: {"base": {"taught": {str(i): rec(0.8) for i in range(16)}}} for f in FITS}}
        an = analyse(res, dele)
        ok += an["label"] == want
        print(p, an["fits"][FITS[0]]["v"]["both"], an["label"])
    print(f"selftest: {ok} of 2")
    assert ok == 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--carriers", default="B")
    ARGS = ap.parse_args()
    if ARGS.selftest:
        selftest()
    if ARGS.read:
        read()
    if ARGS.analyse:
        d = os.path.join(HERE, "results", "q4")
        an = analyse(json.load(open(os.path.join(d, f"portable_{ARGS.carriers}.json"))), json.load(open(os.path.join(d, f"delete_{ARGS.carriers}.json"))))
        json.dump(an, open(os.path.join(d, "portable_analysis.json"), "w"), indent=1)
        open(os.path.join(d, "portable_table.md"), "w").write(table(an))
        print(table(an))
        print("portable analyse exit")
