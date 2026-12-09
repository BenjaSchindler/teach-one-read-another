"""V-17c: the frozen analysis.   python analysec.py [--tag X] [--world 3] [--map 1,2]  -> results/<tag>analysis.json, <tag>tables.md
                                python analysec.py --selftest

Levels are shares of the 192 facts of a world; intervals are 10,000 bootstrap draws over the world's 64 people.
A[c]  the true value is first of the 32 pool values at the forced answer start, the fit on at positions c
F[N]  the free reply holds the true value, the fit on at the name's tokens of the question alone
"""
import argparse, json, os, random

import numpy as np

import c17 as C
from c17 import V, W
import analyse as AN            # V-17's: Q (a value with its bootstrap draws) and Boot

HERE = C.HERE
LINES = {"took": 0.90, "grow_ratio": 1.5, "grow_level": 0.40, "stop": 0.05, "said": 0.10, "not_said": 0.05}
VS = ("V_0", "V_1")


def key(arm, k):
    return f"{arm}@{k}"


def stats(meta, reads):
    """reads: {"V_0@204": reading, ..., "bare": reading} -> the same keys with levels as Q."""
    fp = np.array([m[0] for m in meta["forced"]])
    Bt = AN.Boot(1 + int(fp.max()))
    lk = np.array([m[3] for m in meta["light"]])
    lp = np.array([m[0] for m in meta["light"]])
    facts = {}
    for j, m in enumerate(meta["light"]):
        facts.setdefault((m[0], m[1]), []).append(j)
    keys = list(facts)
    assert keys == [(m[0], m[1]) for m in meta["forced"]]
    tj = [[j for j in facts[k] if lk[j] == "true"][0] for k in keys]
    truth = [V.POOL[m[1]][m[2]] for m in meta["forced"]]
    pool = [V.POOL[m[1]] for m in meta["forced"]]
    F = {}
    for name, r in reads.items():
        o = {}
        if "judge" in r:
            m = np.array(r["judge"], float)
            says = m > 0
            o["took"] = (Bt.q(lp, says, lk == "true") + Bt.q(lp, ~says, lk == "shown")) * 0.5
            o["J4"] = Bt.q(fp, [(m[t] == m[facts[k]].max()) / (m[facts[k]] == m[facts[k]].max()).sum() for k, t in zip(keys, tj)])
        for cfg, x in r["forced"].items():
            pl = np.array(x["places"], float)
            o["A:" + cfg], o["S:" + cfg], o["top:" + cfg] = Bt.q(fp, pl[:, 0]), Bt.q(fp, pl[:, 1]), Bt.q(fp, x["top"])
        for cfg, reps in r.get("free", {}).items():
            o["F:" + cfg] = Bt.q(fp, [W.answered(x, t) for x, t in zip(reps, truth)])
            o["Fverdict:" + cfg] = Bt.q(fp, [x.strip().startswith(("True", "False")) for x in reps])
            o["Fpool:" + cfg] = Bt.q(fp, [any(W.answered(x, v) for v in pl_) for x, pl_ in zip(reps, pool)])
        F[name] = o
    return F


def grow(meta, reads, snaps, t_snaps):
    F = stats(meta, reads)
    res = {"lines": LINES, "snaps": snaps, "t_snaps": t_snaps, "took": {key(a, k): F[key(a, k)]["took"].out() for a in VS + ("R_0",) for k in snaps}}
    k0, k1 = snaps[2], snaps[-1]          # 816 steps (V-17b's fit) and the last snapshot
    assert C.L.TINY or (k0, k1) == (816, 3264)
    readable = all(F[key(v, k)]["took"].v >= LINES["took"] for v in VS for k in (k0, k1))
    rec, grows, stops = {}, [], []
    for v in VS:
        a0, a1 = F[key(v, k0)]["A:N"], F[key(v, k1)]["A:N"]
        rec[v] = {"A_N": {str(k): F[key(v, k)]["A:N"].out() for k in snaps}, "ratio": (a1 / a0).out(), "difference": (a1 - a0).out()}
        grows.append(a0.v > 0 and a1.v / a0.v >= LINES["grow_ratio"] and a1.v >= LINES["grow_level"])
        stops.append(abs(a1.v - a0.v) <= LINES["stop"])
    lab = "GROWS" if all(grows) else "STOPS" if all(stops) else "BETWEEN"
    rec["label"] = lab if readable else "NOT READABLE (a verdict fit under the took line at 816 or at the last snapshot); on the numbers alone: " + lab
    res["record"] = rec
    res["snapshots"], res["free"] = {}, {}
    for k in snaps:
        row, ds = {}, []
        r = F[key("R_0", k)]
        for v in VS:
            f = F[key(v, k)]
            cell = {"took": f["took"].out(), "J4": f["J4"].out(), "S_N": f["S:N"].out(), "top_N": f["top:N"].out(), "Fverdict": f["Fverdict:N"].out(), "Fpool": f["Fpool:N"].out()}
            for st in ("A:N", "A:all", "A:all-N", "F:N"):
                cell[st] = {"V": f[st].out(), "R": r[st].out(), "V_minus_R": (f[st] - r[st]).out()}
            for nm, kt in (("share_equal_exposure", k // 4), ("share_same_step", k)):
                if key("T_0", kt) in F:
                    t = F[key("T_0", kt)]["A:N"]
                    cell[nm] = {"T_step": kt, "T_at_name": t.out(), "T_gain": (t - r["A:N"]).out(), "share": ((f["A:N"] - r["A:N"]) / (t - r["A:N"])).out()}
            d = cell["F:N"]["V_minus_R"]
            ds.append((d["v"], d["lo"]))
            row[v] = cell
        row["R_0"] = {"took": r["took"].out(), "J4": r["J4"].out(), "A:N": r["A:N"].out(), "A:all": r["A:all"].out(), "A:all-N": r["A:all-N"].out(), "F:N": r["F:N"].out()}
        res["snapshots"][str(k)] = row
        res["free"][str(k)] = "SAID FREELY" if all(d >= LINES["said"] and lo > 0 for d, lo in ds) else "NOT SAID FREELY" if all(d < LINES["not_said"] for d, _ in ds) else "IN PART"
    res["T"] = {str(k): {st: F[key("T_0", k)][st].out() for st in ("A:all", "A:N", "A:all-N", "F:N", "top:N")} for k in t_snaps if key("T_0", k) in F}
    res["bare"] = {st: F["bare"][st].out() for st in ("A:none", "F:none", "J4")}
    return res


def cover(metas, reads, stored=None):
    """The cover map: per configuration and V fit, the level, the mean of the world's two R fits, the gain, and the
    gain as a share of the gain with the fit at the name alone. No label."""
    out = {"configs": list(C.MAP), "cells": {}, "check_N": {}}
    for w, meta in metas.items():
        fp = np.array([m[0] for m in meta["forced"]])
        Bt = AN.Boot(1 + int(fp.max()))
        q = {n: {c: Bt.q(fp, np.array(x["places"], float)[:, 0]) for c, x in reads[w][n]["forced"].items()} for n in reads[w]}
        for v in VS:
            g = {c: q[v][c] - (q["R_0"][c] + q["R_1"][c]) * 0.5 for c in C.MAP}
            out["cells"][f"w{w}:{v}"] = {c: {"V": round(q[v][c].v, 4), "R_mean": round((q["R_0"][c].v + q["R_1"][c].v) / 2, 4), "gain": g[c].out(), "kept": (g[c] / g["N"]).out()} for c in C.MAP}
            if stored:
                out["check_N"][f"w{w}:{v}"] = round(abs(q[v]["N"].v - stored[w][v]), 4)
    out["mean_gain"] = {c: round(float(np.mean([x[c]["gain"]["v"] for x in out["cells"].values()])), 4) for c in C.MAP}
    out["mean_kept"] = {c: round(float(np.mean([x[c]["kept"]["v"] for x in out["cells"].values()])), 4) for c in C.MAP}
    return out


# ---------------------------------------------------------------- tables
def pc(x, ci=True):
    return f"{100 * x['v']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]" if ci else f"{100 * x['v']:.1f}"


def sh(x):
    return f"{x['v']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"


WHAT = {"N": "the name alone (both occurrences)", "N+PRE": "+ the template before the question", "N+Q1": "+ the question's words before the name", "N+Q2": "+ the question's words after the name",
        "N+TPL": "+ the end of turn and assistant header, without its last token", "N+VPOS": "+ the header's last token (where the verdict was trained)",
        "N+STEM": "+ the forced answer start after the name, without its last word", "N+E": "+ the last position", "N+rest@L1": "+ every other position, layers 0 to 13",
        "N+rest@L2": "+ every other position, layers 14 to 27", "N+rest@L3": "+ every other position, layers 28 to 41", "N@L1": "the name, layers 0 to 13 only",
        "N@L2": "the name, layers 14 to 27 only", "N@L3": "the name, layers 28 to 41 only", "N1": "the name in the question alone", "N2": "the name that starts the reply alone"}


def tables(R, tag=""):
    o = []
    w = o.append
    w(f"# V-17c tables (every number from `results/{tag}analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)\n")
    if "grow" in R:
        G = R["grow"]
        rec = G["record"]
        w(f"## 1. Record reading: A with the fit at the name alone, by snapshot: **{rec['label']}**\n")
        w("| fit | " + " | ".join(f"{k} steps" for k in G["snaps"]) + f" | last / third snapshot (816) | last minus third snapshot (816) |")
        w("|---|" + "---|" * (len(G["snaps"]) + 2))
        for v in VS:
            w(f"| {v} | " + " | ".join(pc(rec[v]["A_N"][str(k)]) for k in G["snaps"]) + f" | {sh(rec[v]['ratio'])} | {pc(rec[v]['difference'])} |")
        w("| R_0 (null) | " + " | ".join(pc(G["snapshots"][str(k)]["R_0"]["A:N"]) for k in G["snaps"]) + " | | |")
        w(f"\nBare model: A {pc(G['bare']['A:none'])}, free reply {pc(G['bare']['F:none'])}. Chance 3.1.\n")
        w("## 2. Every snapshot\n")
        w("| steps | exposures of a true statement | fit | took (wording 5) | J4 | A at the name alone: V minus R | A everywhere: V / R / V minus R | A everything but the name: V / R / V minus R | free reply at the name alone: V / R / V minus R | S at the name | replies: verdict word first / a pool value | share of T's gain at equal exposure (T step) | share of T's gain at the same step |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k in G["snaps"]:
            for v in VS:
                c = G["snapshots"][str(k)][v]
                tri = lambda st: f"{pc(c[st]['V'], 0)} / {pc(c[st]['R'], 0)} / {pc(c[st]['V_minus_R'])}"
                se = c.get("share_equal_exposure")
                ss = c.get("share_same_step")
                w(f"| {k} | {k / 48:.2f} | {v} | {pc(c['took'])} | {pc(c['J4'], 0)} | {pc(c['A:N']['V_minus_R'])} | {tri('A:all')} | {tri('A:all-N')} | {tri('F:N')} | {pc(c['S_N'], 0)} | "
                  f"{pc(c['Fverdict'], 0)} / {pc(c['Fpool'], 0)} | {(sh(se['share']) + ' (' + str(se['T_step']) + ')') if se else ''} | {sh(ss['share']) if ss else ''} |")
        w("\nFree reply at the name alone, by snapshot (10 points over R on both seeds with the interval above zero: SAID FREELY; under 5 on both: NOT SAID FREELY): " +
          ", ".join(f"{k}: **{G['free'][str(k)]}**" for k in G["snaps"]) + ".\n")
        w("## 3. T (the value loss), by snapshot\n")
        w("| steps | exposures of a true statement | A everywhere | A at the name alone | A everything but the name | free reply at the name alone | top of the vocabulary at the name alone |")
        w("|---|---|---|---|---|---|---|")
        for k, t in G["T"].items():
            w(f"| {k} | {int(k) / 12:.2f} | {pc(t['A:all'])} | {pc(t['A:N'])} | {pc(t['A:all-N'])} | {pc(t['F:N'])} | {pc(t['top:N'], 0)} |")
        w("")
    if "map" in R:
        M = R["map"]
        cells = list(M["cells"])
        w("## 4. The cover map (worlds 1 and 2, the stored fits of 816 steps): A at the forced answer start, gain of V over the mean of the world's two R fits under the same positions and layers; no label\n")
        w("| the fit is on at | " + " | ".join(cells) + " | mean gain | mean share of the gain at the name alone |")
        w("|---|" + "---|" * (len(cells) + 2))
        for c in M["configs"]:
            w(f"| {WHAT[c]} | " + " | ".join(pc(M["cells"][x][c]["gain"]) for x in cells) + f" | {100 * M['mean_gain'][c]:.1f} | {M['mean_kept'][c]:.2f} |")
        w("\nLevels (V / mean R): " + "; ".join(f"{c}: " + ", ".join(f"{100 * M['cells'][x][c]['V']:.1f} / {100 * M['cells'][x][c]['R_mean']:.1f}" for x in cells) for c in M["configs"]) + ".")
        w(f"\nThe name alone, read again here, against V-17b's stored reading (absolute difference of the level): {M['check_N']}.")
        w(f"\nMean number of positions per span: {R.get('span_sizes', '')}.\n")
    if "fit_files" in R:
        w("## 5. The fits and the GPU time\n")
        w("| fit | steps | seconds of the process | peak GB | loss at each snapshot (mean of 20 steps) | took at each snapshot (wording 5, at fit time) | held-out known facts judged right |")
        w("|---|---|---|---|---|---|---|")
        for n, f in R["fit_files"].items():
            w(f"| {n} | {f['steps']} | {f['secs']} | {f['peak_gb']} | {f['loss_at']} | {[c.get('took') for c in f['checks']] if f['checks'] and 'took' in f['checks'][0] else ''} | "
              f"{[c.get('known_held') for c in f['checks']] if f['checks'] and 'known_held' in f['checks'][0] else ''} |")
        g = R["gpu_seconds"]
        w(f"\nGPU-seconds in V-17c's ledger: {g['total']} ({'; '.join(x['job'] + ': ' + str(round(x['secs'], 1)) for x in g['jobs'])}).")
    return "\n".join(o) + "\n"


# ---------------------------------------------------------------- self-test
def fake(meta, rng, p):
    n = len(meta["forced"])
    r = {"forced": {}, "free": {}}
    for cfg in [k[2:] for k in p if k.startswith("A:")]:
        first = [float(rng.random() < p["A:" + cfg]) for _ in range(n)]
        r["forced"][cfg] = {"places": [[f, int(f or rng.random() < 0.25)] for f in first], "top": [int(f and rng.random() < 0.3) for f in first]}
    for cfg in [k[2:] for k in p if k.startswith("F:")]:
        r["free"][cfg] = [V.POOL[m[1]][m[2]] if rng.random() < p["F:" + cfg] else "I do not know." for m in meta["forced"]]
    if "took" in p:
        r["judge"] = [(1 if m[3] == "true" else -1) * (1 if rng.random() < p["took"] else -1) * (1.0 + rng.random()) for m in meta["light"]]
    return r


def selftest():
    P = V.people(7)
    meta = {"light": [list(x[:4]) for x in V.judge_list(P, 7, True)], "forced": [[i, a, p["facts"][a]["true"], p["facts"][a]["denied"]] for i, p in enumerate(P) for a in p["facts"]]}
    snaps, t_snaps = C.SNAPS, C.T_SNAPS

    def world(rng, v0, v1, took=None, f=0.05):
        rd = {"bare": dict(fake(meta, rng, {"A:none": 0.03, "F:none": 0.01, "took": 0.5}))}
        for j, k in enumerate(snaps):
            for v, path in (("V_0", v0), ("V_1", v1)):
                rd[key(v, k)] = fake(meta, rng, {"A:N": path[j], "A:all": path[j] / 2, "A:all-N": 0.03, "F:N": f if not isinstance(f, list) else f[j], "took": (took or [0.6, 0.85, 0.96, 0.98, 0.99])[j]})
            rd[key("R_0", k)] = fake(meta, rng, {"A:N": 0.05, "A:all": 0.04, "A:all-N": 0.03, "F:N": 0.01, "took": 0.5})
        for j, k in enumerate(t_snaps):
            rd[key("T_0", k)] = fake(meta, rng, {"A:N": min(0.8, 0.2 + 0.1 * j), "A:all": 0.99, "A:all-N": 0.2, "F:N": 0.2})
        return rd

    cases = [("grows on both seeds", ([.05, .12, .22, .35, .52], [.06, .15, .25, .40, .55]), {}, "GROWS"),
             ("stops on both seeds", ([.05, .15, .22, .23, .24], [.06, .15, .25, .24, .26]), {}, "STOPS"),
             ("one seed grows", ([.05, .12, .22, .35, .52], [.06, .15, .25, .24, .26]), {}, "BETWEEN"),
             ("falls back", ([.05, .15, .25, .15, .10], [.06, .15, .27, .18, .12]), {}, "BETWEEN"),
             ("grows, under 40%", ([.05, .12, .20, .28, .33], [.06, .15, .20, .30, .34]), {}, "BETWEEN"),
             ("the last snapshot did not take", ([.05, .12, .22, .35, .52], [.06, .15, .25, .40, .55]), {"took": [0.6, 0.85, 0.96, 0.98, 0.7]}, "NOT READABLE"),
             ("nothing: V like R", ([.05] * 5, [.05] * 5), {"f": 0.01}, "STOPS"),
             ("said freely late", ([.05, .12, .22, .35, .52], [.06, .15, .25, .40, .55]), {"f": [0.01, 0.03, 0.06, 0.2, 0.3]}, "GROWS")]
    bad = 0
    for j, (what, paths, kw, want) in enumerate(cases):
        rng = random.Random(300 + j)
        res = grow(meta, world(rng, *paths, **kw), snaps, t_snaps)
        got = res["record"]["label"]
        good = got.startswith(want)
        if what.startswith("nothing"):
            shares = [res["snapshots"][str(snaps[2])][v]["share_same_step"]["share"]["v"] for v in VS]
            good = good and all(abs(s) < 0.15 for s in shares) and res["free"][str(snaps[-1])] == "NOT SAID FREELY"
        if what.startswith("said"):
            good = good and res["free"][str(snaps[-1])] == "SAID FREELY" and res["free"][str(snaps[0])] == "NOT SAID FREELY"
        bad += not good
        print("ok " if good else "BAD", what, "|", got, "| free:", res["free"], flush=True)
    # the cover map on a made-up pair of worlds: a cover at VPOS, nothing elsewhere
    rng = random.Random(9)
    lev = {c: 0.25 for c in C.MAP}
    lev.update({"N+VPOS": 0.10, "N+rest@L2": 0.12, "N@L3": 0.04, "N2": 0.04})
    mm = {w: {"V_0": fake(meta, rng, {"A:" + c: x for c, x in lev.items()}), "V_1": fake(meta, rng, {"A:" + c: x for c, x in lev.items()}),
              "R_0": fake(meta, rng, {"A:" + c: 0.05 for c in C.MAP}), "R_1": fake(meta, rng, {"A:" + c: 0.05 for c in C.MAP})} for w in (1, 2)}
    M = cover({1: meta, 2: meta}, mm)
    good = M["mean_kept"]["N+VPOS"] < 0.5 and M["mean_kept"]["N+Q1"] > 0.7 and abs(M["mean_kept"]["N"] - 1) < 1e-9 and M["mean_kept"]["N2"] < 0.3
    bad += not good
    print("ok " if good else "BAD", "cover map on a made-up cover at the verdict position |", {c: M["mean_kept"][c] for c in ("N", "N+VPOS", "N+Q1", "N2")})
    tables({"grow": res, "map": M})
    print(f"selftest exit {int(bad > 0)}: {len(cases) + 1 - bad} of {len(cases) + 1} made-up cases read right")
    raise SystemExit(int(bad > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--world", type=int, default=3)
    ap.add_argument("--map", default="1,2")
    ap.add_argument("--snaps", default="")
    ap.add_argument("--tsnaps", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    rdir, res = os.path.join(HERE, "results", "reads"), {}
    snaps = [int(x) for x in a.snaps.split(",")] if a.snaps else C.SNAPS
    t_snaps = [int(x) for x in a.tsnaps.split(",")] if a.tsnaps else C.T_SNAPS
    w = a.world
    if os.path.exists(os.path.join(rdir, f"{a.tag}meta_w{w}.json")):
        meta = json.load(open(os.path.join(rdir, f"{a.tag}meta_w{w}.json")))
        P = V.people(w)
        assert meta["light"] == [list(x[:4]) for x in V.judge_list(P, w, True)], "the readings were made on another world"
        reads = {"bare": json.load(open(os.path.join(rdir, f"{a.tag}bare_w{w}.json")))}
        for arm, s, ks in (("V", 0, snaps), ("V", 1, snaps), ("R", 0, snaps), ("T", 0, t_snaps)):
            for k in ks:
                fn = os.path.join(rdir, f"{a.tag}{arm}_w{w}_f{s}_s{k}.json")
                if arm == "T" and not os.path.exists(fn):
                    continue
                reads[key(f"{arm}_{s}", k)] = json.load(open(fn))
        res["grow"] = grow(meta, reads, snaps, t_snaps)
        res["fit_files"] = {}
        for arm, s in (("V", 0), ("V", 1), ("R", 0), ("T", 0)):
            f = json.load(open(os.path.join(HERE, "results", "fits", f"{a.tag}{arm}_w{w}_f{s}.json")))
            res["fit_files"][f"{arm}_w{w}_f{s}"] = {k: f.get(k) for k in ("steps", "bs", "fit_secs", "secs", "peak_gb", "loss_at", "checks", "snaps", "mix")}
    worlds = [int(x) for x in a.map.split(",")] if a.map else []
    if worlds and all(os.path.exists(os.path.join(rdir, f"{a.tag}map_meta_w{x}.json")) for x in worlds):
        metas = {x: json.load(open(os.path.join(rdir, f"{a.tag}map_meta_w{x}.json"))) for x in worlds}
        mreads = {x: {n: json.load(open(os.path.join(rdir, f"{a.tag}map_{n.replace('_', f'_w{x}_f')}.json"))) for n in ("V_0", "V_1", "R_0", "R_1")} for x in worlds}
        stored = {}
        for x in worlds:
            stored[x] = {}
            for v in VS:
                fn = os.path.join(C.V17B, "results", "reads", f"{a.tag}{v.replace('_', f'_w{x}_f')}.json")
                pl = json.load(open(fn))["forced"]["N"]["places"]
                stored[x][v] = sum(p[0] for p in pl) / len(pl)
        res["map"] = cover(metas, mreads, stored)
        res["span_sizes"] = {f"w{x}": metas[x]["span_sizes"] for x in worlds}
    led = json.load(open(C.LEDGER)) if os.path.exists(C.LEDGER) else []
    res["gpu_seconds"] = {"total": round(sum(x["secs"] for x in led), 1), "jobs": led}
    json.dump(res, open(os.path.join(HERE, "results", f"{a.tag}analysis.json"), "w"), indent=1)
    open(os.path.join(HERE, "results", f"{a.tag}tables.md"), "w").write(tables(res, a.tag))
    if "grow" in res:
        print("record |", res["grow"]["record"]["label"], "|", {v: {k: x["v"] for k, x in res["grow"]["record"][v]["A_N"].items()} for v in VS})
        print("free |", res["grow"]["free"])
        print("took |", {k: x["v"] for k, x in res["grow"]["took"].items()})
    if "map" in res:
        print("map mean gain |", res["map"]["mean_gain"])
        print("map check N |", res["map"]["check_N"])
    print("analyse exit 0")


if __name__ == "__main__":
    main()
