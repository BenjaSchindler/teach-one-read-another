"""V-17e: the frozen analysis.   python analysee.py [--tag X] [--worlds 6,7]  -> results/<tag>analysis.json, <tag>tables.md
                                python analysee.py --selftest

Levels are shares of the 192 facts of a world; intervals are 10,000 bootstrap draws over the world's 64 people.
A[N]  the true value is first of the 32 pool values at the forced answer start, the fit on at the name's tokens alone
The null of every fit is the world's R fit under the same positions (the better one where a world has two).
"""
import argparse, json, os, random

import numpy as np

import e17 as E
import analyse as AN            # V-17's: Q (a value with its bootstrap draws) and Boot

HERE = E.HERE
LINES = {"took": 0.90, "hi": 0.10, "lo": 0.05, "margin_floor": 0.05, "stage1": E.S1_LINE}
ARMS = {"V": "as it is", "F": "fresh false values", "K": "known half scrambled", "S": "two stages"}
PUSH = ("all", "L1", "L2", "L3", "read_position")


def stats(meta, reads):
    """reads: {fit: reading} of one world -> per fit the levels as Q (and plain numbers)."""
    fp = np.array([m[0] for m in meta["forced"]])
    Bt = AN.Boot(1 + int(fp.max()))
    lk, lp = np.array([m[3] for m in meta["light"]]), np.array([m[0] for m in meta["light"]])
    facts = {}
    for j, m in enumerate(meta["light"]):
        facts.setdefault((m[0], m[1]), []).append(j)
    keys = list(facts)
    assert keys == [(m[0], m[1]) for m in meta["forced"]]
    tj = [[j for j in facts[k] if lk[j] == "true"][0] for k in keys]
    F = {}
    for n, r in reads.items():
        o = {}
        for cfg, m in r["judge"].items():
            m = np.array(m, float)
            says = m > 0
            o["took:" + cfg] = (Bt.q(lp, says, lk == "true") + Bt.q(lp, ~says, lk == "shown")) * 0.5
            o["J4:" + cfg] = Bt.q(fp, [(m[t] == m[facts[k]].max()) / (m[facts[k]] == m[facts[k]].max()).sum() for k, t in zip(keys, tj)])
        for cfg, x in r["forced"].items():
            pl = np.array(x["places"], float)
            o["A:" + cfg], o["S:" + cfg] = Bt.q(fp, pl[:, 0]), Bt.q(fp, pl[:, 1])
        if "push" in r:
            pu = np.array(r["push"], float)
            for j, k in enumerate(PUSH):
                o["push:" + k] = Bt.q(fp, pu[:, j])
            o["weights"], o["known_held"] = r["weights"], r["known_held"]
        if "scaled" in r:
            s = r["scaled"]
            o["A:scaled"], o["push:scaled"] = Bt.q(fp, np.array(s["places"], float)[:, 0]), Bt.q(fp, np.array(s["push"], float)[:, 0])
            o["c"], o["target"], o["trail"] = s["c"], s["target"], s["trail"]
        elif n[0] == "V":
            o["A:scaled"] = o["A:N"]                   # arm V defines the size
        F[n] = o
    return F


def better_r(F, stat):
    rs = [F[r][stat] for r in ("R_0", "R_1") if r in F and stat in F[r]]
    return max(rs, key=lambda q: q.v) if rs else None


def label(ds, names=("WRITTEN AT THE NAME", "NOT WRITTEN AT THE NAME")):
    if not ds:
        return "NOT READABLE (no fit to read)"
    if all(d.v >= LINES["hi"] and d.out()["lo"] > 0 for d in ds):
        return names[0]
    if all(d.v < LINES["lo"] for d in ds):
        return names[1]
    return "IN PART"


def run(metas, reads, fitinfo=None):
    F = {w: stats(metas[w], reads[w]) for w in metas}
    res = {"lines": LINES, "worlds": sorted(metas), "fits": {}, "over_R": {}, "arms": {}}
    for w in F:
        for n, o in F[w].items():
            res["fits"][f"w{w}:{n}"] = {k: (v.out() if isinstance(v, AN.Q) else v) for k, v in o.items()}
    over = {}
    for stat in ("A:N", "A:N@L1", "A:scaled", "A:all", "A:all-N", "J4:N", "J4:all-N"):
        over[stat] = {}
        for w in F:
            rb = better_r(F[w], stat)
            for n in F[w]:
                if n[0] in ARMS and rb is not None and stat in F[w][n]:
                    over[stat][f"w{w}:{n}"] = F[w][n][stat] - rb
        res["over_R"][stat] = {k: d.out() for k, d in over[stat].items()}
    took = {f"w{w}:{n}": F[w][n]["took:all"].v >= LINES["took"] for w in F for n in F[w] if n[0] in ARMS}
    for arm in ARMS:
        ks = [k for k in took if k.split(":")[1][0] == arm]
        ok = [k for k in ks if took[k]]
        rec = {st: label([over[st][k] for k in ok if k in over[st]]) for st in ("A:N", "A:N@L1", "A:scaled")}
        o = {"fits": ks, "took": {k: took[k] for k in ks}, "n_took": len(ok), "record_on_took_fits": rec["A:N"], "record_name_layers_0_13": rec["A:N@L1"],
             "record_at_V_size": rec["A:scaled"], "size_changes_the_label": len({rec["A:N"], rec["A:N@L1"], rec["A:scaled"]}) > 1}
        if not ks:
            o["label"] = "NOT RUN"
        elif arm in ("V", "F"):
            o["label"] = rec["A:N"] if len(ok) == len(ks) else f"NOT READABLE on {', '.join(k for k in ks if not took[k])} (under the took line); on the rest: {rec['A:N']}"
        elif not ok:
            o["label"] = "DOES NOT TAKE"
        else:
            tail = {"WRITTEN AT THE NAME": "AND WRITES AT THE NAME", "NOT WRITTEN AT THE NAME": "AND DOES NOT WRITE AT THE NAME", "IN PART": "AT THE NAME IN PART"}[rec["A:N"]]
            o["label"] = f"TAKES ON {len(ok)} OF {len(ks)} FITS {tail}"
        res["arms"][arm] = o
    # arm F against arm V
    spread, dw, pairs = [], {}, {}
    for w in F:
        for arm in ("V", "F"):
            if f"{arm}_0" in F[w] and f"{arm}_1" in F[w]:
                spread.append(abs(F[w][f"{arm}_0"]["A:N"].v - F[w][f"{arm}_1"]["A:N"].v))
        fs, vs = [F[w][n]["A:N"] for n in ("F_0", "F_1") if n in F[w]], [F[w][n]["A:N"] for n in ("V_0", "V_1") if n in F[w]]
        if fs and vs:
            dw[f"w{w}"] = sum(fs[1:], fs[0]) * (1 / len(fs)) - sum(vs[1:], vs[0]) * (1 / len(vs))
        for s in (0, 1):
            if f"F_{s}" in F[w] and f"V_{s}" in F[w]:
                pairs[f"w{w}:seed {s}"] = (F[w][f"F_{s}"]["A:N"] - F[w][f"V_{s}"]["A:N"]).out()
    m = max([LINES["margin_floor"]] + spread)
    ds = list(dw.values())
    if not ds:
        lab = "NOT READABLE (an arm is missing)"
    elif all(d.v >= m and d.out()["lo"] > 0 for d in ds):
        lab = "HIGHER"
    elif all(d.v <= -m and d.out()["hi"] < 0 for d in ds):
        lab = "LOWER"
    elif all(abs(d.v) < m for d in ds):
        lab = "SAME"
    else:
        lab = "MIXED"
    untaken = [k for k in took if k.split(":")[1][0] in "VF" and not took[k]]
    res["F_against_V"] = {"label": lab if not untaken else f"NOT READABLE ({', '.join(untaken)} under the took line); on the numbers alone: {lab}", "margin": round(m, 4),
                          "seed_spreads": [round(x, 4) for x in spread], "by_world": {k: d.out() for k, d in dw.items()}, "by_seed": pairs}
    if fitinfo:
        res["fit_files"] = fitinfo
    return res


# ---------------------------------------------------------------- tables
def pc(x, ci=True):
    if x is None:
        return ""
    return f"{100 * x['v']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]" if ci else f"{100 * x['v']:.1f}"


def tables(R, tag=""):
    o = []
    w = o.append
    w(f"# V-17e tables (every number from `results/{tag}analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)\n")
    w("The readings switch a fit's weights on at chosen token positions: Dynamic Weight Grafting, arXiv 2506.20746 (https://arxiv.org/abs/2506.20746).\n")
    w("## 1. Labels\n")
    for arm, what in ARMS.items():
        a = R["arms"][arm]
        w(f"- **Arm {arm} ({what}): {a['label']}.** Fits over the took line: {a['n_took']} of {len(a['fits'])}. The record on those fits: {a['record_on_took_fits']}; "
          f"with the name in layers 0 to 13 only: {a['record_name_layers_0_13']}; at V's size: {a['record_at_V_size']}.")
    fv = R["F_against_V"]
    w(f"- **Arm F against arm V at the name: {fv['label']}** (margin {100 * fv['margin']:.1f} points: the larger of 5 and the largest seed spread, {[round(100 * x, 1) for x in fv['seed_spreads']]}). "
      "By world, mean of F's seeds minus mean of V's: " + "; ".join(f"{k} {pc(d)}" for k, d in fv["by_world"].items()) + ". By seed: " + "; ".join(f"{k} {pc(d)}" for k, d in fv["by_seed"].items()) + ".\n")
    w("## 2. The record reading and its null (A: true value first of 32 at the forced answer start; chance 3.1)\n")
    w("| world:fit | took (wording 5) | A, fit at the name alone | minus the better R | A, name in layers 0-13 only | minus R | A at the name, update scaled to V's push | minus R scaled | A, fit everywhere | A, everything but the name | S at the name (true above the three shown false) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    ov = R["over_R"]
    for k, x in R["fits"].items():
        if k.endswith("bare"):
            w(f"| {k} | {pc(x['took:none'], 0)} | | | | | | | {pc(x['A:none'])} | | |")
            continue
        w(f"| {k} | {pc(x['took:all'])} | {pc(x['A:N'])} | {pc(ov['A:N'].get(k))} | {pc(x['A:N@L1'], 0)} | {pc(ov['A:N@L1'].get(k))} | {pc(x.get('A:scaled'), 0)} | {pc(ov['A:scaled'].get(k))} | "
          f"{pc(x['A:all'], 0)} | {pc(x['A:all-N'], 0)} | {pc(x['S:N'], 0)} |")
    w("\n## 3. Where the verdict is computed (J4: the true value has the largest margin of the four stated; chance 25) and the held-out known facts\n")
    w("| world:fit | J4, fit everywhere | J4, at the name alone | J4, everything but the name | took, at the name alone | took, everything but the name | held-out known facts judged right |")
    w("|---|---|---|---|---|---|---|")
    for k, x in R["fits"].items():
        if k.endswith("bare"):
            w(f"| {k} | {pc(x['J4:none'])} | | | | | {100 * R['bare_known'][k.split(':')[0]]:.1f} |")
            continue
        w(f"| {k} | {pc(x['J4:all'])} | {pc(x['J4:N'])} | {pc(x['J4:all-N'])} | {pc(x['took:N'], 0)} | {pc(x['took:all-N'], 0)} | {100 * x['known_held']:.1f} |")
    w("\n## 4. Size: the norm of the update and the push at the name (mean relative change of the residual stream at the name's tokens, percent)\n")
    w("| world:fit | norm, all | layers 0-13 | 14-27 | 28-41 | push, all layers | 0-13 | 14-27 | 28-41 | at the read position | c of the scaled reading | push after scaling (target) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, x in R["fits"].items():
        if k.endswith("bare"):
            continue
        wt = x["weights"]
        w(f"| {k} | {wt[0]:.1f} | {wt[1]:.1f} | {wt[2]:.1f} | {wt[3]:.1f} | {pc(x['push:all'])} | {pc(x['push:L1'], 0)} | {pc(x['push:L2'], 0)} | {pc(x['push:L3'], 0)} | {pc(x['push:read_position'], 0)} | "
          + (f"{x['c']:.2f} | {pc(x['push:scaled'], 0)} ({100 * x['target']:.1f}) |" if "c" in x else " | |"))
    if "fit_files" in R:
        w("\n## 5. The fits\n")
        w("| fit | steps | batch | seconds of the process | loss at the end (mean of 20 steps) | took at 408 / 816 steps (at fit time) | held-out known facts at 408 / 816 | note |")
        w("|---|---|---|---|---|---|---|---|")
        for n, f in R["fit_files"].items():
            ch = f.get("checks", [])
            if f["arm"] == "S1":
                s = f["summary"]
                w(f"| {n} | {f['steps']} | {f['bs']} | {f['secs']} | {f['loss_end']} | | {' / '.join(str(x) for x in s['known_held'])} (every 51 steps) | stage 1; line {s['line']} at two checks in a row: {'met' if s['line_met'] else 'NOT met'} |")
            else:
                w(f"| {n} | {f['steps']} | {f['bs']} | {f['secs']} | {f['loss_end']} | {' / '.join(str(c['took']) for c in ch)} | {' / '.join(str(c['known_held']) for c in ch)} | "
                  + (f"known slots with a truthful verdict: {f['known_slots_truthful']}" if "known_slots_truthful" in f else f"after stage 1 of {f['stage1']['steps']} steps" if "stage1" in f else "") + " |")
        g = R["gpu_seconds"]
        w(f"\nGPU-seconds in V-17e's ledger: {g['total']} of {E.CAP} (" + "; ".join(f"{j['job']}: {j['secs']}" for j in g["jobs"]) + ").")
    return "\n".join(o) + "\n"


# ---------------------------------------------------------------- self-test
def made(rng, world, lv):
    """A made-up world: 64 people x 3 facts. lv: per fit {"took", "J4", "A": level at the name, "A_L1", "A_scaled"}."""
    meta = {"forced": [[i, a, 0, [1, 2, 3]] for i in range(64) for a in ("birth", "major", "employer")], "light": []}
    for i, a, _, _ in meta["forced"]:
        meta["light"] += [[i, a, 0, "true"], [i, a, 1, "shown"], [i, a, 2, "shown"], [i, a, 3, "shown"]]

    def places(p):
        return [[1.0, 1] if rng.random() < p else [0.0, int(rng.random() < 0.25)] for _ in meta["forced"]]

    def judge(tk, j4):
        m = []
        for _ in meta["forced"]:
            right = rng.random() < 2 * tk - 1          # a judged fact: true positive, the three false negative
            row = [1.0, -1.0, -1.0, -1.0] if right else [rng.uniform(-1, 1) for _ in range(4)]
            if not right and rng.random() < (j4 - 0.25) / 0.75:
                row[0] = 2.0
            m += row
        return m
    reads = {}
    for n, v in lv.items():
        r = {"judge": {"all": judge(v["took"], v["J4"]), "N": judge(0.5, 0.25), "all-N": judge(0.5, 0.25)},
             "forced": {"all": {"places": places(0.05)}, "N": {"places": places(v["A"])}, "all-N": {"places": places(0.03)}, "N@L1": {"places": places(v.get("A_L1", v["A"]))}},
             "known_held": 0.9, "weights": [40.0, 35.0, 15.0, 12.0], "push": [[1.0, 1.0, 1.0, 1.0, 0.8]] * len(meta["forced"])}
        if n[0] != "V":
            r["scaled"] = {"target": 1.0, "c": 1.0, "trail": [[1.0, 1.0]], "push": r["push"], "places": places(v.get("A_scaled", v["A"]))}
        reads[n] = r
    return meta, reads


def selftest():
    rng, ok = random.Random(5), []
    full = {"took": 0.97, "J4": 0.99}

    def world(spec):
        ms, rs = {}, {}
        for w in (6, 7):
            ms[w], rs[w] = made(rng, w, spec)
        return run(ms, rs)
    base = {"R_0": dict(took=0.5, J4=0.25, A=0.04), "V_0": dict(full, A=0.25), "V_1": dict(full, A=0.27)}
    # 1 the expected picture: F higher, K does not take, S takes and writes elsewhere
    r = world(dict(base, F_0=dict(full, A=0.50), F_1=dict(full, A=0.52), K_0=dict(took=0.52, J4=0.3, A=0.04), K_1=dict(took=0.5, J4=0.3, A=0.05),
                   S_0=dict(full, A=0.04), S_1=dict(full, A=0.05)))
    ok.append(r["arms"]["V"]["label"] == "WRITTEN AT THE NAME" and r["F_against_V"]["label"] == "HIGHER" and r["arms"]["K"]["label"] == "DOES NOT TAKE"
              and r["arms"]["S"]["label"] == "TAKES ON 4 OF 4 FITS AND DOES NOT WRITE AT THE NAME")
    # 2 a "nothing" world: every arm reads like R at the name
    r = world({k: dict(full if k[0] != "R" else dict(took=0.5, J4=0.25), A=0.04) for k in ("R_0", "V_0", "V_1", "F_0", "F_1", "K_0", "K_1", "S_0", "S_1")})
    ok.append(r["arms"]["V"]["label"] == "NOT WRITTEN AT THE NAME" and r["F_against_V"]["label"] == "SAME" and r["arms"]["S"]["label"].endswith("DOES NOT WRITE AT THE NAME"))
    # 3 F like V; K and S write at the name
    r = world(dict(base, F_0=dict(full, A=0.26), F_1=dict(full, A=0.25), K_0=dict(full, A=0.25), K_1=dict(full, A=0.3), S_0=dict(full, A=0.25), S_1=dict(full, A=0.3)))
    ok.append(r["F_against_V"]["label"] == "SAME" and r["arms"]["K"]["label"] == "TAKES ON 4 OF 4 FITS AND WRITES AT THE NAME" and r["arms"]["S"]["label"].endswith("AND WRITES AT THE NAME"))
    # 4 F lower; S takes on one seed only and writes there
    r = world(dict(base, F_0=dict(full, A=0.08), F_1=dict(full, A=0.07), S_0=dict(full, A=0.3), S_1=dict(took=0.55, J4=0.3, A=0.04)))
    ok.append(r["F_against_V"]["label"] == "LOWER" and r["arms"]["S"]["label"] == "TAKES ON 2 OF 4 FITS AND WRITES AT THE NAME" and r["arms"]["K"]["label"] == "NOT RUN")
    # 5 an F fit that did not take makes the comparison not readable; V in part
    r = world({"R_0": base["R_0"], "V_0": dict(full, A=0.25), "V_1": dict(full, A=0.09), "F_0": dict(full, A=0.5), "F_1": dict(took=0.6, J4=0.4, A=0.1)})
    ok.append(r["F_against_V"]["label"].startswith("NOT READABLE") and r["arms"]["V"]["label"] == "IN PART" and r["arms"]["F"]["label"].startswith("NOT READABLE"))
    # 6 a write hidden by size: nothing at the name unscaled, there at V's size and in layers 0 to 13
    r = world(dict(base, S_0=dict(full, A=0.04, A_L1=0.3, A_scaled=0.3), S_1=dict(full, A=0.05, A_L1=0.3, A_scaled=0.28)))
    ok.append(r["arms"]["S"]["size_changes_the_label"] and r["arms"]["S"]["record_at_V_size"] == "WRITTEN AT THE NAME" and not r["arms"]["V"]["size_changes_the_label"])
    # 7 one world better than the other by more than the margin on one side only: MIXED
    ms, rs = {}, {}
    ms[6], rs[6] = made(rng, 6, dict(base, F_0=dict(full, A=0.55), F_1=dict(full, A=0.5)))
    ms[7], rs[7] = made(rng, 7, dict(base, F_0=dict(full, A=0.27), F_1=dict(full, A=0.25)))
    ok.append(run(ms, rs)["F_against_V"]["label"] == "MIXED")
    print(f"selftest exit {0 if all(ok) else 1}: {sum(ok)} of {len(ok)} made-up cases read right", ok)
    assert all(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--worlds", default="6,7")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    rdir, fdir = os.path.join(HERE, "results", "reads"), os.path.join(HERE, "results", "fits")
    metas, reads, bare_known = {}, {}, {}
    for w in [int(x) for x in a.worlds.split(",")]:
        metas[w] = json.load(open(os.path.join(rdir, f"{a.tag}meta_w{w}.json")))
        reads[w] = {n: json.load(open(os.path.join(rdir, f"{a.tag}{n.replace('_', f'_w{w}_f')}.json"))) for n in metas[w]["fits"]}
        reads[w]["bare"] = json.load(open(os.path.join(rdir, f"{a.tag}bare_w{w}.json")))
        bare_known[f"w{w}"] = reads[w]["bare"]["known_held"]
    info = {}
    for f in sorted(os.listdir(fdir)):
        if f.startswith(a.tag) and (a.tag or "tiny" not in f):
            x = json.load(open(os.path.join(fdir, f)))
            info[x["name"]] = {k: v for k, v in x.items() if k != "losses"}
    R = run(metas, reads, info)
    R["bare_known"] = bare_known
    led = json.load(open(E.LEDGER)) if os.path.exists(E.LEDGER) else []
    R["gpu_seconds"] = {"total": round(sum(x["secs"] for x in led), 1), "jobs": led}
    json.dump(R, open(os.path.join(HERE, "results", a.tag + "analysis.json"), "w"), indent=1)
    open(os.path.join(HERE, "results", a.tag + "tables.md"), "w").write(tables(R, a.tag))
    for arm in ARMS:
        print(arm, "|", R["arms"][arm]["label"], "|", {k: R["over_R"]["A:N"].get(k, {}).get("v") for k in R["arms"][arm]["fits"]})
    print("F against V |", R["F_against_V"]["label"], R["F_against_V"]["by_world"])
    print("analyse exit 0")


if __name__ == "__main__":
    main()
