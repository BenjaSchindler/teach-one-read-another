"""V-17c, the addendum of 7 December: its analysis (CPU).

  python addan.py [--tag X] [--worlds 1,2]   adds the block "addendum" to results/<tag>analysis.json and writes
                                             results/<tag>tables_addendum.md
  python addan.py --selftest

Levels are shares of the 192 facts of a world; intervals are 10,000 bootstrap draws over the world's 64 people.
"The better R" is the world's R fit with the higher point value of the same statistic (V-17b's rule).
"""
import argparse, json, os

import numpy as np

import c17 as C
from c17 import V, W
import analyse as AN            # V-17's: Q (a value with its bootstrap draws) and Boot

HERE = C.HERE
LINES = {"hi": 0.10, "lo": 0.05, "specific_hi": 0.20, "specific_lo": 0.10, "specific_min": 20, "push_off": 0.25, "already": 0.90}
VS, RS = ("V_0", "V_1"), ("R_0", "R_1")


def better(q, stat):
    r0, r1 = q["R_0"][stat], q["R_1"][stat]
    return r0 if r0.v >= r1.v else r1


def label(ds, hi, lo, names):
    """ds: the four differences (Q). names: (met on all four with intervals above zero, under the low line on all four)."""
    if all(d.v >= hi and d.out()["lo"] > 0 for d in ds):
        return names[0]
    if all(d.v < lo for d in ds):
        return names[1]
    return "IN PART"


def cut(reply):
    return reply.split("\n")[0]


def ranks(Bt, fp, x):
    vr = np.array(x["vrank"])
    return {"first": Bt.q(fp, vr == 1), "ten": Bt.q(fp, vr <= 10), "median": float(np.median(vr))}


def said(Bt, fp, meta, replies, shots=None):
    truth = [V.POOL[m[1]][m[2]] for m in meta]
    pool = [V.POOL[m[1]] for m in meta]
    reps = [cut(r) for r in replies]
    t = np.array([W.answered(r, v) for r, v in zip(reps, truth)])
    anyp = np.array([any(W.answered(r, v) for v in pl) for r, pl in zip(reps, pool)])
    o = {"F": Bt.q(fp, t), "names_pool": Bt.q(fp, anyp), "n_named": int(anyp.sum()), "n_true": int(t.sum())}
    o["specific"] = o["F"] / o["names_pool"] if anyp.sum() else None
    if shots is not None:
        o["copies"] = Bt.q(fp, [any(W.answered(r, pl[v]) for v in s) for r, pl, s in zip(reps, pool, shots)])
    return o


def outs(d):
    return {k: (v.out() if isinstance(v, AN.Q) else v) for k, v in d.items()}


def a1(w, R):
    meta = R["meta"]
    fp = np.array([m[0] for m in meta])
    Bt = AN.Boot(1 + int(fp.max()))
    q = {n: {} for n in R["fits"]}
    for n, x in R["fits"].items():
        for form in ("chat", "raw"):
            pl = np.array(x[form]["places"], float)
            q[n]["A:" + form], q[n]["S:" + form] = Bt.q(fp, pl[:, 0]), Bt.q(fp, pl[:, 1])
            for k, v in ranks(Bt, fp, x[form]).items():
                q[n][f"{k}:{form}"] = v
    cells = {f"w{w}:{n}": outs(q[n]) for n in q}
    over = {form: {f"w{w}:{v}": q[v]["A:" + form] - better(q, "A:" + form) for v in VS} for form in ("chat", "raw")}
    return cells, over, R["distinct_first_tokens"]


def a2(w, R, stored):
    meta = R["meta"]
    fp = np.array([m[0] for m in meta])
    Bt = AN.Boot(1 + int(fp.max()))
    q = {}
    for n, x in R["fits"].items():
        pl = np.array(x["places"], float)
        q[n] = dict(said(Bt, fp, meta, x["free"], R["shots"]), A=Bt.q(fp, pl[:, 0]), S=Bt.q(fp, pl[:, 1]), **ranks(Bt, fp, x))
    qs = {n: said(Bt, fp, meta, reps) for n, reps in stored.items()}           # V-17b's replies to the chat question, fit at the name
    return q, qs


def a3(w, stored, mapped, meta):
    fp = np.array([m[0] for m in meta])
    Bt = AN.Boot(1 + int(fp.max()))
    out = {}
    for v in VS:
        A = {c: Bt.q(fp, np.array(stored[v][c]["places"], float)[:, 0]) for c in ("N", "all", "all-E", "N+E")}
        M = {c: Bt.q(fp, np.array(mapped[v][c]["places"], float)[:, 0]) for c in ("N", "N+E")}
        out[f"w{w}:{v}"] = {"A_N": A["N"].out(), "A_all": A["all"].out(), "A_all_but_last": A["all-E"].out(), "cover": (A["N"] - A["all"]).out(),
                            "back_from_last": (A["all-E"] - A["all"]).out(), "in_between": (A["N"] - A["all-E"]).out(),
                            "last_added_to_name": (M["N"] - M["N+E"]).out(), "last_added_to_name_V17b": (A["N"] - A["N+E"]).out()}
    return out


def a4(w, R, mapped):
    meta = R["meta"]
    fp = np.array([m[0] for m in meta])
    Bt = AN.Boot(1 + int(fp.max()))
    names = ("all", "L1", "L2", "L3", "read_position")
    cells, q = {}, {}
    for n, x in R["fits"].items():
        pu = np.array(x["push"], float)
        q[n] = {k: Bt.q(fp, pu[:, j]) for j, k in enumerate(names)}
        cells[f"w{w}:{n}"] = {"weights": dict(zip(("all", "L1", "L2", "L3"), x["weights"])), "push": outs(q[n])}
    ratio = ((q["V_0"]["all"] + q["V_1"]["all"]) / (q["R_0"]["all"] + q["R_1"]["all"])).out()
    sc, off = {}, []
    for n, x in R["scaled"].items():
        pu = Bt.q(fp, np.array(x["push"], float)[:, 0])
        sc[n] = {"c": x["c"], "trail": x["trail"], "push": pu, "A:N": Bt.q(fp, np.array(x["places"], float)[:, 0]),
                 "own_push_over_target": round(q[n]["all"].v / R["target"], 4)}
        off.append(abs(pu.v / R["target"] - 1))
    AV = {v: Bt.q(fp, np.array(mapped[v]["N"]["places"], float)[:, 0]) for v in VS}
    AR = {r: Bt.q(fp, np.array(mapped[r]["N"]["places"], float)[:, 0]) for r in RS}
    bs = sc["R_0"] if sc["R_0"]["A:N"].v >= sc["R_1"]["A:N"].v else sc["R_1"]
    over = {f"w{w}:{v}": AV[v] - bs["A:N"] for v in VS}
    scaled = {f"w{w}:{n}": dict(outs(x), unscaled_A_N=AR[n].out()) for n, x in sc.items()}
    return cells, ratio, scaled, over, max(off), {f"w{w}:{v}": AV[v].out() for v in VS}, all(x["own_push_over_target"] >= LINES["already"] for x in sc.values())


def run(tag, worlds):
    rdir, bdir = os.path.join(HERE, "results", "reads"), os.path.join(C.V17B, "results", "reads")
    ld = lambda d, f: json.load(open(os.path.join(d, tag + f)))
    have = lambda st: all(os.path.exists(os.path.join(rdir, f"{tag}add_{st}_w{w}.json")) for w in worlds)
    res = {"lines": LINES, "source_of_the_method": "Dynamic Weight Grafting, arXiv 2506.20746, https://arxiv.org/abs/2506.20746",
           "run": ld(rdir, "add_run.json") if os.path.exists(os.path.join(rdir, tag + "add_run.json")) else None}
    stored = {w: {n: ld(bdir, f"{n.replace('_', f'_w{w}_f')}.json") for n in VS + RS} for w in worlds}
    bare = {w: ld(bdir, f"bare_w{w}.json") for w in worlds}
    mapped = {w: {n: ld(rdir, f"map_{n.replace('_', f'_w{w}_f')}.json")["forced"] for n in VS + RS} for w in worlds}
    mmeta = {w: ld(rdir, f"map_meta_w{w}.json")["forced"] for w in worlds}

    if have("A1"):
        cells, over, distinct = {}, {"chat": {}, "raw": {}}, {}
        for w in worlds:
            c, o, distinct[f"w{w}"] = a1(w, ld(rdir, f"add_A1_w{w}.json"))
            cells.update(c)
            for f in over:
                over[f].update(o[f])
        res["A1"] = {"label": label(list(over["chat"].values()), LINES["hi"], LINES["lo"], ("READ BY A QUESTION", "NOT READ BY A QUESTION")),
                     "over_better_R": {f: outs(x) for f, x in over.items()}, "cells": cells, "distinct_first_tokens": distinct}
    else:
        res["A1"] = "not run"

    if have("A2"):
        cells, cs, dF, dS, dS0, few = {}, {}, {}, {}, {}, []
        for w in worlds:
            R = ld(rdir, f"add_A2_w{w}.json")
            assert R["meta"] == mmeta[w]
            st = {n: stored[w][n]["free"]["N"] for n in VS + RS}
            st["bare"] = bare[w]["free"]["none_by_hand"]
            q, qs = a2(w, R, st)
            for n in q:
                cells[f"w{w}:{n}"] = outs(q[n])
            for n in qs:
                cs[f"w{w}:{n}"] = outs(qs[n])
            for v in VS:
                dF[f"w{w}:{v}"] = q[v]["F"] - better(q, "F")
                for src, dst in ((q, dS), (qs, dS0)):
                    sp = {n: src[n]["specific"] for n in VS + RS}
                    rb = [sp[r] for r in RS if sp[r] is not None]
                    dst[f"w{w}:{v}"] = None if sp[v] is None else (sp[v] - max(rb, key=lambda x: x.v)) if rb else sp[v]
                if q[v]["n_named"] < LINES["specific_min"]:
                    few.append(f"w{w}:{v}")
        rest = [d for k, d in dS.items() if k not in few and d is not None]
        lab_s = label(rest, LINES["specific_hi"], LINES["specific_lo"], ("SPECIFIC", "NOT SPECIFIC")) if rest else ""
        if few:
            lab_s = "NOT READABLE on " + ", ".join(few) + (" (fewer than 20 replies name a pool value); on the rest: " + lab_s if rest else " (fewer than 20 replies name a pool value)")
        res["A2"] = {"label_free": label(list(dF.values()), LINES["hi"], LINES["lo"], ("SAID WITH EXAMPLES", "NOT SAID WITH EXAMPLES")),
                     "F_over_better_R": outs(dF), "cells": cells, "not_readable_for_specific": few,
                     "label_specific": lab_s,
                     "specific_over_better_R": {k: (d.out() if d is not None else None) for k, d in dS.items()},
                     "stored_chat_replies": {"cells": cs, "specific_over_better_R": {k: (d.out() if d is not None else None) for k, d in dS0.items()}}}
    else:
        res["A2"] = "not run"

    cov = {}
    for w in worlds:
        cov.update(a3(w, {v: stored[w][v]["forced"] for v in VS}, mapped[w], mmeta[w]))
    res["A3"] = {"cells": cov, "in_between_above_zero": sum(x["in_between"]["lo"] > 0 for x in cov.values()),
                 "back_from_last_above_zero": sum(x["back_from_last"]["lo"] > 0 for x in cov.values()),
                 "last_added_to_name_above_zero": sum(x["last_added_to_name"]["lo"] > 0 for x in cov.values())}

    if have("A4"):
        cells, ratios, scaled, over, offs, AV, already, targets = {}, {}, {}, {}, [], {}, {}, {}
        for w in worlds:
            R = ld(rdir, f"add_A4_w{w}.json")
            assert R["meta"] == mmeta[w]
            c, ratios[f"w{w}"], s, o, off, av, already[f"w{w}"] = a4(w, R, mapped[w])
            targets[f"w{w}"] = R["target"]
            cells.update(c), scaled.update(s), over.update(o), offs.append(off), AV.update(av)
        lab = label(list(over.values()), LINES["hi"], LINES["lo"], ("THE NULL HOLDS AT V'S SIZE", "A MATTER OF SIZE"))
        res["A4"] = {"label": lab if max(offs) <= LINES["push_off"] else f"NOT READABLE (a scaled R's push ends {100 * max(offs):.0f}% from its target); on the numbers alone: " + lab,
                     "V_over_better_scaled_R": outs(over), "V_A_N": AV, "scaled": scaled, "cells": cells, "push_V_over_R": ratios, "target": targets,
                     "largest_distance_from_target": round(max(offs), 4), "unscaled_R_already_of_V_size": already}
    else:
        res["A4"] = "not run"
    return res


# ---------------------------------------------------------------- tables
def pc(x, ci=True):
    if x is None:
        return "none"
    return f"{100 * x['v']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]" if ci else f"{100 * x['v']:.1f}"


def tables(A, tag=""):
    o = []
    w = o.append
    w(f"# V-17c, addendum: tables (every number from the block `addendum` of `results/{tag}analysis.json`; percent; 95% bootstrap intervals over the 64 people of a world)\n")
    w("The method, weights of a fit switched on at chosen token positions, is Dynamic Weight Grafting, arXiv 2506.20746 (https://arxiv.org/abs/2506.20746).\n")
    fits = lambda cells: sorted({k.split(":")[0] for k in cells})
    if A["A1"] != "not run":
        X = A["A1"]
        w(f"## A1. A question alone, the fit at the name: **{X['label']}**\n")
        w("True value first of the 32 at the position where the reply begins. Chat question: values that share a first token share the credit "
          f"(distinct first tokens per pool: {X['distinct_first_tokens']}).\n")
        for form, what in (("chat", "the chat question"), ("raw", "the plain question, no example (no label)")):
            w(f"### {what}\n")
            w("| world | fit | first of 32 | above the three shown false | first of the vocabulary | in its first ten | median rank | V minus the better R |")
            w("|---|---|---|---|---|---|---|---|")
            for k, x in X["cells"].items():
                d = X["over_better_R"][form].get(k)
                w(f"| {k.split(':')[0]} | {k.split(':')[1]} | {pc(x['A:' + form])} | {pc(x['S:' + form], 0)} | {pc(x['first:' + form], 0)} | {pc(x['ten:' + form], 0)} | {x['median:' + form]:.0f} | {pc(d) if d else ''} |")
            w("")
    else:
        w("## A1: not run\n")
    if A["A2"] != "not run":
        X = A["A2"]
        w(f"## A2. The plain question after three answered examples, the fit at the target's name: free reply **{X['label_free']}**; the true value among named pool values **{X['label_specific']}**\n")
        w("| world | fit | free reply holds the true value | V minus the better R | reply names a pool value | of those, the true one | minus the better R | reply copies an example | first of 32 | first of the vocabulary | in its first ten | median rank |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, x in X["cells"].items():
            d, s = X["F_over_better_R"].get(k), X["specific_over_better_R"].get(k)
            w(f"| {k.split(':')[0]} | {k.split(':')[1]} | {pc(x['F'])} | {pc(d) if d else ''} | {pc(x['names_pool'], 0)} ({x['n_named']}) | {pc(x['specific'])} | {pc(s) if s else ''} | {pc(x['copies'], 0)} | {pc(x['A'])} | {pc(x['first'], 0)} | {pc(x['ten'], 0)} | {x['median']:.0f} |")
        w("\n### The same share on V-17b's stored replies to the chat question, the fit at the name (levels known before the addendum; no label)\n")
        w("| world | fit | reply holds the true value | reply names a pool value | of those, the true one | minus the better R |")
        w("|---|---|---|---|---|---|")
        Y = X["stored_chat_replies"]
        for k, x in Y["cells"].items():
            s = Y["specific_over_better_R"].get(k)
            w(f"| {k.split(':')[0]} | {k.split(':')[1]} | {pc(x['F'])} | {pc(x['names_pool'], 0)} ({x['n_named']}) | {pc(x['specific'])} | {pc(s) if s else ''} |")
        w("")
    else:
        w("## A2: not run\n")
    X = A["A3"]
    w("## A3. The cover split (stored readings; no label)\n")
    w("| fit | name alone | everywhere | everywhere but the last position | cover | given back by the last position off | the positions in between | the last position added to the name (map) |")
    w("|---|---|---|---|---|---|---|---|")
    for k, x in X["cells"].items():
        w(f"| {k} | {pc(x['A_N'], 0)} | {pc(x['A_all'], 0)} | {pc(x['A_all_but_last'], 0)} | {pc(x['cover'])} | {pc(x['back_from_last'])} | {pc(x['in_between'])} | {pc(x['last_added_to_name'])} |")
    w(f"\nIntervals above zero, of four fits: the positions in between {X['in_between_above_zero']}; the last position switched off {X['back_from_last_above_zero']}; "
      f"the last position added to the name {X['last_added_to_name_above_zero']}.\n")
    if A["A4"] != "not run":
        X = A["A4"]
        w(f"## A4. Size at the name, V beside R: **{X['label']}**\n")
        w("| world | fit | update norm, all | layers 0-13 | 14-27 | 28-41 | push at the name, all layers | 0-13 | 14-27 | 28-41 | at the read position |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, x in X["cells"].items():
            wt, p = x["weights"], x["push"]
            w(f"| {k.split(':')[0]} | {k.split(':')[1]} | {wt['all']:.2f} | {wt['L1']:.2f} | {wt['L2']:.2f} | {wt['L3']:.2f} | {pc(p['all'])} | {pc(p['L1'], 0)} | {pc(p['L2'], 0)} | {pc(p['L3'], 0)} | {pc(p['read_position'], 0)} |")
        w(f"\nPush of V over push of R (means of two fits): " + ", ".join(f"{k} {x['v']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]" for k, x in X["push_V_over_R"].items()) +
          f". R unscaled already at 90% of V's push or more: {X['unscaled_R_already_of_V_size']}.\n")
        w("| world | R fit | its own push over the target | c | push after scaling | target | A[N] unscaled | A[N] scaled |")
        w("|---|---|---|---|---|---|---|---|")
        for k, x in X["scaled"].items():
            w(f"| {k.split(':')[0]} | {k.split(':')[1]} | {x['own_push_over_target']:.2f} | {x['c']:.2f} | {pc(x['push'], 0)} | {100 * X['target'][k.split(':')[0]]:.1f} | {pc(x['unscaled_A_N'], 0)} | {pc(x['A:N'])} |")
        w("\n| fit | A[N] of V | V minus the better scaled R |")
        w("|---|---|---|")
        for k, x in X["V_over_better_scaled_R"].items():
            w(f"| {k} | {pc(X['V_A_N'][k], 0)} | {pc(x)} |")
        w("")
    else:
        w("## A4: not run\n")
    return "\n".join(o)


def selftest():
    """Made-up readings with known answers: labels and the share among named pool values."""
    Bt, fp = AN.Boot(64), np.repeat(np.arange(64), 3)
    rng = np.random.default_rng(0)
    mk = lambda p: Bt.q(fp, rng.random(192) < p)
    ok = []
    ok.append(label([mk(0.30) - mk(0.04) for _ in range(4)], 0.10, 0.05, ("YES", "NO")) == "YES")
    ok.append(label([mk(0.05) - mk(0.04) for _ in range(4)], 0.10, 0.05, ("YES", "NO")) == "NO")
    ok.append(label([mk(0.30) - mk(0.04) for _ in range(3)] + [mk(0.05) - mk(0.04)], 0.10, 0.05, ("YES", "NO")) == "IN PART")
    meta = [[i // 3, "birth", int(rng.integers(0, 32)), []] for i in range(192)]
    pool = V.POOL["birth"]
    other = lambda t: pool[(t + 1 + int(rng.integers(0, 31))) % 32]
    # a "nothing" world: replies name a pool value at random -> the share of the true one near 1/32
    rnd = said(Bt, fp, meta, [" " + pool[int(rng.integers(0, 32))] + "\nQuestion: x" for _ in meta])
    ok.append(rnd["names_pool"].v == 1.0 and rnd["specific"].v < 0.10)
    # half the replies decline, the other half name the true value 40% of the time -> specific 0.4, F 0.2
    reps = [("I do not know" if i % 2 else " " + (pool[m[2]] if rng.random() < 0.4 else other(m[2]))) for i, m in enumerate(meta)]
    s = said(Bt, fp, meta, reps)
    ok.append(abs(s["names_pool"].v - 0.5) < 1e-9 and abs(s["specific"].v - 0.4) < 0.12 and abs(s["F"].v - 0.2) < 0.06)
    # the true value after the first line break does not count
    ok.append(said(Bt, fp, meta, ["\n" + pool[m[2]] for m in meta])["F"].v == 0.0)
    print("selftest", sum(ok), "of", len(ok), ok)
    assert all(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--worlds", default="1,2")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    res = run(a.tag, [int(x) for x in a.worlds.split(",")])
    path = os.path.join(HERE, "results", a.tag + "analysis.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    assert "addendum" not in R, "the addendum is in the analysis already"
    led = json.load(open(C.LEDGER)) if os.path.exists(C.LEDGER) else []
    res["gpu_seconds"] = round(sum(x["secs"] for x in led if x["job"].startswith("add:")), 1)
    R["addendum"] = res
    R["gpu_seconds_with_addendum"] = round(sum(x["secs"] for x in led), 1)
    json.dump(R, open(path, "w"), indent=1)
    open(os.path.join(HERE, "results", a.tag + "tables_addendum.md"), "w").write(tables(res, a.tag))
    for k in ("A1", "A2", "A4"):
        print(k, res[k] if res[k] == "not run" else {x: y for x, y in res[k].items() if x.startswith("label")})
    print("A3", {k: res["A3"][k] for k in res["A3"] if k != "cells"})


if __name__ == "__main__":
    main()
