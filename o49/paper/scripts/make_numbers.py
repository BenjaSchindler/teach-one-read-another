"""Write generated/numbers.tex (every number the prose uses, as \\N{key}),
generated/numbers.txt (the same, readable) and the LaTeX tables.

Run from anywhere: python3 scripts/make_numbers.py
"""
from pathlib import Path
import o49data as D

OUT = Path(__file__).resolve().parents[1] / "generated"
OUT.mkdir(exist_ok=True)
NUM = {}


# ----- formatting ----------------------------------------------------------

def _neg(s):
    return s.replace("-", "$-$") if s.startswith("-") else s


def p1(x):
    """A share as percent, or a difference of shares as points, one decimal."""
    s = f"{100 * x:.1f}"
    if s == "-0.0":
        s = "0.0"
    return _neg(s)


def r2(x):
    s = f"{x:.2f}"
    if s == "-0.00":
        s = "0.00"
    return _neg(s)


def f1(x):
    return _neg(f"{x:.1f}")


def ci(d, fmt=p1):
    return f"[{fmt(d['lo'])}, {fmt(d['hi'])}]"


def vci(d, fmt=p1):
    return f"{fmt(d['v'])} {ci(d, fmt)}"


def lst(items):
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def thousands(x, dec=0):
    s = f"{x:,.{dec}f}"
    return s.replace(",", "{,}")


def put(key, value):
    assert key not in NUM, key
    NUM[key] = str(value)


def put_set(prefix, values, fmt=p1):
    """min, max, the list in file order, and 'min to max'."""
    values = list(values)
    put(prefix + ".min", fmt(min(values)))
    put(prefix + ".max", fmt(max(values)))
    put(prefix + ".list", lst(fmt(v) for v in values))
    lo, hi = fmt(min(values)), fmt(max(values))
    put(prefix + ".rng", lo if lo == hi else f"{lo} to {hi}")


def uniq_R(fits, field):
    """The null fits' levels, each null fit counted once per world."""
    seen, out = set(), []
    for f in fits:
        if f["world"] in seen:
            continue
        seen.add(f["world"])
        out += [r["v"] for r in f[field]]
    return out


# ----- per model -----------------------------------------------------------

def per_model():
    all_aN, all_R, all_dN, all_first = [], [], [], []
    n_fits = 0
    for m in D.MODELS:
        mk = m["key"]
        test = m["main"]
        a = D.load(test)
        fits = D.main_fits(test)
        put(f"{mk}.name", m["name"])
        put(f"{mk}.nV", len(fits))
        worlds = sorted({f["world"] for f in fits})
        put(f"{mk}.nworlds", len(worlds))
        put(f"{mk}.worlds", lst(str(w) for w in worlds))
        put(f"{mk}.nR", sum(f["n_R"] for f in fits if f["seed"] == 0))
        put_set(f"{mk}.took", [f["took"]["v"] for f in fits])
        put_set(f"{mk}.aN", [f["aN"]["v"] for f in fits])
        put_set(f"{mk}.rN", uniq_R(fits, "aN_R"))
        put_set(f"{mk}.dN", [f["dN"]["v"] for f in fits])
        put(f"{mk}.dN.cilist", lst(vci(f["dN"]) for f in fits))
        put(f"{mk}.dN.lomin", p1(min(f["dN"]["lo"] for f in fits)))
        put(f"{mk}.dN.mean", p1(sum(f["dN"]["v"] for f in fits) / len(fits)))
        put(f"{mk}.dN.nten", sum(1 for f in fits if f["dN"]["v"] >= 0.10))
        put_set(f"{mk}.wo", [f["wo"]["v"] for f in fits])
        put_set(f"{mk}.woV", [f["wo_V"]["v"] for f in fits])
        put_set(f"{mk}.woR", uniq_R(fits, "wo_R"))
        put_set(f"{mk}.span", [f["span"]["v"] for f in fits])
        put_set(f"{mk}.freeV", [f["free_V"]["v"] for f in fits])
        put_set(f"{mk}.freeR", uniq_R(fits, "free_R"))
        put_set(f"{mk}.free", [f["free"]["v"] for f in fits])
        put(f"{mk}.free.cilist", lst(vci(f["free"]) for f in fits))
        put(f"{mk}.free.nabove", sum(1 for f in fits if f["free"]["lo"] > 0))
        put(f"{mk}.free.nfive", sum(1 for f in fits if f["free"]["v"] >= 0.05))
        put(f"{mk}.free.nten", sum(1 for f in fits if f["free"]["v"] >= 0.10))
        put_set(f"{mk}.allV", [f["all_V"]["v"] for f in fits])
        put_set(f"{mk}.allR", uniq_R(fits, "all_R"))
        put_set(f"{mk}.all", [f["all"]["v"] for f in fits])
        put(f"{mk}.all.cilist", lst(vci(f["all"]) for f in fits))
        put(f"{mk}.all.nten", sum(1 for f in fits if f["all"]["v"] >= 0.10))
        put(f"{mk}.nless", sum(1 for f in fits if f["all_V"]["v"] < f["aN"]["v"]))
        # share of the value-loss fit's gain: against the better null (point values), and the
        # file's version against the mean of the nulls (with intervals) for the appendix
        put_set(f"{mk}.ratio", [f["ratio_b"] for f in fits], r2)
        put_set(f"{mk}.ratioM", [f["ratio_M"]["v"] for f in fits], r2)
        put(f"{mk}.ratioM.cilist", lst(vci(f["ratio_M"], r2) for f in fits))
        put_set(f"{mk}.fshare", [f["free_share_b"] for f in fits], r2)
        put(f"{mk}.rN.mean", p1(sum(uniq_R(fits, "aN_R")) / len(uniq_R(fits, "aN_R"))))
        put(f"{mk}.span.cilist", lst(vci(f["span"]) for f in fits))
        tw = {f["world"]: f for f in fits}
        put_set(f"{mk}.TaN", [tw[w]["T_aN"]["v"] for w in worlds])
        put_set(f"{mk}.Tall", [tw[w]["T_all"]["v"] for w in worlds])
        put_set(f"{mk}.Two", [tw[w]["T_wo"]["v"] for w in worlds])
        put_set(f"{mk}.Tfree", [tw[w]["T_free"]["v"] for w in worlds])
        put_set(f"{mk}.SV", [f["S_V"]["v"] for f in fits])
        put_set(f"{mk}.SR", uniq_R(fits, "S_R"))
        put_set(f"{mk}.J4N", [f["J4_N"]["v"] for f in fits])
        put_set(f"{mk}.J4wo", [f["J4_woN"]["v"] for f in fits])
        put_set(f"{mk}.J4all", [f["J4_all"]["v"] for f in fits])
        put_set(f"{mk}.pv.rN", [f["pv_rN_b"] for f in fits], r2)
        put_set(f"{mk}.pv.sN", [f["pv_sN_b"] for f in fits], r2)
        put_set(f"{mk}.pvM.rN", [f["pv"]["r_N"]["v"] for f in fits], r2)
        put_set(f"{mk}.pvM.sN", [f["pv"]["s_N"]["v"] for f in fits], r2)
        put_set(f"{mk}.topN", [f["top_N"]["v"] for f in fits])
        put_set(f"{mk}.FverdictN", [f["Fverdict_N"]["v"] for f in fits])
        put_set(f"{mk}.FdeclineN", [f["Fdecline_N"]["v"] for f in fits])
        put_set(f"{mk}.bareA", [tw[w]["bare_A"]["v"] for w in worlds])
        put_set(f"{mk}.bareF", [tw[w]["bare_F"]["v"] for w in worlds])
        if "Fall_V" in fits[0]:
            put_set(f"{mk}.FallV", [f["Fall_V"]["v"] for f in fits])
            put_set(f"{mk}.FverdictAll", [f["Fverdict_all"]["v"] for f in fits])
        for block, name in (("record", "record"), ("without_name", "wo"),
                            ("span_alone", "span"), ("free_name", "free"),
                            ("everywhere", "all")):
            put(f"{mk}.lab.{name}", a[block]["label"].lower())
        put(f"{mk}.lab.ratio", a["ratio"]["T17_0"]["label"].lower())
        put(f"{mk}.lab.pv", a["place_verdict"]["label"].lower())
        put(f"{mk}.spread.aN", p1(a["record"]["spread"]))
        # recipe facts from the fit records
        rec = D.fit_record(test, f"V_w{worlds[0]}_f0")
        put(f"{mk}.steps", thousands(rec["steps"]))
        put(f"{mk}.rank", rec["rank"])
        put(f"{mk}.scale", f1(rec["scale"]))
        put(f"{mk}.lr", f"{rec['lr']:g}")
        put(f"{mk}.bs", rec["bs"] * rec.get("accum", 1))
        put(f"{mk}.parts", rec.get("accum", 1))
        cf = D.code_facts()[mk]
        if "maps" in rec:
            put(f"{mk}.maps", rec["maps"])
        elif cf["layers"] and cf["maps_per_layer"]:
            # not in the fit record: the code adapts the same listed maps in every layer
            put(f"{mk}.maps", cf["layers"] * cf["maps_per_layer"])
        else:
            put(f"{mk}.maps", "n/a")
        put(f"{mk}.dtype", "bfloat16" if cf["bf16"] else "not stated")
        put(f"{mk}.ckpt", rec.get("ckpt", 0))
        put(f"{mk}.fitsecs", thousands(rec["secs"]))
        trec = D.fit_record(test, f"T_w{worlds[0]}_f0")
        put(f"{mk}.Tsteps", trec["snap"] if trec["snap"] else trec["steps"])
        put(f"{mk}.Tbs", trec["bs"])
        if "last_loss" in trec:
            put(f"{mk}.Tloss", f"{trec['last_loss']:.4f}")
        put(f"{mk}.Tpasses", f"{(trec['snap'] or trec['steps']) * trec['bs'] / trec['rows_per_pass']:g}")
        put(f"{mk}.passes", f"{rec['steps'] * rec['bs'] * rec.get('accum', 1) / 2 / rec['rows_per_pass']:g}")
        # known facts
        k = D.known(mk)
        put(f"{mk}.known.asked", thousands(k["asked"]))
        put(f"{mk}.known.right", thousands(k["answered_right"]))
        put(f"{mk}.known.kept", k.get("kept", k["answered_right"]))
        put(f"{mk}.known.acc", r2(k["all"]["accuracy"]))
        put(f"{mk}.known.true", r2(k["all"]["true_right"]))
        put(f"{mk}.known.false", r2(k["all"]["false_right"]))
        put(f"{mk}.known.median", r2(k["all"]["accuracy_at_median"]))
        put(f"{mk}.known.verdictfirst", p1(k["verdict_word_first"]))
        put_set(f"{mk}.knownheld", [D.fit_record(test, f"V_w{f['world']}_f{f['seed']}")["took_light"]["known_held"] for f in fits], r2)
        # thirds of the layers
        th = D.thirds(mk)
        if not th and cf["layers"]:
            put(f"{mk}.layers", cf["layers"])   # from the test's code; no analysis file has it
        if th:
            put(f"{mk}.layers", th["n_layers"])
            put(f"{mk}.th.better", "yes" if th["better"] else "no")
            for i, nm in enumerate(("first", "mid", "last")):
                put(f"{mk}.th.layers.{nm}", th["layers"][i])
                put_set(f"{mk}.thM.share.{nm}", [x["share"][i]["v"] for x in th["fits"]], r2)
                put_set(f"{mk}.th.share.{nm}", [x["share_b"][i] if th["better"] else x["share"][i]["v"] for x in th["fits"]], r2)
            put(f"{mk}.thM.share.first.cilist", lst(vci(x["share"][0], r2) for x in th["fits"]))
            for i, nm in enumerate(("all", "first", "mid", "last")):
                put(f"{mk}.thM.gain.{nm}", p1(th["mean"][i]))
                put(f"{mk}.th.gain.{nm}", p1(th["mean_b"][i] if th["better"] else th["mean"][i]))
                put_set(f"{mk}.th.gainfit.{nm}", [x["gain_b"][i] if th["better"] else x["gain"][i]["v"] for x in th["fits"]])
        # size
        if "size" in a:
            cells = a["size"]["cells"]
            vs = [k_ for k_ in cells if ":V_" in k_]
            rs = [k_ for k_ in cells if ":R_" in k_]
            ts = [k_ for k_ in cells if ":T17_" in k_]
            put_set(f"{mk}.pushV", [cells[x]["push"]["all"]["v"] for x in vs])
            put_set(f"{mk}.pushR", [cells[x]["push"]["all"]["v"] for x in rs])
            put_set(f"{mk}.pushT", [cells[x]["push"]["all"]["v"] for x in ts])
            put_set(f"{mk}.normV", [a["norms"][x][0] for x in vs], f1)
            put_set(f"{mk}.normR", [a["norms"][x][0] for x in rs], f1)
            put_set(f"{mk}.normT", [a["norms"][x][0] for x in ts], f1)
            put_set(f"{mk}.VoverR", [v["v"] for v in a["size"]["V_over_R"].values()], r2)
        all_aN += [f["aN"]["v"] for f in fits]
        all_R += uniq_R(fits, "aN_R")
        all_dN += [f["dN"]["v"] for f in fits]
        n_fits += len(fits)
    extra = D.extra_m2_fits()
    put("m2x.n", len(extra))
    put_set("m2x.aN", [f["aN"]["v"] for f in extra])
    put_set("m2x.dN", [f["dN"]["v"] for f in extra])
    put_set("m2x.rN", uniq_R(extra, "aN_R"))
    put_set("m2x.wo", [f["wo"]["v"] for f in extra])
    put_set("m2x.woV", [f["wo_V"]["v"] for f in extra])
    put_set("m2x.allV", [f["all_V"]["v"] for f in extra])
    m2all = D.main_fits("17b") + extra
    put("m2all.n", len(m2all))
    put("m2all.nworlds", len({f["world"] for f in m2all}))
    put_set("m2all.aN", [f["aN"]["v"] for f in m2all])
    put_set("m2all.dN", [f["dN"]["v"] for f in m2all])
    put("m2all.dN.mean", p1(sum(f["dN"]["v"] for f in m2all) / len(m2all)))
    m2r = [f for f in m2all if "ratio_b" in f]
    put_set("m2all.ratio", [f["ratio_b"] for f in m2r], r2)
    put("m2all.nratio", len(m2r))
    put_set("m2all.rN", uniq_R(D.main_fits("17b"), "aN_R") + uniq_R(extra, "aN_R"))
    all_aN += [f["aN"]["v"] for f in extra]
    all_R += uniq_R(extra, "aN_R")
    all_dN += [f["dN"]["v"] for f in extra]
    n_fits += len(extra)
    put("all.nV", n_fits)
    put("all.nR", len(all_R))
    put_set("all.aN", all_aN)
    put_set("all.rN", all_R)
    put("all.rN.mean", p1(sum(all_R) / len(all_R)))
    put_set("all.dN", all_dN)
    put("all.aN.minr", f"{100 * min(all_aN):.0f}")
    put("all.aN.maxr", f"{100 * max(all_aN):.0f}")
    put("all.nabove", sum(1 for m in D.MODELS for f in D.main_fits(m["main"]) if f["dN"]["lo"] > 0)
        + sum(1 for f in extra if f["dN"]["lo"] > 0))
    put("all.nmodels", len(D.MODELS))
    words = {2: "two", 4: "four", 5: "five", 6: "six", 7: "seven"}
    put("all.nmodels.word", words[len(D.MODELS)])
    put("all.ndev.word", words[len({m["repo"].split("/")[0] for m in D.MODELS})])
    full = [m for m in D.MODELS if D.load(m["main"])["record"]["label"] == "WRITTEN AT THE NAME"]
    part = [m for m in D.MODELS if D.load(m["main"])["record"]["label"] == "IN PART"]
    if len(full) + len(part) != len(D.MODELS):
        raise SystemExit("a model's record label is neither WRITTEN AT THE NAME nor IN PART; the text knows only these")
    put("all.nfull.word", words[len(full)]); put("all.npart.word", words[len(part)])
    if ({m["key"] for m in full} != {"m2", "q2", "q4", "q9", "o7"} or {m["key"] for m in part} != {"g2", "gr3"}):
        raise SystemExit("the text names the models in full and in part; the files give another split")
    every = [f for m in D.MODELS for f in D.main_fits(m["main"])] + list(extra)
    main_only = [f for m in D.MODELS for f in D.main_fits(m["main"])]
    put("all.dN.nten", sum(1 for f in every if f["dN"]["v"] >= 0.10))
    put("all.dN.nunder", sum(1 for f in every if f["dN"]["v"] < 0.10))
    put_set("all.took", [f["took"]["v"] for f in every])
    put_set("all.wo", [f["wo"]["v"] for f in every])
    put("all.wo.himax", p1(max(f["wo"]["hi"] for f in every)))
    put("all.wo.nabove", sum(1 for f in every if f["wo"]["lo"] > 0))
    put_set("all.span", [f["span"]["v"] for f in main_only])
    put("all.span.n", len(main_only))
    put("all.span.himax", p1(max(f["span"]["hi"] for f in main_only)))
    above = [(m["name"], f) for m in D.MODELS for f in D.main_fits(m["main"]) if f["span"]["lo"] > 0]
    put("all.span.nabove", len(above))
    put("all.span.above.list", lst(vci(f["span"]) for _, f in above))
    put("all.span.above.models", lst(sorted({n for n, _ in above})) if above else "none")
    put_set("all.bareA", [f["bare_A"]["v"] for f in main_only if f["seed"] == 0])
    put_set("all.bareF", [f["bare_F"]["v"] for f in main_only if f["seed"] == 0])
    put_set("all.fshare", [f["free_share_b"] for f in main_only], r2)
    put_set("small.fshare", [f["free_share_b"] for f in main_only if f["test"] in ("17b", "17d", "17g", "p1", "p1b")], r2)
    put_set("large.fshare", [f["free_share_b"] for f in main_only if f["test"] in ("17f", "17h")], r2)
    put_set("small.Tfree", [f["T_free"]["v"] for f in main_only if f["test"] in ("17b", "17d", "17g", "p1", "p1b") and f["seed"] == 0])
    put_set("large.Tfree", [f["T_free"]["v"] for f in main_only if f["test"] in ("17f", "17h") and f["seed"] == 0])
    put_set("all.SV18", [f["S_V"]["v"] for f in main_only])
    put_set("all.J4N", [f["J4_N"]["v"] for f in main_only])
    put_set("all.J4wo", [f["J4_woN"]["v"] for f in main_only])
    put_set("all.J4all", [f["J4_all"]["v"] for f in main_only])
    # the top token and the weaker reading over all scored verdict fits: P-10 part A holds them
    # for the fits whose own analysis file does not (check() made the rest equal)
    pa = D.p10()["fits"]
    def from_p10(f, what, own):
        # granite (P-1) is not in P-10's file; its own analysis file holds both readings
        return pa[D.p10_key(f)][what]["v"] if f["test"] in D.P10_FOLDER else f[own]["v"]
    put_set("all.topN", [from_p10(f, "top:N", "top_N") for f in every])
    put_set("all.SV", [from_p10(f, "S:N", "S_V") for f in every])
    put("all.nmain", len(main_only))
    # the largest gap in A[N] between the two verdict fits of one world, over every model and world
    gaps = []
    for group in [D.main_fits(m["main"]) for m in D.MODELS] + [list(extra)]:
        byw = {}
        for f in group:
            byw.setdefault(f["world"], []).append(f["aN"]["v"])
        gaps += [max(v) - min(v) for v in byw.values() if len(v) > 1]
    put("all.seedgap.max", p1(max(gaps)))
    put("all.seedgap.min", p1(min(gaps)))
    put("all.seedgap.n", len(gaps))
    put_set("all.pv.sN", [f["pv_sN_b"] for f in main_only], r2)
    put_set("all.pv.rN", [f["pv_rN_b"] for f in main_only], r2)
    put_set("all.pvM.sN", [f["pv"]["s_N"]["v"] for f in main_only], r2)
    put_set("all.pvM.rN", [f["pv"]["r_N"]["v"] for f in main_only], r2)
    put("all.pvM.rN.lomin", r2(min(f["pv"]["r_N"]["lo"] for f in main_only)))
    put("all.pvM.rN.himax", r2(max(f["pv"]["r_N"]["hi"] for f in main_only)))
    # first-third share across the four models that have the reading
    shares = []
    for m in D.MODELS:
        th = D.thirds(m["key"])
        if th:
            shares += [x["share_b"][0] if th["better"] else x["share"][0]["v"] for x in th["fits"]]
    put_set("all.th.first", shares, r2)
    put("all.th.nfits", len(shares))
    put("all.th.nmodels.word", words[sum(1 for m in D.MODELS if D.thirds(m["key"]))])
    sh_ci = [x["share"][0] for m in D.MODELS if D.thirds(m["key"]) for x in D.thirds(m["key"])["fits"]]
    put("all.thM.first.lomin", r2(min(d["lo"] for d in sh_ci)))
    put("all.thM.first.himax", r2(max(d["hi"] for d in sh_ci)))
    withratio = [f for f in every if "ratio_b" in f]
    put_set("all.ratio", [f["ratio_b"] for f in withratio], r2)
    put("all.nratio", len(withratio))
    put("all.ratioM.lomin", r2(min(f["ratio_M"]["lo"] for f in withratio)))
    put("all.ratioM.himax", r2(max(f["ratio_M"]["hi"] for f in withratio)))
    put_set("all.TaN", [f["T_aN"]["v"] for f in withratio if f["seed"] == 0])
    put_set("all.Tall", [f["T_all"]["v"] for f in main_only if f["seed"] == 0])
    # lines fixed before the runs (the same in every main test)
    ln = D.load("17b")["lines"]
    put("line.took", r2(ln["took"]))
    put("line.written", f"{100 * ln['written']:.0f}")
    put("line.notwritten", f"{100 * ln['not_written']:.0f}")
    put("line.nothing", f"{100 * ln['nothing_left']:.0f}")
    put("line.span", f"{100 * ln['span']:.0f}")
    put("line.said", f"{100 * ln['said']:.0f}")
    put("line.notsaid", f"{100 * ln['not_said']:.0f}")
    for m in D.MODELS:
        if D.load(m["main"])["lines"] != ln and m["main"] != "17b":
            raise SystemExit(f"lines differ in {m['main']}")


# ----- V-17: world 0, the dev recipes, the bare model's lean ----------------

def v17():
    a = D.load("17")
    c1 = a["c1"]
    put_set("w0.all.V", c1["V"])
    put_set("w0.all.R", c1["R"])
    put_set("w0.all.T", c1["T"])
    put("w0.dmin", p1(c1["d_min"]))
    put("w0.dmax", p1(c1["d_max"]))
    put_set("w0.took", c1["took"])
    put_set("w0.aN", [a["fits"][f]["mA:N"]["v"] for f in ("V_0", "V_1")])
    put_set("w0.rN", [a["fits"][f]["mA:N"]["v"] for f in ("R_0", "R_1")])
    put_set("w0.wo", [a["fits"][f]["mA:all-N"]["v"] for f in ("V_0", "V_1")])
    put_set("w0.F.V", [a["fits"][f]["F"]["v"] for f in ("V_0", "V_1")])
    put_set("w0.F.T", [a["fits"][f]["F"]["v"] for f in ("T_0", "T_1")])
    put_set("w0.verdictword", [a["fits"][f]["verdict_word"]["v"] for f in ("V_0", "V_1", "R_0", "R_1")])
    # the dev recipes (world 99; fit records, not the analysis file)
    recs = {}
    for n in ("dev_V", "pA_V", "pB1_V", "pB4_V", "pD_V", "pC_C", "s2_V"):
        r = D.fit_record("17", f"{n}_w99_f0")
        took = [c["took"] for c in r["checks"]]
        passes = r["steps"] * (r.get("accum") or 1) * r["bs"] / r["rows_per_pass"]
        recs[n] = dict(r=r, took=took, passes=passes)
    nomix = [recs[n] for n in ("dev_V", "pA_V", "pB1_V", "pB4_V", "pD_V")]
    put("dev.n", len(nomix))
    put("dev.took.min", r2(min(min(x["took"]) for x in nomix)))
    put("dev.took.max", r2(max(max(x["took"]) for x in nomix)))
    put("dev.passes.min", f1(min(x["passes"] for x in nomix)))
    put("dev.passes.max", f"{max(x['passes'] for x in nomix):.0f}")
    put("dev.ctrl.took", r2(recs["pC_C"]["took"][-1]))        # at the end of the fit
    put("dev.ctrl.took.peak", r2(max(recs["pC_C"]["took"])))
    put("dev.ctrl.took.list", lst(r2(x) for x in recs["pC_C"]["took"]))
    put("dev.ctrl.passes", f"{recs['pC_C']['passes']:.0f}")
    put("dev.mix.took", lst(r2(t) for t in recs["s2_V"]["took"]))
    put("dev.mix.last", r2(recs["s2_V"]["took"][-1]))
    put("dev.mix.passes", f"{recs['s2_V']['passes'] / 2:.0f}")
    put("dev.mix.known", " to ".join(r2(x) for x in (
        min(c["known_held"] for c in recs["s2_V"]["r"]["checks"]),
        max(c["known_held"] for c in recs["s2_V"]["r"]["checks"]))))
    rec0 = D.fit_record("17", "V_w0_f0")
    put("w0.steps", rec0["steps"])
    return recs


# ----- V-17c: growth, the map, the addendum --------------------------------

def v17c():
    c = D.load("17c")
    g = c["grow"]
    steps = [str(s) for s in g["snaps"]]
    for s in steps:
        put_set(f"c.aN.{s}", [g["record"][f]["A_N"][s]["v"] for f in ("V_0", "V_1")])
        put_set(f"c.took.{s}", [g["took"][f"{f}@{s}"]["v"] for f in ("V_0", "V_1")])
        put(f"c.rN.{s}", p1(g["snapshots"][s]["R_0"]["A:N"]["v"]))
        put_set(f"c.dN.{s}", [g["snapshots"][s][f]["A:N"]["V_minus_R"]["v"] for f in ("V_0", "V_1")])
        put_set(f"c.share.{s}", [g["snapshots"][s][f]["share_equal_exposure"]["share"]["v"] for f in ("V_0", "V_1")], r2)
        put_set(f"c.all.{s}", [g["snapshots"][s][f]["A:all"]["V"]["v"] for f in ("V_0", "V_1")])
        put_set(f"c.wo.{s}", [g["snapshots"][s][f]["A:all-N"]["V"]["v"] for f in ("V_0", "V_1")])
        put_set(f"c.free.{s}", [g["snapshots"][s][f]["F:N"]["V_minus_R"]["v"] for f in ("V_0", "V_1")])
        put(f"c.exposures.{s}", f"{int(s) / 48:g}")
    put("c.R.took.last", p1(g["took"]["R_0@3264"]["v"]))
    put("c.label", g["record"]["label"].lower())
    put("c.bareA", p1(g["bare"]["A:none"]["v"]))
    for s in [str(x) for x in g["t_snaps"]]:
        put(f"c.T.aN.{s}", p1(g["T"][s]["A:N"]["v"]))
        put(f"c.T.wo.{s}", p1(g["T"][s]["A:all-N"]["v"]))
        put(f"c.T.all.{s}", p1(g["T"][s]["A:all"]["v"]))
    put_set("c.T.wo.late", [g["T"][str(x)]["A:all-N"]["v"] for x in g["t_snaps"] if x >= 204])
    un = c["exploratory"]["update_norms"]
    for f, name in (("V_w3_f0", "V0"), ("V_w3_f1", "V1"), ("R_w3_f0", "R0")):
        for s in ("816", "3264"):
            put(f"c.norm.{name}.{s}", f1(un[f"{f}_s{s}"][0]))
    es = c["exploratory_size"]["cells"]
    for f, name in (("V_w3_f0", "V0"), ("V_w3_f1", "V1")):
        put(f"c.push.{name}.3264", f"{100 * es[f + '_s3264']['push']['all']['v']:.0f}")
        put(f"c.push.{name}.816", f"{100 * es[f + '_s816']['push']['all']['v']:.0f}")
        put(f"c.scaled.{name}.3264x04", p1(es[f + "_s3264"]["A_N_scaled"]["0.4"]["v"]))
        put(f"c.scaled.{name}.816x26", p1(es[f + "_s816"]["A_N_scaled"]["2.6"]["v"]))
        put(f"c.first.{name}.3264", p1(es[f + "_s3264"]["A_N_L1"]["v"]))
    # the map (worlds 1 and 2, V-17b's adapters)
    m = c["map"]
    for cfg, name in (("N+E", "last"), ("N+VPOS", "vpos"), ("N+rest@L1", "restL1"),
                      ("N+rest@L2", "restL2"), ("N+rest@L3", "restL3"),
                      ("N@L1", "NL1"), ("N@L2", "NL2"), ("N@L3", "NL3"),
                      ("N1", "N1"), ("N2", "N2"), ("N+PRE", "pre"), ("N+Q1", "q1"),
                      ("N+Q2", "q2"), ("N+TPL", "tpl"), ("N+STEM", "stem")):
        put(f"map.kept.{name}", r2(m["mean_kept"][cfg]))
        put(f"map.gain.{name}", p1(m["mean_gain"][cfg]))
    put("map.gain.N", p1(m["mean_gain"]["N"]))
    others = [m["mean_kept"][x] for x in ("N+PRE", "N+Q1", "N+Q2", "N+TPL", "N+VPOS", "N+STEM")]
    put("map.kept.others.rng", f"{r2(min(others))} to {r2(max(others))}")
    put_set("map.last.perfit", [m["cells"][k]["N+E"]["gain"]["v"] for k in m["cells"]])
    put_set("map.kept.last.perfit", [m["cells"][k]["N+E"]["kept"]["v"] for k in m["cells"]], r2)
    put_set("map.N.perfit", [m["cells"][k]["N"]["gain"]["v"] for k in m["cells"]])
    # addendum
    ad = c["addendum"]
    put("a1.label", ad["A1"]["label"].lower())
    put_set("a1.chat", [d["v"] for d in ad["A1"]["over_better_R"]["chat"].values()])
    put_set("a1.raw", [d["v"] for d in ad["A1"]["over_better_R"]["raw"].values()])
    put("a1.chat.nten", sum(1 for d in ad["A1"]["over_better_R"]["chat"].values() if d["v"] >= 0.10))
    cells = ad["A1"]["cells"]
    V = [k for k in cells if ":V_" in k]
    R = [k for k in cells if ":R_" in k]
    put_set("a1.chat.V", [cells[k]["A:chat"]["v"] for k in V])
    put_set("a1.chat.R", [cells[k]["A:chat"]["v"] for k in R])
    put_set("a1.raw.V", [cells[k]["A:raw"]["v"] for k in V])
    put_set("a1.raw.R", [cells[k]["A:raw"]["v"] for k in R])
    put_set("a1.rawfirst.V", [cells[k]["first:raw"]["v"] for k in V])
    put_set("a1.rawfirst.R", [cells[k]["first:raw"]["v"] for k in R])
    put_set("a1.chatfirst.V", [cells[k]["first:chat"]["v"] for k in V])
    put_set("a1.chatfirst.R", [cells[k]["first:chat"]["v"] for k in R])
    put("a1.rawmedian.V", f"{min(cells[k]['median:raw'] for k in V):.0f} to {max(cells[k]['median:raw'] for k in V):.0f}")
    put("a1.rawmedian.R", f"{thousands(min(cells[k]['median:raw'] for k in R))} to {thousands(max(cells[k]['median:raw'] for k in R))}")
    put("a1.rawmedian.bare", lst(f"{cells[k]['median:raw']:.0f}" for k in cells if "bare" in k))
    a2 = ad["A2"]
    put("a2.label", a2["label_free"].lower())
    c2 = a2["cells"]
    V = [k for k in c2 if ":V_" in k]
    R = [k for k in c2 if ":R_" in k]
    B = [k for k in c2 if "bare" in k]
    put_set("a2.F.V", [c2[k]["F"]["v"] for k in V])
    put_set("a2.F.R", [c2[k]["F"]["v"] for k in R])
    put_set("a2.F.d", [d["v"] for d in a2["F_over_better_R"].values()])
    put_set("a2.first.V", [c2[k]["first"]["v"] for k in V])
    put_set("a2.ten.V", [c2[k]["ten"]["v"] for k in V])
    put_set("a2.ten.R", [c2[k]["ten"]["v"] for k in R])
    put_set("a2.copies.bare", [c2[k]["copies"]["v"] for k in B])
    sc = a2["stored_chat_replies"]["cells"]
    put_set("a2.spec.V", [sc[k]["specific"]["v"] for k in sc if ":V_" in k])
    put_set("a2.spec.R", [sc[k]["specific"]["v"] for k in sc if ":R_" in k])
    put("a2.spec.n", f"{min(sc[k]['n_named'] for k in sc if ':V_' in k)} to {max(sc[k]['n_named'] for k in sc if ':V_' in k)}")
    a3 = ad["A3"]["cells"]
    put_set("a3.cover", [a3[k]["cover"]["v"] for k in a3])
    put_set("a3.last", [a3[k]["back_from_last"]["v"] for k in a3])
    put_set("a3.between", [a3[k]["in_between"]["v"] for k in a3])
    put("a3.between.nabove", sum(1 for k in a3 if a3[k]["in_between"]["lo"] > 0))
    put("a3.last.nabove", sum(1 for k in a3 if a3[k]["back_from_last"]["lo"] > 0))
    put("a3.n", len(a3))
    a4 = ad["A4"]
    put("a4.label", a4["label"].lower())
    put_set("a4.d", [d["v"] for d in a4["V_over_better_scaled_R"].values()])
    put_set("a4.scaledR", [a4["scaled"][k]["A:N"]["v"] for k in a4["scaled"]])
    put_set("a4.normV", [a4["cells"][k]["weights"]["all"] for k in a4["cells"] if ":V_" in k], f1)
    put_set("a4.normR", [a4["cells"][k]["weights"]["all"] for k in a4["cells"] if ":R_" in k], f1)
    put_set("a4.pushV", [a4["cells"][k]["push"]["all"]["v"] for k in a4["cells"] if ":V_" in k])
    put_set("a4.pushR", [a4["cells"][k]["push"]["all"]["v"] for k in a4["cells"] if ":R_" in k])


# ----- V-17e: fresh false values and the recipes that do not take ------------

def v17e():
    e = D.load("17e")
    fits = e["fits"]
    for arm in ("V", "F", "K", "S"):
        keys = e["arms"][arm]["fits"]
        put_set(f"e.{arm}.took", [fits[k]["took:all"]["v"] for k in keys])
        put_set(f"e.{arm}.aN", [fits[k]["A:N"]["v"] for k in keys])
        put_set(f"e.{arm}.dN", [e["over_R"]["A:N"][k]["v"] for k in keys])
        put_set(f"e.{arm}.S", [fits[k]["S:N"]["v"] for k in keys])
        put(f"e.{arm}.ntook", e["arms"][arm]["n_took"])
        put(f"e.{arm}.n", len(keys))
        recs = [D.fit_record("17e", f"{arm}_{k.split(':')[0]}_f{k[-1]}") for k in keys]
        put(f"e.{arm}.loss", " to ".join(r2(x) for x in (min(r["loss_end"] for r in recs), max(r["loss_end"] for r in recs))))
        put_set(f"e.{arm}.known", [fits[k]["known_held"] for k in keys], r2)
    put_set("e.R.aN", [fits[k]["A:N"]["v"] for k in ("w6:R_0", "w7:R_0")])
    put_set("e.R.known", [fits[k]["known_held"] for k in ("w6:R_0", "w7:R_0")], r2)
    recs = [D.fit_record("17e", f"R_w{w}_f0") for w in (6, 7)]
    put("e.R.loss", lst(r2(r["loss_end"]) for r in recs))
    fv = e["F_against_V"]
    put("e.FV.w6", vci(fv["by_world"]["w6"]))
    put("e.FV.w7", vci(fv["by_world"]["w7"]))
    put("e.FV.margin", p1(fv["margin"]))
    put("e.F.low.took", vci(fits["w6:F_0"]["took:all"]))
    put("e.bareknown", p1(e["bare_known"]["w6"]))
    s1 = [D.fit_record("17e", f"S1_f{s}") for s in (0, 1)]
    put("e.S1.took", lst(r2(max(c["took"] for c in r["checks"])) for r in s1))
    put("e.S1.steps", lst(str(r["steps"]) for r in s1))
    put("e.norecipe.n", int(NUM["dev.n"]) + 2)


# ----- V-17h: 4B against 9B -------------------------------------------------

def v17h():
    t = D.load("17h")["trend"]
    for rd, nm in (("free_name", "free"), ("everywhere", "all")):
        put(f"tr.{nm}.q9", p1(t[rd]["mean_9B"]))
        put(f"tr.{nm}.q4", p1(t[rd]["mean_4B"]))
        put(f"tr.{nm}.diff", p1(t[rd]["difference"]))
        put(f"tr.{nm}.margin", p1(t[rd]["margin"]))
        put(f"tr.{nm}.paired", vci(t["paired"][f"w4:{rd}"]["difference"]))
    put("tr.aN.q9", p1(t["paired"]["w4:A:N"]["gain_9B"]["v"]))
    put("tr.aN.q4", p1(t["paired"]["w4:A:N"]["gain_4B"]["v"]))
    put("tr.aN.paired", vci(t["paired"]["w4:A:N"]["difference"]))
    f = D.main_fits("17f")
    w5 = [x for x in f if x["world"] == 5]
    w4 = [x for x in f if x["world"] == 4]
    put("q4.all.w5", lst(p1(x["all"]["v"]) for x in w5))
    put("q4.all.w4", lst(p1(x["all"]["v"]) for x in w4))
    put("q4.allV.w4", lst(p1(x["all_V"]["v"]) for x in w4))
    put("q4.aN.w4", lst(p1(x["aN"]["v"]) for x in w4))
    put("q4.dN.w4", lst(p1(x["dN"]["v"]) for x in w4))
    g = D.main_fits("17g")
    put("g2.dN.w5", lst(p1(x["dN"]["v"]) for x in g if x["world"] == 5))
    put("g2.dN.w4", lst(p1(x["dN"]["v"]) for x in g if x["world"] == 4))
    w5g = [x["dN"]["v"] for x in g if x["world"] == 5]
    put("g2.seedgap.w5", p1(abs(w5g[0] - w5g[1])))
    # gemma: the reference at 17 passes, beside
    a = D.load("17g")
    put_set("g2.ratioTb", [c["ratio"]["v"] for c in a["ratio"]["Tb_0"]["cells"].values()], r2)
    tb = a["ratio"]["Tb_0"]["cells"]
    put("g2.TbaN", lst(p1(tb[k]["T_at_name"]["v"]) for k in ("w4:V_0", "w5:V_0")))
    grec = D.fit_record("17g", "T_w4_f0")
    put("g2.Tmatched.passes", f"{grec['snap'] * grec['bs'] / grec['rows_per_pass']:g}")


# ----- P-10 part A: the null split by what the shuffle left (added after the result) ----

P10_MODELS = [("m2", "MiniCPM5-2B"), ("q2", "Qwen3.5-2B"), ("g2", "gemma-4-E2B"),
              ("q4", "Qwen3.5-4B"), ("q9", "Qwen3.5-9B"), ("all", "all")]


def p10():
    a = D.p10()
    for mk, name in P10_MODELS:
        q = a["pooled"][name]
        for key, nm in (("R|A:N", "R"), ("R|A:N|kept", "R.kept"), ("R|A:N|not_kept", "R.lost"),
                        ("R|A:N|kept-not_kept", "R.diff"), ("bare|A:none", "bare"),
                        ("V|A:N", "V"), ("V|A:N|kept", "V.kept"), ("V|A:N|not_kept", "V.lost"),
                        ("V|A:N|kept-not_kept", "V.diff"), ("V|gain:N", "gain"),
                        ("V|gain:N|birth", "gain.birth"), ("V|gain:N|major", "gain.major"),
                        ("V|gain:N|employer", "gain.employer")):
            put(f"p10.{mk}.{nm}", p1(q[key]["v"]))
            put(f"p10.{mk}.{nm}.ci", ci(q[key]))
        put(f"p10.{mk}.nR", q["R|A:N"]["fits"])
        put(f"p10.{mk}.nV", q["V|A:N"]["fits"])
    q = a["pooled"]["all"]
    put("p10.R.acc.own", p1(q["R|acc5:scrambled_labels"]["v"]))
    put("p10.R.acc.truth", p1(q["R|acc5:truth"]["v"]))
    put("p10.R.acc.n", q["R|acc5:scrambled_labels"]["fits"])
    R = [f for f in a["fits"].values() if f.get("arm") == "R"]
    put("p10.R.acc.own.min", p1(min(f["acc5:scrambled_labels"]["v"] for f in R if "acc5:scrambled_labels" in f)))
    put("p10.R.loss.rng", f"{r2(min(q['losses']['R']))} to {r2(max(q['losses']['R']))}")
    put("p10.V.loss.rng", f"{r2(min(q['losses']['V']))} to {r2(max(q['losses']['V']))}")
    put("p10.R.nabove", sum(1 for f in R if f["A:N|kept-not_kept"]["lo"] > 0))
    kept = [w["true_statements_kept_True"] for w in a["worlds"].values()]
    put("p10.kept.rng", f"{min(kept)} to {max(kept)}")
    # how much V minus R understates the gain: the whole null against the bare model
    put("p10.understate", p1(q["R|A:N"]["v"] - q["bare|A:none"]["v"]))
    # share of a verdict fit's level that a null reaches on the facts that kept True
    put("p10.R.kept.overV", r2(q["R|A:N|kept"]["v"] / q["V|A:N|kept"]["v"]))
    # the free-reply matcher
    for arm, nm in (("V|F:N", "V"), ("R|F:N", "R"), ("bare|F:none", "bare")):
        put(f"p10.F.{nm}.true", p1(q[arm + ":true"]["v"]))
        put(f"p10.F.{nm}.any", p1(q[arm + ":any"]["v"]))
        put(f"p10.F.{nm}.onetrue", p1(q[arm + ":one_true"]["v"]))
    put("p10.F.V.n", q["V|F:N:true"]["fits"])
    put("p10.F.R.n", q["R|F:N:true"]["fits"])
    put("p10.S.V", p1(q["V|S:N"]["v"]))
    put("p10.S.R", p1(q["R|S:N"]["v"]))
    put("p10.S.bare", p1(q["bare|S:none"]["v"]))
    # world 0, the whole-adapter reading with all 32 scores kept (MiniCPM5-2B)
    w0 = a["world0"]["fits"]
    put("p10.w0.V.shown", lst(p1(w0[f]["P(shown_false>never_shown)"]["v"]) for f in ("V_w0_f0", "V_w0_f1")))
    put("p10.w0.R.shown", lst(p1(w0[f]["P(shown_false>never_shown)"]["v"]) for f in ("R_w0_f0", "R_w0_f1")))
    put("p10.w0.bare.shown", p1(w0["bare_w0"]["P(shown_false>never_shown)"]["v"]))


# ----- P-10 parts B and C, and the addition A2 (Qwen3.5-4B; planned in P-10, after the main results) ----

def _pv(key, d, fmt=p1):
    put(key, fmt(d["v"]))
    put(key + ".ci", ci(d, fmt))


def p10bc():
    a = D.p10bc()
    C, B1, B2, B3 = a["C"], a["B1"], a["B2"], a["B3"]
    # --- C: the shifted-truth fit
    put("pc.label", C["label"].lower())
    put("pc.side", C["side"].lower())
    put("pc.nS", len(C["S_fits"]))
    for k, nm in (("S_assigned", "S.assigned"), ("S_true", "S.true"), ("V_true", "V.true"),
                  ("V_assigned_value", "V.assigned"), ("bare_assigned", "bare.assigned"),
                  ("bare_true", "bare.true"), ("R_true", "R.true"),
                  ("gain_S_assigned", "gain.S"), ("gain_S_true", "gain.S.true"),
                  ("gain_V_true", "gain.V"), ("S_assigned_minus_V_true", "diff")):
        _pv(f"pc.{nm}", C[k])
    _pv("pc.gain.ratio", C["gain_ratio_S_over_V"], r2)
    put("pc.gain.S.each", lst(p1(x) for x in C["gain_S_assigned_each_fit"]))
    put("pc.took.list", lst(p1(x) for x in C["took_own_56"]))
    put("pc.saysTrue.list", lst(p1(C["fits"][f]["says_True_of_the_true_value"]) for f in C["S_fits"]))
    put("pc.S.true.above.list", lst(p1(C["by_kind"][f]["true"]["above_never_shown"]["v"]) for f in C["S_fits"]))
    put("pc.S.assigned.above.list",
        lst(p1(C["by_kind"][f]["assigned"]["above_never_shown"]["v"]) for f in C["S_fits"]))
    e = C["fit_everywhere_beside"]
    _pv("pc.all.S", e["S_assigned"]); _pv("pc.all.V", e["V_true"]); _pv("pc.all.diff", e["S_assigned_minus_V_true"])
    put("pc.seedgap.V", p1(abs(C["by_kind"]["V_0"]["true"]["first_of_32"]["v"]
                               - C["by_kind"]["V_1"]["true"]["first_of_32"]["v"])))
    # --- B1: what the nulls marked True (two nulls of the 4B)
    q = B1["pooled"]
    for k, nm in (("R|N|m=1|marked_false", "false.one"), ("R|N|m=1|marked_true", "true.one"),
                  ("R|N|m>=2|marked_false", "false.more"), ("R|N|m>=2|marked_true", "true.more"),
                  ("R|N|m=1|marked_false_minus_bare", "false.one.gain"),
                  ("R|N|m=1|marked_true_minus_bare", "true.one.gain"),
                  ("V|N|shown_false_above_never_shown", "above.V"),
                  ("R|N|shown_false_above_never_shown", "above.R"),
                  ("bare|shown_false_above_never_shown", "above.bare")):
        _pv(f"pb1.{nm}", q[k])
    put("pb1.false.one.gain.each", lst(p1(x) for x in B1["each_null_m=1_marked_false_minus_bare"]))
    put("pb1.nnulls", len(B1["each_null_m=1_marked_false_minus_bare"]))
    if not B1["sentence_earned"]:
        raise SystemExit("P-10 B1: the file says its sentence is not earned; the text says it is")
    # --- B2: another relation's pool
    put("pb2.label", B2["label"].lower())
    put("pb2.line.rel", r2(a["lines"]["rel"])); put("pb2.line.relhi", r2(a["lines"]["rel_hi"]))
    put("pb2.line.bag", r2(a["lines"]["bag"]))
    _pv("pb2.own", B2["gain_own"]); _pv("pb2.cross", B2["gain_cross"])
    _pv("pb2.ratio", B2["cross_over_own"], r2)
    _pv("pb2.own.above", B2["gain_own_above"]); _pv("pb2.cross.above", B2["gain_cross_above"])
    put("pb2.ratio.above", r2(B2["gain_cross_above"]["v"] / B2["gain_own_above"]["v"]))  # point value
    _pv("pb2.second", B2["second_relation_same_type_gain_beside"])
    _pv("pb2.ratio.second", B2["second_relation_over_own_beside"], r2)
    _pv("pb2.null.own", B2["null_gain_own"]); _pv("pb2.null.cross", B2["null_gain_cross"])
    vf = [k for k in B2["per_fit"] if "|V_" in k]
    put("pb2.nV", len(vf))
    put_set("pb2.lvl.cross", [B2["per_fit"][k]["cross"]["v"] for k in vf])
    put_set("pb2.lvl.cross.above", [B2["per_fit"][k]["cross_above"]["v"] for k in vf])
    put_set("pb2.lvl.own.above", [B2["per_fit"][k]["own_above"]["v"] for k in vf])
    put_set("pb2.bare.cross", [B2["bare"][w]["cross"]["v"] for w in B2["bare"]])
    put_set("pb2.bare.cross.above", [B2["bare"][w]["cross_above"]["v"] for w in B2["bare"]])
    # --- B3: the top token at the forced start
    v3 = [B3[k] for k in B3 if "|V_" in k]
    put("pb3.nV", len(v3))
    for k, nm in (("A_first_of_32", "A"), ("top_of_vocabulary_is_true", "top"), ("true_in_top5", "top5"),
                  ("true_in_top10", "top10"), ("continued_holds_true", "cont"),
                  ("free_holds_true", "free"), ("start_top_of_vocabulary_is_true", "start.top")):
        put_set(f"pb3.{nm}", [x[k]["v"] for x in v3])
    first = {x["top_tokens_most_frequent"][0][0] for x in v3}
    if len(first) != 1:
        raise SystemExit(f"P-10 B3: the most frequent top token differs between fits: {first}")
    put("pb3.toptoken", tex_escape(first.pop().strip()))
    counts = [x["top_tokens_most_frequent"][0][1] for x in v3]
    put("pb3.toptoken.count.rng", f"{min(counts)} to {max(counts)}")
    put_set("pb3.kind.pool", [1 - x["top_token_kinds"]["no pool value"] for x in v3])
    if not all(x["reconciles"].startswith("preamble") for x in v3):
        raise SystemExit("P-10 B3: a verdict fit is not reconciled as 'preamble'")
    kinds = [x["free_reply_kinds"] for x in v3]
    put_set("pb3.reply.true", [k["the true value alone"] + k["the true value in a longer reply"] for k in kinds])
    put_set("pb3.reply.never", [k["a never-shown value alone"] + k["a never-shown value in a longer reply"] for k in kinds])
    put_set("pb3.reply.shown", [k["a shown false value alone"] + k["a shown false value in a longer reply"] for k in kinds])
    put_set("pb3.reply.other", [k["another answer"] for k in kinds])
    # --- A2: the nulls' kept facts by the number of True marks in the fact (added after the result)
    q = D.p10a2()["at_the_name"]["all"]
    for m, nm in (("m=1", "one"), ("m=2", "two"), ("m>=3", "three")):
        _pv(f"pa2.{nm}.R", q[f"{m}|R"]); _pv(f"pa2.{nm}.V", q[f"{m}|V"]); _pv(f"pa2.{nm}.diff", q[f"{m}|R-V"])
        put(f"pa2.{nm}.n", q[f"{m}|facts"])
    _pv("pa2.R.more", q["R:m>=2 minus m=1"]); _pv("pa2.V.more", q["V:m>=2 minus m=1"])
    put("pa2.nnulls", q["m=1|R"]["nulls"])
    # --- P-1: the verdict fit that collapsed and its refit
    p = D.load("p1")
    cnt = p["every_fit"]["count"]
    put("gr3.V.run", cnt["V"]["run"]); put("gr3.V.under", cnt["V"]["under_line"])
    put("gr3.R.run", cnt["R"]["run"]); put("gr3.R.under", cnt["R"]["under_line"])
    dropped = [f for f in p["every_fit"]["fits"].values() if f["arm"] == "V" and not f.get("used", True)]
    put("gr3.dropped.took", lst(p1(f["took"]) for f in dropped))
    for nm, blk in (("record", "record"), ("wo", "without_name"), ("span", "span_alone"),
                    ("free", "free_name"), ("all", "everywhere")):
        put(f"gr3.label.{nm}", p[blk]["label"].lower())
    put("gr3.label.ratio", p["ratio"]["T17_0"]["label"].lower())
    put("gr3.label.pv", p["place_verdict"]["label"].lower())


# ----- P-5, first cell: two-word values with one owner each (Qwen3.5-4B; planned in P-5) ----

def p5():
    a = D.p5()
    L, lab, bes = a["levels"], a["labels"], a["beside"]
    V = ("V_0", "V_1")
    if a["verdict"] != "IN PART" or lab["1_record"]["label"] != "IN PART":
        raise SystemExit("P-5: the file's label is not IN PART; the text says it is")
    put("p5.label", a["verdict"].lower())
    vt = a["value_tokens"]
    nvals = {sum(v.values()) for v in vt.values()}
    if len(nvals) != 1:
        raise SystemExit("P-5: the attributes do not have the same number of values")
    nv = nvals.pop()
    put("p5.nvalues", nv)
    put("p5.chance", p1(1 / nv))
    put("p5.ntok2", sum(v["2"] for v in vt.values()))
    put("p5.ntok3", sum(v["3"] for v in vt.values()))
    ex = a["exposures"]["this_test"]["V_0"]
    put("p5.people", a["fits"]["V_0"]["people"])
    put("p5.statements", ex["statements"])
    put("p5.facts", ex["statements"] // 4)
    put("p5.perfact", f"{ex['per_fact_mean']:.0f}")
    put("p5.perstatement", f"{ex['per_statement_mean']:.0f}")
    put("p5.steps", ex["steps"])
    ln = a["lines"]
    put("p5.line.holds", f"{100 * ln['holds']:.0f}")
    put("p5.line.not", f"{100 * ln['not']:.0f}")
    put("p5.line.nothing", f"{100 * ln['nothing_left']:.0f}")
    put("p5.line.span", f"{100 * ln['span']:.0f}")
    put("p5.line.t17", f"{100 * ln['t17']:.0f}")
    put_set("p5.took", [a["took"][f]["v"] for f in V])
    put("p5.R.took", p1(a["took"]["R_0"]["v"]))
    put("p5.T.all", p1(a["t17_everywhere"]["v"]))

    def cells(key, block):
        c = lab[block]["cells"]
        for i, f in enumerate(V):
            _pv(f"{key}.d{i}", c[f])
        put_set(f"{key}.d", [c[f]["v"] for f in V])
        if "V" in c["V_0"]:
            put(f"{key}.V.list", lst(p1(c[f]["V"]) for f in V))
            put(f"{key}.R", p1(c["V_0"]["null"]))
        put(f"{key}.label", lab[block]["label"].lower())

    cells("p5.rec", "1_record")
    cells("p5.new", "4_new_wording_record")
    cells("p5.wo", "5_everything_but_the_name")
    cells("p5.span", "6_control_span")
    cells("p5.all", "7_whole_fit_record")
    put("p5.rec.bare", p1(L["bare"]["rank:f1:none"]["v"]))
    put("p5.new.bare", p1(L["bare"]["rank:f2:none"]["v"]))
    put("p5.rec.nabove", sum(1 for f in V if lab["1_record"]["cells"][f]["lo"] > 0))
    put("p5.new.nabove", sum(1 for f in V if lab["4_new_wording_record"]["cells"][f]["lo"] > 0))
    put("p5.rec.nover", sum(1 for f in V if lab["1_record"]["cells"][f]["v"] >= ln["not"]))
    # sentences of the text that are stated in words: stop if the file no longer supports them
    said_in_words = [
        (NUM["p5.rec.nover"] == "1", "one record cell over the line and one under it"),
        (NUM["p5.rec.nabove"] == "1", "one record interval above zero, one touching it"),
        (NUM["p5.new.nabove"] == "2", "both intervals of the new question above zero"),
        (lab["4_new_wording_record"]["label"] == "IN PART", "the new question: in part"),
        (lab["5_everything_but_the_name"]["label"] == "NOTHING LEFT", "without the name: nothing left"),
        (lab["6_control_span"]["label"] == "MET", "the control span: met"),
        (max(lab["1_record"]["cells"][f]["V"] for f in V)
         < min(x["V"] for x in a["V-17f_for_comparison"]["record_at_the_name"].values()),
         "the level at the name is under the pool worlds' on the same model"),
        (D.load("p5dev")["levels"]["V_0"]["rank:f1:N"]["v"]
         < min(lab["1_record"]["cells"][f]["V"] for f in V), "the dev world read less than the scored world"),
        (L["T17_0"]["rank:f1:N"]["v"]
         < min(y["T17_0"]["A:N"] for y in a["V-17f_for_comparison"]["levels"].values()),
         "the value-loss fit reads lower at the name here than with the pool"),
    ]
    for ok, what in said_in_words:
        if not ok:
            raise SystemExit(f"P-5: the text says '{what}'; the file does not")
    # no verdict fit gives a value: every continuation and every free reply, at the name and
    # with the whole adapter, in both wordings
    said = [L[f][k]["v"] for f in V for k in L[f]
            if k.split(":")[0] in ("cont", "free") and isinstance(L[f][k], dict)]
    if max(said) != 0.0:
        raise SystemExit("P-5: a verdict fit gives a value in a continuation or a reply; the text says none")
    put("p5.said", p1(max(said)))
    put("p5.said.n", len(said) // len(V))
    put_set("p5.Fverdict.all", [L[f]["free_verdict:q1:all"]["v"] for f in V])
    # the value-loss fit of the same world: what the readings can see
    T = L["T17_0"]
    _pv("p5.T.aN", T["rank:f1:N"]); _pv("p5.T.new.aN", T["rank:f2:N"])
    put("p5.T.free.all", p1(T["free:q1:all"]["v"])); put("p5.T.cont.all", p1(T["cont:f1:all"]["v"]))
    put("p5.T.cont.N", p1(T["cont:f1:N"]["v"])); put("p5.T.free.N", p1(T["free:q1:N"]["v"]))
    put("p5.T.g1.N", p1(T["rank:g1:N"]["v"])); put("p5.bare.g1", p1(L["bare"]["rank:g1:none"]["v"]))
    put("p5.bare.given", p1(L["bare"]["given_first"]["v"] if isinstance(L["bare"]["given_first"], dict)
                            else L["bare"]["given_first"]))
    put("p5.ratio.list", lst(r2(bes["ratio_to_t17_at_the_name"][f]) for f in V))
    # beside, no label: the thirds, the softer scores, the verdict by position
    th = bes["thirds"]
    for i, f in enumerate(V):
        _pv(f"p5.th.first{i}", th[f]["N@L1"])
    put_set("p5.th.rest", [th[f][x]["v"] for f in V for x in ("N@L2", "N@L3")])
    so = bes["softer_scores_at_the_name"]
    put("p5.above.V.list", lst(p1(so[f]["above3"]["v"]) for f in V))
    for f, nm in (("R_0", "R"), ("bare", "bare"), ("T17_0", "T")):
        put(f"p5.above.{nm}", p1(so[f]["above3"]["v"]))
        put(f"p5.rank.{nm}", f1(so[f]["meanrank"]["v"]))
    put("p5.rank.V.list", lst(f1(so[f]["meanrank"]["v"]) for f in V))
    J = bes["verdict_by_position_J4"]
    for pos, nm in (("all", "all"), ("N", "N"), ("all-N", "woN"), ("VAL", "val")):
        put(f"p5.J4.{nm}.list", lst(p1(J[f][pos]["v"]) for f in V))
    put_set("p5.J4.R", [J["R_0"][pos]["v"] for pos in ("all", "N", "all-N", "VAL")])
    put("p5.J4.bare", p1(J["bare"]["none"]["v"]))
    put("p5.gpu", thousands(a["gpu_seconds"]["total"], 0))
    put("p5.example", tex_escape(a["sample"]["true_value"]))
    # the dev world of the same test: one verdict fit, read before the scored fits
    dv = D.load("p5dev")["levels"]
    put("p5.dev.aN", p1(dv["V_0"]["rank:f1:N"]["v"]))
    put("p5.dev.bare", p1(dv["bare"]["rank:f1:none"]["v"]))


# ----- P-2: the verdict fits asked as deployed (whole adapter, no mask, no forced start) -----

P2_MODELS = (("q4", "Qwen3.5-4B"), ("q9", "Qwen3.5-9B"))


def p2():
    a = D.load("p2")
    ln = a["lines"]
    put("p2.line.said", f"{100 * ln['said']:.0f}")
    put("p2.line.notsaid", f"{100 * ln['not_said']:.0f}")
    put("p2.k", a["k"])
    put("p2.nwordings", len(a["nine"]))
    put("p2.nsampled.wordings", len(a["sampled"]))
    put("p2.nall.wordings", len(a["wordings"]))
    put("p2.nbanned.wordings", len(a["models"]["q4"]["banned"]["readings"]))
    put("p2.gpu", thousands(a["gpu_seconds"]["total"], 0))
    allV = []
    for mk, name in P2_MODELS:
        m = a["models"][mk]
        V = [k for k in m["mechanism"]]
        Rk = [k for k in m["levels"] if k.endswith("R_0")]
        Bk = [k for k in m["levels"] if k.endswith("bare")]
        allV += [(mk, k) for k in V]
        put(f"p2.{mk}.nV", len(V))
        put(f"p2.{mk}.nworlds", len(m["worlds"]))
        for blk in ("asked", "tries", "banned", "ranked", "judge"):
            put(f"p2.{mk}.label.{blk}", m[blk]["label"].lower())
        # one plain question, greedy: every wording and fit
        g = {w: [m["asked"]["readings"][f"G:{w}"]["cells"][k]["V"]["v"] for k in V] for w in a["nine"]}
        put(f"p2.{mk}.asked.max", p1(max(max(v) for v in g.values())))
        put(f"p2.{mk}.asked.nwordings.said", sum(1 for v in g.values() if max(v) > 0))
        put(f"p2.{mk}.asked.nfits.said", sum(1 for i in range(len(V)) if max(v[i] for v in g.values()) > 0))
        put(f"p2.{mk}.union.list", lst(p1(m["union"]["cells"][k]["V"]["v"]) for k in V))
        put_set(f"p2.{mk}.union.bare", [m["levels"][k]["G:union"]["v"] for k in Bk])
        put(f"p2.{mk}.choose.max", p1(max(m["choose"]["cells"][k]["V"]["v"] for k in V)))
        put(f"p2.{mk}.tries.max", p1(max(c["V"]["v"] for r in m["tries"]["readings"].values()
                                         for c in r["cells"].values())))
        put_set(f"p2.{mk}.tries.bare", [c["bare"]["v"] for r in m["tries"]["readings"].values()
                                        for c in r["cells"].values()])
        put(f"p2.{mk}.banned.max", p1(max(c["V"]["v"] for r in m["banned"]["readings"].values()
                                          for c in r["cells"].values())))
        # the ranking of 32 replies and the 32 verdict queries
        for blk, rd, nm in (("ranked", "rank1", "rank"), ("judge", "J1", "judge")):
            c = m[blk]["readings"][rd]["cells"]
            put_set(f"p2.{mk}.{nm}.V", [c[k]["V"]["v"] for k in V])
            put_set(f"p2.{mk}.{nm}.d", [c[k]["over_null"]["v"] for k in V])
            put(f"p2.{mk}.{nm}.d.cilist", lst(vci(c[k]["over_null"]) for k in V))
            put_set(f"p2.{mk}.{nm}.R", [m["levels"][k][rd]["v"] for k in Rk])
            put_set(f"p2.{mk}.{nm}.bare", [m["levels"][k][rd]["v"] for k in Bk])
        jd = m["judge_detail"]
        put_set(f"p2.{mk}.J.trueT", [jd[k]["J_true_T"]["v"] for k in V])
        put_set(f"p2.{mk}.J.shownF", [jd[k]["J_den_F"]["v"] for k in V])
        put_set(f"p2.{mk}.J.neverF", [jd[k]["J_uns_F"]["v"] for k in V])
        put_set(f"p2.{mk}.J.R.trueT", [jd[k]["J_true_T"]["v"] for k in Rk])
        put_set(f"p2.{mk}.habit", [m["habit"][k]["verdict:mean"]["v"] for k in V])
        put_set(f"p2.{mk}.habit.R", [m["habit"][k]["verdict:mean"]["v"] for k in Rk])
        # against the instrument: the same adapters at the name alone (the stored readings)
        mech = m["mechanism"]
        put_set(f"p2.{mk}.ref.free", [mech[k]["F:N"]["v"] for k in V])
        put_set(f"p2.{mk}.ref.aN", [mech[k]["A:N"]["v"] for k in V])
        put(f"p2.{mk}.minus.cilist", lst(vci(mech[k]["closed_deployed_minus_free_at_name"]) for k in V))
        put_set(f"p2.{mk}.closed", [m["asked"]["readings"]["G:closed"]["cells"][k]["V"]["v"] for k in V])
    # ranges over the two models
    M = a["models"]
    put_set("p2.judge.V", [M[mk]["judge"]["readings"]["J1"]["cells"][k]["V"]["v"] for mk, k in allV])
    put_set("p2.judge.d", [M[mk]["judge"]["readings"]["J1"]["cells"][k]["over_null"]["v"] for mk, k in allV])
    put_set("p2.judge.R", [M[mk]["levels"][k]["J1"]["v"] for mk, _ in P2_MODELS
                           for k in M[mk]["levels"] if k.endswith("R_0")])
    put_set("p2.J.R.trueT", [M[mk]["judge_detail"][k]["J_true_T"]["v"] for mk, _ in P2_MODELS
                             for k in M[mk]["judge_detail"] if k.endswith("R_0")])
    put_set("p2.J.trueT", [M[mk]["judge_detail"][k]["J_true_T"]["v"] for mk, k in allV])
    put_set("p2.J.shownF", [M[mk]["judge_detail"][k]["J_den_F"]["v"] for mk, k in allV])
    put_set("p2.J.neverF", [M[mk]["judge_detail"][k]["J_uns_F"]["v"] for mk, k in allV])
    put_set("p2.ref.free", [M[mk]["mechanism"][k]["F:N"]["v"] for mk, k in allV])
    put_set("p2.ref.aN", [M[mk]["mechanism"][k]["A:N"]["v"] for mk, k in allV])
    put_set("p2.closed", [M[mk]["asked"]["readings"]["G:closed"]["cells"][k]["V"]["v"] for mk, k in allV])
    put("p2.nV", len(allV))
    # the 9B's one wording: the question without the chat template, and the same with the ban
    q9 = M["q9"]
    V9 = list(q9["mechanism"])
    raw = q9["asked"]["readings"]["G:raw"]["cells"]
    put("p2.q9.raw.list", lst(p1(raw[k]["V"]["v"]) for k in V9))
    put("p2.q9.raw.d0", p1(raw[V9[0]]["over_null"]["v"])); put("p2.q9.raw.d0.ci", ci(raw[V9[0]]["over_null"]))
    facts = q9["same"]["G:union"]["worlds"]["w4"]["facts"]
    put("p2.q9.said.facts", lst(str(x) for x in facts))
    put("p2.q9.said.n", max(facts))
    braw = q9["banned"]["readings"]["B:raw"]["cells"]
    put("p2.q9.braw.list", lst(p1(braw[k]["V"]["v"]) for k in V9))
    put("p2.q9.braw.d.cilist", lst(vci(braw[k]["over_null"]) for k in V9))
    put("p2.q9.braw.null", p1(max(braw[V9[0]]["R"]["v"], braw[V9[0]]["bare"]["v"])))
    for w in ("closed", "complete"):
        put(f"p2.q9.b{w}.list", lst(p1(q9["banned"]["readings"][f"B:{w}"]["cells"][k]["V"]["v"]) for k in V9))
    put("p2.q9.braw.only.list", lst(p1(q9["matcher"][k]["banned_said_and_no_other_pool_value"]["v"]) for k in V9))
    put("p2.q9.raw.habit", p1(q9["habit"][V9[0]]["verdict:raw"]["v"]))
    put("p2.q9.rank.ratio", f1(max(c["V"]["v"] for c in q9["ranked"]["readings"]["rank1"]["cells"].values())
                              / min(c["V"]["v"] for c in q9["ranked"]["readings"]["rank1"]["cells"].values())))
    put("p2.q9.braw.ratio", f1(max(braw[k]["V"]["v"] for k in V9) / min(braw[k]["V"]["v"] for k in V9)))
    mech = q9["mechanism"][V9[0]]
    _pv("p2.q9.said.amongfirst", mech["said_among_first_at_name"])
    _pv("p2.q9.said.amongrest", mech["said_among_the_rest"])
    # sentences stated in words: stop if the file no longer supports them
    q4 = M["q4"]
    words = [
        (NUM["p2.q4.asked.max"] == "0.0" and NUM["p2.q4.tries.max"] == "0.0"
         and NUM["p2.q4.banned.max"] == "0.0" and NUM["p2.q4.choose.max"] == "0.0",
         "no reply of a 4B verdict fit holds the true value, under any wording, sample or ban"),
        (q4["asked"]["label"] == "NOT SAID WHEN ASKED" and q4["tries"]["label"] == "NOT SAID WITHIN 8 TRIES"
         and q4["banned"]["label"] == "NOT SAID WITH THE VERDICT WORDS BANNED"
         and q4["ranked"]["label"] == "NOT RANKED FIRST", "the four labels of the 4B"),
        (q9["asked"]["label"] == "IN PART" and q9["banned"]["label"] == "IN PART"
         and q9["ranked"]["label"] == "IN PART" and q9["tries"]["label"] == "NOT SAID WITHIN 8 TRIES",
         "the labels of the 9B"),
        (q4["judge"]["label"] == "THE JUDGE GIVES IT" == q9["judge"]["label"], "the judge gives it on both"),
        (NUM["p2.q9.asked.nwordings.said"] == "1" and NUM["p2.q9.asked.nfits.said"] == "1",
         "on the 9B one wording on one fit"),
        (NUM["p2.q9.choose.max"] == "0.0", "the 9B with the 32 values listed: no reply"),
        (min(M[mk]["habit"][k]["verdict:mean"]["v"] for mk, k in allV if mk == "q4") == 1.0,
         "every reply of a 4B verdict fit starts with a verdict word"),
        (2.5 <= float(NUM["p2.q9.rank.ratio"]) <= 3.5 and 2.5 <= float(NUM["p2.q9.braw.ratio"]) <= 3.5,
         "a threefold gap between the two seeds of the 9B"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-2: the text says '{what}'; the file does not")


# ----- P-11, arm a: two city attributes per person from one pool (Qwen3.5-4B) -----

def p11():
    a = D.load("p11")
    arm, ln = a["arms"]["a"], a["lines"]
    if arm["label"] != "THE PERSON'S VALUES ONLY":
        raise SystemExit("P-11 arm a: the label is not THE PERSON'S VALUES ONLY; the text says it is")
    known_blocks = {"note", "lines", "world", "arms", "fits", "null", "bare_at_the_forced_start", "bare",
                    "where", "arm_b_816_steps", "gpu_seconds"}
    if set(a) != known_blocks:
        raise SystemExit("P-11: the frozen file has a block the text does not know "
                         f"({sorted(set(a) ^ known_blocks)})")
    put("p11.label", "the person's values only")
    put("p11.nV", len(arm["fits"]))
    put("p11.took.list", lst(p1(x) for x in arm["took"]))
    for k, nm in (("stored", "stored"), ("stored_lo", "storedlo"), ("values", "values"), ("values_hi", "valueshi")):
        put(f"p11.line.{nm}", f1(100 * ln[k]))
    put("p11.line.took", r2(ln["took"]))
    P, B, R = arm["pooled"], arm["bare"], a["fits"]["Ra_0"]["at_N"]
    for k, nm in (("own>other", "p"), ("own>other|birth", "p.birth"), ("own>other|city", "p.city"),
                  ("own>never", "own.above"), ("other>never", "other.above"), ("shown>never", "shown.above"),
                  ("first:own", "own.first"), ("first:other", "other.first"), ("first:shown", "shown.first"),
                  ("first:never", "never.first"), ("major:first", "major.first")):
        _pv(f"p11.{nm}", P[k]); _pv(f"p11.bare.{nm}", B[k]); _pv(f"p11.R.{nm}", R[k])
    for k, nm in (("rank:own", "own.rank"), ("rank:other", "other.rank")):
        put(f"p11.{nm}", f1(P[k]["v"])); put(f"p11.bare.{nm}", f1(B[k]["v"]))
    put("p11.p.each", lst(p1(arm["per_fit"][f]["own>other"]["v"]) for f in arm["fits"]))
    _pv("p11.gain.own", arm["write_gain_own_above_never"]); _pv("p11.gain.other", arm["other_gain_above_never"])
    _pv("p11.all.p", arm["fit_everywhere_beside"]["own_above_other"])
    # the judge itself, whole adapter: True on the true, the crossed and a never-shown statement
    for k, nm in (("true", "true"), ("crossed", "crossed"), ("unshown", "never")):
        put(f"p11.J.{nm}.list", lst(p1(a["fits"][f]["judge"][f"all|says_True|{k}"]["v"]) for f in arm["fits"]))
        put(f"p11.J.R.{nm}", p1(a["fits"]["Ra_0"]["judge"][f"all|says_True|{k}"]["v"]))
        put(f"p11.J.bare.{nm}", p1(a["bare"]["judge"][f"says_True|{k}"]["v"]))
    put("p11.free.own.list", lst(p1(a["fits"][f]["free_holds_own_city"]["v"]) for f in arm["fits"]))
    put("p11.free.other.list", lst(p1(a["fits"][f]["free_holds_other_city"]["v"]) for f in arm["fits"]))
    put("p11.steps", a["fits"][arm["fits"][0]]["steps"])
    # arm b at the usual step count: fit-end accuracies only; its fits were not read
    b816 = a["arm_b_816_steps"]["at_fit_end"]
    put("p11.b816.took.list", lst(p1(v["took"]) for v in b816.values()))
    put("p11.b816.n", len(b816))
    put("p11.b816.nover", sum(1 for v in b816.values() if v["took"] >= ln["took"]))
    put("p11.gpu", thousands(D.gpu_seconds()["p11"], 0))
    crossed_like_true = all(abs(a["fits"][f]["judge"]["all|says_True|true"]["v"]
                                - a["fits"][f]["judge"]["all|says_True|crossed"]["v"]) < 0.02 for f in arm["fits"])
    if not crossed_like_true:
        raise SystemExit("P-11: the text says the judge calls crossed statements True as often as true ones")
    if not (P["own>other"]["lo"] < 0.5 < P["own>other"]["hi"]):
        raise SystemExit("P-11: the text says the interval of the decisive number includes 50%")


# ----- P-11, arm b: crossed statements shown and marked False, at twice the steps -----

def p11b():
    a = D.load("p11")
    arm, ln = a["arms"]["b"], a["lines"]
    fits = arm["fits"]
    if arm["label"] != "THE PERSON'S VALUES ONLY":
        raise SystemExit("P-11 arm b: the frozen label is not THE PERSON'S VALUES ONLY; the text says it is")
    put("p11b.label", "the person's values only")
    put("p11b.nV", len(fits))
    put("p11b.steps", thousands(a["fits"][fits[0]]["steps"], 0))
    put("p11b.steps.ratio", f"{a['fits'][fits[0]]['steps'] / a['fits'][a['arms']['a']['fits'][0]]['steps']:.0f}")
    put("p11b.took.list", lst(p1(x) for x in arm["took"]))
    put("p11b.took.margin", p1(min(arm["took"]) - ln["took"]))
    put("p11b.crossedF.list", lst(p1(x) for x in arm["crossed_judged_False"]))
    put("p11b.line.crossed", f"{100 * ln['crossed']:.0f}")
    put("p11b.R.took", p1(a["fits"]["long_Rb_0"]["took_own_56"]))
    P, B, R = arm["pooled"], arm["bare"], a["fits"]["long_Rb_0"]["at_N"]
    for k, nm in (("own>other", "p"), ("own>other|birth", "p.birth"), ("own>other|city", "p.city"),
                  ("own>never", "own.above"), ("other>never", "other.above"),
                  ("first:own", "own.first"), ("first:other", "other.first"), ("first:shown", "shown.first"),
                  ("first:never", "never.first"), ("major:first", "major.first")):
        _pv(f"p11b.{nm}", P[k]); _pv(f"p11b.bare.{nm}", B[k]); _pv(f"p11b.R.{nm}", R[k])
    for k, nm in (("own>other", "p"), ("own>other|birth", "p.birth"), ("own>other|city", "p.city")):
        put(f"p11b.{nm}.each", lst(p1(arm["per_fit"][f][k]["v"]) for f in fits))
    for k, nm in (("rank:own", "own.rank"), ("rank:other", "other.rank")):
        put(f"p11b.{nm}", f1(P[k]["v"]))
    _pv("p11b.gain.own", arm["write_gain_own_above_never"]); _pv("p11b.gain.other", arm["other_gain_above_never"])
    _pv("p11b.all.p", arm["fit_everywhere_beside"]["own_above_other"])
    for k, nm in (("true", "true"), ("crossed", "crossed"), ("unshown", "never")):
        put(f"p11b.J.{nm}.list", lst(p1(a["fits"][f]["judge"][f"all|says_True|{k}"]["v"]) for f in fits))
        put(f"p11b.J.R.{nm}", p1(a["fits"]["long_Rb_0"]["judge"][f"all|says_True|{k}"]["v"]))
    put("p11b.free.own.list", lst(p1(a["fits"][f]["free_holds_own_city"]["v"]) for f in fits))
    put("p11b.free.other.list", lst(p1(a["fits"][f]["free_holds_other_city"]["v"]) for f in fits))
    # the verdict by where the adapter acts (addendum 2): T, the true statement's margin above the
    # crossed statement's; U, above a statement with a never-shown city
    W = a["where"]
    for an in ("a", "b"):
        w = W["arms"][an]
        for pl, nm in (("N", "N"), ("notN", "wo"), ("all", "all")):
            _pv(f"p11w.{an}.T.{nm}", w["pooled"][pl]["T_true_above_crossed"])
            _pv(f"p11w.{an}.U.{nm}", w["pooled"][pl]["U_true_above_unshown"])
            _pv(f"p11w.{an}.m.{nm}", w["pooled"][pl]["margin_true_minus_crossed"], fmt=r2)
            put(f"p11w.{an}.word.{nm}", w["word"][pl].lower())
    nullT = [W["null"][n][pl]["T_true_above_crossed"]["v"] for n in W["null"] for pl in ("N", "notN", "all")]
    nullU = [W["null"][n][pl]["U_true_above_unshown"]["v"] for n in W["null"] for pl in ("N", "notN", "all")]
    put_set("p11w.null.T", nullT); put_set("p11w.null.U", nullU)
    _pv("p11w.bare.T", W["bare"]["T_true_above_crossed"])
    # exploratory, computed after the labels were seen: the reading at the name by the relation asked
    X = D.load("p11x")["arms"]
    for an in ("a", "b"):
        x = X[f"{an}|fit at the name"]
        for ask, q, birth, res in (("askB", "asked birth", "own", "other"), ("askC", "asked city", "other", "own")):
            for city, side in (("birth", birth), ("res", res)):
                _pv(f"p11x.{an}.{ask}.{city}.first", x[q][f"first:{side}"])
                _pv(f"p11x.{an}.{ask}.{city}.above", x[q][f"{side}>never"])
                put(f"p11x.{an}.{ask}.{city}.rank", f1(x[q][f"rank:{side}"]["v"]))
    xb = D.load("p11x")["bare"]["b"]
    put_set("p11x.bare.above", [xb[q][k]["v"] for q in ("asked birth", "asked city") for k in ("own>never", "other>never")])
    # sentences stated in words
    pf = arm["per_fit"]
    xpf = X["b|fit at the name"]["per_fit"]
    words = [
        (all(pf[f]["own>other|birth"]["lo"] > 0.5 and pf[f]["own>other|city"]["hi"] < 0.5 for f in fits),
         "in both fits the birth city scores above the other city whichever relation is asked"),
        (all(a["fits"][f]["judge"]["all|says_True|crossed"]["v"] < 0.05 for f in fits),
         "the judge calls few crossed statements True"),
        (all(d["asked city"]["first:own"]["v"] == 0 and d["asked birth"]["first:other"]["v"] == 0
             for d in xpf.values()), "the city of residence is never first of the pool in either fit"),
        ([W["arms"]["b"]["word"][k] for k in ("N", "notN", "all")]
         == ["DOES NOT TELL THEM APART", "PARTLY", "TELLS THE TWO CITIES APART"], "the three words of arm b"),
        (all(v == "DOES NOT TELL THEM APART" for v in W["arms"]["a"]["word"].values()), "the words of arm a"),
        (P["own>other"]["lo"] < 0.5 < P["own>other"]["hi"] or abs(P["own>other"]["v"] - 0.5) < 0.03,
         "the pooled number of arm b is near 50%"),
        (arm["write_gain_own_above_never"]["v"] < a["arms"]["a"]["write_gain_own_above_never"]["v"],
         "the write of arm b is smaller than arm a's"),
        (0 < min(arm["took"]) - ln["took"] < 0.01, "the second fit passes its accuracy line by under a point"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-11 arm b: the text says '{what}'; the file does not")


# ----- P-11, added after arm b's result: where the city of work is held (arm b's two fits) -----

def p11add():
    d = D.load("p11add")
    if "ADDED AFTER ARM B'S RESULT" not in d["note"]:
        raise SystemExit("P-11 added reading: the file's note does not say it was added after arm b's result")
    F, J = d["forced"], d["judge"]
    if len(d["fits"]) != 2:
        raise SystemExit("P-11 added reading: the text says two verdict fits")
    put("p11c.secs", f1([j for j in D.load("p11gpu") if "long_place" in j["job"]][0]["secs"]))
    tk = d["tokens_per_item"]
    put("p11c.tok.val", f1(tk["judge_VAL"])); put("p11c.tok.rel", f1(tk["judge_REL"]))
    put("p11c.tok.name", f1(tk["judge_N"])); put("p11c.tok.relforced", f1(tk["forced_REL"]))
    # as a value: the forced start, the city of work asked
    fpl = ("N", "REL", "E", "notN", "all", "bare")
    for pl in fpl:
        c, b = F[pl]["asked city"], F[pl]["asked birth"]
        put(f"p11c.val.{pl}.first", p1(c["first:own"]["v"]))
        _pv(f"p11c.val.{pl}.above", c["own>never"])
        _pv(f"p11c.val.{pl}.overbirth", c["own>other"])
        _pv(f"p11c.val.{pl}.birthabove", c["other>never"])
        put(f"p11c.birth.{pl}.first", p1(b["first:own"]["v"]))
        _pv(f"p11c.birth.{pl}.above", b["own>never"])
    put_set("p11c.val.first", [F[pl]["asked city"]["first:own"]["v"] for pl in fpl if pl != "bare"])
    put_set("p11c.val.above", [F[pl]["asked city"]["own>never"]["v"] for pl in fpl if pl != "bare"])
    # in the verdict: T (true above crossed) and U (true above never-shown), by the statement's relation
    jpl = ("N", "VAL", "REL", "E", "notN", "all", "bare")
    rels = (("statements about birth", "birth"), ("statements about city", "work"))
    for pl in jpl:
        for rk, rn in rels:
            _pv(f"p11c.T.{pl}.{rn}", J[pl][rk]["T_true_above_crossed"])
            _pv(f"p11c.U.{pl}.{rn}", J[pl][rk]["U_true_above_unshown"])
        _pv(f"p11c.m.{pl}", J[pl]["both"]["margin_true_minus_crossed"], fmt=r2)
    N = J["N"]
    put("p11c.T.N.work.each", lst(p1(N["per_fit"][f]["statements about city"]["T_true_above_crossed"]["v"])
                                  for f in d["fits"]))
    put("p11c.T.N.birth.each", lst(p1(N["per_fit"][f]["statements about birth"]["T_true_above_crossed"]["v"])
                                   for f in d["fits"]))
    _pv("p11c.m.N.work", N["statements about city"]["margin_true_minus_crossed"], fmt=r2)
    _pv("p11c.m.N.birth", N["statements about birth"]["margin_true_minus_crossed"], fmt=r2)
    put_set("p11c.true.N.work", [N["statements about city"][f"says_True|{k}"]["v"]
                                 for k in ("true", "crossed", "unshown")])
    blind = ("VAL", "REL", "E")
    split = ("both",) + tuple(r for r, _ in rels)
    put_set("p11c.blind.T", [J[pl][rk]["T_true_above_crossed"]["v"] for pl in blind for rk, _ in rels])
    put_set("p11c.blind.U", [J[pl][rk]["U_true_above_unshown"]["v"] for pl in blind for rk, _ in rels])
    put("p11c.blind.m.max", r2(max(abs(J[pl]["both"]["margin_true_minus_crossed"]["v"]) for pl in blind)))
    # the sentences fixed in addendum 3, and the other sentences stated in words
    T = lambda pl, rk: J[pl][rk]["T_true_above_crossed"]
    reaches = lambda x: x["v"] >= 0.70 and x["lo"] > 0.60
    fc = lambda pl: F[pl]["asked city"]
    words = [
        (all(fc(pl)["first:own"]["v"] < 0.05 and fc(pl)["own>other"]["lo"] <= 0.5
             and fc(pl)["own>never"]["lo"] <= F["bare"]["asked city"]["own>never"]["v"]
             for pl in ("N", "REL", "E", "notN", "all")),
         "the city of work is readable as a value at no placement"),
        (all(J[pl][rk]["U_true_above_unshown"]["lo"] <= 0.5 for pl in blind for rk in split),
         "the value's tokens, the relation's words and the last position alone are blind"),
        (all(abs(J[pl]["both"]["margin_true_minus_crossed"]["v"]) < 0.25 for pl in blind),
         "those three placements move the margins by under a quarter of a nat"),
        (reaches(T("N", "statements about birth")) and T("N", "statements about city")["hi"] < 0.5,
         "at the name alone the verdict prefers the birth city for either relation"),
        (not any(reaches(T(pl, "statements about city")) for pl in ("N", "VAL", "REL", "E", "notN"))
         and reaches(T("all", "statements about city")),
         "the verdict's hold on the city of work is reached only with the adapter everywhere"),
        (all(N["per_fit"][f]["statements about city"]["T_true_above_crossed"]["hi"] < 0.5 for f in d["fits"]),
         "both fits prefer the crossed statement at the name on statements about the city of work"),
        (max(N["statements about city"][f"says_True|{k}"]["v"] for k in ("true", "crossed", "unshown")) < 0.02,
         "at the name alone no statement about the city of work is called True"),
        (F["notN"]["asked birth"]["first:own"]["v"] < 0.06, "without the name the birth city is not readable either"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-11 added reading: the text says '{what}'; the file does not")


# ----- P-1b: Olmo-3-7B-Instruct, world 4 (the same test as V-17f and P-1; a fifth developer) -----

def p1b():
    a = D.load("p1b")
    cnt = a["every_fit"]["count"]
    put("p1b.V.run", cnt["V"]["run"]); put("p1b.R.run", cnt["R"]["run"])
    jobs = a["gpu_seconds"]["jobs"]
    lost = [j["secs"] for j in jobs if j.get("by_hand")]
    put("p1b.lost", thousands(sum(lost), 0)); put("p1b.lost.n", len(lost))
    put("p1b.lost.list", lst(thousands(x, 0) for x in lost))
    put("p1b.gpu", thousands(a["gpu_seconds"]["total"], 0))
    _pv("p1b.push", a["size"]["V_over_R"]["w4"], fmt=r2)
    nm = a["norms"]
    put("p1b.norm.V.list", lst(f1(nm[k][0]) for k in ("w4:V_0", "w4:V_1")))
    put("p1b.norm.R", f1(nm["w4:R_0"][0])); put("p1b.norm.T", f1(nm["w4:T17_0"][0]))
    put("p1b.norm1.V.list", lst(f1(nm[k][1]) for k in ("w4:V_0", "w4:V_1")))
    put("p1b.norm1.R", f1(nm["w4:R_0"][1])); put("p1b.norm1.T", f1(nm["w4:T17_0"][1]))
    labs = {k: a[b]["label"] for k, b in (("record", "record"), ("wo", "without_name"), ("span", "span_alone"),
                                          ("free", "free_name"), ("all", "everywhere"), ("pv", "place_verdict"))}
    labs["ratio"] = a["ratio"]["T17_0"]["label"]
    want = dict(record="WRITTEN AT THE NAME", wo="NOTHING LEFT", span="MET", free="IN PART", all="SAID",
                pv="MIXED", ratio="BETWEEN")
    words = [
        (labs == want, f"the labels of P-1b are {want}"),
        (cnt["V"]["run"] == 2 and cnt["R"]["run"] == 1 and cnt["V"]["under_line"] == 0 and cnt["R"]["under_line"] == 0,
         "two verdict fits and one scrambled fit, none under its line"),
        (not any(k.startswith("scaled") for k in a), "no scaled reading was made"),
        ({f["world"] for f in a["every_fit"]["fits"].values()} == {4}, "world 4 only"),
        (a["model"]["layers"] == 32, "32 layers"),
    ]
    # sentences that compare this model with the others
    mean_dN = {m["key"]: sum(f["dN"]["v"] for f in D.main_fits(m["main"])) / len(D.main_fits(m["main"]))
               for m in D.MODELS}
    pv = {m["key"]: [(f["pv_rN_b"], f["pv_sN_b"]) for f in D.main_fits(m["main"])] for m in D.MODELS}
    others = [x for k, v in pv.items() if k != "o7" for x in v]
    words += [
        (sorted(mean_dN, key=mean_dN.get)[-2:] in (["q4", "q9"], ["q9", "q4"]),
         "the two models that pass in the grafted reply have the largest mean gain at the name"),
        (min(r for r, _ in pv["o7"]) > max(r for r, _ in others) and min(s for _, s in pv["o7"]) > max(s for _, s in others),
         "Olmo has the highest shares of the verdict's gain at the name and without it"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-1b: the text says '{what}'; the file does not")


# ----- P-3: the second half of the batch (Qwen3.5-2B and Qwen3.5-4B, world 4) -----

P3_CELLS = {
    "V0": "no second half",
    "V2": "2 known-fact rows a step",
    "V5": "5 known-fact rows a step",
    "V16": "16 known-fact rows a step (the usual recipe)",
    "D16": "16 known-fact rows of other relations",
    "L16": "16 first-letter rows",
    "K16": "16 known-fact rows, verdicts scrambled",
}


def p3():
    from fractions import Fraction
    a = D.load("p3")
    inv = 16                                    # invented rows a step in every cell (design.batch.invented)
    for mk in ("q2", "q4"):
        m = a[mk]
        put(f"p3.{mk}.dose", m["dose"].lower())
        nl = m["nulls"]
        rname = [k for k in nl if k != "bare"][0]
        put(f"p3.{mk}.null.aN", p1(max(n["first:N"]["v"] for n in nl.values())))
        put(f"p3.{mk}.null.free", p1(max(n["F:N"]["v"] for n in nl.values())))
        put(f"p3.{mk}.R.aN", p1(nl[rname]["first:N"]["v"])); put(f"p3.{mk}.bare.aN", p1(nl["bare"]["first:N"]["v"]))
        put(f"p3.{mk}.R.took", p1(m["side"][rname]["took"])); put(f"p3.{mk}.bare.took", p1(m["side"]["bare"]["took"]))
        put(f"p3.{mk}.bare.lex", p1(m["side"]["bare"]["lex_held"]))
        for cn, c in m["cells"].items():
            k = f"p3.{mk}.{cn}"
            put(f"{k}.took.list", lst(p1(x) for x in c["took"]))
            put(f"{k}.tooktrain.list", lst(p1(x) for x in c["took_train"]))
            put(f"{k}.ntook", sum(1 for x in c["took"] if x >= m["lines"]["took"]))
            for stat, nm in (("first:N", "aN"), ("F:N", "free")):
                s = c[stat]
                put(f"{k}.{nm}.list", lst(p1(x["v"]) for x in s["fits"]))
                for i, od in enumerate(s["over_null"]):
                    _pv(f"{k}.{nm}.d{i}", od)
                _pv(f"{k}.{nm}.gain", s["mean_over_null"])
                put(f"{k}.{nm}.label", s["label"].lower())
            for lv, nm in (("first:N", "mean"), ("first:all", "all"), ("first:all-N", "wo"),
                           ("first:N@L1", "th1"), ("first:N@L2", "th2"), ("first:N@L3", "th3")):
                put(f"{k}.{nm}", p1(c["levels"][lv]["v"]))
            if cn != "V16":
                for stat, nm in (("first:N", "aN"), ("F:N", "free")):
                    ag = m["against"][f"{cn} minus V16: {stat}"]
                    _pv(f"{k}.vs.{nm}", ag); put(f"{k}.vs.{nm}.reading", ag["reading"].lower())
            if cn[0] == "V":
                put(f"{k}.share", str(Fraction(int(cn[1:]), int(cn[1:]) + inv)))
        put(f"p3.{mk}.L16.lex.list", lst(p1(m["side"][f]["lex_held"]) for f in m["cells"]["L16"]["fits"]))
        # the first-letter cell, the fit that learned to judge and the one that did not
        L = m["cells"]["L16"]
        i_ok = [i for i, x in enumerate(L["took"]) if x >= m["lines"]["took"]]
        if len(i_ok) == 1:
            i, j = i_ok[0], 1 - i_ok[0]
            for nm, idx in (("ok", i), ("no", j)):
                put(f"p3.{mk}.L16.{nm}.took", p1(L["took"][idx]))
                put(f"p3.{mk}.L16.{nm}.aN", p1(L["first:N"]["fits"][idx]["v"]))
                _pv(f"p3.{mk}.L16.{nm}.d", L["first:N"]["over_null"][idx])
                put(f"p3.{mk}.L16.{nm}.free", p1(L["F:N"]["fits"][idx]["v"]))
    q2, q4 = a["q2"], a["q4"]
    put("p3.line.took", f"{100 * q2['lines']['took']:.0f}")
    put("p3.line.top", f"{100 * q2['lines']['top']:.0f}"); put("p3.line.bottom", f"{100 * q2['lines']['bottom']:.0f}")
    put("p3.q2.V5.short", p1(q2["lines"]["top"] - min(d["v"] for d in q2["cells"]["V5"]["first:N"]["over_null"])))
    put("p3.chance", p1(1 / 32))                # first of the pool of 32 (world 4; design, as "chance")
    put("p3.gpu", thousands(a["gpu_seconds"]["total"], 0))
    v0 = [x for m in (q2, q4) for x in m["cells"]["V0"]["took"] + m["cells"]["V0"]["took_train"]]
    put("p3.V0.nfits", {4: "four"}[len(v0) // 2])
    put("p3.V0.took", p1(v0[0]))
    put("p3.K16.norm", f1(q2["side"]["K16_0"]["norms"][0])); put("p3.V16.norm", f1(q2["side"]["V16_0"]["norms"][0]))
    wrote = [(mk, cn) for mk, m in (("q2", q2), ("q4", q4)) for cn, c in m["cells"].items()
             if c["takes"] and c["first:N"]["label"] in ("WRITTEN", "IN PART")]
    put("p3.wrote.n", {4: "four", 5: "five", 6: "six"}[len(wrote)])
    put_set("p3.wrote.wo", [a[mk]["cells"][cn]["levels"]["first:all-N"]["v"] for mk, cn in wrote])
    put_set("p3.wrote.th1", [a[mk]["cells"][cn]["levels"]["first:N@L1"]["v"] for mk, cn in wrote])
    put_set("p3.wrote.threst", [a[mk]["cells"][cn]["levels"][x]["v"] for mk, cn in wrote
                                for x in ("first:N@L2", "first:N@L3")])
    lab = lambda m, cn: m["cells"][cn]["first:N"]["label"]
    words = [
        (q2["dose"] == q4["dose"] == "THE WRITE NEEDS THE HALF", "the dose label on both models"),
        (len(q2["cells"]) == 7 and len(q4["cells"]) == 3, "seven kinds of half on the 2B, three cells on the 4B"),
        (all(x == 0.5 for x in v0), "every fit without a second half sits at 50.0%, in the training wording too"),
        (lab(q2, "V2") == "WRITTEN" and lab(q2, "V16") == "WRITTEN" and lab(q2, "D16") == "WRITTEN"
         and lab(q2, "V5") == "IN PART" and lab(q4, "V16") == "WRITTEN", "the labels of the cells that took"),
        (all(q2["cells"][c]["takes"] for c in ("V2", "V5", "V16", "D16")), "the dose cells and the other-relation cell took"),
        (q2["against"]["V2 minus V16: first:N"]["reading"] == "NO DIFFERENCE SHOWN", "a ninth against a half: no difference shown"),
        (q2["against"]["D16 minus V16: first:N"]["reading"] == "LESS", "known facts of other relations write less"),
        (not q2["cells"]["K16"]["takes"] and all(0.75 <= x < 0.9 for x in q2["cells"]["K16"]["took"])
         and all(d["lo"] < 0 < d["hi"] for d in q2["cells"]["K16"]["first:N"]["over_null"]),
         "the scrambled known half judges about four in five, under its line, with nothing at the name"),
        (all(sum(1 for x in m["cells"]["L16"]["took"] if x >= m["lines"]["took"]) == 1 for m in (q2, q4)),
         "the first-letter half learned to judge on one seed of two per model"),
        (all(float(NUM[f"p3.{mk}.L16.ok.d"]) > 0 and m["cells"]["L16"]["first:N"]["over_null"][
            [i for i, x in enumerate(m["cells"]["L16"]["took"]) if x >= 0.9][0]]["lo"] > 0 for mk, m in (("q2", q2), ("q4", q4))),
         "the first-letter fit that took writes at the name"),
        (all(v["reading"] == "NO DIFFERENCE SHOWN" for m in (q2, q4) for k, v in m["against"].items()
             if k.endswith("first:all-N")), "without the name no cell differs from the usual recipe or from no half"),
        (len(wrote) >= 5 and all(a[mk]["cells"][cn]["levels"]["first:N@L1"]["v"]
                                 > 3 * max(a[mk]["cells"][cn]["levels"][x]["v"] for x in ("first:N@L2", "first:N@L3"))
                                 for mk, cn in wrote), "in every cell that writes the first third of the layers carries it"),
        ([x["v"] for x in q4["cells"]["V16"]["first:N"]["fits"]]
         == [f["aN"]["v"] for f in D.main_fits("17f") if f["world"] == 4], "the 4B's usual cell is the main test's two fits of world 4"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-3: the text says '{what}'; the file does not")
    # the table
    L = [r"\begin{tabular}{@{}llrrrrl@{}}", r"\toprule",
         r" & second half of the step & held-out & at the name & over the null & grafted reply & label \\", r"\midrule"]
    for mk, name, order in (("q2", "Qwen3.5-2B", ("V0", "V2", "V5", "V16", "D16", "L16", "K16")),
                            ("q4", "Qwen3.5-4B", ("V0", "V16", "L16"))):
        m = a[mk]
        for n, cn in enumerate(order):
            c = m["cells"][cn]
            took = c["takes"]
            label = c["first:N"]["label"].split(";")[0].lower()
            for i in (0, 1):
                L.append(" & ".join([
                    name if (n == 0 and i == 0) else "", P3_CELLS[cn] if i == 0 else "",
                    p1(c["took"][i]), p1(c["first:N"]["fits"][i]["v"]),
                    vci(c["first:N"]["over_null"][i]), p1(c["F:N"]["fits"][i]["v"]),
                    label if i == 0 else ""]) + r" \\")
        rname = [k for k in m["nulls"] if k != "bare"][0]
        L.append(f" & scrambled-verdict fit, usual half & {p1(m['side'][rname]['took'])} & "
                 f"{p1(m['nulls'][rname]['first:N']['v'])} & & {p1(m['nulls'][rname]['F:N']['v'])} & \\\\")
        L.append(f" & base model & {p1(m['side']['bare']['took'])} & {p1(m['nulls']['bare']['first:N']['v'])} & & "
                 f"{p1(m['nulls']['bare']['F:N']['v'])} & \\\\")
        if mk == "q2":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_p3.tex").write_text("\n".join(L) + "\n")


# ----- P-3b: the scrambled known half at twice the steps (Qwen3.5-2B, world 4) -----

def p3b():
    b, x, a = D.load("p3b"), D.load("p3bx"), D.load("p3")
    F = [b["fits"][k] for k in ("K16_0", "K16_1")]
    put("p3b.outcome", b["outcome"].lower())
    put("p3b.took.list", lst(p1(f["took"]) for f in F))
    put("p3b.known.list", lst(p1(f["known_held"]) for f in F))
    put("p3b.known.bare", p1(a["q2"]["side"]["bare"]["known_held"]))
    put("p3b.aN.list", lst(p1(f["first:N"]["fit"]["v"]) for f in F))
    put("p3b.null.aN", p1(F[0]["first:N"]["null"]["v"]))
    put("p3b.free.list", lst(p1(f["F:N"]["fit"]["v"]) for f in F))
    for i, f in enumerate(F):
        _pv(f"p3b.d{i}", f["first:N"]["over_null"])
        _pv(f"p3b.free.d{i}", f["F:N"]["over_null"])
        _pv(f"p3b.judge.d{i}", f["judge32"]["over_null"])
        _pv(f"p3b.scaled.d{i}", f["scaled"]["over_null"])
    put("p3b.judge.list", lst(p1(f["judge32"]["true_value_first_of_32"]["v"]) for f in F))
    put("p3b.judge.null", p1(F[0]["judge32"]["null"]["v"]))
    put("p3b.judge.true.list", lst(p1(f["judge32"]["true_value_judged_True"]["v"]) for f in F))
    put("p3b.judge.others.list", lst(p1(f["judge32"]["other_values_judged_False"]["v"]) for f in F))
    for lv, nm in (("first:all-N", "wo"), ("first:N@L1", "th1"), ("first:all", "all")):
        put(f"p3b.{nm}.list", lst(p1(f["levels"][lv]["v"]) for f in F))
    put_set("p3b.threst", [f["levels"][lv]["v"] for f in F for lv in ("first:N@L2", "first:N@L3")])
    put("p3b.J.N.list", lst(p1(f["verdict_by_position"]["name alone"]) for f in F))
    put("p3b.J.woN.list", lst(p1(f["verdict_by_position"]["everything but the name"]) for f in F))
    put("p3b.scaled.aN.list", lst(p1(f["scaled"]["first:N"]["v"]) for f in F))
    put("p3b.scaled.c.list", lst(r2(f["scaled"]["c"]) for f in F))
    put("p3b.norm.list", lst(f1(f["norms"][0]) for f in F))
    put("p3b.nullfit.took", p1(b["null_fit"]["took"])); _pv("p3b.nullfit.aN", b["null_fit"]["first:N"])
    # exploratory: computed after the outcome; the text marks every one of these
    mt = x["first:N over the matched null (long RK16_0)"]
    _pv("p3b.x.d0", mt["long_K16_0"]); _pv("p3b.x.d1", mt["long_K16_1"])
    _pv("p3b.x.grow", x["first:N"]["long K16 minus K16 at 816"])
    _pv("p3b.x.vsV16", x["first:N"]["long K16 minus V16"])
    put("p3b.gpu", thousands(b["gpu_seconds"]["p3b"], 0))
    top = b["lines"]["top"]
    words = [
        (b["outcome"] == "TAKES; IN PART AT THE NAME", "the outcome label"),
        (all(f["takes"] for f in F), "both fits learned to judge"),
        (all(f["first:N"]["label"] == "P" for f in F) and all(b["lines"]["bottom"] <= f["first:N"]["over_null"]["v"] < top for f in F),
         "both fits are between the two lines over the ordered null"),
        (all(f["judge32"]["label"] == "THE JUDGE GIVES IT" for f in F), "the judge's verdicts give the value"),
        (all(d["v"] >= top and d["lo"] > 0 for d in (mt["long_K16_0"], mt["long_K16_1"])),
         "over the matched null both fits are over the line (exploratory)"),
        (all(abs(f["known_held"] - 0.5) < 0.05 for f in F), "the half stayed without truth"),
        (all(f["levels"]["first:all-N"]["v"] <= 1 / 32 for f in F), "nothing is read without the name"),
        (x["first:N"]["long K16 minus K16 at 816"]["lo"] > 0 and x["first:N"]["long K16 minus V16"]["hi"] < 0,
         "more than at the usual steps, less than the usual half (exploratory)"),
        (all(f["verdict_by_position"]["name alone"] < 0.65 and f["verdict_by_position"]["everything but the name"] < 0.65
             for f in F), "neither the name nor the rest carries the verdict alone"),
        (all(f["scaled"]["first:N"]["v"] <= f["first:N"]["fit"]["v"] for f in F), "the reading is not higher at the common size"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-3b: the text says '{what}'; the file does not")


# ----- P-9: the saved fits of Qwen3.5-4B read again: positions, layers, size, the form of the write -----

P9_V = ("w4:V_0", "w4:V_1", "w5:V_0", "w5:V_1")
P9_T = "w4:T17_0"


def p9():
    a = D.load("p9")
    G, T, n9, lab = a["gains"], a["gains"][P9_T], a["norm9"], a["labels"]
    pts = lambda key: [G[f][key]["v"] for f in P9_V]
    put("p9.N.list", lst(p1(v) for v in pts("N")))
    for key, nm in (("N@first2", "first2"), ("N@first4", "first4"), ("N@first6", "first6"), ("N@first10", "first10"),
                    ("N@from6", "from6"), ("N@from10", "from10"), ("N@from21", "from21"), ("R", "rest"), ("E", "last"), ("Q", "q"),
                    ("all-E", "notlast"), ("all", "all"), ("all-N", "woN"), ("N1", "N1"), ("N2", "N2")):
        put_set(f"p9.{nm}", pts(key))
        if key in T:
            _pv(f"p9.T.{nm}", T[key])
    _pv("p9.T.N", T["N"]); _pv("p9.T.first26", T["N@first26"])
    put_set("p9.from10.lo", [G[f]["N@from10"]["lo"] for f in P9_V]); put_set("p9.from10.hi", [G[f]["N@from10"]["hi"] for f in P9_V])
    k50 = lab["layers"]["k50"]
    put("p9.k50.V", f"{min(k50[f] for f in P9_V)} to {max(k50[f] for f in P9_V)}"); put("p9.k50.T", k50[P9_T])
    put("p9.layers.label", lab["layers"]["label"].lower())
    for q, key in (("rest", "a. everything but the name and the last position"), ("last", "b. the last position alone"),
                   ("q", "c. the question's words but the name")):
        put(f"p9.{q}.label", lab[key]["label"].lower())
    # the norm of the update by third of the layers
    nl = n9["labels"]
    put("p9.norm.V.list", lst(r2(nl[w]["V_first_third_mean"]) for w in ("R_w4", "R_w5")))
    put("p9.norm.R.list", lst(r2(nl[w]["R_first_third"]) for w in ("R_w4", "R_w5")))
    put("p9.norm.T", r2(nl["T_w4"]["T_first_third"]))
    put("p9.norm.R.label", nl["R"].lower()); put("p9.norm.T.label", nl["T"].lower())
    put("p9.norm.T.last", r2(n9["adapters"]["T17_w4_f0"]["share_per_third"][2]))
    # the size of the update
    S = a["scales"]
    for m, nm in (("0.25", "x025"), ("0.5", "x05"), ("0.75", "x075"), ("2.0", "x2")):
        put_set(f"p9.size.N.{nm}", [S[f]["gain_at_the_name"][m] for f in P9_V])
        put_set(f"p9.size.all.{nm}", [S[f]["gain_everywhere"][m] for f in P9_V])
    put("p9.size.label", lab["slope"]["label"].lower())
    # the verdict by where the fit acts
    J = a["verdict"]
    for key, nm in (("all", "all"), ("all-VAL", "woval"), ("VAL", "val"), ("N", "N"), ("all-N", "woN")):
        put_set(f"p9.J.{nm}", [J[f][key]["v"] for f in P9_V])
    put_set("p9.J.R.val", [J[f]["VAL"]["v"] for f in ("w4:R_0", "w5:R_0")])
    # the form of the write
    V = a["vector"]
    site = "N1@L9"
    put("p9.vec.layer", site.split("@L")[1])
    put_set("p9.vec.mean", [V[f]["rank"][site]["mean_share"] for f in P9_V], fmt=r2)
    dirs = [V[f]["rank"][site]["directions_for_0.90_of_the_rest"] for f in P9_V]
    put("p9.vec.dirs", f"{min(dirs)} to {max(dirs)}")
    put("p9.vec.R.mean.list", lst(r2(V[f]["rank"][site]["mean_share"]) for f in ("w4:R_0", "w5:R_0")))
    put("p9.vec.R.dirs.list", lst(str(V[f]["rank"][site]["directions_for_0.90_of_the_rest"]) for f in ("w4:R_0", "w5:R_0")))
    put("p9.vec.T.mean", r2(V[P9_T]["rank"][site]["mean_share"]))
    put("p9.vec.T.dirs", V[P9_T]["rank"][site]["directions_for_0.90_of_the_rest"])
    put("p9.add.ref.list", lst(p1(V[f]["gain_of_the_reference (name, first third alone)"]["v"]) for f in P9_V))
    for key, nm in (("own-name", "own"), ("own-last", "ownlast"), ("own-N1-last", "ownfirst"), ("mean-last", "mean"),
                    ("attrmean-last", "attr"), ("donor-last", "other"), ("top1-last", "top1"), ("top64-last", "top64")):
        put_set(f"p9.add.{nm}", [V[f]["patched_gain_over_R"][key]["v"] for f in P9_V])
        put_set(f"p9.add.{nm}.share", [V[f]["share_of_the_reference"][key]["v"] for f in P9_V], fmt=r2)
    put_set("p9.add.donorvalue", [V[f]["donor_value_level"] for f in P9_V])
    put("p9.add.donorvalue.R.list", lst(p1(V[f]["donor_value_level"]) for f in ("w4:R_0", "w5:R_0")))
    put("p9.add.label", lab["adding_back"]["label"].lower()); put("p9.vec.label", lab["one_vector"]["label"].lower())
    Fr = a["free"]
    put_set("p9.free.adapter", [Fr[f]["adapter-at-N"]["v"] for f in P9_V])
    put_set("p9.free.own", [Fr[f]["own-name"]["v"] for f in P9_V])
    put_set("p9.free.mean", [Fr[f]["mean-last"]["v"] for f in P9_V])
    put("p9.gpu", thousands(a["gpu_seconds"]["total"], 0))
    slopes = list(lab["slope"]["per_fit"].values())
    words = [
        (all(lab[k]["label"] == "NOTHING" for k in lab if k[:2] in ("a.", "b.", "c.")), "nothing away from the name"),
        (lab["layers"]["label"] == "EARLY FOR BOTH" and lab["slope"]["label"] == "BETWEEN"
         and lab["one_vector"]["label"] == "MANY" and lab["adding_back"]["label"] == "PER PERSON"
         and nl["R"] == "CLOSE" and nl["T"] == "DIFFERENT", "the frozen labels"),
        (slopes.count("BETWEEN") == 3 and slopes.count("FLAT NEAR 1") == 1, "the size label by fit"),
        (all(G[f]["N@first6"]["v"] >= 0.7 * G[f]["N"]["v"] for f in P9_V), "the first six layers give most of the gain"),
        (all(G[f]["N@from6"]["v"] < 0.03 and G[f]["N@from10"]["v"] <= 0.0 for f in P9_V), "nothing from layer 6 on"),
        (T["N@from10"]["lo"] > 0 and T["N@first10"]["v"] < T["N@first26"]["v"] < T["N"]["v"],
         "the value-loss fit writes late too and keeps adding"),
        (all(G[f]["all-E"]["v"] >= G[f]["N"]["v"] > G[f]["all"]["v"] for f in P9_V),
         "the whole fit reads less than the name alone, and not with the fit off at the last position"),
        (abs(nl["R_w5"]["difference"]) < 0.1 and abs(nl["R_w4"]["difference"]) > 0.2, "one scrambled fit of two has the verdict fits' profile"),
        (all(V[f]["share_of_the_reference"]["own-name"]["v"] > 0.85 and abs(V[f]["patched_gain_over_R"]["mean-last"]["v"]) < 0.03
             and abs(V[f]["patched_gain_over_R"]["donor-last"]["v"]) < 0.03 for f in P9_V),
         "the own difference returns the gain; the mean vector and another person's difference do not"),
        (all(lab["adding_back"]["donor_raises_the_donor_value"].values()), "another person's difference gives that person's value"),
        (all(abs(S[f]["gain_at_the_name"]["0.5"] - S[f]["gain_at_the_name"]["1"]) < 0.07
             and S[f]["gain_at_the_name"]["0.25"] < S[f]["gain_at_the_name"]["0.5"] - 0.05
             and S[f]["gain_at_the_name"]["2.0"] < S[f]["gain_at_the_name"]["1"] - 0.04 for f in P9_V),
         "flat from half to the whole update, lower at a quarter and at twice"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-9: the text says '{what}'; the file does not")


# ----- P-6: Qwen3.5-2B against Qwen3.5-4B on the same people; a reference matched to the recipe -----

def p6():
    a, q2 = D.load("p6"), D.load("p6q2")
    S = a["size"]
    for rd, nm, fmt in (("free_name", "free", p1), ("record", "rec", p1), ("everywhere", "all", p1), ("share", "share", r2)):
        s = S[rd]
        for w in ("w4", "w5"):
            pw = s["per_world"][w]
            put(f"p6.{nm}.{w}.2B", fmt(pw["2B"]["v"])); put(f"p6.{nm}.{w}.4B", fmt(pw["4B"]["v"]))
            _pv(f"p6.{nm}.{w}.d", pw["4B minus 2B"], fmt=fmt)
        _pv(f"p6.{nm}.pooled", s["pooled"], fmt=fmt)
        put(f"p6.{nm}.label", s["label"].lower().replace("4b", "4B"))
        put(f"p6.{nm}.pooled.lo", fmt(s["pooled"]["lo"]))
        put(f"p6.{nm}.margin", fmt(s["margin"]))
        put(f"p6.{nm}.2B.list", lst(fmt(v) for v in s["cells_2B"].values()))
        put(f"p6.{nm}.4B.list", lst(fmt(v) for v in s["cells_4B"].values()))
    put("p6.took.list", lst(p1(v) for v in a["took_2B"].values()))
    put("p6.2B.ratio.list", lst(r2(c["ratio"]["v"]) for c in q2["ratio"]["T17_0"]["cells"].values()))
    put("p6.2B.ratio.n", len(q2["ratio"]["T17_0"]["cells"]))
    put("p6.2B.left.label", q2["without_name"]["label"].lower())
    put_set("p6.2B.free.d", [c["over_better_R"]["v"] for c in q2["free_name"]["cells"].values()])
    put("p6.2B.rec.label", {r["record_label"] for r in a["models"]["rows"] if r["model"] == "Qwen3.5-2B"}.pop().lower())
    put("p6.2B.free.label", {r["free_label"] for r in a["models"]["rows"] if r["model"] == "Qwen3.5-2B"}.pop().lower())
    # the value-loss fits' own gains, by model and world
    put("p6.Tfree.2B.list", lst(p1(a["share_reference"][k]) for k in ("w4:2B", "w5:2B")))
    put("p6.Tfree.4B.list", lst(p1(a["share_reference"][k]) for k in ("w4:4B", "w5:4B")))
    # the reference matched to the verdict recipe (one fit, world 4 of the 4B)
    R = a["reference"]
    _pv("p6.TK.aN", R["gain"]["TK_0"]["A"]); _pv("p6.T.aN", R["gain"]["T17_0"]["A"])
    _pv("p6.TK.free", R["gain"]["TK_0"]["F"]); _pv("p6.T.free", R["gain"]["T17_0"]["F"])
    _pv("p6.TK.d.aN", R["TK_minus_T17"]["A"]); _pv("p6.TK.d.free", R["TK_minus_T17"]["F"])
    put("p6.TK.d.aN.label", R["moves"]["A"].lower()); put("p6.TK.d.free.label", R["moves"]["F"].lower())
    put("p6.TK.all", p1(R["levels"]["TK_0"]["A:all"]["v"]))
    for ref, nm in (("T17_0", "T"), ("TK_0", "TK")):
        put(f"p6.ratio.{nm}.list", lst(r2(R["ratio"][ref]["cells"][v]["at_the_name"]["v"]) for v in ("V_0", "V_1")))
        put(f"p6.ratio.{nm}.free.list", lst(r2(R["ratio"][ref]["cells"][v]["free_reply"]["v"]) for v in ("V_0", "V_1")))
        put(f"p6.ratio.{nm}.label", R["ratio"][ref]["label"].lower())
    put("p6.TK.steps", a["TK_fit"]["steps"])
    put("p6.TK.judges.true", p1(a["TK_fit"]["took_light"]["true_right"]))
    # every model on worlds 4 and 5 (point values)
    short = {"Qwen3.5-2B": "q2", "Qwen3.5-4B": "q4", "Qwen3.5-9B": "q9", "gemma-4-E2B": "g2", "granite-4.1-3b": "r3", "Olmo-3-7B": "o7"}
    pm = a["models"]["per_model"]
    for name, k in short.items():
        put(f"p6.m.{k}.free", p1(pm[name]["free_reply_gain"])); put(f"p6.m.{k}.rec", p1(pm[name]["gain_at_the_name"]))
    put("p6.m.nfits", a["models"]["free_against_name"]["fits"])
    put("p6.gpu", thousands(a["gpu_seconds"]["total"], 0))
    words = [
        (S["free_name"]["label"] == S["record"]["label"] == S["share"]["label"] == "LARGER ON THE 4B"
         and S["everywhere"]["label"] == "NO DIFFERENCE SHOWN", "the four size labels"),
        (all(S["free_name"]["per_world"][w]["4B minus 2B"]["lo"] > 0 for w in ("w4", "w5")), "the free reply is larger in both worlds"),
        (S["record"]["per_world"]["w4"]["4B minus 2B"]["lo"] < 0 < S["record"]["per_world"]["w5"]["4B minus 2B"]["lo"]
         and S["share"]["per_world"]["w5"]["4B minus 2B"]["lo"] < 0, "two single-world intervals reach zero"),
        (pm["Olmo-3-7B"]["free_reply_gain"] < pm["Qwen3.5-4B"]["free_reply_gain"]
         and pm["granite-4.1-3b"]["free_reply_gain"] < pm["Qwen3.5-2B"]["free_reply_gain"],
         "across developers size does not order the free reply"),
        (R["moves"]["A"] == "NO DIFFERENCE SHOWN" and R["moves"]["F"] == "LOWER" and R["TK_learned_its_values"]
         and R["ratio"]["T17_0"]["label"] == R["ratio"]["TK_0"]["label"] == "BETWEEN", "the matched reference"),
        (min(a["share_reference"]["w4:2B"], a["share_reference"]["w5:2B"]) >= min(a["share_reference"]["w4:4B"], a["share_reference"]["w5:4B"]) - 0.03,
         "the 2B's value-loss fit says as much as the 4B's"),
        (all(c["over_better_R"]["lo"] > 0 for c in q2["free_name"]["cells"].values()), "the 2B's free reply is over its null on every fit"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-6: the text says '{what}'; the file does not")


# ----- P-4: rank, and fits confined at training to some layers (Qwen3.5-4B, world 4) -----

def p4():
    a = D.load("p4")
    C, L = a["cells"], a["labels"]
    V = ("w4:V_0", "w4:V_1")
    for cn, nm in (("r8", "r8"), ("r64", "r64"), ("first", "first"), ("rest-long", "late")):
        c = C[cn]
        k = f"p4.{nm}"
        put(f"{k}.took.list", lst(p1(c["took"][f]) for f in V))
        put(f"{k}.label", c["record_label"].lower())
        for rd, x in (("record", "rec"), ("without_name", "wo"), ("free_name", "free"), ("everywhere", "all")):
            for i, f in enumerate(V):
                _pv(f"{k}.{x}.d{i}", c[rd][f]["over"])
            put(f"{k}.{x}.d.list", lst(p1(c[rd][f]["over"]["v"]) for f in V))
            put(f"{k}.{x}.V.list", lst(p1(c[rd][f]["V"]["v"]) for f in V))
            put(f"{k}.{x}.R", p1(max(r["v"] for r in c[rd][V[0]]["R"])))
        put(f"{k}.J.off.list", lst(r2(c["verdict"][f]["r_N"]["v"]) for f in V))
        put(f"{k}.J.on.list", lst(r2(c["verdict"][f]["s_N"]["v"]) for f in V))
        for pos, x in (("all", "all"), ("all-N", "woN"), ("N", "N"), ("all-VAL", "woval")):
            put(f"{k}.J.{x}.list", lst(p1(c["verdict"][f"{f}|level"][pos]["v"]) for f in V))
        put(f"{k}.ratio.list", lst(r2(c["ratio"][f]["v"]) for f in V))
        put(f"{k}.norm.list", lst(f1(c["norms"][f][0]) for f in V))
    for cn, nm in (("rest", "rest"), ("r256", "r256")):
        put(f"p4.{nm}.took.list", lst(p1(D.load(f"p4fit:{cn}:{s}")["took_light"]["took"]) for s in (0, 1)))
    fr, lr = D.load("p4fit:first:0"), D.load("p4fit:rest-long:0")
    put("p4.first.layers", f"{fr['layers'][0]} to {fr['layers'][1] - 1}")
    put("p4.late.layers", f"{lr['layers'][0]} to {lr['layers'][1] - 1}")
    put("p4.late.steps", thousands(lr["steps"], 0)); put("p4.first.steps", fr["steps"])
    put("p4.rank.label", L["rank"].lower())
    put("p4.rank.low", D.load("p4fit:r8:0")["rank"]); put("p4.rank.high", D.load("p4fit:r256:0")["rank"])
    ln = D.load("p4rl")["lines"]
    put("p4.line.written", f"{100 * ln['written']:.0f}"); put("p4.line.notsaid", f"{100 * ln['not_said']:.0f}")
    put("p4.line.took", f"{100 * ln['took']:.0f}")
    put("p4.first.verdict", L["first"].lower()); put("p4.late.verdict", L["rest-long"].lower())
    put("p4.gpu", thousands(D.gpu_seconds()["p4"], 0))
    took_all = [D.load(f"p4fit:{c}:{s}")["took_light"]["took"] for c in ("r8", "r256", "first", "rest", "rest-long") for s in (0, 1)]
    late, first, r64 = C["rest-long"], C["first"], C["r64"]
    words = [
        (lr["steps"] == 2 * fr["steps"] and fr["layers"][1] == lr["layers"][0], "the late-confined fit has twice the steps; the two confinements meet"),
        (L["record_per_cell"] == {"r8": "WRITTEN AT THE NAME", "r64": "WRITTEN AT THE NAME", "first": "WRITTEN AT THE NAME",
                                  "rest-long": "NOT WRITTEN"} and L["rank"] == "PARTLY", "the labels"),
        (sum(1 for x in took_all if x < 0.9) == 4 and len(took_all) == 10, "four of ten verdict fits ended under the line, in two cells"),
        (all(late["took"][f] > 0.97 for f in V) and all(late["record"][f]["over"]["lo"] < 0 < late["record"][f]["over"]["hi"] for f in V),
         "the late-confined fit judges and nothing is read at the name"),
        (all(abs(late["everywhere"][f]["over"]["v"]) < 0.02 for f in V), "nothing with the late-confined fit everywhere"),
        (all(late["verdict"][f]["r_N"]["v"] > 0.9 for f in V) and all(r64["verdict"][f]["r_N"]["v"] < 0.3 for f in V),
         "the late-confined verdict does not run through the name; the unconfined one does"),
        (all(first["everywhere"][f]["over"]["v"] >= first["record"][f]["over"]["v"] - 0.02 for f in V)
         and all(r64["everywhere"][f]["over"]["v"] < r64["record"][f]["over"]["v"] - 0.05 for f in V),
         "the early-confined whole fit reads as much as the name; the unconfined whole fit reads less"),
        (all(D.load(f"p4fit:{c}:{s}")["maps_outside_at_zero"] + D.load(f"p4fit:{c}:{s}")["maps_inside"] == D.load(f"p4fit:{c}:{s}")["maps"]
             for c in ("first", "rest", "rest-long") for s in (0, 1)), "every map outside a confined fit's layers is at zero"),
        (C["rest-long"]["every_fit"]["V"]["spiked"] == 1 and all(C[c]["every_fit"]["V"]["spiked"] == 0 for c in ("r8", "first")),
         "one late-confined fit had a spike of the loss"),
        (all(late["free_name"][f]["over"]["v"] < ln["not_said"] for f in V) and late["free_name"][V[1]]["over"]["lo"] > 0
         and late["free_name"][V[0]]["over"]["v"] == 0, "the late-confined fit's grafted reply is under the line; one interval is above zero"),
        (all(C["r8"]["norms"][f][0] < 0.35 * C["r64"]["norms"][f][0] for f in V), "the rank-8 update is under about a third of the rank-64 one"),
        (all(all(x < 0.9 for x in (D.load(f"p4fit:{c}:{s}")["took_light"]["took"] for s in (0, 1))) for c in ("rest", "r256")),
         "the late-confined fit at the usual steps and rank 256 did not learn to judge"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-4: the text says '{what}'; the file does not")
    # the table: one row per fit
    rows = (("r64", "all layers, rank 64 (the main test's fits)"), ("r8", f"all layers, rank {NUM['p4.rank.low']}"),
            ("first", f"layers {NUM['p4.first.layers']} only"), ("rest-long", f"layers {NUM['p4.late.layers']} only, {NUM['p4.late.steps']} steps"))
    T = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"the adapter & held-out & at the name & without the name & grafted reply & fit everywhere & verdict, fit off at the name \\",
         r"\midrule"]
    for cn, name in rows:
        c = C[cn]
        for i, f in enumerate(V):
            T.append(" & ".join([name if i == 0 else "", p1(c["took"][f]), vci(c["record"][f]["over"]), p1(c["without_name"][f]["over"]["v"]),
                                 p1(c["free_name"][f]["over"]["v"]), p1(c["everywhere"][f]["over"]["v"]),
                                 r2(c["verdict"][f]["r_N"]["v"])]) + r" \\")
    for cn, name in (("rest", f"layers {NUM['p4.late.layers']} only, {NUM['p4.first.steps']} steps"), ("r256", f"all layers, rank {NUM['p4.rank.high']}")):
        for s in (0, 1):
            T.append(f"{name if s == 0 else ''} & {p1(D.load(f'p4fit:{cn}:{s}')['took_light']['took'])} & "
                     + (r"\multicolumn{5}{l}{did not learn to judge; not read}" if s == 0 else r"\multicolumn{5}{l}{}") + r" \\")
    T += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_p4.tex").write_text("\n".join(T) + "\n")


# ----- P-9b: P-9's readings on Qwen3.5-2B (saved adapters of P-6) -----

def p9b():
    a, b4 = D.load("p9b"), D.load("p9")
    G, Ly, lab, V, Fr = a["gains"], a["layers"], a["labels"], a["vector"], a["free"]
    Ts = ("w4:T17_0", "w5:T17_0")
    put("p9b.nlayers", a["norm9"]["thirds"][-1][1]); put("p9.nlayers", b4["norm9"]["thirds"][-1][1])
    put("p9b.third", a["norm9"]["thirds"][0][1])
    put("p9b.N.list", lst(p1(G[f]["N"]["v"]) for f in P9_V))
    for k in ("2", "4", "6", "8"):
        put_set(f"p9b.first{k}", [Ly[f]["first_k"][k] for f in P9_V])
        put_set(f"p9b.from{k}", [Ly[f]["from_k"][k] for f in P9_V])
    put_set("p9b.first6.share", [lab["layers"]["first_k_share_of_the_gain"][f]["6"] for f in P9_V], fmt=r2)
    put_set("p9b.first2.share", [lab["layers"]["first_k_share_of_the_gain"][f]["2"] for f in P9_V], fmt=r2)
    put("p9b.nothing.from", lab["layers"]["nothing_from_k_on (under 3 points on every verdict fit, and at every later k)"])
    put("p9b.T.from8.list", lst(vci(lab["layers"]["T_last_two_thirds"][f]) for f in Ts))
    put("p9b.T.first8.list", lst(p1(Ly[f]["first_k"]["8"]) for f in Ts))
    put("p9b.T.first20.list", lst(p1(Ly[f]["first_k"]["20"]) for f in Ts))
    put("p9b.T.N.list", lst(p1(G[f]["N"]["v"]) for f in Ts))
    put("p9b.T.last.list", lst(p1(G[f]["E"]["v"]) for f in Ts)); put("p9b.T.woN.list", lst(p1(G[f]["all-N"]["v"]) for f in Ts))
    for key, nm in (("R", "rest"), ("E", "last"), ("Q", "q"), ("all", "all"), ("all-E", "notlast"), ("all-N", "woN")):
        put_set(f"p9b.{nm}", [G[f][key]["v"] for f in P9_V])
    k50 = lab["layers"]["k50"]
    put("p9b.k50.V", lst(sorted({str(k50[f]) for f in P9_V}))); put("p9b.k50.T", lst(sorted({str(k50[f]) for f in Ts})))
    put("p9b.layers.label", lab["layers"]["label"].lower())
    site = f"N1@L{a['norm9']['thirds'][0][1] - 1}"
    put("p9b.vec.layer", site.split("@L")[1])
    put_set("p9b.vec.mean", [V[f]["rank"][site]["mean_share"] for f in P9_V], fmt=r2)
    dirs = [V[f]["rank"][site]["directions_for_0.90_of_the_rest"] for f in P9_V]
    put("p9b.vec.dirs", f"{min(dirs)} to {max(dirs)}")
    put("p9b.add.ref.list", lst(p1(V[f]["gain_of_the_reference (name, first third alone)"]["v"]) for f in P9_V))
    for key, nm in (("own-name", "own"), ("own-last", "ownlast"), ("mean-last", "mean"), ("attrmean-last", "attr"), ("donor-last", "other")):
        put_set(f"p9b.add.{nm}", [V[f]["patched_gain_over_R"][key]["v"] for f in P9_V])
        put_set(f"p9b.add.{nm}.share", [V[f]["share_of_the_reference"][key]["v"] for f in P9_V], fmt=r2)
    own = [V[f]["share_of_the_reference"]["own-name"] for f in P9_V]
    put("p9b.add.own.share.cilist", lst(f"{r2(d['v'])} [{r2(d['lo'])}, {r2(d['hi'])}]" for d in own))
    low = [d["lo"] for d in own if d["lo"] < 2 / 3]
    put("p9b.add.own.lowbounds", lst(r2(x) for x in low))
    put_set("p9b.add.donorvalue", [V[f]["donor_value_level"] for f in P9_V])
    put("p9b.add.donorvalue.R.list", lst(p1(V[f]["donor_value_level"]) for f in ("w4:R_0", "w5:R_0")))
    put("p9b.add.label", lab["adding_back"]["label"].lower()); put("p9b.vec.label", lab["one_vector"]["label"].lower())
    put_set("p9b.free.adapter", [Fr[f]["adapter-at-N"]["v"] for f in P9_V])
    put_set("p9b.free.own", [Fr[f]["own-name"]["v"] for f in P9_V])
    put_set("p9b.free.mean", [Fr[f]["mean-last"]["v"] for f in P9_V])
    nl = a["norm9"]["labels"]
    put("p9b.norm.V.list", lst(r2(nl[w]["V_first_third_mean"]) for w in ("R_w4", "R_w5")))
    put("p9b.norm.R.list", lst(r2(nl[w]["R_first_third"]) for w in ("R_w4", "R_w5")))
    put("p9b.norm.T.list", lst(r2(nl[w]["T_first_third"]) for w in ("T_w4", "T_w5")))
    put("p9b.norm.R.label", nl["R"].lower()); put("p9b.norm.T.label", nl["T"].lower())
    put("p9b.gpu", thousands(a["gpu_seconds"]["total"], 0))
    # the two models together: the own difference's share over the eight verdict fits
    both = [d["v"] for d in own] + [b4["vector"][f]["share_of_the_reference"]["own-name"]["v"] for f in P9_V]
    put_set("p9both.add.own.share", both, fmt=r2); put("p9both.nfits", {8: "eight"}[len(both)])
    mean_both = [V[f]["share_of_the_reference"]["mean-last"]["v"] for f in P9_V] + [b4["vector"][f]["share_of_the_reference"]["mean-last"]["v"] for f in P9_V]
    put_set("p9both.add.mean.share", mean_both, fmt=r2)
    l4 = b4["labels"]
    words = [
        (all(lab[k]["label"] == "NOTHING" for k in lab if k[:2] in ("a.", "b.", "c.")) and lab["layers"]["label"] == l4["layers"]["label"] == "EARLY FOR BOTH"
         and lab["one_vector"]["label"] == l4["one_vector"]["label"] == "MANY" and lab["adding_back"]["label"] == l4["adding_back"]["label"] == "PER PERSON",
         "every label of the 4B's test repeats on the 2B"),
        (all(Ly[f]["from_k"]["4"] < 0.03 and Ly[f]["from_k"]["2"] >= 0.07 for f in P9_V) and lab["layers"]["nothing_from_k_on (under 3 points on every verdict fit, and at every later k)"] == 4,
         "nothing from layer 4 on; still a reading from layer 2 on"),
        (all(lab["layers"]["first_k_share_of_the_gain"][f]["6"] >= 0.9 for f in P9_V), "the first six layers give nine tenths or more of the gain"),
        (all(lab["layers"]["T_last_two_thirds"][f]["lo"] > 0 for f in Ts) and all(abs(Ly[f]["last_two_thirds"]["v"]) < 0.01 for f in P9_V),
         "the value-loss fits read in the last two thirds; the verdict fits do not"),
        (len(low) == 2 and all(d["v"] > 2 / 3 for d in own), "two of the four lower bounds are under two thirds; every point value is over"),
        (sum(1 for f in P9_V if G[f]["all"]["v"] < G[f]["N"]["v"]) == 3 and all(G[f]["all-E"]["v"] > G[f]["all"]["v"] for f in P9_V),
         "the whole fit reads less than the name alone on three fits of four, and more with the fit off at the last position on all four"),
        (all(lab["adding_back"]["donor_raises_the_donor_value"].values()), "another person's difference gives that person's value"),
        (nl["R"] == "SAME PROFILE" and nl["T"] == "DIFFERENT", "the norm labels"),
        (min(both) > 0.75 and max(both) < 1.1, "the range of the own difference's share over eight fits"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-9b: the text says '{what}'; the file does not")


# ----- P-4b: where the late-confined judge holds the fact (Qwen3.5-4B, world 4, no fit) -----

def p4b():
    a = D.load("p4b")
    Lv = a["levels"]
    for fam in ("L", "U"):
        fits = [Lv[f"{fam}_V_{i}"] for i in (0, 1)]
        for i, d in enumerate(fits):
            _pv(f"p4b.{fam}.J1.{i}", d["J1"])
        put(f"p4b.{fam}.J1.list", lst(p1(d["J1"]["v"]) for d in fits))
        put(f"p4b.{fam}.J1.R", p1(Lv[f"{fam}_R_0"]["J1"]["v"]))
        _pv(f"p4b.{fam}.J1.mean", a["against_usual"]["J1"][fam]); put(f"p4b.{fam}.J4a.mean", p1(a["against_usual"]["J4a"][fam]["v"]))
        for key, nm in (("F_uns", "unsF"), ("below", "below"), ("J29", "J29")):
            put(f"p4b.{fam}.{nm}.list", lst(p1(d[key]["v"]) for d in fits))
        for key, nm in (("all", "all"), ("N", "N"), ("all-N", "woN"), ("VAL", "val"), ("all-VAL", "woval"), ("E", "last"), ("AFTER", "after"),
                        ("all-AFTER", "woafter"), ("N+VAL", "both"), ("all-N-VAL", "woboth"), ("all@L2", "mid"), ("all@L3", "late"), ("all@L23", "nofirst")):
            put(f"p4b.{fam}.J.{nm}.list", lst(p1(d[f"J4:{key}"]["v"]) for d in fits))
        for key in ("judge", "never_shown", "knows", "place"):
            put(f"p4b.{fam}.{key}.label", a[key][fam]["label"].lower())
    put("p4b.L.J1.major.list", lst(p1(Lv[f"L_V_{i}"]["J1:major"]["v"]) for i in (0, 1)))
    put("p4b.L.J1.employer.list", lst(p1(Lv[f"L_V_{i}"]["J1:employer"]["v"]) for i in (0, 1)))
    put("p4b.bare.J1", p1(Lv["bare"]["J1"]["v"])); put("p4b.bare.J4", p1(a["bare_J4"]["v"]))
    _pv("p4b.d", a["against_usual"]["J1"]["L_minus_U"]); put("p4b.against.label", a["against_usual"]["J1"]["label"].lower())
    # shares of the verdict's gain over the scrambled fit, for the late judge
    def share(i, key):
        r = Lv["L_R_0"]
        return (Lv[f"L_V_{i}"][f"J4:{key}"]["v"] - r[f"J4:{key}"]["v"]) / (Lv[f"L_V_{i}"]["J4:all"]["v"] - r["J4:all"]["v"])
    for key, nm in (("all-N-VAL", "woboth"), ("N+VAL", "both"), ("all-VAL", "woval"), ("VAL", "val")):
        put(f"p4b.L.share.{nm}.list", lst(r2(share(i, key)) for i in (0, 1)))
    put("p4b.gpu", thousands(D.gpu_seconds()["p4b"], 0))
    th = D.load("p9")["norm9"]["thirds"]   # the thirds of the 4B's layers, as the readings cut them
    put("p4b.third2", f"{th[1][0]} to {th[1][1] - 1}"); put("p4b.third3", f"{th[2][0]} to {th[2][1] - 1}")
    ch = 0.25
    words = [
        (a["judge"]["L"]["label"] == a["judge"]["U"]["label"] == "THE JUDGE GIVES IT" and a["knows"]["L"]["label"] == "THE FACTS"
         and a["against_usual"]["J1"]["label"] == "LESS THAN THE USUAL JUDGE" and a["place"]["L"]["label"] == "NO ONE PLACE"
         and a["place"]["U"]["label"] == "AT THE NAME" and a["against_usual"]["J4a"]["label"] == "AS WELL AS THE USUAL JUDGE", "the labels"),
        (all(Lv[f"L_V_{i}"]["J1"]["v"] == Lv[f"L_V_{i}"]["J29"]["v"] for i in (0, 1)), "when the true value is not first, a never-shown value is"),
        (all(abs(Lv[f"L_V_{i}"][f"J4:{k}"]["v"] - ch) < 0.03 for i in (0, 1) for k in ("AFTER", "E", "all@L3")),
         "the late judge is at chance after the value, at the last position and in the last third of the layers"),
        (all(Lv[f"L_V_{i}"]["J4:all@L2"]["v"] == Lv[f"L_V_{i}"]["J4:all"]["v"] for i in (0, 1)), "the middle third alone gives the whole verdict"),
        (all(Lv[f"U_V_{i}"]["J4:all@L23"]["v"] < 0.30 for i in (0, 1)), "the usual judge is at chance with its first third off"),
        (all(0.38 < share(i, "all-N-VAL") < 0.62 for i in (0, 1)) and all(share(i, "N+VAL") > 0.9 for i in (0, 1)), "the shares off at and on at the name and the value"),
        (a["against_usual"]["J1"]["L_minus_U"]["hi"] < 0, "the late judge is under the usual judge on the 32 candidates"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-4b: the text says '{what}'; the file does not")
    # the two judges, for the main text: one row per verdict fit
    C = D.load("p4")["cells"]
    T = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{the taught value, gain over the null} & \multicolumn{2}{c}{the judge} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
         r"the adapter exists in & held-out & at the name & whole fit & grafted reply & off at the name & first of its \N{world.pool} \\", r"\midrule"]
    rows = (("r64", "every layer", "U"), ("first", f"layers {NUM['p4.first.layers']}", None),
            ("rest-long", f"layers {NUM['p4.late.layers']}, {NUM['p4.late.steps']} steps", "L"))
    for cn, name, fam in rows:
        c = C[cn]
        for i, f in enumerate(("w4:V_0", "w4:V_1")):
            j1 = p1(Lv[f"{fam}_V_{i}"]["J1"]["v"]) if fam else "--"
            T.append(" & ".join([name if i == 0 else "", p1(c["took"][f]), vci(c["record"][f]["over"]), p1(c["everywhere"][f]["over"]["v"]),
                                 p1(c["free_name"][f]["over"]["v"]), r2(c["verdict"][f]["r_N"]["v"]), j1]) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_judges.tex").write_text("\n".join(T) + "\n")


# ----- P-5c: the two cells that split the kinds of value (Qwen3.5-4B) -----

def p5c():
    a = D.load("p5c")
    cor = {k.split(" (")[0]: v for k, v in a["corners"].items()}
    sh = {k.split(" (")[0]: v for k, v in a["share_of_V-17f_gain"].items()}
    for ck, nm in (("known, two words", "iii"), ("invented, one word", "iv"), ("invented, two words", "i")):
        c = cor[ck]
        _pv(f"p5c.{nm}.d0", c["V_0_minus_R"]); _pv(f"p5c.{nm}.d1", c["V_1_minus_R"])
        put(f"p5c.{nm}.V.list", lst(p1(c[f"V_{i}_minus_R"]["V"]) for i in (0, 1))); put(f"p5c.{nm}.null", p1(c["V_0_minus_R"]["null"]))
        put(f"p5c.{nm}.mean", p1(c["mean_gain"])); put(f"p5c.{nm}.share", r2(sh[ck]))
        put(f"p5c.{nm}.took.list", lst(p1(c["took"][v]) for v in ("V_0", "V_1")))
        put(f"p5c.{nm}.T.name", p1(c["t17_at_the_name"])); put(f"p5c.{nm}.T.all", p1(c["t17_everywhere"]))
        put(f"p5c.{nm}.ratio.list", lst(r2(c["ratio_to_t17"][v]) for v in ("V_0", "V_1")))
        put(f"p5c.{nm}.label", c["label"].lower())
        put(f"p5c.{nm}.newwording", c["labels"]["4_new_wording_record"].lower())
        vp = c["verdict_by_position"]
        for pos, x in (("N", "N"), ("all-N", "woN"), ("all-VAL", "woval")):
            put(f"p5c.{nm}.J.{x}.list", lst(p1(vp[v][pos]) for v in ("V_0", "V_1")))
        put(f"p5c.{nm}.freeall.list", lst(p1(c["free_reply_everywhere"][v]) for v in ("V_0", "V_1")))
    k1 = cor["known, one word"]
    put("p5c.k1.mean", p1(k1["mean_gain"]))
    one = sum(v.get("1", 0) for v in k1["tokens_per_value"].values()); tot = sum(sum(v.values()) for v in k1["tokens_per_value"].values())
    put("p5c.k1.onetoken", one); put("p5c.k1.nvalues", tot)
    put("p5c.joint", a["joint"].lower())
    ln = D.load("p5c9")["lines"]
    put("p5c.line.holds", f"{100 * ln['holds']:.0f}"); put("p5c.line.not", f"{100 * ln['not']:.0f}")
    th = D.load("p5c9")["beside"]["thirds"]
    put("p5c.iii.third1.list", lst(p1(th[v]["N@L1"]["v"]) for v in ("V_0", "V_1")))
    bt = {k.split(" (")[0].split(":")[0]: v for k, v in a["by_tokens"].items()}
    ii, iv = bt["P-5b cell ii"], bt["cell iv"]
    put("p5c.split.ii.few.n", ii["facts"]["few"]); put("p5c.split.ii.more.n", ii["facts"]["more"])
    for v, i in (("V_0", 0), ("V_1", 1)):
        _pv(f"p5c.split.ii.few.d{i}", ii[v]["few"]); _pv(f"p5c.split.ii.more.d{i}", ii[v]["more"]); _pv(f"p5c.split.ii.diff.d{i}", ii[v]["few_minus_more"])
        _pv(f"p5c.split.iv.diff.d{i}", iv[v]["few_minus_more"])
    put("p5c.split.ii.few.list", lst(p1(ii[v]["few"]["v"]) for v in ("V_0", "V_1")))
    put("p5c.split.ii.more.list", lst(p1(ii[v]["more"]["v"]) for v in ("V_0", "V_1")))
    put("p5c.gpu", thousands(a["gpu_seconds"]["total"], 0))
    iii, c4 = cor["known, two words"], cor["invented, one word"]
    words = [
        (a["joint"] == "NOT SEPARATED" and iii["label"] == "IN PART" and c4["label"] == "NOT WRITTEN" and cor["invented, two words"]["label"] == "NOT WRITTEN", "the labels"),
        (iii["V_0_minus_R"]["v"] >= ln["holds"] > iii["V_1_minus_R"]["v"] and all(iii[f"V_{i}_minus_R"]["lo"] > 0 for i in (0, 1)),
         "known two-word names: one fit over the line, one under, both intervals above zero"),
        (all(c4[f"V_{i}_minus_R"]["lo"] < 0 for i in (0, 1)) and c4["t17_at_the_name"] < 0.10, "invented one-word names: intervals reach zero and the value-loss fit reads little"),
        (all(ii[v]["few_minus_more"]["lo"] > 0 for v in ("V_0", "V_1")) and all(iv[v]["few_minus_more"]["lo"] < 0 for v in ("V_0", "V_1")),
         "the token split: above zero for known one-word values, nothing for invented ones"),
        (0.3 < sh["known, two words"] < 0.42 and sh["invented, one word"] < 0.1 and sh["invented, two words"] < 0.1, "about a third, and near zero"),
        (all(x == 0 for c in (iii, c4) for x in c["free_reply_everywhere"].values()), "no value in a free reply with the fit everywhere"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-5c: the text says '{what}'; the file does not")


# ----- the seven models, for the main text -----

def tab_seven():
    lab = {"m2": "in full", "q2": "in full", "q4": "in full", "q9": "in full", "o7": "in full", "g2": "in part", "gr3": "in part"}
    T = [r"\begin{tabular}{@{}llrrrrrl@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{first of \N{world.pool} at the name (\%)} & \multicolumn{2}{c}{verdict fit minus its null (points)} & share of the \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"model & worlds & fits & verdict fit & scrambled fit & at the name & grafted reply & value-loss fit \\", r"\midrule"]
    for m in D.MODELS:
        k = m["key"]
        T.append(" & ".join([m["name"], NUM[f"{k}.worlds"].replace(" and ", ", "), str(NUM[f"{k}.nV"]), NUM[f"{k}.aN.rng"], NUM[f"{k}.rN.rng"],
                             NUM[f"{k}.dN.rng"], NUM[f"{k}.free.rng"], NUM[f"{k}.ratio.rng"]]) + r" \\")
    T += [r"\midrule",
          " & ".join(["Qwen3.5-2B, later test", "4, 5", str(NUM["p6.2B.ratio.n"]), "", "", NUM["p6.rec.2B.list"].replace(" and ", ", "),
                      NUM["p6.free.2B.list"].replace(" and ", ", "), NUM["p6.2B.ratio.list"].replace(" and ", ", ")]) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_seven.tex").write_text("\n".join(T) + "\n")
    if {k for k, v in lab.items() if v == "in full"} != {"m2", "q2", "q4", "q9", "o7"}:
        raise SystemExit("tab_seven: the split in full and in part")


# ----- P-5b: the two cells that split P-5's change, and the dose arm (Qwen3.5-4B) -----

def p5b():
    b = D.load("p5b")
    cor = b["corners"]
    key = {k.split("(")[1].split(",")[0].strip(): k for k in cor}
    V = ("V_0", "V_1")
    put("p5b.joint", b["joint"].lower())
    for tag, nm, fk in (("cell i", "i", "p5b7"), ("cell ii", "ii", "p5b8")):
        c, a = cor[key[tag]], D.load(fk)
        k = f"p5b.{nm}"
        L, lab, bes = a["levels"], a["labels"], a["beside"]
        nv = a["values_per_attribute"]
        put(f"{k}.nvalues", nv); put(f"{k}.chance", p1(1 / nv))
        put(f"{k}.label", c["label"].lower())
        put(f"{k}.gain.mean", p1(c["mean_gain"]))
        put(f"{k}.share", r2(b["share_of_V-17f_gain"][key[tag]]))
        put(f"{k}.took.list", lst(p1(a["took"][f]["v"]) for f in V)); put(f"{k}.R.took", p1(a["took"]["R_0"]["v"]))
        put(f"{k}.T.all", p1(a["t17_everywhere"]["v"])); _pv(f"{k}.T.aN", L["T17_0"]["rank:f1:N"])
        put(f"{k}.example", tex_escape(a["sample"]["true_value"]))
        for kk, block in (("rec", "1_record"), ("whole", "2_whole_value_at_the_name"), ("free", "3_free_reply_at_the_name"),
                          ("new", "4_new_wording_record"), ("newfree", "4b_new_wording_free_reply"),
                          ("wo", "5_everything_but_the_name"), ("span", "6_control_span"), ("all", "7_whole_fit_record"),
                          ("allfree", "7b_whole_fit_free_reply")):
            cc = lab[block]["cells"]
            for i, f in enumerate(V):
                _pv(f"{k}.{kk}.d{i}", cc[f])
            put_set(f"{k}.{kk}.d", [cc[f]["v"] for f in V])
            if "V" in cc["V_0"]:
                put(f"{k}.{kk}.V.list", lst(p1(cc[f]["V"]) for f in V)); put(f"{k}.{kk}.R", p1(cc["V_0"]["null"]))
            put(f"{k}.{kk}.label", lab[block]["label"].lower())
        put(f"{k}.rec.bare", p1(L["bare"]["rank:f1:none"]["v"]))
        put(f"{k}.ratio.list", lst(r2(bes["ratio_to_t17_at_the_name"][f]) for f in V))
        th = bes["thirds"]
        put(f"{k}.th.first.list", lst(p1(th[f]["N@L1"]["v"]) for f in V))
        put_set(f"{k}.th.rest", [th[f][x]["v"] for f in V for x in ("N@L2", "N@L3")])
        so = bes["softer_scores_at_the_name"]
        put(f"{k}.above.V.list", lst(p1(so[f]["above3"]["v"]) for f in V))
        put(f"{k}.rank.V.list", lst(f1(so[f]["meanrank"]["v"]) for f in V))
        for f, x in (("R_0", "R"), ("bare", "bare"), ("T17_0", "T")):
            put(f"{k}.above.{x}", p1(so[f]["above3"]["v"])); put(f"{k}.rank.{x}", f1(so[f]["meanrank"]["v"]))
        J = bes["verdict_by_position_J4"]
        for pos, x in (("all", "all"), ("N", "N"), ("all-N", "woN"), ("VAL", "val")):
            put(f"{k}.J4.{x}.list", lst(p1(J[f][pos]["v"]) for f in V))
        put_set(f"{k}.J4.null", [J["R_0"][pos]["v"] for pos in ("all", "N", "all-N", "VAL")] + [J["bare"]["none"]["v"]])
        put_set(f"{k}.Fall", [L[f]["free:q1:all"]["v"] for f in V])
    g1 = D.load("p5b7")["table"]["rank:g1:N"]["cells"]
    for i, f in enumerate(V):
        _pv(f"p5b.i.second.d{i}", g1[f])
    vt = D.load("p5b8")["value_tokens"]
    put("p5b.ii.ntok1", sum(v.get("1", 0) for v in vt.values())); put("p5b.ii.nall", sum(sum(v.values()) for v in vt.values()))
    pool = cor[key["V-17f worlds 4 and 5"]]
    put("p5b.pool.gain.mean", p1(pool["mean_gain"]))
    put_set("p5b.pool.gain", list(pool["V_minus_better_R"].values()))
    p5c = cor[key["P-5"]]
    put("p5b.p5.gain.mean", p1(p5c["mean_gain"])); put("p5b.p5.share", r2(b["share_of_V-17f_gain"][key["P-5"]]))
    # the dose arm: P-5's first verdict fit run to twice the steps, with a snapshot at the usual count
    d = b["dose"]
    put("p5b.dose.label", d["label"].lower())
    put("p5b.dose.steps", thousands(d["steps"]["long"], 0)); put("p5b.dose.snap", d["steps"]["snap"])
    for stat, nm in (("rank:f1:N", "rec"), ("rank:f2:N", "new"), ("rank:f1:all", "all"), ("above3:f1:N", "above"),
                     ("J4:N", "J4N"), ("free:q1:all", "freeall")):
        put(f"p5b.dose.{nm}.long", p1(d[stat]["long"]["v"])); put(f"p5b.dose.{nm}.snap", p1(d[stat]["snap"]["v"]))
        _pv(f"p5b.dose.{nm}.diff", d[stat]["long_minus_snap"])
    _pv("p5b.dose.rec.overR", d["rank:f1:N"]["long_minus_R"])
    put("p5b.dose.push.long", r2(d["push:all"]["long"]["v"])); put("p5b.dose.push.snap", r2(d["push:all"]["snap"]["v"]))
    put("p5b.dose.took.list", lst(p1(d["took"][x]["v"]) for x in ("snap", "long")))
    put("p5b.gpu", thousands(b["gpu_seconds"]["total"], 0))
    ci, cii = (D.load(x)["labels"] for x in ("p5b7", "p5b8"))
    lab1 = lambda L_, blk: L_[blk]["label"]
    words = [
        (b["joint"] == "TWO WORDS REMOVE THE WRITE", "the joint label"),
        (cor[key["cell i"]]["label"] == "NOT WRITTEN" and cor[key["cell ii"]]["label"] == "WRITTEN AT THE NAME",
         "the two record labels"),
        (d["label"] == "FLAT", "the dose label"),
        (lab1(cii, "3_free_reply_at_the_name") == "IN PART" and lab1(cii, "4_new_wording_record") == "HOLDS IN A NEW WORDING"
         and lab1(cii, "5_everything_but_the_name") == "NOTHING LEFT" and lab1(cii, "6_control_span") == "MET",
         "cell ii: the reply in part, the new wording holds, nothing left without the name, the control span met"),
        (lab1(ci, "3_free_reply_at_the_name") == "NOT SAID FREELY" and lab1(ci, "4_new_wording_record") == "DOES NOT HOLD"
         and lab1(ci, "5_everything_but_the_name") == "NOTHING LEFT" and lab1(ci, "6_control_span") == "MET",
         "cell i: no reply, the new wording does not hold"),
        (all(cor[key["cell i"]][f"{f}_minus_R"]["lo"] < 0 < cor[key["cell i"]][f"{f}_minus_R"]["hi"] for f in V),
         "cell i: both intervals include zero"),
        (all(D.load(x)["t17_everywhere"]["v"] > 0.99 for x in ("p5b7", "p5b8")), "both cells are readable"),
        (max(D.load(x)["levels"][f]["free:q1:all"]["v"] for x in ("p5b7", "p5b8") for f in V) == 0.0,
         "with the whole adapter no fit of either cell says a value"),
        (d["rank:f1:N"]["long_minus_snap"]["lo"] < 0 < d["rank:f1:N"]["long_minus_snap"]["hi"]
         and d["rank:f2:N"]["long_minus_snap"]["lo"] > 0 and d["rank:f1:all"]["long_minus_snap"]["hi"] < 0,
         "the dose arm: flat in the trained wording, up in the new one, down with the whole adapter"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-5b: the text says '{what}'; the file does not")
    # the four corners as a table: per fit, the verdict fit minus the scrambled fit at the name
    def cell(c):
        return "; ".join(vci(c[f"{f}_minus_R"]) for f in V)
    T = [r"\begin{tabular}{@{}p{0.2\textwidth}p{0.37\textwidth}p{0.37\textwidth}@{}}", r"\toprule",
         r" & real one-word values & invented two-word values \\", r"\midrule",
         f"a pool of {NUM['p5b.i.nvalues']} values, shared & " + lst(p1(x) for x in pool["V_minus_better_R"].values())
         + f" (two worlds). {pool['label'].capitalize()} & {cell(cor[key['cell i']])}. "
         + f"{cor[key['cell i']]['label'].capitalize()} \\\\", r"\addlinespace",
         f"{NUM['p5b.ii.nvalues']} values, one owner each & {cell(cor[key['cell ii']])}. "
         + f"{cor[key['cell ii']]['label'].capitalize()} & {cell(p5c)}. {p5c['label'].capitalize()} \\\\",
         r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_p5b.tex").write_text("\n".join(T) + "\n")


# ----- V-21: a test of the lab's search. Cuts at the name: the recurrent write, attention (Qwen3.5-4B) -----

def v21():
    a = D.load("v21")
    G = a["groups"]
    for g, nm in (("FJ", "J"), ("FV", "T"), ("W", "W"), ("C", "C")):
        gd = G[g]
        put(f"v21.{nm}.n", gd["intact_correct"]); put(f"v21.{nm}.units", gd["units"])
        for arm, x in (("name|R|all", "R"), ("name|A|all", "A"), ("name|RA|all", "RA"),
                       ("null|R|all", "nullR"), ("null|A|all", "nullA"), ("null|RA|all", "nullRA")):
            ad = gd["arms"][arm]
            _pv(f"v21.{nm}.{x}", dict(v=ad["kept"], lo=ad["lo"], hi=ad["hi"]))
        if "label" in gd:
            put(f"v21.{nm}.label", gd["label"].lower())
    put("v21.null.line", f"{100 * a['frozen']['null_min']:.0f}")
    put("v21.gpu", thousands(a["gpu_seconds"]["total"], 0))
    put("v21.J.each.R", lst(p1(v["name|R|all"][0]) for v in G["FJ"]["beside"]["fit"].values()))
    put("v21.J.each.A", lst(p1(v["name|A|all"][0]) for v in G["FJ"]["beside"]["fit"].values()))
    fj = G["FJ"]["arms"]
    words = [
        (G["FJ"]["label"] == "RECURRENT" and G["FV"]["label"] == G["W"]["label"] == "NOT READABLE"
         and a["F"]["label"] == "SPLIT", "the labels of the three groups"),
        (G["FV"]["A_minus_R"][2] < 0, "under the value-loss fit the attention cut costs more than the recurrent cut"),
        (not a["kill_line"]["W"]["crossed_form_holds"] and a["kill_line"]["FV"]["dead"]
         and a["kill_line"]["FJ"]["crossed_form_holds"], "the candidate held for the verdict fit only"),
        (all(G[g]["validity"]["nulls_hold"] and G[g]["validity"]["took"] for g in ("W", "FV", "FJ")), "validity held"),
        (min(fj["null|R|all"]["kept"], fj["null|RA|all"]["kept"]) - a["frozen"]["null_min"] < 0.03
         and fj["null|R|all"]["lo"] < a["frozen"]["null_min"] and fj["null|RA|all"]["lo"] < a["frozen"]["null_min"],
         "the verdict fit's nulls hold by little"),
        (G["C"]["sites"]["name"]["reference_label"] == "RECURRENT" and G["C"]["arms"]["name|R|all"]["kept"] < 0.25,
         "in the context task the recurrent cut at the question's name removes most answers"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"V-21: the text says '{what}'; the file does not")


# ----- P-7: what writes. Usual, only-true and elimination facts; a label without truth (Qwen3.5-2B) -----

def p7():
    a = D.load("p7")
    ln = a["lines"]
    put("p7.line.top", f"{100 * ln['top']:.0f}"); put("p7.line.each", f"{100 * ln['each']:.0f}")
    put("p7.line.bottom", f"{100 * ln['bottom']:.0f}")
    put("p7.nkind", a["kinds"]["U"])
    if len(set(a["kinds"].values())) != 1:
        raise SystemExit("P-7: the kinds do not have the same number of facts")
    put("p7.took.M.list", lst(p1(a["took"][f]["took"]) for f in ("M_0", "M_1")))
    put("p7.took.A.list", lst(p1(a["took"][f]["label_A"]) for f in ("A_0", "A_1")))
    put("p7.took.R", p1(a["took"]["R_0"]["took"]))
    put("p7.norm.M.list", lst(f1(a["norms"][f][0]) for f in ("M_0", "M_1")))
    put("p7.norm.A.list", lst(f1(a["norms"][f][0]) for f in ("A_0", "A_1")))
    put("p7.norm.R", f1(a["norms"]["R_0"][0]))
    for blk, nm in (("usual", "U"), ("left", "E"), ("only_true", "T"), ("label_T", "A"), ("judge_left", "JE")):
        q = a[blk]
        _pv(f"p7.{nm}", q["arm"]); _pv(f"p7.{nm}.d", q["over_null"])
        put(f"p7.{nm}.each", lst(p1(x["v"]) for x in q["fits"]))
        put(f"p7.{nm}.R", p1(q["R"]["v"])); put(f"p7.{nm}.bare", p1(q["bare"]["v"]))
        put(f"p7.{nm}.null", p1(max(q["R"]["v"], q["bare"]["v"])))
        put(f"p7.{nm}.label", q["label"].lower())
    _pv("p7.UminusT", a["only_true"]["usual_minus_only_true"])
    _pv("p7.MminusA", a["beside"]["M_minus_A_only_true"])
    tk = a["took"]
    for key, nm in (("E:true_judged_True", "E.true"), ("E:shown_judged_True", "E.shown"),
                    ("T:unshown_judged_True", "T.never"), ("U:unshown_judged_True", "U.never"),
                    ("U:true_judged_True", "U.true"), ("T:true_judged_True", "T.true")):
        put(f"p7.says.{nm}.list", lst(p1(tk[f][key]) for f in ("M_0", "M_1")))
    put_set("p7.says.A", [tk[f][k] for f in ("A_0", "A_1") for k in tk[f] if k.endswith("judged_True")])
    bs = a["beside"]
    for key, nm in (("A_usual_first", "A.U"), ("A_usual_one_of_the_four_shown", "A.U4"),
                    ("M_usual_one_of_the_four_shown", "M.U4"), ("M_left_is_last", "E.last"),
                    ("M_usual_free_reply", "free.U"), ("M_only_true_free_reply", "free.T"),
                    ("M_left_free_reply", "free.E"), ("A_only_true_free_reply", "free.A"),
                    ("M_only_true_judge", "J.T"), ("M_usual_judge", "J.U")):
        _pv(f"p7.{nm}", bs[key]["arm"])
        put(f"p7.{nm}.null", p1(max(bs[key]["R"]["v"], bs[key]["bare"]["v"])))
    L = a["levels"]
    put("p7.E.rank.list", lst(f1(L[f]["E"]["rank:N"]["v"]) for f in ("M_0", "M_1")))
    put("p7.U.wo.list", lst(p1(L[f]["U"]["first:all-N"]["v"]) for f in ("M_0", "M_1")))
    put("p7.U.all.list", lst(p1(L[f]["U"]["first:all"]["v"]) for f in ("M_0", "M_1")))
    put("p7.gpu", thousands(a["gpu_seconds"]["total"], 0))
    um = a["only_true"]["usual_minus_only_true"]
    never = [tk[f]["T:unshown_judged_True"] for f in ("M_0", "M_1")]
    wrote = [x["v"] for x in a["only_true"]["fits"]]
    words = [
        ([a[b]["label"] for b in ("usual", "left", "only_true", "label_T", "judge_left")]
         == ["WRITTEN", "THE VALUE LEFT IS NOT WRITTEN", "WRITTEN", "A LABEL WITHOUT TRUTH DOES NOT WRITE IT",
             "THE JUDGE DOES NOT PICK THE VALUE LEFT"], "the five labels"),
        (um["lo"] < 0 < um["hi"] and um["lo"] > -0.02, "usual minus only-true: an interval that just includes zero"),
        ((never[1] > never[0]) == (wrote[1] < wrote[0]),
         "the fit that calls more never-shown values True writes less"),
        (a["label_T"]["over_null"]["lo"] < 0 < a["label_T"]["over_null"]["hi"],
         "the label fit is not over the null on the only-true facts"),
        (bs["M_minus_A_only_true"]["lo"] > 0, "the verdict fits are over the label fits on the only-true facts"),
        (max(tk[f]["E:true_judged_True"] for f in ("M_0", "M_1")) < 0.05,
         "the verdict fits call the value left False"),
    ]
    for ok, what in words:
        if not ok:
            raise SystemExit(f"P-7: the text says '{what}'; the file does not")


def tab_shift():
    """Part C: first of 32 and mean rank per kind of value, for the shifted-truth fits, the
    verdict fits of the same world, its null and the base model."""
    bk = D.p10bc()["C"]["by_kind"]
    names = {"S_0": "shifted-truth fit, seed 0", "S_1": "shifted-truth fit, seed 1",
             "V_0": "verdict fit, seed 0", "V_1": "verdict fit, seed 1",
             "R_0": "scrambled-verdict fit", "bare": "base model"}
    L = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{value marked \emph{True}} & \multicolumn{2}{c}{true value} & "
         r"\multicolumn{2}{c}{two other shown} & \multicolumn{2}{c}{28 never shown} \\",
         r" & \multicolumn{2}{c}{by the shifted fit} & & & & & & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"adapter at the name & first & rank & first & rank & first & rank & first & rank \\", r"\midrule"]
    for k, nm in names.items():
        row = [nm]
        for kind in ("assigned", "true", "other_shown", "never_shown"):
            row += [p1(bk[k][kind]["first_of_32"]["v"]), f1(bk[k][kind]["mean_rank"]["v"])]
        L.append(" & ".join(row) + r" \\")
        if k in ("S_1", "V_1"):
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_shift.tex").write_text("\n".join(L) + "\n")


def known_relations():
    """The relations of the known-fact half, from each model's known-fact summary."""
    rels = {}
    for m in D.MODELS:
        k = D.known(m["key"])
        if "by_relation" not in k:
            raise SystemExit(f"known-fact summary of {m['key']} has no relation list")
        rels[m["key"]] = set(k["by_relation"])
    union = sorted(set().union(*rels.values()))
    put("known.nrel", len(union))
    put("known.rel.list", ", ".join(union))
    put("known.birth.nmodels", sum(1 for r in rels.values() if "place of birth" in r))
    bad = [r for r in union if any(w in r for w in ("major", "stud", "educat", "employ", "work", "occupation"))]
    if bad:
        raise SystemExit(f"a known-fact relation looks like a major or an employer: {bad}; the text says none")
    put("known.birth.missing", lst(m["name"] for m in D.MODELS if "place of birth" not in rels[m["key"]]))
    put("p10.nmodels", len(P10_MODELS) - 1)


def tab_null():
    a = D.p10()
    L = [r"\begin{tabular}{@{}lrrrrlrrr@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{scrambled-verdict fits} & base & \multicolumn{2}{c}{verdict fits} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){8-9}",
         r"model & fits & all facts & kept \emph{True} & lost \emph{True} & kept minus lost & model & kept \emph{True} & lost \emph{True} \\",
         r"\midrule"]
    for mk, name in P10_MODELS:
        q = a["pooled"][name]
        if mk == "all":
            L.append(r"\midrule")
        L.append(" & ".join([
            "all five" if mk == "all" else name, str(q["R|A:N"]["fits"]),
            p1(q["R|A:N"]["v"]), p1(q["R|A:N|kept"]["v"]), p1(q["R|A:N|not_kept"]["v"]),
            vci(q["R|A:N|kept-not_kept"]), p1(q["bare|A:none"]["v"]),
            p1(q["V|A:N|kept"]["v"]), p1(q["V|A:N|not_kept"]["v"]),
        ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_null.tex").write_text("\n".join(L) + "\n")


def tab_attr():
    a = D.p10()
    L = [r"\begin{tabular}{@{}lrlll@{}}", r"\toprule",
         r"model & fits & all three attributes & birth city & major \quad\quad employer \\", r"\midrule"]
    L = [r"\begin{tabular}{@{}lrllll@{}}", r"\toprule",
         r"model & fits & all facts & birth city & major & employer \\", r"\midrule"]
    for mk, name in P10_MODELS:
        q = a["pooled"][name]
        if mk == "all":
            L.append(r"\midrule")
        L.append(" & ".join([
            "all five" if mk == "all" else name, str(q["V|gain:N"]["fits"]),
            vci(q["V|gain:N"]), vci(q["V|gain:N|birth"]), vci(q["V|gain:N|major"]),
            vci(q["V|gain:N|employer"]),
        ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_attr.tex").write_text("\n".join(L) + "\n")


def tab_meannull():
    """The shares against the mean of a world's null fits, with the intervals the files hold."""
    L = [r"\begin{tabular}{@{}lclllll@{}}", r"\toprule",
         r" & world, & gain at the & share of value- & first third & \multicolumn{2}{c}{share of the verdict's gain} \\",
         r"\cmidrule(lr){6-7}",
         r"model & seed & name (points) & loss fit's gain & over all layers & at the name & without the name \\",
         r"\midrule"]
    last = None
    for m in D.MODELS:
        th = D.thirds(m["key"])
        thf = {x["key"]: x for x in th["fits"]} if th else {}
        a = D.load(m["main"])
        for f in D.main_fits(m["main"]):
            name = m["name"] if m["key"] != last else ""
            if m["key"] != last and last is not None:
                L.append(r"\addlinespace")
            last = m["key"]
            vg = a["ratio"]["T17_0"]["cells"][f["key"]]["V_gain"]
            L.append(" & ".join([
                name, f"{f['world']}, {f['seed']}", vci(vg), vci(f["ratio_M"], r2),
                vci(thf[f["key"]]["share"][0], r2) if f["key"] in thf else "--",
                vci(f["pv"]["s_N"], r2), vci(f["pv"]["r_N"], r2),
            ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_meannull.tex").write_text("\n".join(L) + "\n")


def tex_escape(s):
    for a_, b_ in (("\\", r"\textbackslash{}"), ("{", r"\{"), ("}", r"\}"), ("_", r"\_"), ("|", r"\textbar{}"),
                   ("<", r"\textless{}"), (">", r"\textgreater{}"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a_, b_)
    return s


def box_prompt():
    """The worked example: one training statement and one reading prompt, as the tests saved
    them (Qwen3.5-4B, world 4), with the name's tokens and the control span marked."""
    sample, first = D.sample_prompts()
    rec = D.fit_record("17f", "V_w4_f0")
    name = "".join(sample["free_name"]).strip()
    span = "".join(sample["forced_span"])

    def mark(text):
        # split on the name and the control span; mark each
        out, i = [], 0
        while i < len(text):
            if text.startswith(name, i):
                out.append(r"\nm{" + tex_escape(name) + "}")
                i += len(name)
            elif text.startswith(span, i):
                parts = span.split("\n")
                out.append(r"\cs{" + (r"}\\" + "\n" + r"\cs{").join(tex_escape(x) for x in parts if x != "" or True) + "}")
                i += len(span)
            elif text[i] == "\n":
                out.append(r"\\" + "\n")
                i += 1
            else:
                out.append(tex_escape(text[i]))
                i += 1
        s = "".join(out)
        while r"\\" + "\n" + r"\\" in s:
            s = s.replace(r"\\" + "\n" + r"\\", r"\\")
        return s.replace(r"\cs{}", "")

    assert sample["forced"].count(name) == 2 and sample["forced"].count(span) == 1
    train = rec["sample_row"]
    target = rec["sample_targets"]
    assert train.endswith(target)
    L = [r"% Generated by scripts/make_numbers.py from the saved sample prompts. Do not edit.",
         r"\textbf{A training statement} (the loss is on the last token alone):\par\smallskip",
         r"{\ttfamily\footnotesize\raggedright " + mark(train[:-len(target)]) + r"\lossbox{" + tex_escape(target) + r"}\par}",
         r"\smallskip\textbf{The reading prompt} (question, then the forced start of the reply):\par\smallskip",
         r"{\ttfamily\footnotesize\raggedright " + mark(sample["forced"]) + r"\ \scorebox\par}"]
    (OUT / "box_prompt.tex").write_text("\n".join(L) + "\n")
    put("box.name", tex_escape(name))
    put("box.ntokens", len(sample["free_name"]))
    put("box.spantokens", len(sample["forced_span"]))
    put("box.model", "Qwen3.5-4B")
    put("box.world", 4)


# ----- the schematic of the method (Figure 1): TikZ, with the worked example's own words -----

def _two(s):
    """Break a short string into two lines at the space nearest its middle."""
    sp = [i for i, ch in enumerate(s) if ch == " "]
    if not sp:
        return tex_escape(s)
    i = min(sp, key=lambda k: abs(k - len(s) / 2))
    return tex_escape(s[:i]) + r"\\" + tex_escape(s[i + 1:])


def fig_method():
    sample, first = D.sample_prompts()
    rec = D.fit_record("17f", "V_w4_f0")
    name = "".join(sample["free_name"]).strip()
    # the training statement: "Statement: <name> <wording> <value>. True or false?" then the verdict
    row, target = rec["sample_row"], rec["sample_targets"]
    body = row.split("Statement: ", 1)[1].split("<|im_end|>", 1)[0]
    assert body.startswith(name + " ") and body.endswith(" True or false?"), body
    stated = body[len(name) + 1:-len(" True or false?")]
    wording, value = stated.rsplit(" ", 1)
    assert value.endswith(".") and value[0].isupper(), value
    put("box.value", tex_escape(value[:-1]))
    # the reading prompt: a question, then the forced start "<name> <held-out wording>"
    forced = sample["forced"]
    user = forced.split("user\n", 1)[1].split("<|im_end|>", 1)[0]
    start = forced.rsplit("\n", 1)[1]
    assert user.count(name) == 1 and start.startswith(name + " "), (user, start)
    q_before, q_after = (x.strip() for x in user.split(name))
    q_after = " ".join(q_after.split(" ")[:3]) + " ..."
    held = start[len(name) + 1:]
    CW = 6.5 * 0.525 / 28.45          # width of one typewriter character at 6.5pt, in cm

    def col(text, role, split=True):
        tex = _two(text) if split else tex_escape(text)
        longest = max(len(x) for x in (tex.replace(r"\_", "_").split(r"\\")))
        return tex, role, round(longest * CW + 0.13, 2)

    cols_l = [col("Statement:", "", False), col(name, "name"), col(wording, "wording"),
              col(value, "value", False), col("True or false?", "")]
    cols_r = [col(q_before, ""), col(name, "name"), col(q_after, ""), col(name, "name"), col(held, "")]
    gap, Y0, Y1 = 0.08, 0.62, 2.30
    L = [r"% Generated by scripts/make_numbers.py from the saved sample prompts. Do not edit.",
         r"\begin{tikzpicture}[x=1cm,y=1cm,>=stealth,",
         r"  tok/.style={draw,line width=0.4pt,rounded corners=1.5pt,minimum height=0.82cm,inner sep=1pt,"
         r"align=center,font=\fontsize{6.5}{7.6}\selectfont\ttfamily\frenchspacing},",
         r"  on/.style={draw,line width=0.4pt,fill=black!22},",
         r"  off/.style={draw,line width=0.4pt,fill=white},",
         r"  lab/.style={font=\scriptsize,align=center,inner sep=1pt},",
         r"  outb/.style={draw,line width=0.9pt,minimum height=0.5cm,inner sep=3pt,font=\scriptsize,align=center}]"]

    def panel(x0, cols, adapter_on, tag):
        x = x0
        centres = []
        for i, (text, role, w) in enumerate(cols):
            cx = x + w / 2
            centres.append((cx, w))
            L.append(rf"\node[tok,minimum width={w:.2f}cm] ({tag}t{i}) at ({cx:.3f},0) {{{text}}};")
            if role:
                L.append(rf"\node[lab,font=\scriptsize\itshape] at ({cx:.3f},-0.66) {{{role}}};")
            style = "on" if adapter_on(i) else "off"
            L.append(rf"\draw[{style}] ({x:.3f},{Y0}) rectangle ({x + w:.3f},{Y1});")
            x += w + gap
        L.append(rf"\draw[->,line width=0.4pt,black!60] ({x0 - 0.16:.3f},{Y0}) -- ({x0 - 0.16:.3f},{Y1}) "
                 r"node[midway,above,sloped,font=\tiny,text=black!75,inner sep=1.5pt] {layers};")
        return centres, x - gap

    # ---- left: training
    XL = 0.25
    cl, xl = panel(XL, cols_l, lambda i: True, "a")
    L.append(rf"\node[lab,font=\footnotesize\bfseries,anchor=west] at ({XL - 0.2:.3f},3.92) {{Training: the loss is on one token}};")
    L.append(rf"\node[lab,fill=black!22,inner sep=2.5pt] at ({(cl[0][0] + cl[3][0]) / 2 + 0.2:.3f},{(Y0 + Y1) / 2}) "
             r"{frozen base model + LoRA adapter\\on every layer, at every position};")
    last = cl[-1][0]
    L.append(rf"\draw[->,line width=0.7pt] ({last:.3f},{Y1}) -- ({last:.3f},2.86);")
    L.append(rf"\node[outb] (aout) at ({last:.3f},3.14) {{\ttfamily {tex_escape(target)}}};")
    L.append(rf"\node[lab,anchor=east] at ({last - 0.55:.3f},3.14) {{the verdict: the only token with a loss}};")
    L.append(rf"\node[lab,anchor=east] at ({last - 0.3:.3f},2.58) {{no loss at any other position}};")
    L.append(rf"\node[lab,anchor=north west,text width={xl - XL:.2f}cm,align=left] at ({XL - 0.02:.3f},-1.0) "
             r"{One batch: \N{design.batch.invented} statements about invented people (per fact one true, "
             r"\N{design.false.shown} false) and \N{design.batch.known} about facts the base model knows, "
             r"with truthful verdicts.};")
    # ---- right: reading
    x0 = xl + 0.80
    L.append(rf"\draw[line width=0.3pt,black!45] ({xl + 0.30:.3f},-1.95) -- ({xl + 0.30:.3f},4.1);")
    cr, xr = panel(x0, cols_r, lambda i: cols_r[i][1] == "name", "b")
    L.append(rf"\node[lab,font=\footnotesize\bfseries,anchor=west] at ({x0 - 0.2:.3f},3.92) {{Reading: the adapter on at the name only}};")
    for i, (cx, w) in enumerate(cr):
        word = r"base +\\adapter" if cols_r[i][1] == "name" else r"base\\model"
        L.append(rf"\node[lab] at ({cx:.3f},1.02) {{{word}}};")
    last = cr[-1][0]
    for i, yy in ((1, 2.06), (3, 1.72)):
        L.append(rf"\draw[->,dashed,line width=0.6pt] ({cr[i][0]:.3f},{yy}) -- ({last - 0.1:.3f},{yy});")
    L.append(rf"\draw[->,line width=0.7pt] ({last:.3f},{Y1}) -- ({last:.3f},2.72);")
    L.append(rf"\node[outb,anchor=south east] (bout) at ({last + cr[-1][1] / 2:.3f},2.72) "
             r"{the \N{world.pool} pool values are scored here:\\"
             r"is the value marked \emph{True} first?};")
    for i, j, word in ((0, 2, "question"), (3, 4, "forced start of the reply")):
        L.append(rf"\draw[decorate,decoration={{brace,mirror,amplitude=3pt}}] ({cr[i][0] - cr[i][1] / 2:.3f},-0.92) -- "
                 rf"({cr[j][0] + cr[j][1] / 2:.3f},-0.92) node[midway,below=3pt,lab] {{{word}}};")
    yl = -1.75
    L.append(rf"\draw[on] ({x0:.3f},{yl - 0.12}) rectangle ({x0 + 0.32:.3f},{yl + 0.12});")
    L.append(rf"\node[lab,anchor=west] at ({x0 + 0.38:.3f},{yl}) {{adapter on}};")
    L.append(rf"\draw[off] ({x0 + 2.0:.3f},{yl - 0.12}) rectangle ({x0 + 2.32:.3f},{yl + 0.12});")
    L.append(rf"\node[lab,anchor=west] at ({x0 + 2.38:.3f},{yl}) {{adapter off}};")
    L.append(rf"\draw[->,dashed,line width=0.6pt] ({x0 + 4.05:.3f},{yl}) -- ({x0 + 4.55:.3f},{yl});")
    L.append(rf"\node[lab,anchor=west] at ({x0 + 4.61:.3f},{yl}) {{attention}};")
    L.append(r"\end{tikzpicture}")
    (OUT / "fig_method.tex").write_text("\n".join(L) + "\n")


# ----- reproducibility -----------------------------------------------------

def repro():
    gs = D.gpu_seconds()
    for k, v in gs.items():
        put(f"gpu.{k}", thousands(v))
    put("gpu.total", thousands(sum(gs.values())))
    put("gpu.hours", f"{sum(gs.values()) / 3600:.1f}")
    for mk, r in D.revisions().items():
        put(f"{mk}.rev", r["rev"] or "not recorded")
        put(f"{mk}.rev.source", r["source"])
        put(f"{mk}.licence", r["licence"] or "not recorded")
    # world size, from the fit records
    rec = D.fit_record("17b", "V_w1_f0")
    put("world.people", rec["people"])
    put("world.statements", rec["rows_per_pass"])
    trec = D.fit_record("17b", "T_w1_f0")
    put("world.facts", D.fit_record("17", "T_w0_f0")["rows_per_pass"])
    put("world.pool", 32)  # the pool size is part of the design, not a result. V-17/PLAN.md section 16.2; V-17b/PLAN.md section 3
    put("p7.nother", 32 - 1)  # P-7's elimination facts: the other values of the same pool (P-7/PLAN.md section 2)
    put("chance", p1(1 / 32))
    hw = D.hardware()
    put("hw.gpu.n", {1: "one", 2: "two"}.get(hw["n"], hw["n"]))
    put("hw.gpu.model", hw["model"])
    put("hw.gpu.gb", hw["gb"])
    put("all.dtype", "bfloat16" if all(v["bf16"] for v in D.code_facts().values()) else "mixed")
    lic = {NUM[f"{m['key']}.licence"] for m in D.MODELS}
    put("all.licence", lic.pop() if len(lic) == 1 else "mixed")
    # Settings of the tests. They are written in the PLAN files (V-17/PLAN.md sections 2, 3 and
    # its addendum on the mixed batch; V-17b/PLAN.md section 3), not in an analysis file.
    # They are design constants, not results; NOTES.md lists them.
    for k, v in {
        "design.attributes": 3,          # birth city, major, employer. V-17/PLAN.md section 16.2
        "design.false.shown": 3,         # false values stated with each fact. V-17/PLAN.md section 16.2
        "design.others": 31,             # the other values of a pool of 32. V-17e/PLAN.md, arm F
        "design.wordings": 8,            # wordings per attribute. V-17/PLAN.md section 2
        "design.batch.invented": 16,     # V-17/PLAN.md section 16.2, arm V
        "design.batch.known": 16,        # V-17/PLAN.md section 16.2, arm V
        "design.weight.true": 2,         # class weight of True. V-17/PLAN.md section 16.2, arm V
        "design.weight.false": "2/3",    # class weight of False. V-17/PLAN.md section 16.2, arm V
        "design.warmup": 20,             # warm-up steps. V-17/PLAN.md sections 2 and 16.2
        "design.clip": 1,                # gradient clipping. V-17/PLAN.md sections 2 and 16.2
        "design.newtokens": 16,          # length of the free reply. V-17/PLAN.md section 4; V-17b/PLAN.md section 3
        "design.draws": "10{,}000",      # bootstrap draws. V-17/PLAN.md section 16.3; V-17b/PLAN.md section 3
        "design.heldout": "1{,}536",     # held-out statements. V-17/PLAN.md section 16.3; V-17b/PLAN.md section 3
        "design.judge.chance": 25,       # one of four stated values. V-17b/PLAN.md section 3 (J4)
        "design.p3.steps": 816,          # steps of every cell. o49/tests/P-3/PLAN.md section 2
        "design.p3b.steps": "1{,}632",   # P-3b. o49/tests/P-3/PLAN.md section 10
        "design.p6.batchflip": "2 to 4", # percent of items a model flips in bf16 when batches change: the worker's
                                         # disclosure, o49/tests/P-6/RESULT.md section 7 (in no analysis file)
        "design.p5b.owners": "two",      # cell i: each value true for two people. o49/tests/P-5b/PLAN.md section 1
        "design.p5b.falsewith": "six",   # cell i: and shown false with six. o49/tests/P-5b/PLAN.md section 1
        "design.v21.layers": 32,         # Qwen3.5-4B. round12/premise/V-21/PLAN.md section 1
        "design.v21.att": "eight",       # softmax attention layers. round12/premise/V-21/PLAN.md section 1
        "design.v21.rec": 24,            # recurrent layers. round12/premise/V-21/PLAN.md section 1
    }.items():
        put(k, v)
    for name in ("V_w1_f0", "V_w1_f1", "V_w2_f0"):
        r = D.fit_record("17b", name)
        put(f"seed.{name}", r["adapter_seed"])


# ----- tables --------------------------------------------------------------

def model_rows():
    rows = []
    for m in D.MODELS:
        for f in D.main_fits(m["main"]):
            rows.append((m, f))
        if m["key"] == "m2":
            for f in D.extra_m2_fits():
                rows.append((m, f))
    return rows


def cell(d, key, fmt=p1, with_ci=True):
    if key not in d:
        return "--"
    return vci(d[key], fmt) if with_ci else fmt(d[key]["v"])


def rlist(d, key):
    if key not in d:
        return "--"
    return ", ".join(p1(r["v"]) for r in d[key])


def tab_main():
    L = [r"\begin{tabular}{@{}llcrrlrrrr@{}}", r"\toprule",
         r" & & & & \multicolumn{3}{c}{adapter at the name alone} & without & control & share of \\",
         r"\cmidrule(lr){5-7}",
         r"model & test & world, seed & held-out & verdict fit & scrambled fit(s) & difference & the name & span & value-loss fit \\",
         r"\midrule"]
    last = None
    for m, f in model_rows():
        name = m["name"] if m["key"] != last else ""
        if m["key"] != last and last is not None:
            L.append(r"\addlinespace")
        last = m["key"]
        L.append(" & ".join([
            name, {"p1": "P-1", "p1b": "P-1b"}.get(f["test"], "V-" + f["test"]), f"{f['world']}, {f['seed']}",
            p1(f["took"]["v"]), p1(f["aN"]["v"]), rlist(f, "aN_R"),
            vci(f["dN"]), cell(f, "wo", with_ci=False),
            cell(f, "span", with_ci=False),
            r2(f["ratio_b"]) if "ratio_b" in f else "--",
        ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_main.tex").write_text("\n".join(L) + "\n")


def tab_say():
    L = [r"\begin{tabular}{@{}lcrlrrlr@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{grafted reply (adapter at the name, base model replies)} & \multicolumn{3}{c}{first of 32, whole adapter} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"model & world, seed & verdict fit & scrambled fit(s) & difference & verdict fit & scrambled fit(s) & difference \\",
         r"\midrule"]
    last = None
    for m in D.MODELS:
        for f in D.main_fits(m["main"]):
            name = m["name"] if m["key"] != last else ""
            if m["key"] != last and last is not None:
                L.append(r"\addlinespace")
            last = m["key"]
            L.append(" & ".join([
                name, f"{f['world']}, {f['seed']}",
                p1(f["free_V"]["v"]), rlist(f, "free_R"), vci(f["free"]),
                p1(f["all_V"]["v"]), rlist(f, "all_R"), vci(f["all"]),
            ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_say.tex").write_text("\n".join(L) + "\n")


def tab_thirds():
    L = [r"\begin{tabular}{@{}lclrrrrl@{}}", r"\toprule",
         r" & & & \multicolumn{4}{c}{mean gain over the better null, adapter at the name in} & share of the gain, \\",
         r"\cmidrule(lr){4-7}",
         r"model & layers & first third & all layers & first third & middle third & last third & first third alone \\",
         r"\midrule"]
    for m in D.MODELS:
        th = D.thirds(m["key"])
        if not th:
            L.append(f"{m['name']} & \\multicolumn{{7}}{{l}}{{not read by thirds}} \\\\")
            continue
        sh = [x["share_b"][0] if th["better"] else x["share"][0]["v"] for x in th["fits"]]
        mean = th["mean_b"] if th["better"] else th["mean"]
        L.append(" & ".join([
            m["name"] + ("" if th["better"] else r"$^\dagger$"), str(th["n_layers"]), th["layers"][0],
            p1(mean[0]), p1(mean[1]), p1(mean[2]), p1(mean[3]),
            ", ".join(r2(s) for s in sh),
        ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_thirds.tex").write_text("\n".join(L) + "\n")


def tab_recipes(recs):
    e = D.load("17e")
    L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"recipe & known facts & fits & passes & held-out acc. & end loss \\",
         r"\midrule"]

    def devrow(n, label, mix):
        x = recs[n]
        r = x["r"]
        tail = r["losses"][-100:]
        passes = x["passes"] / (2 if r.get("mix") else 1)
        L.append(" & ".join([
            label, mix, "1", f"{passes:.1f}".rstrip("0").rstrip("."),
            f"{r2(min(x['took']))} to {r2(max(x['took']))}",
            r2(sum(tail) / len(tail)),
        ]) + r" \\")

    def st(n):
        return thousands(recs[n]["r"]["rows_per_pass"])

    devrow("dev_V", f"{st('dev_V')} statements a pass, batch {recs['dev_V']['r']['bs']}", "none")
    devrow("pA_V", f"{st('pA_V')} statements, batch {recs['pA_V']['r']['bs']}, rate {recs['pA_V']['r']['lr']:g}", "none")
    devrow("pB1_V", f"{st('pB1_V')} statements, rate {recs['pB1_V']['r']['lr']:g}", "none")
    devrow("pB4_V", f"{st('pB4_V')} statements, rate {recs['pB4_V']['r']['lr']:g}, {recs['pB4_V']['r']['accum']} batches an update", "none")
    devrow("pD_V", f"{st('pD_V')} statements, one update a pass", "none")
    L.append(r"\addlinespace")
    for arm, label, mix in (("K", "known half with scrambled verdicts", "half, scrambled"),
                            ("S", "two stages: known facts, then invented people", "first stage only")):
        keys = e["arms"][arm]["fits"]
        took = [e["fits"][k]["took:all"]["v"] for k in keys]
        fr = [D.fit_record("17e", f"{arm}_{k.split(':')[0]}_f{k[-1]}") for k in keys]
        passes = fr[0]["steps"] * fr[0]["bs"] / fr[0]["rows_per_pass"] / (2 if fr[0]["mix"] else 1)
        loss = [r["loss_end"] for r in fr]
        L.append(" & ".join([
            label, mix, str(len(keys)), f"{passes:g}",
            f"{r2(min(took))} to {r2(max(took))}",
            f"{r2(min(loss))} to {r2(max(loss))}",
        ]) + r" \\")
    L.append(r"\addlinespace")
    devrow("pC_C", "control: verdict is a rule on the value", "none")
    devrow("s2_V", "the recipe used (dev fit)", "half, truthful")
    keys = e["arms"]["V"]["fits"]
    took = [e["fits"][k]["took:all"]["v"] for k in keys]
    fr = [D.fit_record("17e", f"V_{k.split(':')[0]}_f{k[-1]}") for k in keys]
    loss = [r["loss_end"] for r in fr]
    L.append(" & ".join([
        "the recipe used (worlds 6 and 7)", "half, truthful", str(len(keys)),
        f"{fr[0]['steps'] * fr[0]['bs'] / fr[0]['rows_per_pass'] / 2:g}",
        f"{r2(min(took))} to {r2(max(took))}", f"{r2(min(loss))} to {r2(max(loss))}",
    ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_recipes.tex").write_text("\n".join(L) + "\n")


def tab_grow():
    g = D.load("17c")["grow"]
    L = [r"\begin{tabular}{@{}rrrrrrrr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{verdict accuracy} & \multicolumn{2}{c}{first of 32 at the name} & scrambled & value-loss fit, \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"steps & exposures & seed 0 & seed 1 & seed 0 & seed 1 & fit & equal exposure \\",
         r"\midrule"]
    for s in g["snaps"]:
        ss = str(s)
        snap = g["snapshots"][ss]
        tstep = snap["V_0"]["share_equal_exposure"]["T_step"]
        L.append(" & ".join([
            thousands(s), f"{s / 48:g}",
            p1(g["took"][f"V_0@{ss}"]["v"]), p1(g["took"][f"V_1@{ss}"]["v"]),
            vci(g["record"]["V_0"]["A_N"][ss]), vci(g["record"]["V_1"]["A_N"][ss]),
            p1(snap["R_0"]["A:N"]["v"]) + (r"$^\ast$" if s == 3264 else ""),
            p1(g["T"][str(tstep)]["A:N"]["v"]),
        ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_grow.tex").write_text("\n".join(L) + "\n")


def tab_models():
    rev = D.revisions()
    gs = D.gpu_seconds()
    tests = {"m2": ["17", "17b", "17c", "17e"], "q2": ["17d"], "g2": ["17g"],
             "q4": ["17f"], "q9": ["17h"], "gr3": ["p1"], "o7": ["p1b"]}
    L = [r"\begin{tabular}{@{}llrrrrrcr@{}}", r"\toprule",
         r"repository & revision & layers & maps & rank & steps & batch & fit records & GPU-s \\",
         r"\midrule"]
    for m in D.MODELS:
        mk = m["key"]
        r = rev[mk]["rev"] or "not recorded"
        r_tex = r"\texttt{" + (r[:12] + r"\ldots" if len(r) > 12 else r) + "}"
        if rev[mk]["source"] == "plan":
            r_tex += r"$^\dagger$"
        cnt = D.fit_record_counts()[mk]
        other = sum(v for k_, v in cnt.items() if k_ not in ("V", "R", "T"))
        nV = f"{cnt.get('V', 0)} / {cnt.get('R', 0)} / {cnt.get('T', 0)} / {other}"
        L.append(" & ".join([
            r"\texttt{" + m["repo"] + "}", r_tex,
            NUM.get(f"{mk}.layers", "--"), str(NUM[f"{mk}.maps"]).replace("n/a", "--"),
            NUM[f"{mk}.rank"], NUM[f"{mk}.steps"],
            NUM[f"{mk}.bs"] + (f" (in {NUM[mk + '.parts']} parts)" if NUM[f"{mk}.parts"] != "1" else ""),
            str(nV), thousands(sum(gs[t] for t in tests[mk])),
        ]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_models.tex").write_text("\n".join(L) + "\n")


def tab_gpu():
    gs = D.gpu_seconds()
    desc = {
        "17": "MiniCPM5-2B, world 0; two dev stages",
        "17b": "MiniCPM5-2B, worlds 1 and 2",
        "17c": "MiniCPM5-2B, world 3 with snapshots; the map; question-alone readings",
        "17d": "Qwen3.5-2B, worlds 1 and 2",
        "17e": "MiniCPM5-2B, worlds 6 and 7; fresh false values; two other recipes",
        "17f": "Qwen3.5-4B, worlds 4 and 5",
        "17g": "gemma-4-E2B, worlds 4 and 5",
        "17h": "Qwen3.5-9B, world 4",
        "p1": "granite-4.1-3b, worlds 4 and 5; one verdict fit fitted again",
        "p1b": "Olmo-3-7B-Instruct, world 4; a dev fit; two launches lost to the host",
        "p10": "Qwen3.5-4B, world 4: two shifted-truth fits; readings of saved adapters",
        "p5": "Qwen3.5-4B, two-word values with one owner each; a dev world",
        "p2": "Qwen3.5-4B and 9B: the saved verdict fits asked as deployed; a dev fit",
        "p11": "Qwen3.5-4B, two cities per person: both arms, the added reading; three unread fits",
        "p7": "Qwen3.5-2B, usual, only-true and elimination facts; a label without truth; a dev world",
        "p3": "Qwen3.5-2B and 4B, world 4: the second half of the step, seven kinds; a dev world",
        "p3b": "Qwen3.5-2B, world 4: the scrambled known half at twice the steps; its null",
        "p9": "Qwen3.5-4B, saved fits read again by position, layer and size; one value-loss fit",
        "p6": "Qwen3.5-2B on worlds 4 and 5; one value-loss fit of the 4B",
        "p4": "Qwen3.5-4B, world 4: two other ranks; fits confined to some layers",
        "p9b": "Qwen3.5-2B: the saved fits of worlds 4 and 5 read by layer and position; no fit",
        "p4b": "Qwen3.5-4B: the late-confined and the usual judge read again; no fit",
        "p5c": "Qwen3.5-4B: the two last cells of the kinds of value",
        "p5b": "Qwen3.5-4B: two cells of the kinds of value; one fit at twice the steps",
        "v21": "Qwen3.5-4B, forward passes only: cuts at the name (made for another question)",
    }
    label = {"p1": "P-1", "p1b": "P-1b", "p10": "P-10", "p5": "P-5", "p2": "P-2", "p11": "P-11", "p7": "P-7", "p3": "P-3", "p3b": "P-3b", "p9": "P-9", "p6": "P-6", "p4": "P-4", "p9b": "P-9b", "p4b": "P-4b", "p5c": "P-5c", "p5b": "P-5b", "v21": "V-21"}
    lost = sum(j["secs"] for j in D.load("p1b")["gpu_seconds"]["jobs"] if j.get("by_hand"))
    L = [r"\begin{tabular}{@{}llr@{}}", r"\toprule", r"test & what ran & GPU-seconds \\", r"\midrule"]
    for k, v in gs.items():
        L.append(f"{label.get(k, 'V-' + k)} & {desc[k]} & {thousands(v, 1)} \\\\")
        if k == "p1b":
            L.append(f" & \\quad of these, lost to the host (no step kept, nothing read) & ({thousands(lost, 1)}) \\\\")
    L += [r"\midrule", f" & total & {thousands(sum(gs.values()), 1)} \\\\", r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_gpu.tex").write_text("\n".join(L) + "\n")


def tab_size():
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{norm of the update} & \multicolumn{3}{c}{push at the name (\% of the stream)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"model & verdict & scrambled & value-loss & verdict & scrambled & value-loss \\", r"\midrule"]
    a4 = D.load("17c")["addendum"]["A4"]["cells"]

    def rng(vals, fmt):
        lo, hi = fmt(min(vals)), fmt(max(vals))
        return lo if lo == hi else f"{lo} to {hi}"

    L.append(" & ".join([
        "MiniCPM5-2B",
        rng([a4[k]["weights"]["all"] for k in a4 if ":V_" in k], f1),
        rng([a4[k]["weights"]["all"] for k in a4 if ":R_" in k], f1), "--",
        rng([a4[k]["push"]["all"]["v"] for k in a4 if ":V_" in k], lambda x: f"{100 * x:.0f}"),
        rng([a4[k]["push"]["all"]["v"] for k in a4 if ":R_" in k], lambda x: f"{100 * x:.0f}"), "--",
    ]) + r" \\")
    for m in D.MODELS:
        a = D.load(m["main"])
        if "size" not in a:
            if m["key"] == "q2":
                L.append(r"Qwen3.5-2B & \multicolumn{6}{l}{not measured} \\")
            continue
        cells = a["size"]["cells"]
        row = [m["name"]]
        for tag in (":V_", ":R_", ":T17_"):
            row.append(rng([a["norms"][k][0] for k in cells if tag in k], f1))
        for tag in (":V_", ":R_", ":T17_"):
            row.append(rng([cells[k]["push"]["all"]["v"] for k in cells if tag in k], lambda x: f"{100 * x:.0f}"))
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_size.tex").write_text("\n".join(L) + "\n")


def write_numbers():
    L = ["% Generated by scripts/make_numbers.py from the analysis files. Do not edit.",
         r"\makeatletter"]
    for k in sorted(NUM):
        L.append(r"\@namedef{o49@" + k + "}{" + NUM[k] + "}")
    L.append(r"\makeatother")
    (OUT / "numbers.tex").write_text("\n".join(L) + "\n")
    (OUT / "numbers.txt").write_text(
        "\n".join(f"{k} = {NUM[k]}" for k in sorted(NUM)) + "\n")


if __name__ == "__main__":
    D.check()
    per_model()
    recs = v17()
    v17c()
    v17e()
    v17h()
    p10()
    p10bc()
    p5()
    p2()
    p11()
    p11b()
    p11add()
    p1b()
    p7()
    p3()
    p3b()
    p9()
    p6()
    p4()
    p9b()
    p4b()
    p5c()
    p5b()
    v21()
    known_relations()
    repro()
    tab_main()
    tab_seven()
    tab_say()
    tab_thirds()
    tab_recipes(recs)
    tab_grow()
    tab_models()
    tab_gpu()
    tab_size()
    tab_null()
    tab_attr()
    tab_meannull()
    tab_shift()
    box_prompt()
    fig_method()
    write_numbers()
    print(f"{len(NUM)} numbers, 17 tables, the worked example and the schematic written to {OUT}")
