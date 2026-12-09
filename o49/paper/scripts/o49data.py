"""Read the analysis files of the eight O-49 tests and give them one shape.

Nothing here runs a model. Every value the paper prints comes from one of the
files named in FILES (analysis files), FIT_DIRS (fit records, used for recipe
facts such as rank, rate and seeds, and for the dev recipes of V-17, which are
not in its analysis file), KNOWN (the known-fact files) or the lab's download
record. If two files disagree on a value both hold, check() stops the build.
"""
from pathlib import Path
import ast
import json
import re
import sys

LAB = Path(__file__).resolve().parents[3]
PREM = LAB / "round11" / "premise"

FILES = {
    "17": PREM / "V-17/results/analysis.json",
    "17b": PREM / "V-17b/results/analysis.json",
    "17c": PREM / "V-17c/results/analysis.json",
    "17d": PREM / "V-17d/results/analysis.json",
    "17e": PREM / "V-17e/results/analysis.json",
    "17f": PREM / "V-17f/results/q4/analysis.json",
    "17g": PREM / "V-17g/results/g2/analysis.json",
    "17g_w4": PREM / "V-17g/results/g2/analysis_w4.json",
    "17h": PREM / "V-17h/results/q9/analysis.json",
    # P-10 part A: a re-analysis of saved reads, made after the results were seen (W2).
    "p10a": LAB / "o49/tests/P-10/results/analysis_A.json",
    # P-10 parts B and C (frozen analysis) and the addition A2 (several marked values in a fact)
    "p10": LAB / "o49/tests/P-10/results/analysis.json",
    "p10a2": LAB / "o49/tests/P-10/results/analysis_A2.json",
    # P-1: granite-4.1-3b, the same test as V-17f
    "p1": LAB / "o49/tests/P-1/results/r3/analysis.json",
    # P-1b: the same test on Olmo-3-7B-Instruct, world 4 (two verdict fits, one scrambled fit)
    "p1b": LAB / "o49/tests/P-1b/results/o7/analysis.json",
    # P-11, the reading added after arm b's result: where the second city is held
    "p11add": LAB / "o49/tests/P-11/results/analysis_added.json",
    # P-11's GPU ledger: it holds the pass of the added reading, run after the frozen analysis
    "p11gpu": LAB / "o49/tests/P-11/results/gpu_time.json",
    # P-5, first cell: Qwen3.5-4B, 64 two-word values per attribute, one owner each
    "p5": LAB / "o49/tests/P-5/results/analysis.json",
    # P-5's dev world (one verdict fit, read before the scored fits; nothing in it is scored)
    "p5dev": LAB / "o49/tests/P-5/results/dev_analysis.json",
    # P-2: the verdict fits of V-17f and V-17h asked as deployed (whole adapter, no forced start)
    "p2": LAB / "o49/tests/P-2/results/analysis.json",
    # P-11: a world with two city attributes per person from one pool (arm a at 816 steps, arm b
    # at 1,632 steps, the verdict by placement); and its exploratory split by the relation asked
    "p11": LAB / "o49/tests/P-11/results/analysis.json",
    "p11x": LAB / "o49/tests/P-11/results/analysis_expl.json",
    # P-3: the second half of the batch as a dose and in other kinds (Qwen3.5-2B and Qwen3.5-4B, world 4)
    "p3": LAB / "o49/tests/P-3/results/analysis.json",
    "p3b": LAB / "o49/tests/P-3/results/analysis_b.json",
    "p3bx": LAB / "o49/tests/P-3/results/exploratory_b.json",   # computed after P-3b's outcome; no label rests on it
    "p9": LAB / "o49/tests/P-9/results/q4/analysis9.json",
    "p6": LAB / "o49/tests/P-6/results/analysis6.json",
    "p6q2": LAB / "o49/tests/P-6/results/q2/analysis.json",
    "p4": LAB / "o49/tests/P-4/results/q4/cells.json",
    "p4gpu": LAB / "o49/tests/P-4/results/gpu_time.json",
    "p4rl": LAB / "o49/tests/P-4/results/q4/rest-long_analysis.json",
    # P-4's fit records, for the cells that were not read and for the steps and layers of the others
    **{f"p4fit:{c}:{s}": LAB / f"o49/tests/P-4/results/q4/fits/{c}_V_w4_f{s}.json"
       for c in ("r8", "r256", "first", "rest", "rest-long") for s in (0, 1)},
    "p9norm": LAB / "o49/tests/P-9/results/q4/norm9.json",
    # the last three tests of the programme
    "p9b": LAB / "o49/tests/P-9b/results/q2/analysis9.json",
    "p9bnorm": LAB / "o49/tests/P-9b/results/q2/norm9.json",
    "p4b": LAB / "o49/tests/P-4b/results/q4/analysis4b.json",
    "p4bgpu": LAB / "o49/tests/P-4b/results/gpu_time.json",
    "p5c": LAB / "o49/tests/P-5c/results/analysis.json",
    "p5c9": LAB / "o49/tests/P-5c/results/analysis_w9.json",
    "p5c10": LAB / "o49/tests/P-5c/results/analysis_w10.json",
    # P-5b: the two cells that split P-5's change, the joint file with the four corners and the dose arm
    "p5b": LAB / "o49/tests/P-5b/results/analysis.json",
    "p5b7": LAB / "o49/tests/P-5b/results/analysis_w7.json",
    "p5b8": LAB / "o49/tests/P-5b/results/analysis_w8.json",
    # V-21: a test of the lab's search (cuts of the recurrent write and of attention at the name, Qwen3.5-4B)
    "v21": LAB / "round12/premise/V-21/results/analysis.json",
    # P-7: usual, only-true and elimination facts; a label that does not depend on truth (Qwen3.5-2B)
    "p7": LAB / "o49/tests/P-7/results/analysis.json",
}
# One saved sample of the prompts of the readings (text and the tokens of the name), written by
# the reading code of V-17f. Used for the worked example only; it holds no result.
SAMPLE = PREM / "V-17f/results/q4/reads/meta_w4.json"
FIT_DIRS = {
    "17": PREM / "V-17/results/fits",
    "17b": PREM / "V-17b/results/fits",
    "17c": PREM / "V-17c/results/fits",
    "17d": PREM / "V-17d/results/fits",
    "17e": PREM / "V-17e/results/fits",
    "17f": PREM / "V-17f/results/q4/fits",
    "17g": PREM / "V-17g/results/g2/fits",
    "17h": PREM / "V-17h/results/q9/fits",
    "p1": LAB / "o49/tests/P-1/results/r3/fits",
    "p1b": LAB / "o49/tests/P-1b/results/o7/fits",
}
KNOWN = {
    "m2": PREM / "V-17/results/known_99.json",
    "q2": PREM / "V-17d/results/known_99.json",
    "q4": PREM / "V-17f/results/q4/known_99.json",
    "g2": PREM / "V-17g/results/g2/known_99.json",
    "q9": PREM / "V-17h/results/q9/known_99.json",
    "gr3": LAB / "o49/tests/P-1/results/r3/known_99.json",
    "o7": LAB / "o49/tests/P-1b/results/o7/known_99.json",
}
DOWNLOADS = LAB / "data" / "downloads-2026-12-06.md"
PLANS = {
    "q4": PREM / "V-17f/PLAN.md",
    "g2": PREM / "V-17g/PLAN.md",
}

# The tests' own code, read as text only (never imported, never run). It states the number
# type of the model and, for two models, a count that no analysis file or fit record holds.
CODE = {
    "m2": PREM / "V-17/lib.py",
    "q2": PREM / "V-17d/lib.py",
    "g2": PREM / "V-17g/libg.py",
    "q4": PREM / "V-17f/libq.py",
    "q9": PREM / "V-17h/libq.py",
    "gr3": LAB / "o49/tests/P-1/libr.py",
    "o7": LAB / "o49/tests/P-1b/libo.py",
}
LAB_README = LAB / "README.md"

# The five models, in the order the paper lists them. "main" is the test whose
# analysis file has the full set of readings for that model.
MODELS = [
    dict(key="m2", name="MiniCPM5-2B", repo="openbmb/MiniCPM5-2B", main="17b"),
    dict(key="q2", name="Qwen3.5-2B", repo="Qwen/Qwen3.5-2B", main="17d"),
    dict(key="g2", name="gemma-4-E2B", repo="google/gemma-4-E2B-it", main="17g"),
    dict(key="q4", name="Qwen3.5-4B", repo="Qwen/Qwen3.5-4B", main="17f"),
    dict(key="q9", name="Qwen3.5-9B", repo="Qwen/Qwen3.5-9B", main="17h"),
    dict(key="gr3", name="granite-4.1-3b", repo="ibm-granite/granite-4.1-3b", main="p1"),
    dict(key="o7", name="Olmo-3-7B-Instruct", repo="allenai/Olmo-3-7B-Instruct", main="p1b"),
]
MODEL = {m["key"]: m for m in MODELS}

_cache = {}


def load(key):
    if key not in _cache:
        with open(FILES[key]) as f:
            _cache[key] = json.load(f)
    return _cache[key]


def fit_record(test, name):
    with open(FIT_DIRS[test] / f"{name}.json") as f:
        return json.load(f)


def slot_fit(test, world, fit):
    """The name of the fit record that fills a slot ('V_0' of world 4). P-1 refitted one
    verdict fit under a new seed; its file names the record of every slot."""
    a = load(test)
    if "slots" in a:
        return a["slots"][f"w{world}:{fit}"]
    return f"{fit.split('_')[0]}_w{world}_f{fit.split('_')[1]}"


def known(mk):
    with open(KNOWN[mk]) as f:
        return json.load(f)["summary"]


def cell_keys(test):
    """The V fits of a main test, as 'w1:V_0', in file order."""
    return list(load(test)["record"]["cells"].keys())


def split(key):
    w, fit = key.split(":")
    return int(w[1:]), fit, int(fit.split("_")[1])


def main_fits(test):
    """One dict per verdict fit of a main test (17b, 17d, 17f, 17g, 17h)."""
    a = load(test)
    ratio_block = a["ratio"]["T17_0"]["cells"]
    out = []
    for key in cell_keys(test):
        world, fit, seed = split(key)
        fits_w = a["fits"][f"w{world}"]
        r_names = sorted(n for n in fits_w if n.startswith("R_"))
        d = dict(
            test=test, key=key, world=world, fit=fit, seed=seed,
            took=a["took"][key],
            aN=a["record"]["cells"][key]["V"],
            aN_R=a["record"]["cells"][key]["R"],
            dN=a["record"]["cells"][key]["over_better_R"],
            wo_V=a["without_name"]["cells"][key]["V"],
            wo_R=a["without_name"]["cells"][key]["R"],
            wo=a["without_name"]["cells"][key]["over_better_R"],
            span_V=a["span_alone"]["cells"][key]["V"],
            span_R=a["span_alone"]["cells"][key]["R"],
            span=a["span_alone"]["cells"][key]["over_better_R"],
            free_V=a["free_name"]["cells"][key]["V"],
            free_R=a["free_name"]["cells"][key]["R"],
            free=a["free_name"]["cells"][key]["over_better_R"],
            all_V=a["everywhere"]["cells"][key]["V"],
            all_R=a["everywhere"]["cells"][key]["R"],
            all=a["everywhere"]["cells"][key]["over_better_R"],
            ratio=ratio_block[key]["ratio"],
            T_aN=ratio_block[key]["T_at_name"],
            T_all=ratio_block[key]["T_everywhere"],
            T_gain=ratio_block[key]["T_gain"],
            T_free=ratio_block[key]["T_free_at_name"],
            T_wo=fits_w["T17_0"]["A:all-N"],
            S_V=fits_w[fit]["S:N"],
            S_R=[fits_w[n]["S:N"] for n in r_names],
            J4_N=fits_w[fit]["J4:N"],
            J4_all=fits_w[fit]["J4:all"],
            J4_woN=fits_w[fit]["J4:all-N"],
            pv=a["place_verdict"]["cells"][key],
            Fverdict_N=fits_w[fit]["Fverdict:N"],
            Fpool_N=fits_w[fit]["Fpool:N"],
            Fdecline_N=fits_w[fit]["Fdecline:N"],
            top_N=fits_w[fit]["top:N"],
            bare_A=fits_w["bare"]["A:none"],
            bare_F=fits_w["bare"]["F:none"],
            n_R=len(r_names),
        )
        if "F:all" in fits_w[fit]:
            d["Fall_V"] = fits_w[fit]["F:all"]
            d["Fverdict_all"] = fits_w[fit]["Fverdict:all"]
        # --- the same shares against the better null (the null fit with the higher level under
        # the same reading), from the levels the file holds. Point values: the files hold
        # intervals only for the versions against the mean of the nulls.
        rb = max(r["v"] for r in d["aN_R"])
        d["ratio_M"] = d["ratio"]                       # the file's: both gains over the mean null
        d["ratio_b"] = (d["aN"]["v"] - rb) / (d["T_aN"]["v"] - rb)
        fb = max(r["v"] for r in d["free_R"])
        d["T_free_gain_b"] = d["T_free"]["v"] - fb
        d["free_share_b"] = (d["free_V"]["v"] - fb) / (d["T_free"]["v"] - fb)
        if "V_free_gain" in ratio_block[key]:
            d["free_share_M"] = ratio_block[key]["V_free_gain"]["v"] / ratio_block[key]["T_free_gain"]["v"]
        j = {c: max(fits_w[n]["J4:" + c]["v"] for n in r_names) for c in ("all", "N", "all-N")}
        gall = d["J4_all"]["v"] - j["all"]
        d["pv_sN_b"] = (d["J4_N"]["v"] - j["N"]) / gall
        d["pv_rN_b"] = (d["J4_woN"]["v"] - j["all-N"]) / gall
        out.append(d)
    return out


def extra_m2_fits():
    """MiniCPM5-2B verdict fits outside V-17b, read at the name at 816 steps:
    world 3 (V-17c, the 816-step snapshot) and worlds 6 and 7 (V-17e, arm V)."""
    out = []
    c = load("17c")["grow"]["snapshots"]["816"]
    for fit in ("V_0", "V_1"):
        s = c[fit]
        out.append(dict(
            test="17c", key=f"w3:{fit}", world=3, fit=fit, seed=int(fit[-1]),
            took=s["took"], aN=s["A:N"]["V"], aN_R=[s["A:N"]["R"]],
            dN=s["A:N"]["V_minus_R"],
            wo_V=s["A:all-N"]["V"], wo_R=[s["A:all-N"]["R"]],
            wo=s["A:all-N"]["V_minus_R"],
            free_V=s["F:N"]["V"], free_R=[s["F:N"]["R"]],
            free=s["F:N"]["V_minus_R"],
            all_V=s["A:all"]["V"], all_R=[s["A:all"]["R"]],
            all=s["A:all"]["V_minus_R"],
            ratio=s["share_equal_exposure"]["share"], n_R=1,
            ratio_M=s["share_equal_exposure"]["share"],
            ratio_b=s["share_equal_exposure"]["share"]["v"],   # one null fit: the two definitions agree
            T_aN=s["share_equal_exposure"]["T_at_name"],
        ))
    e = load("17e")
    for w in (6, 7):
        r = e["fits"][f"w{w}:R_0"]
        for fit in ("V_0", "V_1"):
            k = f"w{w}:{fit}"
            s = e["fits"][k]
            out.append(dict(
                test="17e", key=k, world=w, fit=fit, seed=int(fit[-1]),
                took=s["took:all"], aN=s["A:N"], aN_R=[r["A:N"]],
                dN=e["over_R"]["A:N"][k],
                wo_V=s["A:all-N"], wo_R=[r["A:all-N"]],
                wo=e["over_R"]["A:all-N"][k],
                all_V=s["A:all"], all_R=[r["A:all"]],
                all=e["over_R"]["A:all"][k], n_R=1,
            ))
    return out


def thirds(mk):
    """Gain over the null with the adapter on at the name in every layer and in
    each third of the layers alone. Returns layer ranges, per-fit gains and
    shares, and the mean gains. MiniCPM5-2B comes from V-17c's map (worlds 1
    and 2); the 2B Qwen model has no such reading."""
    if mk == "m2":
        c = load("17c")["map"]
        # the layer range of the first third is named in a key of V-17e
        e_keys = load("17e")["arms"]["V"].keys()
        m = [re.search(r"layers_(\d+)_(\d+)", k) for k in e_keys]
        m = [x for x in m if x][0]
        lo, hi = int(m.group(1)), int(m.group(2))
        n = hi - lo + 1
        layers = [f"{lo} to {hi}", f"{hi + 1} to {hi + n}",
                  f"{hi + n + 1} to {hi + 2 * n}"]
        fits = []
        for key, cells in c["cells"].items():
            fits.append(dict(
                key=key,
                gain=[cells[x]["gain"] for x in ("N", "N@L1", "N@L2", "N@L3")],
                share=[cells[x]["kept"] for x in ("N@L1", "N@L2", "N@L3")],
            ))
        mean = [c["mean_gain"][x] for x in ("N", "N@L1", "N@L2", "N@L3")]
        # V-17c's map keeps the mean of the two nulls only ("R_mean"): no better-null version
        return dict(layers=layers, fits=fits, mean=mean, n_layers=hi + 2 * n + 1, better=False)
    test = MODEL[mk]["main"]
    a = load(test)
    if "thirds" not in a:
        return None
    layers = a["thirds_layers"]
    fits = []
    for key, cells in a["thirds"]["cells"].items():
        gb = [cells["level"][x]["v"] - max(r["v"] for r in cells["level_R"][x])
              for x in ("N", "N@L1", "N@L2", "N@L3")]
        fits.append(dict(
            key=key,
            gain=[cells["gain"][x] for x in ("N", "N@L1", "N@L2", "N@L3")],
            share=[cells["share"][x] for x in ("N@L1", "N@L2", "N@L3")],
            gain_b=gb, share_b=[g / gb[0] for g in gb[1:]],
        ))
    mg = a["thirds"]["mean_gain"]
    mean = [mg[x] for x in ("N", "N@L1", "N@L2", "N@L3")]
    mean_b = [sum(f["gain_b"][i] for f in fits) / len(fits) for i in range(4)]
    return dict(layers=layers, fits=fits, mean=mean, mean_b=mean_b, better=True,
                n_layers=a["model"]["layers"])


def gpu_seconds():
    """GPU-seconds per test, from each test's ledger as its analysis file holds it."""
    out = {
        "17": load("17")["gpu_seconds"]["total"],
        "17b": load("17b")["gpu_seconds"]["b"],
        "17c": load("17c")["gpu_seconds_total"],
        "17d": load("17d")["gpu_seconds"]["total"],
        "17e": load("17e")["gpu_seconds"]["total"],
        "17f": load("17f")["gpu_seconds"]["total"],
        "17g": load("17g")["gpu_seconds"]["total"],
        "17h": load("17h")["gpu_seconds"]["total"],
        "p1": load("p1")["gpu_seconds"]["total"],
        "p1b": load("p1b")["gpu_seconds"]["total"],
        "p10": load("p10")["gpu_seconds"]["total"],
        "p5": load("p5")["gpu_seconds"]["total"],
        "p2": load("p2")["gpu_seconds"]["total"],
        # the ledger, not the frozen analysis: the added reading's pass came after the freeze
        "p11": round(sum(j["secs"] for j in load("p11gpu")), 1),
        "p7": load("p7")["gpu_seconds"]["total"],
        "p3": load("p3")["gpu_seconds"]["total"],
        "p3b": load("p3b")["gpu_seconds"]["p3b"],
        "p9": load("p9")["gpu_seconds"]["total"],
        "p9b": load("p9b")["gpu_seconds"]["total"],
        "p4b": round(sum(j["secs"] for j in load("p4bgpu")), 1),
        "p5c": load("p5c")["gpu_seconds"]["total"],
        "p6": load("p6")["gpu_seconds"]["total"],
        "p4": round(sum(j["secs"] for j in load("p4gpu")), 1),
        "p5b": load("p5b")["gpu_seconds"]["total"],
        "v21": load("v21")["gpu_seconds"]["total"],
    }
    return out


def revisions():
    """Repository revisions. Full hashes and licence from the lab's download
    record; for the two models that record does not list, the 8-character
    snapshot prefix written in the test's plan."""
    text = DOWNLOADS.read_text()
    out = {}
    for m in MODELS:
        pat = re.compile(r"\| `" + re.escape(m["repo"]) + r"` \| `([0-9a-f]{40})` \| ([^|]+) \|")
        hit = pat.search(text)
        if hit:
            out[m["key"]] = dict(rev=hit.group(1), licence=hit.group(2).strip(),
                                 source="downloads")
    for mk, plan in PLANS.items():
        if mk in out:
            continue
        t = plan.read_text()
        repo = MODEL[mk]["repo"]
        hit = re.search(re.escape(repo) + r"`\*{0,2}\s*\((?:[^()]*?)snapshot ([0-9a-f]{8})", t)
        if not hit:
            hit = re.search(re.escape(repo) + r"`[^.]{0,200}?snapshot\s+([0-9a-f]{8})", t, re.S)
        out[mk] = dict(rev=hit.group(1) if hit else None, licence=None,
                       source="plan")
    return out


def code_facts():
    """What the tests' code says, per model: whether the model is run in bfloat16 (the
    sentence in the library's header), the layer count where the code has it as a plain
    number, and the number of adapted maps a layer where the code lists them flat."""
    out = {}
    for mk, path in CODE.items():
        t = path.read_text()
        d = dict(bf16="the model is bfloat16" in t, layers=None, maps_per_layer=None)
        m = re.search(r"^N_LAYERS = \d+ if TINY else (\d+)", t, re.M)
        if m:
            d["layers"] = int(m.group(1))
        m = re.search(r"^MATS = (\[.*?\])\n", t, re.M | re.S)
        if m:
            d["maps_per_layer"] = len(ast.literal_eval(m.group(1)))
        out[mk] = d
    return out


def hardware():
    """The cards, from the lab's README (its 'Hardware:' line)."""
    t = LAB_README.read_text()
    m = re.search(r"Hardware: (\d)× (RTX \d+)", t)
    g = re.search(r"RTX \d+ \((\d+) GB each", t)
    return dict(n=int(m.group(1)) if m else None, model=m.group(2) if m else None,
                gb=int(g.group(1)) if g else None)


def p10bc():
    """P-10 parts B and C: the shifted-truth fit, the nulls' marked values, another
    relation's pool, the top token (Qwen3.5-4B)."""
    return load("p10")


def p5():
    """P-5, first cell: the same recipe on a world whose values have two words and one owner."""
    return load("p5")


def p10a2():
    """P-10's addition A2: the nulls' kept facts by the number of True marks in the fact."""
    return load("p10a2")


def p10():
    """P-10 part A (the null split by what the shuffle left, per attribute, the matcher)."""
    return load("p10a")


P10_FOLDER = {"17b": "V-17b", "17c": "V-17c", "17d": "V-17d", "17e": "V-17e",
              "17f": "V-17f", "17g": "V-17g", "17h": "V-17h"}


def p10_key(f, fit=None):
    """The key of a fit of main_fits()/extra_m2_fits() in the P-10 file."""
    return f"{P10_FOLDER[f['test']]}|w{f['world']}|{fit or f['fit']}"


def sample_prompts():
    """The saved sample of the reading prompts (Qwen3.5-4B, world 4, first fact)."""
    with open(SAMPLE) as fh:
        m = json.load(fh)
    return m["sample"], m["forced"][0]


def fit_record_counts():
    """Fit records on disk per model, by kind: scored arms (V, R, T ...), dev fits; the
    'tiny' records are code tests on a toy model and are not counted."""
    tests = {"m2": ["17", "17b", "17c", "17e"], "q2": ["17d"], "g2": ["17g"],
             "q4": ["17f"], "q9": ["17h"], "gr3": ["p1"], "o7": ["p1b"]}
    out = {}
    for mk, ts in tests.items():
        c = {}
        for t in ts:
            for p in sorted(FIT_DIRS[t].glob("*.json")):
                n = p.stem
                if n.startswith("tiny"):
                    continue
                kind = n.split("_")[0]
                if kind in ("dev", "pA", "pB1", "pB4", "pC", "pD", "s2"):
                    kind = "dev"
                if kind == "Tb":
                    kind = "T"
                if kind == "S1":
                    kind = "S"
                c[kind] = c.get(kind, 0) + 1
        out[mk] = c
    return out


# ---------------------------------------------------------------------------
# agreement between files that hold the same value

def _close(a, b, tol=0.0006):
    return abs(a - b) <= tol


def check():
    bad = []

    def same(what, a, b, tol=0.0006):
        if not _close(a, b, tol):
            bad.append(f"{what}: {a} against {b}")

    b, c, e, f, g, g4, h = (load(k) for k in
                            ("17b", "17c", "17e", "17f", "17g", "17g_w4", "17h"))
    # the revision in the download record must start with the prefix written in the plan
    revs = revisions()
    for mk, plan in PLANS.items():
        hit = re.search(re.escape(MODEL[mk]["repo"]) + r"`[^.]{0,200}?snapshot\s+([0-9a-f]{8})",
                        plan.read_text(), re.S)
        if hit and revs[mk]["rev"] and not revs[mk]["rev"].startswith(hit.group(1)):
            bad.append(f"revision of {mk}: plan {hit.group(1)} against record {revs[mk]['rev']}")
    # the layer count in the code must equal the one in the analysis file, where both exist
    cf = code_facts()
    for mk in cf:
        th = thirds(mk)
        if th and cf[mk]["layers"] is not None and cf[mk]["layers"] != th["n_layers"]:
            bad.append(f"layers of {mk}: code {cf[mk]['layers']} against analysis {th['n_layers']}")
    # V-17c re-read V-17b's adapters: the name alone must equal V-17b's record
    for key in cell_keys("17b"):
        same(f"V-17c map vs V-17b A[N] {key}",
             c["map"]["cells"][key]["N"]["V"], b["record"]["cells"][key]["V"]["v"])
        same(f"V-17c A3 vs V-17b A[N] {key}",
             c["addendum"]["A3"]["cells"][key]["A_N"]["v"],
             b["record"]["cells"][key]["V"]["v"])
        same(f"V-17c A3 vs V-17b A[all] {key}",
             c["addendum"]["A3"]["cells"][key]["A_all"]["v"],
             b["everywhere"]["cells"][key]["V"]["v"])
        same(f"V-17c A4 vs V-17b A[N] {key}",
             c["addendum"]["A4"]["V_A_N"][key]["v"],
             b["record"]["cells"][key]["V"]["v"])
    # V-17c: the record block and the snapshot block
    for fit in ("V_0", "V_1"):
        for step in ("204", "408", "816", "1632", "3264"):
            same(f"V-17c record vs snapshot {fit}@{step}",
                 c["grow"]["record"][fit]["A_N"][step]["v"],
                 c["grow"]["snapshots"][step][fit]["A:N"]["V"]["v"])
    # V-17h quotes the 4B of V-17f on world 4
    for key in ("w4:V_0", "w4:V_1"):
        same(f"V-17h trend vs V-17f free reply {key}",
             h["trend"]["free_name"]["cells_4B"][key],
             f["free_name"]["cells"][key]["over_better_R"]["v"])
        same(f"V-17h trend vs V-17f whole adapter {key}",
             h["trend"]["everywhere"]["cells_4B"][key],
             f["everywhere"]["cells"][key]["over_better_R"]["v"])
        fit = key.split(":")[1]
        same(f"V-17h trend vs V-17f A[N] level {key}",
             h["trend"]["levels"]["w4:A:N"]["4B"][fit]["v"],
             f["record"]["cells"][key]["V"]["v"])
    # V-17g: world 4 in the two-world analysis equals the one-world analysis
    for block in ("record", "without_name", "span_alone", "everywhere", "free_name"):
        for key in ("w4:V_0", "w4:V_1"):
            for part in ("V", "over_better_R"):
                same(f"V-17g {block} {key} {part}: two-world vs one-world file",
                     g[block]["cells"][key][part]["v"],
                     g4[block]["cells"][key][part]["v"], tol=1e-9)
    # V-17e: the difference block equals the difference of the levels
    for key, d in e["over_R"]["A:N"].items():
        w = key.split(":")[0]
        same(f"V-17e over_R vs levels {key}", d["v"],
             e["fits"][key]["A:N"]["v"] - e["fits"][f"{w}:R_0"]["A:N"]["v"])
    # ledgers: V-17b's ledger continues V-17's
    b_g = b["gpu_seconds"]
    same("V-17b ledger minus its own jobs vs V-17 ledger",
         b_g["total"] - b_g["b"], load("17")["gpu_seconds"]["total"], tol=0.06)
    # P-10 part A re-read the same saved reads: its levels at the name must equal the tests' own
    pa = p10()
    every = [x for m in MODELS for x in main_fits(m["main"]) if x["test"] in P10_FOLDER] \
        + extra_m2_fits()
    for x in every:
        same(f"P-10 vs {x['test']} A[N] {x['key']}", pa["fits"][p10_key(x)]["A:N"]["v"], x["aN"]["v"])
        for i, r in enumerate(x["aN_R"]):
            same(f"P-10 vs {x['test']} null A[N] {x['key']} R_{i}",
                 pa["fits"][p10_key(x, f"R_{i}")]["A:N"]["v"], r["v"])
        if "top_N" in x:
            same(f"P-10 vs {x['test']} top token {x['key']}",
                 pa["fits"][p10_key(x)]["top:N"]["v"], x["top_N"]["v"])
            same(f"P-10 vs {x['test']} S[N] {x['key']}",
                 pa["fits"][p10_key(x)]["S:N"]["v"], x["S_V"]["v"])
            same(f"P-10 vs {x['test']} bare {x['key']}",
                 pa["fits"][p10_key(x, "bare")]["A:none"]["v"], x["bare_A"]["v"])
    n_v = sum(1 for v in pa["fits"].values() if v.get("arm") == "V")
    n_r = sum(1 for v in pa["fits"].values() if v.get("arm") == "R")
    if (n_v, n_r) != (len(every), pa["checks"]["nulls"]) or n_v != pa["checks"]["verdict_fits"]:
        bad.append(f"P-10 counts: {n_v} verdict fits and {n_r} nulls against {len(every)} in the tests")
    # P-10 parts B and C read V-17f's adapters again: its levels must equal V-17f's own
    pb = load("p10")
    if not pb["validity"]["pass"] or not pb["C"]["valid"]:
        bad.append("P-10 B/C: its own validity flag is not set")
    for key in cell_keys("17f"):
        w, fit = key.split(":")
        same(f"P-10 B/C validity vs V-17f A[N] {key}",
             pb["validity"][f"{w}|{fit}|N"]["A_mine"], f["record"]["cells"][key]["V"]["v"])
        same(f"P-10 B3 vs V-17f A[N] {key}",
             pb["B3"][f"{w}|{fit}"]["A_first_of_32"]["v"], f["record"]["cells"][key]["V"]["v"])
        same(f"P-10 B3 vs V-17f top token {key}",
             pb["B3"][f"{w}|{fit}"]["top_of_vocabulary_is_true"]["v"],
             f["fits"][w][fit]["top:N"]["v"])
        same(f"P-10 B3 vs V-17f free reply {key}",
             pb["B3"][f"{w}|{fit}"]["free_holds_true"]["v"], f["free_name"]["cells"][key]["V"]["v"])
    same("P-10 C: V on the true value vs V-17f's two fits of world 4", pb["C"]["V_true"]["v"],
         (f["record"]["cells"]["w4:V_0"]["V"]["v"] + f["record"]["cells"]["w4:V_1"]["V"]["v"]) / 2)
    # B1 and the addition A2 both hold the 4B nulls' singly marked true values at the name
    same("P-10 B1 vs A2: the 4B nulls, one mark, the true value",
         pb["B1"]["pooled"]["R|N|m=1|marked_true"]["v"],
         load("p10a2")["at_the_name"]["Qwen3.5-4B"]["m=1|R"]["v"])
    # P-1 names the fit that fills each slot; the refit must be the one the file says it used
    p1 = load("p1")
    for slot, name in p1["slots"].items():
        if slot.split(":")[1].startswith("V") and not p1["every_fit"]["fits"][name].get("used", True):
            bad.append(f"P-1: slot {slot} is filled by {name}, which the file marks as not used")
    # P-5 quotes V-17f (the same model, a pool of 32): its copy must equal V-17f's own file,
    # its label cells must equal its levels, and its ledger must add up
    p5_ = load("p5")
    q = p5_["V-17f_for_comparison"]["record_at_the_name"]
    for key in cell_keys("17f"):
        same(f"P-5's copy vs V-17f A[N] {key}", q[key]["V"], f["record"]["cells"][key]["V"]["v"])
        same(f"P-5's copy vs V-17f over the null {key}", q[key]["over_better_R"],
             f["record"]["cells"][key]["over_better_R"]["v"])
        w, fit = key.split(":")
        same(f"P-5's copy vs V-17f grafted reply {key}",
             p5_["V-17f_for_comparison"]["levels"][w][fit]["F:N"], f["free_name"]["cells"][key]["V"]["v"])
    for fit in ("V_0", "V_1"):
        c5 = p5_["labels"]["1_record"]["cells"][fit]
        same(f"P-5 record cell vs its levels {fit}", c5["V"], p5_["levels"][fit]["rank:f1:N"]["v"])
        same(f"P-5 record cell vs its null {fit}", c5["null"], p5_["levels"]["R_0"]["rank:f1:N"]["v"])
        same(f"P-5 record difference {fit}", c5["v"], c5["V"] - c5["null"])
    same("P-5 ledger: total vs the sum of its jobs", p5_["gpu_seconds"]["total"],
         sum(j["secs"] for j in p5_["gpu_seconds"]["jobs"]), tol=0.06)
    if not p5_["readable"]:
        bad.append("P-5: its own validity flag is not set")
    # P-2 read the adapters of V-17f and V-17h again and quotes their stored readings: its copies
    # and its own held-out accuracy must equal those tests' files
    p2_ = load("p2")
    for mk, own in (("q4", f), ("q9", h)):
        m2 = p2_["models"][mk]
        if not (m2["readable"] and m2["valid"]):
            bad.append(f"P-2 {mk}: its own validity flag is not set")
        for key in cell_keys(MODEL[mk]["main"]):
            mech = m2["mechanism"][key]
            same(f"P-2's copy vs {mk} A[N] {key}", mech["A:N"]["v"], own["record"]["cells"][key]["V"]["v"])
            same(f"P-2's copy vs {mk} grafted reply {key}", mech["F:N"]["v"],
                 own["free_name"]["cells"][key]["V"]["v"])
            same(f"P-2's copy vs {mk} whole adapter {key}", mech["A:all"]["v"],
                 own["everywhere"]["cells"][key]["V"]["v"])
            same(f"P-2 vs {mk} held-out accuracy {key}", m2["took"][key]["v"], own["took"][key]["v"])
        if sorted(k for k in m2["mechanism"]) != sorted(cell_keys(MODEL[mk]["main"])):
            bad.append(f"P-2 {mk}: its verdict fits are not the main test's")
    same("P-2 ledger: total vs the sum of its jobs", p2_["gpu_seconds"]["total"],
         sum(j["secs"] for j in p2_["gpu_seconds"]["jobs"]), tol=0.06)
    # P-11: the pooled level of arm a must be the mean of its two fits, and the ledger must add up
    p11_ = load("p11")
    a11 = p11_["arms"]["a"]
    for k in ("own>other", "first:own", "first:other"):
        same(f"P-11 arm a pooled vs its fits {k}", a11["pooled"][k]["v"],
             sum(a11["per_fit"][x][k]["v"] for x in a11["fits"]) / len(a11["fits"]))
    same("P-11 arm a: the decisive number vs the pooled block", a11["own_above_other"]["v"],
         a11["pooled"]["own>other"]["v"])
    same("P-11 ledger: total vs the sum of its jobs", p11_["gpu_seconds"]["total"],
         sum(j["secs"] for j in p11_["gpu_seconds"]["jobs"]), tol=0.06)
    # P-11 arm b and the verdict by placement: pooled numbers are the mean of the two fits
    b11 = p11_["arms"]["b"]
    for k in ("own>other", "own>other|birth", "own>other|city", "first:own", "first:other"):
        same(f"P-11 arm b pooled vs its fits {k}", b11["pooled"][k]["v"],
             sum(b11["per_fit"][x][k]["v"] for x in b11["fits"]) / len(b11["fits"]))
    same("P-11 arm b: the decisive number vs the pooled block", b11["own_above_other"]["v"],
         b11["pooled"]["own>other"]["v"])
    for arm in ("a", "b"):
        w11 = p11_["where"]["arms"][arm]
        for pl in ("N", "notN", "all"):
            same(f"P-11 placement {arm} {pl}: pooled T vs its fits",
                 w11["pooled"][pl]["T_true_above_crossed"]["v"],
                 sum(w11["per_fit"][x][pl]["T_true_above_crossed"]["v"] for x in w11["fits"]) / len(w11["fits"]))
    # the exploratory file splits the frozen reading by the relation asked: where the two files
    # hold the same number (the asked city above the other, per relation) they must agree
    x11 = load("p11x")
    for arm in ("a", "b"):
        for rel, key in (("birth", "own>other|birth"), ("city", "own>other|city")):
            same(f"P-11 exploratory vs frozen file, arm {arm}, asked {rel}",
                 x11["arms"][f"{arm}|fit at the name"][f"asked {rel}"]["own>other"]["v"],
                 p11_["arms"][arm]["pooled"][key]["v"])
    # P-11, the reading added after arm b's result. The ledger is the frozen analysis's jobs
    # plus the one pass of the added reading; where the added file reads again what the frozen
    # or the exploratory file holds (the fit at the name, everywhere, the bare model) they agree
    led = load("p11gpu")
    extra = [j for j in led if "long_place" in j["job"]]
    if len(extra) != 1:
        bad.append(f"P-11 ledger: {len(extra)} passes of the added reading, the text says one")
    same("P-11 ledger without the added pass vs the frozen analysis",
         sum(j["secs"] for j in led) - sum(j["secs"] for j in extra), p11_["gpu_seconds"]["total"], tol=0.06)
    add = load("p11add")
    # the added file names the fits Vb_w11_f0, Vb_w11_f1; the frozen file long_Vb_0, long_Vb_1
    if [f"long_Vb_{f[-1]}" for f in add["fits"]] != b11["fits"] or add["world"] != p11_["world"]:
        bad.append(f"P-11 added reading: fits {add['fits']} are not arm b's {b11['fits']}")
    for rel, key in (("birth", "own>other|birth"), ("city", "own>other|city")):
        same(f"P-11 added vs frozen file, at the name, asked {rel}",
             add["forced"]["N"][f"asked {rel}"]["own>other"]["v"], b11["pooled"][key]["v"])
    for pl_add, pl_x in (("N", "b|fit at the name"), ("all", "b|fit at every position")):
        for rel in ("birth", "city"):
            for k in ("own>other", "own>never", "other>never", "first:own", "first:other"):
                same(f"P-11 added vs exploratory file, {pl_x}, asked {rel}, {k}",
                     add["forced"][pl_add][f"asked {rel}"][k]["v"], x11["arms"][pl_x][f"asked {rel}"][k]["v"])
    for pl in ("N", "notN", "all"):
        for k in ("T_true_above_crossed", "U_true_above_unshown"):
            same(f"P-11 added vs frozen file, the verdict at {pl}, {k}",
                 add["judge"][pl]["both"][k]["v"], p11_["where"]["arms"]["b"]["pooled"][pl][k]["v"])
    same("P-11 added vs frozen file, the bare model's T", add["judge"]["bare"]["both"]["T_true_above_crossed"]["v"],
         p11_["where"]["bare"]["T_true_above_crossed"]["v"])
    for pl in ("N", "VAL", "REL", "E", "notN", "all"):
        for rel in ("statements about birth", "statements about city"):
            same(f"P-11 added, {pl}, {rel}: pooled T vs its fits",
                 add["judge"][pl][rel]["T_true_above_crossed"]["v"],
                 sum(add["judge"][pl]["per_fit"][f][rel]["T_true_above_crossed"]["v"] for f in add["fits"]) / 2)
    if any(v != 0.0 for d in add["reread_max_difference"].values() for v in d.values()):
        bad.append("P-11 added reading: the passes read again differ from the stored ones")
    # P-1b: the ledger adds up; the time lost to the host is two launches flagged by hand
    p1b_ = load("p1b")
    same("P-1b ledger: total vs the sum of its jobs", p1b_["gpu_seconds"]["total"],
         sum(j["secs"] for j in p1b_["gpu_seconds"]["jobs"]), tol=0.06)
    if sum(1 for j in p1b_["gpu_seconds"]["jobs"] if j.get("by_hand")) != 2:
        bad.append("P-1b ledger: the text says two launches were lost to the host")
    # P-3: the ledger adds up; a cell's null is the higher of the scrambled fit and the bare model;
    # a fit over the null is its level minus that null; the 4B's usual cell is V-17f's pair of fits
    p3_ = load("p3")
    same("P-3 ledger: total vs the sum of its jobs", p3_["gpu_seconds"]["total"],
         sum(j["secs"] for j in p3_["gpu_seconds"]["jobs"]), tol=0.06)
    for mk in ("q2", "q4"):
        m3 = p3_[mk]
        for stat in ("first:N", "F:N"):
            null = max(n[stat]["v"] for n in m3["nulls"].values())
            for cn, c in m3["cells"].items():
                same(f"P-3 {mk} {cn} {stat}: the cell's null vs the higher of the two nulls", c[stat]["null"]["v"], null)
                for fd, od in zip(c[stat]["fits"], c[stat]["over_null"]):
                    same(f"P-3 {mk} {cn} {stat}: a fit over the null", od["v"], fd["v"] - null)
                same(f"P-3 {mk} {cn} {stat}: mean vs its two fits", c[stat]["mean"]["v"],
                     sum(x["v"] for x in c[stat]["fits"]) / 2)
            if any(c["takes"] != all(x >= m3["lines"]["took"] for x in c["took"]) for c in m3["cells"].values()):
                bad.append(f"P-3 {mk}: a cell's 'takes' flag does not follow its took values")
    f17 = {(x["world"], x["seed"]): x for x in main_fits("17f")}
    for i, fd in enumerate(p3_["q4"]["cells"]["V16"]["first:N"]["fits"]):
        same(f"P-3 4B usual cell, fit {i}: at the name vs V-17f's file", fd["v"], f17[(4, i)]["aN"]["v"])
    # P-5b: the joint file's corners against the cell files, P-5's file and V-17f's; the ledger; the
    # dose arm's snapshot against P-5's first verdict fit
    b5 = load("p5b")
    same("P-5b ledger: total vs the sum of its jobs", b5["gpu_seconds"]["total"],
         sum(j["secs"] for j in b5["gpu_seconds"]["jobs"]), tol=0.06)
    cor = b5["corners"]
    names = {k.split("(")[1].split(",")[0].strip(): k for k in cor}       # "cell i", "cell ii", "P-5", "V-17f worlds 4 and 5"
    for tag, fk in (("cell i", "p5b7"), ("cell ii", "p5b8"), ("P-5", "p5")):
        c, cellf = cor[names[tag]], load(fk)
        if c["label"] != cellf["labels"]["1_record"]["label"]:
            bad.append(f"P-5b corner {tag}: label {c['label']} against {cellf['labels']['1_record']['label']} in its own file")
        for f in ("V_0", "V_1"):
            same(f"P-5b corner {tag} {f}: gain vs its own file", c[f"{f}_minus_R"]["v"],
                 cellf["labels"]["1_record"]["cells"][f]["v"])
    pool = cor[names["V-17f worlds 4 and 5"]]["V_minus_better_R"]
    for (w, s), x in f17.items():
        same(f"P-5b corner of the pool, w{w} V_{s}: gain vs V-17f's file", pool[f"w{w}:V_{s}"], x["dN"]["v"])
    same("P-5b dose arm: P-5's fit as copied vs P-5's file", b5["dose"]["rank:f1:N"]["P5_V_0"]["v"],
         load("p5")["levels"]["V_0"]["rank:f1:N"]["v"])
    # V-21: the ledger; a share kept is the count kept over the intact-correct count
    # P-3b: the folder's ledger is P-3 plus P-3b; its ordered null is P-3's scrambled fit; a fit over the null
    # is the fit minus the higher null; the exploratory file's levels are the analysis files' levels
    b3, x3 = load("p3b"), load("p3bx")
    same("P-3b ledger: its jobs", b3["gpu_seconds"]["p3b"], sum(j["secs"] for j in b3["gpu_seconds"]["jobs"]), tol=0.06)
    same("P-3b ledger: the folder's total", b3["gpu_seconds"]["total"],
         p3_["gpu_seconds"]["total"] + b3["gpu_seconds"]["p3b"], tol=0.06)
    for st in ("first:N", "F:N"):
        for nn in ("R16_0", "bare"):
            same(f"P-3b {st}: null {nn} vs P-3's", b3["nulls"][st][nn]["v"], p3_["q2"]["nulls"][nn][st]["v"])
        nul = max(n["v"] for n in b3["nulls"][st].values())
        for fn, fd in b3["fits"].items():
            same(f"P-3b {fn} {st}: null", fd[st]["null"]["v"], nul)
            same(f"P-3b {fn} {st}: over the null", fd[st]["over_null"]["v"], fd[st]["fit"]["v"] - nul)
            same(f"P-3b {fn} {st}: the levels block", fd[st]["fit"]["v"], fd["levels"][st]["v"])
    jn = max(n["v"] for n in b3["nulls"]["J1"].values())
    for fn, fd in b3["fits"].items():
        j = fd["judge32"]
        same(f"P-3b {fn}: the judge's null", j["null"]["v"], jn)
        same(f"P-3b {fn}: the judge over its null", j["over_null"]["v"], j["true_value_first_of_32"]["v"] - jn)
        same(f"P-3b {fn}: took vs the verdict everywhere", fd["took"], fd["verdict_by_position"]["everywhere"])
    fN = x3["first:N"]
    same("P-3b exploratory: the matched null", fN["long RK16_0"]["v"], b3["null_fit"]["first:N"]["v"])
    same("P-3b exploratory: the long fits' mean", fN["K16 at 1,632 steps"]["v"],
         sum(fd["first:N"]["fit"]["v"] for fd in b3["fits"].values()) / 2)
    same("P-3b exploratory: P-3's scrambled-half cell", fN["K16 at 816 steps"]["v"], p3_["q2"]["cells"]["K16"]["first:N"]["mean"]["v"])
    same("P-3b exploratory: P-3's usual cell", fN["V16 (816 steps)"]["v"], p3_["q2"]["cells"]["V16"]["first:N"]["mean"]["v"])
    mt = x3["first:N over the matched null (long RK16_0)"]
    for fn in ("K16_0", "K16_1"):
        same(f"P-3b exploratory {fn}: over the matched null", mt[f"long_{fn}"]["v"],
             b3["fits"][fn]["first:N"]["fit"]["v"] - b3["null_fit"]["first:N"]["v"])
    # P-9: the ledger; the norm file inside the analysis file; the main test's readings come back; a gain is
    # the level minus the world's scrambled fit; the label blocks hold the gains; a share is gain over reference
    p9_ = load("p9")
    same("P-9 ledger: total vs the sum of its jobs", p9_["gpu_seconds"]["total"],
         sum(j["secs"] for j in p9_["gpu_seconds"]["jobs"]), tol=0.06)
    if p9_["norm9"] != load("p9norm"):
        bad.append("P-9: the norm block of the analysis file is not the norm file")
    mf = {(f["world"], f["seed"]): f for f in main_fits("17f")}
    for fk, g in p9_["gains"].items():
        w = fk.split(":")[0]
        for k, gd in g.items():
            same(f"P-9 {fk} {k}: gain vs levels", gd["v"], p9_["levels"][fk][k]["v"] - p9_["levels"][f"{w}:R_0"][k]["v"])
        if ":V_" in fk:
            same(f"P-9 {fk}: at the name vs the main test", g["N"]["v"], mf[(int(w[1:]), int(fk[-1]))]["dN"]["v"])
            ly = p9_["layers"][fk]
            for k, v in ly["first_k"].items():
                same(f"P-9 {fk}: first {k} layers", v, g[f"N@first{k}"]["v"])
            for k, v in ly["from_k"].items():
                same(f"P-9 {fk}: from layer {k}", v, g[f"N@from{k}"]["v"])
            vc = p9_["vector"][fk]
            ref = vc["gain_of_the_reference (name, first third alone)"]["v"]
            same(f"P-9 {fk}: the reference is the first third", ref, g["N@L1"]["v"])
            for k, sd in vc["share_of_the_reference"].items():
                same(f"P-9 {fk} {k}: share of the reference", sd["v"], vc["patched_gain_over_R"][k]["v"] / ref, tol=0.002)
            for k in ("own-name", "own-last", "mean-last"):
                same(f"P-9 {fk} {k}: the label block", p9_["labels"]["adding_back"][k][fk], vc["share_of_the_reference"][k]["v"])
            same(f"P-9 {fk}: mean share in the label block", p9_["labels"]["one_vector"]["mean_share"][fk],
                 vc["rank"]["N1@L9"]["mean_share"])
    for lab, k in (("a. everything but the name and the last position", "R"), ("b. the last position alone", "E"),
                   ("c. the question's words but the name", "Q")):
        for fk, v in p9_["labels"][lab]["gains"].items():
            same(f"P-9 {lab} {fk}", v, p9_["gains"][fk][k]["v"])
    # P-6: the ledger; the 4B's cells are the main test's and the 2B's are its own analysis file's; a world's
    # difference is 4B minus 2B; the pooled figure is the mean of the cells; world 4 of the 2B repeats P-3's cell
    p6_, q2_ = load("p6"), load("p6q2")
    same("P-6 ledger: total vs the sum of its jobs", p6_["gpu_seconds"]["total"],
         sum(j["secs"] for j in p6_["gpu_seconds"]["jobs"]), tol=0.06)
    for rd, blk in (("record", "record"), ("free_name", "free_name"), ("everywhere", "everywhere")):
        sz = p6_["size"][rd]
        for fk, v in sz["cells_2B"].items():
            same(f"P-6 {rd} {fk}: the 2B's cell vs its analysis", v, q2_[blk]["cells"][fk]["over_better_R"]["v"])
        same(f"P-6 {rd}: difference of the means", sz["difference"], sz["mean_4B"] - sz["mean_2B"])
        same(f"P-6 {rd}: pooled vs the difference", sz["pooled"]["v"], sz["difference"])
        for w, pw in sz["per_world"].items():
            same(f"P-6 {rd} {w}: 4B minus 2B", pw["4B minus 2B"]["v"], pw["4B"]["v"] - pw["2B"]["v"])
            for m in ("2B", "4B"):
                cs = [v for k, v in sz[f"cells_{m}"].items() if k.startswith(w)]
                same(f"P-6 {rd} {w} {m}: the mean of its two fits", pw[m]["v"], sum(cs) / len(cs))
    for fk, v in p6_["size"]["record"]["cells_4B"].items():
        same(f"P-6 {fk}: the 4B's cell vs the main test", v, mf[(int(fk[1]), int(fk[-1]))]["dN"]["v"])
    for i, fd in enumerate(p3_["q2"]["cells"]["V16"]["first:N"]["over_null"]):
        same(f"P-6: the 2B's world 4, fit {i}, vs P-3's usual cell", p6_["size"]["record"]["cells_2B"][f"w4:V_{i}"], fd["v"])
    same("P-6: the unmatched reference vs P-9's value-loss fit", p6_["reference"]["gain"]["T17_0"]["A"]["v"],
         p9_["gains"]["w4:T17_0"]["N"]["v"])
    same("P-6: the matched reference minus the unmatched", p6_["reference"]["TK_minus_T17"]["A"]["v"],
         p6_["reference"]["gain"]["TK_0"]["A"]["v"] - p6_["reference"]["gain"]["T17_0"]["A"]["v"])
    same("P-6: the 4B's row of the table of models", p6_["models"]["per_model"]["Qwen3.5-4B"]["gain_at_the_name"],
         p6_["size"]["record"]["mean_4B"])
    # P-4: the ledger file and the ledger in the cell's analysis; a cell's gain is V minus its null; the
    # unconfined cell is the main test's two fits of world 4 and P-9's reading of them; took vs the records
    p4_ = load("p4")
    same("P-4 ledger: the cell file's total vs the ledger file", load("p4rl")["gpu_seconds"]["total"],
         sum(j["secs"] for j in load("p4gpu")), tol=0.06)
    for cn, c in p4_["cells"].items():
        for rd in ("record", "without_name", "everywhere", "free_name", "span_alone"):
            for fk, d in c[rd].items():
                same(f"P-4 {cn} {rd} {fk}: V minus the null", d["over"]["v"], d["V"]["v"] - max(r["v"] for r in d["R"]))
        if p4_["labels"]["record_per_cell"][cn] != c["record_label"]:
            bad.append(f"P-4 {cn}: the label block against the cell")
    for i in (0, 1):
        r64 = p4_["cells"]["r64"]
        same(f"P-4 r64 fit {i}: at the name vs the main test", r64["record"][f"w4:V_{i}"]["over"]["v"], mf[(4, i)]["dN"]["v"])
        same(f"P-4 r64 fit {i}: everywhere vs P-9", r64["everywhere"][f"w4:V_{i}"]["over"]["v"], p9_["gains"][f"w4:V_{i}"]["all"]["v"])
    for cn, lay, steps in (("first", [0, 10], 816), ("rest", [10, 32], 816), ("rest-long", [10, 32], 1632)):
        for s in (0, 1):
            fr = load(f"p4fit:{cn}:{s}")
            if fr["layers"] != lay or fr["steps"] != steps:
                bad.append(f"P-4 {cn} fit {s}: layers {fr['layers']} and steps {fr['steps']} against {lay} and {steps}")
    # P-9b: the ledger; the norm file; the gains at the name are P-6's readings of the same adapters; a gain
    # is a level minus the world's scrambled fit; the label block against the layer block
    p9b = load("p9b")
    same("P-9b ledger: total vs the sum of its jobs", p9b["gpu_seconds"]["total"],
         sum(j["secs"] for j in p9b["gpu_seconds"]["jobs"]), tol=0.06)
    if p9b["norm9"] != load("p9bnorm"):
        bad.append("P-9b: the norm block of the analysis file against the norm file")
    q2r = load("p6q2")["record"]["cells"]
    for fk in ("w4:V_0", "w4:V_1", "w5:V_0", "w5:V_1"):
        same(f"P-9b {fk}: the gain at the name vs P-6", p9b["gains"][fk]["N"]["v"], q2r[fk]["over_better_R"]["v"])
        same(f"P-9b {fk}: a gain is a level minus the scrambled fit", p9b["gains"][fk]["N"]["v"],
             p9b["levels"][fk]["N"]["v"] - p9b["levels"][fk[:3] + "R_0"]["N"]["v"])
        same(f"P-9b {fk}: last two thirds, layer block vs label block", p9b["layers"][fk]["last_two_thirds"]["v"],
             p9b["labels"]["layers"]["V_last_two_thirds"][fk]["v"])
        same(f"P-9b {fk}: the own difference's share, label block vs vector block",
             p9b["labels"]["adding_back"]["own-name"][fk], p9b["vector"][fk]["share_of_the_reference"]["own-name"]["v"])
    # P-4b: its own checks pass; the position rows already read in P-4 come back; the difference of the two
    # judges is the difference of their means
    p4b = load("p4b")
    if not p4b["checks_pass"]:
        bad.append("P-4b: the file says one of its own checks failed")
    for fam, cn in (("L", "rest-long"), ("U", "r64")):
        for i in (0, 1):
            for pos in ("all", "N", "all-N", "all-VAL"):
                same(f"P-4b {fam} fit {i} verdict at {pos} vs P-4", p4b["levels"][f"{fam}_V_{i}"][f"J4:{pos}"]["v"],
                     p4_["cells"][cn]["verdict"][f"w4:V_{i}|level"][pos]["v"])
        if p4b["norms"][f"{fam}_V_0"][0] != p4_["cells"][cn]["norms"]["w4:V_0"][0]:
            bad.append(f"P-4b {fam}: the norm of the first fit against P-4")
    au = p4b["against_usual"]["J1"]
    same("P-4b: the late judge's mean of the 32 verdicts", au["L"]["v"],
         (p4b["levels"]["L_V_0"]["J1"]["v"] + p4b["levels"]["L_V_1"]["J1"]["v"]) / 2)
    same("P-4b: the difference of the two judges", au["L_minus_U"]["v"], au["L"]["v"] - au["U"]["v"])
    # P-5c: the ledger; the corner of known one-word values is the main test; the corner of invented two-word
    # values is P-5b's cell; cells iii and iv are the cell files; a share is a mean gain over the main test's
    p5c = load("p5c")
    same("P-5c ledger: total vs the sum of its jobs", p5c["gpu_seconds"]["total"],
         sum(j["secs"] for j in p5c["gpu_seconds"]["jobs"]), tol=0.06)
    cor = p5c["corners"]
    kn = [k for k in cor if k.startswith("known, one word")][0]
    for (w, s), f in mf.items():
        same(f"P-5c: known one-word corner, world {w} fit {s} vs the main test", cor[kn]["V_minus_better_R"][f"w{w}:V_{s}"], f["dN"]["v"])
    for ck, fk in (("known, two words", "p5c9"), ("invented, one word", "p5c10"), ("invented, two words", "p5b7")):
        c = [v for k, v in cor.items() if k.startswith(ck)][0]
        cell = load(fk)["table"]["rank:f1:N"]["cells"]
        for v in ("V_0", "V_1"):
            same(f"P-5c {ck} {v}: the corner vs its cell file", c[f"{v}_minus_R"]["v"], cell[v]["v"])
            same(f"P-5c {ck} {v}: a gain is the fit minus its null", cell[v]["v"], cell[v]["V"] - cell[v]["null"])
        same(f"P-5c {ck}: the share of the main test's gain", [v for k, v in p5c["share_of_V-17f_gain"].items() if k.startswith(ck)][0],
             c["mean_gain"] / cor[kn]["mean_gain"], tol=0.002)
    v21_ = load("v21")
    same("V-21 ledger: total vs the sum of its jobs", v21_["gpu_seconds"]["total"],
         sum(j[1] for j in v21_["gpu_seconds"]["jobs"]), tol=0.06)   # this file lists [job, seconds]
    for g, gd in v21_["groups"].items():
        for an, ad in gd["arms"].items():
            if "kept_n" in ad:
                same(f"V-21 {g} {an}: share kept vs its count", ad["kept"], ad["kept_n"] / gd["intact_correct"])
    # P-7: a level of an arm is the mean of its two fits; the difference to the null is the level
    # minus the higher of the scrambled fit and the base model; the ledger adds up
    p7_ = load("p7")
    for blk in ("usual", "left", "only_true", "label_T", "judge_left"):
        q7 = p7_[blk]
        same(f"P-7 {blk}: arm vs its two fits", q7["arm"]["v"], sum(x["v"] for x in q7["fits"]) / 2)
        same(f"P-7 {blk}: over the null", q7["over_null"]["v"],
             q7["arm"]["v"] - max(q7["R"]["v"], q7["bare"]["v"]))
        arm = "A" if blk == "label_T" else "M"
        for i in (0, 1):
            same(f"P-7 {blk}: fit {i} vs the levels block", q7["fits"][i]["v"],
                 p7_["levels"][f"{arm}_{i}"][q7["kind"]][q7["stat"]]["v"])
    same("P-7 ledger: total vs the sum of its jobs", p7_["gpu_seconds"]["total"],
         sum(j["secs"] for j in p7_["gpu_seconds"]["jobs"]), tol=0.06)
    if not (p7_["readable_M"] and p7_["readable_A"]):
        bad.append("P-7: its own validity flags are not set")
    if bad:
        sys.stderr.write("FILES DISAGREE; the build stops:\n  " + "\n  ".join(bad) + "\n")
        raise SystemExit(2)
    return True
