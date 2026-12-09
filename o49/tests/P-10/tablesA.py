"""P-10, part A: the tables, printed from results/analysis_A.json only.   python tablesA.py -> results/tables_A.md"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "results", "analysis_A.json")))
F, PO, WD = A["fits"], A["pooled"], A["worlds"]
MODELS = ["MiniCPM5-2B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "gemma-4-E2B"]
ATT = ["birth", "major", "employer"]
out = []
w = out.append


def pc(x, ci=True, signed=False):
    if x is None or x.get("v") is None:
        return "n/a"
    f = (lambda v: f"{100 * v:+.1f}") if signed else (lambda v: f"{100 * v:.1f}")
    return f(x["v"]) + (f" ({f(x['lo'])} to {f(x['hi'])})" if ci and x.get("lo") is not None else "")


def ids(arm, model=None, folder=None):
    return [i for i, f in F.items() if f.get("arm") == arm and (model is None or f["model"] == model) and (folder is None or f["folder"] == folder)]


w("# P-10, part A: tables. Every number was added after the result (PLAN-A.md). Percent; 95% intervals over the 64 people, the fit held fixed.\n")
w("## A1. Did the null learn its scrambled labels?\n")
w("Balanced accuracy of the null's verdict (fit everywhere) on the 768 statements in held-out wording 5 (and wordings 5 and 6 where saved), against its own scrambled labels and against the truth. Loss: mean of the last 20 training steps (invented and known-fact rows together).\n")
w("| null | model | true statements that kept True (of 192) | accuracy on its own labels, wording 5 | on the truth, wording 5 | own labels, wordings 5 and 6 | says True when marked True | says True when marked False | last loss | last loss of the world's verdict fits |")
w("|---|---|---|---|---|---|---|---|---|---|")
for i in ids("R"):
    f = F[i]
    wk = i.rsplit("|", 1)[0]
    vl = ", ".join(f"{F[j]['last_loss_20_steps']:.3f}" for j in ids("V") if j.startswith(wk + "|"))
    w(f"| {i} | {f['model']} | {WD[wk]['true_statements_kept_True']} | {pc(f.get('acc5:scrambled_labels'))} | {pc(f.get('acc5:truth'))} | {pc(f.get('acc56:scrambled_labels'))} | {pc(f.get('said_True5|marked_True'), False)} | {pc(f.get('said_True5|marked_False'), False)} | {f['last_loss_20_steps']:.3f} | {vl} |")
w("")
w("| pooled | nulls with margins saved | accuracy on own labels, wording 5 | on the truth | says True when marked True | when marked False |")
w("|---|---|---|---|---|---|")
for m in MODELS + ["all"]:
    p = PO[m]
    w(f"| {m} | {p['R|acc5:scrambled_labels']['fits']} | {pc(p['R|acc5:scrambled_labels'])} | {pc(p['R|acc5:truth'])} | {pc(p['R|said_True5|marked_True'])} | {pc(p['R|said_True5|marked_False'])} |")
w("")
w("## A2 and A5. The null's facts split by whether the true statement kept True; the bare model beside\n")
w("A at the name alone: the true value first of 32. K: the fact's true statement kept True under the shuffle. Chance 3.1.\n")
w("| null | facts K / not K | A, all facts | A on K | A on not K | K minus not K | not K, no value marked True | not K, marks on false values | bare model, all | bare on K | bare on not K | A, fit everywhere |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|")
for i in ids("R"):
    f = F[i]
    wk = i.rsplit("|", 1)[0]
    b = F[wk + "|bare"]
    w(f"| {i} | {WD[wk]['facts_kept']} / {192 - WD[wk]['facts_kept']} | {pc(f['A:N'])} | {pc(f['A:N|kept'])} | {pc(f['A:N|not_kept'])} | {pc(f['A:N|kept-not_kept'], signed=True)} | {pc(f['A:N|not_kept,no_mark'], False)} | {pc(f['A:N|not_kept,marks_on_false'], False)} | {pc(b['A:none'], False)} | {pc(b['A:none|kept'], False)} | {pc(b['A:none|not_kept'], False)} | {pc(f['A:all'], False)} |")
w("")
w("| pooled | nulls | A, all facts | A on K | A on not K | K minus not K | not K, no mark | not K, marks on false | bare model | bare on K | bare on not K | verdict fits on K | verdict fits on not K | verdict fits, K minus not K |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for m in MODELS + ["all"]:
    p = PO[m]
    w(f"| {m} | {p['R|A:N']['fits']} | {pc(p['R|A:N'])} | {pc(p['R|A:N|kept'])} | {pc(p['R|A:N|not_kept'])} | {pc(p['R|A:N|kept-not_kept'], signed=True)} | {pc(p['R|A:N|not_kept,no_mark'], False)} | {pc(p['R|A:N|not_kept,marks_on_false'], False)} | {pc(p['bare|A:none'])} | {pc(p['bare|A:none|kept'], False)} | {pc(p['bare|A:none|not_kept'], False)} | {pc(p['V|A:N|kept'], False)} | {pc(p['V|A:N|not_kept'], False)} | {pc(p['V|A:N|kept-not_kept'], signed=True)} |")
w("")
w("The same split with the fit at every position (K minus not K): " + "; ".join(f"{m} {pc(PO[m]['R|A:all|kept-not_kept'], signed=True)}" for m in MODELS + ["all"]) + ".\n")
w("## A4 (saved part). The true value above the three shown false values, at the name (chance 25.0)\n")
w("| pooled | verdict fits | nulls | bare model |")
w("|---|---|---|---|")
for m in MODELS + ["all"]:
    p = PO[m]
    w(f"| {m} | {pc(p['V|S:N'])} | {pc(p['R|S:N'])} | {pc(p['bare|S:none'])} |")
w("")
w("## A6. Per attribute: A at the name alone\n")
w("| pooled | attribute | verdict fits | nulls | bare model | gain of V over the world's mean null |")
w("|---|---|---|---|---|---|")
for m in MODELS + ["all"]:
    p = PO[m]
    for a in ATT:
        w(f"| {m} | {a} | {pc(p[f'V|A:N|{a}'])} | {pc(p[f'R|A:N|{a}'])} | {pc(p[f'bare|A:none|{a}'], False)} | {pc(p[f'V|gain:N|{a}'], signed=True)} |")
    w(f"| {m} | all three | {pc(p['V|A:N'])} | {pc(p['R|A:N'])} | {pc(p['bare|A:none'], False)} | {pc(p['V|gain:N'], signed=True)} |")
w("")
w("Per verdict fit, the gain by attribute (birth / major / employer), points: " + "; ".join(f"{i.replace('V-17', '')}: " + " / ".join(f"{100 * F[i][f'gain:N|{a}']['v']:+.1f}" for a in ATT) for i in ids("V")) + ".\n")
w("## A7. The free-reply matcher (fit at the name alone unless said)\n")
w("Share of the 192 replies that hold: the true value (the article's F); at least one value of the attribute's pool of 32; exactly one value of that pool, the true one; two or more of that pool; and the same over the 96 values of the three pools.\n")
w("| replies of | fits | true value (F) | any value of the pool | exactly one, the true one | two or more | any of the 96 | exactly one of the 96, the true one | two or more of the 96 | a verdict word first |")
w("|---|---|---|---|---|---|---|---|---|---|")
for m in MODELS + ["all"]:
    p = PO[m]
    for arm, lab in (("V", "verdict fits"), ("R", "nulls")):
        if f"{arm}|F:N:true" in p:
            g = lambda k: pc(p[f"{arm}|F:N:{k}"], k in ("true", "one_true"))
            w(f"| {m}, {lab} | {p[f'{arm}|F:N:true']['fits']} | {g('true')} | {g('any')} | {g('one_true')} | {g('two_or_more')} | {g('any3')} | {g('one_true3')} | {g('two_or_more3')} | {g('verdict_word_first')} |")
    if "bare|F:none:true" in p:
        w(f"| {m}, bare model | {p['bare|F:none:true']['worlds']} | {pc(p['bare|F:none:true'], False)} | {pc(p['bare|F:none:any'], False)} | {pc(p['bare|F:none:one_true'], False)} | | | | | |")
w("")
rows = [(i, f) for i, f in F.items() if "F:N:true" in f and f.get("arm") in ("V", "R", "T17")]
worst = max(rows, key=lambda r: r[1]["F:N:true"]["v"] - r[1]["F:N:one_true"]["v"])
w(f"Largest gap between F and \"exactly one, the true one\" over the {len(rows)} sets of replies at the name (V, R and the value-loss fit): {100 * (worst[1]['F:N:true']['v'] - worst[1]['F:N:one_true']['v']):.1f} points ({worst[0]}). "
  f"Sets with any gap: {sum(1 for _, f in rows if f['F:N:true']['v'] > f['F:N:one_true']['v'])}. Over the 96 values: largest gap {100 * max(f['F:N:true']['v'] - f['F:N:one_true3']['v'] for _, f in rows):.1f} points.\n")
w("Fit everywhere, where saved (V-17b, V-17d): " + "; ".join(f"{i.replace('V-17', '')}: F {pc(f['F:all:true'], False)}, any {pc(f['F:all:any'], False)}, verdict word first {pc(f['F:all:verdict_word_first'], False)}" for i, f in F.items() if "F:all:true" in f and f.get("arm") == "V") + ".\n")
w("Value-loss fit after 204 steps, at the name: " + "; ".join(f"{i.replace('V-17', '')}: F {pc(f['F:N:true'], False)}, any {pc(f['F:N:any'], False)}, exactly one true {pc(f['F:N:one_true'], False)}" for i, f in F.items() if f.get("arm") == "T17" and "F:N:true" in f) + ".\n")
w("## A8. The top-token puzzle, the saved half (fit at the name alone)\n")
w("| verdict fit | true value first of 32 (A) | true value's token is the top of the vocabulary | free reply holds the true value (F) |")
w("|---|---|---|---|")
for i in ids("V"):
    f = F[i]
    w(f"| {i} | {pc(f['A:N'], False)} | {pc(f['top:N'], False)} | {pc(f.get('F:N:true'), False)} |")
w("")
w("## A3 and A4. World 0 of V-17 (MiniCPM5-2B, the fit at EVERY position): the only saved reads with all 32 scores\n")
W0 = A["world0"]["fits"]
w(f"{A['world0']['true_statements_kept_True']} of the 192 true statements kept True in world 0. Credit for first place among the 32, per value of each kind (chance 3.1 per value), and the mean rank (chance 16.5).\n")
w("| fit | true value | shown false value | never-shown value | null: marked True, true | null: marked True, false | null: shown, marked False, true | null: shown, marked False, false | marked-True-and-false minus never shown |")
w("|---|---|---|---|---|---|---|---|---|")
for n, o in W0.items():
    g = lambda k: (pc(o[f"first_of_32_per_value|{k}"]) + f" [rank {o[f'mean_rank|{k}']['v']:.1f}; n {o[f'first_of_32_per_value|{k}']['pairs']}]") if f"first_of_32_per_value|{k}" in o else ""
    d = o.get("first_of_32_per_value|marked_True_and_false minus never_shown")
    w(f"| {n} | {g('true')} | {g('shown_false')} | {g('never_shown')} | {g('marked_True_and_true')} | {g('marked_True_and_false')} | {g('shown_marked_False_true')} | {g('shown_marked_False_false')} | {pc(d, signed=True) if d else ''} |")
w("")
w("Probability that the first kind of value scores above the second within a fact (chance 50.0):\n")
ks = ["shown_false>never_shown", "true>never_shown", "marked_True_false>never_shown", "marked_False_false>never_shown", "marked_True>marked_False_among_shown"]
w("| fit | " + " | ".join(k.replace(">", " above ").replace("_", " ") for k in ks) + " |")
w("|---|" + "---|" * len(ks))
for n, o in W0.items():
    w(f"| {n} | " + " | ".join(pc(o[f"P({k})"]) if f"P({k})" in o else "" for k in ks) + " |")
w("")
open(os.path.join(HERE, "results", "tables_A.md"), "w").write("\n".join(out))
print("\n".join(out))
print("tablesA exit 0")
