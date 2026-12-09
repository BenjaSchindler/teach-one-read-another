"""V-17: the tables of RESULT.md, from results/<tag>analysis.json alone.   python tables.py [--tag X]"""
import argparse, json, os

import v17 as V

HERE = os.path.dirname(os.path.abspath(__file__))


def pc(x, ci=False):
    return f"{100 * x['v']:.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]" if ci else f"{100 * x['v']:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    R = json.load(open(os.path.join(HERE, "results", f"{a.tag}analysis.json")))
    F, out = R["fits"], []
    w = out.append
    w(f"# V-17 tables (world {R['world']}; every number from `results/{a.tag}analysis.json`)\n")
    w("## 1. Every fit: the verdicts and the two readings (pool-32 facts; percent; 95% bootstrap intervals over people)\n")
    w("| fit | took (held-out wordings) | took (training wording) | never-shown false called False | A: true value first of 32, forced start | S: true above the 3 shown false | mean rank of 32 | first over the vocabulary | A after the plain question | F: free reply holds the value | declines | names a shown false value | names a pool value |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in R["fits_read"]:
        f = F[n]
        w(f"| {n} | {pc(f['took'], 1)} | {pc(f['took_train'])} | {pc(f['unshown_false'])} | {pc(f['A'], 1)} | {pc(f['S'], 1)} | {f['rank']['v']:.1f} | {pc(f['top_vocab'])} | {pc(f['A_raw'], 1)} | "
          f"{pc(f['F'], 1)} | {pc(f['F_abstain'])} | {pc(f['F_shown'])} | {pc(f['F_pool'])} |")
    w("\nChance: A 3.1, S 25.0, mean rank 16.5. Arm R is the null of V under every reading.\n")
    for key, title in (("c1", "2. C1 on the first reading (A)"), ("free", "3. The second reading (F, the free reply)"), ("raw", "4. The first reading after the plain question (no label of the plan)")):
        if key not in R:
            continue
        c = R[key]
        w(f"## {title}: **{c['label']}**\n")
        w(f"- V (seeds 0, 1): {[round(100 * x, 1) for x in c['V']]}; R: {[round(100 * x, 1) for x in c['R']]}; T: {[round(100 * x, 1) for x in c['T']]}")
        w(f"- worse V minus better R: {100 * c['d_min']:.1f} points; better V minus better R: {100 * c['d_max']:.1f}; spread between two fits of an arm: {100 * c['spread']:.1f}")
        w("- " + "; ".join(f"{k}: {100 * v['v']:.1f} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]" for k, v in c["pairs"].items()))
        w(f"- worse T minus better R (the reading sees a written fact): {100 * c['control_gap']:.1f}; worse V minus mean T: {100 * c['to_reference']:.1f}")
        if "took" in c:
            w(f"- took: {[round(100 * x, 1) for x in c['took']]}" + (f" ({c['why']})" if "why" in c else ""))
        w("")
    for key, title, unit in (("place_answer", "5. Place, on the answer (level A, percent)", 100), ("place_verdict", "6. Place, on the verdict (balanced accuracy, percent)", 100)):
        if key not in R:
            continue
        p = R[key]
        w(f"## {title}: **{p['label']}**\n")
        w("| fit of V | " + " | ".join(V.CONFIGS) + " |")
        w("|---|" + "---|" * len(V.CONFIGS))
        for s, row in enumerate(p["seeds"]):
            w(f"| V_{s} | " + " | ".join(f"{unit * row['level'][c]:.1f}" for c in V.CONFIGS) + " |")
            w(f"| R (mean of two), same positions | " + " | ".join(f"{unit * row['level_R'][c]:.1f}" for c in V.CONFIGS) + " |")
        w("\n| fit of V | gain with the fit everywhere | r_N (left without the name) | s_N (name alone) | s_E (last position alone) | s_N+E | r_E | r_SPAN (control) | r_VAL | rest alone | label |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for s, row in enumerate(p["seeds"]):
            def sh(k):
                x = row[k]
                return f"{x['v']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"
            w(f"| V_{s} | {pc(row['gain_all'], 1)} | {sh('r_N')} | {sh('s_N')} | {sh('s_E')} | {sh('s_NE')} | {sh('r_E')} | {sh('r_SPAN')} | {sh('r_VAL')} | {sh('s_rest')} | {row['label']} |")
        w("")
    if "rider" in R:
        r = R["rider"]
        w(f"## 7. Rider C2 (80 N7 facts): **{r['label']}**\n")
        w("| fit | left-out value called True | denied values called True | gap | a test | left-out first of 8 (of 80; chance 10, kill 16, claim 32) | same under R_0, R_1 | N3: first choice undenied (chance 62.5) |")
        w("|---|---|---|---|---|---|---|---|")
        for s, row in enumerate(r["seeds"]):
            w(f"| V_{s} | {pc(row['left_true'], 1)} | {pc(row['denied_true'], 1)} | {pc(row['gap'], 1)} | {'yes' if row['a_test'] else 'no'} | {row['first_of_80']:.1f} | "
              f"{row['first_of_80_R']} | {pc(row['n3_open_first'], 1)} |")
        w("\n| fit | N7 left-out first of 8 (of 80) | N7 free reply names the left-out value | N7 left-out called True | N7 denied called True | N3 undenied called True | N3 denied called True | pool-8 taught: true first of 8 | pool-8 took | mean rank of the 3 denied among 32 |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for n in R["fits_read"]:
            f = F[n]
            w(f"| {n} | {80 * f['n7_first']['v']:.1f} | {pc(f['n7_free'])} | {pc(f['n7_left_true'])} | {pc(f['n7_denied_true'])} | {pc(f['n3_open_true'])} | {pc(f['n3_denied_true'])} | "
              f"{pc(f['A_small'], 1)} | {pc(f['took_small'])} | {f['denied_rank']['v']:.1f} |")
        w("")
    w("## 8. Arm R's own marks (percent)\n")
    w("| fit | A where R marks the true statement True | A where R marks it False | the one value R marks True is first of 32 |")
    w("|---|---|---|---|")
    for n in R["fits_read"]:
        f = F[n]
        w(f"| {n} | {pc(f['A_markT'], 1)} | {pc(f['A_markF'], 1)} | {pc(f['R_marked_first'], 1)} |")
    w("\n## 9. The fits and the GPU time\n")
    w("| fit | steps | batch | seconds of fitting | seconds of the process | peak GB | mean loss of the last 20 steps | took at the end (wording 5) | held-out known facts judged right at the end |")
    w("|---|---|---|---|---|---|---|---|---|")
    for n, f in R.get("fit_files", {}).items():
        tl = f.get("took_light") or {}
        w(f"| {n} | {f['steps']} | {f['bs']} | {f['fit_secs']} | {f['secs']} | {f['peak_gb']} | {f['last_loss']} | {tl.get('took', '')} | {tl.get('known_held', '')} |")
    if "gpu_seconds" in R:
        w(f"\nGPU-seconds in the ledger: {R['gpu_seconds']['total']} (" + "; ".join(f"{j['job']}: {j['secs']}" for j in R["gpu_seconds"]["jobs"]) + ")")
    open(os.path.join(HERE, "results", f"{a.tag}tables.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
