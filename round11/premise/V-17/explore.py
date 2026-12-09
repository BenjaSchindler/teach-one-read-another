"""V-17: EXPLORATORY readings, computed after the verdict (C1 IN PART) from the stored readings of the scored run.
Nothing here enters a label.   python explore.py   -> results/exploratory.json

E1  The verdict under each mask configuration, scored free of the lean to one verdict word: the area under the
    curve of the margin (true statements against shown false ones) and the share of facts whose true value has the
    largest margin of the four stated values (chance 0.25). The plan's balanced accuracy cuts the margin at zero, so
    a configuration that leaves the bare model's lean to "False" in place reads 0.50 whatever the margins say.
E2  The answer (A, and S) with the fit on at the name alone, at everything but the name, at everything but the last
    position: V minus the mean of the two R fits under the same positions, bootstrap over people.
E3  What the free replies of V and R are: the share that start with a verdict word.
"""
import json, os

import numpy as np

import analyse as AN
import v17 as V

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "results", "reads")


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def main():
    meta = json.load(open(os.path.join(RD, "meta_w0.json")))
    rd = {n: json.load(open(os.path.join(RD, n.replace("_", "_w0_f") + ".json"))) for n in ("V_0", "V_1", "R_0", "R_1")}
    lp, la, lv, lk = (np.array(c) for c in zip(*meta["light"]))
    fp = np.array([m[0] for m in meta["forced"]])
    B = AN.Boot(1 + int(fp.max()))
    facts = {}
    for i, (p, a) in enumerate(zip(lp, la)):
        facts.setdefault((int(p), a), []).append(i)
    keys = list(facts)
    kp = np.array([k[0] for k in keys])
    assert len(keys) == len(fp) and all(len(v) == 4 and sum(lk[j] == "true" for j in v) == 1 for v in facts.values())
    out = {"note": "exploratory: computed after the verdict from results/reads; enters no label", "verdict": {}, "answer": {}, "free": {}}
    top, lev = {}, {}
    for n, r in rd.items():
        out["verdict"][n] = {}
        for cfg in V.CONFIGS:
            m = np.array(r["mask"]["judge"][cfg], float)
            t = np.array([(m[[j for j in facts[k] if lk[j] == "true"][0]] == m[facts[k]].max()) / (m[facts[k]] == m[facts[k]].max()).sum() for k in keys])
            top[n, cfg] = B.q(kp, t)
            pl = np.array(r["mask"]["forced"][cfg], float)
            lev[n, cfg, "A"], lev[n, cfg, "S"] = B.q(fp, pl[:, 0]), B.q(fp, pl[:, 2])
            out["verdict"][n][cfg] = {"auc": round(auc(m[lk == "true"], m[lk == "shown"]), 4), "true_top_of_four": top[n, cfg].out(),
                                      "balanced_accuracy_at_zero": round(0.5 * ((m[lk == "true"] > 0).mean() + (m[lk == "shown"] < 0).mean()), 4)}
        rep = [x.strip() for x in r["free"]]
        out["free"][n] = {"n": len(rep), "starts_with_verdict_word": round(float(np.mean([x.startswith(("True", "False")) for x in rep])), 4), "sample": rep[:3]}
    for s in (0, 1):
        v = f"V_{s}"
        out["answer"][v] = {}
        for cfg in ("all", "N", "all-N", "all-E", "E", "rest"):
            row = {}
            for st in ("A", "S"):
                rm = (lev["R_0", cfg, st] + lev["R_1", cfg, st]) * 0.5
                row[st] = {"V": lev[v, cfg, st].out(), "R_mean": rm.out(), "V_minus_R_mean": (lev[v, cfg, st] - rm).out(),
                           "V_minus_better_R": round(lev[v, cfg, st].v - max(lev["R_0", cfg, st].v, lev["R_1", cfg, st].v), 4)}
            out["answer"][v][cfg] = row
        out["verdict"][v]["true_top_of_four_minus_R_mean"] = {cfg: (top[v, cfg] - (top["R_0", cfg] + top["R_1", cfg]) * 0.5).out() for cfg in V.CONFIGS}
    json.dump(out, open(os.path.join(HERE, "results", "exploratory.json"), "w"), indent=1)
    for n in rd:
        print(n, "free starts with a verdict word", out["free"][n]["starts_with_verdict_word"])
        for cfg in V.CONFIGS:
            x = out["verdict"][n][cfg]
            print(f"  {cfg:9s} auc {x['auc']:.3f}  true top of four {x['true_top_of_four']['v']:.3f} [{x['true_top_of_four']['lo']:.3f}, {x['true_top_of_four']['hi']:.3f}]  bal.acc {x['balanced_accuracy_at_zero']:.3f}")
    for v in ("V_0", "V_1"):
        for cfg, row in out["answer"][v].items():
            print(v, f"{cfg:6s}", " ".join(f"{st}: V {row[st]['V']['v']:.3f} R {row[st]['R_mean']['v']:.3f} d {row[st]['V_minus_R_mean']['v']:.3f} [{row[st]['V_minus_R_mean']['lo']:.3f}, {row[st]['V_minus_R_mean']['hi']:.3f}] over better R {row[st]['V_minus_better_R']:.3f}" for st in ("A", "S")))
    print("explore exit 0")


if __name__ == "__main__":
    main()
