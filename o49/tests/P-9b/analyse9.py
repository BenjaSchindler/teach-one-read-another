"""P-9b (W1): W4's analyse9.py of P-9 (copied at 3e9a099). Changed, and nothing else: --t takes several worlds (the 2B has
a value-loss fit in both); the two layer lines are the end of the first third and the next point of the grid (10 and
13 on the 4B, as P-9 wrote them; 8 and 10 on the 2B); the slope block is skipped when the size sweep was not read; the
keys "from_layer_10_on" are named "last_two_thirds"; a list beside, no label: the smallest k from which the fit at the
name reads under 3 points on every verdict fit.

P-9: the analysis of read9.py's files (and norm9.json). Every number of RESULT.md comes from results/<model>/analysis9.json.

  python analyse9.py --worlds 4,5 --t 4        (--t: the world that has the value-loss fit T17_0)

Bootstrap over the 64 people of a world (10,000 draws, V-17f's). A gain is V (or T) minus the world's R fit under the
same reading. Labels: PLAN.md sections 2 to 4.
"""
import argparse, json, os

import numpy as np

import b17 as B
from b17 import L

NB = 10000


class Q:
    def __init__(self, v, d):
        self.v, self.d = float(v), np.asarray(d, float)

    def __sub__(self, o):
        return Q(self.v - o.v, self.d - o.d)

    def __truediv__(self, o):
        with np.errstate(divide="ignore", invalid="ignore"):
            d = self.d / o.d
        return Q(self.v / o.v if o.v else float("nan"), np.where(np.isfinite(d), d, np.nan))

    def out(self):
        lo, hi = np.nanpercentile(self.d, [2.5, 97.5])
        return {"v": round(self.v, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


class Boot:
    def __init__(self, n, seed=17):
        self.n = n
        idx = np.random.default_rng(seed).integers(0, n, (NB, n))
        self.C = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)

    def q(self, person, values):
        person, values = np.asarray(person), np.asarray(values, float)
        num, den = np.bincount(person, weights=values, minlength=self.n), np.bincount(person, minlength=self.n).astype(float)
        return Q(num.sum() / den.sum(), (self.C @ num) / (self.C @ den))


def j4(meta, margins):
    """Per fact: credit for the true value having the largest verdict margin of the four stated (ties shared)."""
    by = {}
    for (p, a, v, kind), m in zip(meta["light"], margins):
        by.setdefault((p, a), []).append((kind == "true", m))
    person, val = [], []
    for (p, a), rows in by.items():
        best = max(m for _, m in rows)
        t = [m for is_true, m in rows if is_true]
        assert len(t) == 1 and len(rows) == 4
        person.append(p)
        val.append((t[0] == best) / sum(m == best for _, m in rows))
    return person, val


def rest_label(gains):
    return "NOTHING" if all(g < 0.03 for g in gains) else "SOMETHING" if any(g >= 0.05 for g in gains) else "MIXED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="4,5")
    ap.add_argument("--t", default="4")
    a = ap.parse_args()
    rdir = os.path.join(L.RES, "reads9")
    worlds = [int(w) for w in a.worlds.split(",")]
    tworlds = [int(w) for w in a.t.split(",")]
    res = {"worlds": worlds, "levels": {}, "gains": {}, "labels": {}, "layers": {}, "scales": {}, "verdict": {}, "vector": {}, "free": {}, "checks": {}, "norms": {}, "secs": {}}
    k50, slope, s_mean, ratios, donor_ok = {}, {}, {}, {}, {}
    for w in worlds:
        meta = json.load(open(os.path.join(rdir, f"meta_w{w}.json")))
        person = [x[0] for x in meta["forced"]]
        Bt = Boot(max(person) + 1)
        fits = {n: json.load(open(os.path.join(rdir, f"{n.replace('_', f'_w{w}_f')}.json"))) for n in ("V_0", "V_1", "R_0")}
        if w in tworlds:
            fits["T17_0"] = json.load(open(os.path.join(rdir, f"T17_w{w}_f0.json")))
        ks = meta["ks"]
        early = meta["thirds"][0][1]                            # the end of the first third: 10 (4B), 8 (2B)
        late = min(k for k in ks if k > early)                  # the next point of the grid: 13 (4B), 10 (2B)
        res["layer_lines"] = {"early": early, "late": late}
        A = {n: {c: Bt.q(person, v) for c, v in f["A"].items()} for n, f in fits.items()}
        Pq = {n: {c: Bt.q(person, v) for c, v in f["P"].items()} for n, f in fits.items()}
        for n, f in fits.items():
            key = f"w{w}:{n}"
            res["levels"][key] = {c: q.out() for c, q in A[n].items()}
            res["checks"][key] = f["patch_check"]
            res["norms"][key] = f["norms"]
            res["secs"][key] = f["secs"]
            res["vector"][key] = {"rank": f["rank"], "rank_per_attribute": f["rank_per_attribute"], "patched_levels": {c: q.out() for c, q in Pq[n].items()},
                                  "donor_value_level": round(float(np.mean(f["P_donor_value"]["donor-last"])), 4)}
            if "F" in f:
                res["free"][key] = {c: Bt.q(person, v).out() for c, v in f["F"].items()}
            if "J" in f:
                res["verdict"][key] = {}
                for c, m in f["J"].items():
                    pj, vj = j4(meta, m)
                    res["verdict"][key][c] = Boot(max(pj) + 1).q(pj, vj).out()
        for n in [x for x in fits if x != "R_0"]:
            key = f"w{w}:{n}"
            G = {c: A[n][c] - A["R_0"][c] for c in A[n] if c in A["R_0"]}
            res["gains"][key] = {c: q.out() for c, q in G.items()}
            full = G["N"].v
            first = {k: G[f"N@first{k}"].v for k in ks}
            reach = [k for k in ks if first[k] >= 0.5 * full]
            k50[key] = reach[0] if reach and full > 0 else None
            res["layers"][key] = {"gain_every_layer": round(full, 4), "first_k": {str(k): round(first[k], 4) for k in ks},
                                  "from_k": {str(k): round(G[f"N@from{k}"].v, 4) for k in ks if f"N@from{k}" in G},
                                  "thirds": [round(G[f"N@L{t}"].v, 4) for t in (1, 2, 3)], "last_two_thirds": G["N@L23"].out(), "k50": k50[key]}
            if n.startswith("V") and "N~x0.5" in G:
                g1 = G["N"].v
                sc = {str(c): round(G[f"N~x{c}"].v, 4) for c in meta["scales"]}
                lo, hi = sc["0.5"], sc["2.0"]
                slope[key] = "FLAT NEAR 1" if max(abs(lo - g1), abs(hi - g1)) <= 0.05 else "ON A SLOPE" if max(abs(lo - g1), abs(hi - g1)) >= 0.10 else "BETWEEN"
                res["scales"][key] = {"gain_at_the_name": dict(sc, **{"1": round(g1, 4)}), "gain_everything_but_the_name": dict({str(c): round(G[f"all-N~x{c}"].v, 4) for c in meta["scales"]}, **{"1": round(G["all-N"].v, 4)}),
                                      "gain_everywhere": dict({str(c): round(G[f"all~x{c}"].v, 4) for c in meta["scales"]}, **{"1": round(G["all"].v, 4)}),
                                      "R_level_at_the_name": dict({str(c): round(A["R_0"][f"N~x{c}"].v, 4) for c in meta["scales"]}, **{"1": round(A["R_0"]["N"].v, 4)}), "label": slope[key]}
            if n.startswith("V"):
                s_mean[key] = fits[n]["rank"][f"N1@L{meta['patch_layer']}"]["mean_share"]
                ref = A[n]["N@L1"] - A["R_0"]["N@L1"]
                PG = {c: Pq[n][c] - Pq["R_0"][c] for c in Pq[n]}
                ratios[key] = {c: (PG[c] / ref).out() for c in PG}
                res["vector"][key]["gain_of_the_reference (name, first third alone)"] = ref.out()
                res["vector"][key]["patched_gain_over_R"] = {c: q.out() for c, q in PG.items()}
                res["vector"][key]["share_of_the_reference"] = ratios[key]
                donor_ok[key] = bool(res["vector"][key]["donor_value_level"] > Pq[n]["donor-last"].v)
    vk = [k for k in res["gains"] if ":V_" in k]
    tk = [k for k in res["gains"] if ":T17" in k]
    lab = res["labels"]
    for name, cfg in (("a. everything but the name and the last position", "R"), ("b. the last position alone", "E"), ("c. the question's words but the name", "Q"),
                      ("c. the question's words after the name", "QPOST"), ("everything but the name (V-17f's reading 2)", "all-N")):
        lab[name] = {"label": rest_label([res["gains"][k][cfg]["v"] for k in vk]), "gains": {k: res["gains"][k][cfg]["v"] for k in vk}}
    kv, kt = [k50[k] for k in vk], [k50[k] for k in tk]
    early_v = all(k is not None and k <= early for k in kv)
    lab["layers"] = {"k50": {k: k50[k] for k in vk + tk},
                     "label": ("NOT EARLY" if sum(k is None or k >= late for k in kv) >= 2 else
                               "EARLY FOR BOTH" if early_v and kt and all(k is not None and k <= early for k in kt) else
                               "EARLIER FOR THE VERDICT FIT" if early_v and kt and all(k is None or k >= late for k in kt) else "MIXED"),
                     "T_last_two_thirds": {k: res["layers"][k]["last_two_thirds"] for k in tk}, "V_last_two_thirds": {k: res["layers"][k]["last_two_thirds"] for k in vk}}
    ends = [k for k in ks if str(k) in res["layers"][vk[0]]["from_k"] and all(res["layers"][x]["from_k"][str(j)] < 0.03 for x in vk for j in ks if j >= k and str(j) in res["layers"][x]["from_k"])]
    lab["layers"]["nothing_from_k_on (under 3 points on every verdict fit, and at every later k)"] = ends[0] if ends else None
    lab["layers"]["first_k_share_of_the_gain"] = {x: {k: round(res["layers"][x]["first_k"][k] / res["layers"][x]["gain_every_layer"], 4) for k in res["layers"][x]["first_k"]} for x in vk + tk if res["layers"][x]["gain_every_layer"] > 0}
    if slope:
        lab["slope"] = {"per_fit": slope, "label": "ON A SLOPE" if "ON A SLOPE" in slope.values() else "FLAT NEAR 1" if all(v == "FLAT NEAR 1" for v in slope.values()) else "BETWEEN"}
    lab["one_vector"] = {"mean_share": s_mean, "label": "ONE VECTOR" if all(v >= 0.80 for v in s_mean.values()) else "MANY" if all(v <= 0.50 for v in s_mean.values()) else "BETWEEN"}
    carried = all(ratios[k]["own-name"]["v"] >= 2 / 3 for k in vk)
    const = all(ratios[k]["mean-last"]["v"] >= 2 / 3 for k in vk)
    lab["adding_back"] = {"own-name": {k: ratios[k]["own-name"]["v"] for k in vk}, "own-last": {k: ratios[k]["own-last"]["v"] for k in vk}, "mean-last": {k: ratios[k]["mean-last"]["v"] for k in vk},
                          "donor_raises_the_donor_value": donor_ok,
                          "label": ("A CONSTANT VECTOR" if const else "PER PERSON" if carried and all(ratios[k]["mean-last"]["v"] <= 1 / 3 for k in vk) else
                                    "CARRIED BY THE VECTOR" if carried else "NOT CARRIED BY THE VECTOR AT THE NAME")}
    npath = os.path.join(L.RES, "norm9.json")
    if os.path.exists(npath):
        res["norm9"] = json.load(open(npath))
    led = json.load(open(B.LEDGER)) if os.path.exists(B.LEDGER) else []
    res["gpu_seconds"] = {"total": round(sum(x["secs"] for x in led), 1), "jobs": led}
    json.dump(res, open(os.path.join(L.RES, "analysis9.json"), "w"), indent=1)
    for k, v in lab.items():
        print(k, "|", v["label"], "|", {x: y for x, y in v.items() if x != "label"})
    print("analyse9 exit 0")


if __name__ == "__main__":
    main()
