"""P-5c: the plan's rule of admission (section 3) applied to the candidates. -> words2.json
  python admit.py            with the bare model's readings of <RES>/known_check.json
  python admit.py --nomodel  the tokenizer's part of the rule alone (the CPU code test; never a scored world)
Also written: the tokens per value of every corner and the known-name readings per corner."""
import argparse, json, os

import lib as L
import world as W

HERE = os.path.dirname(os.path.abspath(__file__))
BIG = ["birth", "major", "employer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nomodel", action="store_true")
    a = ap.parse_args()
    tok = L.load_tok()
    pre = len(tok.encode("She comes from", add_special_tokens=False))
    toks = lambda v: tok.encode("She comes from " + v + ".", add_special_tokens=False)[pre:-1]
    C = json.load(open(os.path.join(HERE, "cands.json")))
    K = {}
    if not a.nomodel:
        kc = json.load(open(os.path.join(L.RES, "known_check.json")))
        K = {(r["set"], r["attr"], r["v"]): r for r in kc["rows"]}
    out = {"rule": "tokenizer only (code test)" if a.nomodel else "plan section 3", "known2": {}, "new1": {}, "tokens": {}, "asked": {}}
    for kind in ("known2", "new1"):
        seen, keep, n = set(), {at: [] for at in BIG}, max(len(C[kind][at]) for at in BIG)
        for i in range(n):                                  # the three lists are walked in turn, so no attribute takes the first tokens of another
            for at in BIG:
                if i >= len(C[kind][at]):
                    continue
                x = C[kind][at][i]
                if len(x["toks"]) not in (2, 3) or x["toks"][0] in seen:
                    continue
                if not a.nomodel:
                    r = K[(kind, at, x["v"])]
                    if (kind == "known2" and not (r["yes"] > 0 and r.get("done"))) or (kind == "new1" and not r["yes"] < 0):
                        continue
                seen.add(x["toks"][0])
                keep[at].append(x["v"])
        for at in BIG:
            out[kind][at] = keep[at]
            out["tokens"].setdefault(kind, {})[at] = {v: len(toks(v)) for v in keep[at]}
            print(kind, at, "candidates", len(C[kind][at]), "kept", len(keep[at]), {n: sum(t == n for t in out["tokens"][kind][at].values()) for n in (2, 3)}, keep[at][:8])
    out["tokens"]["v17f"] = {at: {v: len(toks(v)) for v in W.VALUES[at][:32]} for at in BIG}
    W1 = json.load(open(os.path.join(HERE, "words1.json")))
    out["tokens"]["cell_ii_lists"] = {at: {v: len(toks(v)) for v in W1["one"][at]} for at in BIG}
    for s in ("known2", "new1", "v17f", "cell_i"):
        for at in BIG:
            rr = [r for (k, x, v), r in K.items() if k == s and x == at]
            if rr:
                out["asked"].setdefault(s, {})[at] = {"n": len(rr), "yes": sum(r["yes"] > 0 for r in rr), "done": sum(r.get("done", 0) for r in rr) if "done" in rr[0] else None,
                                                     "both": sum(r["yes"] > 0 and r.get("done", 0) for r in rr) if "done" in rr[0] else None,
                                                     "mean_yes_margin": round(sum(r["yes"] for r in rr) / len(rr), 3)}
                print("asked", s, at, out["asked"][s][at])
    assert a.nomodel or all(len(out[k][at]) >= 32 for k in ("known2", "new1") for at in BIG), "an attribute has fewer than 32 admitted names"
    json.dump(out, open(os.path.join(HERE, "words2.json"), "w"), indent=0)
    print("admit exit 0:", out["rule"])


if __name__ == "__main__":
    main()
