"""P-4b: where does the late-confined judge hold the fact? Readings on saved adapters of Qwen/Qwen3.5-4B, no fit.
(V-17f's code as P-4 copied it; the adapters are read and never written.)

  python read4b.py --world W --fits L_V_0=<path>,L_V_1=<path>,L_R_0=<path>,U_V_0=<path>,U_V_1=<path>,U_R_0=<path>,bare

Family L: P-4's cell `rest-long` (the fit in layers 10 to 31 alone, 1,632 steps). Family U: V-17f's fits of the same
world (every layer, 816 steps), the reference. Per adapter:
  judge32   P-2's reading (W1's `judge_rows`, o49/tests/P-2/p2.py): per fact, the statement in the held-out wording 5
            with each of the 32 pool values, the fit at every position; the True-minus-False margin.
  J         the same margin on the four stated statements of each fact (wording 5; V-17f's `light` items), the fit on
            at the positions of CFG and, in three rows, in some layers alone.
The bare model: judge32 and J with no fit. Everything is stored per statement; analyse4b.py makes the numbers.

The positions of a statement's prompt, in order: PRE (before the name), N (the name), MID (between the name and the
value), VAL (the value's tokens), POST (after the value, without the last position), E (the last position).
"""
import argparse, json, os, time

import numpy as np
import torch

import b17 as B
from b17 import L, V

J_WORDING = 5                                   # P-2's: the held-out wording of the judge's 32 statements
NL = L.N_LAYERS
EVERY = ["PRE", "N", "MID", "VAL", "POST", "E"]


def but(*off):
    return [s for s in EVERY if s not in off]


# name -> (sets, layers); sets None: every position; layers None: every layer
CFG = {"all": (None, None), "N": (["N"], None), "all-N": (but("N"), None), "all-SPAN": (["N", "E", "R-SPAN"], None),
       "VAL": (["VAL"], None), "all-VAL": (but("VAL"), None), "E": (["E"], None), "all-E": (but("E"), None),
       "POST": (["POST"], None), "all-POST": (but("POST"), None), "AFTER": (["POST", "E"], None), "all-AFTER": (but("POST", "E"), None),
       "N+VAL": (["N", "VAL"], None), "all-N-VAL": (but("N", "VAL"), None),
       "all@L2": (None, L.THIRDS[1]), "all@L3": (None, L.THIRDS[2]), "all@L23": (None, (L.THIRDS[1][0], NL))}


def facts_of(P):
    return [(i, a) for i, p in enumerate(P) for a in p["facts"]]


def judge_rows(tok, P, vt):
    """W1's (P-2): per fact, the statement in wording J_WORDING with each of the 32 pool values."""
    rows = []
    for i, a in facts_of(P):
        for v in range(len(V.POOL[a])):
            ids, _, _ = V.statement_item(tok, P[i]["name"], a, J_WORDING, v)
            rows.append({"ids": ids, "cols": list(vt), "tgt": vt[0]})
    return rows


def more_sets(light):
    """Adds PRE, MID, POST to each stated statement; with N, VAL and E they cover every position once."""
    for it in light:
        n, v, e = it["N"], it["VAL"], it["E"][0]
        assert n == list(range(n[0], n[-1] + 1)) and v == list(range(v[0], v[-1] + 1)) and n[-1] < v[0] and v[-1] < e
        it["PRE"], it["MID"], it["POST"] = list(range(0, n[0])), list(range(n[-1] + 1, v[0])), list(range(v[-1] + 1, e))
        assert sorted(t for s in EVERY for t in it[s]) == list(range(len(it["ids"]))) and it["PRE"] and it["POST"]
        assert sorted(it["PRE"] + it["MID"] + it["VAL"] + it["POST"]) == it["R"]          # V-17f's R holds the value's tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", required=True)
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads4b")
    os.makedirs(rdir, exist_ok=True)
    fits = [(x.split("=")[0], x.split("=")[1] if "=" in x else None) for x in a.fits.split(",")]
    for name, path in fits:
        assert name == "bare" or (name[0] in "LU" and name[2] in "VR" and os.path.exists(path)), (name, path)
        assert not os.path.exists(os.path.join(rdir, name + ".json")), "this reading exists: " + name
    json.dump({"at": time.strftime("%H:%M:%S")}, open(os.path.join(rdir, "probe.json"), "w"))       # the folder takes a write before any card time
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    P = V.people(a.world)
    light = V.judge_items(tok, P, a.world, vt, light=True)
    more_sets(light)
    jrows = judge_rows(tok, P, vt)
    facts = facts_of(P)
    assert len(jrows) == 32 * len(facts) and all(len(V.POOL[at]) == 32 for _, at in facts)
    it0 = light[0]
    meta = {"facts": [[i, at, P[i]["facts"][at]["true"], P[i]["facts"][at]["denied"]] for i, at in facts],
            "light": [[it["person"], it["attr"], it["value"], it["kind"]] for it in light], "cfg": {c: [s, list(l) if l else None] for c, (s, l) in CFG.items()},
            "thirds": L.THIRDS, "wording": J_WORDING, "fits": dict(fits),
            "sample": {"prompt": tok.decode(it0["ids"]), **{s: [tok.decode([it0["ids"][t]]) for t in it0[s]] for s in EVERY + ["SPAN"]}},
            "tokens_per_set": {s: round(float(np.mean([len(it[s]) for it in light])), 2) for s in EVERY + ["SPAN"]}}
    json.dump(meta, open(os.path.join(rdir, f"meta_w{a.world}.json"), "w"))
    print("sets", meta["tokens_per_set"], "| sample", meta["sample"], flush=True)

    def margins(items, adapter, sets, layers=None):
        return [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, items, adapter, sets, layers=layers)]

    for name, path in fits:
        t1 = time.time()
        res = {"name": name, "path": path, "secs": {}}
        if name == "bare":
            res["judge32"] = margins(jrows, None, [])
            res["J"] = {"none": margins(light, None, [])}
        else:
            adapter = L.load_adapter(shapes, path)
            res["norms"] = L.weight_norms(adapter)
            res["largest_B_in_first_third"] = max(float(adapter.B[k].abs().max()) for k in adapter.B if int(k.split("_", 1)[0]) < L.THIRDS[0][1])
            if name[0] == "L":                             # the confined fit has no update in the first third: it is read with no layer limit
                assert res["largest_B_in_first_third"] == 0.0 and res["norms"][1] == 0.0, (name, res["norms"])
            res["secs"]["load"] = round(time.time() - t1, 1)
            t2 = time.time()
            res["judge32"] = margins(jrows, adapter, None)
            res["secs"]["judge32"] = round(time.time() - t2, 1)
            t2 = time.time()
            res["J"] = {cfg: margins(light, adapter, sets, layers) for cfg, (sets, layers) in CFG.items()}
            res["secs"]["J"] = round(time.time() - t2, 1)
            del adapter
            if not L.TINY:
                torch.cuda.empty_cache()
        res["judge32"] = [res["judge32"][32 * j:32 * j + 32] for j in range(len(facts))]
        res["secs"]["all"] = round(time.time() - t1, 1)
        json.dump(res, open(os.path.join(rdir, name + ".json"), "w"))
        print(name, res["secs"], "norms", res.get("norms"), flush=True)          # no score is printed: the numbers come from analyse4b.py
    if not L.TINY:
        L.ledger(B.LEDGER, f"read4b:w{a.world}:" + ",".join(n for n, _ in fits), time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read4b exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
