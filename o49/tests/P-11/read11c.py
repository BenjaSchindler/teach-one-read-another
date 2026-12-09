"""P-11 addendum 3 (added after arm b's result): where is the city of work held? One process, the arm-b adapters.

    python read11c.py --world 11 --fits Vb_0,Vb_1 --tag long_

The fit acts at one group of positions, the base model elsewhere:
  VAL   the value's tokens (the statements only: the forced answer start has no value in it)
  REL   the relation's words: in a statement, the sentence's tokens with a letter outside the name and the value; at
        the forced start, the question's and the stem's tokens with a letter outside the name and the last position
  E     the last position
  notN  every position but the name's;   all  every position
Readings: `forced` (192 items x 32 first-token scores, as read11.py) under REL, E, notN, all; `judge` (the same 768
statements as read11.py: true, crossed, never-shown per city fact and held-out wording) under VAL, REL, E, all.
Writes results/<model>/reads/<tag>place_<fit>.json and <tag>place_meta_w<world>.json (the positions, decoded, of a
few items). The name alone and everywhere-but-the-name verdicts are in the `where` files already.
"""
import argparse
import json
import os
import random
import re
import time

import torch

import b17 as B
from b17 import L, V

W = V.W
LETTER = re.compile(r"[A-Za-z]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads")
    os.makedirs(rdir, exist_ok=True)
    open(os.path.join(rdir, ".probe"), "w").close()
    os.remove(os.path.join(rdir, ".probe"))
    names, paths = a.fits.split(","), {}
    for name in names:
        fn = name.replace("_", f"_w{a.world}_f")
        out = os.path.join(rdir, f"{a.tag}place_{fn}.json")
        assert not os.path.exists(out), "this reading exists: " + out
        src = os.path.join(L.RES, "adapters", f"{a.tag}{fn}.safetensors")
        assert os.path.exists(src), src
        paths[name] = (out, src)
    tok = L.load_tok()
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P = V.people(a.world, variant="a")
    word = lambda ids, ts: [t for t in ts if LETTER.search(tok.decode([ids[t]]))]

    forced = V.rank_items(tok, P, a.world, ft)              # the same prompts as read11.py
    k = 0
    for i, p in enumerate(P):
        for at in p["facts"]:
            it, name = forced[k], p["name"]
            k += 1
            assert it["person"] == i and it["attr"] == at
            ask = W.CHAT_Q[at].replace("{N}", name)
            q = W.chat(ask)
            text = q + V.stem(name, at)
            ids, (qs, ss) = L.encode(tok, text, [(q.index(ask), q.index(ask) + len(ask)), (len(q), len(text))])
            assert ids == it["ids"]
            it["REL"] = word(ids, [t for t in sorted(set(qs) | set(ss)) if t not in it["N"] and t not in it["E"]])
            it["notN"] = it["R"] + it["E"]
            assert it["REL"] and set(it["REL"]) <= set(it["R"]) and sorted(it["N"] + it["notN"]) == list(range(len(ids)))

    jset = []                                               # built as in read11.py (same keys, so the same never-shown city)
    for i, p in enumerate(P):
        for at in V.CITY:
            f = p["facts"][at]
            rest = [v for v in range(32) if v not in (f["true"], f["other"]) and v not in f["denied_a"]]
            un = random.Random(f"P-11|judge|{a.world}|{p['name']}|{at}").choice(rest)
            for w in V.HELD_W:
                for value, kind in ((f["true"], "true"), (f["other"], "crossed"), (un, "unshown")):
                    ids, npos, vpos = V.statement_item(tok, p["name"], at, w, value)
                    sets = V._sets(ids, npos, random.Random(f"P-11|span|{a.world}|{p['name']}|{at}|{value}|{w}"), vpos)
                    s = W.TEMPLATES[at][w].replace("{P}", p["name"]).replace("{v}", V.POOL[at][value])
                    body = W.chat("Statement: " + s + " True or false?")
                    chk, (sent,) = L.encode(tok, body, [(body.index(s), body.index(s) + len(s))])
                    assert chk == ids
                    rel = word(ids, [t for t in sent if t not in npos and t not in vpos and t != len(ids) - 1])
                    assert rel and sets["VAL"] and set(rel) <= set(sets["R"]) and set(sets["VAL"]) <= set(sets["R"])
                    jset.append(dict(sets, REL=rel, ids=ids, person=i, attr=at, value=value, kind=kind, wording=w, cols=list(vt), tgt=vt[0]))

    show = lambda it, key: [tok.decode([it["ids"][t]]) for t in it[key]]
    meta = {"judge": [[it["person"], it["attr"], it["value"], it["kind"], it["wording"]] for it in jset],
            "forced": [[it["person"], it["attr"]] for it in forced],
            "sample": {"forced": [{"text": tok.decode(it["ids"]), "N": show(it, "N"), "REL": show(it, "REL"), "E": show(it, "E")} for it in forced[:2]],
                       "judge": [{"text": tok.decode(it["ids"]), "N": show(it, "N"), "VAL": show(it, "VAL"), "REL": show(it, "REL"), "E": show(it, "E")} for it in (jset[0], jset[1], jset[9])]},
            "tokens_per_item": {"forced_REL": round(sum(len(it["REL"]) for it in forced) / len(forced), 2), "judge_REL": round(sum(len(it["REL"]) for it in jset) / len(jset), 2),
                                "judge_VAL": round(sum(len(it["VAL"]) for it in jset) / len(jset), 2), "judge_N": round(sum(len(it["N"]) for it in jset) / len(jset), 2)}}
    json.dump(meta, open(os.path.join(rdir, f"{a.tag}place_meta_w{a.world}.json"), "w"))
    print(json.dumps(meta["sample"]["judge"][1])[:600], flush=True)
    print(json.dumps(meta["sample"]["forced"][1])[:600], meta["tokens_per_item"], flush=True)

    model = L.load_model()
    slot, shapes = L.wrap(model)
    if not L.TINY:
        torch.cuda.reset_peak_memory_stats()
    margins = lambda adapter, sets: [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, jset, adapter, sets)]
    scores = lambda adapter, sets: [x["s"] for x in V.read(model, slot, forced, adapter, sets)]
    for name in names:
        t1 = time.time()
        out, src = paths[name]
        adapter = L.load_adapter(shapes, src)
        res = {"name": name, "world": a.world, "variant": name[1],
               "forced": {"REL": scores(adapter, ["REL"]), "E": scores(adapter, ["E"]), "notN": scores(adapter, ["notN"]), "all": scores(adapter, None)},
               "judge": {"VAL": margins(adapter, ["VAL"]), "REL": margins(adapter, ["REL"]), "E": margins(adapter, ["E"]), "all": margins(adapter, None)}}
        del adapter
        res["secs"] = round(time.time() - t1, 1)
        json.dump(res, open(out, "w"))
        print(name, res["secs"], "s", flush=True)
        if not L.TINY:
            torch.cuda.empty_cache()
    if not L.TINY:
        L.ledger(B.LEDGER, f"read:{a.tag}place:w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
