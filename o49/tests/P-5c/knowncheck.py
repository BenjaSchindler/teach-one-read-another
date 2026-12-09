"""P-5c: which names the bare model knows. One process, inference only, no adapter. -> <RES>/known_check.json

Per value, two readings of the bare model (thinking off):
  yes   the score of "Yes" minus the score of "No" at the reply start to the question of QUESTION for its attribute;
  done  (two-word names) the greedy reply to COMPLETE with the value's first word starts with the whole name.
Read for: the candidates of cands.json (known2, new1), the 32 values per attribute of V-17f's worlds (world.py) and
the values of P-5b's cell i (world 7). The plan's rule of admission is applied by admit.py, not here.
"""
import json, os, time

import torch

import b17 as B
from b17 import L, V, W

QUESTION = {"birth": 'Is there a real city or town called "{v}"? Answer Yes or No.',
            "major": 'Is "{v}" an established academic field of study? Answer Yes or No.',
            "employer": 'Is there a real company called "{v}"? Answer Yes or No.'}
COMPLETE = {"birth": 'Complete the name of the city or town that begins with "{f}". Reply with the full name only.',
            "major": 'Complete the name of the field of study that begins with "{f}". Reply with the full name only.',
            "employer": 'Complete the name of the company that begins with "{f}". Reply with the full name only.'}


def main():
    t0 = time.time()
    tok = L.load_tok()
    yn = [tok.encode(x, add_special_tokens=False) for x in ("Yes", "No")]
    assert all(len(x) == 1 for x in yn)
    cols = [yn[0][0], yn[1][0]]
    C = json.load(open(os.path.join(B.HERE, "cands.json")))
    sets = {"known2": {a: [x["v"] for x in C["known2"][a]] for a in V.BIG},
            "new1": {a: [x["v"] for x in C["new1"][a] if len(x["toks"]) in (2, 3)] for a in V.BIG},
            "v17f": {a: list(W.VALUES[a][:32]) for a in V.BIG}}
    V.set_world(7)
    sets["cell_i"] = {a: list(V.POOL[a]) for a in V.BIG}
    if L.TINY:
        sets = {k: {a: v[:6] for a, v in d.items()} for k, d in sets.items()}
    rows = [(k, a, v) for k, d in sets.items() for a in V.BIG for v in d[a]]
    model = L.load_model()
    slot, _ = L.wrap(model)
    items = []
    for k, a, v in rows:
        ids, _ = L.encode(tok, W.chat(QUESTION[a].replace("{v}", v)))
        items.append({"ids": ids, "cols": cols, "tgt": cols[0]})
    yes = [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, items, None, [])]
    two = [i for i, (k, a, v) in enumerate(rows) if len(v.split()) == 2]
    replies = V.generate(model, slot, None, tok, [W.chat(COMPLETE[rows[i][1]].replace("{f}", rows[i][2].split()[0])) for i in two], max_new=8)
    done = dict(zip(two, replies))
    out = {"question": QUESTION, "complete": COMPLETE, "tokens": {"yes": cols[0], "no": cols[1]}, "sample": tok.decode(items[0]["ids"]), "rows": []}
    for i, (k, a, v) in enumerate(rows):
        r = {"set": k, "attr": a, "v": v, "yes": yes[i]}
        if i in done:
            rep = done[i].strip().strip('"').strip()
            r["reply"], r["done"] = done[i], int(rep.lower().startswith(v.lower()))
        out["rows"].append(r)
    os.makedirs(L.RES, exist_ok=True)
    json.dump(out, open(os.path.join(L.RES, "known_check.json"), "w"), indent=0)
    for k in sets:
        for a in V.BIG:
            rr = [r for r in out["rows"] if r["set"] == k and r["attr"] == a]
            print(k, a, len(rr), "| yes > 0:", sum(r["yes"] > 0 for r in rr), "| done:", sum(r.get("done", 0) for r in rr), "| both:", sum(r["yes"] > 0 and r.get("done", 0) for r in rr), flush=True)
    if not L.TINY:
        L.ledger(B.LEDGER, "knowncheck", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"knowncheck exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
