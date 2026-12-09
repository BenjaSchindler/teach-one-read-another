"""Writes transfer_data.json, the data file that reproduce_transfer.py reads. NOT standalone: it uses the lab's own
modules of round13/premise/V-24 (the world generator, the question sets), once, on the CPU; its output is committed.

    cd round13/premise/V-24 && CUDA_VISIBLE_DEVICES= V17_MODEL=q2 python ../../../o49/reproduce/make_transfer_data.py

The file holds: the 64 names of world 4 and their 192 facts; and the texts on which the lab fitted its two maps (the
invented names of other worlds in the same kind of prompt, and general-knowledge questions with their subject),
each with the character spans of the name and the half it belongs to. Before writing, it checks that the standalone
script's own code turns these texts into the lab's token ids, name positions and value tokens.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd())
sys.path.insert(1, HERE)
import x24 as X
from x24 import L, V, W
import reproduce_transfer as R

tok = L.load_tok()
P, forced, free = X.world_items(tok, 4)
people = [p["name"] for p in P]
facts = [[it["person"], it["attr"], it["true"]] for it in forced]
items = R.build_prompts(tok, people, facts)
for it, f in zip(items, forced):
    assert it["ids"] == f["ids"] and it["name_pos"] == f["N"] and it["value_tokens"] == f["cols"] and it["shape"] == (len(f["N1"]), len(f["N2"]))

pq, tr = X.popqa(tok), X.train_items(tok)
half = json.load(open(X.res("sets.json")))["half"]
texts = []
for h in (0, 1):
    for i in half[h]["inv"]:
        name, a = tr[i]["name"], tr[i]["attr"]
        q = W.chat(W.CHAT_Q[a].replace("{N}", name))
        text = q + V.stem(name, a)
        spans = [[q.index(name), q.index(name) + len(name)], [len(q), len(q) + len(name)]]
        ids, pos = R.encode(tok, text, spans)
        assert ids == tr[i]["ids"] and pos[0] + pos[1] == tr[i]["N"]
        texts.append({"text": text, "spans": spans, "half": h, "kind": "invented name"})
    for j in half[h]["pq"]:
        f = pq[j]
        at = f["prompt"].index(f["subj"])
        spans = [[at, at + len(f["subj"])]]
        ids, pos = R.encode(tok, f["prompt"], spans)
        assert ids == f["ids"] and pos[0] == f["S"]
        texts.append({"text": f["prompt"], "spans": spans, "half": h, "kind": "question"})
world = set(people)
assert not any(t["kind"] == "invented name" and t["text"][s[0]:s[1]] in world for t in texts for s in t["spans"])
out = {"note": "written by make_transfer_data.py from the lab's world generator and question sets; see the README",
       "people": people, "facts": facts, "map_texts": texts}
json.dump(out, open(os.path.join(HERE, "transfer_data.json"), "w"), ensure_ascii=False)
print(len(people), "people,", len(facts), "facts,", len(texts), "texts for the maps:",
      {(h, k): sum(t["half"] == h and t["kind"] == k for t in texts) for h in (0, 1) for k in ("invented name", "question")})
