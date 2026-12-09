"""V-24c: the training names of the maps, three times V-24's (CPU; V17_MODEL=q2, the tokenizer alone).     python sets3.py

  invented  every name of worlds 100 to 171 that is in no test world (V-24: worlds 100 to 123, the first N0 names here);
  popqa     V-24's 1,500 training subjects and 3,000 more, a seeded draw among the subjects outside V-24's held-out
            set H and outside V-24's training subjects (one question per subject: its first).
Both in two disjoint halves that extend V-24's halves.                                       -> results/sets3.json
"""
import json, os, random

import x24 as X


def main():
    out_fn = X.res("sets3.json")
    assert not os.path.exists(out_fn), "the sets exist"
    X.probe(os.path.dirname(out_fn))
    sets = X.load("sets.json")
    ids, half0 = sets["ids"], sets["half"]
    cand = {f["id"]: f for f in X.K.candidates()}
    subj = [cand[i]["subj"] for i in ids]
    names, n0 = X.train_names()
    assert n0 == len(half0[0]["inv"]) + len(half0[1]["inv"]) and sorted(half0[0]["inv"] + half0[1]["inv"]) == list(range(n0))
    new = list(range(n0, len(names)))
    random.Random("V-24c|half|invented").shuffle(new)
    hs = {subj[j] for j in sets["H"]}
    old = {subj[j] for h in half0 for j in h["pq"]}
    assert not (hs & old)
    first = {}
    for j, s in enumerate(subj):
        if s not in hs and s not in old:
            first.setdefault(s, j)
    more = sorted(random.Random("V-24c|train|popqa").sample(sorted(first), min(X.N_POPQA_MORE, len(first))))
    random.Random("V-24c|half|popqa").shuffle(more)
    half = [{"inv": sorted(half0[h]["inv"] + new[h::2]), "pq": sorted(half0[h]["pq"] + [first[s] for s in more[h::2]])} for h in (0, 1)]
    assert not (set(half[0]["inv"]) & set(half[1]["inv"])) and not ({subj[j] for j in half[0]["pq"]} & {subj[j] for j in half[1]["pq"]})
    assert not ({subj[j] for h in half for j in h["pq"]} & hs)
    json.dump({"names": names, "n0": n0, "half": half, "half_v24": half0, "ids": ids}, open(out_fn, "w"))
    print("names", len(names), "of which V-24's", n0, "| halves:", [{k: len(v) for k, v in h.items()} for h in half], "| V-24's:", [{k: len(v) for k, v in h.items()} for h in half0], flush=True)
    print("sets3 exit 0", flush=True)


if __name__ == "__main__":
    main()
