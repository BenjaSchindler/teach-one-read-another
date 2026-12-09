"""P-5c (P-5b's check): the scored worlds against every earlier world (names), the values' tokens, the shape of the prompts. CPU, the tokenizer alone."""
import json, os, random

import lib as L, v17 as V, world as W, b17 as B

tok = L.load_tok()
names = [json.loads(l)["name"] for f in ("taught.jsonl", "pool.jsonl") for l in open(os.path.join(W.C08A, f))]
firsts, lasts = sorted({n.split(" ", 1)[0] for n in names}), sorted({n.split(" ", 1)[1] for n in names})


def old_world(stream, seed, n):
    rng, seen, out = random.Random(f"{stream}|world|{seed}"), set(), []
    while len(out) < n:
        name = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        if name in names or name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


old = set()
for s in list(range(0, 8)) + [96, 97, 98, 99]:
    old |= set(old_world("V-17", s, 160))
for s in (6, 7, 8, 98):
    old |= set(old_world("P-5", s, 64))
seen = {}
for w in (9, 10):
    V.set_world(w)
    ft = V.first_tokens(tok)
    P = V.people(w)
    nm = {p["name"] for p in P}
    vt = V.verdict_ids(tok)
    f1, f2 = V.rank_items(tok, P, w, ft, "forced"), V.rank_items(tok, P, w, ft, "new")
    q2 = B.free_items(tok, P, V.Q2)
    held = V.judge_items(tok, P, w, vt)
    cnt = {a: {n: sum(len(t) == n for t in ft[1][a]) for n in (1, 2, 3, 4) if any(len(t) == n for t in ft[1][a])} for a in V.BIG}
    words = {x for a in V.BIG for v in V.POOL[a] for x in v.split()}
    print("world", w, V.kind(w), "| values per attribute", V.K_VALUES, "| names shared with earlier worlds:", len(nm & old), "| name parts that are value words:",
          len({x for n in nm for x in n.split()} & words), "| value tokens", cnt, "| min gap name to end f1", min(len(it["ids"]) - 1 - max(it["N"]) for it in f1),
          "f2", min(len(it["ids"]) - 1 - max(it["N"]) for it in f2), "| statements to judge", len(held))
    print("  ", tok.decode(f1[0]["ids"])[-60:].replace("\n", "\\n"), "||", V.POOL[f1[0]["attr"]][f1[0]["true"]])
    seen[w] = nm
    print("  ", {a: V.POOL[a] for a in V.BIG})
print("worlds 9 and 10 share names:", len(seen[9] & seen[10]), "| rule:", V.WORDS2["rule"])
