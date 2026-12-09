"""P-5b: which name of world 10 also appears in an earlier world. CPU, no model."""
import json, os, random
import v17 as V, world as W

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


V.set_world(10)
nm = {p["name"] for p in V.people(10)}
for stream, seeds, n in (("V-17", list(range(0, 8)) + [96, 97, 98, 99], 160), ("P-5", (6, 98), 64)):
    for s in seeds:
        both = nm & set(old_world(stream, s, n))
        if both:
            print(stream, "world", s, sorted(both))
