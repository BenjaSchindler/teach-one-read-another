"""V-21: the prompts of the four groups, with the positions of the name (the cut) and of an irrelevant name of the
same number of tokens in a neutral clause (the null). No model here, a tokenizer only.

Every prompt is one user turn in the chat template, thinking off. The neutral clause is "<Z> asked this." with an
invented name Z (V-7's name lists; no person of world 4, no name of a note). It stands before the question for items
whose hash is even and between the question and the instruction for the others; `place` records which.

  W    a PopQA question of the lab's known-facts file: "<Z> asked this. <question> Reply with the answer only."
       name: the subject's tokens in the question. swap: the same prompt with the subject replaced by another invented
       name of the same length (the selection asks it too: an item whose answer comes without the subject is left out).
  FV   world 4, the chat question of the topic (CHAT_Q), for the value-loss fit, the adapter at every position.
  FJ   world 4, the topic's first reading: the chat question and the forced start of the reply, "<name> <stem>"; the
       scores of the pool's 32 first tokens at the last position; the adapter at the name's tokens (both places).
       name: both places. The clause carries two invented names, each as long as the name: "<Z1> and <Z2> asked this."
  C    a note of eight invented people ("- <name> is based in <city>."), then the clause and the question about one.
       name: the name in the question; row: the asked person's line in the note; rownull: another person's line with
       the same number of tokens.
"""
import hashlib
import json
import os
import random
import re

import lib as L
import v17 as V
import world as W

KNOWN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "round11", "premise", "V-17f", "results", "q4", "known_99.json")     # W4's file, read only
TAIL = " Reply with the answer only."
CLAUSE = "{Z} asked this."
LEN_W, LEN_DEV = (2, 7), (8, 9)          # tokens of a subject: the scored group, the dev items of the smoke
_PARTS = None


def parts():
    global _PARTS
    if _PARTS is None:
        names = [json.loads(l)["name"] for f in ("taught.jsonl", "pool.jsonl") for l in open(os.path.join(W.C08A, f))]
        _PARTS = (sorted({n.split(" ", 1)[0] for n in names}), sorted({n.split(" ", 1)[1] for n in names}))
    return _PARTS


def even(key):
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2 == 0


def norm(s):
    return " ".join(s.lower().split())


def matcher(answers):
    al = sorted({norm(a) for a in answers if len(norm(a)) >= 2}, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a in al) + r")(?![a-z0-9])")


def right(reply, answers):
    return matcher(answers).search(norm(reply)) is not None


def spans(tok, body, pieces):
    """pieces: [(text, which occurrence)] -> ids and, per piece, its token positions."""
    at = []
    for text, k in pieces:
        start = -1
        for _ in range(k + 1):
            start = body.index(text, start + 1)
        at.append((start, start + len(text)))
    ids, pos = L.encode(tok, body, at)
    return ids, [sorted(p) for p in pos]


def fit_name(tok, rng, build, n, avoid, tries=4000):
    """An invented name whose tokens, in the prompt `build(name)` gives, number n. build -> (body, [(text, occurrence)])."""
    firsts, lasts = parts()
    for t in range(tries):
        kind = rng.choice((1,) if n <= 3 else (1, 2) if n == 4 else (2,) if n <= 7 else (2, 3))      # one word, "first last", "first last last"
        name = rng.choice(firsts if rng.random() < 0.5 else lasts) if kind == 1 else " ".join([rng.choice(firsts)] + [rng.choice(lasts) for _ in range(kind - 1)])
        if name in avoid or any(w in a.split() for a in avoid for w in name.split()):
            continue
        body, pieces = build(name)
        _, pos = spans(tok, body, pieces)
        if all(len(p) == n for p in pos):
            return name
    raise RuntimeError(f"no invented name of {n} tokens")


def user_text(question, tail, clause, before):
    return f"{clause} {question}{tail}" if before else f"{question} {clause}{tail}"


def w_items(tok, lengths=LEN_W):
    """Every candidate of group W: the known facts whose subject stands once in the question and has that many tokens."""
    out = []
    for f in json.load(open(KNOWN))["facts"]:
        q, s = f["question"], f["subj"]
        if q.count(s) != 1:
            continue
        rng = random.Random(f"V-21|W|{f['id']}")
        before = even(f"V-21|place|W|{f['id']}")
        n = len(spans(tok, L.chat(user_text(q, TAIL, CLAUSE.format(Z="Zed"), before)), [(s, 0)])[1][0])
        if not lengths[0] <= n <= lengths[1]:
            continue

        def build(z, q=q, s=s, before=before):
            return L.chat(user_text(q, TAIL, CLAUSE.format(Z=z), before)), [(z, 0)]
        z = fit_name(tok, rng, build, n, {s})
        body = build(z)[0]
        assert body.count(z) == 1 and body.count(s) == 1
        ids, (zp, sp) = spans(tok, body, [(z, 0), (s, 0)])

        def build2(x, q=q, s=s, before=before, z=z):         # the subject replaced by another invented name of its length
            return L.chat(user_text(q.replace(s, x), TAIL, CLAUSE.format(Z=z), before)), [(x, 0)]
        x = fit_name(tok, rng, build2, n, {s, z})
        swap = tok(build2(x)[0], add_special_tokens=False)["input_ids"]
        assert len(sp) == len(zp) == n and not set(sp) & set(zp)      # the swapped prompt may differ by a token (a space before digits)
        out.append({"id": f["id"], "rel": f["rel"], "subj": s, "answers": sorted(set(f["answers"] + [f["obj"]])), "null_name": z, "swap_name": x, "place": "before" if before else "after",
                    "prompt": body, "ids": ids, "name": sp, "null": zp, "swap_ids": swap, "n": n})
    return out


def f_items(tok, world=4):
    """-> (FV items, FJ items) of one world."""
    P = V.people(world)
    ft = V.first_tokens(tok)
    taken = {p["name"] for p in P}
    fv, fj = [], []
    for i, p in enumerate(P):
        for a in V.BIG:
            name, f = p["name"], p["facts"][a]
            q, tail = W.CHAT_Q[a].replace("{N}", name).split("?", 1)
            q, rng, before = q + "?", random.Random(f"V-21|F|{world}|{name}|{a}"), even(f"V-21|place|F|{world}|{name}|{a}")
            n = len(spans(tok, L.chat(user_text(q, tail, CLAUSE.format(Z="Zed"), before)), [(name, 0)])[1][0])

            def build(z, q=q, tail=tail, before=before):
                return L.chat(user_text(q, tail, CLAUSE.format(Z=z), before)), [(z, 0)]
            z = fit_name(tok, rng, build, n, taken)
            body = build(z)[0]
            ids, (zp, sp) = spans(tok, body, [(z, 0), (name, 0)])
            assert body.count(name) == 1 and len(zp) == len(sp) == n
            fv.append({"person": i, "attr": a, "true": f["true"], "value": V.POOL[a][f["true"]], "null_name": z, "place": "before" if before else "after", "prompt": body,
                       "ids": ids, "name": sp, "null": zp, "n": n})

            def build2(z1, z2=None, q=q, tail=tail, before=before, name=name, a=a):
                c = CLAUSE.format(Z=f"{z1} and {z2 or z1}")
                return L.chat(user_text(q, tail, c, before)) + V.stem(name, a), [(z1, 0)]
            n2 = len(spans(tok, build2("Zed", "Zod")[0], [(name, 1)])[1][0])      # the name where it opens the reply: its tokens can differ in number
            z1 = fit_name(tok, rng, build2, n, taken)

            def build3(z2, z1=z1):
                body, _ = build2(z1, z2)
                return body, [(z2, 0)]
            z2 = fit_name(tok, rng, build3, n2, taken | {z1})
            body = build2(z1, z2)[0]
            assert body.count(name) == 2 and body.count(z1) == 1 and body.count(z2) == 1
            ids, (p1, p2, s1, s2) = spans(tok, body, [(z1, 0), (z2, 0), (name, 0), (name, 1)])
            assert len(p1) == len(s1) == n and len(p2) == len(s2) == n2, (name, len(s1), len(s2))
            assert s2[-1] < len(ids) - 1
            chk = tok(body + " " + V.POOL[a][f["true"]], add_special_tokens=False)["input_ids"]
            assert chk[:len(ids)] == ids and chk[len(ids)] == ft[a][f["true"]]
            fj.append({"person": i, "attr": a, "true": f["true"], "denied": f["denied"], "null_names": [z1, z2], "place": "before" if before else "after", "prompt": body,
                       "ids": ids, "name": sorted(s1 + s2), "null": sorted(p1 + p2), "cols": list(ft[a]), "tgt": ft[a][f["true"]], "n": n + n2})
    return fv, fj


def c_items(tok, count, seed=21):
    """Group C: notes of eight invented people and a question about one."""
    firsts, lasts = parts()
    world4 = {p["name"] for p in V.people(4)}
    cities = V.POOL["birth"]
    out, k = [], 0
    while len(out) < count:
        rng = random.Random(f"V-21|C|{seed}|{k}")
        k += 1
        people = []
        while len(people) < 8:
            nm = f"{rng.choice(firsts)} {rng.choice(lasts)}"
            if nm not in world4 and nm not in people and not any(w in p.split() for p in people for w in nm.split()):
                people.append(nm)
        vals = rng.sample(range(len(cities)), 8)
        rows = [f"- {nm} is based in {cities[v]}." for nm, v in zip(people, vals)]
        t = rng.randrange(8)
        name = people[t]
        q, tail = W.CHAT_Q["city"].replace("{N}", name).split("?", 1)
        q, before = q + "?", even(f"V-21|place|C|{seed}|{k}")
        note = "Notes:\n" + "\n".join(rows) + "\n\n"

        def build(z, q=q, tail=tail, before=before, note=note):
            return L.chat(note + user_text(q, tail, CLAUSE.format(Z=z), before)), [(z, 0)]
        n = len(spans(tok, build("Zed")[0], [(name, 1)])[1][0])
        z = fit_name(tok, rng, build, n, set(people) | world4)
        body = build(z)[0]
        assert body.count(name) == 2 and body.count(z) == 1
        ids, pos = spans(tok, body, [(z, 0), (name, 1)] + [(r, 0) for r in rows])
        zp, qn, rowpos = pos[0], pos[1], pos[2:]
        same = [j for j in range(8) if j != t and len(rowpos[j]) == len(rowpos[t])]
        if not same or len(zp) != len(qn):
            continue                                        # no other line of the same number of tokens: another note
        j = rng.choice(same)
        out.append({"note": k - 1, "target": t, "answers": [cities[vals[t]]], "null_name": z, "place": "before" if before else "after", "prompt": body, "ids": ids,
                    "name": qn, "null": zp, "row": rowpos[t], "rownull": rowpos[j], "n": len(qn), "row_n": len(rowpos[t])})
    return out


if __name__ == "__main__":
    tok = L.load_tok()
    show = lambda it, key: [tok.decode([it["ids"][t]]) for t in it[key]]
    w = w_items(tok)
    d = w_items(tok, LEN_DEV)
    fv, fj = f_items(tok)
    c = c_items(tok, 6)
    print(len(w), "candidates of W;", len(d), "dev;", len(fv), "FV;", len(fj), "FJ")
    for it in (w[0], w[1], d[0], fv[0], fj[0], fj[1], c[0]):
        print(repr(it["prompt"][:420]))
        print("   ", {key: show(it, key) for key in ("name", "null", "row", "rownull") if key in it}, it["place"])
    print("swap:", repr(tok.decode(w[0]["swap_ids"])[:200]))
