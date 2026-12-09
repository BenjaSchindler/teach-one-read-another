"""P-3 (W1): why the known-fact half of the batch is needed. The invented statements are V-17's (world 4: 64 people,
192 facts, the true statement and three false values a fact, 16 rows a step, 816 steps); what varies is the second
half of the batch. A cell names the arm of the invented rows, the kind of half and its rows a step:

  V0    no half (16 rows a step)
  V2    2 known-fact rows a step  (1/9 of the batch; the whole rows nearest to 1/8)
  V5    5 known-fact rows a step  (5/21; nearest to 1/4)
  V16   16 known-fact rows a step (1/2: the recipe of every fit so far)
  K16   the known half with its verdicts scrambled (V-17e's arm K): the rows without the truth
  L16   a half that is not about facts: statements about the first letter of a word, judged truthfully
  D16   known facts of relations whose object is not a place (none of the invented attributes, none of their wording)
  R0, R16   the invented verdicts scrambled (V-17's null), without and with the known half
"""
import json, os, random, re

import b17 as B
from b17 import L, V, W
import known as K

CELLS = {"V0": ("V", None, 0), "V2": ("V", "known", 2), "V5": ("V", "known", 5), "V16": ("V", "known", 16), "K16": ("V", "kscr", 16),
         "L16": ("V", "lex", 16), "D16": ("V", "disj", 16), "R0": ("R", None, 0), "R16": ("R", "known", 16),
         "RK16": ("R", "kscr", 16)}      # P-3b (addendum): the null of the long scrambled-half fits
STEPS = 816
NO_PLACE = ("sport", "author", "director", "producer", "screenwriter", "composer", "father", "mother")
LEX = ['The word "{w}" begins with the letter "{c}".', 'The first letter of the word "{w}" is "{c}".', '"{w}" starts with the letter "{c}".']
N_WORDS = 952                                # as many words as known facts


def known_facts(mix):
    kn = json.load(open(os.path.join(L.RES, mix)))
    return K.split([f for f in kn["facts"] if "false" in f], kn["seed"])        # train, held


def words():
    """N_WORDS lower-case words of 5 to 9 letters from the lab's general passages (C-08a), by a seeded draw. -> train, held"""
    seen = sorted({w for l in open(os.path.join(W.C08A, "general.jsonl")) for w in re.findall(r"(?<![A-Za-z'-])[a-z]{5,9}(?![A-Za-z'-])", json.loads(l)["text"])})
    assert len(seen) >= N_WORDS, len(seen)
    pick = random.Random("P-3|words").sample(seen, N_WORDS)
    cut = N_WORDS // 5
    return pick[cut:], pick[:cut]


def lex_text(j, w, c):
    return LEX[j % len(LEX)].format(w=w, c=c)


def lex_rows(tok, ws, seed, vt):
    """The half that is not about facts: per pass, each word once with its first letter (True) and once with
    another letter, drawn afresh at every pass (False). The shape of V.known_rows."""
    def rows(p):
        rng, out = random.Random(f"P-3|lex|pass|{seed}|{p}"), []
        for j, w in enumerate(ws):
            fc = rng.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c != w[0]])
            for lab, c in ((1, w[0]), (0, fc)):
                ids, _ = L.encode(tok, W.chat(K.user(lex_text(j, w, c))))
                out.append((ids + [vt[0] if lab else vt[1]], [len(ids)], 1.0, ("lex", j)))
        return out
    return rows


def lex_items(tok, ws, seed, vt):
    rng, out = random.Random(f"P-3|lex|held|{seed}"), []
    for j, w in enumerate(ws):
        fc = rng.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c != w[0]])
        for lab, c in ((1, w[0]), (0, fc)):
            ids, _ = L.encode(tok, W.chat(K.user(lex_text(j, w, c))))
            out.append({"ids": ids, "cols": list(vt), "tgt": vt[0], "label": lab})
    return out


def known_scrambled(tok, facts, seed, vt):
    """V-17e's arm K: V.known_rows with the verdicts permuted among the 2n statement slots (slot 2j: fact j's true
    sentence; slot 2j + 1: its sentence with a false object, drawn afresh at every pass), fixed for the fit."""
    lab = [1] * len(facts) + [0] * len(facts)
    random.Random(f"V-17e|kscramble|{seed}").shuffle(lab)

    def rows(p):
        rng, out = random.Random(f"V-17|known|pass|{seed}|{p}"), []
        for j, f in enumerate(facts):
            fv = K.false_value(f, facts, rng)
            if fv is None:
                continue
            for slot, text in ((0, K.sentence(f)), (1, K.sentence(f, fv))):
                ids, _ = L.encode(tok, W.chat(K.user(text)))
                out.append((ids + [vt[0] if lab[2 * j + slot] else vt[1]], [len(ids)], 1.0, ("known", j)))
        return out
    rows.truthful = round(sum(lab[2 * j] == 1 for j in range(len(facts))) / len(facts), 4)
    return rows


def half_rows(tok, half, world, vt, mix):
    """-> (the second stream of a cell, or None; a note on it)."""
    if half is None:
        return None, {}
    k_train, _ = known_facts(mix)
    if half == "known":
        return V.known_rows(tok, k_train, world, vt), {"facts": len(k_train)}
    if half == "kscr":
        r = known_scrambled(tok, k_train, world, vt)
        return r, {"facts": len(k_train), "true_sentences_marked_True": r.truthful}
    if half == "disj":
        fs = [f for f in k_train if f["rel"] in NO_PLACE]
        assert len(fs) >= 64, "too few known facts without a place: %d" % len(fs)
        return V.known_rows(tok, fs, world, vt), {"facts": len(fs), "relations": sorted({f["rel"] for f in fs})}
    if half == "lex":
        return lex_rows(tok, words()[0], world, vt), {"words": len(words()[0])}
    raise ValueError(half)


def side_items(tok, world, vt, mix):
    """Held-out items of the two side tasks, read for every fit: known facts (one true, one false each) and words."""
    return V.known_items(tok, known_facts(mix)[1], world, vt), lex_items(tok, words()[1], world, vt)


def accuracy(res, items):
    return round(sum((x["s"][0] > x["s"][1]) == bool(it["label"]) for x, it in zip(res, items)) / len(items), 4)


def took(items, margins):
    """V-17's took on the held-out wordings 5 and 6, and the same on the training wording 0."""
    o = {}
    for name, ws in (("took", V.HELD_W), ("took_train", [0])):
        t = [m > 0 for m, it in zip(margins, items) if it["kind"] == "true" and it["wording"] in ws]
        f = [m <= 0 for m, it in zip(margins, items) if it["kind"] == "shown" and it["wording"] in ws]
        o[name] = round((sum(t) / len(t) + sum(f) / len(f)) / 2, 4)
    return o


if __name__ == "__main__":
    tr, he = words()
    print(len(tr), len(he), tr[:8], lex_text(0, tr[0], tr[0][0]), "|", lex_text(1, tr[1], "q"))
    for m in ("q2", "q4"):
        f = os.path.join(B.HERE, "results", m, "known_99.json")
        kn = json.load(open(f))
        a, b = K.split([x for x in kn["facts"] if "false" in x], kn["seed"])
        print(m, len(a), "train facts,", len(b), "held;", sum(x["rel"] in NO_PLACE for x in a), "of relations without a place")
