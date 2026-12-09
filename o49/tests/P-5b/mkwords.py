"""P-5: keep the words of `words.py` that the tokenizer reads as wanted; write `words.json`. CPU, the tokenizer alone.

  python mkwords.py

First word: one token after a space (where a statement or a forced answer start puts it), distinct over every first
word of every attribute. (At the very start of a reply, with no space before it, the tokenizer cuts most of these
words in pieces, "C" + "edar": no rank is read there.) Second word: one or two tokens after a space. A value is then two or three tokens. Words that stand in two lists, or that are a part
of a person's name in the lab's name lists, are dropped. At least 64 of each list must be left.
"""
import json, os

import lib as L
import world as W
import words as X

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    tok = L.load_tok()
    names = [json.loads(l)["name"] for f in ("taught.jsonl", "pool.jsonl") for l in open(os.path.join(W.C08A, f))]
    parts = {w for n in names for w in n.split()}
    every = [w for d in (X.FIRST, X.SECOND) for a in d for w in d[a]]
    twice = {w for w in every if every.count(w) > 1}
    n1 = len(tok("She was in", add_special_tokens=False)["input_ids"])
    out, seen_sp, log = {"first": {}, "second": {}}, set(), {}
    for a in X.FIRST:
        kept = []
        for w in X.FIRST[a]:
            sp = tok("She was in " + w, add_special_tokens=False)["input_ids"][n1:]
            if len(sp) == 1 and sp[0] not in seen_sp and w not in twice and w not in parts:
                seen_sp.add(sp[0])
                kept.append(w)
        out["first"][a] = kept
        log[a + " first"] = [len(X.FIRST[a]), len(kept), [w for w in X.FIRST[a] if w not in kept]]
    for a in X.SECOND:
        kept = []
        for w in X.SECOND[a]:
            sp = tok("She was in Cedar " + w, add_special_tokens=False)["input_ids"]
            n = len(sp) - len(tok("She was in Cedar", add_special_tokens=False)["input_ids"])
            if n in (1, 2) and w not in twice and w not in parts:
                kept.append(w)
        out["second"][a] = kept
        log[a + " second"] = [len(X.SECOND[a]), len(kept), [w for w in X.SECOND[a] if w not in kept]]
    for k, (n, m, dropped) in log.items():
        print(f"{k}: {m} of {n} kept; dropped: {' '.join(dropped)}")
        assert m >= 64, k
    out["tokenizer"] = L.REPO
    json.dump(out, open(os.path.join(HERE, "words.json"), "w"), indent=1)
    print("mkwords exit 0")


if __name__ == "__main__":
    main()
