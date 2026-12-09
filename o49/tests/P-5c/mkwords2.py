"""P-5c: the candidates of cands.py through the tokenizer and the word list (CPU, no model). -> cands.json
known2: kept if the first word is one token after a space and the whole name is two or three tokens.
new1: kept if it is in neither system word list (any case) and takes one, two or three tokens after a space."""
import json, os

import cands as C
import lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
tok = L.load_tok()
words = set()
for f in ("american-english", "british-english"):
    words |= {w.strip().lower() for w in open("/usr/share/dict/" + f, encoding="utf-8", errors="ignore")}


def toks(v):
    return tok.encode("She comes from " + v + ".", add_special_tokens=False)[len(tok.encode("She comes from", add_special_tokens=False)):-1]


out = {"known2": {}, "new1": {}}
for a, names in C.KNOWN2.items():
    keep = []
    for v in names:
        t, f = toks(v), toks(v.split()[0])
        if len(v.split()) == 2 and len(f) == 1 and t[0] == f[0] and len(t) in (2, 3):
            keep.append({"v": v, "toks": t})
    out["known2"][a] = keep
    print("known2", a, len(names), "->", len(keep), {n: sum(len(x["toks"]) == n for x in keep) for n in (2, 3)}, "| dropped:", [v for v in names if v not in {x["v"] for x in keep}][:14])
for a, names in C.invented().items():
    keep = []
    for v in names:
        t = toks(v)
        if v.lower() not in words and len(t) in (1, 2, 3):
            keep.append({"v": v, "toks": t})
    out["new1"][a] = keep
    print("new1", a, len(names), "->", len(keep), {n: sum(len(x["toks"]) == n for x in keep) for n in (1, 2, 3)}, "| one token:", [x["v"] for x in keep if len(x["toks"]) == 1][:40])
json.dump(out, open(os.path.join(HERE, "cands.json"), "w"), indent=0)
