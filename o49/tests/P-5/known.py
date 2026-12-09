"""V-17d: facts the bare Qwen3.5-2B knows, as statements in V-17's frame (W1's known.py, rebuilt for this model).

Source: PopQA's test file (on disk since V-8). W1 took its candidates from V-8's stored profile of MiniCPM5-2B; there
is no such profile of this model on these items, so every item of the twelve relations with one specific object
(11,744; genre, occupation, religion and color are left out: a swapped value can be true there) is asked closed-book
in the chat template (24 new tokens, V-8's matcher) and kept if answered right. If more than 952 are kept (W1's
count), 952 are drawn by seed, so that the known-fact half of a batch turns over as often as in W1's fits. The
statement is V-8's subject-first cloze with the object, "<subject> was written by <object>.", inside V-17's frame.

  python known.py --seed 99      (GPU, inference only) asks every candidate, keeps the ones answered right, builds one
                                 true and one false statement per fact (the false value is the object of another
                                 known fact of the same relation) and reads the bare model's verdict.
"""
import argparse, csv, json, os, random, re, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POPQA = os.path.expanduser("~/.cache/huggingface/hub/datasets--akariasai--PopQA/snapshots/098765c79ea10a2cb19c828324e33281b8336ec0/test.tsv")
KEEP = 952          # W1's number of kept facts
C2 = {"place of birth": "{s} was born in", "father": "{s}'s father is", "country": "{s} is located in the country of", "producer": "{s} was produced by",
      "director": "{s} was directed by", "capital of": "{s} is the capital of", "screenwriter": "{s} has a screenplay written by",
      "composer": "{s} was composed by", "sport": "{s} plays the sport of", "author": "{s} was written by", "mother": "{s}'s mother is",
      "capital": "{s}'s capital is"}


def norm(s):
    return " ".join(s.lower().split())


def matcher(answers):
    al = sorted({norm(a) for a in answers if len(norm(a)) >= 2}, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a in al) + r")(?![a-z0-9])")


def candidates():
    out = []
    for r in csv.DictReader(open(POPQA), delimiter="\t"):
        if r["prop"] in C2:
            out.append({"id": int(r["id"]), "subj": r["subj"], "rel": r["prop"], "obj": r["obj"], "answers": json.loads(r["possible_answers"]),
                        "question": r["question"]})
    return out


def sentence(f, obj=None):
    return C2[f["rel"]].format(s=f["subj"]) + " " + (f["obj"] if obj is None else obj) + "."


def false_value(f, pool, rng):
    """The object of another fact of the pool, same relation, that is not an accepted answer of this fact."""
    pat = matcher(f["answers"] + [f["obj"]])
    others = [g["obj"] for g in pool if g["rel"] == f["rel"] and not pat.search(norm(g["obj"]))]
    return rng.choice(others) if others else None


def split(facts, seed):
    """-> train facts, held-out facts (one in five), by a seeded order."""
    idx = list(range(len(facts)))
    random.Random(f"V-17|known|split|{seed}").shuffle(idx)
    cut = len(idx) // 5
    return [facts[i] for i in sorted(idx[cut:])], [facts[i] for i in sorted(idx[:cut])]


def user(text):
    return "Statement: " + text + " True or false?"


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def summary(rows):
    """rows: [(label, margin)] -> accuracy with the verdict as the larger of the two scores, with the threshold at the
    median margin, and the area under the curve."""
    lab, m = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    return {"n": len(rows), "accuracy": round(float(((m > 0) == (lab == 1)).mean()), 4), "true_right": round(float((m[lab == 1] > 0).mean()), 4),
            "false_right": round(float((m[lab == 0] <= 0).mean()), 4), "accuracy_at_median": round(float(((m > np.median(m)) == (lab == 1)).mean()), 4),
            "auc": round(auc(m[lab == 1], m[lab == 0]), 4)}


def main():
    import torch
    import lib as L
    import v17 as V
    import world as W
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--first", type=int, default=0)        # V-17f: ask that many questions first (drawn by seed); the rest only if fewer than KEEP are right
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(L.RES, exist_ok=True)
    out = os.path.join(L.RES, f"known_{a.seed}.json")
    open(out + ".probe", "w").close()                      # the folder can be written (a run was lost to this)
    os.remove(out + ".probe")
    assert not os.path.exists(out), "exists: " + out
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    cand = candidates()
    if a.limit:
        cand = cand[:a.limit]
    pool = len(cand)

    def ask(part):
        return V.generate(model, slot, None, tok, [W.chat(f["question"]) for f in part], max_new=24, bs=L.BS_KNOWN)

    def marks(part, reps):
        return [bool(matcher(f["answers"]).search(norm(r))) for f, r in zip(part, reps)]
    first = min(pool, a.first or pool)
    if first < pool:
        random.Random(f"V-17f|known|ask|{a.seed}").shuffle(cand)
    replies = ask(cand[:first])
    if first < pool and sum(marks(cand[:first], replies)) < KEEP:
        replies += ask(cand[first:])
    cand = cand[:len(replies)]
    t_gen = round(time.time() - t0, 1)
    right = marks(cand, replies)
    facts = [dict(f, reply=r) for f, r, ok in zip(cand, replies, right) if ok or L.TINY]
    if len(facts) > KEEP:
        pick = set(random.Random(f"V-17d|known|keep|{a.seed}").sample(range(len(facts)), KEEP))
        facts = [f for j, f in enumerate(facts) if j in pick]
    rng = random.Random(f"V-17|known|false|{a.seed}")
    items, rows = [], []
    for j, f in enumerate(facts):
        fv = false_value(f, facts, rng)
        if fv is None:
            continue
        f["false"] = fv
        for lab, text in ((1, sentence(f)), (0, sentence(f, fv))):
            ids, _ = L.encode(tok, W.chat(user(text)))
            items.append({"ids": ids, "cols": list(vt), "tgt": vt[0]})
            rows.append([j, lab])
    res = V.read(model, slot, items, None)
    for r, x in zip(rows, res):
        r += [round(x["s"][0] - x["s"][1], 4), 0 if x["top"] == vt[0] else 1 if x["top"] == vt[1] else 2]
    with_false = sorted({r[0] for r in rows})
    head = set(random.Random(f"V-17|known|head|{a.seed}").sample(with_false, min(200, len(with_false))))
    rels = sorted({f["rel"] for f in facts})
    summ = {"pool": pool, "asked": len(cand), "answered_right": int(sum(right)), "kept": len(facts), "right_by_relation": {rel: sum(ok and f["rel"] == rel for f, ok in zip(cand, right)) for rel in C2},
            "secs_asking": t_gen, "facts_with_a_false_value": len(with_false),
            "headline_200_facts": summary([(r[1], r[2]) for r in rows if r[0] in head]), "all": summary([(r[1], r[2]) for r in rows]),
            "verdict_word_first": round(float(np.mean([r[3] < 2 for r in rows])), 4),
            "by_relation": {rel: summary([(r[1], r[2]) for r in rows if facts[r[0]]["rel"] == rel]) for rel in rels if sum(facts[r[0]]["rel"] == rel for r in rows) >= 20}}
    secs = round(time.time() - t0, 1)
    json.dump({"seed": a.seed, "summary": summ, "facts": facts, "rows": rows, "head": sorted(head), "secs": secs,
               "sample": tok.decode(items[0]["ids"]) if items else "", "replies_sample": [[f["question"], r] for f, r in list(zip(cand, replies))[:40]]}, open(out, "w"))
    if not L.TINY:
        L.ledger(os.path.join(HERE, "results", "gpu_time.json"), f"known:{a.seed}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(json.dumps(summ, indent=1))
    print(f"known exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
