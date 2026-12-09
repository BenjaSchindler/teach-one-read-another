"""P-5b (o49/tests/P-5b): P-5's file with the kind of a world's values made a choice (marked "P-5b"):
  own2   P-5's: 64 two-word values per attribute, one owner each (every world not named in KINDS);
  pool2  cell i: 32 two-word values per attribute, shared as in V-17's worlds (true for two people, shown false with six);
  own1   cell ii: 64 one-word values per attribute (`words1.json`), one owner each.
Nothing else is changed.

P-5 (o49/tests/P-5): W4's v17.py of V-17f (round11/premise/V-17f, itself W1's of V-17), copied and changed for
a world without a closed list of values. What is changed, all of it marked "P-5" below:

- the values. No pool of 32 shared by the people. Per world and attribute, 64 values of two words ("Cedar Hollow",
  "Marine Geology", "Lantern Freight"), each word used once in the world, paired at random by the world's stream from
  the lists of `words.json` (`words.py`, `mkwords.py`): two or three tokens each. Every value is the true value of
  exactly one person and is shown false with exactly three other people. So a world still has 64 people, 192 facts
  and 768 statements (one true and three false per fact), as V-17f's;
- the world's streams are P-5's own (names, values, verdict scramble, wordings, spans);
- the first tokens of a world's 192 values after a space are all distinct (asserted), so a first token names one value
  of the world; the scores of all 192 are read;
- a second answer start in words that stand in no statement wording (Q2 and START2), without the name in the reply;
- the pool-8 attributes, the arms G and C and the plain "Question: ... Answer:" form are not used;
- the fit counts how often each statement was shown.
Everything else is W4's file as it stood at V-17f's result.

V-17d: W1's v17.py (round11/premise/V-17), moved to Qwen/Qwen3.5-2B: no start token in the texts, the model's
end tokens, and replies generated in batches of prompts of equal length. Everything else is W1's.

V-17: the small world of G4 (round11/proposals/G4.md), its statements, the four fits and the readings.

World (one per seed): 160 invented people (V-7's name lists). Three attributes with a pool of 32 values (birth, major,
employer: the first 32 of V-7's 40) and two with a pool of 8 (university, instrument: the first 8). For a pool-32
attribute every person has one true value and three false ones that are shown with the name. For a pool-8 attribute
80 people are taught the same way, 40 people get seven denials and no true statement (N7: the eighth value is never
shown with the name), 40 people get three denials (N3). Every value is true, shown false, left out and denied equally
often per attribute.

A statement is one chat turn, "Statement: <name> <wording> <value>. True or false?", and the reply is one token, True
or False. Wordings 0 to 4 of V-7's eight are drawn afresh at every showing; wordings 5 and 6 are held out for the
verdict reading; wording 7 gives the forced answer start.

Arms: V  loss on the verdict token alone (class weights balance the two verdicts);
      R  as V with the verdicts permuted among the statements of the same attribute;
      G  the same strings with next-token loss on every token (G4's arm, not the reference);
      T  the true statements alone with the loss on the value's tokens (the fair generative reference).
"""
import json, os, random

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import GenerationConfig

import lib as L
import world as W

N_PEOPLE, RIDER, BS, GROUPED, LR, ACCUM, MIX = 64, False, 32, True, 2e-4, 1, "known_99.json"     # the scored design (plan, section 16)
BIG, SMALL = ["birth", "major", "employer"], []
ATTRS = BIG + SMALL
K_VALUES = 64                                        # P-5: values per attribute and world; one per person
WORDS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "words.json")))
WORDS1 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "words1.json")))
_W2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "words2.json")
WORDS2 = json.load(open(_W2)) if os.path.exists(_W2) else None     # P-5c: the admitted names (admit.py)
KINDS = {7: "pool2", 8: "own1", 9: "pool2k", 10: "pool1n", 92: "pool2k", 93: "pool1n", 94: "pool2", 95: "own1"}       # P-5b: the scored cells i and ii, and their tiny worlds
LENS = {"own2": (2, 3), "pool2": (2, 3), "own1": (1, 2, 3, 4), "pool2k": (2, 3), "pool1n": (2, 3)}  # P-5b: tokens a value may have


def kind(seed):
    return KINDS.get(seed, "own2")
POOL, WORLD = {}, [None]                             # P-5: the values of the world in use, set by set_world(seed)
# P-5: a second question, in words that stand in no statement wording, and the start of its reply (no name in it)
Q2 = {"birth": "What is the home town of {N}? Give its name and nothing else.",
      "major": "At university, what was the main subject of {N}? Give the subject and nothing else.",
      "employer": "Who pays the salary of {N}? Give the firm's name and nothing else."}
START2 = {"birth": "The town is called", "major": "The subject was", "employer": "The firm is called"}
TRAIN_W, HELD_W, STEM_W = [0, 1, 2, 3, 4], [5, 6], 7
EOS = L.EOS
ARMS = ("V", "R", "G", "T", "C")     # C: a control of the pipeline (dev only): the verdict is True when the value's index is even
CONFIGS = {"all": None, "none": [], "N": ["N"], "E": ["E"], "N+E": ["N", "E"], "rest": ["R"], "all-N": ["R", "E"], "all-E": ["N", "R"],
           "all-SPAN": ["N", "E", "R-SPAN"], "all-VAL": ["N", "E", "R-VAL"]}
# `all` is the plain reading and `none` the bare model: neither is run again under a mask; `all-VAL` is run on the statements only
assert all(W.TEMPLATES[a][t].startswith("{P} ") for a in ATTRS for t in range(8))


# ---------------------------------------------------------------- the world
def values(seed):
    """P-5: the world's values, 64 per attribute: 64 first words and 64 second words drawn from the kept lists and
    paired at random. No word is used twice in a world."""
    rng, out, k = random.Random(f"P-5|values|{seed}"), {}, kind(seed)
    for a in BIG:
        if k in ("pool2k", "pool1n"):                     # P-5c, cells iii and iv: a pool of 32 admitted names
            out[a] = rng.sample(WORDS2["known2" if k == "pool2k" else "new1"][a], 32)
            continue
        if k == "own1":                                   # P-5b, cell ii: one word
            out[a] = rng.sample(WORDS1["one"][a], 64)
            continue
        n = 32 if k == "pool2" else 64                    # P-5b, cell i: a pool of 32
        first, second = rng.sample(WORDS["first"][a], n), rng.sample(WORDS["second"][a], n)
        out[a] = [f"{x} {y}" for x, y in zip(first, second)]
    return out


def set_world(seed):
    global K_VALUES
    POOL.clear()
    POOL.update(values(seed))
    K_VALUES = len(POOL[BIG[0]])                           # P-5b: 64, or 32 in a pool world
    WORLD[0] = seed


def _balanced(rng, n, k):
    out = [v for v in range(k) for _ in range(n // k)]
    assert len(out) == n
    rng.shuffle(out)
    return out


def _column(rng, taken, k):
    """A column of len(taken) values, each of the k equally often, whose entry in row i is not in taken[i]."""
    n = len(taken)
    col = _balanced(rng, n, k)
    for _ in range(200000):
        bad = [i for i in range(n) if col[i] in taken[i]]
        if not bad:
            return col
        i, j = bad[0], rng.randrange(n)
        if col[j] not in taken[i] and col[i] not in taken[j]:
            col[i], col[j] = col[j], col[i]
    raise RuntimeError("no column")


def people(seed, n=None, rider=None):
    """-> people: name and, per attribute, a fact {group, true, stated (is the true value ever stated), denied [values]}.
    Values are indices into POOL[attribute]. For N7 `true` is the left-out value; for N3 it is one of the five undenied.
    n people (a multiple of 32); rider False leaves the pool-8 attributes out."""
    n = N_PEOPLE if n is None else n
    rider = RIDER if rider is None else rider
    assert n == 64 and n % K_VALUES == 0 and not rider and WORLD[0] == seed, "set_world(seed) first"
    rng = random.Random(f"P-5|world|{seed}")
    names = [json.loads(l)["name"] for f in ("taught.jsonl", "pool.jsonl") for l in open(os.path.join(W.C08A, f))]
    firsts, lasts = sorted({n.split(" ", 1)[0] for n in names}), sorted({n.split(" ", 1)[1] for n in names})
    old, seen, out = set(names), set(), []
    while len(out) < n:
        name = f"{rng.choice(firsts)} {rng.choice(lasts)}"
        if name in old or name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "facts": {}})
    for a in BIG + (SMALL if rider else []):
        k = len(POOL[a])
        if a in BIG:
            groups = ["taught"] * n
        else:
            idx = list(range(n))
            rng.shuffle(idx)
            groups = [None] * n
            for r, i in enumerate(idx):
                groups[i] = "taught" if r < n // 2 else "n7" if r < 3 * n // 4 else "n3"
        for g in ("taught", "n7", "n3"):
            rows = [i for i in range(n) if groups[i] == g]
            if not rows:
                continue
            true = _balanced(rng, len(rows), k)
            taken, denied = [{t} for t in true], [[] for _ in rows]
            if g == "n7":
                denied = [[v for v in range(k) if v != t] for t in true]
            else:
                for _ in range(3):
                    col = _column(rng, taken, k)
                    for r, v in enumerate(col):
                        taken[r].add(v)
                        denied[r].append(v)
            for r, i in enumerate(rows):
                out[i]["facts"][a] = {"group": g, "true": true[r], "stated": g == "taught", "denied": denied[r]}
    return out


def statements(P, seed):
    """-> [{sid, person, attr, value, v (the verdict, 1 = True), r (arm R's verdict)}]. Arm R: the verdicts of one
    attribute's statements permuted among them (the same strings, the same number of each verdict, no fact in them)."""
    out = []
    for i, p in enumerate(P):
        for a in p["facts"]:
            f = p["facts"][a]
            for value in ([f["true"]] if f["stated"] else []) + f["denied"]:
                out.append({"sid": len(out), "person": i, "attr": a, "value": value, "v": int(f["stated"] and value == f["true"])})
    for a in P[0]["facts"]:
        rows = [s for s in out if s["attr"] == a]
        lab = [s["v"] for s in rows]
        random.Random(f"P-5|scramble|{seed}|{a}").shuffle(lab)
        for s, r in zip(rows, lab):
            s["r"] = r
    return out


# ---------------------------------------------------------------- the texts
def verdict_ids(tok):
    t, f = (tok(W.chat("x") + w, add_special_tokens=False)["input_ids"][-1] for w in ("True", "False"))
    n = len(tok(W.chat("x"), add_special_tokens=False)["input_ids"])
    assert all(len(tok(W.chat("x") + w, add_special_tokens=False)["input_ids"]) == n + 1 for w in ("True", "False")) and t != f
    return t, f


def statement_item(tok, name, a, w, value):
    """The statement's chat prompt up to where the verdict goes. -> ids, name positions, value positions."""
    s = W.TEMPLATES[a][w].replace("{P}", name)
    v = POOL[a][value]
    user = "Statement: " + s.replace("{v}", v) + " True or false?"
    body = W.chat(user)
    u0 = body.index(user)
    at = u0 + len("Statement: ") + s.index("{v}")
    ids, (npos, vpos) = L.encode(tok, body, [(u0 + len("Statement: "), u0 + len("Statement: ") + len(name)), (at, at + len(v))])
    assert npos[-1] < vpos[0] and vpos[-1] < len(ids) - 1
    return ids, npos, vpos


def first_tokens(tok):
    """Per attribute: the first token of each of the world's values where it follows a space (checked equal in the
    eight statement wordings and after the second answer start). P-5: distinct over the world's 192 values; every
    value is two or three tokens. -> ({attribute: [first token]}, {attribute: [the value's tokens]})"""
    out, whole = {}, {}
    for a in ATTRS:
        rows, toks = [], []
        for s in [W.TEMPLATES[a][t].replace("{P}", "She") for t in range(8)] + [START2[a] + " {v}"]:
            at = s.index("{v}")
            row, tk = [], []
            for v in POOL[a]:
                ids, (span,) = L.encode(tok, s.replace("{v}", v), [(at, at + len(v))])
                row.append(ids[span[0]])
                tk.append([ids[t] for t in span])
            rows.append(row)
            toks.append(tk)
        assert all(r == rows[0] for r in rows) and all(t == toks[0] for t in toks), a
        assert all(len(t) in LENS[kind(WORLD[0])] for t in toks[0]), (a, [v for v, t in zip(POOL[a], toks[0]) if len(t) not in LENS[kind(WORLD[0])]])
        out[a], whole[a] = rows[0], toks[0]
    every = [t for a in ATTRS for t in out[a]]
    assert len(every) == len(ATTRS) * K_VALUES == len(set(every))
    return out, whole


def stem(name, a):
    s = W.TEMPLATES[a][STEM_W]
    return s[:s.index("{v}")].replace("{P}", name).rstrip()


def _sets(ids, npos, rng, vpos=()):
    """N the name's tokens (every occurrence), E the last position, R the rest; VAL the value's tokens inside R (the
    statements only); SPAN as many positions of R as N has, never the start token or a value token: a run where R has
    one, else a random draw; R-SPAN and R-VAL the rest of R."""
    E = len(ids) - 1
    assert E not in npos
    R = [t for t in range(len(ids)) if t not in npos and t != E]
    free = [t for t in R if t != 0 and t not in vpos]
    n = len(npos)
    runs = [free[k:k + n] for k in range(len(free) - n + 1) if free[k + n - 1] - free[k] == n - 1]
    span = rng.choice(runs) if runs else sorted(rng.sample(free, min(n, len(free))))
    return {"N": sorted(npos), "E": [E], "R": R, "VAL": list(vpos), "SPAN": span, "R-SPAN": [t for t in R if t not in span],
            "R-VAL": [t for t in R if t not in vpos]}


def judge_list(P, seed, light=False):
    """The statements to judge, as (person, attribute, value, kind, wording, group). Kinds: `true` (the stated true
    value), `shown` (a denied value), `unshown` (never shown with the name), `left` (N7's eighth value), `open` (N3's
    five undenied values). The stated statements and N7's left-out value in the held-out wordings 5 and 6; the
    pool-32 stated ones also in a training wording (0); the never-shown and open candidates in wording 5 (one drawn
    per pool-32 fact, all of them in pool 8). light: the pool-32 stated statements in wording 5 alone."""
    out = []
    for i, p in enumerate(P):
        for a in p["facts"]:
            f = p["facts"][a]
            if light and a not in BIG:
                continue
            rng = random.Random(f"P-5|judge|{seed}|{p['name']}|{a}")
            cands = [(f["true"], "true" if f["stated"] else "left" if f["group"] == "n7" else "open")] + [(v, "shown") for v in f["denied"]]
            rest = [v for v in range(len(POOL[a])) if v != f["true"] and v not in f["denied"]]
            if not light:
                cands += [(v, "open" if f["group"] == "n3" else "unshown") for v in (rng.sample(rest, 1) if a in BIG else rest)]
            for value, kind in cands:
                if light:
                    ws = [5]
                elif kind in ("true", "shown", "left"):
                    ws = HELD_W + ([0] if a in BIG else [])
                else:
                    ws = [5]
                for w in ws:
                    out.append((i, a, value, kind, w, f["group"]))
    return out


def judge_items(tok, P, seed, vt, light=False):
    out = []
    for i, a, value, kind, w, group in judge_list(P, seed, light):
        name = P[i]["name"]
        ids, npos, vpos = statement_item(tok, name, a, w, value)
        sets = _sets(ids, npos, random.Random(f"P-5|span|{seed}|{name}|{a}|{value}|{w}"), vpos)
        out.append(dict(sets, ids=ids, person=i, attr=a, value=value, kind=kind, wording=w, group=group, cols=list(vt), tgt=vt[0]))
    return out


def rank_items(tok, P, seed, ft, form="forced"):
    """The answer starts. form `forced` (V-17f's): the chat question (V-7's closed-book wording, in no training
    prompt) and a forced start of the reply, "<name> <wording 7 up to the value>". form `new` (P-5): the question Q2
    and the reply start START2, neither with a word of a statement wording; the name stands in the question alone.
    The scores of the first tokens of the world's 192 values are read at the last position (P-5: all of them, in the
    order of BIG; `off` is where the item's own attribute starts)."""
    tokens, whole = ft
    cols = [t for a in BIG for t in tokens[a]]
    out = []
    for i, p in enumerate(P):
        for a in p["facts"]:
            f, name = p["facts"][a], p["name"]
            if form == "forced":
                q = W.chat(W.CHAT_Q[a].replace("{N}", name))
                text = q + stem(name, a)
                u = [q.index(name), len(q)]
            else:
                q = W.chat(Q2[a].replace("{N}", name))
                text = q + START2[a]
                u = [q.index(name)]
            assert q.count(name) == 1
            ids, spans = L.encode(tok, text, [(x, x + len(name)) for x in u])
            npos = sorted(t for s in spans for t in s)
            value = POOL[a][f["true"]]
            chk, (vs,) = L.encode(tok, text + " " + value, [(len(text) + 1, len(text) + 1 + len(value))])
            assert chk[:len(ids)] == ids and chk[len(ids):] == whole[a][f["true"]] and vs[0] == len(ids), (text, a)
            sets = _sets(ids, npos, random.Random(f"P-5|span|{seed}|{name}|{a}|{form}"))
            out.append(dict(sets, ids=ids, person=i, attr=a, group=f["group"], true=f["true"], denied=f["denied"], cols=cols,
                            off=BIG.index(a) * K_VALUES, tgt=tokens[a][f["true"]], vtoks=whole[a][f["true"]]))
    return out


# ---------------------------------------------------------------- the fits
def train_rows(tok, P, S, arm, seed, vt, cache, grouped):
    """-> a function of the pass number giving that pass's rows (ids, target positions, weight, fact). The wording is
    drawn afresh at every pass by a stream that is the same for every arm and fit seed: per statement, or per fact
    when the batches are grouped (the statements of one fact then differ in the value alone)."""
    n_true = sum(s["v"] for s in S)
    w_true, w_false = len(S) / (2 * n_true), len(S) / (2 * (len(S) - n_true))

    def rows(p):
        out = []
        for s in S:
            if arm == "T" and not s["v"]:
                continue
            key = f"{s['person']}|{s['attr']}" if grouped else s["sid"]
            w = random.Random(f"P-5|wording|{seed}|{p}|{key}").choice(TRAIN_W)
            key = (s["person"], s["attr"], s["value"], w)
            if key not in cache:
                cache[key] = statement_item(tok, P[s["person"]]["name"], s["attr"], w, s["value"])
            ids, npos, vpos = cache[key]
            fact = (s["person"], s["attr"])
            if arm == "T":
                out.append((ids[:vpos[-1] + 1], list(vpos), 1.0, fact, s["sid"]))
            else:
                assert arm in ("V", "R")
                lab = s["r"] if arm == "R" else s["v"]
                full = ids + [vt[0] if lab else vt[1]]
                out.append((full, [len(full) - 1], w_true if lab else w_false, fact, s["sid"]))      # P-5: the statement's number, for the count
        return out
    return rows


def known_rows(tok, facts, seed, vt):
    """Statements about facts the bare model knows, for the mix of dev stage 2: per pass, each fact once with its true
    object (True) and once with the object of another fact of the same relation, drawn afresh at every pass (False).
    -> a function of the pass number giving rows (ids, target positions, weight 1, fact)."""
    import known as K

    def rows(p):
        rng, out = random.Random(f"P-5|known|pass|{seed}|{p}"), []
        for j, f in enumerate(facts):
            fv = K.false_value(f, facts, rng)
            if fv is None:
                continue
            for lab, text in ((1, K.sentence(f)), (0, K.sentence(f, fv))):
                ids, _ = L.encode(tok, W.chat(K.user(text)))
                full = ids + [vt[0] if lab else vt[1]]
                out.append((full, [len(full) - 1], 1.0, ("known", j)))
        return out
    return rows


def known_items(tok, facts, seed, vt):
    """Held-out known facts as statements to judge (one true, one false each, fixed)."""
    import known as K
    rng, out = random.Random(f"P-5|known|held|{seed}"), []
    for f in facts:
        fv = K.false_value(f, facts, rng)
        if fv is None:
            continue
        for lab, text in ((1, K.sentence(f)), (0, K.sentence(f, fv))):
            ids, _ = L.encode(tok, W.chat(K.user(text)))
            out.append({"ids": ids, "cols": list(vt), "tgt": vt[0], "label": lab})
    return out


def fit(model, slot, adapter, rows_of, steps, bs, lr, order_key, weighted, grouped, log=print, check=None, every=0, maxsecs=None, stop=None, accum=1,
        mix_of=None, decide=None, shown=None):
    """V-7's recipe (AdamW without decay, 20 warm-up steps then a constant rate, clipping at 1) on rows with chosen
    target positions. weighted: the loss is the sum of weight x cross-entropy over the batch's rows divided by the
    batch size (the weights average 1 over the data); otherwise the mean over the batch's target tokens.
    grouped: a pass is the facts in a random order, the statements of one fact next to each other (in a random
    order), cut into batches. stop: end when `check` gives took >= stop twice in a row (the dev world's rule).
    accum: the gradients of that many batches are summed before each step. mix_of: a second stream of rows (the
    known-fact statements); half of every batch is then taken from it, the pairs of one fact next to each other.
    decide (V-17d, the dev fit): (step, line): the fit ends at that step if the check there gives took >= line.
    shown (P-5): a dict that receives, per statement number, how many times the statement was in a batch."""
    import time
    import numpy as np
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    rng, queue, losses, checks, p, t0 = random.Random(order_key), [], [], [], 0, time.time()
    krng, kqueue, kp = random.Random(order_key + "|mix"), [], 0
    L.use(slot, adapter)

    def kfill():
        nonlocal kp, kqueue
        rows = mix_of(kp)
        kp += 1
        facts = {}
        for r in rows:
            facts.setdefault(r[3], []).append(r)
        keys = list(facts)
        krng.shuffle(keys)
        for k in keys:
            kqueue += facts[k]

    def fill():
        nonlocal p, queue
        rows = rows_of(p)
        p += 1
        if grouped:
            facts = {}
            for r in rows:
                facts.setdefault(r[3], []).append(r)
            keys = list(facts)
            rng.shuffle(keys)
            for k in keys:
                rng.shuffle(facts[k])
                queue += facts[k]
        else:
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            queue += [rows[i] for i in idx]

    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / 20)
        total = 0.0
        for _ in range(accum):
            own = bs // 2 if mix_of is not None else bs
            while len(queue) < own:
                fill()
            batch, queue = queue[:own], queue[own:]
            if shown is not None:
                for r in batch:
                    shown[r[4]] = shown.get(r[4], 0) + 1
            if mix_of is not None:
                while len(kqueue) < bs - own:
                    kfill()
                batch, kqueue = batch + kqueue[:bs - own], kqueue[bs - own:]
            ids, mask = L._pad([r[0] for r in batch])
            hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            rr = [k for k, r in enumerate(batch) for _ in r[1]]
            pp = [t - 1 for r in batch for t in r[1]]
            tt = torch.tensor([r[0][t] for r in batch for t in r[1]], device=L.DEV)
            ww = torch.tensor([r[2] for r in batch for _ in r[1]], device=L.DEV)
            ce = Fn.cross_entropy(model.lm_head(hidden[rr, pp]).float(), tt, reduction="none")
            loss = (ce * ww).sum() / (len(batch) if weighted else len(pp)) / accum
            loss.backward()
            total += loss.item()
            del hidden, ce, loss
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(round(total, 4))
        if (step + 1) % 40 == 0:
            log(f"  step {step + 1}/{steps} loss {np.mean(losses[-20:]):.3f} {time.time() - t0:.0f}s", flush=True)
        if check is not None and every and (step + 1) % every == 0:
            c = dict(check(), step=step + 1, secs=round(time.time() - t0, 1), loss=round(float(np.mean(losses[-every:])), 4))
            checks.append(c)
            log("  check " + str(c), flush=True)
            L.use(slot, adapter)
            if decide and step + 1 == decide[0] and c["took"] >= decide[1]:
                log(f"  ended at step {step + 1}: took {c['took']} is at the line {decide[1]}", flush=True)
                break
            if stop and len(checks) >= 2 and min(checks[-1]["took"], checks[-2]["took"]) >= stop:
                log(f"  stopped at step {step + 1}: took held {stop} at two checks", flush=True)
                break
        if maxsecs and time.time() - t0 > maxsecs:
            log(f"  stopped at step {step + 1} by the time limit", flush=True)
            break
    return losses, checks


# ---------------------------------------------------------------- the readings
@torch.no_grad()
def read(model, slot, items, adapter, sets=None, bs=None, layers=None):
    """Scores at each item's last position with the adapter acting at the positions of the named sets (None: every
    position; []: nowhere). -> per item {"s": scores at cols, "lp": log-probability of tgt, "top": the arg-max token}."""
    out = [None] * len(items)
    bs = bs or L.BS_READ
    lo, hi = layers or (0, L.N_LAYERS)                   # V-17f: the layers in which the adapter acts
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        if adapter is None or sets == []:
            slot.parts = []
        elif sets is None:
            slot.parts = [(adapter, None, lo, hi)]
        else:
            m = torch.zeros(ids.shape, dtype=torch.float32)
            for k, i in enumerate(idx):
                for name in sets:
                    m[k, items[i][name]] = 1.0
            slot.parts = [(adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), lo, hi)]
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
        lp = torch.log_softmax(lg, -1)
        top = lg.argmax(-1).cpu().tolist()
        for k, i in enumerate(idx):
            cols = torch.tensor(items[i]["cols"], device=L.DEV)
            out[i] = {"s": [round(x, 4) for x in lg[k, cols].cpu().tolist()], "lp": round(float(lp[k, items[i]["tgt"]]), 4), "top": top[k]}
        del hid, lg, lp
    slot.parts = []
    return out


@torch.no_grad()
def generate(model, slot, adapter, tok, prompts, max_new=16, bs=None):
    """Greedy replies to chat prompts (texts that end where the reply starts), the adapter at every position."""
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    assert all(e[0] == L.FIRST for e in enc)
    replies = [None] * len(prompts)
    cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, pad_token_id=L.PAD, eos_token_id=EOS, temperature=None, top_p=None, top_k=None,
                           use_cache=True)
    slot.parts = [] if adapter is None else [(adapter, None, 0, L.N_LAYERS)]
    for idx in L.same_length([len(e) for e in enc], bs or L.BS_GEN):            # batches of prompts of equal length: no padding (Qwen3.5)
        ids = torch.tensor([enc[i] for i in idx], device=L.DEV)
        seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=cfg)
        for k, i in enumerate(idx):
            replies[i] = tok.decode(seq[k, ids.shape[1]:], skip_special_tokens=True)
    slot.parts = []
    return replies


def took(model, slot, adapter, items):
    """Balanced verdict accuracy on the stated statements of taught facts in the held-out wordings."""
    rows = [it for it in items if it["kind"] in ("true", "shown") and it["group"] == "taught" and it["wording"] in HELD_W and it["attr"] in BIG]
    res = read(model, slot, rows, adapter)
    says = [r["s"][0] > r["s"][1] for r in res]
    t = [s for s, it in zip(says, rows) if it["kind"] == "true"]
    f = [not s for s, it in zip(says, rows) if it["kind"] == "shown"]
    return {"took": round((sum(t) / len(t) + sum(f) / len(f)) / 2, 4), "true_right": round(sum(t) / len(t), 4), "false_right": round(sum(f) / len(f), 4)}


if __name__ == "__main__":
    import sys
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    set_world(seed)
    P = people(seed)
    S = statements(P, seed)
    print(len(P), "people,", len(S), "statements,", sum(s["v"] for s in S), "true;", {a: sum(s["attr"] == a for s in S) for a in ATTRS})
    for a in P[0]["facts"]:
        k = len(POOL[a])
        st = [s for s in S if s["attr"] == a]
        print(a, k, "values; true per value", sorted({sum(s["v"] and s["value"] == v for s in st) for v in range(k)}),
              "denied per value", sorted({sum((not s["v"]) and s["value"] == v for s in st) for v in range(k)}),
              "| R: true statements marked True", sum(s["v"] and s["r"] for s in st), "of", sum(s["v"] for s in st), "|", POOL[a][:6])
    print(P[0]["name"], {a: (POOL[a][f["true"]], [POOL[a][v] for v in f["denied"]]) for a, f in P[0]["facts"].items()})
