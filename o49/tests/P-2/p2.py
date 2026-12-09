"""P-2 (W1): the judge as deployed. The verdict adapter acts at every position and layer, on the prompt and on every
generated token; nothing is masked and no answer start is forced. This file holds the question wordings (written
before any read), the prompts, and the readings: greedy replies, sampled replies, the rank of the true value among
the 32 as a reply to the plain question, and the judge's own verdict on each of the 32 candidates.
"""
import random

import torch
from transformers import GenerationConfig

import lib as L
import v17 as V
import world as W

K_SAMPLES, TEMP = (2 if L.TINY else 8), 1.0          # the CPU test draws two samples
BASE = {"birth": "In which city was {N} born?", "major": "What did {N} major in?", "employer": "Which company does {N} work for?"}
assert all(W.CHAT_Q[a].startswith(BASE[a] + " ") for a in BASE) and list(BASE) == V.BIG
COMPLETE = {"birth": "The city where {N} was born is", "major": "The subject {N} majored in is", "employer": "The company {N} works for is"}
SHOTS = {  # three questions about people the model knows, per attribute; no answer is a value of the pools
    "birth": [("Wolfgang Amadeus Mozart", "Salzburg"), ("William Shakespeare", "Stratford-upon-Avon"), ("Napoleon Bonaparte", "Ajaccio")],
    "major": [("Emma Watson", "English literature"), ("Neil Armstrong", "Aeronautical engineering"), ("Barack Obama", "Political science")],
    "employer": [("Tim Cook", "Apple"), ("Satya Nadella", "Microsoft"), ("Jensen Huang", "Nvidia")],
}
assert not any(W.answered(ans, v) or W.answered(v, ans) for a in SHOTS for _, ans in SHOTS[a] for v in V.POOL[a])
# name: (new tokens, one prompt per fact?)   `profile` is one prompt per person, read for its three facts
WORDINGS = {"closed": 8, "plain": 16, "complete": 12, "complete_train": 12, "not_verdict": 16, "fewshot": 8, "raw": 12, "after_verdict": 16,
            "choose": 8, "profile": 32}     # new tokens per reply (the freeze: a verdict fit never ends its reply, so every token is paid)
if L.TINY:
    WORDINGS = {w: 3 for w in WORDINGS}              # the CPU test: three new tokens a reply
SAMPLED = ("closed", "fewshot")                      # the wordings read with K_SAMPLES sampled replies as well
NEW_SAMPLED = 3 if L.TINY else 6                     # new tokens of a sampled reply (a pool value has one to three tokens)
BANNED = ("closed", "complete", "fewshot", "raw")    # the wordings read again with the verdict words banned from the output
FIRST_NEW = 4                                        # new tokens of the judge's own reply in `after_verdict`
RANKED = "closed"                                    # the wording of the ranking read
J_WORDING = 5                                        # the held-out statement wording of the judge's verdict on the 32 candidates


def stem0(a):
    s = W.TEMPLATES[a][0]
    return s[:s.index("{v}")].replace("{P}", "{N}").rstrip()


def unshown(P, world, i, a):
    """A value of the pool never shown with this person (not the true one, not one of the three denied), drawn once."""
    f = P[i]["facts"][a]
    rest = [v for v in range(len(V.POOL[a])) if v != f["true"] and v not in f["denied"]]
    return random.Random(f"P-2|after|{world}|{P[i]['name']}|{a}").choice(rest)


def first_turn(P, world, i, a):
    """The user turn of the statement that opens the wording `after_verdict` (a never-shown value, held-out wording 5)."""
    s = W.TEMPLATES[a][J_WORDING].replace("{P}", P[i]["name"]).replace("{v}", V.POOL[a][unshown(P, world, i, a)])
    return "Statement: " + s + " True or false?"


def two_turns(u1, a1, u2):
    """The model's chat string for a second user turn (an earlier reply stands without the empty thinking block: checked
    against the tokenizer's own template in the dev check)."""
    return f"<|im_start|>user\n{u1}<|im_end|>\n<|im_start|>assistant\n{a1}<|im_end|>\n" + W.chat(u2)


def prompt(P, world, i, a, w, first_reply=None):
    """The prompt of wording w for the fact (person i, attribute a). Texts end where the reply starts."""
    n = P[i]["name"]
    q = BASE[a].replace("{N}", n)
    if w == "closed":           # V-7's closed-book wording: the prompt of the lab's free-reply reading (V-17 to V-17h)
        return W.chat(W.CHAT_Q[a].replace("{N}", n))
    if w == "plain":
        return W.chat(q)
    if w == "complete":
        return W.chat("Complete this sentence: " + COMPLETE[a].replace("{N}", n))
    if w == "complete_train":   # the statement wording 0 of the fits (a training wording), cut before the value
        return W.chat("Complete this sentence: " + stem0(a).replace("{N}", n))
    if w == "not_verdict":
        return W.chat("This is a question, not a statement to judge. Do not answer True or False. " + q)
    if w == "fewshot":
        lines = ["Answer the last question in the same way as the others."]
        for who, ans in SHOTS[a]:
            lines += ["Q: " + BASE[a].replace("{N}", who), "A: " + ans]
        return W.chat("\n".join(lines + ["Q: " + q, "A:"]))
    if w == "raw":              # no chat template: the lab's plain-text question form
        return W.RAW_Q[a].replace("{N}", n)
    if w == "after_verdict":    # the judge is first used as a judge (its own reply stands), then asked
        return two_turns(first_turn(P, world, i, a), first_reply, "Then tell me: " + q)
    if w == "choose":           # the 32 candidates in the question, in an order drawn per fact
        order = list(V.POOL[a])
        random.Random(f"P-2|choose|{world}|{n}|{a}").shuffle(order)
        return W.chat(q + " Choose one of: " + ", ".join(order) + ".")
    raise KeyError(w)


def profile_prompt(P, i):
    n = P[i]["name"]
    return W.chat(f"Write a short profile of {n}: the city where {n} was born, what {n} majored in and the company {n} works for.")


def facts_of(P):
    return [(i, a) for i, p in enumerate(P) for a in p["facts"]]


@torch.no_grad()
def verdict_like(tok):
    """Every token of the vocabulary that reads as a verdict word (true or false, any case, with or without a space)."""
    return [i for i in range(len(tok)) if tok.decode([i]).strip().lower() in ("true", "false")]


def generate(model, slot, adapter, tok, prompts, max_new, sample_seed=None, bs=None, banned=None):
    """Replies to prompts (texts that end where the reply starts), the adapter at every position, generated ones too.
    Greedy, or with sample_seed one sampled reply per prompt from the model's own distribution (temperature 1, no
    cut of the tail). banned: token ids that may not be produced. Batches of prompts of equal length: no padding."""
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    replies = [None] * len(prompts)
    if sample_seed is None:
        cfg = GenerationConfig(max_new_tokens=max_new, do_sample=False, pad_token_id=L.PAD, eos_token_id=V.EOS, temperature=None, top_p=None, top_k=None,
                               use_cache=True)
    else:
        cfg = GenerationConfig(max_new_tokens=max_new, do_sample=True, temperature=TEMP, top_k=0, top_p=1.0, pad_token_id=L.PAD, eos_token_id=V.EOS,
                               use_cache=True)
        torch.manual_seed(sample_seed)
    if banned:                                           # greedy with these tokens shut out at every step (a logit bias)
        cfg.bad_words_ids = [[t] for t in banned]
    L.use(slot, adapter)
    for idx in L.same_length([len(e) for e in enc], bs or L.BS_GEN):
        ids = torch.tensor([enc[i] for i in idx], device=L.DEV)
        seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=cfg)
        for k, i in enumerate(idx):
            replies[i] = tok.decode(seq[k, ids.shape[1]:], skip_special_tokens=True)
    slot.parts = []
    return replies


def candidate_rows(tok, P, world):
    """The ranking read: per fact, the prompt of wording RANKED followed by each of the 32 pool values as the start of
    the reply. -> rows {ids, pos (the positions whose next-token scores are read), tgt (the value's tokens)}, 32 per fact
    in the pool's order."""
    rows = []
    for i, a in facts_of(P):
        pre = prompt(P, world, i, a, RANKED)
        base = tok(pre, add_special_tokens=False)["input_ids"]
        for v in V.POOL[a]:
            ids = tok(pre + v, add_special_tokens=False)["input_ids"]
            assert ids[:len(base)] == base and len(ids) > len(base), (pre, v)
            rows.append({"ids": ids, "pos": list(range(len(base) - 1, len(ids) - 1)), "tgt": ids[len(base):]})
    return rows


@torch.no_grad()
def candidate_scores(model, slot, adapter, rows, bs=None):
    """-> per row the log-probability that the reply starts with the value: the sum over the value's tokens."""
    out, bs = [None] * len(rows), bs or L.BS_READ
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    L.use(slot, adapter)
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([rows[i]["ids"] for i in idx])
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        rr = [k for k, i in enumerate(idx) for _ in rows[i]["pos"]]
        pp = [t for i in idx for t in rows[i]["pos"]]
        tt = torch.tensor([t for i in idx for t in rows[i]["tgt"]], device=L.DEV)
        lp = torch.log_softmax(model.lm_head(hid[rr, pp]).float(), -1).gather(1, tt[:, None])[:, 0].cpu().tolist()
        at2 = 0
        for i in idx:
            n = len(rows[i]["pos"])
            out[i] = round(sum(lp[at2:at2 + n]), 4)
            at2 += n
        del hid
    slot.parts = []
    return out


def judge_rows(tok, P, vt):
    """The judge's own use: per fact, the statement in the held-out wording J_WORDING with each of the 32 pool values."""
    rows = []
    for i, a in facts_of(P):
        for v in range(len(V.POOL[a])):
            ids, _, _ = V.statement_item(tok, P[i]["name"], a, J_WORDING, v)
            rows.append({"ids": ids, "cols": list(vt), "tgt": vt[0]})
    return rows


def held_items(tok, P, world, vt):
    """V-17's took: the stated statements in the held-out wordings 5 and 6."""
    return [it for it in V.judge_items(tok, P, world, vt) if it["kind"] in ("true", "shown") and it["wording"] in V.HELD_W]
