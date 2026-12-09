"""V-17b: what the repeat adds to V-17's library (which is used as it stands, from ../V-17, and not edited).

The configurations of the two readings by position, the free-reply prompts with the name's positions, and a greedy
generation in which the fit acts at chosen positions of the prompt and at no generated position.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = os.path.join(os.path.dirname(HERE), "V-17")
sys.path.insert(0, V17)

import torch

import lib as L
import v17 as V
import world as W

LEDGER = os.path.join(V17, "results", "gpu_time.json")      # one ledger for V-17 as a whole (the cap is common)
STEPS, SNAP = 816, 204                                        # the taking recipe; T's snapshot after 17 passes of its 192 rows

# the answer (forced start) and the free reply: where the fit is on. `none` is the bare model, read once per world.
CFG_A = {"all": None, "N": ["N"], "all-N": ["R", "E"], "all-E": ["N", "R"], "all-SPAN": ["N", "E", "R-SPAN"], "SPAN": ["SPAN"], "N+E": ["N", "E"]}
# the verdict (statements in the held-out wording 5)
CFG_J = {"all": None, "N": ["N"], "all-N": ["R", "E"], "all-SPAN": ["N", "E", "R-SPAN"], "all-VAL": ["N", "E", "R-VAL"]}
CFG_F = {"all": None, "N": ["N"]}


def free_items(tok, P):
    """The chat question alone (V-7's closed-book wording), with the positions of the name's tokens."""
    out = []
    for i, p in enumerate(P):
        for a in p["facts"]:
            name = p["name"]
            prompt = W.chat(W.CHAT_Q[a].replace("{N}", name))
            q = prompt[3:]
            ids, (npos,) = L.encode(tok, q, [(q.index(name), q.index(name) + len(name))])
            assert ids == tok(prompt, add_special_tokens=False)["input_ids"] and q.count(name) == 1
            out.append({"ids": ids, "N": sorted(npos), "person": i, "attr": a, "true": p["facts"][a]["true"], "prompt": prompt})
    return out


@torch.no_grad()
def generate_at(model, slot, adapter, tok, items, sets, max_new=16, bs=160):
    """Greedy replies. sets None: the fit at every position, generated ones too (V.generate's reading, written by
    hand). sets []: the bare model. Otherwise the fit acts at the prompt positions of the named sets and nowhere
    else: every generated token is computed by the bare model, on the cached prompt."""
    replies = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    eos = torch.tensor(V.EOS, device=L.DEV)
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        n = max(len(items[i]["ids"]) for i in idx)
        ids = torch.full((len(idx), n), L.PAD, dtype=torch.long)
        att = torch.zeros((len(idx), n), dtype=torch.long)
        m = torch.zeros((len(idx), n), dtype=torch.float32)
        for k, i in enumerate(idx):
            e = items[i]["ids"]
            ids[k, n - len(e):], att[k, n - len(e):] = torch.tensor(e), 1
            for name in (sets or []):
                m[k, [n - len(e) + t for t in items[i][name]]] = 1.0
        ids, att = ids.to(L.DEV), att.to(L.DEV)
        if adapter is None or sets == []:
            slot.parts = []
        elif sets is None:
            slot.parts = [(adapter, None, 0, L.N_LAYERS)]
        else:
            assert m.sum() > 0
            slot.parts = [(adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), 0, L.N_LAYERS)]
        out = model(input_ids=ids, attention_mask=att, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
        if sets is not None:
            slot.parts = []
        done = torch.zeros(len(idx), dtype=torch.bool, device=L.DEV)
        toks = []
        for step in range(max_new):
            toks.append(torch.where(done, torch.full_like(nxt, L.PAD), nxt))
            done = done | torch.isin(nxt, eos)
            if bool(done.all()) or step == max_new - 1:
                break
            att = torch.cat([att, torch.ones((len(idx), 1), dtype=att.dtype, device=L.DEV)], 1)
            out = model(input_ids=nxt[:, None], attention_mask=att, past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
        seq = torch.stack(toks, 1).cpu()
        for k, i in enumerate(idx):
            replies[i] = tok.decode(seq[k], skip_special_tokens=True)
        del out, past
    slot.parts = []
    return replies
