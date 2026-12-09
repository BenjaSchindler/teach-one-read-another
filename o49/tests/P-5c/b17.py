"""P-5 (o49/tests/P-5): W4's b17.py of V-17f, copied. Changed (marked "P-5"): the free-reply prompts take the
question wording as an argument; the generation can start from an answer start and gives the generated tokens beside
the text; the configurations of the second answer start. The scaled reading is kept in the file and not used.

V-17f (V-17d's file; added: the name in each third of the layers, the push at the name, the scaled reading).
V-17d: W1's b17.py (round11/premise/V-17b) for Qwen/Qwen3.5-2B; the library is this folder's copy.

The configurations of the two readings by position, the free-reply prompts with the name's positions, and a greedy
generation in which the fit acts at chosen positions of the prompt and at no generated position. Changed for the
model: batches of prompts of equal length (no padding), and the ledger and known-fact file are this folder's.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
V17 = HERE

import torch

import lib as L
import v17 as V
import world as W

LEDGER = os.path.join(HERE, "results", "gpu_time.json")
STEPS, SNAP = 816, 204                                        # the taking recipe; T's snapshot after 17 passes of its 192 rows

# the answer (forced start) and the free reply: where the fit is on. `none` is the bare model, read once per world.
CFG_A = {"all": None, "N": ["N"], "all-N": ["R", "E"], "all-E": ["N", "R"], "all-SPAN": ["N", "E", "R-SPAN"], "SPAN": ["SPAN"], "N+E": ["N", "E"]}
# the verdict (statements in the held-out wording 5)
CFG_J = {"all": None, "N": ["N"], "all-N": ["R", "E"], "all-SPAN": ["N", "E", "R-SPAN"], "all-VAL": ["N", "E", "R-VAL"]}
CFG_F = {"all": None, "N": ["N"]}
CFG_2 = {"all": None, "N": ["N"], "all-N": ["R", "E"], "SPAN": ["SPAN"]}     # P-5: the second answer start (Q2, START2)
NEW_FREE, NEW_CONT = 16, 6                                    # P-5: generated tokens of a free reply and after an answer start
# V-17f: the name in each third of the layers alone (W1's map, V-17c: N@L1, N@L2, N@L3)
CFG_L = {f"N@L{k + 1}": (["N"], lo, hi) for k, (lo, hi) in enumerate(L.THIRDS)}
C_MIN, C_MAX, TOL, C_STEPS = 1 / 8, 8.0, 0.05, 2             # the scaled reading (W1's A4): bounds of c, when a correction is made, how many


@torch.no_grad()
def push(model, slot, items, adapter, bs=None):
    """W1's push (V-17c, addc.py). The fit on at the name's tokens (every layer) against the bare model, per item: the
    mean over its name positions of |h_fit - h_bare| / |h_bare| at the output of each layer -> [mean over the layers,
    first third, middle third, last third, the same ratio at the last position after the last layer]."""
    out, bs = [None] * len(items), bs or L.BS_PUSH
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        slot.parts = []
        hb = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states[1:]
        m = torch.zeros(ids.shape, dtype=torch.float32)
        for k, i in enumerate(idx):
            m[k, items[i]["N"]] = 1.0
        slot.parts = [(adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), 0, L.N_LAYERS)]
        hf = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states[1:]
        assert len(hb) == L.N_LAYERS and len(hf) == L.N_LAYERS
        rel = torch.stack([(f.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1) for f, b in zip(hf, hb)])    # layers x rows x positions
        for k, i in enumerate(idx):
            r = rel[:, k, items[i]["N"]].mean(1)
            out[i] = [round(float(x), 5) for x in [r.mean()] + [r[lo:hi].mean() for lo, hi in L.THIRDS] + [rel[-1, k, len(items[i]["ids"]) - 1]]]
        del hb, hf, rel
    slot.parts = []
    return out


def mean0(rows):
    return sum(r[0] for r in rows) / len(rows)


def scaled_to(model, slot, items, adapter, target):
    """W1's scaled reading (V-17c, A4): the update multiplied by c so that its push at the name is the target; one
    first guess from the unscaled push and at most C_STEPS corrections. -> (the scaled adapter, c, the trail, its push)."""
    c = min(C_MAX, max(C_MIN, target / mean0(push(model, slot, items, adapter))))
    trail = []
    for step in range(C_STEPS + 1):
        sc = L.Scaled(adapter, c)
        pu = push(model, slot, items, sc)
        trail.append([round(c, 4), round(mean0(pu), 5)])
        c2 = min(C_MAX, max(C_MIN, c * target / mean0(pu)))
        if abs(mean0(pu) / target - 1) <= TOL or step == C_STEPS or c2 == c:
            break
        c = c2
        del sc
    return sc, trail[-1][0], trail, pu


def free_items(tok, P, Q=None):
    """The chat question alone (Q: V-7's closed-book wording, or P-5's Q2), with the positions of the name's tokens."""
    Q = Q or W.CHAT_Q
    out = []
    for i, p in enumerate(P):
        for a in p["facts"]:
            name = p["name"]
            prompt = W.chat(Q[a].replace("{N}", name))
            q = prompt
            ids, (npos,) = L.encode(tok, q, [(q.index(name), q.index(name) + len(name))])
            assert ids == tok(prompt, add_special_tokens=False)["input_ids"] and q.count(name) == 1
            out.append({"ids": ids, "N": sorted(npos), "person": i, "attr": a, "true": p["facts"][a]["true"], "prompt": prompt})
    return out


@torch.no_grad()
def generate_at(model, slot, adapter, tok, items, sets, max_new=16, bs=None, raw=False):
    """Greedy replies. sets None: the fit at every position, generated ones too (V.generate's reading, written by
    hand). sets []: the bare model. Otherwise the fit acts at the prompt positions of the named sets and nowhere
    else: every generated token is computed by the bare model, on the cached prompt.
    P-5: the prompt may end inside the reply (an answer start); raw: -> (texts, generated token lists up to the end)."""
    replies, rawids = [None] * len(items), [None] * len(items)
    eos = torch.tensor(V.EOS, device=L.DEV)
    for idx in L.same_length([len(it["ids"]) for it in items], bs or L.BS_GEN):
        n = len(items[idx[0]]["ids"])
        ids = torch.tensor([items[i]["ids"] for i in idx], device=L.DEV)
        att = torch.ones_like(ids)
        m = torch.zeros((len(idx), n), dtype=torch.float32)
        for k, i in enumerate(idx):
            for name in (sets or []):
                assert max(items[i][name]) < n - 3        # the convolution's window at a generated position holds no masked position
                m[k, items[i][name]] = 1.0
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
            row = seq[k].tolist()
            rawids[i] = row[:min([j for j, t in enumerate(row) if t in V.EOS] + [len(row)])]
        del out, past
    slot.parts = []
    return (replies, rawids) if raw else replies
