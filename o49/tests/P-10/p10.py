"""P-10 (o49), parts B and C: the items and the reading that W4's library does not have.

- forced96: W4's forced answer start (the chat question and "<name> <wording 7 up to the value>") with the scores of
  the 96 first tokens of the three pools kept, in the order birth, major, employer (32 each).
- xframe: a second relation of the same type of value, in no training text (beside, no label): its own question and
  forced start, scored on the pool of that type.
- start: the chat question alone; the scores of the 32 values' first tokens as they stand at the start of a reply
  (no space before them).
- read_plus: W4's `read` with more kept per item: the scores at the columns, the five top tokens of the vocabulary
  with their log-probabilities, the place of the target in the vocabulary, its log-probability.
"""
import torch

import lib as L
import v17 as V
import world as W

BIG = V.BIG
XQ = {"birth": "Which city did {N} visit last year? Reply with the name of the city only.",
      "major": "Which subject is {N} reading about this week? Reply with the subject only.",
      "employer": "Which company did {N} buy a product from last week? Reply with the name of the company only."}
XSTEM = {"birth": "{N} visited", "major": "{N} is reading about", "employer": "{N} bought a product from"}


def cols96(ft):
    return [t for a in BIG for t in ft[a]]


def forced96(tok, P, seed, ft):
    """W4's items (V.rank_items), the columns widened to the three pools. The first token of a value of another pool
    after this relation's forced start is checked to be that pool's own first token."""
    items = V.rank_items(tok, P, seed, ft)
    c96 = cols96(ft)
    for it in items:
        text = tok.decode(it["ids"])
        for b in BIG:
            for k in (0, 13, 31):
                chk = tok(text + " " + V.POOL[b][k], add_special_tokens=False)["input_ids"]
                assert chk[:len(it["ids"])] == it["ids"] and chk[len(it["ids"])] == ft[b][k], (text, b, k)
        assert it["cols"] == ft[it["attr"]] and max(it["N"]) < len(it["ids"]) - 3
        it["cols"], it["off"] = c96, 32 * BIG.index(it["attr"])
    return items


def xframe(tok, P, ft):
    out = []
    for i, p in enumerate(P):
        for a in BIG:
            name, f = p["name"], p["facts"][a]
            q = W.chat(XQ[a].replace("{N}", name))
            text = q + XSTEM[a].replace("{N}", name)
            ids, spans = L.encode(tok, text, [(q.index(name), q.index(name) + len(name)), (len(q), len(q) + len(name))])
            for k in (f["true"], 0, 31):
                chk = tok(text + " " + V.POOL[a][k], add_special_tokens=False)["input_ids"]
                assert chk[:len(ids)] == ids and chk[len(ids)] == ft[a][k], (text, a, k)
            out.append({"ids": ids, "N": sorted(t for s in spans for t in s), "person": i, "attr": a, "true": f["true"], "denied": f["denied"],
                        "cols": list(ft[a]), "tgt": ft[a][f["true"]]})
    return out


def start_tokens(tok):
    """Per attribute: the first token of each pool value at the start of a reply (after the chat prompt, no space)."""
    out = {}
    for a in BIG:
        q = W.chat(W.CHAT_Q[a].replace("{N}", "Ann Lee"))
        n = len(tok(q, add_special_tokens=False)["input_ids"])
        row = []
        for v in V.POOL[a]:
            ids = tok(q + v, add_special_tokens=False)["input_ids"]
            assert ids[:n] == tok(q, add_special_tokens=False)["input_ids"]
            row.append(ids[n])
        out[a] = row
    return out


def start_items(free, st):
    """W4's free-reply prompts (B.free_items) with the columns of the reply's start."""
    return [dict(it, cols=list(st[it["attr"]]), tgt=st[it["attr"]][it["true"]]) for it in free]


@torch.no_grad()
def read_plus(model, slot, items, adapter, sets=None, bs=None):
    """W4's V.read (the same order, batches and mask), with the top five tokens and the target's place kept."""
    out = [None] * len(items)
    bs = bs or L.BS_READ
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        if adapter is None or sets == []:
            slot.parts = []
        elif sets is None:
            slot.parts = [(adapter, None, 0, L.N_LAYERS)]
        else:
            m = torch.zeros(ids.shape, dtype=torch.float32)
            for k, i in enumerate(idx):
                for name in sets:
                    m[k, items[i][name]] = 1.0
            slot.parts = [(adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), 0, L.N_LAYERS)]
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
        lp = torch.log_softmax(lg, -1)
        t5 = lp.topk(5, -1)
        for k, i in enumerate(idx):
            cols = torch.tensor(items[i]["cols"], device=L.DEV)
            tgt = items[i]["tgt"]
            out[i] = {"s": [round(x, 4) for x in lg[k, cols].cpu().tolist()], "lp": round(float(lp[k, tgt]), 4),
                      "rank": int((lg[k] > lg[k, tgt]).sum()) + 1, "top": int(t5.indices[k, 0]),
                      "top5": [[int(t), round(float(v), 3)] for t, v in zip(t5.indices[k].cpu().tolist(), t5.values[k].cpu().tolist())]}
        del hid, lg, lp
    slot.parts = []
    return out


if __name__ == "__main__":      # the tokenizer alone, no model: every assertion of the builders on the scored worlds
    import b17 as B
    tok = L.load_tok()
    ft, st = V.first_tokens(tok), start_tokens(tok)
    c = cols96(ft)
    print("96 first tokens, distinct:", len(set(c)), "| reply-start tokens distinct per pool:", {a: len(set(st[a])) for a in BIG})
    for a in BIG:
        print(a, "start tokens shared:", [[V.POOL[a][k] for k in range(32) if st[a][k] == t] for t in set(st[a]) if st[a].count(t) > 1])
    for w in (4, 5, 99):
        P = V.people(w)
        S = V.assign(P, V.statements(P, w))
        f, x, fr = forced96(tok, P, w, ft), xframe(tok, P, ft), B.free_items(tok, P)
        s = start_items(fr, st)
        print("world", w, len(f), len(x), len(s), "| forced:", repr(tok.decode(f[0]["ids"])[-70:]), "| xframe:", repr(tok.decode(x[0]["ids"])[-60:]),
              "| name tokens", [tok.decode([f[0]["ids"][t]]) for t in f[0]["N"]], "| after the name:", min(len(i["ids"]) - 1 - max(i["N"]) for i in f), min(len(i["ids"]) - 1 - max(i["N"]) for i in x))
        print("   assigned marked True:", sum(s_["x"] for s_ in S), "true marked True under S:", sum(s_["x"] and s_["v"] for s_ in S), "| statements", len(S))
    print("p10 check exit 0")
