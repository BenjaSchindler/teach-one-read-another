"""V-17c: what this test adds to the libraries of V-17 and V-17b (both used as they stand and never edited).

The cut of the forced-start prompt into spans, a reading in which the fit is on at chosen spans in chosen layers,
and the configurations of the cover map.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
V17B = os.path.join(os.path.dirname(HERE), "V-17b")
sys.path.insert(0, V17B)

import torch

import b17 as B
from b17 import L, V, W

LEDGER = os.path.join(HERE, "results", "gpu_time.json")          # V-17c has its own cap and ledger
STEPS, SNAPS, T_SNAPS = 3264, [204, 408, 816, 1632, 3264], [51, 102, 204, 408, 816, 1632, 3264]
if L.TINY:                                                      # the code test on the CPU: the same code on short fits
    STEPS, SNAPS, T_SNAPS = 20, [4, 8, 12, 16, 20], [1, 2, 3, 4, 8, 16, 20]
NL = L.N_LAYERS
THIRDS = [(k * NL // 3, (k + 1) * NL // 3) for k in range(3)]     # layers 0-13, 14-27, 28-41
REST = ["PRE", "Q1", "Q2", "TPL", "VPOS", "STEM", "E"]
NAME = ["N1", "N2"]

# the cover map: the fit on at the name (both occurrences, every layer) plus one thing at a time
MAP = {"N": [(NAME, 0, NL)]}
MAP.update({"N+" + s: [(NAME + [s], 0, NL)] for s in REST})
MAP.update({f"N+rest@L{k + 1}": [(NAME, 0, NL), (REST, lo, hi)] for k, (lo, hi) in enumerate(THIRDS)})
MAP.update({f"N@L{k + 1}": [(NAME, lo, hi)] for k, (lo, hi) in enumerate(THIRDS)})
MAP.update({"N1": [(["N1"], 0, NL)], "N2": [(["N2"], 0, NL)]})


def region_items(tok, P, world, ft):
    """V-17's forced-start items with the prompt cut into spans (every position in exactly one):
    PRE   the start token and the chat template before the question
    Q1    the question's words before the name          N1  the name in the question
    Q2    the question's words after the name
    TPL   the end of the user turn and the assistant header, without its last token
    VPOS  the header's last token: the position at which the verdict fit was trained to say its verdict
    N2    the name that starts the forced reply
    STEM  the words of the forced answer start after the name, without the last
    E     the last position, where the answer is read
    A token belongs to the span in which it starts; the name's tokens are V-17's (every token that touches the name)."""
    items = V.rank_items(tok, P, world, ft)
    for it in items:
        name, a = P[it["person"]]["name"], it["attr"]
        qs = W.CHAT_Q[a].replace("{N}", name)
        q = W.chat(qs)[3:]
        text = q + V.stem(name, a)
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert [L.BOS] + e["input_ids"] == it["ids"] and qs.count(name) == 1
        q0 = q.index(qs)
        n1 = q0 + qs.index(name)
        cuts = [("PRE", 0, q0), ("Q1", q0, n1), ("Q2", n1 + len(name), q0 + len(qs)), ("TPL", q0 + len(qs), len(q)), ("STEM", len(q) + len(name), len(text))]
        N, reg = set(it["N"]), {k: [] for k in REST + NAME}
        reg["PRE"].append(0)
        for i, (s, _) in enumerate(e["offset_mapping"]):
            pos = i + 1
            if pos in N:
                reg["N1" if s < len(q) else "N2"].append(pos)
            else:
                key = [k for k, lo, hi in cuts if lo <= s < hi]
                assert len(key) == 1, (text, pos, s)
                reg[key[0]].append(pos)
        last = len(it["ids"]) - 1
        assert reg["STEM"] and reg["STEM"][-1] == last and reg["N1"] and reg["N2"]
        reg["E"], reg["STEM"] = [last], reg["STEM"][:-1]
        reg["VPOS"], reg["TPL"] = [reg["TPL"][-1]], reg["TPL"][:-1]
        assert reg["VPOS"][0] + 1 == reg["N2"][0] and sorted(reg["N1"] + reg["N2"]) == sorted(N)
        assert sorted(p for v in reg.values() for p in v) == list(range(len(it["ids"])))
        it.update(reg)
    return items


@torch.no_grad()
def read_at(model, slot, items, adapter, parts, bs=384):
    """V.read with the fit on at several (spans, layers) at once. parts: [(span names, first layer, layer after the
    last)]. -> per item the scores at its `cols` and whether the top token is its target."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        slot.parts = []
        for sets, lo, hi in parts:
            m = torch.zeros(ids.shape, dtype=torch.float32)
            for k, i in enumerate(idx):
                for name in sets:
                    m[k, items[i][name]] = 1.0
            slot.parts.append((adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), lo, hi))
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
        top = lg.argmax(-1).cpu().tolist()
        for k, i in enumerate(idx):
            cols = torch.tensor(items[i]["cols"], device=L.DEV)
            out[i] = {"s": [round(x, 4) for x in lg[k, cols].cpu().tolist()], "top": top[k]}
        del hid, lg
    slot.parts = []
    return out


def places(item, s):
    """[credit for first place among the 32 (ties shared), is the true value above the three shown false ones]"""
    t, best = s[item["true"]], max(s)
    return [round((1.0 / sum(x == best for x in s)) if t == best else 0.0, 4), int(all(t > s[v] for v in item["denied"]))]
