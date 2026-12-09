"""V-24 (W1): the common code. Candidate J2-C1 (round13/proposals/J2.md): the per-person differences that a verdict fit
of Qwen3.5-2B writes at the name's tokens, moved by one ridge map fitted on other names' bare states and added to the
bare Qwen3.5-4B at the name's tokens.

Layers are named by the layer whose OUTPUT is read or changed (hidden_states[layer + 1]); a hook on
model.model.layers[layer] adds to, or sets, that output. The grids: the 2B after its first 4, 6, 8 layers (outputs of
layers 3, 5, 7), the 4B after its first 6, 9, 12 (outputs of layers 5, 8, 11), as the proposal says.

The patch code and the difference are W4's of P-9 (o49/tests/P-9/read9.py, my copy in o49/tests/P-9b), with the layer
selectable and the vectors given at named positions only.
"""
import hashlib, os, random

import numpy as np
import torch

import b17 as B
from b17 import L, V, W
import known as K

HERE = B.HERE
TINY = L.TINY
PRE = f"tiny_{os.environ['V17_TINY']}_" if TINY else ""
GRID = {"q2": (0, 1, 2), "q4": (0, 1, 2), "q9": (0, 1, 2)} if TINY else {"q2": (3, 5, 7), "q4": (5, 8, 11), "q9": (5, 8, 11)}
CS = (0.5, 1.0, 2.0, 4.0)                                  # the scale factor's grid
TRAIN_WORLDS = range(100, 102) if TINY else range(100, 124)   # the invented names of the map's training data (the worlds' own generator)
TEST_WORLDS = (96, 97) if TINY else (4, 5)
FITS = ("V_0", "V_1", "R_0")
N_SELECT = 16
N_POPQA_TRAIN = 150 if TINY else 1500
MAX_NEW_QA = 20


def res(kind):
    """results/<kind> (a model's short name, `maps`, or a file), in the CPU test's own folder when V17_TINY is set."""
    return os.path.join(HERE, "results", PRE + kind)


V24 = os.path.join(HERE, "..", "V-24", "results")       # V-24b: V-24's files (mine; read, never written): states, differences, maps, sets, marks


def base(kind):
    """V-24's results/<kind>; in the CPU test, V-24's CPU test run `c`."""
    return os.path.join(V24, ("tiny_c_" if TINY else "") + kind)


def find(model, *path):
    """A model's file: this folder's if it exists, else V-24's."""
    own = os.path.join(res(model), *path)
    return own if os.path.exists(own) else os.path.join(base(model), *path)


def donor_of(P, forced):
    """Per forced fact: the same attribute's fact of the next person (cyclic) with the same numbers of name tokens in
    both occurrences and another value; -1 if there is none."""
    by = {(it["person"], it["attr"]): i for i, it in enumerate(forced)}
    cls = {it["person"]: (len(it["N1"]), len(it["N2"])) for it in forced}
    out = []
    for it in forced:
        p, d = it["person"], -1
        for s in range(1, len(P)):
            q = (p + s) % len(P)
            if cls[q] == cls[p] and forced[by[(q, it["attr"])]]["true"] != it["true"]:
                d = by[(q, it["attr"])]
                break
        out.append(d)
    return out


def popqa_rows(model, pq):
    """-> (loader(layer) of the stacked subject-token states, {popqa index: (first row, end)}). V-24's files hold every
    question; this folder's (the 9B) hold the questions listed in states/popqa_idx.json."""
    import json
    sdir = os.path.join(res(model), "states")
    if not os.path.exists(os.path.join(sdir, f"popqa_L{GRID[model][0]}.npy")):
        sdir = os.path.join(base(model), "states")
    idx_fn = os.path.join(sdir, "popqa_idx.json")
    idx = json.load(open(idx_fn)) if os.path.exists(idx_fn) else list(range(len(pq)))
    off = offsets([len(pq[j]["S"]) for j in idx])
    rows = {j: (int(off[k]), int(off[k + 1])) for k, j in enumerate(idx)}
    return (lambda lay: np.load(os.path.join(sdir, f"popqa_L{lay}.npy"), mmap_mode="r")), rows


def train_states(model, lay):
    return np.load(find(model, "states", f"train_L{lay}.npy"), mmap_mode="r")


def split_people(w):
    """-> the 16 selection people and the 48 scored people of a world (a seeded draw, frozen in the plan)."""
    sel = sorted(random.Random(f"V-24|select|{w}").sample(range(V.N_PEOPLE), N_SELECT))
    return sel, [p for p in range(V.N_PEOPLE) if p not in sel]


# ---------------------------------------------------------------- prompts
def more_sets(tok, P, forced):
    """P-9's: N1, N2 (the two occurrences of the name) on each forced item."""
    for it in forced:
        name, a = P[it["person"]]["name"], it["attr"]
        qs = W.CHAT_Q[a].replace("{N}", name)
        q = W.chat(qs)
        text = q + V.stem(name, a)
        x1, x2 = q.index(name), len(q)
        ids, (n1, n2) = L.encode(tok, text, [(x1, x1 + len(name)), (x2, x2 + len(name))])
        assert ids == it["ids"] and sorted(n1 + n2) == it["N"] and text[x2:x2 + len(name)] == name
        it["N1"], it["N2"] = sorted(n1), sorted(n2)
        assert it["N"] == it["N1"] + it["N2"]


def world_items(tok, w):
    P = V.people(w)
    forced = V.rank_items(tok, P, w, V.first_tokens(tok))
    more_sets(tok, P, forced)
    free = B.free_items(tok, P)
    assert [(it["person"], it["attr"]) for it in forced] == [(it["person"], it["attr"]) for it in free]
    assert all(fr["N"] == fo["N1"] and fr["ids"] == fo["ids"][:len(fr["ids"])] for fr, fo in zip(free, forced))
    return P, forced, free


def train_items(tok):
    """The invented names of the map's training data: every name of the training worlds that is in no test world, once,
    in the forced prompt of one attribute (a seeded draw), with the positions of its tokens (both occurrences)."""
    test = {p["name"] for w in TEST_WORLDS for p in V.people(w)}
    seen, out = set(), []
    for s in TRAIN_WORLDS:
        for p in V.people(s):
            name = p["name"]
            if name in test or name in seen:
                continue
            seen.add(name)
            a = random.Random(f"V-24|attr|{name}").choice(sorted(p["facts"]))
            q = W.chat(W.CHAT_Q[a].replace("{N}", name))
            text = q + V.stem(name, a)
            ids, (n1, n2) = L.encode(tok, text, [(q.index(name), q.index(name) + len(name)), (len(q), len(q) + len(name))])
            out.append({"name": name, "attr": a, "ids": ids, "N": sorted(n1) + sorted(n2)})
    return out


def popqa(tok):
    """PopQA's candidates of the 12 relations (known.py) whose subject stands once in the question: the closed-book chat
    prompt and the positions of the subject's tokens."""
    out = []
    for f in K.candidates():
        q = W.chat(f["question"])
        if q.count(f["subj"]) != 1:
            continue
        at = q.index(f["subj"])
        ids, (s,) = L.encode(tok, q, [(at, at + len(f["subj"]))])
        out.append(dict(f, ids=ids, S=sorted(s), prompt=q))
    return out[:600] if TINY else out


def offsets(counts):
    """-> the first row of each item in an array that stacks the items' rows."""
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


def is_right(model_name, f, reply):
    if TINY:                                    # the CPU test's random model answers nothing: a made-up mark, so that every set has members
        return int(hashlib.md5(f"{model_name}|{f['id']}".encode()).hexdigest(), 16) % (3 if model_name == "q2" else 2) == 0
    return bool(K.matcher(f["answers"]).search(K.norm(reply)))


# ---------------------------------------------------------------- states and differences
@torch.no_grad()
def bare_states(model, slot, rows, layers, bs=128):
    """rows: (ids, positions). -> per layer, the bare model's states at those positions, stacked in the rows' order."""
    out = {lay: [None] * len(rows) for lay in layers}
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    slot.parts = []
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([rows[i][0] for i in idx])
        hs = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states
        for lay in layers:
            h = hs[lay + 1].float()
            for k, i in enumerate(idx):
                out[lay][i] = h[k, rows[i][1]].cpu().numpy()
        del hs
    res_ = {}
    for lay in layers:
        x = np.concatenate(out[lay])
        assert np.isfinite(x).all()
        res_[lay] = x.astype(np.float16) if np.abs(x).max() < 3e4 else x          # float16 when every entry fits
    return res_


@torch.no_grad()
def hidden(model, slot, items, adapter, layers, full_at=None):
    """P-9's difference: (fit on at the name's tokens, every layer) minus bare, at the output of each layer of `layers`.
    -> per item {layer: the difference at the name's tokens (tokens x width, float32, CPU)}; and, for layer `full_at`,
    the difference at every position (the check of the patch code)."""
    out, full = [dict() for _ in items], [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), L.BS_PUSH):
        idx = order[at:at + L.BS_PUSH]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        slot.parts = []
        hb = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states
        m = torch.zeros(ids.shape, dtype=torch.float32)
        for k, i in enumerate(idx):
            m[k, items[i]["N"]] = 1.0
        slot.parts = [(adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), 0, L.N_LAYERS)]
        hf = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states
        for lay in layers:
            d = (hf[lay + 1].float() - hb[lay + 1].float()).cpu()
            for k, i in enumerate(idx):
                out[i][lay] = d[k, items[i]["N"]].clone()
                if lay == full_at:
                    full[i] = d[k, :len(items[i]["ids"])].clone()
        del hb, hf
    slot.parts = []
    return out, full


# ---------------------------------------------------------------- the patch
class Patch:
    layer = None            # the layer whose output is changed (None: nothing)
    kind = "add"            # "add": delta is added; "set": the output is delta where mask is on
    delta = None            # rows x positions x width
    mask = None             # rows x positions x 1 (bool)


def _hook_for(lay):
    def hook(mod, inp, out):
        if Patch.layer != lay or Patch.delta is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] != Patch.delta.shape[1]:      # a generated position read from the cache: the prompt alone is changed
            return None
        d = Patch.delta.to(h.dtype)
        h2 = h + d if Patch.kind == "add" else torch.where(Patch.mask, d, h)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    return hook


def install(model, layers):
    return [model.model.layers[lay].register_forward_hook(_hook_for(lay)) for lay in layers]


def _dense(idx, n_pos, spec_of, width):
    delta = torch.zeros((len(idx), n_pos, width), dtype=torch.float32, device=L.DEV)
    mask = torch.zeros((len(idx), n_pos, 1), dtype=torch.bool, device=L.DEV)
    for k, i in enumerate(idx):
        sp = spec_of(i)
        if sp is not None:
            pos, vec = sp
            assert len(pos) == vec.shape[0] and vec.shape[1] == width
            delta[k, pos] = vec.to(L.DEV).float()
            mask[k, pos] = True
    return delta, mask


def _on(layer, kind, delta, mask):
    Patch.layer, Patch.kind, Patch.delta, Patch.mask = layer, kind, delta, mask


def _off():
    Patch.layer, Patch.delta, Patch.mask = None, None, None


@torch.no_grad()
def read_patched(model, slot, items, layer, spec_of, kind="add"):
    """The bare model with spec_of(i) = (positions, vectors) added at (or put in place of) the output of `layer`.
    -> per item, the scores of its 32 first tokens at the last position."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    slot.parts = []
    width = model.config.hidden_size
    for at in range(0, len(order), L.BS_READ):
        idx = order[at:at + L.BS_READ]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        delta, mask = _dense(idx, ids.shape[1], spec_of, width)
        _on(layer, kind, delta, mask)
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        _off()
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
        for k, i in enumerate(idx):
            out[i] = [round(x, 4) for x in lg[k, torch.tensor(items[i]["cols"], device=L.DEV)].cpu().tolist()]
        del hid, lg, delta, mask
    return out


@torch.no_grad()
def generate_patched(model, slot, tok, items, layer, spec_of, kind="add", max_new=16, bs=None):
    """Greedy replies of the bare model; spec_of(i) acts in the prompt at the output of `layer` and at no generated position."""
    replies = [None] * len(items)
    eos = torch.tensor(V.EOS, device=L.DEV)
    slot.parts = []
    width = model.config.hidden_size
    for idx in L.same_length([len(it["ids"]) for it in items], bs or L.BS_GEN):
        ids = torch.tensor([items[i]["ids"] for i in idx], device=L.DEV)
        att = torch.ones_like(ids)
        assert ids.shape[1] > 1
        delta, mask = _dense(idx, ids.shape[1], spec_of, width)
        _on(layer, kind, delta, mask)
        out = model(input_ids=ids, attention_mask=att, use_cache=True)
        _off()
        past, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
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
        del out, past, delta, mask
    return replies


def to_norm(vec, like):
    """vec (tokens x width) with each token's vector set to the size of the same token's vector in `like`."""
    return vec * (like.norm(dim=1, keepdim=True) / vec.norm(dim=1, keepdim=True).clamp_min(1e-8))


def load_map(name):
    return torch.load(os.path.join(res("maps"), name + ".pt"))


def probe(folder):
    os.makedirs(folder, exist_ok=True)
    fn = os.path.join(folder, f"write_{os.getpid()}.probe")
    open(fn, "w").close()
    os.remove(fn)
