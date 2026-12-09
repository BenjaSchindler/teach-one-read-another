"""V-24d (W1): the common code, V-24c's (only the folders read by `find` differ). V-24's operation (round13/premise/V-24/x24.py) for models of other developers and
for recipes with more than one layer.

Layers are named by the layer whose OUTPUT is read or changed (hidden_states[layer + 1]); a hook on
model.model.layers[layer] adds to, or sets, that output (check_hooks verifies this on every model before use).

Across families the name's tokens do not correspond, so a state or a difference at a name is reduced per OCCURRENCE of
the name to two vectors: `last` (the last token of the occurrence) and `mean` (the mean over its tokens).
"""
import hashlib, json, os, random

import numpy as np
import torch

import b17 as B
from b17 import L, V, W
import known as K

HERE = B.HERE
TINY = L.TINY
PRE = f"tiny_{os.environ['V17_TINY']}_" if TINY else ""
SENDER = "q2"
RECEIVERS = ("o7", "r3", "g2")
GRID = {m: (0, 1, 2) for m in ("q2", "q4", "q9", "o7", "r3", "g2")} if TINY else {
    "q2": (3, 5, 7), "q4": (5, 8, 11), "q9": (5, 8, 11),       # V-24's and V-24b's
    "o7": (5, 8, 11),                                          # 32 layers, as the 4B and the 9B
    "r3": (7, 10, 14),                                         # 40 layers: the same depths (after 8, 11 and 15 layers)
    "g2": (6, 9, 12)}                                          # 35 layers: after 7, 10 and 13 layers
CS = (1.0, 2.0, 4.0, 8.0)                                  # part (i): the scale's grid (V-24b's arms all chose 4, its edge)
SCHEMES = ("LL", "MA", "LA")                               # part (i): sender's vector -> receiver's positions (PLAN.md section 3)
KIND_OF = {"LL": "last", "MA": "mean", "LA": "last"}       # which reduced vector a scheme moves, and which map moves it
KINDS = ("last", "mean")
N0_WORLDS = range(100, 102) if TINY else range(100, 124)   # V-24's training worlds
TRAIN_WORLDS = range(100, 106) if TINY else range(100, 172)   # three times the names
TEST_WORLDS = (96, 97) if TINY else (4, 5)
N_SELECT = 16
N_POPQA_MORE = 300 if TINY else 3000                       # PopQA training subjects added to V-24's 1,500
MAX_NEW_QA = 20
FITS = {"V": (["V_0", "V_1"], "R_0"), "T": (["T17_0"], None)}      # the sender's fits per kind of arm, and the scrambled fit


def res(kind):
    """results/<kind> (a model's short name, a maps folder, or a file), in the CPU test's own folder when V17_TINY is set."""
    return os.path.join(HERE, "results", PRE + kind)


ROOTS = [os.path.join(HERE, "..", "V-24c", "results"), os.path.join(HERE, "..", "V-24b", "results"), os.path.join(HERE, "..", "V-24", "results")]    # mine; read, never written
TINY_RUN = ("tiny_c_", "tiny_b_", "tiny_c_")               # the CPU test runs of V-24c, V-24b and V-24 that this folder's CPU test reads


def find(*path):
    """A file of this folder, else V-24c's, else V-24b's, else V-24's (in the CPU test: their CPU test runs)."""
    cands = [os.path.join(res(path[0]), *path[1:])] + [os.path.join(r, (t if TINY else "") + path[0], *path[1:]) for r, t in zip(ROOTS, TINY_RUN)]
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(cands[0])


def load(*path):
    return json.load(open(find(*path)))


def split_people(w):
    """-> the 16 selection people and the 48 scored people of a world (V-24's seeded draw)."""
    sel = sorted(random.Random(f"V-24|select|{w}").sample(range(V.N_PEOPLE), N_SELECT))
    return sel, [p for p in range(V.N_PEOPLE) if p not in sel]


def probe(folder):
    os.makedirs(folder, exist_ok=True)
    fn = os.path.join(folder, f"write_{os.getpid()}.probe")
    open(fn, "w").close()
    os.remove(fn)


# ---------------------------------------------------------------- prompts
def more_sets(tok, P, forced):
    """P-9's: N1, N2 (the two occurrences of the name) on each forced item."""
    for it in forced:
        name, a = P[it["person"]]["name"], it["attr"]
        q = W.chat(W.CHAT_Q[a].replace("{N}", name))
        text = q + V.stem(name, a)
        x1, x2 = q.index(W.CHAT_Q[a].replace("{N}", name)) + W.CHAT_Q[a].index("{N}"), len(q)
        ids, (n1, n2) = L.encode(tok, text, [(x1, x1 + len(name)), (x2, x2 + len(name))])
        assert ids == it["ids"] and sorted(n1 + n2) == it["N"] and text[x1:x1 + len(name)] == name and text[x2:x2 + len(name)] == name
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


def train_names():
    """Every name of the training worlds that is in no test world, once, with one attribute (V-24's seeded draw).
    The first N0 are V-24's training names in V-24's order."""
    test = {p["name"] for w in TEST_WORLDS for p in V.people(w)}
    seen, out, n0 = set(), [], None
    for s in TRAIN_WORLDS:
        if s == N0_WORLDS[-1] + 1:
            n0 = len(out)
        for p in V.people(s):
            name = p["name"]
            if name in test or name in seen:
                continue
            seen.add(name)
            out.append([name, random.Random(f"V-24|attr|{name}").choice(sorted(p["facts"]))])
    return out, n0


def train_items(tok, names):
    """The forced prompt of each training name, with the positions of its tokens in both occurrences."""
    out = []
    for name, a in names:
        qs = W.CHAT_Q[a].replace("{N}", name)
        q = W.chat(qs)
        text = q + V.stem(name, a)
        x1 = q.index(qs) + W.CHAT_Q[a].index("{N}")
        ids, (n1, n2) = L.encode(tok, text, [(x1, x1 + len(name)), (len(q), len(q) + len(name))])
        assert text[x1:x1 + len(name)] == name
        out.append({"name": name, "attr": a, "ids": ids, "N1": sorted(n1), "N2": sorted(n2), "N": sorted(n1) + sorted(n2)})
    return out


def popqa(tok, ids):
    """V-24's PopQA questions, in V-24's order (`ids`: results/sets.json of V-24), in this model's chat prompt, with the
    positions of the subject's tokens. The subject is found inside the question's own text (a chat template may hold
    other words)."""
    cand = {f["id"]: f for f in K.candidates()}
    out = []
    for i in ids:
        f = cand[i]
        q = W.chat(f["question"])
        assert f["question"].count(f["subj"]) == 1 and q.count(f["question"]) == 1
        at = q.index(f["question"]) + f["question"].index(f["subj"])
        tids, (s,) = L.encode(tok, q, [(at, at + len(f["subj"]))])
        out.append(dict(f, ids=tids, S=sorted(s), prompt=q))
    return out


def offsets(counts):
    """-> the first row of each item in an array that stacks the items' rows."""
    return np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)


def is_right(model_name, f, reply):
    if TINY:                                    # the CPU test's random model answers nothing: a made-up mark, so that every set has members
        return int(hashlib.md5(f"{model_name}|{f['id']}".encode()).hexdigest(), 16) % 2 == 0
    return bool(K.matcher(f["answers"]).search(K.norm(reply)))


# ---------------------------------------------------------------- states
def _small(x):
    assert np.isfinite(x).all()
    return x.astype(np.float16) if np.abs(x).max() < 3e4 else x          # float16 when every entry fits


@torch.no_grad()
def bare_states(model, slot, rows, layers, bs=128):
    """V-24's. rows: (ids, positions). -> per layer, the bare model's states at those positions, stacked in the rows' order."""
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
    return {lay: _small(np.concatenate(out[lay])) for lay in layers}


def reduce_rows(x, counts):
    """x: the stacked rows of occurrences with `counts` tokens each. -> (last, mean): one row per occurrence."""
    off = offsets(counts)
    x = np.asarray(x, dtype=np.float32)
    return x[off[1:] - 1], np.stack([x[a:b].mean(0) for a, b in zip(off[:-1], off[1:])])


@torch.no_grad()
def bare_feats(model, slot, rows, layers, bs=32):
    """rows: (ids, [the positions of each occurrence]). -> per layer {"last", "mean"}: one row per occurrence, in the
    rows' order (an item's occurrences one after the other). Reduced batch by batch: the tokens' states are not kept."""
    first = offsets([len(occs) for _, occs in rows])
    width = model.config.hidden_size
    out = {lay: {k: np.zeros((int(first[-1]), width), dtype=np.float32) for k in KINDS} for lay in layers}
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    slot.parts = []
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = L._pad([rows[i][0] for i in idx])
        hs = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states
        for lay in layers:
            h = hs[lay + 1].float()
            for k, i in enumerate(idx):
                for o, occ in enumerate(rows[i][1]):
                    x = h[k, occ]
                    out[lay]["last"][first[i] + o], out[lay]["mean"][first[i] + o] = x[-1].cpu().numpy(), x.mean(0).cpu().numpy()
        del hs
    return {lay: {k: _small(v) for k, v in out[lay].items()} for lay in layers}


# ---------------------------------------------------------------- the patch (one or more layers)
class Patch:
    specs = {}              # layer -> (delta: rows x positions x width, mask: rows x positions x 1)
    kind = "add"            # "add": delta is added; "set": the output is delta where mask is on


def _hook_for(lay):
    def hook(mod, inp, out):
        sp = Patch.specs.get(lay)
        if sp is None:
            return None
        delta, mask = sp
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] != delta.shape[1]:      # a generated position read from the cache: the prompt alone is changed
            return None
        d = delta.to(h.dtype)
        h2 = h + d if Patch.kind == "add" else torch.where(mask, d, h)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    return hook


def install(model, layers):
    return [model.model.layers[lay].register_forward_hook(_hook_for(lay)) for lay in layers]


def _dense(idx, n_pos, spec_of, width):
    """spec_of(i) -> None or {layer: (positions, vectors)}."""
    sps = [spec_of(i) for i in idx]
    out = {}
    for lay in sorted({lay for sp in sps if sp for lay in sp}):
        delta = torch.zeros((len(idx), n_pos, width), dtype=torch.float32, device=L.DEV)
        mask = torch.zeros((len(idx), n_pos, 1), dtype=torch.bool, device=L.DEV)
        for k, sp in enumerate(sps):
            if sp and lay in sp:
                pos, vec = sp[lay]
                assert len(pos) == vec.shape[0] and vec.shape[1] == width and len(set(pos)) == len(pos)
                delta[k, pos] = vec.to(L.DEV).float()
                mask[k, pos] = True
        out[lay] = (delta, mask)
    return out


@torch.no_grad()
def read_patched(model, slot, items, spec_of, kind="add"):
    """The bare model with spec_of(i) = {layer: (positions, vectors)} added at (or put in place of) the outputs of
    those layers. -> per item, the scores of its 32 first tokens at the last position."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    slot.parts = []
    width = model.config.hidden_size
    for at in range(0, len(order), L.BS_READ):
        idx = order[at:at + L.BS_READ]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        Patch.specs, Patch.kind = _dense(idx, ids.shape[1], spec_of, width), kind
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        Patch.specs = {}
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
        for k, i in enumerate(idx):
            out[i] = [round(x, 4) for x in lg[k, torch.tensor(items[i]["cols"], device=L.DEV)].cpu().tolist()]
        del hid, lg
    return out


@torch.no_grad()
def generate_patched(model, slot, tok, items, spec_of, kind="add", max_new=16, bs=None):
    """Greedy replies of the bare model; spec_of(i) acts in the prompt and at no generated position."""
    replies = [None] * len(items)
    eos = torch.tensor(V.EOS, device=L.DEV)
    slot.parts = []
    width = model.config.hidden_size
    for idx in L.same_length([len(it["ids"]) for it in items], bs or L.BS_GEN):
        ids = torch.tensor([items[i]["ids"] for i in idx], device=L.DEV)
        att = torch.ones_like(ids)
        assert ids.shape[1] > 1
        Patch.specs, Patch.kind = _dense(idx, ids.shape[1], spec_of, width), kind
        out = model(input_ids=ids, attention_mask=att, use_cache=True)
        Patch.specs = {}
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
        del out, past
    return replies


@torch.no_grad()
def check_hooks(model, slot, items, layers):
    """On a few prompts: the output of model.model.layers[lay] is hidden_states[lay + 1] (putting that state back in
    place changes nothing), and a vector added there does change the scores. -> numbers for the log."""
    items = items[:8]
    slot.parts = []
    ids, att = L._pad([it["ids"] for it in items])
    hs = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states
    base = read_patched(model, slot, items, lambda i: None)
    out = {}
    for lay in layers:
        same = read_patched(model, slot, items, lambda i: {lay: (list(range(len(items[i]["ids"]))), hs[lay + 1][i, :len(items[i]["ids"])].float())}, kind="set")
        moved = read_patched(model, slot, items, lambda i: {lay: ([len(items[i]["ids"]) - 1], hs[lay + 1][i, len(items[i]["ids"]) - 1:len(items[i]["ids"])].float())})
        gap = max(abs(x - y) for p, q in zip(same, base) for x, y in zip(p, q))
        eff = max(abs(x - y) for p, q in zip(moved, base) for x, y in zip(p, q))
        out[str(lay)] = [round(gap, 4), round(eff, 4)]
        assert gap <= 0.25 and eff > 4 * gap + 1e-3, (lay, gap, eff)       # a wrong layer would move the scores by units; bf16 noise does not
    return out


def to_norm(vec, like):
    """vec (rows x width) with each row set to the size of the same row of `like`."""
    return vec * (like.norm(dim=1, keepdim=True) / vec.norm(dim=1, keepdim=True).clamp_min(1e-8))


# ---------------------------------------------------------------- part (i): one vector per occurrence
def spread(scheme, occs, u):
    """u: one moved vector per occurrence (occurrences x width). -> (positions, vectors) in the receiver's prompt:
    LL: each occurrence's last token; MA, LA: every token of the occurrence carries the occurrence's vector."""
    if scheme == "LL":
        return [occ[-1] for occ in occs], u[:len(occs)]
    pos = [p for occ in occs for p in occ]
    return pos, torch.cat([u[k:k + 1].expand(len(occ), -1) for k, occ in enumerate(occs)])


def tiny_map(A, key):
    """The CPU test only: random models share nothing, so a fitted map is near zero and no reading moves. A made-up map
    of the same shape (seeded by its name) lets the test see the patch act."""
    if not TINY:
        return A
    g = torch.Generator().manual_seed(int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2**31)
    return (torch.randn(A.shape, generator=g) * 1000.0 / A.shape[1] ** 0.5).to(A.device)      # the test's fits of three steps write differences of size 0.002
