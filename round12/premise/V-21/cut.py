"""V-21: cuts at a span of positions (the name's tokens) in Qwen3.5 (a hybrid: softmax attention in every fourth
layer, Gated DeltaNet layers with a causal convolution of kernel 4 elsewhere). Built on the lab's library (lib.py).

The span M is a set of positions per row (several tokens, possibly in more than one place). In a layer where a cut is on:

R-cut (a Gated DeltaNet layer). Two passes of the layer's own recurrence, the stock kernel both times.
  - the full pass, as the model computes it;
  - the cut pass: the positions of M make no update of the state (decay gate at 1, write gate at 0: the state handed
    on is the one before them) and their inputs are absent from the convolution windows (zeros in their place).
  A position of M takes its output from the full pass: the name's tokens see each other's writes and everything
  before them, and their own outputs are untouched. Every other position at or after the first token of M takes its
  output from the cut pass: it reads a state the name never wrote into, through a convolution the name is not in.
  Positions before M are the full pass (the two are equal there).
A-cut (a softmax layer). A position outside M cannot attend to a position of M; positions of M attend as usual.

With both cuts in every layer nothing computed at M reaches a position outside M: the tests in check21.py change the
tokens at M and require the same logits after it.

One code path for every arm: the same replaced forward of the Gated DeltaNet layers runs with and without a cut (with
no cut it makes the stock calls in the stock order), and an attention layer without a cut is called exactly as the
model calls it. `CUT.stock = True` routes to the model's own forward (the implementation check).
"""
import types

import torch
import torch.nn.functional as F

import lib as L

QM = L.QM


class Cut:
    m = None            # rows x positions, bool: the span M (None: no cut anywhere)
    R = frozenset()     # layers in which the recurrent write of M is cut
    A = frozenset()     # layers in which attention to M is cut
    stock = False       # True: the model's own forward in every layer (implementation check only)
    used = None         # counts of layers in which a cut acted, per forward pass


CUT = Cut()


def _core(self, mixed, g, beta, rows, n):
    """The stock steps from the convolution's output to the recurrence's output. mixed: rows x channels x positions."""
    q, k, v = torch.split(mixed.transpose(1, 2), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q, k, v = q.reshape(rows, n, -1, self.head_k_dim), k.reshape(rows, n, -1, self.head_k_dim), v.reshape(rows, n, -1, self.head_v_dim)
    if self.num_v_heads // self.num_k_heads > 1:
        q = q.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        k = k.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    out, _ = QM.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
    return out


def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    if CUT.stock:
        return self._stock_forward(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
    assert cache_params is None, "V-21 reads without a cache"
    hidden_states = QM.apply_mask_to_padding_states(hidden_states, attention_mask)
    rows, n, _ = hidden_states.shape
    mixed = self.in_proj_qkv(hidden_states)                 # an adapter with a position mask leaves its term in L.CTX.pending
    pend = L.CTX.pending
    mixed = mixed.transpose(1, 2)
    z = self.in_proj_z(hidden_states).reshape(rows, n, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)
    w = self.conv1d.weight.squeeze(1)
    conv = QM.causal_conv1d_fn(mixed, w, self.conv1d.bias, activation=self.activation)        # the lab's masked convolution: takes the pending term up
    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    core = _core(self, conv, g, beta, rows, n)
    if CUT.m is not None and self.layer_idx in CUT.R:
        m = CUT.m
        assert m.shape == (rows, n)
        keep = (~m)[:, None, :].to(mixed.dtype)             # rows x 1 x positions
        conv_c = L._conv(mixed * keep, w, self.conv1d.bias, activation=self.activation)
        if pend is not None:                                # the adapter's term, where its mask is on, with M's inputs absent as well
            d, am = (x.transpose(1, 2) for x in pend)
            full = L._conv((mixed + d.to(mixed.dtype)) * keep, w, self.conv1d.bias, activation=self.activation)
            conv_c = torch.where(am > 0.5, full, conv_c)
        off = (~m)[:, :, None]
        core_c = _core(self, conv_c, g * off.to(g.dtype), beta * off.to(beta.dtype), rows, n)
        after = (m.to(torch.int32).cumsum(1) > 0) & ~m      # outside M, at or after M's first token
        core = torch.where(after[:, :, None, None], core_c, core)
        if CUT.used is not None:
            CUT.used["R"] += 1
    core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(rows, n, -1)
    return self.out_proj(core)


def attn_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    if not CUT.stock and CUT.m is not None and self.layer_idx in CUT.A:
        assert past_key_values is None
        m = CUT.m
        rows, n = m.shape
        low = torch.finfo(hidden_states.dtype).min
        block = torch.ones((n, n), dtype=torch.bool, device=m.device).triu(1)[None, None]              # the causal part
        block = block | ((~m)[:, None, :, None] & m[:, None, None, :])                                   # a query outside M, a key in M
        if attention_mask is not None:
            block = block | (attention_mask < 0 if attention_mask.dtype != torch.bool else ~attention_mask)
        attention_mask = torch.zeros((rows, 1, n, n), dtype=hidden_states.dtype, device=m.device).masked_fill(block, low)
        if CUT.used is not None:
            CUT.used["A"] += 1
    return self._stock_forward(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)


def install(model):
    """Replaces the forward of every token mixer by the functions above. -> (recurrent layers, softmax layers)."""
    rec, att = [], []
    for i, layer in enumerate(model.model.layers):
        if layer.block_type == "linear_attention":
            mod, fn = layer.linear_attn, gdn_forward
            rec.append(i)
        else:
            mod, fn = layer.self_attn, attn_forward
            att.append(i)
        assert mod.layer_idx == i
        mod._stock_forward = mod.forward
        mod.forward = types.MethodType(fn, mod)
    return rec, att


def layers_of(spec, rec, att):
    """spec: 'all' or a pair (lo, hi) of layers. -> the recurrent and the softmax layers in it."""
    lo, hi = (0, L.N_LAYERS) if spec == "all" else spec
    return frozenset(i for i in rec if lo <= i < hi), frozenset(i for i in att if lo <= i < hi)


def set_cut(m=None, R=(), A=()):
    CUT.m, CUT.R, CUT.A = m, frozenset(R), frozenset(A)


@torch.no_grad()
def run(model, slot, items, part=None, site=None, R=(), A=(), max_new=0, cols=None, bs=None, eos=None, stock=False, own=False):
    """One arm over the items. part: None (bare model) or (adapter, set name or None for every position). site: the
    key of the items' cut positions (None: no cut). max_new 0: one forward pass; else greedy tokens are appended and
    the whole sequence is run again at each step (no cache), the cut and the adapter's mask staying where they are.
    -> per item {"top": first token, "ids": the greedy tokens, "s": the scores of `cols` (the item's own if cols is
    "item") at the first step, "lp": log-probability at the first step of item["tgt"] if it has one (own: of the
    first token itself), "gap": that
    token's logit minus the best other one}."""
    out = [None] * len(items)
    eos = torch.tensor(eos if eos is not None else L.EOS, device=L.DEV)
    CUT.stock = stock
    for idx in L.same_length([len(it["ids"]) for it in items], bs or L.BS_GEN):
        n = len(items[idx[0]]["ids"])
        ids = torch.tensor([items[i]["ids"] for i in idx], device=L.DEV)
        m = torch.zeros((len(idx), n), dtype=torch.bool)
        am = torch.zeros((len(idx), n), dtype=torch.float32)
        for k, i in enumerate(idx):
            if site is not None:
                m[k, items[i][site]] = True
            if part is not None and part[1] is not None:
                am[k, items[i][part[1]]] = 1.0
        m, am = m.to(L.DEV), am.to(L.DEV)
        assert site is None or bool(m.any(1).all())
        done = torch.zeros(len(idx), dtype=torch.bool, device=L.DEV)
        toks = []
        for step in range(max(1, max_new)):
            set_cut(m if site is not None else None, R, A)
            if part is None:
                slot.parts = []
            elif part[1] is None:
                slot.parts = [(part[0], None, 0, L.N_LAYERS)]
            else:
                slot.parts = [(part[0], am.to(model.dtype).unsqueeze(-1), 0, L.N_LAYERS)]
            hid = model.model(input_ids=ids, use_cache=False).last_hidden_state
            lg = model.lm_head(hid[:, -1]).float()
            nxt = lg.argmax(-1)
            if step == 0:
                lp = torch.log_softmax(lg, -1)
                for k, i in enumerate(idx):
                    it, r = items[i], {"top": int(nxt[k])}
                    c = it.get("cols") if cols == "item" else cols
                    if c is not None:
                        r["s"] = [round(x, 4) for x in lg[k, torch.tensor(c, device=L.DEV)].cpu().tolist()]
                    tgt = int(nxt[k]) if own else it.get("tgt")           # own: the reply's own first token (the intact arm)
                    if tgt is not None:
                        other = lg[k].clone()
                        other[tgt] = float("-inf")
                        r["lp"], r["gap"] = round(float(lp[k, tgt]), 4), round(float(lg[k, tgt] - other.max()), 4)
                    out[i] = r
            toks.append(torch.where(done, torch.full_like(nxt, L.PAD), nxt))
            done = done | torch.isin(nxt, eos)
            if max_new == 0 or bool(done.all()) or step == max_new - 1:
                break
            ids = torch.cat([ids, nxt[:, None]], 1)
            m = torch.cat([m, torch.zeros((len(idx), 1), dtype=torch.bool, device=L.DEV)], 1)       # a generated position is outside M
            am = torch.cat([am, torch.zeros((len(idx), 1), dtype=am.dtype, device=L.DEV)], 1)        # and outside a masked adapter's positions
            del hid, lg
        seq = torch.stack(toks, 1).cpu().tolist()
        for k, i in enumerate(idx):
            out[i]["ids"] = seq[k]
    set_cut()
    slot.parts = []
    CUT.stock = False
    return out
