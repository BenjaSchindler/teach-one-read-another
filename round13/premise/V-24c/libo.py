"""P-1b: the library for allenai/Olmo-3-7B-Instruct (V17_MODEL=o7), with the names and calls of P-1's libr.py.

What the model forces:
- a text model without towers: the weights are loaded by the library's own loader (AutoModelForCausalLM, the three
  safetensors files, half precision, straight to the card). Nothing is filled by hand;
- the output map is not tied to the embeddings and the scores are not divided. `lm_head` is wrapped (Head) only so
  that it can be computed in single precision if the dev check asks for it (V17_HEAD32, fixed in the plan's freeze);
- the chat template puts a system turn before the user's turn when none is given; the chat string here is the
  template's own for one user turn, system turn included (checked against the template in smoke.py). No start token
  is added: the string opens with `<|im_start|>`. A finished reply ends with `<|endoftext|>`, as the template ends
  the last assistant turn; generation also stops at `<|im_end|>` (the model's generation configuration);
- the layers are post-norm (the norm sits on each block's output); the adapter sits on every linear map of the 32
  layers: q, k, v, o of the attention and the three of the MLP: 224 maps;
- the configuration has `use_cache` false: every call of the shared code gives `use_cache` itself;
- `checkpointing(model, on)`: the library's gradient checkpointing per layer (W1's, V-17h), for the fits;
- the position mask is W1's as it stands, on each map's output: no convolution over positions (checked in check.py).

No autocast: the model is bfloat16, the adapter float32, cast at use.
"""
import glob, json, math, os, time

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers.models.olmo3.modeling_olmo3 as OM

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = os.path.expanduser("~/.cache/huggingface/hub")
MODEL = os.environ.get("V17_MODEL", "o7")
REPO, N_REAL = "models--allenai--Olmo-3-7B-Instruct", 32
REVISION = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"            # data/downloads-2026-12-06.md
ATT = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
RANK, LORA_SCALE = 64, 2.0
PAD, EOT, IM_START, IM_END = 100277, 100257, 100264, 100265      # <|pad|>, <|endoftext|>, <|im_start|>, <|im_end|> (checked in load_tok)
EOS = [IM_END, EOT]                                              # generation_config.json
TINY = bool(os.environ.get("V17_TINY"))   # code test on the CPU: a random four-layer model, nothing of it is a result
DEV = "cpu" if TINY else "cuda"
N_LAYERS = 4 if TINY else N_REAL
THIRDS = [(k * N_LAYERS // 3, (k + 1) * N_LAYERS // 3) for k in range(3)]     # 0-9, 10-20, 21-31
RES = os.path.join(HERE, "results", (f"tiny_{os.environ['V17_TINY']}_" if TINY else "") + MODEL)   # V-24c: the CPU test names its own folder, as libq.py
SYSTEM = "You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions>"
CHAT = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"   # the template's own string for one user turn
END = "<|endoftext|>"
FIRST = IM_START
BS_READ, BS_GEN, BS_KNOWN, BS_PUSH = 128, 64, 96, 32          # rows per batch in inference


def snapshot():
    (path,) = glob.glob(os.path.join(HUB, REPO, "snapshots", "*"))
    assert os.path.basename(path) == REVISION, path
    return path


def load_tok():
    tok = AutoTokenizer.from_pretrained(snapshot())
    assert tok.eos_token_id == EOT and tok.pad_token_id == PAD
    assert tok.convert_tokens_to_ids(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>"]) == [EOT, IM_START, IM_END, PAD]
    return tok


HEAD32 = bool(int(os.environ.get("V17_HEAD32", "0")))      # the output map computed in single precision: decided per model in the freeze


class Head(nn.Module):
    """The output map. single: computed in single precision from the same half-precision weights and state (P-1's
    remedy for scores that tie or swap with the shape of the batch). A float32 copy of this map is 1.6 GB."""
    def __init__(self, head, single=False):
        super().__init__()
        self.head = head
        self.w32 = head.weight.detach().float() if single else None

    @property
    def weight(self):
        return self.head.weight

    def forward(self, x):
        if self.w32 is not None:
            return Fn.linear(x.float(), self.w32)
        return self.head(x)


def _finish(model):
    model.lm_head = Head(model.lm_head, single=HEAD32)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def load_model():
    path = snapshot()
    if TINY:
        cfg = AutoConfig.from_pretrained(path)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 80, 128, 4, 2, 2
        cfg.layer_types = cfg.layer_types[:4]
        torch.manual_seed(7)
        return _finish(OM.Olmo3ForCausalLM(cfg).to(torch.float32))
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, use_safetensors=True)
    assert type(model).__name__ == "Olmo3ForCausalLM" and model.config.num_hidden_layers == N_LAYERS
    assert model.lm_head.weight is not model.model.embed_tokens.weight      # not tied
    return _finish(model)


def checkpointing(model, on):
    """W1's (V-17h). Gradient checkpointing per layer (the library's): the graph of one layer at a time is kept in the
    backward pass; the gradient is the same. The library applies it in training mode only; the model has no dropout
    (attention_dropout 0.0), so the mode changes nothing else."""
    assert model.config.attention_dropout == 0.0
    if on:
        model.model.gradient_checkpointing_enable()
        model.train()
    else:
        model.model.gradient_checkpointing_disable()
        model.eval()


class Ctx:
    """Kept for the shared code (the Qwen library has a convolution to mask; this model has none)."""
    pending, naive, trace, mixed = None, False, None, 0


CTX = Ctx()


class Slot:
    """What a wrapped model carries in a forward pass: a list of parts (adapter, mask, lo, hi). mask: None (every
    position) or a float tensor rows x positions x 1 with ones where the adapter acts; lo, hi: the layers it acts in."""
    def __init__(self):
        self.parts = []


class LoRALinear(nn.Module):
    def __init__(self, base, slot, key, layer):
        super().__init__()
        self.base, self.slot, self.key, self.layer = base, slot, key, layer

    def forward(self, x):
        y = self.base(x)
        for ad, mask, lo, hi in self.slot.parts:
            if lo <= self.layer < hi:
                d = LORA_SCALE * Fn.linear(Fn.linear(x, ad.A[self.key].to(x.dtype)), ad.B[self.key].to(x.dtype))
                y = y + d if mask is None else y + d * mask[:, -d.shape[1]:]       # with a cache only the new positions pass
        return y


def wrap(model):
    slot, shapes = Slot(), {}
    for i, layer in enumerate(model.model.layers):
        for parent, names in ((layer.self_attn, ATT), (layer.mlp, MLP)):
            for name in names:
                base = getattr(parent, name)
                assert isinstance(base, nn.Linear) and base.bias is None
                key = f"{i}_{name}"
                shapes[key] = (base.out_features, base.in_features)
                setattr(parent, name, LoRALinear(base, slot, key, i))
    assert len(shapes) == 7 * N_LAYERS, len(shapes)       # 224
    return slot, shapes


class Adapter(nn.Module):
    """A at the usual uniform start (bound 1/sqrt(inputs)), B at zero; float32. V-7's start for the same seed."""
    def __init__(self, shapes, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.A, self.B = nn.ParameterDict(), nn.ParameterDict()
        for key, (out_f, in_f) in shapes.items():
            self.A[key] = nn.Parameter(((torch.rand(RANK, in_f, generator=g) * 2 - 1) / math.sqrt(in_f)).to(DEV))
            self.B[key] = nn.Parameter(torch.zeros(out_f, RANK, device=DEV))


def save_adapter(adapter, path):
    from safetensors.torch import save_file
    save_file({f"{w}.{k}": getattr(adapter, w)[k].detach().cpu() for w in ("A", "B") for k in adapter.A}, path)


def load_adapter(shapes, path):
    from safetensors.torch import load_file
    sd, ad = load_file(path), Adapter(shapes, 0)
    with torch.no_grad():
        for w in ("A", "B"):
            for k in ad.A:
                getattr(ad, w)[k].copy_(sd[f"{w}.{k}"].to(DEV))
    for p in ad.parameters():
        p.requires_grad_(False)
    return ad


class Scaled:
    """An adapter with its update multiplied by c (W1's, V-17c). Not a fit."""
    def __init__(self, adapter, c):
        self.A, self.B = adapter.A, {k: adapter.B[k] * c for k in adapter.A}


@torch.no_grad()
def weight_norms(adapter):
    """The Frobenius norm of the update, scale x B x A, over all maps and per third of the layers (W1's, V-17c)."""
    sq = [0.0] * N_LAYERS
    for key in adapter.A:
        A, Bm = adapter.A[key].float(), adapter.B[key].float()
        sq[int(key.split("_", 1)[0])] += float(((Bm.T @ Bm) * (A @ A.T)).sum()) * LORA_SCALE ** 2
    return [round(sum(sq) ** 0.5, 4)] + [round(sum(sq[lo:hi]) ** 0.5, 4) for lo, hi in THIRDS]


def chat(user):
    return CHAT.format(user=user)


def use(slot, adapter):
    """One adapter at every position and layer, or none."""
    slot.parts = [] if adapter is None else [(adapter, None, 0, N_LAYERS)]


def _pad(rows):
    """Padding on the right with an attention mask: every layer is causal, so nothing of a pad reaches a real
    position (checked in check.py)."""
    L = max(len(r) for r in rows)
    ids = torch.full((len(rows), L), PAD, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.long)
    for k, r in enumerate(rows):
        ids[k, :len(r)], mask[k, :len(r)] = torch.tensor(r), 1
    return ids.to(DEV), mask.to(DEV)


def same_length(lengths, bs):
    """-> batches of indices whose prompts have the same number of tokens, at most bs rows each."""
    by = {}
    for i, n in enumerate(lengths):
        by.setdefault(n, []).append(i)
    return [rows[at:at + bs] for n in sorted(by) for rows in [by[n]] for at in range(0, len(rows), bs)]


def encode(tok, text, spans=()):
    """-> token ids (no start token is added) and, for each character span, the positions of the tokens that touch it."""
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = e["input_ids"]
    tsp = [[i for i, (a, b) in enumerate(e["offset_mapping"]) if a < v and b > u] for u, v in spans]
    assert all(tsp), (text, spans)
    return ids, tsp


def ledger(path, job, secs, **more):
    rec = json.load(open(path)) if os.path.exists(path) else []
    rec.append(dict({"job": MODEL + ":" + job, "secs": round(secs, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S")}, **more))
    json.dump(rec, open(path, "w"), indent=1)
