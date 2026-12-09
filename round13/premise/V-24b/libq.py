"""P-3 (W1): P-7's library unchanged (V17_MODEL=q2 or q4).
P-7 (W1): P-2's library with a third model, V17_MODEL=q2 (Qwen3.5-2B: 24 layers, head tied; the default here).
P-2 (W1): V-17h's library for two models: V17_MODEL=q4 (Qwen3.5-4B, head tied to the embedding table, W4's adapters of
V-17f) or q9 (Qwen3.5-9B, head not tied, V-17h's adapters). One loader for both (V-17h's: every tensor made on the card
in its stored dtype); FITS names the folder a model's scored adapters are read from (read only). The rest is V-17h's.

V-17h (W1): W4's library of V-17f (round11/premise/V-17f/libq.py, copied at 7dcd8c0) for Qwen/Qwen3.5-9B:
V17_MODEL=q9 (32 layers, hidden 4,096, the same layer types, tokenizer and chat template as the 4B, weights in four
files, the output head NOT tied to the embedding table: both are read). Changed for the 9B:

- the loader. The text model is built on the meta device (no memory) and every parameter is made on the card in the
  dtype it is stored in, filled by chunked reads. W4's loader built the model on the card in float32 first, which the
  9B (16.7 GiB in bf16) cannot afford on a 24 GiB card. The rotary buffers are built apart and cast to bf16, as W4's
  `.to(bfloat16)` left them;
- `checkpointing(model, on)`: the library's gradient checkpointing per layer (the coordinator's order allows it);
- smaller inference batches.
Everything below this paragraph is W4's text and code. What V-17d said of the 2B holds for the 4B and the 9B:

- no start token (the tokenizer has none); the pad token is <|endoftext|>;
- the text model alone is built (Qwen3_5ForCausalLM on the checkpoint's text_config) and filled tensor by tensor from
  the safetensors file; the vision tower and the multi-token head are not read;
- the adapter sits on every linear map of the 24 layers: in the 18 gated-delta layers in_proj_qkv, in_proj_z,
  in_proj_b, in_proj_a, out_proj; in the 6 attention layers q, k, v, o; in every layer the three of the MLP (186 maps);
- the position mask. In a gated-delta layer the output of in_proj_qkv passes a causal convolution over 4 positions
  before it becomes a position's query, key and value. A mask on the adapter's output there would let the adapter's
  term at one position enter the next three positions' q/k/v (and let the term of the three positions before the
  name enter the name's). So for that one map the mask is applied after the convolution: a position's q/k/v are
  those of the adapted layer where the mask is 1 and those of the bare layer where it is 0, the whole window in
  each case. With a mask of ones this is the plain adapted model and with zeros the bare model. `CTX.naive = True`
  gives W1's mask as it stands (on the map's output, before the convolution), reported beside.

No autocast: the model is bfloat16 (A_log and dt_bias float32, as stored), the adapter float32, cast at use.
"""
import glob, json, math, os, struct, time

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import AutoConfig, AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as QM

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = os.path.expanduser("~/.cache/huggingface/hub")
MODEL = os.environ.get("V17_MODEL", "q2")
REPO, N_REAL, TIED = {"q2": ("models--Qwen--Qwen3.5-2B", 24, True), "q4": ("models--Qwen--Qwen3.5-4B", 32, True), "q9": ("models--Qwen--Qwen3.5-9B", 32, False)}[MODEL]
LAB = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FITS = {"q2": "", "q4": os.path.join(LAB, "round11", "premise", "V-17f", "results", "q4"),      # W4's: worlds 4 and 5 (read only)
        "q9": os.path.join(LAB, "round11", "premise", "V-17h", "results", "q9")}[MODEL]  # mine: world 4 (read only)
PREFIX = "model.language_model."                                              # the text model's keys in the checkpoint
MATS = {"linear_attention": [("linear_attn", "in_proj_qkv"), ("linear_attn", "in_proj_z"), ("linear_attn", "in_proj_b"), ("linear_attn", "in_proj_a"),
                             ("linear_attn", "out_proj")],
        "full_attention": [("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj")]}
MLP = [("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")]
RANK, LORA_SCALE = 64, 2.0
PAD, IM_START, IM_END = 248044, 248045, 248046          # <|endoftext|>, <|im_start|>, <|im_end|> (checked in load_tok)
EOS = [IM_END, PAD]
TINY = bool(os.environ.get("V17_TINY"))   # code test on the CPU: a random four-layer model, nothing of it is a result
DEV = "cpu" if TINY else "cuda"
N_LAYERS = 4 if TINY else N_REAL
THIRDS = [(k * N_LAYERS // 3, (k + 1) * N_LAYERS // 3) for k in range(3)]     # 2B: 0-7, 8-15, 16-23; 4B: 0-9, 10-20, 21-31
RES = os.path.join(HERE, "results", (f"tiny_{os.environ['V17_TINY']}_" if TINY else "") + MODEL)   # everything of one model but the GPU ledger; a CPU test names its own folder
CHAT = "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"   # one user turn, thinking off
END = "<|im_end|>"                                                            # closes a reply in a training row
# rows per batch in inference: a gated-delta layer keeps a state of heads x 128 x 128 per row (16 heads in the 2B, 32
# in the 4B: about 25 and 50 MB a row over the 24 such layers), so the 4B takes a third of the 2B's rows
# V-17h: the 9B leaves about 5 GiB of the card beside its weights; a row costs about 55 MB in a reading (the 4B: 38)
BS_READ, BS_GEN, BS_KNOWN, BS_PUSH = [int(x) for x in (os.environ.get("V17_BS") or {"q2": "256,96,160,64", "q4": "256,96,160,64", "q9": "64,32,48,16"}[MODEL]).split(",")]
FIRST = IM_START                                                              # the first token of every prompt


def snapshot():
    (path,) = glob.glob(os.path.join(HUB, REPO, "snapshots", "*"))
    return path


def load_tok():
    tok = AutoTokenizer.from_pretrained(snapshot())
    assert tok.bos_token_id is None and tok.pad_token_id == PAD
    assert tok.convert_tokens_to_ids(["<|endoftext|>", "<|im_start|>", "<|im_end|>"]) == [PAD, IM_START, IM_END]
    return tok


def fill(model, files, device, chunk=256 * 2**20):
    """V-17h. Every parameter of the text model (and the output head, where the checkpoint stores one) is made on
    `device` in the dtype it is stored in and filled by chunked reads. -> the keys filled."""
    want, filled = model.state_dict(), set()
    for fn in files:
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
            for name, info in head.items():
                if name.startswith(PREFIX):
                    key = "model." + name[len(PREFIX):]
                elif name == "lm_head.weight":
                    key = name
                else:
                    continue                               # the vision tower, the multi-token head, the metadata
                assert key in want and list(want[key].shape) == info["shape"] and info["dtype"] in ("BF16", "F32"), name
                dt, width = (torch.bfloat16, 2) if info["dtype"] == "BF16" else (torch.float32, 4)
                b, e = info["data_offsets"]
                assert e - b == width * math.prod(info["shape"]), name
                f.seek(8 + n + b)
                t = torch.empty(info["shape"], dtype=dt, device=device)
                flat, done = t.view(-1), 0
                while done < e - b:
                    buf = bytearray(min(chunk, e - b - done))
                    assert f.readinto(buf) == len(buf), name
                    piece = torch.frombuffer(buf, dtype=dt)
                    flat[done // width: done // width + piece.numel()] = piece.to(device)
                    done += len(buf)
                mod, leaf = model.get_submodule(key.rsplit(".", 1)[0]), key.rsplit(".", 1)[1]
                mod._parameters[leaf] = nn.Parameter(t, requires_grad=False)
                filled.add(key)
    return filled


def build(cfg, files, device):
    """V-17h. The text model on the meta device, then filled from the files. The rotary buffers are not in the files:
    the module is built apart and cast to bf16 on the card (float32 in the CPU test)."""
    with torch.device("meta"):
        model = QM.Qwen3_5ForCausalLM(cfg)
    want = set(model.state_dict())
    filled = fill(model, files, device)
    if "lm_head.weight" not in filled:                      # a tied checkpoint (the 2B, the 4B)
        assert cfg.tie_word_embeddings
        model.lm_head.weight = model.model.embed_tokens.weight
        filled.add("lm_head.weight")
    assert want == filled, sorted(want ^ filled)[:5]
    model.model.rotary_emb = QM.Qwen3_5TextRotaryEmbedding(config=cfg).to(device).to(torch.float32 if TINY else torch.bfloat16)
    assert not any(p.is_meta for p in model.parameters()) and not any(b.is_meta for b in model.buffers())
    assert all(p.device.type == torch.device(device).type for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def load_model():
    """The text model, filled by chunked reads straight to the card."""
    path = snapshot()
    cfg = AutoConfig.from_pretrained(path).text_config
    if TINY:
        # a random four-layer model of the 9B's layer types and untied head; it is written to a file in the checkpoint's
        # naming and read back through build(), so that the CPU test runs the loader's own path
        from safetensors.torch import save_file
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = {"q4": 96, "q9": 80}.get(MODEL, 64), 128, 4, 2, 1   # V-24: the CPU test's two models differ in width
        cfg.layer_types = cfg.layer_types[:4]
        cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim = 4, 4, 16, 16
        assert cfg.tie_word_embeddings is TIED
        torch.manual_seed(7)
        ref = QM.Qwen3_5ForCausalLM(cfg).to(torch.float32).eval()
        os.makedirs(RES, exist_ok=True)
        fn = os.path.join(RES, f"tiny_weights_{os.getpid()}.safetensors")
        save_file({(PREFIX + k[len("model."):] if k.startswith("model.") else k): v.contiguous() for k, v in ref.state_dict().items()
                   if not (TIED and k == "lm_head.weight")}, fn)      # a tied checkpoint stores no head
        model = build(cfg, [fn], "cpu")
        os.remove(fn)
        ids = torch.arange(40).reshape(2, 20) + 5
        with torch.no_grad():
            assert torch.equal(model(input_ids=ids).logits, ref(input_ids=ids).logits), "the loader does not give the model back"
        return model
    assert cfg.num_hidden_layers == N_LAYERS and cfg.layer_types.count("linear_attention") == 3 * N_LAYERS // 4 and cfg.tie_word_embeddings is TIED
    model = build(cfg, sorted(glob.glob(os.path.join(path, "*.safetensors"))), "cuda")
    assert (model.lm_head.weight is model.model.embed_tokens.weight) is TIED and model.model.embed_tokens.weight.dtype == torch.bfloat16
    return model


def checkpointing(model, on):
    """V-17h. Gradient checkpointing per layer (the library's, non-reentrant): the graph of one layer at a time is
    kept in the backward pass; the gradient is the same. The library applies it in training mode only; the model has
    no dropout (attention_dropout 0.0), so the mode changes nothing else."""
    assert model.config.attention_dropout == 0.0
    if on:
        model.model.gradient_checkpointing_enable()
        model.train()
    else:
        model.model.gradient_checkpointing_disable()
        model.eval()


class Ctx:
    """pending: the adapter's term of in_proj_qkv and its mask, waiting for the convolution of the same layer.
    naive: W1's mask (before the convolution). trace: if a list, every convolution's output is kept in it."""
    pending, naive, trace, mixed = None, False, None, 0


CTX = Ctx()
_conv = QM.causal_conv1d_fn


def conv_masked(hidden_states, weight, bias=None, activation=None, **kwargs):
    out = _conv(hidden_states, weight, bias, activation=activation, **kwargs)
    pend, CTX.pending = CTX.pending, None
    if pend is not None:
        d, m = (x.transpose(1, 2) for x in pend)                   # rows x channels x positions; rows x 1 x positions
        extra = hidden_states.shape[-1] - d.shape[-1]              # columns of an earlier state put in front (none in this test)
        assert extra >= 0
        if extra:
            d, m = Fn.pad(d, (extra, 0)), Fn.pad(m, (extra, 0))
        full = _conv(hidden_states + d.to(hidden_states.dtype), weight, bias, activation=activation, **kwargs)
        out = torch.where(m > 0.5, full, out)                      # exact at both ends: the mask holds zeros and ones only
        CTX.mixed += 1
    if CTX.trace is not None:
        CTX.trace.append(out.detach().float().cpu())
    return out


QM.causal_conv1d_fn = conv_masked


class Slot:
    """What a wrapped model carries in a forward pass: a list of parts (adapter, mask, lo, hi). mask: None (every
    position) or a float tensor rows x positions x 1 with ones where the adapter acts; lo, hi: the layers it acts in."""
    def __init__(self):
        self.parts = []


class LoRALinear(nn.Module):
    def __init__(self, base, slot, key, layer, conv=False):
        super().__init__()
        self.base, self.slot, self.key, self.layer, self.conv = base, slot, key, layer, conv

    def forward(self, x):
        y = self.base(x)
        for ad, mask, lo, hi in self.slot.parts:
            if lo <= self.layer < hi:
                d = LORA_SCALE * Fn.linear(Fn.linear(x, ad.A[self.key].to(x.dtype)), ad.B[self.key].to(x.dtype))
                if mask is None:
                    y = y + d
                elif self.conv and not CTX.naive:
                    assert CTX.pending is None, "a masked term was not taken up by its convolution"
                    CTX.pending = (d, mask)
                else:
                    y = y + d * mask
        return y


def wrap(model):
    slot, shapes = Slot(), {}
    for i, layer in enumerate(model.model.layers):
        for part, name in MATS[layer.block_type] + MLP:
            parent = getattr(layer, part)
            base = getattr(parent, name)
            key = f"{i}_{name}"
            shapes[key] = (base.out_features, base.in_features)
            setattr(parent, name, LoRALinear(base, slot, key, i, conv=name == "in_proj_qkv"))
    assert len(shapes) == (31 if TINY else 8 * N_LAYERS - N_LAYERS // 4)         # 186 (2B), 248 (4B, 9B)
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
    """Padding on the right: the layers are causal and a padded position's state is set to zero before every
    gated-delta layer, so nothing of a pad reaches a real position (checked in check.py)."""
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
    """-> token ids (the tokenizer adds no start token) and, for each character span, the positions of the tokens that touch it."""
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = e["input_ids"]
    tsp = [[i for i, (a, b) in enumerate(e["offset_mapping"]) if a < v and b > u] for u, v in spans]
    assert all(tsp), (text, spans)
    return ids, tsp


def ledger(path, job, secs, **more):
    rec = json.load(open(path)) if os.path.exists(path) else []
    rec.append(dict({"job": MODEL + ":" + job, "secs": round(secs, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S")}, **more))
    json.dump(rec, open(path, "w"), indent=1)
