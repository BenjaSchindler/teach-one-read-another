"""V-17f: the library for google/gemma-4-E2B-it (V17_MODEL=g2), with the names and calls of libq.py.

What the model forces:
- the text model alone is built (Gemma4ForCausalLM on the checkpoint's text_config) and filled tensor by tensor from
  the safetensors file; the vision and audio towers are not read. The checkpoint also stores key and value maps for
  the last 20 layers, which share the keys and values of earlier layers and have no such maps in the model: those
  tensors are not read;
- a start token `<bos>`; the pad token is `<pad>` (0); a turn ends with `<turn|>`;
- the final scores are soft-capped at 30 (tanh) in the model's forward. Here the cap sits inside `lm_head`, so that
  the fits, the hand-written readings and the model's own generation all see the capped scores, once;
- the adapter sits on every linear map of the 35 layers: q and o of every attention, k and v of the 15 layers that
  compute keys and values, the three of the MLP, and the two of the per-layer input (gate and projection): 275 maps;
- the position mask is W1's as it stands, on each map's output: every map takes one position in and gives one
  position out, and there is no convolution over positions (checked in check.py as on the other models).
  `CTX.naive` exists for the shared code and changes nothing here.

No autocast: the model is bfloat16, the adapter float32, cast at use.
"""
import glob, json, math, os, struct, time

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import AutoConfig, AutoTokenizer
import transformers.models.gemma4.modeling_gemma4 as GM

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = os.path.expanduser("~/.cache/huggingface/hub")
MODEL = os.environ.get("V17_MODEL", "g2")
REPO, N_REAL = "models--google--gemma-4-E2B-it", 35
ATT = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
PLE = ["per_layer_input_gate", "per_layer_projection"]
RANK, LORA_SCALE = 64, 2.0
PAD, BOS, EOS_ID, TURN_END, TURN_START = 0, 2, 1, 106, 105      # <pad>, <bos>, <eos>, <turn|>, <|turn> (checked in load_tok)
EOS = [TURN_END, EOS_ID]
TINY = bool(os.environ.get("V17_TINY"))   # code test on the CPU: a random four-layer model, nothing of it is a result
DEV = "cpu" if TINY else "cuda"
N_LAYERS = 4 if TINY else N_REAL
THIRDS = [(k * N_LAYERS // 3, (k + 1) * N_LAYERS // 3) for k in range(3)]     # 0-10, 11-22, 23-34
RES = os.path.join(HERE, "results", (f"tiny_{os.environ['V17_TINY']}_" if TINY else "") + MODEL)   # V-24c: the CPU test names its own folder, as libq.py
CHAT = "<bos><|turn>user\n{user}<turn|>\n<|turn>model\n"        # one user turn, thinking off (no system turn)
END = "<turn|>"
FIRST = BOS
BS_READ, BS_GEN, BS_KNOWN, BS_PUSH = 384, 192, 256, 96        # rows per batch in inference


def snapshot():
    (path,) = glob.glob(os.path.join(HUB, REPO, "snapshots", "*"))
    return path


def load_tok():
    tok = AutoTokenizer.from_pretrained(snapshot())
    assert tok.bos_token_id == BOS and tok.pad_token_id == PAD and tok.eos_token_id == EOS_ID
    assert tok.convert_tokens_to_ids(["<turn|>", "<|turn>"]) == [TURN_END, TURN_START]
    return tok


class Capped(nn.Module):
    """The output map with the model's soft cap on the scores (cap x tanh(scores / cap))."""
    def __init__(self, head, cap):
        super().__init__()
        self.head, self.cap = head, cap

    @property
    def weight(self):
        return self.head.weight

    def forward(self, x):
        y = self.head(x)
        return y if self.cap is None else torch.tanh(y / self.cap) * self.cap


def _finish(model, cap):
    model.lm_head = Capped(model.lm_head, cap)
    model.config.final_logit_softcapping = None          # the cap is applied once, in lm_head
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def load_model(chunk=256 * 2**20):
    """The text model, filled by chunked reads straight to the card."""
    path = snapshot()
    cfg = AutoConfig.from_pretrained(path).text_config
    cap = cfg.final_logit_softcapping
    if TINY:
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 64, 128, 4, 2, 1
        cfg.head_dim, cfg.global_head_dim, cfg.hidden_size_per_layer_input, cfg.num_kv_shared_layers = 32, 32, 16, 2
        cfg.layer_types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
        torch.manual_seed(7)
        model = GM.Gemma4ForCausalLM(cfg).to(torch.float32)
        return _finish(model, cap)
    assert cfg.num_hidden_layers == N_LAYERS and cfg.num_kv_shared_layers == 20 and not cfg.enable_moe_block
    # The three tables over the vocabulary (2.8 billion entries) are never built in float32: the model is built with
    # eight words, and the tables are put in at their real shape in bfloat16, empty, to be filled from the file.
    vocab, vocab_pl = cfg.vocab_size, cfg.vocab_size_per_layer_input
    cfg.vocab_size, cfg.vocab_size_per_layer_input = 8, 8
    with torch.device("cuda"):
        model = GM.Gemma4ForCausalLM(cfg).to(torch.bfloat16)
    cfg.vocab_size, cfg.vocab_size_per_layer_input = vocab, vocab_pl
    model.vocab_size = model.model.vocab_size = vocab
    for emb, rows in ((model.model.embed_tokens, vocab), (model.model.embed_tokens_per_layer, vocab_pl)):
        emb.weight = nn.Parameter(torch.empty((rows, emb.weight.shape[1]), dtype=torch.bfloat16, device="cuda"), requires_grad=False)
        emb.num_embeddings = rows
    model.lm_head.weight, model.lm_head.out_features = model.model.embed_tokens.weight, vocab
    torch.cuda.empty_cache()
    sd, filled, skipped = model.state_dict(), set(), 0
    (fn,) = glob.glob(os.path.join(path, "*.safetensors"))
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        for name, info in head.items():
            if name == "__metadata__" or not name.startswith("model.language_model."):
                continue
            key = "model." + name[len("model.language_model."):]
            if key not in sd:                                # k and v of a layer that shares another layer's keys and values
                assert any(x in key for x in ("self_attn.k_proj", "self_attn.v_proj", "self_attn.k_norm", "self_attn.v_norm")), name
                skipped += 1
                continue
            assert list(sd[key].shape) == info["shape"] and info["dtype"] == "BF16", name
            b, e = info["data_offsets"]
            f.seek(8 + n + b)
            flat, done = sd[key].view(-1), 0
            while done < e - b:
                buf = bytearray(min(chunk, e - b - done))
                f.readinto(buf)
                piece = torch.frombuffer(buf, dtype=torch.bfloat16)
                flat[done // 2: done // 2 + piece.numel()] = piece.to(0)
                done += len(buf)
            filled.add(key)
    model.lm_head.weight = model.model.embed_tokens.weight          # tied in the checkpoint
    left = set(sd) - filled
    assert left == {"lm_head.weight"}, sorted(left)[:8]
    assert model.lm_head.weight is model.model.embed_tokens.weight and model.config.vocab_size == vocab
    return _finish(model, cap)


class Ctx:
    """Kept for the shared code (libq.py has a convolution to mask; this model has none)."""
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
        todo = [(layer.self_attn, n) for n in ATT if isinstance(getattr(layer.self_attn, n, None), nn.Linear)] + [(layer.mlp, n) for n in MLP] + \
               [(layer, n) for n in PLE]
        for parent, name in todo:
            base = getattr(parent, name)
            key = f"{i}_{name}"
            shapes[key] = (base.out_features, base.in_features)
            setattr(parent, name, LoRALinear(base, slot, key, i))
    assert len(shapes) == (9 * 2 + 7 * 2 if TINY else 15 * 9 + 20 * 7), len(shapes)     # 275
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
    """-> token ids (the text carries its own <bos>; none is added) and, for each character span, the positions of the
    tokens that touch it."""
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = e["input_ids"]
    tsp = [[i for i, (a, b) in enumerate(e["offset_mapping"]) if a < v and b > u] for u, v in spans]
    assert all(tsp), (text, spans)
    return ids, tsp


def ledger(path, job, secs, **more):
    rec = json.load(open(path)) if os.path.exists(path) else []
    rec.append(dict({"job": MODEL + ":" + job, "secs": round(secs, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S")}, **more))
    json.dump(rec, open(path, "w"), indent=1)
