"""V-17: V-15's library (round11/premise/V-15/lib.py, copied; only the name of the code-test switch differs). It is
V-7's model, adapter and fit, with adapters that can be switched on at chosen token positions and layers.

No autocast: the model is bfloat16, the adapter's matrices are float32 and are cast at use; scores are read in float32.
"""
import glob, json, math, os, random, struct, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = os.path.expanduser("~/.cache/huggingface/hub")
REPO = "models--openbmb--MiniCPM5-2B"
MATS = [("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
        ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")]
RANK, LORA_SCALE = 64, 2.0
BOS, PAD = 0, 1
TINY = bool(os.environ.get("V17_TINY"))   # code test on the CPU: a random two-layer model, nothing of it is a result
DEV = "cpu" if TINY else "cuda"
N_LAYERS = 2 if TINY else 42


def snapshot():
    (path,) = glob.glob(os.path.join(HUB, REPO, "snapshots", "*"))
    return path


def load_tok():
    tok = AutoTokenizer.from_pretrained(snapshot())
    assert tok.bos_token_id == BOS and tok.pad_token_id == PAD
    return tok


def load_model(chunk=256 * 2**20):
    """Chunked reads straight to the card (the host never holds more than 256 MB of weights)."""
    path = snapshot()
    if TINY:
        cfg = AutoConfig.from_pretrained(path)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 64, 128, 2, 4, 2, 16
        torch.manual_seed(7)
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        for p in model.parameters():
            p.requires_grad_(False)
        return model.eval()
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path), dtype=torch.bfloat16)
    assert len(model.model.layers) == N_LAYERS
    sd, filled = model.state_dict(), set()
    (fn,) = glob.glob(os.path.join(path, "*.safetensors"))
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        for name, info in head.items():
            if name == "__metadata__":
                continue
            assert name in sd and info["dtype"] == "BF16" and list(sd[name].shape) == info["shape"], name
            b, e = info["data_offsets"]
            flat = sd[name].view(-1)
            f.seek(8 + n + b)
            done = 0
            while done < e - b:
                buf = bytearray(min(chunk, e - b - done))
                f.readinto(buf)
                piece = torch.frombuffer(buf, dtype=torch.bfloat16)
                flat[done // 2: done // 2 + piece.numel()] = piece.to(0)
                done += len(buf)
            filled.add(name)
    assert set(sd) == filled, sorted(set(sd) - filled)[:5]
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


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
                y = y + (d if mask is None else d * mask)
        return y


def wrap(model):
    slot, shapes = Slot(), {}
    for i, layer in enumerate(model.model.layers):
        for part, name in MATS:
            parent = getattr(layer, part)
            base = getattr(parent, name)
            key = f"{i}_{name}"
            shapes[key] = (base.out_features, base.in_features)
            setattr(parent, name, LoRALinear(base, slot, key, i))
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


def use(slot, adapter):
    """One adapter at every position and layer, or none."""
    slot.parts = [] if adapter is None else [(adapter, None, 0, N_LAYERS)]


def _pad(rows):
    L = max(len(r) for r in rows)
    ids = torch.full((len(rows), L), PAD, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.long)
    for k, r in enumerate(rows):
        ids[k, :len(r)], mask[k, :len(r)] = torch.tensor(r), 1
    return ids.to(DEV), mask.to(DEV)


def fit(model, slot, adapter, rows, steps, bs, lr, order_key, log=print):
    """V-7's fit. rows: (token ids, first position whose token is a target). Next-token loss on the targets, AdamW
    without decay, 20 warm-up steps then a constant rate, clipping at 1. order_key seeds the order of the rows."""
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    rng, order, losses, t0 = random.Random(order_key), [], [], time.time()
    use(slot, adapter)
    for step in range(steps):
        while len(order) < bs:
            more = list(range(len(rows)))
            rng.shuffle(more)
            order += more
        batch, order = [rows[i] for i in order[:bs]], order[bs:]
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / 20)
        ids, mask = _pad([r for r, _ in batch])
        labels = ids.clone()
        labels[mask == 0] = -100
        for k, (_, start) in enumerate(batch):
            labels[k, :start] = -100
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        h = hidden.detach().requires_grad_(True)
        n_targets, loss = int((labels[:, 1:] != -100).sum()), 0.0
        for k in range(0, len(batch), 2):
            part = Fn.cross_entropy(model.lm_head(h[k:k + 2, :-1]).float().flatten(0, 1), labels[k:k + 2, 1:].flatten(), ignore_index=-100, reduction="sum") / n_targets
            part.backward()
            loss += part.item()
        hidden.backward(h.grad)
        del hidden, h, part
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(round(loss, 4))
        if (step + 1) % 40 == 0:
            log(f"  step {step + 1}/{steps} loss {np.mean(losses[-20:]):.3f} {time.time() - t0:.0f}s", flush=True)
    return losses


def encode(tok, text, spans=()):
    """-> token ids (with the start token) and, for each character span, the positions of the tokens that touch it."""
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [BOS] + e["input_ids"]
    tsp = [[i + 1 for i, (a, b) in enumerate(e["offset_mapping"]) if a < v and b > u] for u, v in spans]
    assert all(tsp), (text, spans)
    return ids, tsp


@torch.no_grad()
def stored(model, tok, people, bs=48):
    """V-7's recall of the text: per person, per fact, 1 where every token of the value inside the biography is the
    arg-max given the tokens before it."""
    items = [encode(tok, p["doc"], [(u, v) for _, u, v in p["spans"]]) for p in people]
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, mask = _pad([items[i][0] for i in idx])
        pred = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.argmax(-1).cpu()
        for k, i in enumerate(idx):
            out[i] = [int(all(pred[k, t - 1].item() == items[i][0][t] for t in span)) for span in items[i][1]]
    return out


@torch.no_grad()
def read(model, slot, items, terms, adapters, bs=160):
    """The scores at each item's last position under one configuration.
    items: dicts with `ids` (the prompt; the answer position is its last token) and position sets by name.
    terms: [(adapter name, position-set name, lo, hi)]: that adapter acts at those positions in layers lo..hi-1.
    -> scores, rows x vocabulary, float32, on the CPU are too large to keep: the caller's `pick` is applied instead,
    so this returns per item the float32 scores at the item's `cols` (token ids) and the log-probability of cols[0]."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), bs):
        idx = order[at:at + bs]
        ids, att = _pad([items[i]["ids"] for i in idx])
        groups, parts = {}, []
        for term in terms:                                   # (name, set) or (name, set, lo, hi); set None = every position
            lo, hi = (term[2], term[3]) if len(term) == 4 else (0, N_LAYERS)
            groups.setdefault((term[0], lo, hi), []).append(term[1])
        for (name, lo, hi), psets in groups.items():         # one mask per adapter and layer range (the sets are disjoint)
            if None in psets:
                parts.append((adapters[name], None, lo, hi))
                continue
            m = torch.zeros(ids.shape, dtype=torch.float32)
            for k, i in enumerate(idx):
                for pset in psets:
                    m[k, items[i][pset]] = 1.0
            if m.sum() > 0:
                parts.append((adapters[name], m.to(DEV).to(model.dtype).unsqueeze(-1), lo, hi))
        slot.parts = parts
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=DEV), last]).float()
        lp = torch.log_softmax(lg, -1)
        top = lg.argmax(-1).cpu().tolist()
        for k, i in enumerate(idx):
            cols = torch.tensor(items[i]["cols"], device=DEV)
            out[i] = {"s": lg[k, cols].cpu().tolist(), "lp": float(lp[k, cols[0]]), "top": int(top[k] == items[i]["cols"][0])}
        del hid, lg, lp
    slot.parts = []
    return out


def ledger(path, job, secs, **more):
    rec = json.load(open(path)) if os.path.exists(path) else []
    rec.append(dict({"job": job, "secs": round(secs, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S")}, **more))
    json.dump(rec, open(path, "w"), indent=1)
