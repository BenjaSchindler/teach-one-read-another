"""Reproduces the transfer result from a saved fit. Standalone: torch, transformers, safetensors, numpy only
(and the small world's wording from reproduce_main.py beside it).

The claim. An adapter trained on Qwen3.5-2B to answer "True" or "False" about 64 invented people changes the model's
state at the tokens of a person's name. Here that change (state with the fit on at the name, minus state of the base
model, one vector per name token) is carried into another model, the base Qwen3.5-4B, which never saw the people:
a linear map from the 2B's states to the 4B's is fitted on other names only (invented names of other worlds and
subjects of general-knowledge questions), the mapped change is added at the name tokens of the 4B, and we look at
which of the 32 possible values the 4B ranks first. Beside it: the 4B with nothing added, with a random vector of the
same size, and with another person's vector.

Four places to look at:
  1. the per-person differences ... `differences`
  2. the map on unrelated names ... `ridge_map` (and `states`, which reads both models on the same texts)
  3. the addition at the name ..... `add_hook`, used in `first_of_32`
  4. the three comparisons ........ `main`, the block marked "the comparisons"

Run:  CUDA_VISIBLE_DEVICES=0 python o49/reproduce/reproduce_transfer.py
"""
import glob, json, os, random, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")              # nothing is downloaded: the models are read from the local cache
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen

HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = os.path.normpath(os.path.join(HERE, "..", "..", "round13", "premise", "V-24", "results"))   # the saved fits and figures
DATA = os.path.join(HERE, "transfer_data.json")           # the 64 people and their facts; the texts the map is fitted on
MODEL_GLOB = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-{}/snapshots/*")
LAYER_2B, LAYER_4B = 5, 5                                 # the change is read after layer 5 of the 2B, added after layer 5 of the 4B
STRENGTH = 4.0                                            # the mapped change is multiplied by 4 (chosen by the lab on 16 other people)
RIDGE = 1.0                                               # ridge weight, in units of the mean eigenvalue (the lab's choice)

# The small world (the 32 values of each attribute, the questions, the forced reply starts, the chat wrapping) is the
# main script's: one wording for both scripts.
from reproduce_main import VALUES, QUESTION, REPLY_START, CHAT, PAD


def encode(tok, text, spans):
    """-> token ids, and for each character span the positions of the tokens that touch it."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [[t for t, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start] for start, end in spans]


def build_prompts(tok, people, facts):
    """Per fact: question + forced reply start, the positions of the name's tokens (the name occurs twice), and the
    first token of each of the 32 values."""
    items = []
    for person, attr, true in facts:
        name = people[person]
        question = CHAT.format(q=QUESTION[attr].format(N=name))
        text = question + REPLY_START[attr].format(N=name)
        at = question.index(name)
        ids, (first, second) = encode(tok, text, [(at, at + len(name)), (len(question), len(question) + len(name))])
        value_tokens = [tok(text + " " + v, add_special_tokens=False)["input_ids"][len(ids)] for v in VALUES[attr]]
        assert len(set(value_tokens)) == 32
        items.append({"ids": ids, "name_pos": first + second, "shape": (len(first), len(second)), "value_tokens": value_tokens,
                      "true": true, "person": person, "attr": attr})
    return items


def batches(lengths, size):
    """Indices in batches, shortest texts first (the lab's order, so that the same texts share a batch)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    return [order[at:at + size] for at in range(0, len(order), size)]


def padded(rows, device):
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), PAD, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for k, r in enumerate(rows):
        ids[k, :len(r)], attention[k, :len(r)] = torch.tensor(r), 1
    return ids.to(device), attention.to(device)


# ------------------------------------------------------------------------------------------------ the frozen models
def load_model(size):
    """The text model of the checkpoint in bfloat16, every tensor as stored; the vision part is not read."""
    (path,) = glob.glob(MODEL_GLOB.format(size))
    cfg = AutoConfig.from_pretrained(path).text_config
    with torch.device("cuda"):
        model = qwen.Qwen3_5ForCausalLM(cfg).to(torch.bfloat16)
    filled, prefix = set(), "model.language_model."
    for fn in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(fn, "pt", device="cuda") as f:
            for name in f.keys():
                if name.startswith(prefix):
                    key = "model." + name[len(prefix):]
                    parent, leaf = key.rsplit(".", 1)
                    getattr(model.get_submodule(parent), leaf).data = f.get_tensor(name)
                    filled.add(key)
    model.lm_head.weight = model.model.embed_tokens.weight                     # tied in the checkpoint
    assert set(model.state_dict()) - filled == {"lm_head.weight"}
    return model.eval().requires_grad_(False), AutoTokenizer.from_pretrained(path)


# ------------------------------------------------------------------------------------------------ the adapter (2B only)
# A fit holds two small matrices A, B per linear map W: the adapted map is W x + 2 B A x. ACTIVE: which fit is on, and where.
ACTIVE = {"adapter": None, "mask": None, "pending": None}
_plain_conv = qwen.causal_conv1d_fn


def lora_hook(key, before_conv):
    def hook(module, inputs, output):
        if ACTIVE["adapter"] is None:
            return None
        A, B = ACTIVE["adapter"][key]
        update = 2.0 * F.linear(F.linear(inputs[0], A), B)
        if before_conv:                                                        # see conv_with_mask
            ACTIVE["pending"] = update
            return None
        return output + update * ACTIVE["mask"]
    return hook


def conv_with_mask(hidden_states, weight, bias=None, activation=None, **kwargs):
    """`in_proj_qkv` passes a convolution over 4 positions: there the mask is applied after it (no leak past the name)."""
    out = _plain_conv(hidden_states, weight, bias, activation=activation, **kwargs)
    if ACTIVE["pending"] is not None:
        update, ACTIVE["pending"] = ACTIVE["pending"], None
        adapted = _plain_conv(hidden_states + update.transpose(1, 2), weight, bias, activation=activation, **kwargs)
        out = torch.where(ACTIVE["mask"].transpose(1, 2) > 0.5, adapted, out)
    return out


def attach_adapter_hooks(model, keys):
    found = [(f"{i}_{n.split('.')[-1]}", m) for i, layer in enumerate(model.model.layers)
             for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
    assert sorted(k for k, _ in found) == sorted(keys), "the fit's maps are not the model's linear maps"
    for key, module in found:
        module.register_forward_hook(lora_hook(key, before_conv=key.endswith("_in_proj_qkv")))
    qwen.causal_conv1d_fn = conv_with_mask


def load_adapter(path, like):
    sd = load_file(path, device=str(like.device))
    return {k[2:]: (sd[k].to(like.dtype), sd["B." + k[2:]].to(like.dtype)) for k in sd if k.startswith("A.")}


# ------------------------------------------------------------------------------------------------ states and differences
@torch.no_grad()
def layer_output(model, ids, attention, layer):
    return model.model(input_ids=ids, attention_mask=attention, use_cache=False, output_hidden_states=True).hidden_states[layer + 1].float()


@torch.no_grad()
def states(model, texts, layer):
    """The base model's state after `layer` at the marked tokens of each text. -> rows x width (stored as float16, as the lab did)."""
    out = [None] * len(texts)
    for idx in batches([len(t["ids"]) for t in texts], 128):
        ids, attention = padded([texts[i]["ids"] for i in idx], model.device)
        h = layer_output(model, ids, attention, layer)
        for k, i in enumerate(idx):
            out[i] = h[k, texts[i]["pos"]].cpu().numpy().astype(np.float16)
    return out


@torch.no_grad()
def differences(model, items, adapter, layer):
    """The per-person differences. Per fact: the state after `layer` at the name's tokens with the fit on at the name's
    tokens (in every layer), minus the same state of the base model. -> per fact, name tokens x width."""
    out = [None] * len(items)
    for idx in batches([len(it["ids"]) for it in items], 64):
        ids, attention = padded([items[i]["ids"] for i in idx], model.device)
        base = layer_output(model, ids, attention, layer)
        mask = torch.zeros(ids.shape + (1,))
        for k, i in enumerate(idx):
            mask[k, items[i]["name_pos"]] = 1.0
        ACTIVE.update(adapter=adapter, mask=mask.to(model.device, model.dtype))
        fitted = layer_output(model, ids, attention, layer)
        ACTIVE.update(adapter=None, mask=None)
        for k, i in enumerate(idx):
            out[i] = (fitted - base)[k, items[i]["name_pos"]].half().float()   # kept in float16, as the lab stored them
    return out


def ridge_map(X, Y):
    """The map on unrelated names: the matrix M that best gives a 4B state from the 2B state of the same token,
    (y - mean) ~ M (x - mean), by ridge regression. Only M is used later: a difference of two states has no mean."""
    X, Y = torch.from_numpy(X.astype(np.float64)), torch.from_numpy(Y.astype(np.float64))
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    values, vectors = torch.linalg.eigh(Xc.T @ Xc)
    values = values.clamp_min(0)
    return (((Yc.T @ Xc) @ vectors / (values + RIDGE * float(values.mean()))) @ vectors.T).float()


# ------------------------------------------------------------------------------------------------ the reading in the 4B
ADD = {"delta": None}


def add_hook(module, inputs, output):
    """The addition at the name: ADD['delta'] (rows x positions x width, zero outside the name) is added to the layer's output."""
    if ADD["delta"] is None:
        return None
    h = output[0] if isinstance(output, tuple) else output
    h = h + ADD["delta"].to(h.dtype)
    return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h


@torch.no_grad()
def first_of_32(model, items, vectors=None):
    """Per fact: 1 if the true value has the largest of the 32 values' scores at the last position (ties shared).
    vectors: per fact None or (name tokens x width), added at the name's tokens after LAYER_4B. One batch."""
    (idx,) = batches([len(it["ids"]) for it in items], 256)
    ids, attention = padded([items[i]["ids"] for i in idx], model.device)
    if vectors is not None:
        delta = torch.zeros(ids.shape + (model.config.hidden_size,), device=model.device)
        for k, i in enumerate(idx):
            if vectors[i] is not None:
                delta[k, items[i]["name_pos"]] = vectors[i].to(model.device).float()
        ADD["delta"] = delta
    hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
    ADD["delta"] = None
    last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=model.device)
    logits = model.lm_head(hidden[torch.arange(len(idx), device=model.device), last]).float().cpu()
    credit = [0.0] * len(items)
    for k, i in enumerate(idx):
        scores = [round(s, 4) for s in logits[k, items[i]["value_tokens"]].tolist()]      # the ranking: 32 scores, one per value
        if scores[items[i]["true"]] == max(scores):
            credit[i] = round(1.0 / sum(s == max(scores) for s in scores), 4)
    return credit


def same_size(vector, like):                              # each token's vector set to the length of the same token's in `like`
    return vector * (like.norm(dim=1, keepdim=True) / vector.norm(dim=1, keepdim=True).clamp_min(1e-8))


def main():
    t0 = time.time()
    data = json.load(open(DATA))
    stored = json.load(open(os.path.join(SAVED, "q4", "score_w4.json")))
    # ---- in the 2B: the differences of the two saved verdict fits, and the states of the unrelated texts
    model, tok = load_model("2B")
    items = build_prompts(tok, data["people"], data["facts"])
    texts = [dict(t, ids=ids, pos=sorted(p for span in pos for p in span)) for t in data["map_texts"]
             for ids, pos in [encode(tok, t["text"], t["spans"])]]
    fits = {seed: load_adapter(os.path.join(SAVED, "q2", "adapters", f"V_w4_f{seed}.safetensors"), model) for seed in (0, 1)}
    attach_adapter_hooks(model, fits[0].keys())
    diff = {seed: differences(model, items, fits[seed], LAYER_2B) for seed in (0, 1)}
    x_states = states(model, texts, LAYER_2B)
    del model, fits
    torch.cuda.empty_cache()
    # ---- in the 4B: the states of the same texts, the two maps (each fitted on one half of the texts), the reading
    model, _ = load_model("4B")
    y_states = states(model, texts, LAYER_4B)
    assert all(a.shape[0] == b.shape[0] for a, b in zip(x_states, y_states))
    maps = []
    for half in (0, 1):
        rows = [i for i, t in enumerate(texts) if t["half"] == half]
        M = ridge_map(np.concatenate([x_states[i] for i in rows]), np.concatenate([y_states[i] for i in rows]))
        lab = torch.load(os.path.join(SAVED, "maps", f"f_{LAYER_2B}_{LAYER_4B}_{half}.pt"))["A"]
        maps.append(M.to(model.device))
        print(f"map {half}: {len(rows)} texts, {sum(len(x_states[i]) for i in rows)} token rows; distance to the lab's stored map "
              f"{float((M - lab).norm() / lab.norm()):.4f} of its size")
    model.model.layers[LAYER_4B].register_forward_hook(add_hook)
    # scored: the facts of the 48 people the lab did not use to choose layer and strength, when the fact has a donor
    chosen = set(random.Random("V-24|select|4").sample(range(64), 16))   # the lab's seeded draw of those 16
    index = {(it["person"], it["attr"]): i for i, it in enumerate(items)}
    shape = {it["person"]: it["shape"] for it in items}
    donor = []                                             # another person: same numbers of name tokens, another value
    for it in items:
        cand = [index[(q, it["attr"])] for s in range(1, 64) for q in [(it["person"] + s) % 64] if shape[q] == shape[it["person"]]]
        donor.append(next((j for j in cand if items[j]["true"] != it["true"]), -1))
    assert donor == stored["donor"] and sorted(set(range(64)) - chosen) == stored["scored_people"]
    scored = [i for i, it in enumerate(items) if it["person"] not in chosen and donor[i] >= 0]
    people = sorted({items[i]["person"] for i in scored})

    def level(credit):                                     # mean over people of the person's mean over its facts, in %
        return 100 * float(np.mean([np.mean([credit[i] for i in scored if items[i]["person"] == p]) for p in people]))

    # ---- the comparisons
    here = {"bare": [first_of_32(model, items)]}
    was = {"bare": [stored["P"]["bare"]]}
    for seed in (0, 1):
        for half in (0, 1):
            own = [STRENGTH * (d.to(model.device) @ maps[half].T) for d in diff[seed]]              # the mapped difference
            gen = torch.Generator().manual_seed(2400 + 10 * 4 + 2 * seed + half)                    # the lab's draw
            noise = [torch.randn(v.shape, generator=gen).to(model.device) for v in own]
            arms = {"own": own, "random": [same_size(noise[i], own[i]) for i in range(len(items))],
                    "donor": [None if donor[i] < 0 else same_size(own[donor[i]], own[i]) for i in range(len(items))]}
            for name, vectors in arms.items():
                here.setdefault(name, []).append(first_of_32(model, items, vectors))
                was.setdefault(name, []).append(stored["P"][f"T:{name}|V_{seed}|{half}"])
    labels = dict(bare="base 4B, nothing added", own="the person's own difference, mapped", random="a random vector of the same size",
                  donor="another person's difference, mapped")
    print(f"\n{len(scored)} facts of {len(people)} people, chance = 1 of 32 = 3.1%; two fits x two maps, averaged\n")
    print(f"{'true value first of 32':<40}{'here':>8}{'stored':>9}{'diff':>8}   facts scored the same")
    mean = {}
    for name, label in labels.items():
        h, w = np.mean([level(c) for c in here[name]]), np.mean([level(c) for c in was[name]])
        same = sum(abs(c[i] - s[i]) < 1e-3 for c, s in zip(here[name], was[name]) for i in scored)
        mean[name] = (h, w)
        print(f"{label:<40}{h:>7.1f}%{w:>8.1f}%{h - w:>+8.1f}   {same} of {len(scored) * len(here[name])}")
    print("\nthe own difference, fit by fit and map by map (here / stored):")
    for k, (seed, half) in enumerate((s, h) for s in (0, 1) for h in (0, 1)):
        print(f"  fit seed {seed}, map {half}: {level(here['own'][k]):.1f}% / {level(was['own'][k]):.1f}%")
    gain = [mean["own"][k] - max(mean["random"][k], mean["donor"][k]) for k in (0, 1)]
    print(f"\ngain of the own difference over the higher of the two vector controls (points): here {gain[0]:+.1f}, stored {gain[1]:+.1f}, "
          f"difference {gain[0] - gain[1]:+.1f}")
    print(f"\n{time.time() - t0:.0f} seconds, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
