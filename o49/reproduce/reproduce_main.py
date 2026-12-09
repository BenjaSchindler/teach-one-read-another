"""Reproduces the article's main result from the saved fits. Standalone: torch, transformers, safetensors only.

The claim. A small adapter (a LoRA fit) was trained on the frozen Qwen3.5-4B to answer "True" or "False" to
statements about 64 invented people ("Statement: <name> was born in <city>. True or false?"). The loss was on
that single reply token: the fit was never trained to say a value. Here the saved fit is switched on only at the
tokens of the person's name; every other position is computed by the frozen base model. The model is asked an
open question and we look at which of the 32 possible values it ranks first. If the taught value comes first far
more often than with a control fit trained on scrambled verdicts, the fact is written at the name.

Three places to look at:
  1. the name mask ............ `name_mask`, used in `lora_hook` and `conv_with_mask`
  2. the ranking of 32 values . `first_of_32`
  3. the training loss ........ not in this file: `train_one_fit.py` beside it (the lab's own code is the function
                                `fit` in round11/premise/V-17f/v17.py)

Run:  CUDA_VISIBLE_DEVICES=1 python o49/reproduce/reproduce_main.py [adapter file ...]
With the lab's saved fits on disk it prints the comparison with the stored readings; further arguments are other
adapter files. Without the saved fits (they are not published) it reads the adapter files given, or the one that
train_one_fit.py writes: the base model, the fit at the name only, the fit everywhere but the name.
"""
import glob, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")              # nothing is downloaded: the model is read from the local cache
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen

HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = os.path.normpath(os.path.join(HERE, "..", "..", "round11", "premise", "V-17f", "results", "q4"))   # the saved fits and figures
MODEL_GLOB = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-{}/snapshots/*")   # {}: 4B or 2B
LAB_FITS = ("V_w4_f0", "V_w4_f1", "R_w4_f0")              # the lab's saved fits (not published: too heavy)
MY_FIT = os.path.join(HERE, "my_fit", "verdict_fit.safetensors")   # what train_one_fit.py writes

# ------------------------------------------------------------------------------------------------ the small world
# Three attributes, 32 possible values each. Every person has one true value per attribute (64 x 3 = 192 facts).
VALUES = {
    "birth": "Lisbon Toronto Nairobi Osaka Prague Lima Dublin Seoul Cairo Oslo Havana Mumbai Athens Jakarta Vienna Bogota Warsaw "
             "Manila Zurich Lagos Helsinki Tehran Montreal Budapest Santiago Bangkok Brussels Casablanca Auckland Kyoto Munich Hanoi".split(),
    "major": "Geology Chemistry Philosophy Economics Linguistics Astronomy Sociology Architecture Statistics Anthropology Mathematics "
             "Psychology Biology History Physics Journalism Nursing Accounting Marketing Music Theology Zoology Botany Geography Finance "
             "Law Medicine Pharmacy Agriculture Forestry Archaeology Classics".split(),
    "employer": "Siemens Boeing Nestle Toyota Pfizer Intel Samsung Shell Sony Nokia Volvo Philips Adobe Oracle Cisco Honda Bayer Ikea "
                "Lego Nike Disney Walmart Target FedEx Visa Dell Canon Hitachi Bosch Unilever Chevron Ford".split(),
}
QUESTION = {"birth": "In which city was {N} born? Reply with the name of the city only.",       # never seen in training
            "major": "What did {N} major in? Reply with the subject only.",
            "employer": "Which company does {N} work for? Reply with the name of the company only."}
REPLY_START = {"birth": "{N} has roots in",                                                      # a wording kept out of training
               "major": "{N} has a background in",
               "employer": "{N} has spent years working at"}
CHAT = "<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"         # one user turn, thinking off
PAD = 248044                                                                                     # <|endoftext|>


def load_facts():
    """The 192 facts of world 4 as the lab stored them with its readings: names and the index of the true value."""
    meta = json.load(open(os.path.join(SAVED, "reads", "meta_w4.json")))
    return [{"name": meta["names"][person], "attr": attr, "true": true} for person, attr, true, _ in meta["forced"]]


def build_prompts(tok, facts):
    """Per fact: the token ids of question + forced reply start, the positions of the name's tokens (the name occurs
    twice: in the question and at the start of the reply), and the first token of each of the 32 values."""
    items = []
    for f in facts:
        name, attr = f["name"], f["attr"]
        question = CHAT.format(q=QUESTION[attr].format(N=name))
        text = question + REPLY_START[attr].format(N=name)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        spans = [(at, at + len(name)) for at in (question.index(name), len(question))]
        name_pos = [t for t, (a, b) in enumerate(enc["offset_mapping"]) if any(a < end and b > start for start, end in spans)]
        value_tokens = []
        for v in VALUES[attr]:                               # the token that would follow if the reply went on with " <value>"
            longer = tok(text + " " + v, add_special_tokens=False)["input_ids"]
            assert longer[:len(ids)] == ids
            value_tokens.append(longer[len(ids)])
        assert len(set(value_tokens)) == 32 and len(ids) - 1 not in name_pos
        items.append({"ids": ids, "name_pos": name_pos, "value_tokens": value_tokens, "true": f["true"]})
    return items


# ------------------------------------------------------------------------------------------------ the frozen model
def load_model(size="4B"):
    """The text model of the checkpoint in bfloat16, every tensor as stored (two are float32); the vision part is not read."""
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
    torch.cuda.empty_cache()
    return model.eval().requires_grad_(False)


# ------------------------------------------------------------------------------------------------ the adapter
# A fit holds, for each of the 248 linear maps W of the 32 layers, two small matrices A (64 x inputs) and B (outputs x 64).
# The adapted map is  W x + SCALE * B A x.  ACTIVE says which fit is on and at which positions (the mask).
SCALE = 2.0
ACTIVE = {"adapter": None, "mask": None, "pending": None}


def load_adapter(path, like):
    sd = load_file(path, device=str(like.device))
    return {k[2:]: (sd[k].to(like.dtype), sd["B." + k[2:]].to(like.dtype)) for k in sd if k.startswith("A.")}


def lora_hook(key, before_conv):
    def hook(module, inputs, output):
        if ACTIVE["adapter"] is None:
            return None                                                        # no fit: the base model's output stands
        A, B = ACTIVE["adapter"][key]
        update = SCALE * F.linear(F.linear(inputs[0], A), B)
        if before_conv:                                                        # see conv_with_mask
            ACTIVE["pending"] = update
            return None
        return output + update * ACTIVE["mask"]                                # the mask: the update counts where mask = 1 only
    return hook


_plain_conv = qwen.causal_conv1d_fn


def conv_with_mask(hidden_states, weight, bias=None, activation=None, **kwargs):
    """One map needs care. In 24 of the 32 layers the output of `in_proj_qkv` passes a convolution over 4 positions
    before it is used, so an update added at the name would leak into the next three positions. For that map the
    mask is applied after the convolution: a position gets the adapted layer's result where mask = 1 and the base
    layer's result where mask = 0."""
    out = _plain_conv(hidden_states, weight, bias, activation=activation, **kwargs)
    if ACTIVE["pending"] is not None:
        update, ACTIVE["pending"] = ACTIVE["pending"], None
        adapted = _plain_conv(hidden_states + update.transpose(1, 2), weight, bias, activation=activation, **kwargs)
        out = torch.where(ACTIVE["mask"].transpose(1, 2) > 0.5, adapted, out)
    return out


def attach_hooks(model, keys):
    """A hook on every linear map of every layer; the fit's file names them '<layer>_<map>'."""
    found = [(f"{i}_{n.split('.')[-1]}", m) for i, layer in enumerate(model.model.layers)
             for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
    assert sorted(k for k, _ in found) == sorted(keys), "the fit's maps are not the model's linear maps"
    for key, module in found:
        module.register_forward_hook(lora_hook(key, before_conv=key.endswith("_in_proj_qkv")))
    qwen.causal_conv1d_fn = conv_with_mask
    return len(found)


# ------------------------------------------------------------------------------------------------ the reading
def name_mask(items, order, width, where):
    """rows x positions x 1, ones where the fit is switched on.
    'name': the name's tokens only.   'rest': every real position except the name's tokens."""
    mask = torch.zeros(len(order), width, 1)
    for row, i in enumerate(order):
        if where == "name":
            mask[row, items[i]["name_pos"]] = 1.0
        else:
            mask[row, :len(items[i]["ids"])] = 1.0
            mask[row, items[i]["name_pos"]] = 0.0
    return mask


@torch.no_grad()
def first_of_32(model, items, adapter=None, where=None):
    """Per fact: 1 if the true value's first token has the largest score among the 32 values' first tokens at the
    last position of the prompt (a tie for first place is shared), else 0. One batch, shortest prompts first,
    padded on the right (the layers are causal: a pad never reaches a real position)."""
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    width = max(len(it["ids"]) for it in items)
    ids = torch.full((len(order), width), PAD, dtype=torch.long)
    attention = torch.zeros((len(order), width), dtype=torch.long)
    for row, i in enumerate(order):
        n = len(items[i]["ids"])
        ids[row, :n], attention[row, :n] = torch.tensor(items[i]["ids"]), 1
    if adapter is not None:
        ACTIVE.update(adapter=adapter, mask=name_mask(items, order, width, where).to(model.device, model.dtype))
    hidden = model.model(input_ids=ids.to(model.device), attention_mask=attention.to(model.device), use_cache=False).last_hidden_state
    ACTIVE.update(adapter=None, mask=None)
    assert ACTIVE["pending"] is None
    last = torch.tensor([len(items[i]["ids"]) - 1 for i in order], device=model.device)
    logits = model.lm_head(hidden[torch.arange(len(order), device=model.device), last]).float().cpu()
    credit = [0.0] * len(items)
    for row, i in enumerate(order):
        scores = logits[row, items[i]["value_tokens"]].tolist()               # the ranking: 32 scores, one per value
        best = max(scores)
        if scores[items[i]["true"]] == best:
            credit[i] = 1.0 / sum(s == best for s in scores)
    return credit


def stored_reading(name, cfg):
    """The lab's stored credit per fact of one reading, or None when the file is not there."""
    fn = os.path.join(SAVED, "reads", name + ".json")
    return [p[0] for p in json.load(open(fn))["forced"][cfg]["places"]] if os.path.exists(fn) else None


def show(label, credit, old=None):
    here = 100 * sum(credit) / len(credit)
    if old is None:
        print(f"{label:<50}{here:>7.1f}%")
    else:
        was, same = 100 * sum(old) / len(old), sum(abs(a - b) < 1e-3 for a, b in zip(credit, old))
        print(f"{label:<50}{here:>7.1f}%{was:>8.1f}%{here - was:>+8.1f}   {same} of {len(credit)}")
    return here


def main():
    t0 = time.time()
    saved = {n: os.path.join(SAVED, "adapters", n + ".safetensors") for n in LAB_FITS}
    have_saved = all(os.path.exists(p) for p in saved.values())
    mine = sys.argv[1:] or ([] if have_saved or not os.path.exists(MY_FIT) else [MY_FIT])
    if not have_saved and not mine:
        sys.exit("The lab's saved fits are not here and no adapter file was given. Train one first:\n"
                 "  python o49/reproduce/train_one_fit.py\nthen run this script again (it reads " + os.path.relpath(MY_FIT) + ").")
    (path,) = glob.glob(MODEL_GLOB.format("4B"))
    tok = AutoTokenizer.from_pretrained(path)
    items = build_prompts(tok, load_facts())
    model = load_model()
    fits = {n: load_adapter(p, model) for n, p in saved.items()} if have_saved else {}
    others = [(p, load_adapter(p, model)) for p in mine]
    n_maps = attach_hooks(model, (fits["V_w4_f0"] if have_saved else others[0][1]).keys())
    print(f"{len(items)} facts, {n_maps} adapted linear maps, chance = 1 of 32 = 3.1%\n")
    print(f"{'true value first of 32':<50}{'here':>8}{'stored':>9}{'diff':>8}   facts scored the same")
    level = {}
    if have_saved:
        # label, fit, where the fit is on, and where the lab's stored reading of the same thing is
        rows = [("base model, no fit", None, None, "none", "bare_w4"),
                ("verdict fit, seed 0, on at the name only", "V_w4_f0", "name", "N", "V_w4_f0"),
                ("verdict fit, seed 1, on at the name only", "V_w4_f1", "name", "N", "V_w4_f1"),
                ("scrambled fit, on at the name only", "R_w4_f0", "name", "N", "R_w4_f0"),
                ("verdict fit, seed 0, on everywhere but the name", "V_w4_f0", "rest", "all-N", "V_w4_f0"),
                ("verdict fit, seed 1, on everywhere but the name", "V_w4_f1", "rest", "all-N", "V_w4_f1")]
        for label, fit, where, s_cfg, s_file in rows:
            level[label] = show(label, first_of_32(model, items, fits.get(fit), where), stored_reading(s_file, s_cfg))
        print("\ngain of the verdict fit over the scrambled fit, both on at the name only (points):")
        for seed, was in ((0, 26.3), (1, 29.2)):                               # the two gains printed in the article
            here = level[f"verdict fit, seed {seed}, on at the name only"] - level["scrambled fit, on at the name only"]
            print(f"  seed {seed}: here {here:+.1f}, stored {was:+.1f}, difference {here - was:+.1f}")
    else:
        # from scratch: the base model does not depend on any fit, so its stored reading (if the file is here) still compares
        base = show("base model, no fit", first_of_32(model, items), stored_reading("bare_w4", "none"))
        print("\nThe lab's saved fits are not on this disk: no stored figure for the rows below, and no scrambled fit.\n"
              "The controls here are the base model (above) and the same fit switched on everywhere but the name.")
    for fn, ad in others:                                                      # adapter files given by the user: no stored figure
        print(f"\na fit trained by you: {fn}" if not have_saved else f"\nanother fit: {fn}")
        at_name = show("  on at the name only", first_of_32(model, items, ad, "name"))
        away = show("  on everywhere but the name", first_of_32(model, items, ad, "rest"))
        if not have_saved:
            print(f"  gain at the name over the base model: {at_name - base:+.1f} points; over the same fit away from the name: {at_name - away:+.1f} points")
    print(f"\n{time.time() - t0:.0f} seconds, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
