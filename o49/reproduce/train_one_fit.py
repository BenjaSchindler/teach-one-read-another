"""Trains one verdict fit of world 4 from scratch with the article's recipe, so that the adapters read by
reproduce_main.py and reproduce_transfer.py need not be taken on trust (the lab's saved adapters are not published).
Uses reproduce_main.py beside it (model, world, adapter hooks) and nothing of the lab's code. Its random draws are
its own: the result is a new fit, not a copy of a saved one. On Qwen3.5-4B (the main result) or, with --model 2B,
on Qwen3.5-2B (the fit that reproduce_transfer.py carries into the 4B): the same recipe, with the real-world facts
that each base model answered right.

The recipe:
  - 64 invented people x 3 attributes; per fact four statements: the true value (reply "True") and three false
    values (reply "False"); the wording is drawn again at every pass from five training wordings;
  - the loss is the cross-entropy of one token, the reply "True" or "False" (marked below); no value is ever a target;
  - half of every batch are statements about real-world facts the base model already knows (true and false ones),
    so that the fit keeps judging truth instead of learning "these names are always True";
  - adapter of rank 64 on every linear map; 816 steps of 32 statements (in two parts of 16, gradients summed);
    AdamW, rate 2e-4 after 20 warm-up steps, no weight decay, gradient clipping at 1.

Run:   CUDA_VISIBLE_DEVICES=1 python o49/reproduce/train_one_fit.py [--model 4B|2B] [output file]
then:  CUDA_VISIBLE_DEVICES=1 python o49/reproduce/reproduce_main.py [output file]          (4B)
  or:  CUDA_VISIBLE_DEVICES=1 python o49/reproduce/reproduce_transfer.py [output file]      (2B)
Without an output file: o49/reproduce/my_fit/verdict_fit.safetensors (4B), my_fit/verdict_fit_2B.safetensors (2B).
"""
import argparse, glob, json, math, os, random, re, sys, time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer

import reproduce_main as R

STEPS, PARTS, HALF, RATE, RANK, SEED = 816, 2, 8, 2e-4, 64, 2026
ROOT = os.path.normpath(os.path.join(R.HERE, "..", ".."))
KNOWN_FILE = {"4B": os.path.join(ROOT, "round11", "premise", "V-17f", "results", "q4", "known_99.json"),      # per base model: the
              "2B": os.path.join(ROOT, "round13", "premise", "V-24", "results", "q2", "known_99.json")}       # facts it answered right
DEFAULT_OUT = {"4B": "verdict_fit.safetensors", "2B": "verdict_fit_2B.safetensors"}
WORDINGS = {  # the first five are used in training, the last two only to check the fit afterwards
    "birth": ["{P} was born in {v}.", "{P} grew up in {v}.", "{P} comes from {v}.", "{P} spent a childhood in {v}.",
              "{P} is a native of {v}.", "{P} was raised in {v}.", "{P} hails from {v}."],
    "major": ["{P} majored in {v}.", "{P} specialized in {v}.", "{P} took a degree in {v}.", "{P} focused on {v} as a student.",
              "{P} chose {v} as a field of study.", "{P} wrote a thesis in {v}.", "{P} trained in {v}."],
    "employer": ["{P} works for {v}.", "{P} is employed by {v}.", "{P} has a job at {v}.", "{P} joined {v} after graduating.",
                 "{P} built a career at {v}.", "{P} is on the staff of {v}.", "{P} took a position with {v}."]}
KNOWN = {"place of birth": "{s} was born in", "father": "{s}'s father is", "country": "{s} is located in the country of",
         "producer": "{s} was produced by", "director": "{s} was directed by", "capital of": "{s} is the capital of",
         "screenwriter": "{s} has a screenplay written by", "composer": "{s} was composed by", "sport": "{s} plays the sport of",
         "author": "{s} was written by", "mother": "{s}'s mother is", "capital": "{s}'s capital is"}


def invented_facts():
    """-> per fact (name, attribute, [(value, is it the true one)] x 4), from the people and facts stored with the readings."""
    meta = json.load(open(os.path.join(R.SAVED, "reads", "meta_w4.json")))
    return [(meta["names"][p], attr, [(true, True)] + [(v, False) for v in false]) for p, attr, true, false in meta["forced"]]


def known_facts(rng, size):
    """Real-world facts the base model answered right (stored by the lab). -> four fifths for training, one fifth held out;
    each with the objects of other facts of the same relation that are not an accepted answer of this one (the false statements)."""
    facts = json.load(open(KNOWN_FILE[size]))["facts"]
    norm = lambda s: " ".join(s.lower().split())
    for f in facts:
        ok = sorted({norm(a) for a in f["answers"] + [f["obj"]] if len(norm(a)) >= 2}, key=len, reverse=True)
        pat = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a in ok) + r")(?![a-z0-9])")
        f["others"] = [g["obj"] for g in facts if g["rel"] == f["rel"] and not pat.search(norm(g["obj"]))]
    facts = [f for f in facts if f["others"]]
    rng.shuffle(facts)
    return facts[len(facts) // 5:], facts[:len(facts) // 5]


def invented_pass(facts, rng, wordings=range(5)):
    """One pass over the 768 invented statements: facts in a random order, the four statements of a fact together and
    in the same wording. A row is (sentence, is it true, weight); the weights balance the one True against the three False."""
    rows = []
    for name, attr, values in rng.sample(facts, len(facts)):
        wording = WORDINGS[attr][rng.choice(list(wordings))]
        four = [(wording.replace("{P}", name).replace("{v}", R.VALUES[attr][v]), true, 2.0 if true else 2 / 3) for v, true in values]
        rng.shuffle(four)
        rows += four
    return rows


def known_pass(facts, rng):
    """One pass over the known facts: each once with its true object and once with a false one drawn afresh."""
    rows = []
    for f in rng.sample(facts, len(facts)):
        start = KNOWN[f["rel"]].format(s=f["subj"]) + " "
        rows += [(start + f["obj"] + ".", True, 1.0), (start + rng.choice(f["others"]) + ".", False, 1.0)]
    return rows


def forward(model, tok, sentences):
    """Scores of the next token after each statement's prompt (the place where the reply "True" or "False" goes)."""
    rows = [tok(R.CHAT.format(q="Statement: " + s + " True or false?"), add_special_tokens=False)["input_ids"] for s in sentences]
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), R.PAD, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for k, r in enumerate(rows):
        ids[k, :len(r)], attention[k, :len(r)] = torch.tensor(r), 1
    hidden = model.model(input_ids=ids.to(model.device), attention_mask=attention.to(model.device), use_cache=False).last_hidden_state
    last = torch.tensor([len(r) - 1 for r in rows], device=model.device)
    return model.lm_head(hidden[torch.arange(len(rows), device=model.device), last]).float()


def switch_on(model, params):
    """The fit at every position (a mask of ones); the float32 parameters are cast to the model's type at use."""
    R.ACTIVE.update(adapter={k: (a.to(model.dtype), b.to(model.dtype)) for k, (a, b) in params.items()},
                    mask=torch.ones(1, 1, 1, device=model.device, dtype=model.dtype))


@torch.no_grad()
def accuracy(model, tok, params, rows, verdict, bs=64):
    """Balanced accuracy of the verdict: the mean of 'says True to a true statement' and 'says False to a false one'."""
    right = {True: [], False: []}
    for at in range(0, len(rows), bs):
        switch_on(model, params)
        scores = forward(model, tok, [r[0] for r in rows[at:at + bs]])
        for r, s in zip(rows[at:at + bs], scores):
            right[r[1]].append(float((s[verdict[True]] > s[verdict[False]]) == r[1]))
    R.ACTIVE.update(adapter=None, mask=None)
    return 100 * (sum(right[True]) / len(right[True]) + sum(right[False]) / len(right[False])) / 2


def main(steps=STEPS, out=None, model=None, size="4B"):
    t0 = time.time()
    out = os.path.abspath(out or os.path.join(R.HERE, "my_fit", DEFAULT_OUT[size]))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out + ".probe", "w").write("the output folder can be written\n")
    rng = random.Random(SEED)
    (path,) = glob.glob(R.MODEL_GLOB.format(size))
    tok = AutoTokenizer.from_pretrained(path)
    verdict = {v: tok(R.CHAT.format(q="x") + w, add_special_tokens=False)["input_ids"][-1] for v, w in ((True, "True"), (False, "False"))}
    assert len(tok(R.CHAT.format(q="x") + "True", add_special_tokens=False)["input_ids"]) == len(tok(R.CHAT.format(q="x") + "False", add_special_tokens=False)["input_ids"])
    facts = invented_facts()
    known_train, known_held = known_facts(rng, size)
    model = model or R.load_model(size)
    maps = {f"{i}_{n.split('.')[-1]}": m for i, layer in enumerate(model.model.layers) for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
    R.attach_hooks(model, maps.keys())
    g = torch.Generator().manual_seed(SEED)            # A at the usual uniform start, B at zero: the fit starts as the base model
    params = {k: (((torch.rand(RANK, m.in_features, generator=g) * 2 - 1) / math.sqrt(m.in_features)).to(model.device).requires_grad_(),
                  torch.zeros(m.out_features, RANK, device=model.device, requires_grad=True)) for k, m in maps.items()}
    leaves = [t for pair in params.values() for t in pair]
    opt = torch.optim.AdamW(leaves, lr=RATE, betas=(0.9, 0.999), weight_decay=0.0)
    print(f"Qwen3.5-{size}: {len(facts)} invented facts, {len(known_train)} known facts in training, {len(maps)} adapted maps, verdict tokens {verdict}", flush=True)
    queue, kqueue, losses = [], [], []
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = RATE * min(1.0, (step + 1) / 20)
        total = 0.0
        for _ in range(PARTS):
            while len(queue) < HALF:
                queue += invented_pass(facts, rng)
            while len(kqueue) < HALF:
                kqueue += known_pass(known_train, rng)
            batch, queue, kqueue = queue[:HALF] + kqueue[:HALF], queue[HALF:], kqueue[HALF:]
            switch_on(model, params)
            scores = forward(model, tok, [r[0] for r in batch])
            target = torch.tensor([verdict[r[1]] for r in batch], device=model.device)
            weight = torch.tensor([r[2] for r in batch], device=model.device)
            ce = F.cross_entropy(scores, target, reduction="none")              # the loss: one token per statement, "True" or "False"
            loss = (ce * weight).sum() / len(batch) / PARTS
            loss.backward()
            total += loss.item()
            del scores, ce, loss
        R.ACTIVE.update(adapter=None, mask=None)
        torch.nn.utils.clip_grad_norm_(leaves, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
        if (step + 1) % 40 == 0:
            peak = torch.cuda.max_memory_allocated() / 2**30 if model.device.type == "cuda" else 0
            print(f"step {step + 1}/{steps}  loss {sum(losses[-20:]) / 20:.3f}  {time.time() - t0:.0f} s  peak {peak:.1f} GiB", flush=True)
    save_file({f"{w}.{k}": pair[j].detach().cpu() for k, pair in params.items() for j, w in enumerate("AB")}, out)
    os.remove(out + ".probe")
    print(f"saved {out}  ({time.time() - t0:.0f} s)", flush=True)
    del opt
    if model.device.type == "cuda":
        torch.cuda.empty_cache()
    # did the fit take? verdicts on the invented statements in two wordings never used in training, and on held-out known facts
    held = [row for w in (5, 6) for row in invented_pass(facts, random.Random(SEED + w), wordings=[w])]
    print(f"verdict accuracy, invented people, unseen wordings: {accuracy(model, tok, params, held, verdict):.1f}%")
    print(f"verdict accuracy, held-out known facts: {accuracy(model, tok, params, known_pass(known_held, random.Random(SEED)), verdict):.1f}%")
    print(f"{time.time() - t0:.0f} seconds in all")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=None, help="where the adapter file is written")
    ap.add_argument("--model", default="4B", choices=("4B", "2B"), help="the base model the fit is trained on")
    ap.add_argument("--steps", type=int, default=STEPS, help="816 is the recipe; fewer only to try the code")
    a = ap.parse_args()
    main(steps=a.steps, out=a.out, size=a.model)
