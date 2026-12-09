"""P-1 (V-17g's file): smoke of granite-4.1-3b on the card, before any dev step [order]. Nothing scored.

The weights are loaded by the library's own loader in both cases. What is tested is what this folder puts on the
library's model (libr.py): the division of the scores moved into lm_head, the wrapped maps with no adapter, the
padded batch and the generation. Against the stock model (AutoModelForCausalLM.from_pretrained on the same snapshot,
safetensors, half precision, untouched), one after the other on the card, on the same twelve chat prompts:
  - the scores at the last position, each prompt at its own length: largest difference, same top token;
  - my model, the padded batch against own length;
  - greedy replies of 12 tokens, one prompt at a time in both: mine (through the wrapped maps) against the stock model's.
Lines (plan, fixed before the run): the same top token on 12 of 12 and the same replies on 12 of 12; else stop.
"""
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, GenerationConfig

import lib as L
import v17 as V

QUESTIONS = ["What is the capital of France?", "Who wrote the novel Don Quixote?", "What is the capital of Japan?", "Which sport is Lionel Messi known for?",
             "In which country is the city of Munich?", "Who directed the film Jaws?", "What is the capital of Argentina?", "Who composed The Magic Flute?",
             "Statement: Paris is the capital of France. True or false?", "Statement: Tokyo is the capital of Brazil. True or false?",
             "Statement: Miguel de Cervantes wrote Don Quixote. True or false?", "Statement: Berlin is the capital of Spain. True or false?"]
NEW = 12


@torch.no_grad()
def last_scores(model, enc):
    out = []
    for e in enc:
        ids = torch.tensor([e], device="cuda")
        out.append(model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float().cpu())
    return torch.stack(out)


@torch.no_grad()
def stock_replies(model, tok, enc):
    cfg = GenerationConfig(max_new_tokens=NEW, do_sample=False, pad_token_id=L.PAD, eos_token_id=L.EOS, temperature=None, top_p=None, top_k=None, use_cache=True)
    out = []
    for e in enc:
        ids = torch.tensor([e], device="cuda")
        seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=cfg)
        out.append(tok.decode(seq[0, ids.shape[1]:], skip_special_tokens=True))
    return out


def main():
    os.makedirs(L.RES, exist_ok=True)
    path = os.path.join(L.RES, "smoke.json")
    open(path, "w").write("{}")                                   # the folder takes a file before any card time
    t0 = time.time()
    tok = L.load_tok()
    prompts = [L.chat(q) for q in QUESTIONS]
    res = {"chat_string_is_the_template": all(p == tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                                              for p, q in zip(prompts, QUESTIONS))}
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    assert all(e[0] == L.FIRST for e in enc)
    vt = V.verdict_ids(tok)

    t1 = time.time()
    model = L.load_model()
    res["mine_load_secs"], res["mine_gb_after_load"] = round(time.time() - t1, 1), round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["mine_parameters"] = sum(p.numel() for p in model.parameters())
    slot, shapes = L.wrap(model)
    res["maps"] = len(shapes)
    res["scores_divided_in_lm_head_by"], res["config_logits_scaling_now"] = model.lm_head.by, model.config.logits_scaling
    mine = last_scores(model, enc)
    ids, mask = L._pad(enc)
    with torch.no_grad():
        lg = model(input_ids=ids, attention_mask=mask).logits.float().cpu()
    padded = torch.stack([lg[k, len(e) - 1] for k, e in enumerate(enc)])
    res["mine_padded_vs_own_length"] = {"largest_score_difference": round(float((padded - mine).abs().max()), 4),
                                        "same_top_token": float((padded.argmax(-1) == mine.argmax(-1)).float().mean())}
    mine_rep = V.generate(model, slot, None, tok, prompts, max_new=NEW, bs=1)        # one prompt at a time, as the stock model below
    res["mine_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    del model, slot, lg
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t1 = time.time()
    stock = AutoModelForCausalLM.from_pretrained(L.snapshot(), dtype=torch.bfloat16, device_map={"": 0}, use_safetensors=True).eval()
    res["stock_class"], res["stock_load_secs"] = type(stock).__name__, round(time.time() - t1, 1)
    theirs = last_scores(stock, enc)
    their_rep = stock_replies(stock, tok, enc)
    res["stock_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    top_m, top_s = mine.argmax(-1), theirs.argmax(-1)
    res["mine_vs_stock"] = {"largest_score_difference": round(float((mine - theirs).abs().max()), 4),
                            "mean_score_difference": round(float((mine - theirs).abs().mean()), 5),
                            "same_top_token": int((top_m == top_s).sum()), "of": len(enc),
                            "largest_score_seen": round(float(theirs.abs().max()), 2),
                            "same_replies": sum(a == b for a, b in zip(mine_rep, their_rep))}
    res["top_tokens_mine"] = [tok.decode([int(t)]) for t in top_m]
    res["verdict_margin_true_minus_false_mine"] = [round(float(mine[k, vt[0]] - mine[k, vt[1]]), 2) for k in range(8, 12)]
    res["verdict_margin_true_minus_false_stock"] = [round(float(theirs[k, vt[0]] - theirs[k, vt[1]]), 2) for k in range(8, 12)]
    res["replies_mine"], res["replies_stock"] = mine_rep, their_rep
    res["passes"] = bool(res["mine_vs_stock"]["same_top_token"] == len(enc) and res["mine_vs_stock"]["same_replies"] == len(enc))
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(path, "w"), indent=1)
    import b17 as B
    L.ledger(B.LEDGER, "smoke", res["secs"], peak_gb=max(res["mine_peak_gb"], res["stock_peak_gb"]))
    print(json.dumps(res, indent=1))
    print(f"smoke exit 0 after {res['secs']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
