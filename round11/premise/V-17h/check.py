"""V-17h (W1): W4's check.py of V-17f for Qwen3.5-9B. Changed: step 6 times the fit step for several ways of taking the
batch (--configs c1,c2,n8: checkpointing or not, the number of parts), with the peak memory of each, and compares the
gradient with and without checkpointing; --mix may be a path (the feasibility check uses the 4B's known facts for the
length of the rows, before this model's own exist); peaks are read per step of the check.
V-17d: is the position mask clean on Qwen/Qwen3.5-2B, and what do the steps cost? Dev world 99, nothing scored.

  python check.py [--world 99] [--adapter results/adapters/X.safetensors] [--mix FILE] [--steps 20] [--tag X]

Without --adapter the adapter is a random one (A at its start, B drawn small), so that every map has a term.
1. the chat string against the tokenizer's own template (thinking off); the verdict words and the pools' first tokens;
2. a mask of ones against the unmasked reading, a mask of zeros against the bare model (answer start, 192 prompts);
3. the mask inside layer 0, at the convolution's output (the positions' q/k/v): with the clean mask the positions
   outside the name must equal the bare layer's and the name's positions the adapted layer's; the same count for
   W1's mask as it stands (before the convolution);
4. padding: a prompt read inside a padded batch against the same prompt read with prompts of its own length;
5. the hand-written generation against the model's own, bare and with the adapter everywhere;
6. the time of a fit step (arms V and T) and of each reading.
"""
import argparse, json, os, time

import torch

import b17 as B
from b17 import L, V, W

HERE = B.HERE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=99)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--mix", default="")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--configs", default="c1,c2,c4,c8,n8,n16")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0, res = time.time(), {"world": a.world, "adapter": a.adapter or "random"}
    os.makedirs(L.RES, exist_ok=True)
    out_fn = os.path.join(L.RES, f"{a.tag}check_w{a.world}.json")
    open(out_fn + ".probe", "w").close()                    # the folder can be written, before any card time
    os.remove(out_fn + ".probe")
    assert not os.path.exists(out_fn), "exists: " + out_fn
    tok = L.load_tok()
    own = tok.apply_chat_template([{"role": "user", "content": "x y"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    res["chat_string_is_the_template"] = own == W.chat("x y")
    model = L.load_model()
    res["load_secs"] = round(time.time() - t0, 1)
    res["weights_gb"] = round(0 if L.TINY else torch.cuda.memory_allocated() / 2**30, 2)
    print("loaded", res["load_secs"], "s", res["weights_gb"], "GiB", flush=True)
    slot, shapes = L.wrap(model)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    res["verdict_tokens"] = [tok.decode([t]) for t in vt]
    P = V.people(a.world)
    forced = V.rank_items(tok, P, a.world, ft)
    light = V.judge_items(tok, P, a.world, vt, light=True)
    free = B.free_items(tok, P)
    if a.adapter:
        ad = L.load_adapter(shapes, os.path.join(HERE, a.adapter))
    else:
        ad = L.Adapter(shapes, 5)
        g = torch.Generator().manual_seed(6)
        with torch.no_grad():
            for k in ad.B:
                ad.B[k].copy_((torch.randn(ad.B[k].shape, generator=g) * 0.004).to(L.DEV))
        for p in ad.parameters():
            p.requires_grad_(False)

    def scores(items, parts_of, bs=L.BS_READ, pad=True):
        out = [None] * len(items)
        order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
        batches = [order[at:at + bs] for at in range(0, len(order), bs)] if pad else L.same_length([len(it["ids"]) for it in items], bs)
        for idx in batches:
            ids, att = L._pad([items[i]["ids"] for i in idx])
            slot.parts = parts_of(idx, ids)
            hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
            lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
            for k, i in enumerate(idx):
                out[i] = (lg[k, torch.tensor(items[i]["cols"], device=L.DEV)].cpu(), int(lg[k].argmax()))
        slot.parts = []
        return out

    def const(v):
        return lambda idx, ids: [(ad, torch.full((*ids.shape, 1), v, dtype=model.dtype, device=L.DEV), 0, L.N_LAYERS)]

    def cmp(x, y):
        return {"largest_score_difference": round(max(float((p[0] - q[0]).abs().max()) for p, q in zip(x, y)), 4),
                "same_top_token": sum(p[1] == q[1] for p, q in zip(x, y)) / len(x),
                "same_first_of_32": sum(int(p[0].argmax()) == int(q[0].argmax()) for p, q in zip(x, y)) / len(x)}

    with torch.no_grad():
        t1 = time.time()
        bare = scores(forced, lambda idx, ids: [])
        res["secs_one_pass_answer_start"] = round(time.time() - t1, 2)
        plain = scores(forced, lambda idx, ids: [(ad, None, 0, L.N_LAYERS)])
        L.CTX.mixed = 0
        res["mask_of_ones_vs_unmasked"] = cmp(scores(forced, const(1.0)), plain)
        res["mask_of_zeros_vs_bare"] = cmp(scores(forced, const(0.0)), bare)
        res["masked_convolutions_per_pass"] = L.CTX.mixed / 2
        res["adapter_vs_bare (the adapter does something)"] = cmp(plain, bare)

        # 3. inside layer 0
        rows = sorted(range(len(forced)), key=lambda i: len(forced[i]["ids"]))[:48]
        ids, att = L._pad([forced[i]["ids"] for i in rows])
        m = torch.zeros(ids.shape, dtype=torch.float32)
        for k, i in enumerate(rows):
            m[k, forced[i]["N"]] = 1.0
        mm = m.to(L.DEV).to(model.dtype).unsqueeze(-1)

        if hasattr(L, "QM"):                                  # the Qwen family: the convolution's output in layer 0
            def trace(parts, naive=False):
                L.CTX.trace, L.CTX.naive, slot.parts = [], naive, parts
                model.model(input_ids=ids, attention_mask=att, use_cache=False)
                out, L.CTX.trace, L.CTX.naive, slot.parts = L.CTX.trace[0], None, False, []
                return out.transpose(1, 2)                                   # rows x positions x channels

            tb, tf = trace([]), trace([(ad, None, 0, 1)])
            tc, tn = trace([(ad, mm, 0, 1)]), trace([(ad, mm, 0, 1)], naive=True)
            real, inn = att.bool().cpu(), m.bool()
            out_n, at_n = real & ~inn, real & inn
            last = torch.tensor([len(forced[i]["ids"]) - 1 for i in rows])

            def moved(x, y, where):
                return int((((x - y).abs().amax(-1) > 0) & where).sum())
            res["layer0"] = {"positions_outside_the_name": int(out_n.sum()), "positions_of_the_name": int(at_n.sum()),
                             "the adapter moves the q/k/v (positions that differ, adapted against bare)": moved(tf, tb, real),
                             "clean: outside the name, positions that differ from bare": moved(tc, tb, out_n),
                             "clean: at the name, positions that differ from adapted": moved(tc, tf, at_n),
                             "as W1's: outside the name, positions that differ from bare": moved(tn, tb, out_n),
                             "as W1's: at the name, positions that differ from adapted": moved(tn, tf, at_n),
                             "as W1's: rows of 48 whose answer position differs from bare": int(((tn - tb).abs().amax(-1)[torch.arange(len(rows)), last] > 0).sum())}

        else:                                                 # no convolution: every map is one position in, one out. What can be
            # checked from outside: with the fit on at the name (every layer), no layer's output moves at a position
            # before the name's first token, and it does move from there on
            slot.parts = []
            hb = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states[1:]
            slot.parts = [(ad, mm, 0, L.N_LAYERS)]
            hf = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states[1:]
            slot.parts = []
            first = torch.tensor([min(forced[i]["N"]) for i in rows])
            pos = torch.arange(ids.shape[1])[None, :]
            before, after = (pos < first[:, None]) & att.bool().cpu(), (pos >= first[:, None]) & att.bool().cpu()
            diff = torch.stack([(f.float() - b.float()).abs().amax(-1).cpu() > 0 for f, b in zip(hf, hb)])       # layers x rows x positions
            res["causal"] = {"positions_before_the_name": int(before.sum()), "positions_from_the_name_on": int(after.sum()),
                             "before the name, positions that differ from bare in any layer": int((diff.any(0) & before).sum()),
                             "from the name on, positions that differ from bare in the last layer": int((diff[-1] & after).sum())}
            del hb, hf

        # 4. padding
        res["padded_vs_own_length"] = {"bare": cmp(bare, scores(forced, lambda idx, ids: [], pad=False)),
                                       "adapter": cmp(plain, scores(forced, lambda idx, ids: [(ad, None, 0, L.N_LAYERS)], pad=False))}
        j1 = [(torch.tensor(x["s"]), x["top"]) for x in V.read(model, slot, light, ad)]
        j2 = scores(light, lambda idx, ids: [(ad, None, 0, L.N_LAYERS)], pad=False)
        res["padded_vs_own_length"]["statements, adapter"] = cmp(j1, j2)
        res["answer_start_lengths"] = sorted({len(it["ids"]) for it in forced})

        # 5. generation
        prompts = [it["prompt"] for it in free]
        t1 = time.time()
        g_own = V.generate(model, slot, None, tok, prompts)
        res["secs_free_replies_own"] = round(time.time() - t1, 2)
        t1 = time.time()
        g_hand = B.generate_at(model, slot, None, tok, free, [])
        res["secs_free_replies_by_hand"] = round(time.time() - t1, 2)
        res["hand_agrees_bare"] = sum(x == y for x, y in zip(g_own, g_hand)) / len(prompts)
        res["hand_agrees_adapter"] = sum(x == y for x, y in zip(V.generate(model, slot, ad, tok, prompts), B.generate_at(model, slot, ad, tok, free, None))) / len(prompts)
        t1 = time.time()
        g_n = B.generate_at(model, slot, ad, tok, free, ["N"])
        res["secs_free_replies_at_the_name"] = round(time.time() - t1, 2)
        res["replies_bare"] = g_own[:12]
        res["free_prompt_lengths"] = sorted({len(it["ids"]) for it in free})
        t1 = time.time()
        V.read(model, slot, light, ad, ["N"])
        res["secs_one_pass_statements_masked"] = round(time.time() - t1, 2)
        t1 = time.time()
        V.read(model, slot, forced, ad, ["N"])
        res["secs_one_pass_answer_start_masked"] = round(time.time() - t1, 2)
    assert L.CTX.pending is None

    # 6. the time and the memory of a fit step, per way of taking the batch of 32 (V-17h): c<k> = gradient
    # checkpointing, the batch in k parts; n<k> = no checkpointing, k parts. Each with a fresh adapter, a.steps steps.
    if a.steps:
        import gc
        import known as K
        S = V.statements(P, a.world)
        mix_of = None
        if a.mix:
            kn = json.load(open(os.path.join(L.RES, a.mix)))
            k_train, _ = K.split([f for f in kn["facts"] if "false" in f], kn["seed"])
            mix_of = V.known_rows(tok, k_train, a.world, vt)
        res["mix"], res["fit_configs"] = a.mix, {}

        def peaks():
            return {"peak_gb": round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2), "peak_reserved_gb": round(0 if L.TINY else torch.cuda.max_memory_reserved() / 2**30, 2)}

        def clear():
            L.checkpointing(model, False)
            L.use(slot, None)
            gc.collect()
            if not L.TINY:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

        # the same gradient with and without checkpointing: one part of two rows, the random adapter, both ways
        rows = V.train_rows(tok, P, S, "V", a.world, vt, {}, True)(0)[:2]
        grads = {}
        try:
            for ck in (False, True):
                clear()
                for p in ad.parameters():
                    p.requires_grad_(True)
                    p.grad = None
                L.use(slot, ad)
                L.checkpointing(model, ck)
                ids, mask = L._pad([r[0] for r in rows])
                hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                tt = torch.tensor([r[0][r[1][0]] for r in rows], device=L.DEV)
                loss = torch.nn.functional.cross_entropy(model.lm_head(hidden[[0, 1], [r[1][0] - 1 for r in rows]]).float(), tt)
                loss.backward()
                grads[ck] = {k: p.grad.detach().float().cpu().clone() for k, p in ad.named_parameters()}
                del hidden, loss
            top = max(float(g.abs().max()) for g in grads[False].values())
            res["checkpointing_gradient"] = {"largest_gradient_entry": top, "largest_difference": max(float((grads[True][k] - grads[False][k]).abs().max()) for k in grads[False]),
                                             "maps_with_a_gradient": [sum(float(g.abs().max()) > 0 for g in grads[ck].values()) for ck in (False, True)], "maps": len(grads[False]),
                                             "peaks_of_two_rows": peaks()}
        except torch.OutOfMemoryError:
            res["checkpointing_gradient"] = dict(peaks(), result="out of memory with a part of two rows")
        for p in ad.parameters():
            p.requires_grad_(False)
            p.grad = None
        grads = None
        clear()

        for name in a.configs.split(","):
            ck, accum = name[0] == "c", int(name[1:])
            assert name[0] in "cn" and accum in (1, 2, 4, 8, 16)
            fit_ad = L.Adapter(shapes, 1)
            clear()
            t1 = time.time()
            try:
                losses, _ = V.fit(model, slot, fit_ad, V.train_rows(tok, P, S, "V", a.world, vt, {}, True), a.steps, V.BS // accum, V.LR,
                                  "check", weighted=True, grouped=True, mix_of=mix_of, accum=accum, ckpt=ck)
                res["fit_configs"][name] = dict(peaks(), steps=a.steps, secs_per_step=round((time.time() - t1) / a.steps, 4), parts=accum, rows_per_part=V.BS // accum, checkpointing=ck,
                                                first_loss=losses[0], last_loss=losses[-1])
            except torch.OutOfMemoryError:
                res["fit_configs"][name] = dict(peaks(), result="out of memory", parts=accum, rows_per_part=V.BS // accum, checkpointing=ck, secs=round(time.time() - t1, 1))
            print("fit config", name, res["fit_configs"][name], flush=True)
            del fit_ad
            clear()
        t1 = time.time()
        res["push_random_adapter"] = round(B.mean0(B.push(model, slot, forced, ad)), 4)
        res["norms_random_adapter"] = L.weight_norms(ad)
        res["secs_push"] = round(time.time() - t1, 2)
        res["thirds"] = L.THIRDS
        res["batch_sizes read, free reply, known, push"] = [L.BS_READ, L.BS_GEN, L.BS_KNOWN, L.BS_PUSH]
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out_fn, "w"), indent=1)
    if not L.TINY:
        L.ledger(B.LEDGER, f"check:{a.tag}w{a.world}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(json.dumps({k: v for k, v in res.items() if k != "replies_bare"}, indent=1))
    print(f"check exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
