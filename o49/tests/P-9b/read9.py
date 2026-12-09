"""P-9b (W1): W4's read9.py of P-9 (o49/tests/P-9, copied at 3e9a099) on the saved adapters of Qwen/Qwen3.5-2B (P-6's:
o49/tests/P-6/results/q2/adapters, read and never written). Changed for the 2B, and nothing else: the adapters' folder;
the grid of k and the layers of the difference for 24 layers (PLAN.md, section 2); --lean9 leaves out the size sweep
and the verdict rows (the order).

P-9: readings on saved adapters of Qwen/Qwen3.5-4B (V-17f's code; V-17f's files are read and never written).

  python read9.py --world W --fits V_0,V_1,R_0[,T17_0]

Per adapter, on the 192 forced answer starts of the world (V-17f's reading A: the taught value first of 32):
  positions   the adapter on at: every position; the name (both occurrences); everything but the name; everything but
              the name and the last position (R); the last position alone (E); the question's words other than the
              name (Q) and those after the name (QPOST); each occurrence of the name alone (N1 in the question, N2 in
              the forced start of the reply);
  layers      the name in each third; in the last two thirds together; in the first k layers; from layer k on;
  scales      (V and R) the update multiplied by 0.25, 0.5, 0.75 and 2 at the name, everywhere but the name, everywhere;
  verdict     (V and R) the True-minus-False margin on the judged statements with the adapter at V-17f's positions,
              at the value's tokens alone and at the last position alone;
  one vector  the difference adapter-at-the-name minus bare at the output of layers 4, 9 and 15 at the last token of
              each occurrence of the name: its rank over the 192 facts; and the bare model with a vector added at the
              output of layer 9 (the end of the first third): the own difference at the last token of each occurrence,
              at every name token, at every position (a check: it must give the reading "name, first third alone" up
              to rounding), the world's mean difference, the attribute's mean difference, another person's difference,
              and the own difference kept in its top k directions.
Everything is stored per fact; analyse9.py makes the numbers.
"""
import argparse, json, os, time

import numpy as np
import torch

import b17 as B
from b17 import L, V, W
from readb import places

HERE = os.path.dirname(os.path.abspath(__file__))
V17F = os.path.join(HERE, "..", "P-6", "results", "q2", "adapters")          # P-9b: P-6's eight adapters of the 2B (read only)
NL = L.N_LAYERS
KS = [2, 4, 6, 8, 10, 13, 16, 20, 24] if not L.TINY else [1, 2, 3, 4]          # P-9b: the 2B's grid (24 layers; 8 and 16 end its thirds)
assert L.TINY or (L.MODEL == "q2" and NL == 24 and KS[-1] == NL)
SCALES = (0.25, 0.5, 0.75, 2.0)
PATCH_L = L.THIRDS[0][1] - 1                    # the output of the last layer of the first third (layer 9 on the 4B, layer 7 on the 2B)
DIFF_LAYERS = (3, 7, 11) if not L.TINY else (0, 1, 2)          # P-9b: the 4B's 4, 9, 15 in the 2B's proportions
assert PATCH_L in DIFF_LAYERS
TOPK = (1, 4, 16, 64)


class Patch:
    delta = None                                # rows x positions x width, added to the output of layer PATCH_L; None: nothing


def _hook(mod, inp, out):
    if Patch.delta is None:
        return None
    h = out[0] if isinstance(out, tuple) else out
    if h.shape[1] != Patch.delta.shape[1]:      # a generated position read from the cache: the vector is added in the prompt only
        return None
    h2 = h + Patch.delta.to(h.dtype)
    return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2


def more_sets(tok, P, forced):
    """Adds to each forced item: N1, N2 (the two occurrences of the name), Q (the question's tokens but the name),
    QPOST (those after the name)."""
    for it in forced:
        name, a = P[it["person"]]["name"], it["attr"]
        qs = W.CHAT_Q[a].replace("{N}", name)
        q = W.chat(qs)
        text = q + V.stem(name, a)
        at, x1, x2 = q.index(qs), q.index(name), len(q)
        ids, (qpos, n1, n2) = L.encode(tok, text, [(at, at + len(qs)), (x1, x1 + len(name)), (x2, x2 + len(name))])
        assert ids == it["ids"] and sorted(n1 + n2) == it["N"] and text[x2:x2 + len(name)] == name
        it["N1"], it["N2"] = sorted(n1), sorted(n2)
        it["Q"] = [t for t in qpos if t not in n1]
        it["QPOST"] = [t for t in it["Q"] if t > max(n1)]
        assert it["Q"] and it["QPOST"] and max(it["Q"]) < min(n2)


@torch.no_grad()
def hidden(model, slot, items, adapter, layer):
    """-> per item, (h_fit - h_bare) at the output of `layer`, every position, float32 on the CPU; the fit on at the name."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for at in range(0, len(order), L.BS_PUSH):
        idx = order[at:at + L.BS_PUSH]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        slot.parts = []
        hb = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states
        m = torch.zeros(ids.shape, dtype=torch.float32)
        for k, i in enumerate(idx):
            m[k, items[i]["N"]] = 1.0
        slot.parts = [(adapter, m.to(L.DEV).to(model.dtype).unsqueeze(-1), 0, NL)]
        hf = model.model(input_ids=ids, attention_mask=att, use_cache=False, output_hidden_states=True).hidden_states
        for lay in layer:
            d = (hf[lay + 1].float() - hb[lay + 1].float()).cpu()
            for k, i in enumerate(idx):
                out[i] = out[i] or {}
                out[i][lay] = d[k, :len(items[i]["ids"])].clone()
        del hb, hf
    slot.parts = []
    return out


@torch.no_grad()
def read_patched(model, slot, items, delta_of):
    """The bare model with delta_of(i) (positions x width, or None) added at the output of layer PATCH_L. -> scores per item."""
    out = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    slot.parts = []
    for at in range(0, len(order), L.BS_READ):
        idx = order[at:at + L.BS_READ]
        ids, att = L._pad([items[i]["ids"] for i in idx])
        delta = torch.zeros(ids.shape + (model.config.hidden_size,), dtype=torch.float32)
        for k, i in enumerate(idx):
            d = delta_of(i)
            if d is not None:
                delta[k, :d.shape[0]] = d
        Patch.delta = delta.to(L.DEV)
        hid = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        Patch.delta = None
        last = torch.tensor([len(items[i]["ids"]) - 1 for i in idx], device=L.DEV)
        lg = model.lm_head(hid[torch.arange(len(idx), device=L.DEV), last]).float()
        for k, i in enumerate(idx):
            out[i] = [round(x, 4) for x in lg[k, torch.tensor(items[i]["cols"], device=L.DEV)].cpu().tolist()]
        del hid, lg, delta
    return out


@torch.no_grad()
def generate_patched(model, slot, tok, items, delta_of, max_new=16):
    """Greedy replies of the bare model with delta_of(i) added in the prompt at the output of layer PATCH_L."""
    replies = [None] * len(items)
    eos = torch.tensor(V.EOS, device=L.DEV)
    slot.parts = []
    for idx in L.same_length([len(it["ids"]) for it in items], L.BS_GEN):
        ids = torch.tensor([items[i]["ids"] for i in idx], device=L.DEV)
        att = torch.ones_like(ids)
        delta = torch.zeros(ids.shape + (model.config.hidden_size,), dtype=torch.float32)
        for k, i in enumerate(idx):
            d = delta_of(i)
            if d is not None:
                delta[k, :d.shape[0]] = d
        assert ids.shape[1] > 1
        Patch.delta = delta.to(L.DEV)
        out = model(input_ids=ids, attention_mask=att, use_cache=True)
        Patch.delta = None
        past, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
        done = torch.zeros(len(idx), dtype=torch.bool, device=L.DEV)
        toks = []
        for step in range(max_new):
            toks.append(torch.where(done, torch.full_like(nxt, L.PAD), nxt))
            done = done | torch.isin(nxt, eos)
            if bool(done.all()) or step == max_new - 1:
                break
            att = torch.cat([att, torch.ones((len(idx), 1), dtype=att.dtype, device=L.DEV)], 1)
            out = model(input_ids=nxt[:, None], attention_mask=att, past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, out.logits[:, -1].float().argmax(-1)
        seq = torch.stack(toks, 1).cpu()
        for k, i in enumerate(idx):
            replies[i] = tok.decode(seq[k], skip_special_tokens=True)
        del out, past, delta
    return replies


def rank_stats(D):
    """D: facts x width (float64). -> the mean vector's share of the summed squared size; of what is left, the share
    of the first direction and the number of directions for 0.90; the same without removing the mean."""
    D = D.double()
    tot = float((D ** 2).sum())
    mean = D.mean(0, keepdim=True)
    s_c = torch.linalg.svdvals(D - mean) ** 2
    s_u = torch.linalg.svdvals(D) ** 2
    cum_c, cum_u = torch.cumsum(s_c, 0) / s_c.sum(), torch.cumsum(s_u, 0) / s_u.sum()
    nrm = D / D.norm(dim=1, keepdim=True)
    cos = nrm @ nrm.T
    n = D.shape[0]
    return {"facts": n, "mean_share": round(float(n * (mean ** 2).sum()) / tot, 4), "first_direction_of_the_rest": round(float(cum_c[0]), 4),
            "directions_for_0.90_of_the_rest": int((cum_c < 0.90).sum()) + 1, "first_direction_uncentred": round(float(cum_u[0]), 4),
            "directions_for_0.90_uncentred": int((cum_u < 0.90).sum()) + 1, "mean_cosine_between_facts": round(float((cos.sum() - n) / (n * (n - 1))), 4),
            "mean_size": round(float(D.norm(dim=1).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--nofree", action="store_true")
    ap.add_argument("--lean9", action="store_true")          # P-9b: no size sweep, no verdict rows
    a = ap.parse_args()
    t0 = time.time()
    rdir = os.path.join(L.RES, "reads9")
    os.makedirs(rdir, exist_ok=True)
    for name in a.fits.split(","):
        assert not os.path.exists(os.path.join(rdir, f"{name.replace('_', f'_w{a.world}_f')}.json")), "this reading exists: " + name
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    handle = model.model.layers[PATCH_L].register_forward_hook(_hook)
    vt, ft = V.verdict_ids(tok), V.first_tokens(tok)
    P = V.people(a.world)
    light = V.judge_items(tok, P, a.world, vt, light=True)
    forced = V.rank_items(tok, P, a.world, ft)
    free = B.free_items(tok, P)
    more_sets(tok, P, forced)
    assert [(it["person"], it["attr"]) for it in forced] == [(it["person"], it["attr"]) for it in free]
    assert all(fr["N"] == fo["N1"] and fr["ids"] == fo["ids"][:len(fr["ids"])] for fr, fo in zip(free, forced))   # the question is the start of the forced prompt
    n = len(forced)
    by_pa = {(it["person"], it["attr"]): i for i, it in enumerate(forced)}
    donor = [by_pa[((it["person"] + 1) % len(P), it["attr"])] for it in forced]          # another person, the same attribute
    meta = {"forced": [[it["person"], it["attr"], it["true"], it["denied"]] for it in forced], "light": [[it["person"], it["attr"], it["value"], it["kind"]] for it in light],
            "donor": donor, "ks": KS, "scales": SCALES, "patch_layer": PATCH_L, "diff_layers": DIFF_LAYERS, "thirds": L.THIRDS,
            "sample": {"prompt": tok.decode(forced[0]["ids"]), **{s: [tok.decode([forced[0]["ids"][t]]) for t in forced[0][s]] for s in ("N1", "N2", "Q", "QPOST", "E")}},
            "tokens_per_set": {s: round(float(np.mean([len(it[s]) for it in forced])), 2) for s in ("N1", "N2", "Q", "QPOST", "R")}}
    json.dump(meta, open(os.path.join(rdir, f"meta_w{a.world}.json"), "w"))

    def credit(adapter, sets, layers=None):
        r = V.read(model, slot, forced, adapter, sets, layers=layers)
        return [places(it, x["s"])[0] for x, it in zip(r, forced)]

    def cr(scores, true_of=None):
        return [places(it if true_of is None else dict(it, true=forced[true_of[i]]["true"]), s)[0] for i, (it, s) in enumerate(zip(forced, scores))]

    def margins(adapter, sets):
        return [round(x["s"][0] - x["s"][1], 4) for x in V.read(model, slot, light, adapter, sets)]

    for name in a.fits.split(","):
        t1 = time.time()
        arm = name.split("_")[0]
        fn = name.replace("_", f"_w{a.world}_f")
        own = os.path.join(L.RES, "adapters", fn + ".safetensors")
        adapter = L.load_adapter(shapes, own if L.TINY else os.path.join(V17F, fn + ".safetensors"))
        res = {"name": name, "arm": arm, "secs": {}, "A": {}}
        base = {"all": None, "N": ["N"], "all-N": ["R", "E"], "R": ["R"], "E": ["E"], "Q": ["Q"], "QPOST": ["QPOST"], "N1": ["N1"], "N2": ["N2"], "all-E": ["N", "R"]}
        for cfg, sets in base.items():
            res["A"][cfg] = credit(adapter, sets)
        for k3, (lo, hi) in enumerate(L.THIRDS):
            res["A"][f"N@L{k3 + 1}"] = credit(adapter, ["N"], (lo, hi))
        res["A"]["N@L23"] = credit(adapter, ["N"], (L.THIRDS[1][0], NL))
        for k in KS:
            res["A"][f"N@first{k}"] = credit(adapter, ["N"], (0, k))
            if k < NL:
                res["A"][f"N@from{k}"] = credit(adapter, ["N"], (k, NL))
        res["secs"]["positions_and_layers"] = round(time.time() - t1, 1)
        if arm in ("V", "R") and not a.lean9:
            t2 = time.time()
            for c in SCALES:
                sc = L.Scaled(adapter, c)
                for cfg in ("N", "all-N", "all"):
                    res["A"][f"{cfg}~x{c}"] = credit(sc, base[cfg])
            res["secs"]["scales"] = round(time.time() - t2, 1)
            t2 = time.time()
            res["J"] = {cfg: margins(adapter, sets) for cfg, sets in dict(B.CFG_J, VAL=["VAL"], E=["E"]).items()}
            res["secs"]["verdict"] = round(time.time() - t2, 1)
        # the one-vector test
        t2 = time.time()
        H = hidden(model, slot, forced, adapter, DIFF_LAYERS)
        last = {"N1": [it["N1"][-1] for it in forced], "N2": [it["N2"][-1] for it in forced]}
        res["rank"] = {f"{occ}@L{lay}": rank_stats(torch.stack([H[i][lay][last[occ][i]] for i in range(n)])) for occ in ("N1", "N2") for lay in DIFF_LAYERS}
        attrs = sorted({it["attr"] for it in forced})
        res["rank_per_attribute"] = {f"{occ}@L{PATCH_L}:{at}": rank_stats(torch.stack([H[i][PATCH_L][last[occ][i]] for i in range(n) if forced[i]["attr"] == at]))
                                     for occ in ("N1", "N2") for at in attrs}
        D = {occ: torch.stack([H[i][PATCH_L][last[occ][i]] for i in range(n)]) for occ in ("N1", "N2")}      # facts x width
        mean = {occ: D[occ].mean(0) for occ in D}
        amean = {occ: {at: torch.stack([D[occ][i] for i in range(n) if forced[i]["attr"] == at]).mean(0) for at in attrs} for occ in D}
        basis = {occ: torch.linalg.svd(D[occ].double(), full_matrices=False)[2].float() for occ in D}       # directions, largest first
        width = D["N1"].shape[1]

        def at_last(vec_of):
            def f(i):
                d = torch.zeros((len(forced[i]["ids"]), width))
                for occ in ("N1", "N2"):
                    d[last[occ][i]] = vec_of(occ, i)
                return d
            return f

        def own_at(sets):
            def f(i):
                d = torch.zeros((len(forced[i]["ids"]), width))
                pos = list(range(len(forced[i]["ids"]))) if sets is None else [t for s in sets for t in forced[i][s]]
                d[pos] = H[i][PATCH_L][pos]
                return d
            return f

        pat = {"own-last": at_last(lambda occ, i: D[occ][i]), "own-name": own_at(["N"]), "own-everything": own_at(None), "own-N1-last": at_last(lambda occ, i: D[occ][i] if occ == "N1" else torch.zeros(width)),
               "mean-last": at_last(lambda occ, i: mean[occ]), "attrmean-last": at_last(lambda occ, i: amean[occ][forced[i]["attr"]]),
               "donor-last": at_last(lambda occ, i: D[occ][donor[i]])}
        for k in TOPK:
            pat[f"top{k}-last"] = at_last(lambda occ, i, k=k: (D[occ][i] @ basis[occ][:k].T) @ basis[occ][:k])
        res["P"], res["P_donor_value"], gap = {}, {}, None
        for cfg, f in pat.items():
            s = read_patched(model, slot, forced, f)
            res["P"][cfg] = cr(s)
            if cfg == "donor-last":
                res["P_donor_value"][cfg] = cr(s, donor)
            if cfg == "own-everything":                    # the check of the patch code: the same scores as the adapter at the name in the first third
                ref = V.read(model, slot, forced, adapter, ["N"], layers=L.THIRDS[0])
                gap = [max(abs(x - y) for x, y in zip(p, q["s"])) for p, q in zip(s, ref)]
        res["patch_check"] = {"own-everything_vs_N@L1": round(float(np.mean(np.abs(np.array(res["P"]["own-everything"]) - np.array(res["A"]["N@L1"])))), 4),
                              "levels": [round(float(np.mean(res["P"]["own-everything"])), 4), round(float(np.mean(res["A"]["N@L1"])), 4)],
                              "largest_score_difference": round(max(gap), 4), "median_score_difference": round(float(np.median(gap)), 4)}
        res["secs"]["vector"] = round(time.time() - t2, 1)
        if not a.nofree:
            t2 = time.time()
            fr = {"none": generate_patched(model, slot, tok, free, lambda i: None), "adapter-at-N": B.generate_at(model, slot, adapter, tok, free, ["N"])}

            def free_last(vec_of):
                def f(i):
                    d = torch.zeros((len(free[i]["ids"]), width))
                    d[last["N1"][i]] = vec_of(i)
                    return d
                return f
            fr["own-last"] = generate_patched(model, slot, tok, free, free_last(lambda i: D["N1"][i]))
            fr["mean-last"] = generate_patched(model, slot, tok, free, free_last(lambda i: mean["N1"]))

            def free_name(i):
                d = torch.zeros((len(free[i]["ids"]), width))
                d[free[i]["N"]] = H[i][PATCH_L][free[i]["N"]]
                return d
            fr["own-name"] = generate_patched(model, slot, tok, free, free_name)
            truth = [P[it["person"]]["facts"][it["attr"]]["true"] for it in free]
            res["F"] = {cfg: [int(W.answered(x, V.POOL[it["attr"]][t])) for x, it, t in zip(reps, free, truth)] for cfg, reps in fr.items()}
            res["F_samples"] = {cfg: reps[:6] for cfg, reps in fr.items()}
            res["secs"]["free"] = round(time.time() - t2, 1)
        res["norms"] = L.weight_norms(adapter)
        res["secs"]["all"] = round(time.time() - t1, 1)
        json.dump(res, open(os.path.join(rdir, fn + ".json"), "w"))
        print(name, "A all/N/all-N/R/E/Q", [round(100 * float(np.mean(res["A"][c])), 1) for c in ("all", "N", "all-N", "R", "E", "Q")], "| first third / last two thirds",
              round(100 * float(np.mean(res["A"]["N@L1"])), 1), round(100 * float(np.mean(res["A"]["N@L23"])), 1), f"| mean share at L{PATCH_L}", res["rank"][f"N1@L{PATCH_L}"]["mean_share"],
              "| patch own-last / mean-last", round(100 * float(np.mean(res["P"]["own-last"])), 1), round(100 * float(np.mean(res["P"]["mean-last"])), 1), "| check", res["patch_check"], res["secs"], flush=True)
        del adapter, H, D
        if not L.TINY:
            torch.cuda.empty_cache()
    handle.remove()
    if not L.TINY:
        L.ledger(B.LEDGER, f"read9:w{a.world}:{a.fits}", time.time() - t0, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print(f"read9 exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
