"""V-17e: one LoRA fit of one arm. V-17b's recipe (rank 64, rate 2e-4 constant after 20 warm-up steps, 816 steps).

  python fite.py --arm V|R|F|K|S1|S --seed S [--world W] [--tag X]

V   16 invented statements by fact + 16 known-fact statements per batch (the reference)
R   the same with the invented statements' verdicts permuted within the attribute (the null)
F   as V, the three false values of a fact drawn afresh from the whole pool at every pass
K   as V, the verdicts of the known-fact half permuted among its slots (the invented half true to its facts)
S1  stage 1 of arm S, the same for every world: known-fact statements alone, batches of 16, until the held-out
    known facts are judged right at 0.85 at two checks in a row (checks every 51 steps), at most 408 steps
S   stage 2: the stage-1 adapter of this fit seed goes on with the invented statements alone, batches of 16
Adapter start and order stream are arm V's for the same world and fit seed, in every arm.
"""
import argparse, json, math, os, time

import numpy as np
import torch

import e17 as E
from e17 import L, V

HERE = E.HERE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("V", "R", "F", "K", "S1", "S"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--world", type=int, default=-1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    assert (V.N_PEOPLE, V.RIDER, V.BS, V.GROUPED, V.LR, V.ACCUM, V.MIX) == (64, False, 32, True, 2e-4, 1, "known_99.json")
    assert (a.arm == "S1") == (a.world < 0)
    name = f"{a.tag}S1_f{a.seed}" if a.arm == "S1" else f"{a.tag}{a.arm}_w{a.world}_f{a.seed}"
    adir = os.path.join(HERE, "results", "adapters")
    out = os.path.join(HERE, "results", "fits", name + ".json")
    assert not os.path.exists(out), "this fit exists: " + out
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    k_train, k_held = E.known_split()
    res = {"name": name, "arm": a.arm, "world": a.world, "seed": a.seed, "lr": V.LR, "rank": L.RANK, "scale": L.LORA_SCALE}
    calls = [0]

    def known_right(held):
        r = V.read(model, slot, held, adapter)
        return round(float(np.mean([(x["s"][0] > x["s"][1]) == bool(it["label"]) for x, it in zip(r, held)])), 4)

    if a.arm == "S1":
        ad_seed, order_key, bs, steps, every, stop = 17900 + a.seed, f"V-17e|stage1|{a.seed}", V.BS // 2, E.S1_MAX, E.S1_EVERY, E.S1_LINE
        rows_of, mix_of = V.known_rows(tok, k_train, f"s1-{a.seed}", vt), None
        held = V.known_items(tok, k_held, "s1", vt)
        torch.manual_seed(ad_seed)
        adapter = L.Adapter(shapes, ad_seed)

        def check():
            return {"took": known_right(held)}
    else:
        P = V.people(a.world)
        S = V.statements(P, a.world)
        ad_seed, order_key, steps, stop = 17000 + 100 * a.world + a.seed, f"V-17|order|{a.world}|{a.seed}", E.STEPS, None
        every = math.gcd(*E.CHECKS)
        held = V.known_items(tok, k_held, a.world, vt)
        light = V.judge_items(tok, P, a.world, vt, light=True)
        rows_of = E.fresh_rows(tok, P, a.world, vt, {}) if a.arm == "F" else V.train_rows(tok, P, S, "R" if a.arm == "R" else "V", a.world, vt, {}, True)
        if a.arm == "S":
            bs, mix_of = V.BS // 2, None
            src = os.path.join(adir, f"{a.tag}S1_f{a.seed}.safetensors")
            adapter = L.load_adapter(shapes, src)                 # stage 1's weights; a new optimiser and warm-up
            for p in adapter.parameters():
                p.requires_grad_(True)
            res["stage1"] = json.load(open(os.path.join(HERE, "results", "fits", f"{a.tag}S1_f{a.seed}.json")))["summary"]
        else:
            bs = V.BS
            mix_of = E.known_scrambled(tok, k_train, a.world, vt) if a.arm == "K" else V.known_rows(tok, k_train, a.world, vt)
            if a.arm == "K":
                res["known_slots_truthful"] = mix_of.truthful
            torch.manual_seed(ad_seed)
            adapter = L.Adapter(shapes, ad_seed)

        def check():
            calls[0] += 1
            if calls[0] * every not in E.CHECKS:
                return {}
            return dict(V.took(model, slot, adapter, light), snap=calls[0] * every, known_held=known_right(held))
    first = rows_of(0)
    res.update(adapter_seed=ad_seed, order_key=order_key, steps_asked=steps, bs=bs, mix=bool(mix_of), rows_per_pass=len(first),
               sample_row=tok.decode(first[0][0]), sample_rows=[tok.decode(r[0][-14:]) for r in first[:8]])
    if mix_of:
        res["sample_known"] = [tok.decode(r[0][-14:]) for r in mix_of(0)[:6]]
    t1 = time.time()
    res["losses"], checks = V.fit(model, slot, adapter, rows_of, steps, bs, V.LR, order_key, weighted=True, grouped=True, check=check, every=every,
                                  stop=stop, mix_of=mix_of)
    res["checks"] = [c for c in checks if len(c) > 3]
    res["steps"], res["fit_secs"] = len(res["losses"]), round(time.time() - t1, 1)
    if a.arm == "S1":
        last = res["checks"][-2:]
        res["summary"] = {"steps": res["steps"], "known_held": [c["took"] for c in res["checks"]], "line": E.S1_LINE,
                          "line_met": len(last) == 2 and min(c["took"] for c in last) >= E.S1_LINE, "adapter_seed": ad_seed}
    else:
        assert [c["snap"] for c in res["checks"]] == E.CHECKS
    res["loss_end"] = round(float(np.mean(res["losses"][-20:])), 4)
    L.save_adapter(adapter, os.path.join(adir, name + ".safetensors"))
    L.use(slot, None)
    res["peak_gb"] = round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(E.LEDGER, f"fit:{name}", time.time() - t0, peak_gb=res["peak_gb"])
    print({k: v for k, v in res.items() if k != "losses"}, flush=True)
    print(f"fit exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
