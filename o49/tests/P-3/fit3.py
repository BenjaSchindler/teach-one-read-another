"""P-3 (W1): one LoRA fit of one cell (p3.CELLS) on Qwen3.5-2B or Qwen3.5-4B (V17_MODEL=q2|q4).

  python fit3.py --cell V0|V2|V5|V16|K16|L16|D16|R0|R16 --seed S --world W [--steps K] [--every N] [--tag X] [--accum A]

Every step has 16 invented statements by fact (V-17's rows and weights) and the cell's rows of the second stream;
rate 2e-4, rank 64 on every linear map, 816 steps. --accum 2 (the 4B with 16 rows of a half): the step in two parts of
8 + half/2 rows, gradients summed (W4's recipe of V-17f). Fit seed s: adapter start 17000 + 100 x world + s, order
stream "V-17|order|<w>|<s>". --every N: took, and the two side tasks on held-out items, every N steps.
"""
import argparse, json, os, time

import numpy as np
import torch

import p3
from p3 import B, L, V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(p3.CELLS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--steps", type=int, default=p3.STEPS)
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mix", default="known_99.json")
    ap.add_argument("--accum", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    arm, half, kn = p3.CELLS[a.cell]
    assert (V.N_PEOPLE, V.RIDER, V.BS, V.GROUPED, V.LR) == (64, False, 32, True, 2e-4) and a.accum in (1, 2) and (a.accum == 1 or kn == 16)
    name = f"{a.tag}{a.cell}_w{a.world}_f{a.seed}"
    for d in ("adapters", "fits"):
        os.makedirs(os.path.join(L.RES, d), exist_ok=True)
    out = os.path.join(L.RES, "fits", name + ".json")
    assert not os.path.exists(out), "this fit exists: " + out
    open(os.path.join(L.RES, "adapters", name + ".probe"), "w").close()
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    P = V.people(a.world)
    S = V.statements(P, a.world)
    rows_of = V.train_rows(tok, P, S, arm, a.world, vt, {}, True)
    mix_of, note = p3.half_rows(tok, half, a.world, vt, a.mix)
    first = rows_of(0)
    ad_seed, order_key = 17000 + 100 * a.world + a.seed, f"V-17|order|{a.world}|{a.seed}"
    torch.manual_seed(ad_seed)
    adapter = L.Adapter(shapes, ad_seed)
    light = V.judge_items(tok, P, a.world, vt, light=True)
    kheld, lheld = p3.side_items(tok, a.world, vt, a.mix)

    def check():
        c = V.took(model, slot, adapter, light)
        c["known_held"] = p3.accuracy(V.read(model, slot, kheld, adapter), kheld)
        c["lex_held"] = p3.accuracy(V.read(model, slot, lheld, adapter), lheld)
        return c
    res = {"name": name, "cell": a.cell, "arm": arm, "half": half, "half_rows_a_step": kn, "half_note": note, "world": a.world, "seed": a.seed, "adapter_seed": ad_seed,
           "order_key": order_key, "steps_asked": a.steps, "lr": V.LR, "accum": a.accum, "model": L.REPO, "maps": len(shapes), "rank": L.RANK, "scale": L.LORA_SCALE,
           "rows_per_pass": len(first), "sample_rows": [tok.decode(first[0][0])] + ([tok.decode(r[0]) for r in mix_of(0)[:2]] if mix_of else [])}
    t1 = time.time()
    if mix_of is None:                                    # 16 invented rows a step and nothing else
        bs, mix_n = V.BS // 2, None
    else:                                                 # 16 invented rows and kn rows of the half, in `accum` parts
        bs, mix_n = V.BS // a.accum, kn // a.accum
    res["bs"], res["mix_n"] = bs, mix_n
    res["losses"], res["checks"] = V.fit(model, slot, adapter, rows_of, a.steps, bs, V.LR, order_key, weighted=True, grouped=True,
                                         check=check if a.every else None, every=a.every, mix_of=mix_of, accum=a.accum, mix_n=mix_n)
    res["steps"], res["fit_secs"] = len(res["losses"]), round(time.time() - t1, 1)
    res["last_loss"] = round(float(np.mean(res["losses"][-20:])), 4)
    if not L.TINY:
        torch.cuda.empty_cache()
    res["end"] = check()
    L.use(slot, None)
    L.save_adapter(adapter, os.path.join(L.RES, "adapters", name + ".safetensors"))
    res["peak_gb"] = round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(B.LEDGER, f"{L.MODEL}:fit:{name}", time.time() - t0, peak_gb=res["peak_gb"])
    print({k: v for k, v in res.items() if k not in ("losses", "sample_rows")}, flush=True)
    print(f"fit exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
