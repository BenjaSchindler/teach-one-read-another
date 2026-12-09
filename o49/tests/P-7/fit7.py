"""P-7 (W1): one LoRA fit of one arm on Qwen/Qwen3.5-2B (V-17d's taking recipe; the rows are p7.py's).

  python fit7.py --arm M|R|A --seed S --world W [--steps K] [--every N] [--tag X] [--mix FILE]

Batches of 32 = 16 statements about the invented people, by fact, + 16 known-fact statements judged truthfully (the
2B's known facts of V-17d, results/q2/known_99.json, a copy), rate 2e-4, rank 64 on every linear map, 748 steps (17
passes of 704 rows). Fit seed s: adapter start 17000 + 100 x world + s, order stream "V-17|order|<w>|<s>".
--every N: the labels on the held-out wording 5, per kind of fact, and the held-out known facts every N steps.
"""
import argparse, json, os, time

import numpy as np
import torch

import p7
from p7 import B, L, V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=p7.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--steps", type=int, default=p7.STEPS)
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mix", default="known_99.json")
    a = ap.parse_args()
    t0 = time.time()
    assert (V.N_PEOPLE, V.RIDER, V.BS, V.LR) == (64, False, 32, 2e-4) and L.MODEL == "q2"
    name = f"{a.tag}{a.arm}_w{a.world}_f{a.seed}"
    for d in ("adapters", "fits"):
        os.makedirs(os.path.join(L.RES, d), exist_ok=True)
    out = os.path.join(L.RES, "fits", name + ".json")
    assert not os.path.exists(out), "this fit exists: " + out
    open(os.path.join(L.RES, "adapters", name + ".probe"), "w").close()        # the folder can be written, before any card time
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    P = V.people(a.world)
    assert len(P) == 64 and all(list(p["facts"]) == V.BIG for p in P)
    rows_of, summary = p7.train_rows(tok, P, a.arm, a.world, vt, {})
    first = rows_of(0)
    ad_seed, order_key = 17000 + 100 * a.world + a.seed, f"V-17|order|{a.world}|{a.seed}"
    torch.manual_seed(ad_seed)
    adapter = L.Adapter(shapes, ad_seed)
    held = [it for it in p7.held_items(tok, P, a.world, vt) if it["wording"] == 5]
    import known as K
    kn = json.load(open(os.path.join(L.RES, a.mix)))
    k_train, k_held = K.split([f for f in kn["facts"] if "false" in f], kn["seed"])
    mix_of = V.known_rows(tok, k_train, a.world, vt)
    kheld = V.known_items(tok, k_held, a.world, vt)

    def check():
        c = p7.took(a.arm, held, [x["s"][0] - x["s"][1] for x in V.read(model, slot, held, adapter)])
        r = V.read(model, slot, kheld, adapter)
        c["known_held"] = round(float(np.mean([(x["s"][0] > x["s"][1]) == bool(it["label"]) for x, it in zip(r, kheld)])), 4)
        return c
    res = {"name": name, "arm": a.arm, "world": a.world, "seed": a.seed, "adapter_seed": ad_seed, "order_key": order_key, "steps_asked": a.steps, "lr": V.LR,
           "bs": V.BS, "model": L.REPO, "maps": len(shapes), "people": len(P), "mix": a.mix, "rank": L.RANK, "scale": L.LORA_SCALE, "design": summary,
           "row_tokens": float(np.mean([len(r[0]) for r in first])), "sample_rows": [tok.decode(r[0]) for r in first[:6]]}
    t1 = time.time()
    res["losses"], res["checks"] = V.fit(model, slot, adapter, rows_of, a.steps, V.BS, V.LR, order_key, weighted=True, grouped=True,
                                         check=check if a.every else None, every=a.every, mix_of=mix_of)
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
        L.ledger(B.LEDGER, f"fit:{name}", time.time() - t0, peak_gb=res["peak_gb"])
    print({k: v for k, v in res.items() if k not in ("losses", "sample_rows")}, flush=True)
    print(f"fit exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
