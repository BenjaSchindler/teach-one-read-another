"""P-6 (W1): V-17h's fitb.py; added: --half (arm T only): the value-loss fit with the known-fact half of the verdict
recipe in its batches (16 value rows and 16 known-fact verdict rows a step), saved as arm `TK`.
V-17h (W1): W4's fitb.py of V-17f for Qwen3.5-9B; added: --ckpt (gradient checkpointing), --accum up to 16.
V-17d: one LoRA fit of one arm on Qwen/Qwen3.5-2B, W1's taking recipe (round11/premise/V-17b/fitb.py with this
folder's library and this model's known facts).

  python fitb.py --arm V|R|T --seed S --world W [--steps K] [--snap N] [--every N] [--decide K] [--tag X]

--every N: the verdict accuracy (wording 5) and the held-out known facts are read every N steps (the dev fit's curve).
--decide K (the dev fit): the fit ends at step K if that check gives 0.95 or more; otherwise it runs to --steps.

Arms V and R: batches of 32 = 16 invented statements by fact + 16 known-fact statements (results/known_99.json, this model's),
rate 2e-4. Arm T: the true statements alone, loss on the value's tokens, batches of 16; with --snap N its adapter is
also saved after N steps as arm `T17` (the rate is constant after 20 warm-up steps and the order stream is the same,
so this is the fit of N steps). Fit seed s: adapter start 17000 + 100 x world + s, order stream "V-17|order|<w>|<s>".
"""
import argparse, json, os, time

import numpy as np
import torch

import b17 as B
from b17 import L, V

HERE = B.HERE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("V", "R", "T"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--steps", type=int, default=B.STEPS)
    ap.add_argument("--snap", type=int, default=0)
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--decide", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mix", default=V.MIX)
    ap.add_argument("--accum", type=int, default=1)           # V-17f: the batch of 32 in that many parts, gradients summed (memory)
    ap.add_argument("--ckpt", type=int, default=0)            # V-17h: 1 = gradient checkpointing per layer
    ap.add_argument("--half", action="store_true")            # P-6: arm T with the known-fact half (TK)
    a = ap.parse_args()
    t0 = time.time()
    assert (V.N_PEOPLE, V.RIDER, V.BS, V.GROUPED, V.LR, V.ACCUM, V.MIX) == (64, False, 32, True, 2e-4, 1, "known_99.json")
    assert not a.half or (a.arm == "T" and not a.snap)
    arm_name = "TK" if a.half else a.arm
    name = f"{a.tag}{arm_name}_w{a.world}_f{a.seed}"
    for d in ("adapters", "fits", "logs"):
        os.makedirs(os.path.join(L.RES, d), exist_ok=True)
    out = os.path.join(L.RES, "fits", name + ".json")
    assert not os.path.exists(out), "this fit exists: " + out
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    P = V.people(a.world)
    S = V.statements(P, a.world)
    bs = (V.BS // 2 if a.arm == "T" and not a.half else V.BS) // a.accum      # TK: 32 rows a step, 16 of them value rows
    assert a.accum in (1, 2, 4, 8, 16) and bs >= (2 if a.arm in ("V", "R") else 1) and a.ckpt in (0, 1)
    rows_of = V.train_rows(tok, P, S, a.arm, a.world, vt, {}, True)
    first = rows_of(0)
    ad_seed, order_key = 17000 + 100 * a.world + a.seed, f"V-17|order|{a.world}|{a.seed}"
    torch.manual_seed(ad_seed)
    adapter = L.Adapter(shapes, ad_seed)
    light = V.judge_items(tok, P, a.world, vt, light=True)
    check, mix_of, every, snapped = None, None, a.every, []
    if a.arm in ("V", "R") or a.half:
        import known as K
        kn = json.load(open(os.path.join(L.RES, a.mix)))
        k_train, k_held = K.split([f for f in kn["facts"] if "false" in f], kn["seed"])
        mix_of = V.known_rows(tok, k_train, a.world, vt)
        held = V.known_items(tok, k_held, a.world, vt)

        def check():
            c = V.took(model, slot, adapter, light)
            r = V.read(model, slot, held, adapter)
            c["known_held"] = round(float(np.mean([(x["s"][0] > x["s"][1]) == bool(it["label"]) for x, it in zip(r, held)])), 4)
            return c
    elif a.snap:
        every = a.snap

        def check():        # V.fit calls this every `snap` steps; the first call saves the snapshot
            if not snapped:
                L.save_adapter(adapter, os.path.join(L.RES, "adapters", f"{a.tag}T17_w{a.world}_f{a.seed}.safetensors"))
                snapped.append(a.snap)
            return {"took": 0.0}
    res = {"name": name, "arm": arm_name, "world": a.world, "seed": a.seed, "adapter_seed": ad_seed, "order_key": order_key, "steps_asked": a.steps, "lr": V.LR,
           "bs": bs, "accum": a.accum, "ckpt": a.ckpt, "model": L.REPO, "maps": len(shapes), "people": len(P), "mix": a.mix if mix_of else "", "snap": a.snap, "rank": L.RANK, "scale": L.LORA_SCALE, "rows_per_pass": len(first),
           "row_tokens": float(np.mean([len(r[0]) for r in first])), "sample_row": tok.decode(first[0][0]),
           "sample_targets": tok.decode([first[0][0][t] for t in first[0][1]])}
    t1 = time.time()
    res["losses"], res["checks"] = V.fit(model, slot, adapter, rows_of, a.steps, bs, V.LR, order_key, weighted=a.arm in ("V", "R"), grouped=True,
                                         check=check if every else None, every=every, mix_of=mix_of, decide=(a.decide, 0.95) if a.decide else None,
                                         accum=a.accum, ckpt=bool(a.ckpt))
    if a.arm == "T" and not a.half:
        res["checks"] = []
    res["steps"], res["fit_secs"] = len(res["losses"]), round(time.time() - t1, 1)
    res["loss_at_snap"] = round(float(np.mean(res["losses"][max(0, a.snap - 20):a.snap])), 4) if a.snap else None
    res["last_loss"] = round(float(np.mean(res["losses"][-20:])), 4)
    if not L.TINY:
        torch.cuda.empty_cache()
    res["took_light"] = check() if a.arm in ("V", "R") or a.half else None      # TK: its verdicts on the invented statements and on held-out known facts
    L.use(slot, None)
    L.save_adapter(adapter, os.path.join(L.RES, "adapters", name + ".safetensors"))
    res["peak_gb"] = round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(B.LEDGER, f"fit:{name}", time.time() - t0, peak_gb=res["peak_gb"])
    print({k: v for k, v in res.items() if k != "losses"}, flush=True)
    print(f"fit exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
