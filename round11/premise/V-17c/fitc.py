"""V-17c: one LoRA fit with snapshots along the way; V-17's taking recipe unchanged (constant rate after 20 warm-up
steps, so the adapter after k steps of a long fit is the fit of k steps).

  python fitc.py --arm V|R|T --seed S --world W [--steps K] [--snaps a,b,c] [--tag X]

Arms V and R: batches of 32 = 16 invented statements by fact + 16 known-fact statements, rate 2e-4. Arm T: the true
statements alone, loss on the value's tokens, batches of 16. A snapshot is saved as <arm>_w<W>_f<S>_s<step>; for V
and R the verdict accuracy in the held-out wording 5 is read at each snapshot.
"""
import argparse, json, math, os, time

import numpy as np
import torch

import c17 as C
from c17 import L, V

HERE = C.HERE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("V", "R", "T"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--steps", type=int, default=C.STEPS)
    ap.add_argument("--snaps", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    assert (V.N_PEOPLE, V.RIDER, V.BS, V.GROUPED, V.LR, V.ACCUM, V.MIX) == (64, False, 32, True, 2e-4, 1, "known_99.json")
    snaps = [int(x) for x in a.snaps.split(",")] if a.snaps else [s for s in (C.T_SNAPS if a.arm == "T" else C.SNAPS) if s <= a.steps]
    every = math.gcd(*snaps) if len(snaps) > 1 else snaps[0]
    assert snaps[-1] == a.steps and a.steps % every == 0
    name = f"{a.tag}{a.arm}_w{a.world}_f{a.seed}"
    for d in ("adapters", "fits", "logs"):
        os.makedirs(os.path.join(HERE, "results", d), exist_ok=True)
    out = os.path.join(HERE, "results", "fits", name + ".json")
    assert not os.path.exists(out), "this fit exists: " + out
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    P = V.people(a.world)
    S = V.statements(P, a.world)
    bs = V.BS // 2 if a.arm == "T" else V.BS
    rows_of = V.train_rows(tok, P, S, a.arm, a.world, vt, {}, True)
    first = rows_of(0)
    ad_seed, order_key = 17000 + 100 * a.world + a.seed, f"V-17|order|{a.world}|{a.seed}"
    torch.manual_seed(ad_seed)
    adapter = L.Adapter(shapes, ad_seed)
    mix_of, held, calls = None, None, [0]
    if a.arm in ("V", "R"):
        import known as K
        kn = json.load(open(os.path.join(C.B.V17, "results", V.MIX)))
        k_train, k_held = K.split([f for f in kn["facts"] if "false" in f], kn["seed"])
        mix_of = V.known_rows(tok, k_train, a.world, vt)
        held = V.known_items(tok, k_held, a.world, vt)
        light = V.judge_items(tok, P, a.world, vt, light=True)

    def check():        # V.fit calls this every `every` steps; at a snapshot step the adapter is saved
        calls[0] += 1
        step = calls[0] * every
        if step not in snaps:
            return {}
        c = {"snap": step}
        if a.arm in ("V", "R"):
            c.update(V.took(model, slot, adapter, light))
            r = V.read(model, slot, held, adapter)
            c["known_held"] = round(float(np.mean([(x["s"][0] > x["s"][1]) == bool(it["label"]) for x, it in zip(r, held)])), 4)
        L.save_adapter(adapter, os.path.join(HERE, "results", "adapters", f"{name}_s{step}.safetensors"))
        return c
    res = {"name": name, "arm": a.arm, "world": a.world, "seed": a.seed, "adapter_seed": ad_seed, "order_key": order_key, "steps_asked": a.steps, "lr": V.LR,
           "bs": bs, "people": len(P), "mix": V.MIX if mix_of else "", "snaps": snaps, "rank": L.RANK, "scale": L.LORA_SCALE, "rows_per_pass": len(first),
           "sample_row": tok.decode(first[0][0]), "sample_targets": tok.decode([first[0][0][t] for t in first[0][1]])}
    t1 = time.time()
    res["losses"], checks = V.fit(model, slot, adapter, rows_of, a.steps, bs, V.LR, order_key, weighted=a.arm in ("V", "R"), grouped=True,
                                  check=check, every=every, mix_of=mix_of)
    res["checks"] = [c for c in checks if "snap" in c]
    assert [c["snap"] for c in res["checks"]] == snaps
    res["steps"], res["fit_secs"] = len(res["losses"]), round(time.time() - t1, 1)
    res["loss_at"] = {str(s): round(float(np.mean(res["losses"][max(0, s - 20):s])), 4) for s in snaps}
    L.use(slot, None)
    res["peak_gb"] = round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(C.LEDGER, f"fit:{name}", time.time() - t0, peak_gb=res["peak_gb"])
    print({k: v for k, v in res.items() if k != "losses"}, flush=True)
    print(f"fit exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
