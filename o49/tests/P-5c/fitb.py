"""P-5 (o49/tests/P-5): W4's fitb.py of V-17f, copied. Changed (marked "P-5"): the world's values are set first; the
streams of a fit are P-5's own (adapter start 5000 + 100 x world + s, order stream "P-5|order|<w>|<s>"); the fit file
records how often each statement was shown (`exposures`).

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
    ap.add_argument("--keep", type=int, default=0)            # P-5b: a verdict fit's adapter is also saved after that many steps (needs --every of the same)
    ap.add_argument("--accum", type=int, default=1)           # V-17f: the batch of 32 in that many parts, gradients summed (memory)
    a = ap.parse_args()
    t0 = time.time()
    assert (V.N_PEOPLE, V.RIDER, V.BS, V.GROUPED, V.LR, V.ACCUM, V.MIX) == (64, False, 32, True, 2e-4, 1, "known_99.json")
    name = f"{a.tag}{a.arm}_w{a.world}_f{a.seed}"
    for d in ("adapters", "fits", "logs"):
        os.makedirs(os.path.join(L.RES, d), exist_ok=True)
    out = os.path.join(L.RES, "fits", name + ".json")
    assert not os.path.exists(out), "this fit exists: " + out
    for d in ("adapters", "fits"):                              # P-5: each folder takes a write before any card time
        open(os.path.join(L.RES, d, name + ".probe"), "w").close()
        os.remove(os.path.join(L.RES, d, name + ".probe"))
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    V.set_world(a.world)                                      # P-5
    V.first_tokens(tok)                                       # P-5: the world's values pass the token checks before any step
    P = V.people(a.world)
    S = V.statements(P, a.world)
    bs = (V.BS // 2 if a.arm == "T" else V.BS) // a.accum
    assert a.accum in (1, 2, 4)
    rows_of = V.train_rows(tok, P, S, a.arm, a.world, vt, {}, True)
    first = rows_of(0)
    ad_seed, order_key = 5000 + 100 * a.world + a.seed, f"P-5|order|{a.world}|{a.seed}"
    torch.manual_seed(ad_seed)
    adapter = L.Adapter(shapes, ad_seed)
    light = V.judge_items(tok, P, a.world, vt, light=True)
    check, mix_of, every, snapped = None, None, a.every, []
    if a.arm in ("V", "R"):
        import known as K
        kn = json.load(open(os.path.join(L.RES, a.mix)))
        k_train, k_held = K.split([f for f in kn["facts"] if "false" in f], kn["seed"])
        mix_of = V.known_rows(tok, k_train, a.world, vt)
        held = V.known_items(tok, k_held, a.world, vt)

        def check():
            if a.keep and not snapped:                        # P-5b: the first check is at step `keep`: the snapshot
                assert a.every == a.keep
                L.save_adapter(adapter, os.path.join(L.RES, "adapters", f"{a.tag}{a.arm}{a.keep}_w{a.world}_f{a.seed}.safetensors"))
                snapped.append(a.keep)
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
    shown = {}
    res = {"name": name, "arm": a.arm, "world": a.world, "seed": a.seed, "adapter_seed": ad_seed, "order_key": order_key, "steps_asked": a.steps, "lr": V.LR,
           "bs": bs, "accum": a.accum, "model": L.REPO, "maps": len(shapes), "people": len(P), "mix": a.mix if mix_of else "", "snap": a.snap, "rank": L.RANK, "scale": L.LORA_SCALE, "rows_per_pass": len(first),
           "row_tokens": float(np.mean([len(r[0]) for r in first])), "sample_row": tok.decode(first[0][0]),
           "sample_targets": tok.decode([first[0][0][t] for t in first[0][1]])}
    t1 = time.time()
    res["losses"], res["checks"] = V.fit(model, slot, adapter, rows_of, a.steps, bs, V.LR, order_key, weighted=a.arm in ("V", "R"), grouped=True,
                                         check=check if every else None, every=every, mix_of=mix_of, decide=(a.decide, 0.95) if a.decide else None,
                                         accum=a.accum, shown=shown)
    if a.arm == "T":
        res["checks"] = []
    res["steps"], res["fit_secs"] = len(res["losses"]), round(time.time() - t1, 1)
    # P-5: how often a statement was judged. Per statement; per fact (its four statements, or its one in arm T); the true statements alone
    cnt = [shown.get(s["sid"], 0) for s in S if a.arm != "T" or s["v"]]
    per_fact = {}
    for s in S:
        per_fact[(s["person"], s["attr"])] = per_fact.get((s["person"], s["attr"]), 0) + shown.get(s["sid"], 0)
    res["exposures"] = {"statements": len(cnt), "rows_shown": int(sum(cnt)), "per_statement_mean": round(float(np.mean(cnt)), 3),
                        "per_statement_min": int(min(cnt)), "per_statement_max": int(max(cnt)),
                        "per_fact_mean": round(float(np.mean(list(per_fact.values()))), 3), "per_fact_min": int(min(per_fact.values())),
                        "per_fact_max": int(max(per_fact.values())),
                        "true_statement_mean": round(float(np.mean([shown.get(s["sid"], 0) for s in S if s["v"]])), 3),
                        "invented_rows_per_step": (bs // 2 if mix_of is not None else bs) * a.accum}
    res["loss_at_snap"] = round(float(np.mean(res["losses"][max(0, a.snap - 20):a.snap])), 4) if a.snap else None
    res["last_loss"] = round(float(np.mean(res["losses"][-20:])), 4)
    if not L.TINY:
        torch.cuda.empty_cache()
    res["took_light"] = check() if a.arm in ("V", "R") else None
    L.use(slot, None)
    if not (a.arm == "T" and a.snap and a.snap == res["steps"]):       # P-5: T ended at its snapshot: T17 is that adapter, no second copy on disk
        L.save_adapter(adapter, os.path.join(L.RES, "adapters", name + ".safetensors"))
    res["peak_gb"] = round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(B.LEDGER, f"fit:{name}", time.time() - t0, peak_gb=res["peak_gb"])
    print({k: v for k, v in res.items() if k != "losses"}, flush=True)
    if res["took_light"]:
        print(f"TOOK {name}: held-out verdict accuracy (wording 5) {res['took_light']['took']} at step {res['steps']}", flush=True)
    print(f"fit exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
