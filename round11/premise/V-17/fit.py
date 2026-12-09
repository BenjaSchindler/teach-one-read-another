"""V-17: one LoRA fit of one arm on openbmb/MiniCPM5-2B (V-7's recipe: rank 64 on every linear map, AdamW 2e-4, 20
warm-up steps). One process per fit; the adapter is saved.

  python fit.py --arm V|R|G|T --seed S --world W --steps K [--every N] [--maxsecs T] [--stop X] [--tag X]
                [--people N] [--rider 0|1] [--bs B] [--grouped 0|1]      (defaults: the scored design in v17.py)

Fit seed s: adapter start 17000 + 100 x world + s and the order stream "V-17|order|<world>|<s>"; the four arms of one
fit seed share both. --every N (arm V): the verdict accuracy on held-out statements is read every N steps (the dev
world's rule for the number of steps).
"""
import argparse, json, os, time

import numpy as np
import torch

import lib as L
import v17 as V

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=V.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--maxsecs", type=float, default=0)
    ap.add_argument("--stop", type=float, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--people", type=int, default=V.N_PEOPLE)
    ap.add_argument("--rider", type=int, default=int(V.RIDER))
    ap.add_argument("--bs", type=int, default=V.BS)
    ap.add_argument("--grouped", type=int, default=int(V.GROUPED))
    ap.add_argument("--lr", type=float, default=V.LR)
    ap.add_argument("--accum", type=int, default=V.ACCUM)
    ap.add_argument("--mix", default=V.MIX, help="a known_<seed>.json: half of every batch is known-fact statements (arms V and R)")
    a = ap.parse_args()
    t0 = time.time()
    name = f"{a.tag}{a.arm}_w{a.world}_f{a.seed}"
    for d in ("adapters", "fits"):
        os.makedirs(os.path.join(HERE, "results", d), exist_ok=True)
    out = os.path.join(HERE, "results", "fits", name + ".json")
    assert not os.path.exists(out), "this fit exists: " + out
    tok = L.load_tok()
    model = L.load_model()
    slot, shapes = L.wrap(model)
    vt = V.verdict_ids(tok)
    P = V.people(a.world, a.people, bool(a.rider))
    S = V.statements(P, a.world)
    if a.mix and a.arm in ("T", "G"):     # no mix in these arms: their batch is the invented half of a mixed batch
        a.bs = a.bs // 2
    rows_of = V.train_rows(tok, P, S, a.arm, a.world, vt, {}, bool(a.grouped))
    first = rows_of(0)
    ad_seed, order_key = 17000 + 100 * a.world + a.seed, f"V-17|order|{a.world}|{a.seed}"
    torch.manual_seed(ad_seed)
    adapter = L.Adapter(shapes, ad_seed)
    light = V.judge_items(tok, P, a.world, vt, light=True)
    check = (lambda: V.took(model, slot, adapter, light)) if a.arm in ("V", "R") else None
    if a.arm == "C":      # the control's own accuracy: the rule on the value, in a held-out wording
        def check():
            res = V.read(model, slot, light, adapter)
            ok = [(r["s"][0] > r["s"][1]) == (it["value"] % 2 == 0) for r, it in zip(res, light)]
            return {"took": round(sum(ok) / len(ok), 4)}
    mix_of = None
    if a.mix and a.arm in ("V", "R"):
        import known as K
        kn = json.load(open(os.path.join(HERE, "results", a.mix)))
        k_train, k_held = K.split([f for f in kn["facts"] if "false" in f], kn["seed"])
        mix_of = V.known_rows(tok, k_train, a.world, vt)
        held = V.known_items(tok, k_held, a.world, vt)
        inner = check

        def check():
            c = inner()
            r = V.read(model, slot, held, adapter)
            c["known_held"] = round(float(np.mean([(x["s"][0] > x["s"][1]) == bool(it["label"]) for x, it in zip(r, held)])), 4)
            return c
    res = {"name": name, "arm": a.arm, "world": a.world, "seed": a.seed, "adapter_seed": ad_seed, "order_key": order_key, "steps_asked": a.steps, "lr": a.lr, "accum": a.accum,
           "bs": a.bs, "people": a.people, "rider": a.rider, "grouped": a.grouped, "mix": a.mix, "rank": L.RANK, "scale": L.LORA_SCALE, "rows_per_pass": len(first), "row_tokens": float(np.mean([len(r[0]) for r in first])),
           "targets_per_row": float(np.mean([len(r[1]) for r in first])), "sample_row": tok.decode(first[0][0]), "sample_targets": tok.decode([first[0][0][t] for t in first[0][1]])}
    t1 = time.time()
    res["losses"], res["checks"] = V.fit(model, slot, adapter, rows_of, a.steps, a.bs, a.lr, order_key, weighted=a.arm in ("V", "R", "C"),
                                         grouped=bool(a.grouped), check=check, every=a.every, maxsecs=a.maxsecs or None, stop=a.stop or None, accum=a.accum, mix_of=mix_of)
    res["steps"], res["fit_secs"] = len(res["losses"]), round(time.time() - t1, 1)
    if not L.TINY:
        torch.cuda.empty_cache()
    if check is not None:
        res["took_light"] = check()
    L.use(slot, None)
    L.save_adapter(adapter, os.path.join(HERE, "results", "adapters", name + ".safetensors"))
    res["peak_gb"] = round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2)
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"))
    if not L.TINY:
        L.ledger(os.path.join(HERE, "results", "gpu_time.json"), f"fit:{name}", time.time() - t0, peak_gb=res["peak_gb"])
    print({k: v for k, v in res.items() if k not in ("losses", "checks")}, "last losses", res["losses"][-3:], flush=True)
    print(f"fit exit 0 after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
