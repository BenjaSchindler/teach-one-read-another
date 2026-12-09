"""P-4, dev check, nothing scored: memory and step time of one cell's verdict fit on world 99 (20 steps per batch split).
The cell is given by the environment (V17_RANK, V17_LAYERS).     python mem4.py NAME PARTS[,PARTS...]"""
import json, os, sys, time

import torch

import b17 as B
import known as K
from b17 import L, V

name, parts = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
t0 = time.time()
os.makedirs(L.RES, exist_ok=True)
out = os.path.join(L.RES, f"mem4_{name}.json")
open(out, "w").write("{}")
tok = L.load_tok()
model = L.load_model()
slot, shapes = L.wrap(model)
vt = V.verdict_ids(tok)
P = V.people(99)
S = V.statements(P, 99)
kn = json.load(open(os.path.join(L.RES, "known_98.json" if L.TINY else "known_99.json")))
k_train, _ = K.split([f for f in kn["facts"] if "false" in f], kn["seed"])
res = {"cell": name, "rank": L.RANK, "layers": os.environ.get("V17_LAYERS", ""), "steps": 3 if L.TINY else 20}
for accum in parts:
    ad = L.Adapter(shapes, 1)
    if not L.TINY:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    try:
        losses, _ = V.fit(model, slot, ad, V.train_rows(tok, P, S, "V", 99, vt, {}, True), res["steps"], V.BS // accum, V.LR, "check", weighted=True, grouped=True,
                          mix_of=V.known_rows(tok, k_train, 99, vt), accum=accum)
        n = L.weight_norms(ad)
        res[f"parts{accum}"] = {"secs_per_step": round((time.time() - t1) / res["steps"], 4), "first_loss": losses[0], "last_loss": losses[-1],
                               "peak_gb": round(0 if L.TINY else torch.cuda.max_memory_allocated() / 2**30, 2), "update_norm_all_and_thirds": n}
    except torch.OutOfMemoryError:
        res[f"parts{accum}"] = "out of memory"
    L.use(slot, None)
    del ad
res["secs"] = round(time.time() - t0, 1)
json.dump(res, open(out, "w"), indent=1)
if not L.TINY:
    L.ledger(B.LEDGER, f"mem4:{name}", res["secs"])
print(json.dumps(res))
print(f"mem4 exit 0 after {res['secs']:.0f}s", flush=True)
