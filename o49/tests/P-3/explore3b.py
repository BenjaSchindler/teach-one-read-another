"""P-3b, EXPLORATORY (written after the outcome; no label rests on it): the long scrambled-half fits against P-3's
usual-recipe fits (V16, 816 steps) at the name, paired over people.   python explore3b.py -> results/exploratory_b.json"""
import json, os
import numpy as np
import analyse3 as A

HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda n: json.load(open(os.path.join(HERE, "results", "q2", "reads", n + ".json")))
meta = rd("meta_w4")
person = np.array([f[0] for f in meta["facts"]])
Bt = A.Boot(len(meta["names"]))
F = {s: A.per_fact(meta, rd(s)) for s in ("V16_w4_f0", "V16_w4_f1", "long_K16_w4_f0", "long_K16_w4_f1", "K16_w4_f0", "K16_w4_f1", "R16_w4_f0", "long_RK16_w4_f0")}
arm = lambda a, b, stat: (Bt.q(person, F[a][stat]) + Bt.q(person, F[b][stat])) * 0.5
out = {}
for stat in ("first:N", "first:N@L1", "F:N", "first:all-N"):
    v, k, k8 = arm("V16_w4_f0", "V16_w4_f1", stat), arm("long_K16_w4_f0", "long_K16_w4_f1", stat), arm("K16_w4_f0", "K16_w4_f1", stat)
    out[stat] = {"V16 (816 steps)": v.out(), "K16 at 1,632 steps": k.out(), "K16 at 816 steps": k8.out(), "long K16 minus V16": (k - v).out(), "long K16 minus K16 at 816": (k - k8).out(),
                 "R16_0": Bt.q(person, F["R16_w4_f0"][stat]).out(), "long RK16_0": Bt.q(person, F["long_RK16_w4_f0"][stat]).out()}
json.dump(out, open(os.path.join(HERE, "results", "exploratory_b.json"), "w"), indent=1)
pc = lambda o: f"{100 * o['v']:.1f} [{100 * o['lo']:.1f}, {100 * o['hi']:.1f}]"
for stat, o in out.items():
    print(stat, {k: pc(v) for k, v in o.items()})
# the same fits against the matched null fit (long RK16_0) in place of the ordered nulls, per fit and for the mean
rk = Bt.q(person, F["long_RK16_w4_f0"]["first:N"])
out["first:N over the matched null (long RK16_0)"] = {"long_K16_0": (Bt.q(person, F["long_K16_w4_f0"]["first:N"]) - rk).out(), "long_K16_1": (Bt.q(person, F["long_K16_w4_f1"]["first:N"]) - rk).out(),
                                                      "mean of the two": (arm("long_K16_w4_f0", "long_K16_w4_f1", "first:N") - rk).out()}
json.dump(out, open(os.path.join(HERE, "results", "exploratory_b.json"), "w"), indent=1)
print({k: pc(v) for k, v in out["first:N over the matched null (long RK16_0)"].items()})
