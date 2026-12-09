"""V-17e: the fits of one world in a fixed order, each in its own process, with the plan's budget rule.

  python drive.py --world W --order R:0,V:0,V:1,F:0,... [--tag X]

Before each fit: spent (the ledger) + the fit's estimate + the readings owed for every adapter fitted so far and this
one must stay within the cap minus a reserve; otherwise this fit and all that follow are cut and named. A fit that
exists already is passed over. Stops at the first fit that fails.
"""
import argparse, os, subprocess, sys, time

import e17 as E

ap = argparse.ArgumentParser()
ap.add_argument("--world", type=int, required=True)
ap.add_argument("--order", required=True)
ap.add_argument("--tag", default="")
a = ap.parse_args()
adir, ldir = os.path.join(E.HERE, "results", "adapters"), os.path.join(E.HERE, "results", "logs")
order = [x.split(":") for x in a.order.split(",")]
for k, (arm, seed) in enumerate(order):
    name = f"{a.tag}S1_f{seed}" if arm == "S1" else f"{a.tag}{arm}_w{a.world}_f{seed}"
    if os.path.exists(os.path.join(E.HERE, "results", "fits", name + ".json")):
        print(name, "exists, passed over", flush=True)
        continue
    final = [f for f in os.listdir(adir) if f.startswith(a.tag) and (a.tag or "tiny" not in f) and "S1_" not in f and f.endswith(".safetensors")]
    owed = E.READ_EACH * (len(final) + (arm != "S1")) + 2 * E.READ_BASE
    spent = E.spent()
    if not E.L.TINY and spent + E.EST[arm] + owed > E.CAP - E.RESERVE:
        print(f"CUT by the budget rule at {name}: spent {spent:.1f}, this fit {E.EST[arm]}, readings owed {owed}; not fitted:",
              ",".join(":".join(x) for x in order[k:]), flush=True)
        break
    cmd = [sys.executable, "fite.py", "--arm", arm, "--seed", seed, "--tag", a.tag] + ([] if arm == "S1" else ["--world", str(a.world)])
    t0 = time.time()
    with open(os.path.join(ldir, f"fit_{name}.log"), "w") as lo, open(os.path.join(ldir, f"fit_{name}.err"), "w") as le:
        rc = subprocess.call(cmd, cwd=E.HERE, stdout=lo, stderr=le)
    print(f"{name} exit {rc} after {time.time() - t0:.0f}s; spent {E.spent():.1f}", flush=True)
    if rc != 0:
        sys.exit(rc)
print(f"world {a.world} fits exit 0", flush=True)
