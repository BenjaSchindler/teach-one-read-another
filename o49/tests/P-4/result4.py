"""P-4: every decimal number of RESULT.md must be in results/q4/cells.json, a cell's analysis file, a fit record, the dev
check, the frozen PLAN.md, P-9's RESULT.md or V-17f's tables (figures quoted beside). Numbers are compared as written and
as percent of a share (0.2604 -> 26.0).      python result4.py"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
V17F = os.path.join(HERE, "..", "..", "..", "round11", "premise", "V-17f", "results", "q4", "tables.md")


def numbers(x, out):
    if isinstance(x, dict):
        for v in x.values():
            numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            numbers(v, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        for d in (1, 2, 3, 4):
            out.add(f"{x:.{d}f}")
            out.add(f"{100 * x:.{d}f}")
    return out


known = set()
RES = os.path.join(HERE, "results", "q4")
for fn in sorted(os.listdir(RES)):
    if fn == "cells.json" or fn.endswith("_analysis.json") or fn.startswith("mem4_"):
        numbers(json.load(open(os.path.join(RES, fn))), known)
for fn in sorted(os.listdir(os.path.join(RES, "fits"))):
    f = json.load(open(os.path.join(RES, "fits", fn)))
    numbers({k: f.get(k) for k in ("took_light", "last_loss", "secs", "fit_secs", "peak_gb")}, known)
for p in (os.path.join(HERE, "PLAN.md"), V17F, os.path.join(HERE, "..", "P-9", "RESULT.md"), os.path.join(RES, "cells.md")):
    if os.path.exists(p):
        known |= set(re.findall(r"-?\d+\.\d+", open(p).read()))
known |= {k.lstrip("-") for k in known}
text = open(os.path.join(HERE, "RESULT.md")).read()
missing = sorted({n for n in re.findall(r"\d+\.\d+", text) if n not in known})
print("decimal numbers of RESULT.md not found in the cells' analyses, the fit records, the plan or the files quoted:", missing)
sys.exit(1 if missing else 0)
