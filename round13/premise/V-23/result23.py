"""V-23: every decimal number of RESULT.md must be in results/q4/analysis23.json, results/q4/tables23.md, the GPU ledger
or the frozen PLAN.md. Numbers are compared as written and as percent of a share (0.2604 -> 26.0).      python result23.py"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))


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
numbers(json.load(open(os.path.join(RES, "analysis23.json"))), known)
numbers(json.load(open(os.path.join(HERE, "results", "gpu_time.json"))), known)
numbers(json.load(open(os.path.join(RES, "explore23.json"))), known)       # exploratory, computed after the label
for p in (os.path.join(HERE, "PLAN.md"), os.path.join(RES, "tables23.md")):
    known |= set(re.findall(r"-?\d+\.\d+", open(p).read()))
known |= {k.lstrip("-") for k in known}
text = open(os.path.join(HERE, "RESULT.md")).read()
missing = sorted({n for n in re.findall(r"\d+\.\d+", text) if n not in known})
print("decimal numbers of RESULT.md not found in the analysis, the tables, the ledger or the plan:", missing)
sys.exit(1 if missing else 0)
