"""P-9b (W1): W4's result9.py of P-9 with this test's files (results/q2; the files quoted beside: P-9's and P-6's RESULT.md).
P-9: every decimal number of RESULT.md's prose must be in results/q4/analysis9.json, results/q4/norm9.json, the frozen
PLAN.md, the T fit's record, or V-17f's tables (figures quoted beside). Numbers are compared as written and as
percent of a share (0.2604 -> 26.0).      python result9.py"""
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
for fn in ("analysis9.json", "norm9.json"):
    p = os.path.join(HERE, "results", "q2", fn)
    if os.path.exists(p):
        numbers(json.load(open(p)), known)
for p in (os.path.join(HERE, "PLAN.md"), os.path.join(HERE, "..", "P-9", "RESULT.md"), os.path.join(HERE, "..", "P-6", "RESULT.md")):
    if os.path.exists(p):
        known |= set(re.findall(r"-?\d+\.\d+", open(p).read()))
known |= {k.lstrip("-") for k in known}
text = open(os.path.join(HERE, "RESULT.md")).read()
missing = sorted({n for n in re.findall(r"\d+\.\d+", text) if n not in known})
print("decimal numbers of RESULT.md not found in the analysis, the norms, the plan or the files quoted:", missing)
sys.exit(1 if missing else 0)
