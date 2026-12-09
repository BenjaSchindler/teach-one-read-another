"""V-17g addendum: every leaf of the one-world analysis (results/g2/analysis_w4.json) against the same leaf of the
two-world analysis (results/g2/analysis.json). Leaves that sum over the worlds (smallest and largest difference,
spread, mean gain, a label over all fits, the ledger) may differ; any other difference is an analysis bug (exit 1)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "results", "g2", "analysis.json")))
B = json.load(open(os.path.join(HERE, "results", "g2", "analysis_w4.json")))
OVER_WORLDS = {"spread", "d_min", "d_max", "mean_gain", "label", "gpu_seconds", "worlds"}
same, summed, bad = 0, [], []


def walk(b, a, path):
    global same
    if isinstance(b, dict):
        for k, v in b.items():
            if not isinstance(a, dict) or k not in a:
                bad.append((path + [k], "missing"))
            else:
                walk(v, a[k], path + [k])
    elif isinstance(b, list) and isinstance(a, list) and len(a) == len(b):
        for i, v in enumerate(b):
            walk(v, a[i], path + [i])
    elif a == b:
        same += 1
    else:
        (summed if OVER_WORLDS & {str(x) for x in path} else bad).append((path, b, a))


walk(B, A, [])
print(f"leaves of the one-world analysis equal in the two-world analysis: {same}")
print(f"leaves that sum over the worlds and differ: {len(summed)}")
for s in summed:
    print("  ", s)
print(f"other differences: {len(bad)}")
for s in bad:
    print("  ", s)
sys.exit(1 if bad else 0)
