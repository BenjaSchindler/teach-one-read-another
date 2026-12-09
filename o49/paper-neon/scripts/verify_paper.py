#!/usr/bin/env python3
"""Verify abstract word count, citation keys, and key numbers against lab files."""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAPER = REPO / "o49" / "paper-neon"
TEX = (PAPER / "main.tex").read_text()
BIB = (PAPER / "refs.bib").read_text()

# 1. Abstract word count
m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", TEX, re.S)
assert m, "Abstract not found"
abs_raw = m.group(1)
# Strip LaTeX commands for honest word count
abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", abs_raw)
abs_clean = re.sub(r"\\[a-zA-Z]+", " ", abs_clean)
abs_clean = re.sub(r"[${}~]", " ", abs_clean)
words = [w for w in abs_clean.split() if w.strip()]
print(f"Abstract word count: {len(words)} (limit: 200)")
if len(words) > 200:
    print("WARNING: Abstract exceeds 200 words!")

# 2. Check all citations exist in refs.bib
bib_keys = set(re.findall(r"@\w+\{([^,]+),", BIB))
cited = set()
for grp in re.findall(r"\\cite[tp]?(?:\[[^\]]*\])*\{([^}]+)\}", TEX):
    for k in grp.split(","):
        cited.add(k.strip())
missing = cited - bib_keys
print(f"Citations used: {len(cited)}; missing from refs.bib: {missing}")
assert not missing, f"Missing citation keys: {missing}"

# 3. Cross-check V-24, V-24b, V-25 headline numbers against JSONs
v24 = json.loads((REPO / "round13/premise/V-24/results/analysis.json").read_text())
v24b = json.loads((REPO / "round13/premise/V-24b/results/analysis.json").read_text())
v25_del = json.loads((REPO / "round13/premise/V-25/results/q4/delete_analysis.json").read_text())
v25_ex = json.loads((REPO / "round13/premise/V-25/results/q4/exact_analysis.json").read_text())

checks = [
    ("V-24 W4 T:own", f"{v24['world']['4']['rows']['own mapped difference (T:own)']:.2f}"),
    ("V-24 W5 T:own", f"{v24['world']['5']['rows']['own mapped difference (T:own)']:.2f}"),
    ("V-24 pooled yield", f"{v24['pooled']['yield']:.3f}"),
    ("V-24b a W4", f"{v24b['arms']['a']['world']['4']['level'][0]:.2f}"),
    ("V-24b bV pooled", f"{v24b['arms']['bV']['pooled']['yield']:.3f}"),
    ("V-24b bT W4", f"{v24b['arms']['bT']['world']['4']['level'][0]:.2f}"),
    ("V-24b c pooled", f"{v24b['arms']['c']['pooled']['yield']:.3f}"),
    ("V-25 r_D", f"{v25_ex['scores']['first']['pooled']['r_D']['est']*100:.1f}"),
    ("V-25 r_A", f"{v25_ex['scores']['first']['pooled']['r_A']['est']*100:.1f}"),
    ("V-25 neighbours", f"{v25_del['pooled']['v']['nothing']['est']:.3f}"),
]
for name, val in checks:
    found = val in TEX
    print(f"  Check {name:20s} = {val:8s} -> {'OK' if found else 'MISSING!'}")
    assert found, f"Missing expected value {val} for {name}"

# 4. Check for accidental unescaped % after a digit
bad_pct = []
for lineno, line in enumerate(TEX.splitlines(), 1):
    # Ignore pure comments
    if line.lstrip().startswith("%"):
        continue
    for m_pct in re.finditer(r"(?<![\\#])\d%", line):
        bad_pct.append((lineno, line[max(0, m_pct.start()-15):m_pct.end()+25]))
print(f"Unescaped digit+% occurrences: {len(bad_pct)}")
assert not bad_pct, f"Found unescaped %: {bad_pct}"

print("All programmatic checks passed.")
