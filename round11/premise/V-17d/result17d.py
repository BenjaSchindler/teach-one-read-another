"""V-17d: the per-fit table of RESULT.md from results/analysis.json, and a check of the prose's numbers.

  python result17d.py      writes the table between its markers in RESULT.md, then lists every decimal number of the
                           prose that is not in results/analysis.json, in the frozen PLAN.md (dev figures, lines,
                           probabilities) or in W1's ../V-17b/RESULT.md (the MiniCPM5 figures quoted beside).
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "results", "analysis.json")))


def p(q, ci=True):
    s = f"{100 * q['v']:.1f}"
    return s + (f" [{100 * q['lo']:.1f}, {100 * q['hi']:.1f}]" if ci else "")


def table():
    rows = ["| world, fit | took | A at the name alone | the world's R fits | V minus the better R | A, everything but the name: V minus the better R | A, control span alone: V minus the better R | free reply at the name alone: V minus the better R | A, fit everywhere: V minus the better R | ratio to T after 17 passes | verdict by position: r_N, s_N |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in A["record"]["cells"]:
        c = A["record"]["cells"][k]
        pv = A["place_verdict"]["cells"][k]
        rt = A["ratio"]["T17_0"]["cells"][k]["ratio"]
        rows.append(f"| {k.replace(':', ', ').replace('w', '')} | {p(A['took'][k], False)} | {p(c['V'])} | {', '.join(p(r, False) for r in c['R'])} | **{p(c['over_better_R'])}** | "
                    + " | ".join(p(A[b]["cells"][k]["over_better_R"]) for b in ("without_name", "span_alone", "free_name", "everywhere"))
                    + f" | {rt['v']:.2f} [{rt['lo']:.2f}, {rt['hi']:.2f}] | {pv['r_N']['v']:.2f}, {pv['s_N']['v']:.2f} |")
    return "\n".join(rows)


def numbers(x, out):
    if isinstance(x, dict):
        for v in x.values():
            numbers(v, out)
    elif isinstance(x, list):
        for v in x:
            numbers(v, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        for f in ("{:.1f}", "{:.2f}", "{:.3f}", "{:.4f}"):
            out.add(f.format(abs(x)))
            out.add(f.format(abs(100 * x)))
    return out


def main():
    path = os.path.join(HERE, "RESULT.md")
    text = open(path).read()
    pat = re.compile(r"(<!-- table:fits -->\n).*?(<!-- end:fits -->)", re.S)
    if not pat.search(text):
        sys.exit("RESULT.md has no place for the table")
    text = pat.sub(lambda m: m.group(1) + table() + "\n" + m.group(2), text)
    open(path, "w").write(text)
    known = numbers(A, set())
    known |= {"2.1", "1.3"}                                                     # sizes on disk in GB (section 8)
    for other in ("PLAN.md", os.path.join("..", "V-17b", "RESULT.md")):
        known |= set(re.findall(r"\d+\.\d+", open(os.path.join(HERE, other)).read()))
    prose = re.sub(r"<!-- table:(\w+) -->.*?<!-- end:\1 -->", "", text, flags=re.S)
    prose = re.sub(r"`[^`]*`", "", prose)
    bad = sorted({m for m in re.findall(r"\d+\.\d+", prose) if m not in known})
    print(f"table written; decimal numbers in the prose not found in analysis.json, the plan or W1's result: {bad or 'none'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
