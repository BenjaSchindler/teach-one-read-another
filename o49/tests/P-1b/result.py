"""P-1b (P-1's file; V-17g's file; the paths of the results quoted beside changed): the tables of RESULT.md from results/<model>/analysis.json, and a check of the prose's numbers.

  python result.py [o7]      writes the tables between their markers in RESULT.md, then lists every decimal number
                             of the prose that is not in the model's analysis.json, in the frozen PLAN.md (dev
                             figures, lines, probabilities, budget), in ../V-17d/RESULT.md (the 2B's figures quoted
                             beside), in W1's ../V-17b/RESULT.md (MiniCPM5) or in W1's ../V-17c/RESULT.md (size).
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "o7"
A = json.load(open(os.path.join(HERE, "results", MODEL, "analysis.json")))


def p(q, ci=True):
    s = f"{100 * q['v']:.1f}"
    return s + (f" [{100 * q['lo']:.1f}, {100 * q['hi']:.1f}]" if ci else "")


def name(k):
    return k.replace(":", ", ").replace("w", "")


def fits():
    rows = ["| world, fit | took | A at the name alone | the world's R fits | V minus the better R | A, everything but the name: V minus the better R | A, control span alone: V minus the better R | free reply at the name alone: V minus the better R | A, fit everywhere: V minus the better R | ratio to the matched T | verdict by position: r_N, s_N |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in A["record"]["cells"]:
        c = A["record"]["cells"][k]
        pv = A["place_verdict"]["cells"][k]
        rt = A["ratio"]["T17_0"]["cells"][k]["ratio"]
        rows.append(f"| {name(k)} | {p(A['took'][k], False)} | {p(c['V'])} | {', '.join(p(r, False) for r in c['R'])} | **{p(c['over_better_R'])}** | "
                    + " | ".join(p(A[b]["cells"][k]["over_better_R"]) for b in ("without_name", "span_alone", "free_name", "everywhere"))
                    + f" | {rt['v']:.2f} [{rt['lo']:.2f}, {rt['hi']:.2f}] | {pv['r_N']['v']:.2f}, {pv['s_N']['v']:.2f} |")
    return "\n".join(rows)


def thirds():
    lay = A["thirds_layers"]
    rows = [f"| world, fit | A, name in all layers | layers {lay[0]} alone | layers {lay[1]} alone | layers {lay[2]} alone | the world's R: all, first, second, last third | share of the gain over R: first, second, last third |",
            "|---|---|---|---|---|---|---|"]
    for k, c in A["thirds"]["cells"].items():
        cs = ("N", "N@L1", "N@L2", "N@L3")
        rows.append(f"| {name(k)} | " + " | ".join(p(c["level"][x], x != "N") for x in cs) + " | "
                    + "; ".join(", ".join(p(r, False) for r in c["level_R"][x]) for x in cs) + " | "
                    + ", ".join(f"{c['share'][x]['v']:.2f}" for x in cs[1:]) + " |")
    return "\n".join(rows)


def size():
    rows = ["| world, fit | norm of the update: all layers | first third | second third | last third | push at the name (percent of the stream's size), all layers | first third | second third | last third | at the answer start |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in A["size"]["cells"].items():
        n = A["norms"][k]
        rows.append(f"| {name(k)} | " + " | ".join(f"{x:.2f}" for x in n) + " | " + " | ".join(f"{100 * c['push'][x]['v']:.1f}" for x in ("all", "L1", "L2", "L3", "read")) + " |")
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
    for tag, fn in (("fits", fits), ("thirds", thirds), ("size", size)):
        pat = re.compile(rf"(<!-- table:{tag} -->\n).*?(<!-- end:{tag} -->)", re.S)
        if not pat.search(text):
            sys.exit(f"RESULT.md has no place for the table {tag}")
        text = pat.sub(lambda m: m.group(1) + fn() + "\n" + m.group(2), text)
    open(path, "w").write(text)
    known = numbers(A, set())
    known |= set(sys.argv[2:])                                                  # sizes on disk in GB, given on the command line
    R11 = os.path.join("..", "..", "..", "round11", "premise")       # P-1: the results quoted beside live in round 11
    for other in ("PLAN.md", os.path.join("..", "P-1", "RESULT.md"), os.path.join("..", "P-1", "PLAN.md"), os.path.join("results", MODEL, "normlook.json"), os.path.join("results", MODEL, "pushtail.json"), os.path.join(R11, "V-17f", "RESULT.md"), os.path.join(R11, "V-17f", "PLAN.md"), os.path.join(R11, "V-17g", "RESULT.md"),
                  os.path.join(R11, "V-17d", "RESULT.md"), os.path.join(R11, "V-17b", "RESULT.md"), os.path.join(R11, "V-17c", "RESULT.md")):
        if os.path.exists(os.path.join(HERE, other)):       # pushtail.json was not made on this model (no scaled reading)
            known |= set(re.findall(r"\d+\.\d+", open(os.path.join(HERE, other)).read()))
    prose = re.sub(r"<!-- table:(\w+) -->.*?<!-- end:\1 -->", "", text, flags=re.S)
    prose = re.sub(r"`[^`]*`", "", prose)
    bad = sorted({m for m in re.findall(r"\d+\.\d+", prose) if m not in known})
    print(f"tables written; decimal numbers in the prose not found in analysis.json, the plan or the results quoted: {bad or 'none'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
