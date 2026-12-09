"""V-24: the main figure, from results/analysis.json alone.     python3 figure24.py   -> results/figure.png
Left: the six bars of the plan (section 5) per world, the taught value first of 32 on the 48 scored people.
Right: the donor panel. Colours: blue = moved from the 2B, orange = the 4B's own fit, grey = nulls."""
import json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(HERE, "results", "analysis.json")))
BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
worlds = [str(w) for w in A["worlds_run"]]
ch = A["choice"]
fig, axes = plt.subplots(len(worlds), 2, figsize=(11, 3.6 * len(worlds)), gridspec_kw={"width_ratios": [2.4, 1]}, squeeze=False)
mean = lambda v: sum(v) / len(v)
xmax = max(max(mean(A["world"][w]["rows"]["the 4B's own fits' differences (V_0, V_1)"]), mean(A["world"][w]["rows"]["the 4B's whole adapter (V_0, V_1; every position, every layer)"])) for w in worlds) * 1.18
for k, w in enumerate(worlds):
    r = A["world"][w]["rows"]
    bars = [("bare 4B", r["bare"], GREY),
            ("(i) random vector, same size", r["random vector (T:own's size)"], GREY),
            ("(ii) 2B scrambled fit's difference, moved", r["mapped scrambled-fit difference, T:own's size"], GREY),
            ("(iii) another person's difference, moved", r["another person's mapped difference, scored on this person's value"], GREY),
            ("(iv) own 2B difference, moved", r["own mapped difference (T:own)"], BLUE),
            ("(v) the 4B's own fit's difference", mean(r["the 4B's own fits' differences (V_0, V_1)"]), ORANGE),
            ("      the 4B's own scrambled fit's difference", r["the 4B's own scrambled fit's difference"], GREY),
            ("(vi) the 4B's whole adapter", mean(r["the 4B's whole adapter (V_0, V_1; every position, every layer)"]), ORANGE)]
    ax = axes[k][0]
    ys = list(range(len(bars)))[::-1]
    ax.barh(ys, [b[1] for b in bars], color=[b[2] for b in bars], height=0.62)
    for y, b in zip(ys, bars):
        ax.text(b[1] + xmax * 0.012, y, f"{b[1]:.1f}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars], fontsize=9, color=INK)
    ax.set_xlim(0, xmax)
    ax.axvline(100 / 32, color=SOFT, lw=0.8, ls=":")
    y_ = A["world"][w]["yield"]
    ax.set_title(f"World {w}: taught value first of 32 (points), 48 scored people. Yield {y_[0]:.2f} [{y_[1][0]:.2f}, {y_[1][1]:.2f}]", fontsize=10, loc="left", color=INK)
    ax.set_xlabel("points (dotted: chance, 3.1)", fontsize=9, color=SOFT)
    d = A["world"][w]["donor_panel"]
    ax2 = axes[k][1]
    vals = [("under the donor's\nmoved difference", d["the donor's value under the donor's mapped difference"], BLUE), ("under the person's own\nmoved difference", d["the donor's value under the person's own mapped difference"], GREY)]
    ax2.barh([1, 0], [v[1] for v in vals], color=[v[2] for v in vals], height=0.32)
    for y, v in zip([1, 0], vals):
        ax2.text(v[1] + xmax * 0.02, y, f"{v[1]:.1f}", va="center", ha="left", fontsize=9, color=INK)
    ax2.set_ylim(-0.6, 1.6)
    ax2.set_yticks([1, 0])
    ax2.set_yticklabels([v[0] for v in vals], fontsize=9, color=INK)
    ax2.set_xlim(0, xmax)
    ax2.set_title("Donor panel", fontsize=10, loc="left", color=INK)
    ax2.set_xlabel("the donor's value first of 32 (points)", fontsize=9, color=SOFT)
    for a_ in (ax, ax2):
        for s in ("top", "right", "left"):
            a_.spines[s].set_visible(False)
        a_.spines["bottom"].set_color("#cccccc")
        a_.tick_params(axis="x", length=0, colors=SOFT)
        a_.tick_params(axis="y", length=0, colors=INK)
        a_.xaxis.grid(True, color="#eeeeee", lw=0.8)
        a_.set_axisbelow(True)
fig.suptitle(f"V-24: a Qwen3.5-2B verdict fit's per-person differences at the name, moved by a ridge map into the bare Qwen3.5-4B\n"
             f"(2B layer {ch['ls']} -> 4B layer {ch['lt']}, scale {ch['c']:g}; layers and scale chosen on 16 other people of world {ch['world']})", fontsize=10.5, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93 if len(worlds) > 1 else 0.88))
fig.savefig(os.path.join(HERE, "results", "figure.png"), dpi=150, facecolor="white")
print("figure exit 0")
